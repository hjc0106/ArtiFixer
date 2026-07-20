# SPDX-License-Identifier: Apache-2.0
"""Managed subprocess runner with cancel + wall-clock timeout (process-group kill)."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

from artifixer_service.refinement.errors import PipelineError

_lock = threading.Lock()
_active_procs: dict[str, subprocess.Popen[Any]] = {}


def register_process(job_id: str, proc: subprocess.Popen[Any]) -> None:
    with _lock:
        _active_procs[job_id] = proc


def unregister_process(job_id: str) -> None:
    with _lock:
        _active_procs.pop(job_id, None)


def get_active_process(job_id: str) -> subprocess.Popen[Any] | None:
    with _lock:
        return _active_procs.get(job_id)


def term_grace_seconds() -> float:
    return float(os.environ.get("ARTIFIXER_PROCESS_TERM_GRACE_SECONDS", "10"))


def _pids_in_session(sid: int) -> list[int]:
    """Best-effort list of PIDs sharing a session id (for sticky torchrun trees)."""
    found: list[int] = []
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                    # Field 6 is session id (1-based after comm).
                    body = fh.read().split(")", 1)[-1].split()
                    if len(body) >= 5 and int(body[4]) == sid:
                        found.append(pid)
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, OSError):
                continue
    except OSError:
        pass
    return found


def _kill_pid_tree(pid: int) -> None:
    """SIGKILL a PID and every thread/task under it (CUDA workers often linger)."""
    try:
        task_dir = f"/proc/{pid}/task"
        for tid in os.listdir(task_dir):
            if not tid.isdigit():
                continue
            try:
                os.kill(int(tid), signal.SIGKILL)
            except ProcessLookupError:
                continue
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        pass
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _reap_children() -> None:
    """Non-blocking reap of any zombie children of this process."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break


def terminate_process_group(proc: subprocess.Popen[Any], *, grace_seconds: float | None = None) -> None:
    """SIGTERM the process group, then SIGKILL after grace. Raises on kill failure."""
    grace = term_grace_seconds() if grace_seconds is None else float(grace_seconds)
    if proc.poll() is not None:
        _reap_children()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        _reap_children()
        return
    try:
        proc.wait(timeout=max(grace, 0.1))
        _reap_children()
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # Torchrun / NCCL can leave children alive after the group leader is a zombie.
    for pid in _pids_in_session(proc.pid):
        _kill_pid_tree(pid)
    _kill_pid_tree(proc.pid)
    _reap_children()
    try:
        proc.wait(timeout=2)
        _reap_children()
    except subprocess.TimeoutExpired as exc:
        _reap_children()
        # Last resort: mark as termination failure but do not leave callers hanging forever.
        raise PipelineError(
            "PROCESS_TERMINATION_FAILED",
            f"process group {proc.pid} did not exit after SIGKILL",
            retryable=False,
        ) from exc


def kill_job_process(job_id: str, *, grace_seconds: float | None = None) -> bool:
    """Signal the active process group for a job. Returns True if a live proc was signaled.

    Never raises: cancel API must still write cancelled status even if kill is sticky.
    """
    proc = get_active_process(job_id)
    if proc is None or proc.poll() is not None:
        return False
    try:
        terminate_process_group(proc, grace_seconds=grace_seconds)
    except PipelineError as exc:
        print(f"kill_job_process({job_id}): {exc.code}: {exc.message}", flush=True)
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return True


def run_managed(
    cmd: list[str],
    *,
    job_id: str,
    is_cancel_requested: Callable[[], bool],
    timeout_seconds: float | None,
    fail_code: str,
    timeout_code: str,
    cancel_code: str = "PROCESS_CANCELLED",
    poll_interval: float = 0.25,
    env: dict[str, str] | None = None,
    success_when: Callable[[], bool] | None = None,
) -> int:
    """Run ``cmd`` in a new session; poll for exit, cancel, and wall-clock timeout.

    ``success_when`` (optional): if it returns True while the process is still
    alive (e.g. torchrun hung after writing outputs), terminate the process
    group and treat the run as successful.
    """
    if is_cancel_requested():
        raise PipelineError(cancel_code, "cancelled before process start", retryable=False)

    print("managed subprocess:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    register_process(job_id, proc)
    deadline = (time.monotonic() + float(timeout_seconds)) if timeout_seconds and timeout_seconds > 0 else None
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                if is_cancel_requested():
                    raise PipelineError(cancel_code, "cancelled by client", retryable=False)
                if rc != 0:
                    # torchrun can exit non-zero after a forced teardown even when
                    # outputs are already complete.
                    if success_when is not None and success_when():
                        print(f"managed subprocess: treating exit {rc} as success (outputs ready)", flush=True)
                        return 0
                    raise PipelineError(fail_code, f"subprocess failed with exit code {rc}", retryable=True)
                return rc

            if is_cancel_requested():
                terminate_process_group(proc)
                raise PipelineError(cancel_code, "cancelled by client", retryable=False)

            if success_when is not None and success_when():
                print("managed subprocess: outputs ready; terminating hung process group", flush=True)
                try:
                    terminate_process_group(proc)
                except PipelineError as exc:
                    # Outputs already validated; do not fail the job on sticky teardown.
                    print(
                        f"managed subprocess: teardown sticky after success_when: {exc.code}: {exc.message}",
                        flush=True,
                    )
                return 0

            if deadline is not None and time.monotonic() >= deadline:
                terminate_process_group(proc)
                raise PipelineError(
                    timeout_code,
                    f"subprocess exceeded timeout of {timeout_seconds}s",
                    retryable=True,
                )

            time.sleep(poll_interval)
    finally:
        unregister_process(job_id)
        if proc.poll() is None:
            try:
                terminate_process_group(proc)
            except PipelineError:
                pass
