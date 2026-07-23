"""Best-effort teardown helpers for CUDA/NCCL command-line jobs.

The signal handlers turn SIGINT/SIGTERM into SystemExit so Python finally
blocks and atexit callbacks get a chance to run. SIGKILL cannot be handled;
once a process actually exits, the CUDA driver releases its context and memory.
"""

from __future__ import annotations

import atexit
import gc
import signal
import sys
from types import FrameType

import torch
import torch.distributed as dist


_ATEXIT_REGISTERED = False


def _warn(action: str, exc: BaseException) -> None:
    try:
        print(f"GPU cleanup warning ({action}: {exc})", file=sys.stderr, flush=True)
    except Exception:
        # Interpreter shutdown may already have torn down stderr.
        pass


def release_cuda_memory() -> None:
    """Release unreachable tensors, cached blocks, and CUDA IPC allocations."""
    try:
        gc.collect()
    except Exception as exc:
        _warn("gc.collect", exc)

    # is_initialized() avoids creating a CUDA context just to clean it up.
    if not torch.cuda.is_initialized():
        return

    try:
        torch.cuda.empty_cache()
    except Exception as exc:
        _warn("torch.cuda.empty_cache", exc)

    try:
        torch.cuda.ipc_collect()
    except Exception as exc:
        _warn("torch.cuda.ipc_collect", exc)


def cleanup_distributed_cuda() -> None:
    """Destroy the default process group and release CUDA memory, best effort.

    This deliberately does not call a distributed barrier: during an exception
    or signal another rank may already be gone, and a cleanup barrier would turn
    a recoverable failure into a hung process.
    """
    try:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception as exc:
        _warn("dist.destroy_process_group", exc)
    finally:
        release_cuda_memory()


def _exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    signal_name = signal.Signals(signum).name
    print(f"Received {signal_name}; cleaning up CUDA/NCCL before exit", file=sys.stderr, flush=True)
    raise SystemExit(128 + signum)


def install_termination_cleanup_handlers() -> dict[int, object]:
    """Install SIGINT/SIGTERM and atexit cleanup; return previous handlers."""
    global _ATEXIT_REGISTERED

    if not _ATEXIT_REGISTERED:
        atexit.register(cleanup_distributed_cuda)
        _ATEXIT_REGISTERED = True

    previous_handlers: dict[int, object] = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, _exit_on_signal)
        except (OSError, RuntimeError, ValueError):
            # signal.signal() is only supported from the main Python thread.
            previous_handlers.pop(signum, None)
    return previous_handlers


def restore_signal_handlers(previous_handlers: dict[int, object]) -> None:
    """Restore handlers changed by install_termination_cleanup_handlers()."""
    for signum, handler in previous_handlers.items():
        try:
            if signal.getsignal(signum) is _exit_on_signal:
                signal.signal(signum, handler)
        except (OSError, RuntimeError, ValueError):
            pass
