# SPDX-License-Identifier: Apache-2.0
"""Cancel, timeout, config resolution, and finalize-guard tests (no real model load)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from artifixer_service.refinement.contracts import JobError, JobStatusResponse, PackageManifest, utc_now_iso
from artifixer_service.refinement.errors import PipelineError
from artifixer_service.refinement.job_config import resolve_official_config
from artifixer_service.refinement.process_runner import kill_job_process, run_managed
from artifixer_service.refinement.storage import JobStorage


def _manifest(**overrides) -> PackageManifest:
    base = {
        "schema_version": "1.0",
        "object_id": "obj",
        "object_name": "obj",
        "prompt": "p",
        "pipeline": "artifixer3d",
        "model": "artifixer-14b",
        "anchor_count": 3,
        "target_count": 1,
        "base_reconstruction_steps": 1000,
        "distillation_steps": 50,
        "run_artifixer3d_plus": False,
        "image_size": 512,
        "files": [{"path": "object_local.ply", "sha256": "a" * 64}],
        "input_sha256": "b" * 64,
        "created_at": "2026-01-01T00:00:00Z",
    }
    base.update(overrides)
    return PackageManifest.model_validate(base)


def test_resolve_official_config_uses_manifest_steps(monkeypatch):
    monkeypatch.setenv("ARTIFIXER_MAX_3D_STEPS", "100")
    monkeypatch.setenv("ARTIFIXER_3D_STEPS", "7")  # must NOT override manifest
    monkeypatch.setenv("ARTIFIXER_NUM_INFERENCE_STEPS", "2")
    cfg = resolve_official_config(_manifest(distillation_steps=42))
    assert cfg["distillation_steps"] == 42
    assert cfg["num_inference_steps"] == 2
    assert cfg["max_3d_steps"] == 100


def test_resolve_official_config_rejects_over_max(monkeypatch):
    monkeypatch.setenv("ARTIFIXER_MAX_3D_STEPS", "10")
    with pytest.raises(PipelineError) as exc:
        resolve_official_config(_manifest(distillation_steps=500))
    assert exc.value.code == "PACKAGE_MANIFEST_INVALID"


def test_run_managed_cancel_kills_process_group(tmp_path):
    cancel = {"flag": False}
    started = threading.Event()

    def _is_cancel() -> bool:
        return bool(cancel["flag"])

    def _worker():
        # Child writes a marker then sleeps; cancel should kill the group.
        marker = tmp_path / "alive.txt"
        script = (
            "import os, time, pathlib\n"
            f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(60)\n"
        )
        with pytest.raises(PipelineError) as exc:
            run_managed(
                [sys.executable, "-c", script],
                job_id="job_cancel",
                is_cancel_requested=_is_cancel,
                timeout_seconds=None,
                fail_code="ARTIFIXER_INFERENCE_FAILED",
                timeout_code="ARTIFIXER_INFERENCE_TIMEOUT",
                poll_interval=0.05,
            )
        assert exc.value.code == "PROCESS_CANCELLED"
        started.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    # Wait for child to start.
    for _ in range(100):
        if (tmp_path / "alive.txt").exists():
            break
        time.sleep(0.05)
    assert (tmp_path / "alive.txt").exists()
    child_pid = int((tmp_path / "alive.txt").read_text())
    cancel["flag"] = True
    # Also exercise kill_job_process API used by DELETE route.
    kill_job_process("job_cancel", grace_seconds=1.0)
    thread.join(timeout=15)
    assert not thread.is_alive()
    # Process should be gone.
    try:
        os.kill(child_pid, 0)
        alive = True
    except OSError:
        alive = False
    assert alive is False


def test_run_managed_timeout_error_code():
    with pytest.raises(PipelineError) as exc:
        run_managed(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            job_id="job_timeout",
            is_cancel_requested=lambda: False,
            timeout_seconds=0.4,
            fail_code="ARTIFIXER3D_FAILED",
            timeout_code="ARTIFIXER3D_TIMEOUT",
            poll_interval=0.05,
        )
    assert exc.value.code == "ARTIFIXER3D_TIMEOUT"


def test_finalize_does_not_overwrite_cancelled(tmp_path, monkeypatch):
    from artifixer_service.refinement import pipeline as pipeline_mod

    storage = JobStorage(tmp_path / "jobs")
    job_id = "refine_test_cancel"
    storage.write_status(
        job_id,
        JobStatusResponse(
            job_id=job_id,
            status="cancelled",
            stage="cancelled",
            progress=0.5,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            artifacts_ready=False,
            error=JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False),
            message="cancelled",
        ),
    )
    storage.request_cancel(job_id)

    # Simulate worker finalize after DELETE already wrote cancelled.
    status = storage.read_status(job_id)
    assert status is not None

    def update(stage, progress, job_status, message=None, error=None, *, artifacts_ready=None):
        # Mirror pipeline.update protection.
        existing = storage.read_status(job_id)
        if existing is not None and existing.status in pipeline_mod.PROTECTED_TERMINAL:
            if job_status != existing.status:
                return existing
        out = JobStatusResponse(
            job_id=job_id,
            status=job_status,
            stage=stage,
            progress=progress,
            created_at=status.created_at,
            updated_at=utc_now_iso(),
            artifacts_ready=bool(artifacts_ready),
            error=error,
            message=message,
        )
        storage.write_status(job_id, out)
        return out

    artifacts = storage.artifacts_dir(job_id)
    package_dir = storage.package_extract_dir(job_id)
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "object_local.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n",
        encoding="utf-8",
    )
    (artifacts / "refined_local.ply").write_bytes(b"partial")
    result = pipeline_mod._finalize_artifacts(
        job_id,
        storage,
        package_dir,
        artifacts,
        _manifest(),
        update,
        mode="official",
        refinement_applied=True,
        message="should_not_complete",
    )
    assert result.status == "cancelled"
    assert storage.read_status(job_id).status == "cancelled"
    # Half-finished PLY must not be packaged as a completed job zip with completed status.
    assert not (storage.job_dir(job_id) / "artifacts.zip").exists()
