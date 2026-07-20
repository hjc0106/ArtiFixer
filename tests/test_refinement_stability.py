# SPDX-License-Identifier: Apache-2.0
"""Stage-3 style acceptance tests that do not load the 14B model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from artifixer_service.refinement.contracts import JobError, JobStatusResponse, PackageManifest, utc_now_iso
from artifixer_service.refinement.pipeline import PROTECTED_TERMINAL, _finalize_artifacts
from artifixer_service.refinement.result_validation import (
    clamp_flyaway_positions,
    compare_ply_geometry,
    write_geometry_validation,
)
from artifixer_service.refinement.storage import JobStorage


def _ascii_ply(path: Path, xyz: list[tuple[float, float, float]]) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(xyz)}",
        "property float x",
        "property float y",
        "property float z",
        "property float opacity",
        "property float scale_0",
        "property float scale_1",
        "property float scale_2",
        "end_header",
    ]
    for x, y, z in xyz:
        lines.append(f"{x} {y} {z} 0.0 -2.0 -2.0 -2.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _manifest() -> PackageManifest:
    return PackageManifest.model_validate(
        {
            "schema_version": "1.0",
            "object_id": "obj",
            "object_name": "obj",
            "prompt": "p",
            "pipeline": "artifixer3d",
            "model": "artifixer-14b",
            "anchor_count": 3,
            "target_count": 1,
            "base_reconstruction_steps": 10,
            "distillation_steps": 10,
            "run_artifixer3d_plus": False,
            "image_size": 512,
            "files": [{"path": "object_local.ply", "sha256": "a" * 64}],
            "input_sha256": "b" * 64,
            "created_at": "2026-01-01T00:00:00Z",
        }
    )


def test_compare_ply_geometry_flags_large_center_drift(tmp_path: Path):
    src = tmp_path / "in.ply"
    dst = tmp_path / "out.ply"
    _ascii_ply(src, [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)])
    _ascii_ply(dst, [(50.0, 0.0, 0.0), (50.1, 0.0, 0.0), (50.0, 0.1, 0.0)])
    report = compare_ply_geometry(src, dst)
    assert report["ok"] is False
    assert any("center drift" in r for r in report["reasons"])


def test_clamp_flyaway_positions_snaps_outliers(tmp_path: Path):
    src = tmp_path / "in.ply"
    dst = tmp_path / "out.ply"
    _ascii_ply(src, [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)])
    _ascii_ply(dst, [(0.01, 0.0, 0.0), (0.11, 0.0, 0.0), (50.0, 0.0, 0.0)])
    info = clamp_flyaway_positions(src, dst, max_disp_radius_factor=0.5)
    assert info["clamped_gaussians"] == 1
    report = compare_ply_geometry(src, dst)
    assert report["ok"] is True
    assert report["radius_ratio"] < 4.0


def test_finalize_validation_failure_status_still_packages(tmp_path: Path):
    storage = JobStorage(tmp_path / "jobs")
    job_id = "refine_val_fail"
    storage.write_status(
        job_id,
        JobStatusResponse(
            job_id=job_id,
            status="exporting",
            stage="exporting",
            progress=0.9,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
        ),
    )
    artifacts = storage.artifacts_dir(job_id)
    package = storage.package_extract_dir(job_id)
    _ascii_ply(package / "object_local.ply", [(0.0, 0.0, 0.0)])
    _ascii_ply(artifacts / "refined_local.ply", [(0.01, 0.0, 0.0)])
    (artifacts / "geometry_validation.json").write_text(
        json.dumps({"ok": False, "reasons": ["center drift too large"]}),
        encoding="utf-8",
    )

    def update(stage, progress, job_status, message=None, error=None, *, artifacts_ready=None):
        existing = storage.read_status(job_id)
        if existing is not None and existing.status in PROTECTED_TERMINAL and job_status != existing.status:
            return existing
        out = JobStatusResponse(
            job_id=job_id,
            status=job_status,
            stage=stage,
            progress=progress,
            created_at=existing.created_at if existing else utc_now_iso(),
            updated_at=utc_now_iso(),
            artifacts_ready=bool(artifacts_ready),
            error=error,
            message=message,
        )
        storage.write_status(job_id, out)
        return out

    result = _finalize_artifacts(
        job_id,
        storage,
        package,
        artifacts,
        _manifest(),
        update,
        mode="official",
        refinement_applied=True,
        message="official_validation_failed",
        terminal_status="completed_with_validation_failure",
    )
    assert result.status == "completed_with_validation_failure"
    assert (storage.job_dir(job_id) / "artifacts.zip").is_file()
    assert result.artifacts_ready is True


def test_idempotency_returns_same_job(tmp_path, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from artifixer_service.refinement.queue import InMemoryQueue
    from artifixer_service.refinement.routes import reset_runtime, router
    from tests.test_refinement_service_stub import _make_package_zip

    monkeypatch.setenv("ARTIFIXER_JOB_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("ARTIFIXER_PIPELINE", "stub")
    monkeypatch.delenv("ARTIFIXER_SERVICE_TOKEN", raising=False)
    reset_runtime(JobStorage(tmp_path / "jobs"), InMemoryQueue(max_workers=1))
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    archive, manifest = _make_package_zip(tmp_path)
    headers = {"Idempotency-Key": "idem:obj:same"}
    r1 = client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers=headers,
    )
    r2 = client.post(
        "/v1/refinement-jobs",
        files={"archive": ("object_package.zip", archive, "application/zip")},
        data={"manifest": manifest},
        headers=headers,
    )
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["job_id"] == r2.json()["job_id"]
