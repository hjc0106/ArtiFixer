# SPDX-License-Identifier: Apache-2.0
"""Race / layout edge-case tests for finalize atomicity and prediction layout."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from artifixer_service.refinement import pipeline as pipeline_mod
from artifixer_service.refinement.contracts import JobError, JobStatusResponse, PackageManifest, utc_now_iso
from artifixer_service.refinement.errors import PipelineError
from artifixer_service.refinement.result_validation import validate_prediction_layout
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
        "base_reconstruction_steps": 10,
        "distillation_steps": 10,
        "run_artifixer3d_plus": False,
        "image_size": 512,
        "files": [{"path": "object_local.ply", "sha256": "a" * 64}],
        "input_sha256": "b" * 64,
        "created_at": "2026-01-01T00:00:00Z",
    }
    base.update(overrides)
    return PackageManifest.model_validate(base)


def _write_png(path: Path, color=(40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((64, 64, 3), color, dtype=np.uint8)).save(path)


def test_prediction_layout_rejects_wrong_names(tmp_path: Path):
    pred = tmp_path / "pred"
    _write_png(pred / "frame_000.png")
    with pytest.raises(PipelineError) as exc:
        validate_prediction_layout(pred, target_count=1, expected_wh=(64, 64))
    assert exc.value.code == "ARTIFIXER_INFERENCE_FAILED"


def test_prediction_layout_rejects_extras(tmp_path: Path):
    pred = tmp_path / "pred"
    _write_png(pred / "00000.png")
    _write_png(pred / "00001.png")
    with pytest.raises(PipelineError) as exc:
        validate_prediction_layout(pred, target_count=1, expected_wh=(64, 64))
    assert "extras" in exc.value.message


def test_prediction_layout_requires_exact_set(tmp_path: Path):
    pred = tmp_path / "pred"
    _write_png(pred / "00000.png")
    _write_png(pred / "00001.png")
    report = validate_prediction_layout(pred, target_count=2, expected_wh=(64, 64))
    assert report["frame_names"] == ["00000.png", "00001.png"]


def _setup_finalize_job(tmp_path: Path) -> tuple[JobStorage, str, Path, Path]:
    storage = JobStorage(tmp_path / "jobs")
    job_id = "refine_race"
    storage.write_status(
        job_id,
        JobStatusResponse(
            job_id=job_id,
            status="exporting",
            stage="exporting",
            progress=0.9,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            artifacts_ready=False,
        ),
    )
    artifacts = storage.artifacts_dir(job_id)
    package_dir = storage.package_extract_dir(job_id)
    (package_dir / "object_local.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n",
        encoding="utf-8",
    )
    (package_dir / "normalization.json").write_text("{}", encoding="utf-8")
    # Enough files so mid-zip hook can fire.
    (artifacts / "refined_local.ply").write_bytes(b"ply\n")
    for i in range(6):
        (artifacts / f"extra_{i}.bin").write_bytes(b"x" * 64)
    return storage, job_id, package_dir, artifacts


def _make_update(storage: JobStorage, job_id: str, created_at: str):
    def update(stage, progress, job_status, message=None, error=None, *, artifacts_ready=None):
        existing = storage.read_status(job_id)
        if existing is not None and existing.status in pipeline_mod.PROTECTED_TERMINAL:
            if job_status != existing.status:
                return existing
        out = JobStatusResponse(
            job_id=job_id,
            status=job_status,
            stage=stage,
            progress=progress,
            created_at=created_at,
            updated_at=utc_now_iso(),
            artifacts_ready=bool(artifacts_ready),
            error=error
            or (
                JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False)
                if job_status == "cancelled"
                else None
            ),
            message=message,
        )
        storage.write_status(job_id, out)
        return out

    return update


def test_cancel_before_manifest_skips_zip(tmp_path: Path):
    storage, job_id, package_dir, artifacts = _setup_finalize_job(tmp_path)
    created = storage.read_status(job_id).created_at
    update = _make_update(storage, job_id, created)

    def _cancel(_job_id, _storage):
        storage.request_cancel(job_id)
        storage.write_status(
            job_id,
            JobStatusResponse(
                job_id=job_id,
                status="cancelled",
                stage="cancelled",
                progress=0.9,
                created_at=created,
                updated_at=utc_now_iso(),
                artifacts_ready=False,
                error=JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False),
                message="cancelled",
            ),
        )

    pipeline_mod._FINALIZE_HOOKS["before_manifest"] = _cancel
    try:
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
    finally:
        pipeline_mod._FINALIZE_HOOKS.clear()

    assert result.status == "cancelled"
    assert storage.read_status(job_id).status == "cancelled"
    assert not (storage.job_dir(job_id) / "artifacts.zip").exists()
    assert not (artifacts / "artifact_manifest.json").exists()
    assert not (artifacts / "refined_local.ply").exists()


def test_cancel_during_zip_skips_publish(tmp_path: Path):
    storage, job_id, package_dir, artifacts = _setup_finalize_job(tmp_path)
    created = storage.read_status(job_id).created_at
    update = _make_update(storage, job_id, created)

    def _cancel(_job_id, _storage):
        storage.request_cancel(job_id)
        storage.write_status(
            job_id,
            JobStatusResponse(
                job_id=job_id,
                status="cancelled",
                stage="cancelled",
                progress=0.9,
                created_at=created,
                updated_at=utc_now_iso(),
                artifacts_ready=False,
                error=JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False),
                message="cancelled",
            ),
        )

    pipeline_mod._FINALIZE_HOOKS["during_zip"] = _cancel
    try:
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
    finally:
        pipeline_mod._FINALIZE_HOOKS.clear()

    assert result.status == "cancelled"
    assert not (storage.job_dir(job_id) / "artifacts.zip").exists()
    assert list(storage.job_dir(job_id).glob(".artifacts.*.zip.tmp")) == []
    assert not (artifacts / "refined_local.ply").exists()
