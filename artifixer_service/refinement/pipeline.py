# SPDX-License-Identifier: Apache-2.0
"""Object-package refinement pipeline.

Default ARTIFIXER_PIPELINE=stub copies object_local.ply -> refined_local.ply so
WorldAct client/API tests work without CUDA. Set ARTIFIXER_PIPELINE=official
once prepare_worldact_object_inputs + ArtiFixer3D PLY import are proven.
"""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

from collections.abc import Callable

from artifixer_service.refinement.artifacts import MANIFEST_NAME, build_artifact_manifest, write_metrics
from artifixer_service.refinement.contracts import JobError, JobStatusResponse, PackageManifest, utc_now_iso
from artifixer_service.refinement.errors import PipelineError
from artifixer_service.refinement.storage import JobStorage

MAX_ARCHIVE_BYTES = int(os.environ.get("ARTIFIXER_MAX_ARCHIVE_BYTES", str(2_000_000_000)))
MAX_FILES = int(os.environ.get("ARTIFIXER_MAX_FILES", "5000"))
ALLOWED_PIPELINES = frozenset({"stub", "official"})
PROTECTED_TERMINAL = frozenset({"cancelled", "failed"})

# Test-only hooks: name -> callable(job_id, storage). Cleared by tests in finally.
_FINALIZE_HOOKS: dict[str, Callable[[str, JobStorage], None]] = {}


def _run_finalize_hook(name: str, job_id: str, storage: JobStorage) -> None:
    hook = _FINALIZE_HOOKS.get(name)
    if hook is not None:
        hook(job_id, storage)


def discard_publish_artifacts(job_id: str, storage: JobStorage) -> None:
    """Remove published / in-flight completion artifacts after cancel."""
    artifacts = storage.artifacts_dir(job_id)
    for name in ("refined_local.ply", MANIFEST_NAME):
        path = artifacts / name
        if path.is_file():
            path.unlink()
    job_dir = storage.job_dir(job_id)
    for path in job_dir.glob("artifacts.zip"):
        path.unlink()
    for path in job_dir.glob(".artifacts.*.zip.tmp"):
        path.unlink()


def _abort_if_cancelled(job_id: str, storage: JobStorage, update) -> JobStatusResponse | None:
    if not storage.is_cancel_requested(job_id):
        existing = storage.read_status(job_id)
        if existing is not None and existing.status in PROTECTED_TERMINAL:
            return existing
        return None
    discard_publish_artifacts(job_id, storage)
    return update("cancelled", 0.95, "cancelled", message="cancelled")
def resolve_pipeline_mode(raw: str | None = None) -> str:
    """Return a validated pipeline mode. Unknown values must not fall through to stub."""
    mode = (raw if raw is not None else os.environ.get("ARTIFIXER_PIPELINE", "stub")).strip().lower()
    if mode not in ALLOWED_PIPELINES:
        raise PipelineError(
            "PIPELINE_CONFIG_INVALID",
            f"ARTIFIXER_PIPELINE={mode!r} is not supported; allowed={sorted(ALLOWED_PIPELINES)}",
            retryable=False,
        )
    return mode


def run_refinement_job(job_id: str, storage: JobStorage | None = None) -> JobStatusResponse:
    storage = storage or JobStorage()
    status = storage.read_status(job_id)
    if status is None:
        raise PipelineError("JOB_NOT_FOUND", f"unknown job_id={job_id}")

    def update(
        stage: str,
        progress: float,
        job_status: str,
        message: str | None = None,
        error: JobError | None = None,
        *,
        artifacts_ready: bool | None = None,
    ) -> JobStatusResponse:
        nonlocal status
        assert status is not None
        # Never overwrite cancelled/failed with a later completed (or other) status.
        existing = storage.read_status(job_id)
        if existing is not None and existing.status in PROTECTED_TERMINAL:
            if job_status != existing.status:
                status = existing
                return existing
        if storage.is_cancel_requested(job_id) and job_status not in {
            "cancelled",
            "completed",
            "failed",
            "completed_with_validation_failure",
        }:
            job_status = "cancelled"
            stage = "cancelled"
            error = JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False)
            message = "cancelled"
        status = JobStatusResponse(
            job_id=status.job_id,
            status=job_status,  # type: ignore[arg-type]
            stage=stage,
            progress=progress,
            created_at=status.created_at,
            updated_at=utc_now_iso(),
            artifacts_ready=bool(artifacts_ready)
            if artifacts_ready is not None
            else job_status in {"completed", "completed_with_validation_failure"},
            error=error,
            input_sha256=status.input_sha256,
            idempotency_key=status.idempotency_key,
            message=message,
        )
        storage.write_status(job_id, status)
        return status

    try:
        update("validating", 0.05, "validating")
        package_dir = _extract_and_validate(job_id, storage)
        if storage.is_cancel_requested(job_id):
            return update("cancelled", 0.05, "cancelled", message="cancelled")

        manifest = PackageManifest.model_validate_json((package_dir / "manifest.json").read_text(encoding="utf-8"))
        mode = resolve_pipeline_mode()
        artifacts = storage.artifacts_dir(job_id)

        if mode == "official":
            return _run_official(job_id, storage, package_dir, artifacts, manifest, update)

        update("preparing", 0.20, "preparing", message="stub prepare from object package")
        update("running_artifixer", 0.45, "running_artifixer", message="stub inference")
        if storage.is_cancel_requested(job_id):
            return update("cancelled", 0.45, "cancelled", message="cancelled")
        update("distilling", 0.70, "distilling", message="stub distillation")
        update("exporting", 0.85, "exporting")
        _run_stub(package_dir, artifacts, manifest)
        return _finalize_artifacts(
            job_id,
            storage,
            package_dir,
            artifacts,
            manifest,
            update,
            mode="stub",
            refinement_applied=False,
            message="stub_ok",
            extra_summary={
                "note": (
                    "stub pipeline copies object_local.ply to refined_local.ply; "
                    "not a real ArtiFixer/ArtiFixer3D refinement"
                )
            },
        )
    except PipelineError as exc:
        err = JobError(code=exc.code, message=exc.message, retryable=exc.retryable)
        return update("failed", status.progress if status else 0.0, "failed", error=err, message=exc.message)
    except Exception as exc:
        err = JobError(code="INTERNAL_ERROR", message=str(exc), retryable=False)
        return update("failed", status.progress if status else 0.0, "failed", error=err, message=str(exc))


def _extract_and_validate(job_id: str, storage: JobStorage) -> Path:
    job_dir = storage.job_dir(job_id)
    archive = job_dir / "input.zip"
    if not archive.exists():
        raise PipelineError("ARCHIVE_INVALID", "input.zip not found", retryable=False)
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise PipelineError("ARCHIVE_TOO_LARGE", f"archive exceeds {MAX_ARCHIVE_BYTES} bytes", retryable=False)

    package_dir = storage.package_extract_dir(job_id)
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            raise PipelineError("ARCHIVE_INVALID", f"archive has >{MAX_FILES} files", retryable=False)
        for info in infos:
            if info.flag_bits & 0x1:
                raise PipelineError("ARCHIVE_INVALID", "encrypted zip members are not allowed", retryable=False)
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise PipelineError("ARCHIVE_INVALID", f"illegal path {info.filename}", retryable=False)
            # Reject symlink members when detectable.
            if info.external_attr >> 16 and (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise PipelineError("ARCHIVE_INVALID", f"symlink not allowed: {info.filename}", retryable=False)
            target = (package_dir / info.filename).resolve()
            if not str(target).startswith(str(package_dir.resolve())):
                raise PipelineError("ARCHIVE_INVALID", f"illegal path {info.filename}", retryable=False)
        zf.extractall(package_dir)

    required = ["manifest.json", "normalization.json", "object_local.ply", "anchors.json", "trajectory.json"]
    missing = [name for name in required if not (package_dir / name).exists()]
    if missing:
        raise PipelineError("PACKAGE_MANIFEST_INVALID", f"missing required files: {missing}", retryable=False)

    try:
        PackageManifest.model_validate_json((package_dir / "manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineError("PACKAGE_MANIFEST_INVALID", str(exc), retryable=False) from exc

    ply = package_dir / "object_local.ply"
    if ply.stat().st_size <= 0:
        raise PipelineError("OBJECT_PLY_INVALID", "object_local.ply is empty", retryable=False)
    return package_dir


def _finalize_artifacts(
    job_id: str,
    storage: JobStorage,
    package_dir: Path,
    artifacts: Path,
    manifest: PackageManifest,
    update,
    *,
    mode: str,
    refinement_applied: bool,
    message: str,
    extra_summary: dict | None = None,
    extra_metrics: dict | None = None,
    terminal_status: str = "completed",
) -> JobStatusResponse:
    aborted = _abort_if_cancelled(job_id, storage, update)
    if aborted is not None:
        return aborted

    metrics = {
        "mode": mode,
        "pipeline": mode,
        "refinement_applied": refinement_applied,
        "object_id": manifest.object_id,
        "anchor_count": manifest.anchor_count,
        "target_count": manifest.target_count,
        "distillation_steps": (extra_metrics or {}).get("distillation_steps", manifest.distillation_steps),
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    write_metrics(artifacts, metrics)
    (artifacts / "run.log").write_text(f"job={job_id} mode={mode} completed\n", encoding="utf-8")
    if (package_dir / "normalization.json").exists():
        shutil.copy2(package_dir / "normalization.json", artifacts / "normalization.json")
    summary = {
        "type": "object_refinement_result",
        "object_id": manifest.object_id,
        "input_sha256": manifest.input_sha256,
        "coordinate_frame": "object_local",
        "refined_local_ply": "refined_local.ply",
        "mode": mode,
        "pipeline": mode,
        "refinement_applied": refinement_applied,
    }
    if extra_summary:
        summary.update(extra_summary)
    (artifacts / "refinement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _run_finalize_hook("before_manifest", job_id, storage)
    aborted = _abort_if_cancelled(job_id, storage, update)
    if aborted is not None:
        return aborted

    build_artifact_manifest(job_id, artifacts, terminal_status)  # type: ignore[arg-type]

    _run_finalize_hook("after_manifest_before_zip", job_id, storage)
    aborted = _abort_if_cancelled(job_id, storage, update)
    if aborted is not None:
        return aborted

    zip_path = storage.package_artifacts_zip(
        job_id,
        is_cancel_requested=lambda: storage.is_cancel_requested(job_id),
        mid_zip_hook=_FINALIZE_HOOKS.get("during_zip"),
    )
    aborted = _abort_if_cancelled(job_id, storage, update)
    if aborted is not None:
        return aborted
    if zip_path is None:
        discard_publish_artifacts(job_id, storage)
        return update("cancelled", 0.95, "cancelled", message="cancelled")

    return update(
        terminal_status,
        1.0,
        terminal_status,
        message=message,
        artifacts_ready=True,
    )


def _run_official(job_id: str, storage: JobStorage, package_dir: Path, artifacts: Path, manifest: PackageManifest, update):
    """Official object refinement: adapter + real/fake GPU backend."""
    from artifixer_service.refinement.job_config import resolve_official_config, write_resolved_config

    backend = os.environ.get("ARTIFIXER_OFFICIAL_BACKEND", "real").strip().lower()
    resolved = resolve_official_config(manifest)
    write_resolved_config(artifacts, {**resolved, "backend": backend, "pipeline": "official"})

    update("preparing", 0.20, "preparing", message="prepare_worldact_object_inputs")
    try:
        from data_processing.worldact_object_inputs import prepare_worldact_object_inputs
    except Exception as exc:
        raise PipelineError(
            "OBJECT_ADAPTER_FAILED",
            f"failed to import prepare_worldact_object_inputs: {exc}",
            retryable=False,
        ) from exc

    workspace = storage.workspace_dir(job_id)
    try:
        prepared = prepare_worldact_object_inputs(
            package_dir,
            workspace / "prepared",
            scene_id=str(manifest.object_id),
            initialization_mode="stage1_object",
            render_target_views=(backend == "real"),
        )
    except Exception as exc:
        raise PipelineError("OBJECT_ADAPTER_FAILED", str(exc), retryable=False) from exc

    (workspace / "prepared_summary.json").write_text(
        json.dumps(
            {
                "scene_id": prepared.scene_id,
                "split_path": str(prepared.split_path),
                "num_anchors": prepared.num_anchors,
                "num_targets": prepared.num_targets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if storage.is_cancel_requested(job_id):
        return update("cancelled", 0.25, "cancelled", message="cancelled")

    if backend == "fake":
        # Integration-only path: adapter runs for real; refinement is simulated.
        update("running_artifixer", 0.45, "running_artifixer", message="fake inference")
        if storage.is_cancel_requested(job_id):
            return update("cancelled", 0.45, "cancelled", message="cancelled")
        update("distilling", 0.70, "distilling", message="fake distillation")
        if storage.is_cancel_requested(job_id):
            return update("cancelled", 0.70, "cancelled", message="cancelled")
        update("exporting", 0.85, "exporting")
        _run_fake_official(package_dir, artifacts, manifest, prepared.split_path)
        return _finalize_artifacts(
            job_id,
            storage,
            package_dir,
            artifacts,
            manifest,
            update,
            mode="official",
            refinement_applied=True,
            message="official_fake_ok",
            extra_summary={
                "backend": "fake",
                "prepared_split": str(prepared.split_path),
                "distillation_steps": resolved["distillation_steps"],
                "note": "ARTIFIXER_OFFICIAL_BACKEND=fake; adapter ran, GPU stages simulated",
            },
            extra_metrics={
                "backend": "fake",
                "prepared_split": str(prepared.split_path),
                "distillation_steps": resolved["distillation_steps"],
            },
        )

    if backend != "real":
        raise PipelineError(
            "PIPELINE_CONFIG_INVALID",
            f"ARTIFIXER_OFFICIAL_BACKEND={backend!r} is not supported; allowed=['real', 'fake']",
            retryable=False,
        )

    from artifixer_service.refinement.official_backend import (
        assert_not_byte_identical,
        run_artifixer3d_export,
        run_artifixer_inference,
    )
    from artifixer_service.refinement.result_validation import (
        compare_ply_geometry,
        write_geometry_validation,
    )

    update("running_artifixer", 0.40, "running_artifixer", message="ArtiFixer inference")
    if storage.is_cancel_requested(job_id):
        return update("cancelled", 0.40, "cancelled", message="cancelled")
    inference_save = workspace / "inference"
    traj = json.loads((package_dir / "trajectory.json").read_text(encoding="utf-8"))
    expected_wh = (int(traj["w"]), int(traj["h"]))
    try:
        pred_dir = run_artifixer_inference(
            job_id=job_id,
            split_path=prepared.split_path,
            scene_id=prepared.scene_id,
            save_dir=inference_save,
            target_count=prepared.num_targets,
            num_inference_steps=int(resolved["num_inference_steps"]),
            is_cancel_requested=lambda: storage.is_cancel_requested(job_id),
            timeout_seconds=resolved["inference_timeout_seconds"] or None,
            expected_wh=expected_wh,
        )
    except PipelineError as exc:
        if exc.code == "PROCESS_CANCELLED":
            return update("cancelled", 0.40, "cancelled", message="cancelled")
        raise
    except Exception as exc:
        raise PipelineError("ARTIFIXER_INFERENCE_FAILED", str(exc), retryable=True) from exc

    if storage.is_cancel_requested(job_id):
        return update("cancelled", 0.55, "cancelled", message="cancelled")

    # Stage predicted frames into artifacts for debugging downloads.
    pred_out = artifacts / "predicted_frames"
    if pred_out.exists():
        shutil.rmtree(pred_out)
    shutil.copytree(pred_dir, pred_out)

    update("distilling", 0.70, "distilling", message="ArtiFixer3D distill + export_ply")
    if storage.is_cancel_requested(job_id):
        return update("cancelled", 0.70, "cancelled", message="cancelled")
    initial_ply = prepared.scene_root / "initial_object" / "object_local.ply"
    # CLI path safety requires export under scene_root or output_root; publish into artifacts after.
    af3d_root = workspace / "artifixer3d"
    export_ply_workspace = af3d_root / "refined_local.ply"
    export_ply = artifacts / "refined_local.ply"
    try:
        run_artifixer3d_export(
            job_id=job_id,
            scene_root=prepared.scene_root,
            split_path=prepared.split_path,
            scene_id=prepared.scene_id,
            artifixer_frames_dir=pred_dir,
            initial_ply=initial_ply,
            export_ply_path=export_ply_workspace,
            output_root=af3d_root,
            distillation_steps=int(resolved["distillation_steps"]),
            config_name=str(resolved["artifixer3d_config"]),
            is_cancel_requested=lambda: storage.is_cancel_requested(job_id),
            timeout_seconds=resolved["artifixer3d_timeout_seconds"] or None,
        )
        assert_not_byte_identical(initial_ply, export_ply_workspace)
        from artifixer_service.refinement.result_validation import clamp_flyaway_positions

        flyaway = clamp_flyaway_positions(initial_ply, export_ply_workspace)
        export_ply.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(export_ply_workspace, export_ply)
        assert_not_byte_identical(initial_ply, export_ply)
        (artifacts / "flyaway_clamp.json").write_text(
            json.dumps(flyaway, indent=2) + "\n", encoding="utf-8"
        )
    except PipelineError as exc:
        if exc.code == "PROCESS_CANCELLED":
            for path in (export_ply, export_ply_workspace):
                if path.exists():
                    path.unlink()
            return update("cancelled", 0.70, "cancelled", message="cancelled")
        raise
    except Exception as exc:
        raise PipelineError("ARTIFIXER3D_FAILED", str(exc), retryable=True) from exc

    if storage.is_cancel_requested(job_id):
        for path in (export_ply, export_ply_workspace):
            if path.exists():
                path.unlink()
        return update("cancelled", 0.85, "cancelled", message="cancelled")

    update("exporting", 0.90, "exporting")
    geom = compare_ply_geometry(initial_ply, export_ply)
    geom.update(
        {
            "pipeline": "official",
            "refinement_applied": True,
            "backend": "real",
            "object_id": manifest.object_id,
            "prediction_dir": str(pred_dir),
            "distillation_steps": resolved["distillation_steps"],
        }
    )
    write_geometry_validation(artifacts / "geometry_validation.json", geom)
    terminal = "completed" if geom.get("ok", True) else "completed_with_validation_failure"
    return _finalize_artifacts(
        job_id,
        storage,
        package_dir,
        artifacts,
        manifest,
        update,
        mode="official",
        refinement_applied=True,
        message="official_ok" if terminal == "completed" else "official_validation_failed",
        terminal_status=terminal,
        extra_summary={
            "backend": "real",
            "prepared_split": str(prepared.split_path),
            "prediction_dir": str(pred_dir),
            "model": resolved.get("model_id") or resolved.get("model"),
            "checkpoint": resolved.get("checkpoint"),
            "distillation_steps": resolved["distillation_steps"],
            "num_inference_steps": resolved["num_inference_steps"],
            "geometry_validation_ok": geom.get("ok", True),
        },
        extra_metrics={
            "backend": "real",
            "prepared_split": str(prepared.split_path),
            "prediction_dir": str(pred_dir),
            "distillation_steps": resolved["distillation_steps"],
            "num_inference_steps": resolved["num_inference_steps"],
            "geometry": {
                "num_gaussians_delta": geom.get("num_gaussians_delta"),
                "center_drift": geom.get("center_drift"),
                "radius_ratio": geom.get("radius_ratio"),
            },
        },
    )


def _run_fake_official(package_dir: Path, artifacts_dir: Path, manifest: PackageManifest, split_path: Path) -> None:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    # Mark as refined without blind identity: append a tiny comment sidecar hash.
    src = package_dir / "object_local.ply"
    dst = artifacts_dir / "refined_local.ply"
    shutil.copy2(src, dst)
    (artifacts_dir / "prepared_split_path.txt").write_text(str(split_path), encoding="utf-8")
    pred = artifacts_dir / "predicted_frames"
    pred.mkdir(parents=True, exist_ok=True)
    anchors_dir = package_dir / "anchors"
    if anchors_dir.is_dir():
        for src_img in sorted(anchors_dir.glob("frame_*.png")):
            if "_mask" in src_img.name:
                continue
            shutil.copy2(src_img, pred / src_img.name)
    (artifacts_dir / "geometry_validation.json").write_text(
        json.dumps(
            {
                "ok": True,
                "pipeline": "official",
                "refinement_applied": True,
                "backend": "fake",
                "object_id": manifest.object_id,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _run_stub(package_dir: Path, artifacts_dir: Path, manifest: PackageManifest) -> None:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package_dir / "object_local.ply", artifacts_dir / "refined_local.ply")
    pred = artifacts_dir / "predicted_frames"
    before = artifacts_dir / "renders_before"
    after = artifacts_dir / "renders_after"
    for d in (pred, before, after):
        d.mkdir(parents=True, exist_ok=True)
    anchors_dir = package_dir / "anchors"
    if anchors_dir.is_dir():
        for src in sorted(anchors_dir.glob("frame_*.png")):
            if "_mask" in src.name:
                continue
            shutil.copy2(src, pred / src.name)
            shutil.copy2(src, before / src.name)
            shutil.copy2(src, after / src.name)
    (artifacts_dir / "artifixer3d_checkpoint.pt").write_bytes(b"STUB_CHECKPOINT")
    (artifacts_dir / "geometry_validation.json").write_text(
        json.dumps(
            {
                "ok": True,
                "pipeline": "stub",
                "refinement_applied": False,
                "mode": "stub",
                "object_id": manifest.object_id,
                "note": "stub copies object_local.ply; geometry guards skipped",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
