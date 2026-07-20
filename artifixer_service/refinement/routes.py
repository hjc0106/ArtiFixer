# SPDX-License-Identifier: Apache-2.0
"""FastAPI routes for WorldAct object refinement Jobs."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from artifixer_service.refinement.artifacts import sha256_file
from artifixer_service.refinement.contracts import (
    ArtifactManifest,
    ArtifactsResponse,
    JobCreateResponse,
    JobError,
    JobStatusResponse,
    PackageManifest,
    utc_now_iso,
)
from artifixer_service.refinement.pipeline import run_refinement_job
from artifixer_service.refinement.queue import JobQueue, build_queue
from artifixer_service.refinement.storage import JobStorage, new_job_id

router = APIRouter()
security = HTTPBearer(auto_error=False)

_storage: JobStorage | None = None
_queue: JobQueue | None = None


def get_storage() -> JobStorage:
    global _storage
    if _storage is None:
        _storage = JobStorage()
    return _storage


def get_queue() -> JobQueue:
    global _queue
    if _queue is None:
        _queue = build_queue()
    return _queue


def reset_runtime(storage: JobStorage | None = None, queue: JobQueue | None = None) -> None:
    global _storage, _queue
    _storage = storage if storage is not None else JobStorage()
    _queue = queue if queue is not None else build_queue()


def require_bearer(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> None:
    expected = os.environ.get("ARTIFIXER_SERVICE_TOKEN")
    if not expected:
        return
    if credentials is None or credentials.credentials != expected:
        raise HTTPException(status_code=401, detail="unauthorized")


@router.post("/v1/refinement-jobs", response_model=JobCreateResponse, dependencies=[Depends(require_bearer)])
async def create_refinement_job(
    archive: UploadFile = File(...),
    manifest: str | None = Form(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    storage: JobStorage = Depends(get_storage),
    queue: JobQueue = Depends(get_queue),
) -> JobCreateResponse:
    raw = await archive.read()
    max_bytes = int(os.environ.get("ARTIFIXER_MAX_ARCHIVE_BYTES", str(2_000_000_000)))
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail="ARCHIVE_TOO_LARGE")

    try:
        archive_manifest = _manifest_from_zip_bytes(raw)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ARCHIVE_INVALID: {exc}") from exc

    if manifest:
        try:
            form_manifest = PackageManifest.model_validate_json(manifest)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid manifest: {exc}") from exc
        if form_manifest.input_sha256 != archive_manifest.input_sha256:
            raise HTTPException(
                status_code=400,
                detail="PACKAGE_CHECKSUM_MISMATCH: form manifest input_sha256 != archive",
            )
        if form_manifest.object_id != archive_manifest.object_id:
            raise HTTPException(
                status_code=400,
                detail="PACKAGE_MANIFEST_INVALID: form manifest object_id != archive",
            )

    if idempotency_key:
        existing_id = storage.find_by_idempotency(idempotency_key)
        if existing_id:
            existing = storage.read_status(existing_id)
            if existing is not None:
                if existing.input_sha256 and existing.input_sha256 != archive_manifest.input_sha256:
                    raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT")
                return JobCreateResponse(
                    job_id=existing.job_id,
                    status=existing.status,
                    created_at=existing.created_at,
                )

    job_id = new_job_id()
    storage.save_upload(job_id, raw, filename="input.zip")
    created_at = utc_now_iso()
    status = JobStatusResponse(
        job_id=job_id,
        status="queued",
        stage="queued",
        progress=0.0,
        created_at=created_at,
        updated_at=created_at,
        artifacts_ready=False,
        input_sha256=archive_manifest.input_sha256,
        idempotency_key=idempotency_key,
        message="queued",
    )
    storage.write_status(job_id, status)
    queue.enqueue(run_refinement_job, job_id, storage)
    return JobCreateResponse(job_id=job_id, status="queued", created_at=created_at)


@router.get(
    "/v1/refinement-jobs/{job_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_bearer)],
)
def get_refinement_job(job_id: str, storage: JobStorage = Depends(get_storage)) -> JobStatusResponse:
    status = storage.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    return status


@router.get(
    "/v1/refinement-jobs/{job_id}/artifacts",
    response_model=ArtifactsResponse,
    dependencies=[Depends(require_bearer)],
)
def get_refinement_artifacts(job_id: str, storage: JobStorage = Depends(get_storage)) -> ArtifactsResponse:
    status = storage.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    if status.status not in {"completed", "completed_with_validation_failure"}:
        raise HTTPException(status_code=409, detail=f"artifacts not ready; status={status.status}")
    zip_path = storage.job_dir(job_id) / "artifacts.zip"
    if not zip_path.exists():
        zip_path = storage.package_artifacts_zip(job_id)
    manifest_path = storage.artifacts_dir(job_id) / "artifact_manifest.json"
    artifact_manifest = None
    if manifest_path.exists():
        artifact_manifest = ArtifactManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    return ArtifactsResponse(
        job_id=job_id,
        status=status.status,
        download_url=f"/v1/refinement-jobs/{job_id}/artifacts/download",
        checksum=sha256_file(zip_path),
        manifest=artifact_manifest,
    )


@router.get("/v1/refinement-jobs/{job_id}/artifacts/download", dependencies=[Depends(require_bearer)])
def download_refinement_artifacts(job_id: str, storage: JobStorage = Depends(get_storage)):
    status = storage.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    zip_path = storage.job_dir(job_id) / "artifacts.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="artifacts zip missing")
    return FileResponse(zip_path, filename=f"{job_id}_artifacts.zip", media_type="application/zip")


@router.delete(
    "/v1/refinement-jobs/{job_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_bearer)],
)
def cancel_refinement_job(job_id: str, storage: JobStorage = Depends(get_storage)) -> JobStatusResponse:
    status = storage.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    if status.status in {"completed", "failed", "cancelled", "completed_with_validation_failure"}:
        return status
    storage.request_cancel(job_id)
    from artifixer_service.refinement.process_runner import kill_job_process

    kill_job_process(job_id)
    cancelled = JobStatusResponse(
        job_id=status.job_id,
        status="cancelled",
        stage="cancelled",
        progress=status.progress,
        created_at=status.created_at,
        updated_at=utc_now_iso(),
        artifacts_ready=False,
        error=JobError(code="PROCESS_CANCELLED", message="cancelled by client", retryable=False),
        input_sha256=status.input_sha256,
        idempotency_key=status.idempotency_key,
        message="cancelled",
    )
    storage.write_status(job_id, cancelled)
    return cancelled


def _manifest_from_zip_bytes(raw: bytes) -> PackageManifest:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
            if "manifest.json" not in names:
                raise HTTPException(status_code=400, detail="ARCHIVE_INVALID: missing manifest.json")
            payload = zf.read("manifest.json")
    except HTTPException:
        raise
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="ARCHIVE_INVALID: not a zip") from exc
    try:
        return PackageManifest.model_validate_json(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PACKAGE_MANIFEST_INVALID: {exc}") from exc
