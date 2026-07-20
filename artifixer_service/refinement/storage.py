# SPDX-License-Identifier: Apache-2.0
"""Filesystem Job store under ARTIFIXER_JOB_ROOT (default /outputs/refinement-jobs)."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from artifixer_service.refinement.contracts import JobStatusResponse, utc_now_iso


def data_root() -> Path:
    return Path(os.environ.get("ARTIFIXER_JOB_ROOT", os.environ.get("ARTIFIXER_DATA_ROOT", "/outputs/refinement-jobs")))


class JobStorage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else data_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "index.json"
        if not self.meta_path.exists():
            self._write_index({})

    def job_dir(self, job_id: str) -> Path:
        path = self.root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_upload(self, job_id: str, archive_bytes: bytes, filename: str = "input.zip") -> Path:
        archive_path = self.job_dir(job_id) / filename
        archive_path.write_bytes(archive_bytes)
        return archive_path

    def write_status(self, job_id: str, status: JobStatusResponse) -> None:
        (self.job_dir(job_id) / "status.json").write_text(status.model_dump_json(indent=2), encoding="utf-8")
        index = self._read_index()
        index[job_id] = status.model_dump()
        if status.idempotency_key:
            idem = index.setdefault("_idempotency", {})
            idem[status.idempotency_key] = job_id
        cancel = index.setdefault("_cancel_requested", {})
        if status.status == "cancelled":
            cancel[job_id] = True
        self._write_index(index)

    def read_status(self, job_id: str) -> JobStatusResponse | None:
        path = self.job_dir(job_id) / "status.json"
        if not path.exists():
            return None
        return JobStatusResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def find_by_idempotency(self, key: str) -> str | None:
        return (self._read_index().get("_idempotency") or {}).get(key)

    def request_cancel(self, job_id: str) -> None:
        index = self._read_index()
        cancel = index.setdefault("_cancel_requested", {})
        cancel[job_id] = True
        self._write_index(index)

    def is_cancel_requested(self, job_id: str) -> bool:
        return bool((self._read_index().get("_cancel_requested") or {}).get(job_id))

    def artifacts_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def workspace_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "workspace"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def package_extract_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "package"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def package_artifacts_zip(
        self,
        job_id: str,
        *,
        is_cancel_requested: Callable[[], bool] | None = None,
        mid_zip_hook: Callable[[str, "JobStorage"], None] | None = None,
    ) -> Path | None:
        """Build artifacts.zip via a temp file, then atomically replace.

        Returns None if cancel was requested before publish (temp cleaned up).
        """
        artifacts = self.artifacts_dir(job_id)
        out = self.job_dir(job_id) / "artifacts.zip"
        tmp = self.job_dir(job_id) / f".artifacts.{os.getpid()}.zip.tmp"
        if tmp.exists():
            tmp.unlink()
        try:
            if is_cancel_requested is not None and is_cancel_requested():
                return None
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                members = [p for p in sorted(artifacts.rglob("*")) if p.is_file()]
                for i, path in enumerate(members):
                    if is_cancel_requested is not None and is_cancel_requested():
                        return None
                    if mid_zip_hook is not None and i == max(0, len(members) // 2):
                        mid_zip_hook(job_id, self)
                        if is_cancel_requested is not None and is_cancel_requested():
                            return None
                    zf.write(path, path.relative_to(artifacts).as_posix())
            if is_cancel_requested is not None and is_cancel_requested():
                return None
            os.replace(tmp, out)
            return out
        finally:
            if tmp.exists():
                tmp.unlink()

    def _read_index(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _write_index(self, data: dict[str, Any]) -> None:
        self.meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def new_job_id() -> str:
    stamp = utc_now_iso().replace("-", "").replace(":", "")[:15]
    return f"refine_{stamp}_{secrets.token_hex(2)}"
