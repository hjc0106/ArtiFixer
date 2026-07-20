# SPDX-License-Identifier: Apache-2.0
"""Artifact checksum helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from artifixer_service.refinement.contracts import ArtifactFile, ArtifactManifest, JobStatus, utc_now_iso

MANIFEST_NAME = "artifact_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_artifact_manifest(job_id: str, artifacts_dir: Path, status: JobStatus) -> ArtifactManifest:
    """Write artifact_manifest.json listing checksums of all other artifact files.

    The manifest must not list itself: including a self-checksum requires a second
    write that invalidates the listed digest (checksum mismatch on download).
    """
    artifacts_dir = Path(artifacts_dir)
    files: list[ArtifactFile] = []
    for path in sorted(artifacts_dir.rglob("*")):
        if not path.is_file() or path.name == MANIFEST_NAME:
            continue
        rel = path.relative_to(artifacts_dir).as_posix()
        files.append(ArtifactFile(path=rel, sha256=sha256_file(path), size_bytes=path.stat().st_size))
    manifest = ArtifactManifest(job_id=job_id, status=status, files=files, created_at=utc_now_iso())
    manifest_path = artifacts_dir / MANIFEST_NAME
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return ArtifactManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def write_metrics(artifacts_dir: Path, metrics: dict) -> Path:
    path = Path(artifacts_dir) / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path
