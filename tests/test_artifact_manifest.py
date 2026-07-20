# SPDX-License-Identifier: Apache-2.0
"""Regression tests for artifact_manifest checksum publishing."""

from __future__ import annotations

import json
from pathlib import Path

from artifixer_service.refinement.artifacts import MANIFEST_NAME, build_artifact_manifest, sha256_file


def test_artifact_manifest_excludes_self_and_checksums_validate(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "refined_local.ply").write_bytes(b"ply-data")
    (artifacts / "refinement_summary.json").write_text(
        json.dumps({"pipeline": "stub", "refinement_applied": False}),
        encoding="utf-8",
    )
    nested = artifacts / "predicted_frames"
    nested.mkdir()
    (nested / "frame_000.png").write_bytes(b"\x89PNG")

    manifest = build_artifact_manifest("refine_test", artifacts, "completed")
    assert MANIFEST_NAME not in {f.path for f in manifest.files}
    assert (artifacts / MANIFEST_NAME).is_file()

    # Re-read after write: every listed digest must still match on-disk bytes.
    reloaded = json.loads((artifacts / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert all(entry["path"] != MANIFEST_NAME for entry in reloaded["files"])
    for entry in reloaded["files"]:
        path = artifacts / entry["path"]
        assert path.is_file()
        assert sha256_file(path) == entry["sha256"]


def test_rebuild_manifest_is_stable_for_listed_files(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "a.bin").write_bytes(b"abc")
    first = build_artifact_manifest("j1", artifacts, "completed")
    listed = {f.path: f.sha256 for f in first.files}
    second = build_artifact_manifest("j1", artifacts, "completed")
    assert {f.path: f.sha256 for f in second.files} == listed
