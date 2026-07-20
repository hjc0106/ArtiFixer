# SPDX-License-Identifier: Apache-2.0
"""CLI / path-safety tests for ArtiFixer3D --initial_ply / --export_ply_path."""

from __future__ import annotations

from pathlib import Path

import pytest

from data_processing.artifixer3d import (
    build_ply_init_export_overrides,
    resolve_service_owned_path,
    validate_exported_ply,
)
from data_processing.run_artifixer3d import build_parser


def test_cli_help_lists_ply_flags():
    parser = build_parser()
    help_text = parser.format_help()
    assert "--initial_ply" in help_text
    assert "--export_ply_path" in help_text
    assert "--base_checkpoint" in help_text


def test_service_owned_path_rejects_traversal(tmp_path: Path):
    root = tmp_path / "scene"
    root.mkdir()
    outside = tmp_path / "outside.ply"
    outside.write_bytes(b"ply\n")
    with pytest.raises(ValueError, match="service-owned"):
        resolve_service_owned_path(outside, allowed_roots=[root], label="--initial_ply")

    inside = root / "object_local.ply"
    inside.write_bytes(b"ply\n")
    assert resolve_service_owned_path(inside, allowed_roots=[root], label="--initial_ply") == inside.resolve()


def test_ply_overrides_and_mutual_fields():
    overrides = build_ply_init_export_overrides(
        initial_ply=Path("/ws/object_local.ply"),
        export_ply_path=Path("/ws/refined_local.ply"),
    )
    assert "import_ply.enabled=True" in overrides
    assert "import_ply.path=/ws/object_local.ply" in overrides
    assert "export_ply.enabled=True" in overrides
    assert "export_ply.path=/ws/refined_local.ply" in overrides
    assert "resume=" in overrides


def test_validate_exported_ply(tmp_path: Path):
    missing = tmp_path / "missing.ply"
    with pytest.raises(FileNotFoundError):
        validate_exported_ply(missing)
    empty = tmp_path / "empty.ply"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_exported_ply(empty)
    bad = tmp_path / "bad.ply"
    bad.write_bytes(b"not-a-ply")
    with pytest.raises(ValueError, match="not a PLY"):
        validate_exported_ply(bad)
    ok = tmp_path / "ok.ply"
    ok.write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    validate_exported_ply(ok)
