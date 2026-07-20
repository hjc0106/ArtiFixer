# SPDX-License-Identifier: Apache-2.0
"""CPU-side WorldAct PLY geometry checks (no 14B / no default GPU train)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data_processing.worldact_object_inputs import _read_ply_xyz


def _stats(path: Path) -> dict:
    xyz = _read_ply_xyz(path)
    center = xyz.mean(axis=0)
    radius = float(np.linalg.norm(xyz - center, axis=1).max())
    return {"num_gaussians": int(xyz.shape[0]), "center": center, "radius": radius}


def test_ply_roundtrip_geometry(tmp_path: Path):
    ply = tmp_path / "object_local.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n1 0 0\n0 1 0\n",
        encoding="utf-8",
    )
    a = _stats(ply)
    assert a["num_gaussians"] == 3
    assert a["radius"] > 0

    export = tmp_path / "refined_local.ply"
    export.write_text(ply.read_text(encoding="utf-8"), encoding="utf-8")
    b = _stats(export)
    assert a["num_gaussians"] == b["num_gaussians"]
    assert float(np.linalg.norm(a["center"] - b["center"])) < 1e-6
