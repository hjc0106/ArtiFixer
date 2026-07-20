# SPDX-License-Identifier: Apache-2.0
"""Post-refinement validation before publishing completed status."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from artifixer_service.refinement.errors import PipelineError


def flyaway_disp_factor() -> float:
    """Max per-gaussian displacement vs initial cloud radius before snap-back."""
    return float(os.environ.get("ARTIFIXER_FLYAWAY_DISP_FACTOR", "0.5"))


def clamp_flyaway_positions(
    initial_ply: Path,
    refined_ply: Path,
    *,
    max_disp_radius_factor: float | None = None,
) -> dict[str, Any]:
    """Snap refined XYZ back to the initial pose when a gaussian flies away.

    Short ArtiFixer3D runs (and occasionally longer ones) can eject a minority of
    gaussians to huge coordinates while opacity/scale/SH still refine usefully.
    Snapping those means keeps geometry validation / WorldAct import stable.
    """
    from plyfile import PlyData, PlyElement

    factor = flyaway_disp_factor() if max_disp_radius_factor is None else float(max_disp_radius_factor)
    initial_ply = Path(initial_ply)
    refined_ply = Path(refined_ply)
    init = PlyData.read(str(initial_ply))
    refined = PlyData.read(str(refined_ply))
    # Copy vertex tables — in-place mutation of mmap-backed plyfile data can SIGBUS on NFS.
    iv = init["vertex"].data.copy()
    rv = refined["vertex"].data.copy()
    if len(iv) != len(rv):
        raise PipelineError(
            "PLY_EXPORT_FAILED",
            f"flyaway clamp requires equal gaussian counts: init={len(iv)} refined={len(rv)}",
            retryable=False,
        )
    ax = np.stack([iv["x"], iv["y"], iv["z"]], axis=1).astype(np.float64)
    bx = np.stack([rv["x"], rv["y"], rv["z"]], axis=1).astype(np.float64)
    center = ax.mean(axis=0)
    radius = float(np.linalg.norm(ax - center, axis=1).max()) if len(ax) else 0.0
    radius = max(radius, 1e-8)
    disp = np.linalg.norm(bx - ax, axis=1)
    mask = disp > (factor * radius)
    clamped = int(mask.sum())
    if clamped:
        bx = bx.copy()
        bx[mask] = ax[mask]
        rv["x"] = bx[:, 0]
        rv["y"] = bx[:, 1]
        rv["z"] = bx[:, 2]
        tmp = refined_ply.with_suffix(refined_ply.suffix + ".tmp")
        PlyData([PlyElement.describe(rv, "vertex")], text=False).write(str(tmp))
        os.replace(tmp, refined_ply)
    return {
        "clamped_gaussians": clamped,
        "total_gaussians": int(len(ax)),
        "max_disp_radius_factor": factor,
        "initial_radius": radius,
        "max_displacement_before": float(disp.max()) if len(disp) else 0.0,
    }


def _ply_xyz_stats(path: Path) -> dict[str, Any]:
    try:
        from plyfile import PlyData

        ply = PlyData.read(str(path))
        vertex = ply["vertex"]
        xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
        opacity = np.asarray(vertex["opacity"], dtype=np.float64) if "opacity" in vertex.data.dtype.names else None
        scales = []
        for name in ("scale_0", "scale_1", "scale_2"):
            if name in vertex.data.dtype.names:
                scales.append(np.asarray(vertex[name], dtype=np.float64))
        center = xyz.mean(axis=0)
        radius = float(np.linalg.norm(xyz - center, axis=1).max()) if len(xyz) else 0.0
        out: dict[str, Any] = {
            "num_gaussians": int(xyz.shape[0]),
            "center": center.tolist(),
            "radius": radius,
            "readable_3dgrut": True,
        }
        if opacity is not None and opacity.size:
            out["opacity_min"] = float(opacity.min())
            out["opacity_max"] = float(opacity.max())
        if scales:
            stacked = np.stack(scales, axis=1)
            out["scale_min"] = float(stacked.min())
            out["scale_max"] = float(stacked.max())
        return out
    except Exception as exc:
        raise PipelineError("PLY_EXPORT_FAILED", f"cannot read PLY {path}: {exc}", retryable=False) from exc


def validate_prediction_layout(
    pred_dir: Path,
    *,
    target_count: int,
    expected_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Require exactly target_count frames named 00000.png .. contiguous (no extras)."""
    pred_dir = Path(pred_dir)
    expected = [f"{i:05d}.png" for i in range(target_count)]
    expected_set = set(expected)
    found = sorted(p.name for p in pred_dir.glob("*.png"))
    found_set = set(found)
    missing = [name for name in expected if name not in found_set]
    extras = [name for name in found if name not in expected_set]
    if missing or extras or len(found) != target_count:
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"prediction layout invalid: expected exact {expected}; "
            f"missing={missing[:10]} extras={extras[:10]} count={len(found)}",
            retryable=False,
        )
    sizes = set()
    for name in expected:
        path = pred_dir / name
        with Image.open(path) as image:
            sizes.add(image.size)  # (w, h)
    if len(sizes) != 1:
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"inconsistent prediction resolutions: {sorted(sizes)}",
            retryable=False,
        )
    wh = next(iter(sizes))
    if expected_wh is not None and wh != expected_wh:
        raise PipelineError(
            "ARTIFIXER_INFERENCE_FAILED",
            f"prediction resolution {wh} != trajectory {expected_wh}",
            retryable=False,
        )
    return {
        "target_count": target_count,
        "frame_names": expected,
        "resolution_wh": list(wh),
        "extra_pngs": [],
    }


def compare_ply_geometry(input_ply: Path, refined_ply: Path) -> dict[str, Any]:
    before = _ply_xyz_stats(input_ply)
    after = _ply_xyz_stats(refined_ply)
    center_a = np.asarray(before["center"], dtype=np.float64)
    center_b = np.asarray(after["center"], dtype=np.float64)
    drift = float(np.linalg.norm(center_b - center_a))
    r0 = float(before["radius"]) or 1e-8
    r1 = float(after["radius"])
    report = {
        "input": before,
        "refined": after,
        "num_gaussians_delta": int(after["num_gaussians"]) - int(before["num_gaussians"]),
        "center_drift": drift,
        "radius_ratio": r1 / r0,
        "ok": True,
        "reasons": [],
    }
    if after["num_gaussians"] < 1:
        report["ok"] = False
        report["reasons"].append("refined PLY has zero gaussians")
    if drift > max(2.0 * r0, 1.0):
        report["ok"] = False
        report["reasons"].append(f"center drift too large: {drift:.4f}")
    if not (0.25 <= report["radius_ratio"] <= 4.0):
        report["ok"] = False
        report["reasons"].append(f"radius ratio out of range: {report['radius_ratio']:.4f}")
    # WorldAct reload (optional).
    try:
        import sys
        from pathlib import Path as P

        root = P(__file__).resolve().parents[2]
        worldact = root / "worldact"
        if str(worldact) not in sys.path:
            sys.path.insert(0, str(worldact))
        from worldact.data.gaussians import GaussianScene

        scene = GaussianScene.from_ply(refined_ply)
        report["worldact_reload_num_gaussians"] = int(scene.num_gaussians)
        if scene.num_gaussians < 1:
            report["ok"] = False
            report["reasons"].append("WorldAct reload produced zero gaussians")
    except Exception as exc:  # pragma: no cover - optional dependency
        report["worldact_reload_error"] = str(exc)
    return report


def write_geometry_validation(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
