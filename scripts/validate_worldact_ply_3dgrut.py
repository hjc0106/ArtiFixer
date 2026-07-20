#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate WorldAct object_local.ply <-> 3DGRUT import/export compatibility.

Default mode is CPU-only geometry comparison (no 14B / no training).
Pass --run-train to exercise import_ply + export_ply with a tiny 3DGRUT run
against an adapter-prepared scene.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_processing.worldact_object_inputs import _read_ply_xyz  # noqa: E402


def ply_stats(path: Path) -> dict:
    xyz = _read_ply_xyz(path)
    center = xyz.mean(axis=0)
    radius = float(np.linalg.norm(xyz - center, axis=1).max())
    return {
        "path": str(path),
        "num_gaussians": int(xyz.shape[0]),
        "center": center.tolist(),
        "radius": radius,
        "bbox_min": xyz.min(axis=0).tolist(),
        "bbox_max": xyz.max(axis=0).tolist(),
    }


def compare_stats(a: dict, b: dict, *, max_center_frac: float = 0.05, radius_ratio=(0.5, 2.0)) -> list[str]:
    reasons: list[str] = []
    if a["num_gaussians"] < 1 or b["num_gaussians"] < 1:
        reasons.append("empty gaussian set")
    if a["num_gaussians"] != b["num_gaussians"]:
        reasons.append(f"gaussian count changed {a['num_gaussians']} -> {b['num_gaussians']}")
    center_drift = float(np.linalg.norm(np.asarray(a["center"]) - np.asarray(b["center"])))
    if center_drift > max_center_frac * max(a["radius"], 1e-6):
        reasons.append(f"center drift {center_drift:.6g} exceeds {max_center_frac:.3g} * radius")
    ratio = b["radius"] / max(a["radius"], 1e-6)
    if ratio < radius_ratio[0] or ratio > radius_ratio[1]:
        reasons.append(f"radius ratio {ratio:.6g} outside {radius_ratio}")
    return reasons


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply", type=Path, required=True, help="object_local.ply")
    p.add_argument("--export-ply", type=Path, default=None, help="Optional exported PLY to compare")
    p.add_argument(
        "--run-train",
        action="store_true",
        help="Run a tiny 3DGRUT import_ply/export_ply smoke (requires CUDA + prepared scene).",
    )
    p.add_argument(
        "--init-export-only",
        action="store_true",
        help="With --run-train: import_ply + export_ply without optimization (avoids train CUDA issues).",
    )
    p.add_argument(
        "--config-name",
        default="apps/colmap_3dgut_sparse_mcmc_lpips",
        help="3DGRUT Hydra config for --run-train",
    )
    p.add_argument("--package-dir", type=Path, default=None, help="object_package for --run-train")
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--steps", type=int, default=10)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stats_in = ply_stats(args.ply)
    report: dict = {"input": stats_in, "ok": True, "reasons": []}

    if args.export_ply is not None:
        stats_out = ply_stats(args.export_ply)
        report["export"] = stats_out
        report["reasons"] = compare_stats(stats_in, stats_out)
        report["ok"] = not report["reasons"]

    if args.run_train:
        if args.package_dir is None or args.work_dir is None:
            raise SystemExit("--run-train requires --package-dir and --work-dir")
        from data_processing.worldact_object_inputs import prepare_worldact_object_inputs
        from data_processing import artifixer3d
        from data_processing.threedgrut_training import DEFAULT_THREEDGRUT_CONFIG_DIR, compose_3dgrut_config
        from threedgrut.trainer import Trainer3DGRUT
        from threedgrut.export.ply_exporter import PLYExporter

        prepared = prepare_worldact_object_inputs(args.package_dir, args.work_dir / "prepared")
        initial = prepared.scene_root / "initial_object" / "object_local.ply"
        sanitized = prepared.scene_root / "initial_object" / "object_local_normalized.ply"
        artifixer3d.sanitize_gaussian_ply_for_3dgrut(initial, sanitized)
        report["ply_sanitize"] = {"path": str(sanitized)}
        initial = sanitized
        export_path = prepared.scene_root / "artifixer3d" / "refined_local.ply"
        pred_dir = args.work_dir / "fake_pred"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(prepared.num_targets + prepared.num_anchors):
            src = prepared.scene_root / "images" / f"{idx:05d}.png"
            dst = pred_dir / f"{idx:05d}.png"
            if not dst.exists():
                dst.write_bytes(src.read_bytes())

        if args.init_export_only:
            import torch

            scene = artifixer3d.load_prepared_scene(prepared.scene_root, prepared.split_path, prepared.scene_id)
            paths = artifixer3d.artifixer3d_paths(scene, prepared.scene_root / "artifixer3d", None, args.steps)
            artifixer3d.materialize_distillation_input(scene, paths, pred_dir)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            overrides = [
                f"path={paths.distillation_input_dir}",
                f"out_dir={paths.run_root}",
                f"selected_indices_file={paths.distillation_selected_indices_path}",
                f"image_path_override={paths.override_image_dir.name}",
                "test_last=False",
                "export_ingp.enabled=False",
                f"experiment_name='{scene.scene_id}'",
                "n_iterations=1",
                "use_wandb=False",
                "import_ply.enabled=True",
                f"import_ply.path={initial}",
                "resume=",
            ]
            conf = compose_3dgrut_config(
                args.config_name,
                overrides,
                DEFAULT_THREEDGRUT_CONFIG_DIR,
            )
            trainer = Trainer3DGRUT(conf)
            # Stage-2 acceptance: at least one camera forward render succeeds.
            batch = next(iter(trainer.train_dataloader))
            gpu_batch = trainer.train_dataset.get_gpu_batch_with_intrinsics(batch)
            with torch.no_grad():
                outputs = trainer.model(gpu_batch, train=False, frame_id=0)
            pred = outputs.get("pred_rgb") if isinstance(outputs, dict) else None
            if pred is None:
                report["reasons"].append("forward render missing pred_rgb")
            else:
                rgb = pred.detach().float().cpu()
                report["forward_render"] = {
                    "shape": list(rgb.shape),
                    "mean": float(rgb.mean()),
                    "std": float(rgb.std()),
                    "min": float(rgb.min()),
                    "max": float(rgb.max()),
                }
                if float(rgb.std()) < 1e-6:
                    report["reasons"].append("forward render is constant (likely blank)")
            PLYExporter().export(trainer.model, export_path, dataset=trainer.train_dataset, conf=conf)
            artifixer3d.validate_exported_ply(export_path)
        else:
            ns = argparse.Namespace(
                scene_root=prepared.scene_root,
                split_path=prepared.split_path,
                scene_id=prepared.scene_id,
                artifixer_frames_dir=pred_dir,
                output_root=prepared.scene_root / "artifixer3d",
                artifixer3d_plus_inference_split_path=None,
                render_trajectory_path=None,
                base_checkpoint=None,
                initial_ply=initial,
                export_ply_path=export_path,
                artifixer3d_steps=args.steps,
                config_name=args.config_name,
                phases="distill",
                replace=True,
                use_wandb=False,
            )
            artifixer3d.run_artifixer3d(ns)

        stats_out = ply_stats(export_path)
        report["export"] = stats_out
        report["reasons"].extend(compare_stats(stats_in, stats_out))
        report["export_path"] = str(export_path)

        try:
            sys.path.insert(0, str(_ROOT / "worldact"))
            from worldact.data.gaussians import GaussianScene

            scene = GaussianScene.from_ply(export_path)
            report["worldact_reload"] = {"num_gaussians": int(scene.num_gaussians)}
            if scene.num_gaussians < 1:
                report["reasons"].append("WorldAct reload produced zero gaussians")
        except Exception as exc:  # pragma: no cover - environment dependent
            report["worldact_reload_error"] = str(exc)

        report["ok"] = not report["reasons"]

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
