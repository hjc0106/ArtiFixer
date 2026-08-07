#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
WORLDACT_ROOT = REPO_ROOT / "worldact"
if str(WORLDACT_ROOT) not in sys.path:
    sys.path.insert(0, str(WORLDACT_ROOT))

from worldact.config import default_config, load_config
from worldact.stage1_decomposition.sam3_segmenter import SAM3Segmenter


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_scene_entry(prepared_scene: Path, scene_id: str | None) -> tuple[Path, dict, str]:
    split_path = prepared_scene / "split.json"
    data = json.loads(split_path.read_text())
    scenes = data["test"]
    if scene_id is None:
        if len(scenes) != 1:
            raise ValueError("--scene-id is required when split.json contains multiple scenes")
        scene_id = next(iter(scenes))
    if scene_id not in scenes:
        raise KeyError(f"scene {scene_id!r} not found in {split_path}")
    return split_path, data, scene_id


def load_sam3_config(args: argparse.Namespace):
    overrides = [f"stage1.sam3.device={args.device}", f"stage1.sam3.instance_strategy={args.instance_strategy}"]
    if args.sam3_source_dir is not None:
        overrides.append(f"stage1.sam3.source_dir={args.sam3_source_dir}")
    if args.sam3_checkpoint is not None:
        overrides.append(f"stage1.sam3.checkpoint_path={args.sam3_checkpoint}")
    if args.sam3_confidence is not None:
        overrides.append(f"stage1.sam3.confidence_threshold={args.sam3_confidence}")
    cfg = load_config(args.config, overrides) if args.config is not None else default_config(overrides)
    OmegaConf.resolve(cfg)
    return cfg.stage1.sam3


def image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0


def save_overlay(image: Image.Image, mask: np.ndarray, path: Path) -> None:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = (mask.astype(np.float32) * 0.45)[..., None]
    red = np.zeros_like(rgb)
    red[..., 0] = 255.0
    overlay = (rgb * (1.0 - alpha) + red * alpha).round().clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay, mode="RGB").save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-target-frame ArtiFixer region edit masks with SAM3")
    parser.add_argument("--prepared-scene", type=Path, required=True)
    parser.add_argument("--scene-id", default=None)
    parser.add_argument("--prompt", action="append", required=True, help="SAM3 phrase; repeat to union prompts")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--instance-strategy", choices=["largest", "best_score", "union"], default="largest")
    parser.add_argument("--sam3-source-dir", default=None)
    parser.add_argument("--sam3-checkpoint", default=None)
    parser.add_argument("--sam3-confidence", type=float, default=None)
    parser.add_argument("--min-area-ratio", type=float, default=0.001)
    parser.add_argument("--max-area-ratio", type=float, default=0.8)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--install-split", action="store_true")
    args = parser.parse_args()

    if not 0.0 <= args.min_area_ratio <= args.max_area_ratio <= 1.0:
        parser.error("mask area ratios must satisfy 0 <= min <= max <= 1")

    prepared_scene = args.prepared_scene.resolve()
    split_path, split_data, scene_id = load_scene_entry(prepared_scene, args.scene_id)
    entry = split_data["test"][scene_id]
    render_dir = resolve_path(prepared_scene, entry["render_dir"])
    target_indices_path = resolve_path(prepared_scene, entry["target_indices_path"])
    target_indices = json.loads(target_indices_path.read_text())
    output_dir = (args.output_dir or (prepared_scene / "edit_masks")).resolve()
    overlay_dir = output_dir.parent / f"{output_dir.name}_overlays"

    existing = [output_dir / f"{int(index):05d}.png" for index in target_indices]
    if not args.replace and any(path.exists() for path in existing):
        raise FileExistsError(f"{output_dir} already contains target masks; pass --replace to overwrite")

    segmenter = SAM3Segmenter(load_sam3_config(args))
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for index in target_indices:
        frame_name = f"{int(index):05d}.png"
        render_path = render_dir / frame_name
        if not render_path.is_file():
            raise FileNotFoundError(f"missing rendered target frame: {render_path}")
        with Image.open(render_path) as source_image:
            image = source_image.convert("RGB")
        tensor = image_tensor(image)
        union = None
        matched_prompts = []
        for prompt in args.prompt:
            mask = segmenter.segment(tensor, prompt)
            if mask is None or not bool((mask > 0.5).any()):
                continue
            binary = mask.detach().cpu().numpy() > 0.5
            union = binary if union is None else (union | binary)
            matched_prompts.append(prompt)

        if union is None:
            if not args.allow_missing:
                raise RuntimeError(f"SAM3 found no edit region for frame {frame_name}")
            union = np.zeros((image.height, image.width), dtype=bool)

        area_ratio = float(union.mean())
        if union.any() and not args.min_area_ratio <= area_ratio <= args.max_area_ratio:
            raise RuntimeError(
                f"frame {frame_name} mask area {area_ratio:.4f} is outside "
                f"[{args.min_area_ratio:.4f}, {args.max_area_ratio:.4f}]"
            )

        Image.fromarray(union.astype(np.uint8) * 255, mode="L").save(output_dir / frame_name)
        save_overlay(image, union, overlay_dir / frame_name)
        records.append(
            {
                "frame_index": int(index),
                "frame_name": frame_name,
                "area_ratio": area_ratio,
                "matched_prompts": matched_prompts,
            }
        )
        print(f"[region-mask] {frame_name} area={area_ratio:.4f} prompts={matched_prompts}")

    manifest = {
        "scene_id": scene_id,
        "prepared_scene": str(prepared_scene),
        "render_dir": str(render_dir),
        "output_dir": str(output_dir),
        "overlay_dir": str(overlay_dir),
        "prompts": args.prompt,
        "frames": records,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if args.install_split:
        entry["edit_mask_dir"] = os.path.relpath(output_dir, prepared_scene)
        split_path.write_text(json.dumps(split_data, indent=2) + "\n")
        print(f"[region-mask] installed edit_mask_dir={entry['edit_mask_dir']} in {split_path}")

    print(f"[region-mask] wrote {len(records)} masks to {output_dir}")
    print(f"[region-mask] QC overlays: {overlay_dir}")


if __name__ == "__main__":
    main()
