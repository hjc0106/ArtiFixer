# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline visualization for the local texture-detail score (see model_training/pipeline/texture_detail.py)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from model_training.pipeline.texture_detail import compute_texture_detail_score

_LOW_COLOR = (0.145, 0.388, 0.922)  # blue: low score / blurry
_HIGH_COLOR = (0.937, 0.267, 0.267)  # red: high score / sharp


def colorize_detail_score(score: torch.Tensor) -> torch.Tensor:
    """Convert an H x W score map in [0, 1] into a 3 x H x W blue-to-red map."""
    if score.ndim != 2:
        raise ValueError(f"score must have shape H x W, got {tuple(score.shape)}")

    score_f = score.detach().float().clamp(0.0, 1.0)
    low = score_f.new_tensor(_LOW_COLOR).view(3, 1, 1)
    high = score_f.new_tensor(_HIGH_COLOR).view(3, 1, 1)
    return low + (high - low) * score_f.unsqueeze(0)


def save_detail_score_legend(path: Path) -> None:
    """Save a compact low-to-high gradient legend for colorize_detail_score."""
    width, height = 1024, 72
    gradient = torch.linspace(0.0, 1.0, width).view(1, width).expand(64, width)
    colorized = colorize_detail_score(gradient)
    image = (colorized.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    legend = Image.new("RGB", (width, height), (20, 20, 20))
    legend.paste(Image.fromarray(image, mode="RGB"), (0, 0))
    draw = ImageDraw.Draw(legend)
    for label, x in (("0.0 (blurry)", 4), ("1.0 (sharp)", width - 100)):
        draw.text((x, 51), label, fill=(235, 235, 235))
    path.parent.mkdir(parents=True, exist_ok=True)
    legend.save(path)


def _load_rgb(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0


def _load_roi(path: Path, alpha_threshold: float) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("L"), dtype=np.uint8).copy()
    opacity = torch.from_numpy(array).float() / 255.0
    return (opacity >= alpha_threshold).float()


def score_directory(
    rendered_dir: Path,
    output_dir: Path,
    *,
    opacity_dir: Path | None = None,
    alpha_threshold: float = 0.01,
    local_window: int = 9,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
) -> int:
    """Score every rendered RGB PNG in a directory and save gray + color visualizations."""
    paths = sorted(rendered_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files found in {rendered_dir}")

    gray_dir = output_dir
    color_dir = output_dir.parent / f"{output_dir.name}_color"
    gray_dir.mkdir(parents=True, exist_ok=True)
    color_dir.mkdir(parents=True, exist_ok=True)

    for path in paths:
        rgb = _load_rgb(path)
        roi = None
        if opacity_dir is not None:
            opacity_path = opacity_dir / path.name
            if not opacity_path.is_file():
                raise FileNotFoundError(f"missing opacity frame for ROI: {opacity_path}")
            roi = _load_roi(opacity_path, alpha_threshold)

        score = compute_texture_detail_score(
            rgb.unsqueeze(0),
            roi=roi.unsqueeze(0) if roi is not None else None,
            local_window=local_window,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
        )[0]

        gray = (score.numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(gray, mode="L").save(gray_dir / path.name)

        colorized = colorize_detail_score(score)
        color = (colorized.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(color, mode="RGB").save(color_dir / path.name)

    save_detail_score_legend(color_dir / "_legend.png")
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a local texture-detail score for rendered RGB frames")
    parser.add_argument("rendered_dir", type=Path, help="Directory containing rendered RGB PNGs")
    parser.add_argument("--opacity-dir", type=Path, default=None, help="Matching true_opacity PNGs used to build a normalization ROI")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for grayscale scores (color goes to <name>_color)")
    parser.add_argument("--alpha-threshold", type=float, default=0.01, help="Opacity threshold used to derive the normalization ROI")
    parser.add_argument("--local-window", type=int, default=9)
    parser.add_argument("--percentile-low", type=float, default=5.0)
    parser.add_argument("--percentile-high", type=float, default=95.0)
    args = parser.parse_args()

    output_dir = args.output_dir or args.rendered_dir.with_name("texture_detail_score")
    count = score_directory(
        args.rendered_dir,
        output_dir,
        opacity_dir=args.opacity_dir,
        alpha_threshold=args.alpha_threshold,
        local_window=args.local_window,
        percentile_low=args.percentile_low,
        percentile_high=args.percentile_high,
    )
    print(f"[texture-detail-diagnostics] wrote {count} frames to {output_dir} and {output_dir.parent / f'{output_dir.name}_color'}")


if __name__ == "__main__":
    main()
