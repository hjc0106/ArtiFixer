# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline visualization for the per-pixel Gaussian hit-count signal (see
worldact/worldact/rendering/rasterizer.py:rasterize_hit_count)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_LOW_COLOR = (0.145, 0.388, 0.922)  # blue: low hit count / sparse geometry
_HIGH_COLOR = (0.937, 0.267, 0.267)  # red: high hit count / dense geometry


def colorize_hit_count(hits: torch.Tensor, vmax: float) -> torch.Tensor:
    """Convert an H x W hit-count map into a 3 x H x W blue-to-red map via log-scale normalization."""
    if hits.ndim != 2:
        raise ValueError(f"hits must have shape H x W, got {tuple(hits.shape)}")

    vmax = max(float(vmax), 1e-6)
    hits_f = hits.detach().float().clamp_min(0.0)
    normalized = (torch.log1p(hits_f) / math.log1p(vmax)).clamp(0.0, 1.0)
    low = normalized.new_tensor(_LOW_COLOR).view(3, 1, 1)
    high = normalized.new_tensor(_HIGH_COLOR).view(3, 1, 1)
    return low + (high - low) * normalized.unsqueeze(0)


def save_hit_count_legend(path: Path, vmax: float) -> None:
    """Save a compact low-to-high gradient legend for colorize_hit_count."""
    width, height = 1024, 72
    gradient = torch.linspace(0.0, float(vmax), width).view(1, width).expand(64, width)
    colorized = colorize_hit_count(gradient, vmax)
    image = (colorized.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    legend = Image.new("RGB", (width, height), (20, 20, 20))
    legend.paste(Image.fromarray(image, mode="RGB"), (0, 0))
    draw = ImageDraw.Draw(legend)
    for label, x in (("0 (sparse)", 4), (f"{vmax:.0f} (dense)", width - 110)):
        draw.text((x, 51), label, fill=(235, 235, 235))
    path.parent.mkdir(parents=True, exist_ok=True)
    legend.save(path)


def _load_roi(path: Path, alpha_threshold: float) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("L"), dtype=np.uint8).copy()
    opacity = torch.from_numpy(array).float() / 255.0
    return (opacity >= alpha_threshold).float()


def score_directory(
    hits_dir: Path,
    output_dir: Path,
    *,
    opacity_dir: Path | None = None,
    alpha_threshold: float = 0.01,
    percentile_high: float = 99.0,
) -> int:
    """Visualize every Gaussian hit-count .npy in a directory as gray + color maps."""
    paths = sorted(hits_dir.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"no .npy files found in {hits_dir}")

    gray_dir = output_dir
    color_dir = output_dir.parent / f"{output_dir.name}_color"
    gray_dir.mkdir(parents=True, exist_ok=True)
    color_dir.mkdir(parents=True, exist_ok=True)

    all_hits = []
    all_rois = []
    for path in paths:
        hits = torch.from_numpy(np.load(path)).float()
        all_hits.append(hits)
        if opacity_dir is not None:
            opacity_path = opacity_dir / f"{path.stem}.png"
            if not opacity_path.is_file():
                raise FileNotFoundError(f"missing opacity frame for ROI: {opacity_path}")
            all_rois.append(_load_roi(opacity_path, alpha_threshold))
        else:
            all_rois.append(None)

    if opacity_dir is not None:
        roi_values = [h[r > 0] for h, r in zip(all_hits, all_rois) if bool((r > 0).any())]
        pooled = torch.cat(roi_values) if roi_values else torch.cat([h.reshape(-1) for h in all_hits])
    else:
        pooled = torch.cat([h.reshape(-1) for h in all_hits])
    vmax = float(torch.quantile(pooled, percentile_high / 100.0).clamp_min(1e-6))

    for path, hits in zip(paths, all_hits):
        normalized = (torch.log1p(hits.clamp_min(0.0)) / math.log1p(vmax)).clamp(0.0, 1.0)
        gray = (normalized.numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(gray, mode="L").save(gray_dir / f"{path.stem}.png")

        colorized = colorize_hit_count(hits, vmax)
        color = (colorized.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(color, mode="RGB").save(color_dir / f"{path.stem}.png")

    save_hit_count_legend(color_dir / "_legend.png", vmax)
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize the per-pixel Gaussian hit-count signal")
    parser.add_argument("hits_dir", type=Path, help="Directory containing gaussian_hits/*.npy")
    parser.add_argument("--opacity-dir", type=Path, default=None, help="Matching true_opacity PNGs used to build a normalization ROI")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for grayscale maps (color goes to <name>_color)")
    parser.add_argument("--alpha-threshold", type=float, default=0.01, help="Opacity threshold used to derive the normalization ROI")
    parser.add_argument("--percentile-high", type=float, default=99.0)
    args = parser.parse_args()

    output_dir = args.output_dir or args.hits_dir.with_name("gaussian_hits_score")
    count = score_directory(
        args.hits_dir,
        output_dir,
        opacity_dir=args.opacity_dir,
        alpha_threshold=args.alpha_threshold,
        percentile_high=args.percentile_high,
    )
    print(f"[gaussian-hits-diagnostics] wrote {count} frames to {output_dir} and {output_dir.parent / f'{output_dir.name}_color'}")


if __name__ == "__main__":
    main()
