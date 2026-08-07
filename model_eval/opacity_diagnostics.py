# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""False-color visualizations for rendered opacity diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


# Fixed bins make colors directly comparable across frames. The final four bins
# separate the 8-bit values 252, 253, 254, and 255 used by prepared opacity PNGs.
OPACITY_BAND_THRESHOLDS = (0.900, 0.940, 0.970, 0.985, 0.990, 0.994, 0.998)
OPACITY_BAND_COLORS = (
    (0.455, 0.165, 0.784),  # purple
    (0.145, 0.388, 0.922),  # blue
    (0.024, 0.714, 0.831),  # cyan
    (0.133, 0.773, 0.369),  # green
    (0.980, 0.800, 0.082),  # yellow
    (0.976, 0.451, 0.086),  # orange
    (0.937, 0.267, 0.267),  # red
)


def colorize_opacity_bands(opacity: torch.Tensor) -> torch.Tensor:
    """Convert an H x W opacity map into a high-opacity 3 x H x W color map.

    Values below 0.90 remain dark grayscale so the full object silhouette stays
    visible. Values from 0.90 through 1.00 use fixed, increasingly warm bands.
    """
    if opacity.ndim != 2:
        raise ValueError(f"opacity must have shape H x W, got {tuple(opacity.shape)}")

    opacity_f = opacity.detach().float().clamp(0.0, 1.0)
    low_gray = 0.20 * (opacity_f / OPACITY_BAND_THRESHOLDS[0]).clamp(0.0, 1.0)
    colorized = low_gray.unsqueeze(0).expand(3, -1, -1).clone()
    colors = opacity_f.new_tensor(OPACITY_BAND_COLORS)

    # Later (higher-opacity) bands intentionally overwrite earlier bands.
    for threshold, color in zip(OPACITY_BAND_THRESHOLDS, colors):
        colorized = torch.where(
            (opacity_f >= threshold).unsqueeze(0),
            color[:, None, None],
            colorized,
        )
    return colorized


def save_opacity_band_legend(path: Path) -> None:
    """Save a compact legend for colorize_opacity_bands."""
    labels = (
        "<0.900",
        "0.900-0.940",
        "0.940-0.970",
        "0.970-0.985",
        "0.985-0.990",
        "0.990-0.994",
        "0.994-0.998",
        ">=0.998",
    )
    colors_u8 = [(40, 40, 40)] + [
        tuple(round(255 * channel) for channel in color) for color in OPACITY_BAND_COLORS
    ]
    width, height = 1024, 72
    segment_width = width // len(labels)
    legend = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(legend)
    for index, (label, color) in enumerate(zip(labels, colors_u8)):
        left = index * segment_width
        right = width if index == len(labels) - 1 else (index + 1) * segment_width
        draw.rectangle((left, 0, right - 1, 43), fill=color)
        text_bbox = draw.textbbox((0, 0), label)
        text_width = text_bbox[2] - text_bbox[0]
        draw.text(
            (left + max(2, (right - left - text_width) // 2), 51),
            label,
            fill=(235, 235, 235),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    legend.save(path)


def colorize_opacity_directory(input_dir: Path, output_dir: Path) -> int:
    """Colorize every opacity PNG in a directory and return the frame count."""
    paths = sorted(input_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        opacity_u8 = np.asarray(Image.open(path).convert("L"), dtype=np.uint8).copy()
        opacity = torch.from_numpy(opacity_u8).float() / 255.0
        colorized = colorize_opacity_bands(opacity)
        image = (colorized.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(image, mode="RGB").save(output_dir / path.name)
    save_opacity_band_legend(output_dir / "_legend.png")
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colorize high-opacity regions with fixed diagnostic bands")
    parser.add_argument("input_dir", type=Path, help="Directory containing grayscale opacity PNGs")
    parser.add_argument("output_dir", type=Path, nargs="?", help="Output directory")
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir.with_name("true_opacity_bands")
    count = colorize_opacity_directory(args.input_dir, output_dir)
    print(f"[opacity-diagnostics] wrote {count} frames and legend to {output_dir}")


if __name__ == "__main__":
    main()
