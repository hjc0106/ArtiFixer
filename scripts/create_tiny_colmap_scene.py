#!/usr/bin/env python3
"""Create a tiny synthetic multi-view COLMAP scene for pipeline smoke tests."""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def rotation_matrix_to_qvec(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        q = np.array([
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ])
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            q = np.array([
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ])
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            q = np.array([
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ])
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            q = np.array([
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ])
    return q / np.linalg.norm(q)


def camera_pose(angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.array([3.0 * math.cos(angle), 1.0, 3.0 * math.sin(angle)])
    target = np.array([0.0, 0.15, 0.0])
    forward = (target - center) / np.linalg.norm(target - center)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    translation = -rotation @ center
    return rotation, translation, center


def make_points(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    points = []
    colors = []
    for _ in range(9000):
        face = rng.integers(0, 6)
        point = rng.uniform(-0.8, 0.8, size=3)
        axis = face // 2
        point[axis] = -0.8 if face % 2 == 0 else 0.8
        base = np.array([220, 55, 55]) if axis == 0 else np.array([55, 190, 80]) if axis == 1 else np.array([55, 100, 230])
        checker = 35 if int((point[(axis + 1) % 3] + 0.8) * 5) % 2 == int((point[(axis + 2) % 3] + 0.8) * 5) % 2 else -35
        points.append(point)
        colors.append(np.clip(base + checker, 0, 255))
    for _ in range(5000):
        theta = rng.uniform(0, 2 * math.pi)
        phi = rng.uniform(0, math.pi)
        radius = 0.5
        point = np.array([
            radius * math.sin(phi) * math.cos(theta),
            radius * math.cos(phi) + 1.05,
            radius * math.sin(phi) * math.sin(theta),
        ])
        points.append(point)
        colors.append(np.array([245, 190, 35]))
    return np.asarray(points), np.asarray(colors, dtype=np.uint8)


def render(points: np.ndarray, colors: np.ndarray, rotation: np.ndarray, translation: np.ndarray, width: int, height: int, focal: float) -> Image.Image:
    camera_points = (rotation @ points.T).T + translation
    valid = camera_points[:, 2] > 0.05
    camera_points = camera_points[valid]
    point_colors = colors[valid]
    x = focal * camera_points[:, 0] / camera_points[:, 2] + width / 2
    y = focal * camera_points[:, 1] / camera_points[:, 2] + height / 2
    valid = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    x, y = x[valid].astype(int), y[valid].astype(int)
    depth = camera_points[valid, 2]
    point_colors = point_colors[valid]
    order = np.argsort(depth)[::-1]
    yy, xx = np.mgrid[0:height, 0:width]
    background = np.stack([
        25 + 30 * yy / height,
        35 + 35 * yy / height,
        50 + 45 * yy / height,
    ], axis=-1).astype(np.uint8)
    image = background
    for index in order:
        px, py = x[index], y[index]
        image[py - 1:py + 2, px - 1:px + 2] = point_colors[index]
    return Image.fromarray(image)


def write_scene(root: Path, views: int, width: int, height: int) -> None:
    image_dir = root / "images"
    sparse_dir = root / "sparse" / "0"
    image_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    focal = 0.9 * width
    points, colors = make_points()

    with (sparse_dir / "cameras.bin").open("wb") as file:
        file.write(struct.pack("<Q", 1))
        file.write(struct.pack("<iiQQdddd", 1, 1, width, height, focal, focal, width / 2, height / 2))

    with (sparse_dir / "images.bin").open("wb") as file:
        file.write(struct.pack("<Q", views))
        for index in range(views):
            rotation, translation, _ = camera_pose(2 * math.pi * index / views)
            qvec = rotation_matrix_to_qvec(rotation)
            name = f"frame_{index:03d}.png"
            render(points, colors, rotation, translation, width, height, focal).save(image_dir / name)
            file.write(struct.pack("<idddddddi", index + 1, *qvec, *translation, 1))
            file.write(name.encode() + b"\x00")
            file.write(struct.pack("<Q", 0))

    with (sparse_dir / "points3D.bin").open("wb") as file:
        file.write(struct.pack("<Q", len(points)))
        for index, (point, color) in enumerate(zip(points, colors), start=1):
            file.write(struct.pack("<QdddBBBdQ", index, *point, *color, 0.0, 0))

    selected = [f"frame_{index:03d}.png" for index in range(0, views, 2)]
    (root / "selected.txt").write_text("\n".join(selected) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    args = parser.parse_args()
    write_scene(args.output, args.views, args.width, args.height)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
