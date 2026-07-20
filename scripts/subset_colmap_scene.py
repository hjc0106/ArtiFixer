#!/usr/bin/env python3
"""Create a COLMAP scene containing only selected registered images."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from data_processing.prepare_colmap_artifixer_inputs import (
    ColmapScene,
    read_colmap_scene,
    write_colmap_cameras,
    write_colmap_images,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()

    source_sparse = args.source / "sparse" / "0"
    scene = read_colmap_scene(source_sparse)
    names = set(args.names)
    selected_images = [image for image in scene.images if Path(image.name).name in names]
    found = {Path(image.name).name for image in selected_images}
    missing = names - found
    if missing:
        raise FileNotFoundError(f"Images not registered in COLMAP model: {sorted(missing)}")
    camera_ids = {image.camera_id for image in selected_images}
    selected_cameras = [camera for camera in scene.cameras if camera.id in camera_ids]
    with PILImage.open(args.images / sorted(names)[0]) as image:
        width, height = image.size
    scaled_cameras = []
    for camera in selected_cameras:
        sx = width / camera.width
        sy = height / camera.height
        params = np.asarray(camera.params).copy()
        if camera.model == "PINHOLE":
            params[:4] *= [sx, sy, sx, sy]
        elif camera.model == "SIMPLE_PINHOLE":
            params[:3] *= [0.5 * (sx + sy), sx, sy]
        else:
            raise ValueError(f"Unsupported camera model for subsetting: {camera.model}")
        scaled_cameras.append(camera._replace(width=width, height=height, params=params))
    selected_cameras = scaled_cameras

    output_images = args.output / "images"
    output_sparse = args.output / "sparse" / "0"
    output_images.mkdir(parents=True, exist_ok=True)
    output_sparse.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        shutil.copy2(args.images / name, output_images / name)
    write_colmap_cameras(output_sparse / "cameras.bin", selected_cameras)
    write_colmap_images(output_sparse / "images.bin", ColmapScene(selected_cameras, selected_images).images)
    shutil.copy2(source_sparse / "points3D.bin", output_sparse / "points3D.bin")
    (args.output / "selected.txt").write_text("\n".join(sorted(names)) + "\n")
    print(f"images={len(selected_images)} cameras={len(selected_cameras)} output={args.output.resolve()}")


if __name__ == "__main__":
    main()
