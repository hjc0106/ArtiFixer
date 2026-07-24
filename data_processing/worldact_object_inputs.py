#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a WorldAct object_package into a prepared reconstructed_colmap scene.

Layout (output_root / scene_id):

  split.json
  selected_indices.json      # anchors (training / context)
  target_indices.json        # trajectory frames (to correct)
  transforms.json            # NeRFStudio/OpenGL C2W; targets first, then anchors
  images/{index:05d}.png
  recon_results/.../renders|opacity/{index:05d}.png
  captions/<scene_id>/caption.h5
  synthetic_colmap/images/
  synthetic_colmap/sparse/0/{cameras,images,points3D}.bin
  initial_object/object_local.ply
  nerfstudio/transforms.json  # symlink/copy of transforms.json

Pose contract:
  WorldAct package stores OpenCV-style C2W in object-local coords.
  Prepared splits store NeRFStudio/OpenGL C2W via ``c2w @ CAMERA_CONVENTION_FLIP``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation
from threedgrut.datasets.utils import CAMERA_MODEL_NAMES, Camera

from data_processing.artifixer3d import write_colmap_cameras, write_colmap_images
from data_processing.camera_trajectories import (
    CAMERA_CONVENTION_FLIP,
    opengl_c2w_to_opencv_w2c,
    transforms_json,
    write_json,
)

DEFAULT_CAMERA_CONDITIONING_SCALE = 0.01
DEFAULT_TEXT_ENCODER_MODEL_ID = "Wan-AI/Wan2.1-T2V-14B-Diffusers"


@dataclass(frozen=True)
class PreparedObjectScene:
    scene_id: str
    scene_root: Path
    split_path: Path
    package_dir: Path
    transforms_path: Path
    selected_indices: list[int]
    target_indices: list[int]
    num_anchors: int
    num_targets: int


def worldact_c2w_to_opengl_c2w(c2w_opencv: object) -> np.ndarray:
    """WorldAct local OpenCV-style C2W -> prepared-split OpenGL C2W."""
    c2w = np.asarray(c2w_opencv, dtype=np.float64)
    assert c2w.shape == (4, 4), f"c2w must be 4x4, got {c2w.shape}"
    return c2w @ CAMERA_CONVENTION_FLIP


def opengl_c2w_to_worldact_c2w(c2w_opengl: object) -> np.ndarray:
    """Inverse of worldact_c2w_to_opengl_c2w for round-trip checks."""
    c2w = np.asarray(c2w_opengl, dtype=np.float64)
    assert c2w.shape == (4, 4), f"c2w must be 4x4, got {c2w.shape}"
    return c2w @ CAMERA_CONVENTION_FLIP


def pose_roundtrip_error(c2w_opencv: object) -> float:
    """Max abs error after OpenCV C2W -> OpenGL -> OpenCV W2C -> C2W."""
    src = np.asarray(c2w_opencv, dtype=np.float64)
    opengl = worldact_c2w_to_opengl_c2w(src)
    w2c = opengl_c2w_to_opencv_w2c(opengl)
    recovered = np.linalg.inv(w2c)
    return float(np.max(np.abs(recovered - src)))


def prepare_worldact_object_inputs(
    package_dir: Path | str,
    output_root: Path | str,
    *,
    scene_id: str | None = None,
    initialization_mode: str = "stage1_object",
    metric_scale: float = 1.0,
    placeholder_renders: bool = True,
    render_target_views: bool = True,
    target_render_device: str = "cuda",
    caption_text: str | None = None,
    caption_h5: Path | str | None = None,
    text_encoder_model_id: str = DEFAULT_TEXT_ENCODER_MODEL_ID,
    text_encoder_max_sequence_length: int = 512,
) -> PreparedObjectScene:
    """Build a loadable reconstructed_colmap scene from an object_package directory."""
    if caption_h5 is not None and caption_text is not None:
        raise ValueError("caption_h5 and caption_text are mutually exclusive")
    if initialization_mode != "stage1_object":
        raise ValueError(
            f"initialization_mode={initialization_mode!r} is not supported; "
            "only 'stage1_object' is implemented"
        )

    package_dir = Path(package_dir).resolve()
    output_root = Path(output_root).resolve()
    _require_package_files(package_dir)

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    anchors_doc = json.loads((package_dir / "anchors.json").read_text(encoding="utf-8"))
    trajectory_doc = json.loads((package_dir / "trajectory.json").read_text(encoding="utf-8"))
    anchors = list(anchors_doc["anchors"])
    targets = list(trajectory_doc["frames"])
    if len(anchors) < 3:
        raise ValueError(f"need >=3 anchors, got {len(anchors)}")
    if len(targets) < 1:
        raise ValueError(f"need >=1 trajectory frames, got {len(targets)}")

    scene_id = scene_id or str(manifest.get("object_id") or package_dir.name)
    scene_root = output_root / scene_id

    # Resolve captions before wiping scene_root: callers often store caption.h5
    # under ``<output_root>/<scene_id>/captions/...``, which would otherwise be
    # deleted by the rmtree below.
    caption_h5_resolved: Path | None = None
    caption_bytes: bytes | None = None
    if caption_h5 is not None:
        caption_h5_resolved = Path(caption_h5).expanduser().resolve()
        if not caption_h5_resolved.is_file():
            raise FileNotFoundError(f"caption HDF5 does not exist: {caption_h5_resolved}")
        caption_bytes = caption_h5_resolved.read_bytes()

    if scene_root.exists():
        shutil.rmtree(scene_root)
    scene_root.mkdir(parents=True)

    images_dir = scene_root / "images"
    render_dir = scene_root / "recon_results" / scene_id / "reconstruction" / scene_id / "ours_0" / "renders"
    opacity_dir = scene_root / "recon_results" / scene_id / "reconstruction" / scene_id / "ours_0" / "opacity"
    captions_dir = scene_root / "captions" / scene_id
    colmap_dir = scene_root / "synthetic_colmap"
    sparse_dir = colmap_dir / "sparse" / "0"
    initial_dir = scene_root / "initial_object"
    nerfstudio_dir = scene_root / "nerfstudio"
    for path in (images_dir, render_dir, opacity_dir, captions_dir, sparse_dir, initial_dir, nerfstudio_dir, colmap_dir / "images"):
        path.mkdir(parents=True, exist_ok=True)

    shutil.copy2(package_dir / "object_local.ply", initial_dir / "object_local.ply")
    if (package_dir / "normalization.json").exists():
        shutil.copy2(package_dir / "normalization.json", scene_root / "normalization.json")

    # Frame order: targets first, then anchors (matches prepare_colmap trajectory splits).
    frame_specs: list[dict[str, Any]] = []
    for idx, frame in enumerate(targets):
        frame_specs.append(
            {
                "kind": "target",
                "source_rgb": None,
                "source_mask": None,
                "c2w_opencv": frame["transform_matrix"],
                "intrinsics": _intrinsics_from_mapping(frame, trajectory_doc),
                "name": f"{idx:05d}.png",
            }
        )
    n_tgt = len(targets)
    for offset, anchor in enumerate(anchors):
        idx = n_tgt + offset
        rgb_rel = str(anchor["rgb_path"])
        mask_rel = str(anchor.get("mask_path") or "")
        frame_specs.append(
            {
                "kind": "anchor",
                "source_rgb": package_dir / rgb_rel,
                "source_mask": (package_dir / mask_rel) if mask_rel else None,
                "c2w_opencv": anchor["transform_matrix"],
                "intrinsics": _intrinsics_from_mapping(anchor, anchors_doc),
                "name": f"{idx:05d}.png",
            }
        )

    target_render_stats: list[dict[str, Any]] = []
    if render_target_views:
        target_render_stats = _render_target_views(
            package_dir / "object_local.ply",
            frame_specs[:n_tgt],
            render_dir,
            opacity_dir,
            device=target_render_device,
        )

    transforms_frames: list[dict[str, Any]] = []
    colmap_cameras: list[Camera] = []
    colmap_images: list[tuple[int, np.ndarray, np.ndarray, int, str]] = []

    for index, spec in enumerate(frame_specs):
        intr = dict(spec["intrinsics"])
        pads = tuple(intr.pop("_pad_ltrb", (0, 0, 0, 0)))
        w, h = int(intr["w"]), int(intr["h"])
        image_path = images_dir / spec["name"]
        render_path = render_dir / spec["name"]
        opacity_path = opacity_dir / spec["name"]

        if spec["kind"] == "anchor":
            src = Path(spec["source_rgb"])
            if not src.is_file():
                raise FileNotFoundError(f"missing anchor rgb: {src}")
            with PILImage.open(src) as image:
                rgb = _pad_resize_image(image.convert("RGB"), (w, h), pads, resample=PILImage.Resampling.BILINEAR)
                rgb.save(image_path)
            if placeholder_renders:
                shutil.copy2(image_path, render_path)
            mask_src = spec["source_mask"]
            if mask_src is not None and Path(mask_src).is_file():
                with PILImage.open(mask_src) as image:
                    mask = _pad_resize_image(image.convert("L"), (w, h), pads, resample=PILImage.Resampling.NEAREST)
                    mask.save(opacity_path)
            else:
                PILImage.new("L", (w, h), color=255).save(opacity_path)
        else:
            # Targets have no GT RGB in the package; write neutral placeholders.
            rgb = _pad_resize_image(
                PILImage.new("RGB", (w, h), color=(32, 32, 32)),
                (w, h),
                pads,
                resample=PILImage.Resampling.BILINEAR,
            )
            rgb.save(image_path)
            if render_target_views:
                if not render_path.is_file() or not opacity_path.is_file():
                    raise RuntimeError(f"target renderer did not produce {spec['name']}")
            else:
                if placeholder_renders:
                    shutil.copy2(image_path, render_path)
                PILImage.new("L", (w, h), color=255).save(opacity_path)

        shutil.copy2(image_path, colmap_dir / "images" / spec["name"])
        spec["intrinsics"] = intr  # keep sanitized, pad-free intrinsics on the spec

        opengl_c2w = worldact_c2w_to_opengl_c2w(spec["c2w_opencv"])
        transforms_frames.append(
            {
                "file_path": f"images/{spec['name']}",
                "transform_matrix": opengl_c2w.tolist(),
                **{k: v for k, v in intr.items() if k != "intrinsics_sanitized"},
            }
        )

        camera_id = index + 1
        colmap_cameras.append(_opencv_camera(camera_id, intr))
        w2c = opengl_c2w_to_opencv_w2c(opengl_c2w)
        qvec = _qvec_from_rotation(w2c[:3, :3])
        tvec = w2c[:3, 3]
        colmap_images.append((camera_id, qvec, tvec, camera_id, spec["name"]))

    top_intrinsics = {k: v for k, v in frame_specs[0]["intrinsics"].items() if k != "intrinsics_sanitized"}
    transforms = transforms_json(top_intrinsics, transforms_frames)
    transforms_path = scene_root / "transforms.json"
    write_json(transforms_path, transforms)
    shutil.copy2(transforms_path, nerfstudio_dir / "transforms.json")

    target_indices = list(range(n_tgt))
    selected_indices = list(range(n_tgt, n_tgt + len(anchors)))
    write_json(scene_root / "target_indices.json", target_indices)
    write_json(scene_root / "selected_indices.json", selected_indices)

    write_colmap_cameras(sparse_dir / "cameras.bin", colmap_cameras)
    write_colmap_images(sparse_dir / "images.bin", colmap_images)
    _write_points3d_from_ply(package_dir / "object_local.ply", sparse_dir / "points3D.bin")

    prompt = str(caption_text or manifest.get("prompt") or f"a complete {manifest.get('object_name', 'object')}")
    caption_path = captions_dir / "caption.h5"
    if caption_h5 is None:
        caption_info = _write_caption_embedding_h5(
            caption_path,
            prompt,
            text_encoder_model_id=text_encoder_model_id,
            text_encoder_max_sequence_length=text_encoder_max_sequence_length,
        )
    else:
        assert caption_bytes is not None
        caption_path.parent.mkdir(parents=True, exist_ok=True)
        caption_path.write_bytes(caption_bytes)
        caption_info = _validate_caption_h5(caption_path)
        if caption_h5_resolved is not None:
            caption_info = {
                **caption_info,
                "source_caption_h5": str(caption_h5_resolved),
            }

    camera_scale = float(metric_scale) * DEFAULT_CAMERA_CONDITIONING_SCALE
    split_entry = {
        "scene_id": scene_id,
        "transforms_path": "transforms.json",
        "image_root": ".",
        "render_dir": str(render_dir.relative_to(scene_root)),
        "opacity_dir": str(opacity_dir.relative_to(scene_root)),
        "selected_indices_path": "selected_indices.json",
        "target_indices_path": "target_indices.json",
        "prompt_path": str(caption_path.relative_to(scene_root)),
        "camera_scale": camera_scale,
        "metric_scale": float(metric_scale),
        "has_gt": False,
        "initialization_mode": initialization_mode,
        "initial_object_ply": "initial_object/object_local.ply",
        "colmap_dir": "synthetic_colmap",
    }
    split_path = scene_root / "split.json"
    write_json(split_path, {"test": {scene_id: split_entry}})
    write_json(
        scene_root / "prepare_summary.json",
        {
            "scene_id": scene_id,
            "package_dir": str(package_dir),
            "num_anchors": len(anchors),
            "num_targets": len(targets),
            "selected_indices": selected_indices,
            "target_indices": target_indices,
            "placeholder_renders": placeholder_renders,
            "render_target_views": render_target_views,
            "target_render_device": target_render_device if render_target_views else None,
            "target_render_stats": target_render_stats,
            "caption": caption_info,
            "max_pose_roundtrip_error": max(pose_roundtrip_error(s["c2w_opencv"]) for s in frame_specs),
        },
    )

    return PreparedObjectScene(
        scene_id=scene_id,
        scene_root=scene_root,
        split_path=split_path,
        package_dir=package_dir,
        transforms_path=transforms_path,
        selected_indices=selected_indices,
        target_indices=target_indices,
        num_anchors=len(anchors),
        num_targets=len(targets),
    )


def _render_target_views(
    ply_path: Path,
    frame_specs: list[dict[str, Any]],
    render_dir: Path,
    opacity_dir: Path,
    *,
    device: str,
) -> list[dict[str, Any]]:
    """Render the normalized input PLY at target cameras over black with soft alpha."""
    worldact_root = Path(__file__).resolve().parents[1] / "worldact"
    if str(worldact_root) not in sys.path:
        sys.path.insert(0, str(worldact_root))

    import torch

    from worldact.data.gaussians import GaussianScene
    from worldact.data.poses import CameraPose

    render_device = torch.device(device)
    if render_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "target rendering requires CUDA/gsplat, but torch.cuda.is_available() is false; "
            "use --no_target_rendering only for tests"
        )

    scene = GaussianScene.from_ply(ply_path)
    scene.params = scene.params.to(render_device)
    stats: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for spec in frame_specs:
                intr = dict(spec["intrinsics"])
                intr.pop("_pad_ltrb", None)
                w, h = int(intr["w"]), int(intr["h"])
                c2w = torch.as_tensor(spec["c2w_opencv"], dtype=torch.float32, device=render_device)
                intrinsic = torch.tensor(
                    [
                        [float(intr["fl_x"]), 0.0, float(intr["cx"])],
                        [0.0, float(intr["fl_y"]), float(intr["cy"])],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float32,
                    device=render_device,
                )
                camera = CameraPose(
                    extrinsic=torch.linalg.inv(c2w),
                    intrinsic=intrinsic,
                    width=w,
                    height=h,
                )
                view = scene.render(camera)
                alpha = view.alpha.float().clamp(0.0, 1.0)
                if not bool(torch.isfinite(alpha).all()) or not bool(torch.isfinite(view.rgb).all()):
                    raise RuntimeError(f"non-finite target render for {spec['name']}")
                visible_ratio = float((alpha > 0.01).float().mean().item())
                if visible_ratio <= 1e-5:
                    raise RuntimeError(
                        f"target render {spec['name']} has empty alpha; check PLY/camera coordinates"
                    )

                # The shared WorldAct rasterizer uses a white background. Subtract
                # its (1-alpha) contribution to recover premultiplied RGB on black.
                rgb_black = (view.rgb.float() - (1.0 - alpha).unsqueeze(-1)).clamp(0.0, 1.0)
                rgb_u8 = (rgb_black * 255.0).round().to(torch.uint8).cpu().numpy()
                alpha_u8 = (alpha * 255.0).round().to(torch.uint8).cpu().numpy()
                PILImage.fromarray(rgb_u8, mode="RGB").save(render_dir / spec["name"])
                PILImage.fromarray(alpha_u8, mode="L").save(opacity_dir / spec["name"])
                stats.append(
                    {
                        "name": spec["name"],
                        "visible_ratio": visible_ratio,
                        "alpha_max": float(alpha.max().item()),
                    }
                )
    finally:
        del scene
        try:
            from model_training.utils.gpu_cleanup import release_cuda_memory

            release_cuda_memory()
        except Exception:
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return stats


def _require_package_files(package_dir: Path) -> None:
    required = ["manifest.json", "normalization.json", "object_local.ply", "anchors.json", "trajectory.json"]
    missing = [name for name in required if not (package_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"object package missing required files: {missing}")


def _intrinsics_from_mapping(frame: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    def _get(key: str) -> Any:
        if key in frame:
            return frame[key]
        if key in fallback:
            return fallback[key]
        raise KeyError(f"missing camera intrinsic {key!r}")

    intrinsics = {
        "camera_model": "OPENCV",
        "fl_x": float(_get("fl_x")),
        "fl_y": float(_get("fl_y")),
        "cx": float(_get("cx")),
        "cy": float(_get("cy")),
        "w": int(_get("w")),
        "h": int(_get("h")),
        "k1": float(frame.get("k1", fallback.get("k1", 0.0))),
        "k2": float(frame.get("k2", fallback.get("k2", 0.0))),
        "p1": float(frame.get("p1", fallback.get("p1", 0.0))),
        "p2": float(frame.get("p2", fallback.get("p2", 0.0))),
    }
    sanitized, pads = _sanitize_intrinsics_with_pads(intrinsics)
    sanitized["_pad_ltrb"] = pads
    return sanitized


def _sanitize_intrinsics(intrinsics: dict[str, Any]) -> dict[str, Any]:
    """Ensure principal point is inside the image; 3DGRUT rejects cx/cy <= 0.

    WorldAct anchor crops can place the optical center outside the square crop
    (negative or > w/h). Centering cx/cy would destroy projection; instead pad a
    virtual canvas that includes the principal point, then resize back to w×h so
    rays stay consistent with the stored pose.
    """
    out, _pads = _sanitize_intrinsics_with_pads(intrinsics)
    return out


def _sanitize_intrinsics_with_pads(
    intrinsics: dict[str, Any],
    *,
    margin: float = 1.0,
) -> tuple[dict[str, Any], tuple[int, int, int, int]]:
    """Like ``_sanitize_intrinsics``, also returning pad_ltrb applied before resize."""
    out = dict(intrinsics)
    w, h = int(out["w"]), int(out["h"])
    cx, cy = float(out["cx"]), float(out["cy"])
    fl_x, fl_y = float(out["fl_x"]), float(out["fl_y"])
    pads = (0, 0, 0, 0)
    if not (0.0 < cx < float(w) and 0.0 < cy < float(h)):
        pad_l = max(0, int(math.ceil(margin - cx)))
        pad_t = max(0, int(math.ceil(margin - cy)))
        pad_r = max(0, int(math.ceil(cx + margin - float(w))))
        pad_b = max(0, int(math.ceil(cy + margin - float(h))))
        pads = (pad_l, pad_t, pad_r, pad_b)
        canvas_w = w + pad_l + pad_r
        canvas_h = h + pad_t + pad_b
        sx = float(w) / float(canvas_w)
        sy = float(h) / float(canvas_h)
        out["cx"] = (cx + pad_l) * sx
        out["cy"] = (cy + pad_t) * sy
        out["fl_x"] = fl_x * sx
        out["fl_y"] = fl_y * sy
        out["intrinsics_sanitized"] = True
    if float(out["fl_x"]) <= 0 or float(out["fl_y"]) <= 0:
        out["fl_x"] = float(max(w, h))
        out["fl_y"] = float(max(w, h))
        out["intrinsics_sanitized"] = True
    return out, pads


def _pad_resize_image(
    image: PILImage.Image,
    size_wh: tuple[int, int],
    pads: tuple[int, int, int, int],
    *,
    resample: int,
) -> PILImage.Image:
    w, h = size_wh
    pad_l, pad_t, pad_r, pad_b = pads
    if image.size != (w, h):
        image = image.resize((w, h), resample)
    if pads == (0, 0, 0, 0):
        return image
    canvas = PILImage.new(image.mode, (w + pad_l + pad_r, h + pad_t + pad_b), color=0)
    canvas.paste(image, (pad_l, pad_t))
    return canvas.resize((w, h), resample)


def _opencv_camera(camera_id: int, intrinsics: dict[str, Any]) -> Camera:
    params = np.array(
        [
            float(intrinsics["fl_x"]),
            float(intrinsics["fl_y"]),
            float(intrinsics["cx"]),
            float(intrinsics["cy"]),
            float(intrinsics.get("k1") or 0.0),
            float(intrinsics.get("k2") or 0.0),
            float(intrinsics.get("p1") or 0.0),
            float(intrinsics.get("p2") or 0.0),
        ],
        dtype=np.float64,
    )
    return Camera(
        id=camera_id,
        model=CAMERA_MODEL_NAMES["OPENCV"].model_name,
        width=int(intrinsics["w"]),
        height=int(intrinsics["h"]),
        params=params,
    )


def _qvec_from_rotation(rotation: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rotation).as_quat()
    qvec = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    if qvec[0] < 0:
        qvec *= -1
    return qvec / np.linalg.norm(qvec)


def _copy_resize_rgb(src: Path, dst: Path, size_wh: tuple[int, int]) -> None:
    with PILImage.open(src) as image:
        rgb = image.convert("RGB")
        if rgb.size != size_wh:
            rgb = rgb.resize(size_wh, PILImage.Resampling.BILINEAR)
        rgb.save(dst)


def _copy_resize_mask(src: Path, dst: Path, size_wh: tuple[int, int]) -> None:
    with PILImage.open(src) as image:
        mask = image.convert("L")
        if mask.size != size_wh:
            mask = mask.resize(size_wh, PILImage.Resampling.NEAREST)
        mask.save(dst)


def _write_caption_embedding_h5(
    path: Path,
    caption: str,
    *,
    text_encoder_model_id: str,
    text_encoder_max_sequence_length: int,
) -> dict[str, Any]:
    from data_processing.captioning.generate_captions import write_caption_embedding_hdf5

    info = write_caption_embedding_hdf5(
        path,
        caption,
        text_encoder_model_id=text_encoder_model_id,
        text_encoder_max_sequence_length=text_encoder_max_sequence_length,
    )
    return {
        **info,
        "source": "encoded",
        "text_encoder_model_id": text_encoder_model_id,
    }


def _validate_caption_h5(path: Path) -> dict[str, Any]:
    import h5py

    if not path.is_file():
        raise FileNotFoundError(f"caption HDF5 does not exist: {path}")
    with h5py.File(path, "r") as hf:
        dataset_names = list(hf.keys())
        if not dataset_names:
            raise ValueError(f"caption HDF5 has no datasets: {path}")
        dataset_name = dataset_names[0]
        dataset = hf[dataset_name]
        embedding = np.asarray(dataset[:])
        caption = str(dataset.attrs.get("caption", ""))
        text_encoder_model_id = str(dataset.attrs.get("text_encoder_model_id", ""))

    if embedding.dtype != np.uint16 or embedding.ndim != 2 or embedding.shape[1] != 4096:
        raise ValueError(
            f"invalid caption embedding at {path}: shape={embedding.shape}, dtype={embedding.dtype}; "
            "expected uint16 (tokens, 4096)"
        )
    if embedding.shape[0] < 1 or not np.any(embedding):
        raise ValueError(
            f"caption embedding at {path} is all zero; a caption attribute alone does not condition ArtiFixer"
        )
    return {
        "caption": caption,
        "dataset_name": dataset_name,
        "num_tokens": int(embedding.shape[0]),
        "embedding_dim": int(embedding.shape[1]),
        "text_encoder_model_id": text_encoder_model_id,
    }


def _copy_valid_caption_h5(source: Path, destination: Path) -> dict[str, Any]:
    info = _validate_caption_h5(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    _validate_caption_h5(destination)
    return {**info, "source": "precomputed", "source_path": str(source)}


def _write_points3d_from_ply(ply_path: Path, out_path: Path, *, max_points: int = 2048) -> None:
    """Write a minimal non-empty COLMAP points3D.bin seeded from object_local.ply XYZ."""
    xyz = _read_ply_xyz(ply_path)
    if xyz.shape[0] == 0:
        raise ValueError(f"object_local.ply has no points: {ply_path}")
    if xyz.shape[0] > max_points:
        idx = np.linspace(0, xyz.shape[0] - 1, max_points, dtype=np.int64)
        xyz = xyz[idx]
    rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
    with out_path.open("wb") as fid:
        fid.write(struct.pack("<Q", xyz.shape[0]))
        for i, (point, color) in enumerate(zip(xyz, rgb), start=1):
            fid.write(struct.pack("<QdddBBBd", i, float(point[0]), float(point[1]), float(point[2]), *color, 0.0))
            fid.write(struct.pack("<Q", 0))  # empty track


def _read_ply_xyz(path: Path) -> np.ndarray:
    """Best-effort ASCII/binary PLY xyz reader (positions only)."""
    try:
        from plyfile import PlyData

        ply = PlyData.read(str(path))
        vertex = ply["vertex"]
        return np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    except Exception:
        pass

    raw = path.read_bytes()
    try:
        header_text = raw.split(b"end_header", 1)[0].decode("ascii", errors="strict")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"unsupported PLY (need plyfile or ascii header): {path}") from exc
    if "format ascii" not in header_text:
        raise ValueError(f"unsupported binary PLY without plyfile: {path}")
    lines = (header_text + "end_header\n").splitlines()
    header_end = len(lines) - 1
    count = 0
    for line in lines[:header_end]:
        if line.startswith("element vertex"):
            count = int(line.split()[-1])
    body = raw.split(b"end_header", 1)[1].lstrip(b"\n\r")
    body_lines = body.decode("utf-8", errors="ignore").splitlines()
    rows = []
    for line in body_lines[:count]:
        parts = line.split()
        if len(parts) < 3:
            continue
        rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if not rows:
        raise ValueError(f"failed to parse PLY xyz: {path}")
    return np.asarray(rows, dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package_dir", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--scene_id", default=None)
    parser.add_argument("--initialization_mode", default="stage1_object")
    parser.add_argument("--metric_scale", type=float, default=1.0)
    parser.add_argument(
        "--no_placeholder_renders",
        action="store_true",
        help="Do not write placeholder render/opacity PNGs when target rendering is disabled.",
    )
    parser.add_argument(
        "--no_target_rendering",
        action="store_true",
        help="Skip real PLY target rendering; intended only for adapter/unit tests.",
    )
    parser.add_argument(
        "--target_render_device",
        default="cuda",
        help="Torch device used to render target RGB/alpha from object_local.ply.",
    )
    caption_group = parser.add_mutually_exclusive_group()
    caption_group.add_argument(
        "--caption_text",
        default=None,
        help="Exact English object prompt; defaults to manifest.json prompt.",
    )
    caption_group.add_argument(
        "--caption_h5",
        type=Path,
        default=None,
        help="Precomputed non-zero Wan caption HDF5 to validate and copy.",
    )
    parser.add_argument(
        "--text_encoder_model_id",
        default=DEFAULT_TEXT_ENCODER_MODEL_ID,
        help="Wan text encoder path/ID used when --caption_h5 is not supplied.",
    )
    parser.add_argument("--text_encoder_max_sequence_length", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prepared = prepare_worldact_object_inputs(
            args.package_dir,
            args.output_root,
            scene_id=args.scene_id,
            initialization_mode=args.initialization_mode,
            metric_scale=args.metric_scale,
            placeholder_renders=not args.no_placeholder_renders,
            render_target_views=not args.no_target_rendering,
            target_render_device=args.target_render_device,
            caption_text=args.caption_text,
            caption_h5=args.caption_h5,
            text_encoder_model_id=args.text_encoder_model_id,
            text_encoder_max_sequence_length=args.text_encoder_max_sequence_length,
        )
        print(
            json.dumps(
                {
                    "scene_id": prepared.scene_id,
                    "scene_root": str(prepared.scene_root),
                    "split_path": str(prepared.split_path),
                    "num_anchors": prepared.num_anchors,
                    "num_targets": prepared.num_targets,
                    "selected_indices": prepared.selected_indices,
                    "target_indices": prepared.target_indices,
                },
                indent=2,
            )
        )
        return 0
    except Exception:
        _release_cuda_memory_best_effort()
        raise
    finally:
        _release_cuda_memory_best_effort()


def _release_cuda_memory_best_effort() -> None:
    try:
        from model_training.utils.gpu_cleanup import release_cuda_memory

        release_cuda_memory()
    except Exception:
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
        except Exception:
            pass


if __name__ == "__main__":
    try:
        from model_training.utils.gpu_cleanup import (
            cleanup_distributed_cuda,
            install_termination_cleanup_handlers,
            restore_signal_handlers,
        )
    except ImportError:
        raise SystemExit(main())
    previous_signal_handlers = install_termination_cleanup_handlers()
    try:
        raise SystemExit(main())
    finally:
        try:
            cleanup_distributed_cuda()
        finally:
            restore_signal_handlers(previous_signal_handlers)