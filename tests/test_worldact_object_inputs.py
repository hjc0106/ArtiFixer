# SPDX-License-Identifier: Apache-2.0
"""Tests for WorldAct object_package -> reconstructed_colmap adapter."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_processing.camera_trajectories import CAMERA_CONVENTION_FLIP
from data_processing.worldact_object_inputs import (
    _sanitize_intrinsics_with_pads,
    prepare_worldact_object_inputs,
    pose_roundtrip_error,
    worldact_c2w_to_opengl_c2w,
)


def _tiny_png(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _look_at_c2w(eye: np.ndarray, target: np.ndarray = np.zeros(3), up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> list:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / (np.linalg.norm(right) + 1e-8)
    true_up = np.cross(right, forward)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = -true_up
    c2w[:3, 2] = forward
    c2w[:3, 3] = eye
    return c2w.tolist()


def make_object_package(root: Path, *, num_anchors: int = 3, num_targets: int = 2) -> Path:
    pkg = root / "object_package"
    anchors_dir = pkg / "anchors"
    anchors_dir.mkdir(parents=True)
    (pkg / "object_local.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n0.5 0 0\n0 0.5 0\n0 0 0.5\n",
        encoding="utf-8",
    )
    (pkg / "normalization.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "center": [0.0, 0.0, 0.0],
                "radius": 1.0,
                "local_to_world": np.eye(4).tolist(),
                "world_to_local": np.eye(4).tolist(),
                "quantile": [0.02, 0.98],
                "num_gaussians": 4,
            }
        ),
        encoding="utf-8",
    )
    png = _tiny_png()
    mask = BytesIOPNG()
    anchors = []
    for i in range(num_anchors):
        (anchors_dir / f"frame_{i:03d}.png").write_bytes(png)
        (anchors_dir / f"frame_{i:03d}_mask.png").write_bytes(mask)
        angle = 2 * np.pi * i / num_anchors
        eye = np.array([2.0 * np.cos(angle), 2.0 * np.sin(angle), 0.5], dtype=np.float64)
        anchors.append(
            {
                "index": i,
                "source_view_index": i,
                "rgb_path": f"anchors/frame_{i:03d}.png",
                "mask_path": f"anchors/frame_{i:03d}_mask.png",
                "transform_matrix": _look_at_c2w(eye),
                "fl_x": 80.0,
                "fl_y": 80.0,
                "cx": 32.0,
                "cy": 32.0,
                "w": 64,
                "h": 64,
                "mask_area_ratio": 0.4,
                "quality_score": 1.0,
            }
        )
    (pkg / "anchors.json").write_text(
        json.dumps({"schema_version": "1.0", "image_size": 64, "anchors": anchors}),
        encoding="utf-8",
    )
    frames = []
    for i in range(num_targets):
        angle = 2 * np.pi * i / max(num_targets, 1) + 0.3
        eye = np.array([2.2 * np.cos(angle), 2.2 * np.sin(angle), 0.2], dtype=np.float64)
        frames.append(
            {
                "file_path": f"targets/frame_{i:03d}.png",
                "transform_matrix": _look_at_c2w(eye),
                "fl_x": 80.0,
                "fl_y": 80.0,
                "cx": 32.0,
                "cy": 32.0,
                "w": 64,
                "h": 64,
                "kind": "horizontal",
            }
        )
    (pkg / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "camera_model": "OPENCV",
                "fl_x": 80.0,
                "fl_y": 80.0,
                "cx": 32.0,
                "cy": 32.0,
                "w": 64,
                "h": 64,
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )
    files = []
    for path in sorted(pkg.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"path": path.relative_to(pkg).as_posix(), "sha256": digest})
    content = hashlib.sha256()
    for item in files:
        content.update(item["path"].encode())
        content.update(bytes.fromhex(item["sha256"]))
    (pkg / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "object_id": "obj_test",
                "object_name": "test",
                "prompt": "a complete test object",
                "pipeline": "artifixer3d",
                "model": "artifixer-14b",
                "anchor_count": num_anchors,
                "target_count": num_targets,
                "base_reconstruction_steps": 1000,
                "distillation_steps": 500,
                "run_artifixer3d_plus": False,
                "image_size": 64,
                "files": files,
                "input_sha256": content.hexdigest(),
                "created_at": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return pkg


def write_test_caption_h5(path: Path, *, caption: str = "a complete test object", nonzero: bool = True) -> Path:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((3, 4096), np.uint16(0x3F80)) if nonzero else np.zeros((1, 4096), dtype=np.uint16)
    with h5py.File(path, "w") as hf:
        dataset = hf.create_dataset("0", data=data)
        dataset.attrs["caption"] = caption
        dataset.attrs["text_encoder_model_id"] = "test-wan-text-encoder"
    return path


def BytesIOPNG() -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.new("L", (64, 64), color=255).save(buf, format="PNG")
    return buf.getvalue()


def test_pose_roundtrip_below_threshold():
    c2w = _look_at_c2w(np.array([1.5, 0.2, 0.7]))
    assert pose_roundtrip_error(c2w) < 1e-6
    opengl = worldact_c2w_to_opengl_c2w(c2w)
    assert np.allclose(opengl, np.asarray(c2w) @ CAMERA_CONVENTION_FLIP)


def test_sanitize_intrinsics_pad_resize_keeps_principal_point_projection():
    """Parking-style out-of-bounds cy must not be snapped to image center."""
    raw = {
        "camera_model": "OPENCV",
        "fl_x": 1464.4268798828125,
        "fl_y": 1464.4268798828125,
        "cx": 995.2000122070312,
        "cy": -201.60000610351562,
        "w": 512,
        "h": 512,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
    }
    out, pads = _sanitize_intrinsics_with_pads(raw)
    assert pads != (0, 0, 0, 0)
    assert 0.0 < out["cx"] < float(out["w"])
    assert 0.0 < out["cy"] < float(out["h"])
    # Center fallback would yield (256,256); pad-resize must differ.
    assert abs(out["cx"] - 256.0) > 1.0 or abs(out["cy"] - 256.0) > 1.0
    assert out["fl_x"] > 0 and out["fl_y"] > 0


def test_adapter_colmap_dir_is_used_by_artifixer3d_materialize(tmp_path: Path):
    """Regression: materialize must read synthetic_colmap/sparse/0, not ./sparse/0."""
    from data_processing.artifixer3d import (
        artifixer3d_paths,
        load_prepared_scene,
        materialize_distillation_input,
    )

    pkg = make_object_package(tmp_path, num_anchors=3, num_targets=2)
    caption_h5 = write_test_caption_h5(tmp_path / "caption.h5")
    prepared = prepare_worldact_object_inputs(
        pkg,
        tmp_path / "out",
        render_target_views=False,
        caption_h5=caption_h5,
    )
    split = json.loads(prepared.split_path.read_text(encoding="utf-8"))
    entry = split["test"][prepared.scene_id]
    assert entry["image_root"] == "."
    assert entry["colmap_dir"] == "synthetic_colmap"

    scene = load_prepared_scene(prepared.scene_root, prepared.split_path, prepared.scene_id)
    assert scene.colmap_dir.resolve() == (prepared.scene_root / "synthetic_colmap").resolve()
    assert (scene.colmap_dir / "sparse" / "0" / "points3D.bin").is_file()
    # Must NOT resolve colmap_dir to scene root (legacy bug).
    assert scene.colmap_dir.resolve() != prepared.scene_root.resolve()

    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    for idx in range(prepared.num_targets + prepared.num_anchors):
        src = prepared.scene_root / "images" / f"{idx:05d}.png"
        (pred_dir / f"{idx:05d}.png").write_bytes(src.read_bytes())

    paths = artifixer3d_paths(scene, prepared.scene_root / "artifixer3d", None, steps=10)
    materialize_distillation_input(scene, paths, pred_dir)
    assert (paths.distillation_input_dir / "sparse" / "0" / "points3D.bin").is_file()
    assert (paths.distillation_input_dir / "images").is_dir()
    assert any((paths.distillation_input_dir / "images").iterdir())


def test_prepare_split_loads_in_reconstructed_colmap_dataset(tmp_path: Path):
    pkg = make_object_package(tmp_path, num_anchors=3, num_targets=2)
    caption_h5 = write_test_caption_h5(tmp_path / "caption.h5")
    prepared = prepare_worldact_object_inputs(
        pkg,
        tmp_path / "out",
        render_target_views=False,
        caption_h5=caption_h5,
    )

    assert prepared.num_anchors == 3
    assert prepared.num_targets == 2
    assert prepared.target_indices == [0, 1]
    assert prepared.selected_indices == [2, 3, 4]

    split = json.loads(prepared.split_path.read_text(encoding="utf-8"))
    entry = split["test"][prepared.scene_id]
    for key in (
        "transforms_path",
        "image_root",
        "render_dir",
        "opacity_dir",
        "selected_indices_path",
        "target_indices_path",
        "prompt_path",
        "camera_scale",
    ):
        assert key in entry
    assert entry["has_gt"] is False
    assert ".." not in entry["render_dir"]
    assert Path(entry["render_dir"]).is_absolute() is False

    transforms = json.loads(prepared.transforms_path.read_text(encoding="utf-8"))
    assert len(transforms["frames"]) == 5
    # Targets first.
    assert transforms["frames"][0]["file_path"].endswith("00000.png")
    assert transforms["frames"][2]["file_path"].endswith("00002.png")

    summary = json.loads((prepared.scene_root / "prepare_summary.json").read_text(encoding="utf-8"))
    assert summary["max_pose_roundtrip_error"] < 1e-6

    # COLMAP binaries exist and points are non-empty.
    points = prepared.scene_root / "synthetic_colmap/sparse/0/points3D.bin"
    assert points.is_file()
    count = struct.unpack("<Q", points.read_bytes()[:8])[0]
    assert count > 0

    from model_eval.datasets.reconstructed_colmap_eval import ReconstructedColmapEvalDataset
    from model_training.data.utils import NeighborSelectionMode
    import torch
    from unittest.mock import patch
    from model_eval.datasets import reconstructed_colmap_eval

    with patch.object(
        reconstructed_colmap_eval,
        "load_encoded_prompt",
        return_value=(torch.zeros(1, 1, dtype=torch.bfloat16), "prompt"),
    ):
        dataset = ReconstructedColmapEvalDataset(
            split="test",
            split_path=prepared.split_path,
            num_views=2,
            neighbor_selection_mode=NeighborSelectionMode.CONSECUTIVE,
            max_test_frames=2,
            use_target_indices=True,
        )
        assert len(dataset) >= 1
        item = dataset[0]
        assert "rgb_rendered" in item
        assert item["rgb_rendered"].ndim == 4


def test_adapter_writes_real_target_renders_instead_of_placeholders(tmp_path: Path, monkeypatch):
    from data_processing import worldact_object_inputs as adapter

    pkg = make_object_package(tmp_path, num_anchors=3, num_targets=2)

    def fake_render_targets(ply_path, frame_specs, render_dir, opacity_dir, *, device):
        assert ply_path.name == "object_local.ply"
        assert device == "cuda"
        stats = []
        for spec in frame_specs:
            Image.new("RGB", (64, 64), color=(220, 120, 20)).save(render_dir / spec["name"])
            Image.new("L", (64, 64), color=128).save(opacity_dir / spec["name"])
            stats.append({"name": spec["name"], "visible_ratio": 0.25, "alpha_max": 0.5})
        return stats

    monkeypatch.setattr(adapter, "_render_target_views", fake_render_targets)
    caption_h5 = write_test_caption_h5(tmp_path / "caption.h5")
    prepared = prepare_worldact_object_inputs(pkg, tmp_path / "rendered", caption_h5=caption_h5)

    image_pixel = Image.open(prepared.scene_root / "images/00000.png").getpixel((0, 0))
    render_root = (
        prepared.scene_root
        / "recon_results"
        / prepared.scene_id
        / "reconstruction"
        / prepared.scene_id
        / "ours_0"
    )
    render_pixel = Image.open(render_root / "renders/00000.png").getpixel((0, 0))
    opacity_pixel = Image.open(render_root / "opacity/00000.png").getpixel((0, 0))
    assert image_pixel == (32, 32, 32)
    assert render_pixel == (220, 120, 20)
    assert opacity_pixel == 128

    summary = json.loads((prepared.scene_root / "prepare_summary.json").read_text(encoding="utf-8"))
    assert summary["render_target_views"] is True
    assert len(summary["target_render_stats"]) == 2


def test_adapter_encodes_manifest_prompt_instead_of_writing_zero_placeholder(tmp_path: Path, monkeypatch):
    from data_processing import worldact_object_inputs as adapter

    pkg = make_object_package(tmp_path, num_anchors=3, num_targets=2)
    captured = {}

    def fake_writer(path, caption, *, text_encoder_model_id, text_encoder_max_sequence_length):
        captured.update(
            caption=caption,
            text_encoder_model_id=text_encoder_model_id,
            text_encoder_max_sequence_length=text_encoder_max_sequence_length,
        )
        write_test_caption_h5(path, caption=caption)
        return {
            "caption": caption,
            "dataset_name": "0",
            "num_tokens": 3,
            "embedding_dim": 4096,
            "source": "encoded",
            "text_encoder_model_id": text_encoder_model_id,
        }

    monkeypatch.setattr(adapter, "_write_caption_embedding_h5", fake_writer)
    prepared = prepare_worldact_object_inputs(
        pkg,
        tmp_path / "encoded",
        render_target_views=False,
        caption_text="a single isolated white pickup truck",
    )

    assert captured["caption"] == "a single isolated white pickup truck"
    assert captured["text_encoder_model_id"].endswith("Wan2.1-T2V-14B-Diffusers")
    info = adapter._validate_caption_h5(
        prepared.scene_root / "captions" / prepared.scene_id / "caption.h5"
    )
    assert info["num_tokens"] == 3
    summary = json.loads((prepared.scene_root / "prepare_summary.json").read_text(encoding="utf-8"))
    assert summary["caption"]["source"] == "encoded"


def test_adapter_rejects_all_zero_precomputed_caption(tmp_path: Path):
    pkg = make_object_package(tmp_path, num_anchors=3, num_targets=2)
    zero_caption = write_test_caption_h5(tmp_path / "zero_caption.h5", nonzero=False)

    with pytest.raises(ValueError, match="all zero"):
        prepare_worldact_object_inputs(
            pkg,
            tmp_path / "invalid_caption",
            render_target_views=False,
            caption_h5=zero_caption,
        )
