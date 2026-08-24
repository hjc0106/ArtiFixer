#!/usr/bin/env python3
"""Project source-view reconstruction confidence into an ArtiFixer trajectory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data_processing.camera_trajectories import (
    applied_transform_matrix,
    camera_intrinsics_for_frame,
    opengl_c2w_to_opencv_w2c,
)
from worldact.data.gaussians import GaussianScene
from worldact.data.poses import CameraPose
from worldact.rendering.rasterizer import rasterize_gaussian_contributors


_LUMA = (0.299, 0.587, 0.114)
_SOBEL_X = ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
_SOBEL_Y = ((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0))


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(array).to(device=device).permute(2, 0, 1).float() / 255.0


def save_gray(path: Path, values: np.ndarray) -> None:
    image = np.clip(values * 255.0, 0.0, 255.0).round().astype(np.uint8)
    Image.fromarray(image, mode="L").save(path)


def save_rgb(path: Path, values: np.ndarray) -> None:
    image = np.clip(values * 255.0, 0.0, 255.0).round().astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def camera_from_frame(
    transforms: dict,
    frame: dict,
    *,
    device: torch.device,
) -> CameraPose:
    intrinsics = camera_intrinsics_for_frame(transforms, frame)
    w2c = opengl_c2w_to_opencv_w2c(
        frame["transform_matrix"],
        applied_transform_matrix(transforms),
    )
    K = np.array(
        [
            [float(intrinsics["fl_x"]), 0.0, float(intrinsics["cx"])],
            [0.0, float(intrinsics["fl_y"]), float(intrinsics["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return CameraPose(
        extrinsic=torch.from_numpy(w2c.astype(np.float32)).to(device),
        intrinsic=torch.from_numpy(K).to(device),
        width=int(intrinsics["w"]),
        height=int(intrinsics["h"]),
    )


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    weights = rgb.new_tensor(_LUMA).view(3, 1, 1)
    return (rgb * weights).sum(dim=0, keepdim=True)


def _local_ssim_error(reference: torch.Tensor, rendered: torch.Tensor, window: int = 7) -> torch.Tensor:
    ref = _luma(reference).unsqueeze(0)
    pred = _luma(rendered).unsqueeze(0)
    pad = window // 2
    mu_x = F.avg_pool2d(ref, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(pred, window, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(ref * ref, window, stride=1, padding=pad) - mu_x.square()
    sigma_y = F.avg_pool2d(pred * pred, window, stride=1, padding=pad) - mu_y.square()
    sigma_xy = F.avg_pool2d(ref * pred, window, stride=1, padding=pad) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    return ((1.0 - ssim[0, 0]) * 0.5).clamp(0.0, 1.0)


def _gradient_error(reference: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
    kernel_x = reference.new_tensor(_SOBEL_X).view(1, 1, 3, 3) / 8.0
    kernel_y = reference.new_tensor(_SOBEL_Y).view(1, 1, 3, 3) / 8.0

    def magnitude(rgb: torch.Tensor) -> torch.Tensor:
        gray = _luma(rgb).unsqueeze(0)
        gray = F.pad(gray, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(gray, kernel_x)
        gy = F.conv2d(gray, kernel_y)
        return torch.sqrt(gx.square() + gy.square() + 1e-8)[0, 0]

    return (magnitude(reference) - magnitude(rendered)).abs().mul(4.0).clamp(0.0, 1.0)


def reconstruction_error(reference: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
    rgb = (reference - rendered).abs().mean(dim=0).mul(2.5).clamp(0.0, 1.0)
    structural = _local_ssim_error(reference, rendered)
    gradient = _gradient_error(reference, rendered)
    error = 0.45 * rgb + 0.35 * structural + 0.20 * gradient
    error = F.avg_pool2d(error[None, None], 9, stride=1, padding=4)[0, 0]
    return error.clamp(0.0, 1.0)


def robust_normalize(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    selected = values[valid]
    if selected.numel() == 0:
        return torch.zeros_like(values)
    lo = torch.quantile(selected.float(), 0.05)
    hi = torch.quantile(selected.float(), 0.95)
    return ((values - lo) / (hi - lo).clamp_min(1e-8)).clamp(0.0, 1.0)


def smoothstep(low: float, high: float, values: np.ndarray) -> np.ndarray:
    scaled = np.clip((values - low) / max(high - low, 1e-8), 0.0, 1.0)
    return scaled * scaled * (3.0 - 2.0 * scaled)


def colorize_confidence(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)[..., None]
    low = np.array((0.10, 0.32, 0.90), dtype=np.float32)
    mid = np.array((0.95, 0.64, 0.10), dtype=np.float32)
    high = np.array((0.12, 0.72, 0.38), dtype=np.float32)
    lower = low + np.minimum(values * 2.0, 1.0) * (mid - low)
    upper = mid + np.maximum(values * 2.0 - 1.0, 0.0) * (high - mid)
    return np.where(values <= 0.5, lower, upper)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument(
        "--reference-prepared-dir",
        type=Path,
        default=None,
        help=(
            "Prepared scene containing real selected/anchor images and their cameras. "
            "Defaults to --prepared-dir. Its selected views are rendered from the target "
            "PLY on the fly; pre-rendered placeholder images are never used as references."
        ),
    )
    parser.add_argument(
        "--roi-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory of per-frame float32 ROI .npy files. "
            "Defaults to <prepared-dir>/edit_masks."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opacity-threshold", type=float, default=0.01)
    parser.add_argument("--missing-alpha-low", type=float, default=0.03)
    parser.add_argument("--missing-alpha-high", type=float, default=0.35)
    parser.add_argument("--quality-low", type=float, default=0.40)
    parser.add_argument("--quality-high", type=float, default=0.72)
    parser.add_argument("--replace", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    prepared = args.prepared_dir.resolve()
    reference_prepared = (
        args.reference_prepared_dir.resolve()
        if args.reference_prepared_dir is not None
        else prepared
    )
    roi_dir = args.roi_dir.resolve() if args.roi_dir is not None else prepared / "edit_masks"
    if not roi_dir.is_dir():
        raise FileNotFoundError(f"ROI directory does not exist: {roi_dir}")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.replace:
        raise FileExistsError(f"{output} is not empty; pass --replace")
    output.mkdir(parents=True, exist_ok=True)
    for name in (
        "source_reference",
        "source_rendered",
        "source_error",
        "reconstruction_confidence",
        "reconstruction_confidence_color",
        "region_overlay",
        "region_high_precision",
        "region_low_precision",
        "region_missing",
        "noise_strength_preview",
    ):
        (output / name).mkdir(parents=True, exist_ok=True)

    split = json.loads((prepared / "split.json").read_text())
    metadata = next(iter(split["test"].values()))
    transforms = json.loads(resolve_path(prepared, metadata["transforms_path"]).read_text())
    frames = transforms["frames"]
    target_indices = json.loads(resolve_path(prepared, metadata["target_indices_path"]).read_text())
    render_dir = resolve_path(prepared, metadata["render_dir"])

    reference_split = json.loads((reference_prepared / "split.json").read_text())
    reference_metadata = next(iter(reference_split["test"].values()))
    reference_transforms = json.loads(
        resolve_path(reference_prepared, reference_metadata["transforms_path"]).read_text()
    )
    reference_frames = reference_transforms["frames"]
    selected_indices = json.loads(
        resolve_path(reference_prepared, reference_metadata["selected_indices_path"]).read_text()
    )
    reference_image_root = resolve_path(reference_prepared, reference_metadata["image_root"])
    scene = GaussianScene.from_ply(resolve_path(prepared, metadata["initial_object_ply"]))
    device = torch.device(args.device)
    scene.params = scene.params.to(device)

    num_gaussians = scene.num_gaussians
    total_mass = torch.zeros(num_gaussians, device=device)
    total_error_mass = torch.zeros_like(total_mass)
    per_view_error = []
    per_view_valid = []

    with torch.inference_mode():
        for frame_index in selected_indices:
            frame_index = int(frame_index)
            reference_frame = reference_frames[frame_index]
            camera = camera_from_frame(
                reference_transforms,
                reference_frame,
                device=device,
            )
            contributors = rasterize_gaussian_contributors(scene, camera)
            reference_path = reference_image_root / str(reference_frame["file_path"])
            reference = load_rgb(reference_path, device)
            rendered_view = scene.render(camera)
            rendered = (
                rendered_view.rgb - (1.0 - rendered_view.alpha[..., None])
            ).clamp(0.0, 1.0).permute(2, 0, 1)
            save_rgb(
                output / "source_reference" / f"{frame_index:05d}.png",
                reference.permute(1, 2, 0).cpu().numpy(),
            )
            save_rgb(
                output / "source_rendered" / f"{frame_index:05d}.png",
                rendered.permute(1, 2, 0).cpu().numpy(),
            )
            error = reconstruction_error(reference, rendered)
            save_gray(output / "source_error" / f"{frame_index:05d}.png", error.cpu().numpy())

            gaussian_ids = contributors["gaussian_ids"].to(torch.int64)
            pixel_ids = contributors["pixel_ids"].to(torch.int64)
            weights = contributors["weights"].float()
            mass = torch.bincount(gaussian_ids, weights=weights, minlength=num_gaussians)
            error_mass = torch.bincount(
                gaussian_ids,
                weights=weights * error.reshape(-1)[pixel_ids],
                minlength=num_gaussians,
            )
            valid = mass >= 1e-3
            view_error = error_mass / mass.clamp_min(1e-8)
            per_view_error.append(view_error)
            per_view_valid.append(valid)
            total_mass += mass
            total_error_mass += error_mass

    view_errors = torch.stack(per_view_error)
    view_valid = torch.stack(per_view_valid)
    support = view_valid.sum(dim=0)
    valid_gaussians = total_mass > 0
    mean_error = total_error_mass / total_mass.clamp_min(1e-8)
    masked_errors = torch.where(view_valid, view_errors, torch.zeros_like(view_errors))
    view_mean = masked_errors.sum(dim=0) / support.clamp_min(1)
    view_variance = (
        torch.where(view_valid, (view_errors - view_mean).square(), torch.zeros_like(view_errors)).sum(dim=0)
        / support.clamp_min(1)
    )
    error_norm = robust_normalize(mean_error, valid_gaussians)
    variance_norm = robust_normalize(view_variance, valid_gaussians & (support >= 2))
    support_score = (support.float() / min(3, len(selected_indices))).clamp(0.0, 1.0)
    gaussian_confidence = (
        0.65 * (1.0 - error_norm)
        + 0.20 * (1.0 - variance_norm)
        + 0.15 * support_score
    ).clamp(0.0, 1.0)
    gaussian_confidence[~valid_gaussians] = 0.0

    np.save(output / "gaussian_reconstruction_confidence.npy", gaussian_confidence.cpu().numpy())
    np.save(output / "gaussian_reprojection_error.npy", mean_error.cpu().numpy())
    np.save(output / "gaussian_view_variance.npy", view_variance.cpu().numpy())
    np.save(output / "gaussian_view_support.npy", support.cpu().numpy())

    summary = {
        "prepared_dir": os.path.relpath(prepared, output),
        "reference_prepared_dir": os.path.relpath(reference_prepared, output),
        "roi_dir": os.path.relpath(roi_dir, output),
        "source_frames": [int(index) for index in selected_indices],
        "target_frames": [int(index) for index in target_indices],
        "weights": {"reprojection": 0.65, "view_variance": 0.20, "view_support": 0.15},
        "thresholds": {
            "missing_alpha_low": args.missing_alpha_low,
            "missing_alpha_high": args.missing_alpha_high,
            "quality_low": args.quality_low,
            "quality_high": args.quality_high,
        },
        "gaussian_confidence_quantiles": {
            str(q): float(torch.quantile(gaussian_confidence[valid_gaussians].float(), q))
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
    }

    region_stats = {}
    with torch.inference_mode():
        for frame_index in target_indices:
            frame_index = int(frame_index)
            name = f"{frame_index:05d}.png"
            camera = camera_from_frame(transforms, frames[frame_index], device=device)
            contributors = rasterize_gaussian_contributors(scene, camera)
            gaussian_ids = contributors["gaussian_ids"].to(torch.int64)
            pixel_ids = contributors["pixel_ids"].to(torch.int64)
            weights = contributors["weights"].float()
            num_pixels = camera.height * camera.width
            opacity = torch.bincount(pixel_ids, weights=weights, minlength=num_pixels)
            confidence_mass = torch.bincount(
                pixel_ids,
                weights=weights * gaussian_confidence[gaussian_ids],
                minlength=num_pixels,
            )
            confidence = (confidence_mass / opacity.clamp_min(1e-8)).reshape(camera.height, camera.width)
            opacity = opacity.reshape(camera.height, camera.width).clamp(0.0, 1.0)
            confidence[opacity < args.opacity_threshold] = 0.0
            confidence_np = confidence.cpu().numpy().astype(np.float32)
            opacity_np = opacity.cpu().numpy().astype(np.float32)
            roi_path = roi_dir / f"{frame_index:05d}.npy"
            if not roi_path.is_file():
                raise FileNotFoundError(f"missing ROI for frame {frame_index}: {roi_path}")
            roi = np.load(roi_path, allow_pickle=False).astype(np.float32).clip(0.0, 1.0)

            missing_score = 1.0 - smoothstep(args.missing_alpha_low, args.missing_alpha_high, opacity_np)
            missing = roi * missing_score
            valid = roi * (1.0 - missing_score)
            high_gate = smoothstep(args.quality_low, args.quality_high, confidence_np)
            high = valid * high_gate
            low = valid * (1.0 - high_gate)
            noise = np.clip(0.28 * low + 0.85 * missing, 0.0, 1.0)

            rendered = np.asarray(Image.open(render_dir / name).convert("RGB"), dtype=np.float32) / 255.0
            heat = colorize_confidence(confidence_np)
            confidence_overlay = rendered * (1.0 - 0.58 * roi[..., None]) + heat * (0.58 * roi[..., None])
            region_color = (
                high[..., None] * np.array((0.10, 0.82, 0.35), dtype=np.float32)
                + low[..., None] * np.array((1.00, 0.58, 0.08), dtype=np.float32)
                + missing[..., None] * np.array((0.92, 0.12, 0.72), dtype=np.float32)
            )
            region_alpha = np.clip(high + low + missing, 0.0, 1.0)[..., None] * 0.62
            region_overlay = rendered * (1.0 - region_alpha) + region_color * 0.62

            save_gray(output / "reconstruction_confidence" / name, confidence_np)
            save_rgb(output / "reconstruction_confidence_color" / name, confidence_overlay)
            save_rgb(output / "region_overlay" / name, region_overlay)
            save_gray(output / "region_high_precision" / name, high)
            save_gray(output / "region_low_precision" / name, low)
            save_gray(output / "region_missing" / name, missing)
            save_gray(output / "noise_strength_preview" / name, noise)
            np.save(output / "reconstruction_confidence" / f"{frame_index:05d}.npy", confidence_np)

            roi_sum = max(float(roi.sum()), 1e-8)
            region_stats[str(frame_index)] = {
                "roi_pixels": float(roi.sum()),
                "high_fraction": float(high.sum() / roi_sum),
                "low_fraction": float(low.sum() / roi_sum),
                "missing_fraction": float(missing.sum() / roi_sum),
                "mean_confidence_nonmissing": float(
                    (confidence_np * valid).sum() / max(float(valid.sum()), 1e-8)
                ),
            }

    summary["region_stats"] = region_stats
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote reconstruction-confidence visualization to {output}")


if __name__ == "__main__":
    main()
