"""Utilities for separating rendered opacity from latent edit regions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LatentMaskBundle:
    """Pixel-space masks used by the inference pipeline.

    ``roi`` is the soft region where generation is allowed.  The mixing mask
    keeps the current opacity semantics inside that region, while preserving
    the rendered condition outside it.  The hard mask is used to clamp the
    far background after every denoising step.
    """

    roi: torch.Tensor
    latent_condition_mask: torch.Tensor
    hard_preserve_mask: torch.Tensor


def build_object_roi_masks(
    opacity: torch.Tensor,
    *,
    alpha_threshold: float = 0.01,
    dilate_pixels: int = 16,
    feather_pixels: float = 4.0,
) -> LatentMaskBundle:
    """Build an object-centered generation ROI from rendered opacity.

    Args:
        opacity: ``(B, T, H, W)`` values in ``[0, 1]``.
        alpha_threshold: Pixels above this threshold seed the foreground.
        dilate_pixels: Radius of binary spatial dilation in input pixels.
        feather_pixels: Average-pool radius used to soften the ROI edge.

    The true opacity is never altered.  Outside the ROI the returned
    ``latent_condition_mask`` is one, so the rendered condition (typically
    black background) is used instead of random noise.  Inside the ROI it is
    equal to opacity, preserving the existing repair behavior.
    """
    if opacity.ndim != 4:
        raise ValueError(f"opacity must have shape (B, T, H, W), got {tuple(opacity.shape)}")
    if not 0.0 <= alpha_threshold <= 1.0:
        raise ValueError(f"alpha_threshold must be in [0, 1], got {alpha_threshold}")
    if dilate_pixels < 0:
        raise ValueError(f"dilate_pixels must be non-negative, got {dilate_pixels}")
    if feather_pixels < 0.0:
        raise ValueError(f"feather_pixels must be non-negative, got {feather_pixels}")

    work = opacity.float().clamp(0.0, 1.0).reshape(-1, 1, *opacity.shape[-2:])
    roi = (work >= float(alpha_threshold)).float()
    if dilate_pixels:
        kernel = 2 * int(dilate_pixels) + 1
        roi = F.max_pool2d(roi, kernel_size=kernel, stride=1, padding=int(dilate_pixels))
    if feather_pixels:
        radius = max(1, int(round(float(feather_pixels))))
        kernel = 2 * radius + 1
        roi = F.avg_pool2d(roi, kernel_size=kernel, stride=1, padding=radius)
    roi = roi.reshape_as(work).reshape_as(opacity).clamp(0.0, 1.0).to(dtype=opacity.dtype)

    opacity_f = opacity.float().clamp(0.0, 1.0)
    roi_f = roi.float()
    latent_condition_mask = (1.0 - roi_f * (1.0 - opacity_f)).to(dtype=opacity.dtype)
    hard_preserve_mask = (1.0 - roi_f).to(dtype=opacity.dtype)
    return LatentMaskBundle(
        roi=roi,
        latent_condition_mask=latent_condition_mask,
        hard_preserve_mask=hard_preserve_mask,
    )


def build_region_mask_masks(
    edit_mask: torch.Tensor,
    *,
    threshold: float = 0.5,
    dilate_pixels: int = 0,
    feather_pixels: float = 4.0,
    edit_strength: float = 1.0,
) -> LatentMaskBundle:
    """Build forced-generation masks from an explicit local edit mask.

    Args:
        edit_mask: (B, T, H, W) values where white means edit and black means preserve.
        threshold: Values at or above this threshold seed the edit region.
        dilate_pixels: Radius of binary spatial dilation in input pixels.
        feather_pixels: Average-pool radius used to soften the edit boundary.
        edit_strength: Noise initialization strength inside the edit region.

    The transformer still receives the unmodified rendered opacity. Unlike the
    object-opacity ROI, an explicit edit mask can force generation in an opaque
    region: at full strength, latent_condition_mask is zero inside the mask and
    one outside it.
    """
    if edit_mask.ndim != 4:
        raise ValueError(f"edit_mask must have shape (B, T, H, W), got {tuple(edit_mask.shape)}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if dilate_pixels < 0:
        raise ValueError(f"dilate_pixels must be non-negative, got {dilate_pixels}")
    if feather_pixels < 0.0:
        raise ValueError(f"feather_pixels must be non-negative, got {feather_pixels}")
    if not 0.0 <= edit_strength <= 1.0:
        raise ValueError(f"edit_strength must be in [0, 1], got {edit_strength}")

    work = edit_mask.float().clamp(0.0, 1.0).reshape(-1, 1, *edit_mask.shape[-2:])
    roi = (work >= float(threshold)).float()
    if dilate_pixels:
        kernel = 2 * int(dilate_pixels) + 1
        roi = F.max_pool2d(roi, kernel_size=kernel, stride=1, padding=int(dilate_pixels))
    if feather_pixels:
        radius = max(1, int(round(float(feather_pixels))))
        kernel = 2 * radius + 1
        roi = F.avg_pool2d(roi, kernel_size=kernel, stride=1, padding=radius)
    roi = roi.reshape_as(work).reshape_as(edit_mask).clamp(0.0, 1.0).to(dtype=edit_mask.dtype)

    roi_f = roi.float()
    latent_condition_mask = (1.0 - float(edit_strength) * roi_f).to(dtype=edit_mask.dtype)
    hard_preserve_mask = (1.0 - roi_f).to(dtype=edit_mask.dtype)
    return LatentMaskBundle(
        roi=roi,
        latent_condition_mask=latent_condition_mask,
        hard_preserve_mask=hard_preserve_mask,
    )
