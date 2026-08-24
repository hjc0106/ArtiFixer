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


def remap_repair_priority(
    repair_priority: torch.Tensor,
    *,
    low_reference: float = 0.35,
    low_strength: float = 0.65,
    missing_reference: float = 0.85,
    missing_strength: float = 0.90,
) -> torch.Tensor:
    """Expand the compact three-region priority into an edit-strength mask.

    Texture-disorder priorities encode a fully low-precision pixel as 0.35 and
    a fully missing pixel as 0.85.  Treating those compact labels directly as
    edit strengths makes low-precision repairs almost invisible.  This
    piecewise-linear mapping preserves zero while independently assigning the
    desired strengths to the two semantic anchors.
    """
    if not 0.0 < low_reference < missing_reference <= 1.0:
        raise ValueError("repair-priority references must satisfy 0 < low < missing <= 1")
    if not 0.0 <= low_strength <= missing_strength <= 1.0:
        raise ValueError("repair-priority strengths must satisfy 0 <= low <= missing <= 1")
    priority = repair_priority.float().clamp(0.0, 1.0)
    low_branch = priority * (float(low_strength) / float(low_reference))
    high_mix = ((priority - float(low_reference)) / float(missing_reference - low_reference)).clamp(0.0, 1.0)
    high_branch = float(low_strength) + high_mix * float(missing_strength - low_strength)
    return torch.where(priority <= float(low_reference), low_branch, high_branch).clamp(0.0, 1.0)


def build_train_aligned_masks(
    opacity: torch.Tensor,
    disorder_score: torch.Tensor,
    *,
    alpha_threshold: float = 0.01,
    dilate_pixels: int = 16,
    feather_pixels: float = 4.0,
    preserve_threshold: float = 0.02,
    solid_opacity: float = 0.5,
) -> LatentMaskBundle:
    """Pixel-space ROI and hard-preserve masks for train-aligned disorder noise.

    Latent mixing is composed on the VAE grid by
    ``ArtifixerPipelineBase.build_train_aligned_condition_mask``. This helper
    only derives the object ROI and the two-layer hard-preserve region:
    outside the ROI, or solid pixels whose disorder is at or below
    ``preserve_threshold``. The returned ``latent_condition_mask`` is the
    training opacity mix inside the ROI and is not the final coverage-gated
    noise map.
    """
    if disorder_score.shape != opacity.shape:
        raise ValueError(
            "disorder_score and opacity must have the same shape, got "
            f"{tuple(disorder_score.shape)} and {tuple(opacity.shape)}"
        )
    if not bool(torch.isfinite(disorder_score).all()):
        raise ValueError("disorder_score must contain only finite values")
    if not 0.0 <= preserve_threshold < 1.0:
        raise ValueError(f"preserve_threshold must be in [0, 1), got {preserve_threshold}")
    if not 0.0 <= solid_opacity <= 1.0:
        raise ValueError(f"solid_opacity must be in [0, 1], got {solid_opacity}")

    object_masks = build_object_roi_masks(
        opacity,
        alpha_threshold=alpha_threshold,
        dilate_pixels=dilate_pixels,
        feather_pixels=feather_pixels,
    )
    roi_f = object_masks.roi.float()
    opacity_f = opacity.float().clamp(0.0, 1.0)
    disorder_f = disorder_score.float().clamp(0.0, 1.0)
    preserve_core = (roi_f > 0.0) & (opacity_f >= float(solid_opacity)) & (disorder_f <= float(preserve_threshold))
    hard_preserve_mask = torch.maximum(1.0 - roi_f, preserve_core.float()).to(dtype=opacity.dtype)
    return LatentMaskBundle(
        roi=object_masks.roi,
        latent_condition_mask=object_masks.latent_condition_mask,
        hard_preserve_mask=hard_preserve_mask,
    )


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


def build_repair_priority_masks(
    opacity: torch.Tensor,
    repair_priority: torch.Tensor,
    *,
    alpha_threshold: float = 0.01,
    dilate_pixels: int = 16,
    feather_pixels: float = 4.0,
    edit_strength: float = 1.0,
    preserve_threshold: float = 0.01,
    low_reference: float = 0.35,
    latent_low_strength: float = 0.65,
    missing_reference: float = 0.85,
    latent_missing_strength: float = 0.90,
) -> LatentMaskBundle:
    """Use a continuous repair-priority score inside an opacity-derived ROI.

    ``repair_priority`` is a compact semantic score: zero preserves the
    rendered condition, 0.35 denotes a low-precision core, and 0.85 denotes a
    missing core. The semantic anchors are remapped to independent latent edit
    strengths. Rendered opacity is used only to construct the ROI here;
    callers must continue passing the unmodified opacity to the Transformer.
    """
    if repair_priority.shape != opacity.shape:
        raise ValueError(
            "repair_priority and opacity must have the same shape, got "
            f"{tuple(repair_priority.shape)} and {tuple(opacity.shape)}"
        )
    if not bool(torch.isfinite(repair_priority).all()):
        raise ValueError("repair_priority must contain only finite values")
    if not 0.0 <= edit_strength <= 1.0:
        raise ValueError(f"edit_strength must be in [0, 1], got {edit_strength}")
    if not 0.0 <= preserve_threshold < 1.0:
        raise ValueError(f"preserve_threshold must be in [0, 1), got {preserve_threshold}")

    object_masks = build_object_roi_masks(
        opacity,
        alpha_threshold=alpha_threshold,
        dilate_pixels=dilate_pixels,
        feather_pixels=feather_pixels,
    )
    roi_f = object_masks.roi.float()
    priority_f = repair_priority.float().clamp(0.0, 1.0)
    mapped_priority = remap_repair_priority(
        priority_f,
        low_reference=low_reference,
        low_strength=latent_low_strength,
        missing_reference=missing_reference,
        missing_strength=latent_missing_strength,
    )
    edit_fraction = (float(edit_strength) * roi_f * mapped_priority).clamp(0.0, 1.0)
    latent_condition_mask = (1.0 - edit_fraction).to(dtype=opacity.dtype)
    editable = (roi_f > 0.0) & (priority_f > float(preserve_threshold))
    return LatentMaskBundle(
        roi=object_masks.roi,
        latent_condition_mask=latent_condition_mask,
        # Hard preservation is deliberately binary and independent of noise
        # strength.  Nonzero edit regions are allowed to denoise freely; zero
        # priority regions remain clamped to the rendered condition.
        hard_preserve_mask=(~editable).to(dtype=opacity.dtype),
    )


def build_local_refinement_masks(
    edit_mask: torch.Tensor,
    *,
    edit_strength: float = 0.15,
    preserve_threshold: float = 0.15,
) -> LatentMaskBundle:
    """Build continuous low-strength masks from a projected 3D edit score.

    The soft score is kept as the compositing ROI. Pixels at or below
    preserve_threshold are hard-clamped to the encoded render, while the
    transition band gets proportionally less noise than the editable core.
    """
    if edit_mask.ndim != 4:
        raise ValueError(f"edit_mask must have shape (B, T, H, W), got {tuple(edit_mask.shape)}")
    if not bool(torch.isfinite(edit_mask).all()):
        raise ValueError("edit_mask must contain only finite values")
    if not 0.0 <= edit_strength <= 1.0:
        raise ValueError(f"edit_strength must be in [0, 1], got {edit_strength}")
    if not 0.0 <= preserve_threshold < 1.0:
        raise ValueError(f"preserve_threshold must be in [0, 1), got {preserve_threshold}")

    roi = edit_mask.float().clamp(0.0, 1.0)
    latent_condition_mask = 1.0 - float(edit_strength) * roi
    hard_preserve_mask = (roi <= float(preserve_threshold)).to(roi.dtype)
    return LatentMaskBundle(
        roi=roi.to(dtype=edit_mask.dtype),
        latent_condition_mask=latent_condition_mask.to(dtype=edit_mask.dtype),
        hard_preserve_mask=hard_preserve_mask.to(dtype=edit_mask.dtype),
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


@dataclass(frozen=True)
class ExclusiveRegionMasks:
    """Mutually exclusive pixel regions for train-aligned denoise constraints."""

    missing: torch.Tensor
    low: torch.Tensor
    high_core: torch.Tensor
    transition: torch.Tensor


def _morphology_2d(mask: torch.Tensor, radius: int, *, erode: bool) -> torch.Tensor:
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    work = mask.float().clamp(0.0, 1.0)
    if radius == 0:
        return work
    kernel = 2 * int(radius) + 1
    flat = work.reshape(-1, 1, *work.shape[-2:])
    if erode:
        pooled = 1.0 - F.max_pool2d(1.0 - flat, kernel_size=kernel, stride=1, padding=int(radius))
    else:
        pooled = F.max_pool2d(flat, kernel_size=kernel, stride=1, padding=int(radius))
    return pooled.reshape_as(work).clamp(0.0, 1.0)


def build_exclusive_region_masks(
    opacity: torch.Tensor,
    disorder_score: torch.Tensor,
    roi: torch.Tensor,
    *,
    missing_score: torch.Tensor | None = None,
    solid_opacity: float = 0.5,
    high_precision_opacity: float = 0.8,
    preserve_threshold: float = 0.02,
    support_threshold: float = 0.10,
    missing_eps: float = 0.02,
    high_core_erode: int = 4,
    transition_ring: int = 8,
) -> ExclusiveRegionMasks:
    """Build missing / low-precision / eroded high-core regions plus a ring.

    Assignment is exclusive in this order: missing, low, high-core, then a
    ``transition_ring``-pixel band around those cores. High-opacity but
    high-disorder roof pixels stay in ``low`` even when they are solid.
    """
    if disorder_score.shape != opacity.shape:
        raise ValueError(
            "disorder_score and opacity must have the same shape, got "
            f"{tuple(disorder_score.shape)} and {tuple(opacity.shape)}"
        )
    if roi.shape != opacity.shape:
        raise ValueError(f"roi must match opacity, got {tuple(roi.shape)} and {tuple(opacity.shape)}")
    if missing_score is not None and missing_score.shape != opacity.shape:
        raise ValueError(
            "missing_score and opacity must have the same shape, got "
            f"{tuple(missing_score.shape)} and {tuple(opacity.shape)}"
        )
    if not 0.0 <= solid_opacity <= high_precision_opacity <= 1.0:
        raise ValueError("opacity thresholds must satisfy 0 <= solid <= high-precision <= 1")
    if not 0.0 <= preserve_threshold < 1.0:
        raise ValueError(f"preserve_threshold must be in [0, 1), got {preserve_threshold}")
    if not 0.0 <= support_threshold < 1.0:
        raise ValueError(f"support_threshold must be in [0, 1), got {support_threshold}")
    if high_core_erode < 0 or transition_ring < 0:
        raise ValueError("high_core_erode and transition_ring must be non-negative")

    in_roi = roi.float() > 0.0
    opacity_f = opacity.float().clamp(0.0, 1.0)
    disorder_f = disorder_score.float().clamp(0.0, 1.0)
    explicit_missing = (
        torch.zeros_like(opacity_f)
        if missing_score is None
        else missing_score.float().clamp(0.0, 1.0)
    )
    missing = in_roi & ((opacity_f < float(solid_opacity)) | (explicit_missing > float(missing_eps)))
    low = in_roi & ~missing & (opacity_f >= float(solid_opacity)) & (disorder_f > float(support_threshold))
    high_raw = (
        in_roi
        & ~missing
        & ~low
        & (opacity_f >= float(high_precision_opacity))
        & (disorder_f <= float(preserve_threshold))
    )
    high_core = _morphology_2d(high_raw.float(), int(high_core_erode), erode=True) >= 1.0
    high_core = high_core & ~missing & ~low
    cores = missing | low | high_core
    ring = _morphology_2d(cores.float(), int(transition_ring), erode=False) >= 1.0
    transition = in_roi & (ring | high_raw) & ~cores
    zeros = torch.zeros_like(opacity_f)
    return ExclusiveRegionMasks(
        missing=torch.where(missing, torch.ones_like(opacity_f), zeros).to(dtype=opacity.dtype),
        low=torch.where(low, torch.ones_like(opacity_f), zeros).to(dtype=opacity.dtype),
        high_core=torch.where(high_core, torch.ones_like(opacity_f), zeros).to(dtype=opacity.dtype),
        transition=torch.where(transition, torch.ones_like(opacity_f), zeros).to(dtype=opacity.dtype),
    )
