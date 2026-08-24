"""Local texture-detail scoring used to identify blurry regions inside a repair ROI."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_LUMA_WEIGHTS = (0.299, 0.587, 0.114)
_LAPLACIAN_KERNEL = ((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0))


def _to_luma(rgb: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, H, W)`` RGB in ``[0, 1]`` to ``(..., H, W)`` luma."""
    if rgb.shape[-3] != 3:
        raise ValueError(f"rgb must have 3 channels in dim -3, got shape {tuple(rgb.shape)}")
    weights = rgb.new_tensor(_LUMA_WEIGHTS).view(*([1] * (rgb.ndim - 3)), 3, 1, 1)
    return (rgb * weights).sum(dim=-3)


def compute_local_detail_energy(rgb: torch.Tensor, *, local_window: int = 9) -> torch.Tensor:
    """Compute a local, region-level high-frequency energy map from rendered RGB.

    Args:
        rgb: ``(..., 3, H, W)`` values in ``[0, 1]``.
        local_window: Average-pool window (in pixels) used to smooth the raw
            per-pixel Laplacian magnitude into a region-level detail density,
            so isolated edge pixels don't dominate the score.

    Returns:
        ``(..., H, W)`` non-negative, unnormalized detail energy.
    """
    if rgb.ndim < 3:
        raise ValueError(f"rgb must have shape (..., 3, H, W), got {tuple(rgb.shape)}")
    if local_window < 1:
        raise ValueError(f"local_window must be positive, got {local_window}")

    luma = _to_luma(rgb).float()
    leading_shape = luma.shape[:-2]
    height, width = luma.shape[-2:]
    flat = luma.reshape(-1, 1, height, width)

    # Replicate padding avoids fabricating a fake edge at the image border
    # (zero padding would read as a sharp drop-off against a non-zero image).
    kernel = flat.new_tensor(_LAPLACIAN_KERNEL).view(1, 1, 3, 3)
    padded = F.pad(flat, (1, 1, 1, 1), mode="replicate")
    energy = F.conv2d(padded, kernel).abs()

    if local_window > 1:
        radius = local_window // 2
        padded_energy = F.pad(energy, (radius, radius, radius, radius), mode="replicate")
        energy = F.avg_pool2d(padded_energy, kernel_size=local_window, stride=1, padding=0)
        # An even window can leave one extra row/col; crop back to (H, W).
        energy = energy[..., :height, :width]

    return energy.reshape(*leading_shape, height, width)


def normalize_detail_score(
    energy: torch.Tensor,
    roi: torch.Tensor | None = None,
    *,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
) -> torch.Tensor:
    """Rescale per-frame detail energy to ``[0, 1]`` via percentile clipping.

    Normalization statistics are computed independently per leading-batch
    plane (all dims except the trailing ``H, W``), restricted to ``roi > 0``
    pixels when a non-empty ROI is given for that plane. This means the
    lowest-detail pixels *within a given frame's ROI* always score near zero,
    which is what drives repair toward the locally worst-detail regions.
    """
    if not 0.0 <= percentile_low < percentile_high <= 100.0:
        raise ValueError(
            f"percentile_low/high must satisfy 0 <= low < high <= 100, got {percentile_low}, {percentile_high}"
        )

    energy = energy.float()
    leading_shape = energy.shape[:-2]
    height, width = energy.shape[-2:]
    flat_energy = energy.reshape(-1, height * width)

    if roi is None:
        flat_roi = torch.ones_like(flat_energy, dtype=torch.bool)
    else:
        if roi.shape != energy.shape:
            raise ValueError(f"roi must have the same shape as energy, got {tuple(roi.shape)} vs {tuple(energy.shape)}")
        flat_roi = (roi.reshape(-1, height * width) > 0)

    low_q = float(percentile_low) / 100.0
    high_q = float(percentile_high) / 100.0
    scores = torch.empty_like(flat_energy)
    for i in range(flat_energy.shape[0]):
        mask = flat_roi[i]
        values = flat_energy[i][mask] if bool(mask.any()) else flat_energy[i]
        lo = torch.quantile(values, low_q)
        hi = torch.quantile(values, high_q)
        denom = (hi - lo).clamp_min(1e-8)
        scores[i] = ((flat_energy[i] - lo) / denom).clamp(0.0, 1.0)

    return scores.reshape(*leading_shape, height, width)


def compute_texture_detail_score(
    rgb: torch.Tensor,
    roi: torch.Tensor | None = None,
    *,
    local_window: int = 9,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
) -> torch.Tensor:
    """Score rendered RGB by local texture detail, normalized to ``[0, 1]``.

    High score means locally sharp/detailed; low score means locally blurry
    or texture-starved. Intended as a drop-in replacement for ``opacity`` in
    the ROI-internal ``latent_condition_mask`` mixing formula, so that
    low-detail regions get pushed toward regeneration instead of being
    preserved purely based on geometric opacity.
    """
    energy = compute_local_detail_energy(rgb, local_window=local_window)
    return normalize_detail_score(
        energy,
        roi=roi,
        percentile_low=percentile_low,
        percentile_high=percentile_high,
    )
