"""Tight object-ROI crop/zoom used to raise effective VAE resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CropBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


def tight_square_crop_from_mask(
    mask: torch.Tensor,
    *,
    threshold: float = 0.01,
    context_scale: float = 1.15,
    min_side: int = 64,
) -> CropBox | None:
    """Return one in-bounds square crop around the union of a clip ROI.

    ``mask`` is ``(T, H, W)`` or ``(H, W)``. A shared crop keeps multi-view
    zoom stable so repaired texture does not drift between frames.
    """
    if mask.ndim == 2:
        union = mask
    elif mask.ndim == 3:
        union = mask.amax(dim=0)
    else:
        raise ValueError(f"mask must be (H, W) or (T, H, W), got {tuple(mask.shape)}")
    if context_scale < 1.0:
        raise ValueError(f"context_scale must be at least 1, got {context_scale}")
    if min_side <= 0:
        raise ValueError(f"min_side must be positive, got {min_side}")

    selected = union >= float(threshold)
    if not bool(selected.any()):
        return None
    ys, xs = torch.nonzero(selected, as_tuple=True)
    height, width = int(union.shape[0]), int(union.shape[1])
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    side = max(int(min_side), int(math.ceil(max(bbox_w, bbox_h) * float(context_scale))))
    side = min(side, width, height)
    center_x = 0.5 * (float(xs.min()) + float(xs.max()) + 1.0)
    center_y = 0.5 * (float(ys.min()) + float(ys.max()) + 1.0)
    x0 = int(round(center_x - side / 2.0))
    y0 = int(round(center_y - side / 2.0))
    x0 = min(max(0, x0), width - side)
    y0 = min(max(0, y0), height - side)
    return CropBox(x0=x0, y0=y0, x1=x0 + side, y1=y0 + side)


def _interpolate(image: torch.Tensor, height: int, width: int, *, mode: str) -> torch.Tensor:
    if height <= 0 or width <= 0:
        raise ValueError("output height and width must be positive")
    if image.shape[-2] == height and image.shape[-1] == width:
        return image
    align_corners = False if mode in {"bilinear", "bicubic"} else None
    kwargs = {"mode": mode, "align_corners": align_corners} if align_corners is not None else {"mode": mode}
    return F.interpolate(image.float(), size=(height, width), **kwargs).to(dtype=image.dtype)


def crop_resize_hw(
    tensor: torch.Tensor,
    crop: CropBox,
    height: int,
    width: int,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Crop then resize a tensor whose last two axes are ``H, W``."""
    if crop.width <= 0 or crop.height <= 0:
        raise ValueError(f"crop must be non-empty, got {crop}")
    if tensor.shape[-2] < crop.y1 or tensor.shape[-1] < crop.x1:
        raise ValueError(
            f"crop {crop.as_list()} is out of bounds for spatial size {(tensor.shape[-2], tensor.shape[-1])}"
        )
    cropped = tensor[..., crop.y0 : crop.y1, crop.x0 : crop.x1]
    leading = cropped.shape[:-2]
    source_h, source_w = cropped.shape[-2:]
    flat = cropped.reshape(-1, 1, source_h, source_w)
    resized = _interpolate(flat, height, width, mode=mode)
    return resized.reshape(*leading, height, width)


def resize_hw(
    tensor: torch.Tensor,
    height: int,
    width: int,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize a tensor whose last two axes are ``H, W``."""
    leading = tensor.shape[:-2]
    source_h, source_w = tensor.shape[-2:]
    flat = tensor.reshape(-1, 1, source_h, source_w)
    resized = _interpolate(flat, height, width, mode=mode)
    return resized.reshape(*leading, height, width)


def paste_hw(
    canvas: torch.Tensor,
    zoomed: torch.Tensor,
    crop: CropBox,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize a zoomed tensor back into ``crop`` on ``canvas``."""
    restored = resize_hw(zoomed, crop.height, crop.width, mode=mode)
    if restored.shape[:-2] != canvas.shape[:-2]:
        raise ValueError(
            f"canvas leading dims {tuple(canvas.shape[:-2])} must match zoomed {tuple(restored.shape[:-2])}"
        )
    out = canvas.clone()
    out[..., crop.y0 : crop.y1, crop.x0 : crop.x1] = restored
    return out


def crop_resize_camera_rays(
    rays: torch.Tensor,
    crop: CropBox,
    height: int,
    width: int,
) -> torch.Tensor:
    """Crop/resize Plucker rays with layout ``(..., H, W, 6)``."""
    if rays.shape[-1] != 6:
        raise ValueError(f"camera_rays must end with 6 channels, got {tuple(rays.shape)}")
    return crop_resize_hw(rays.movedim(-1, -3), crop, height, width, mode="bilinear").movedim(-3, -1)


def adjust_normalized_ks(
    ks: torch.Tensor,
    crop: CropBox,
    height: int,
    width: int,
) -> torch.Tensor:
    """Adjust normalized pinhole ``K`` after a crop that is resized to ``(height, width)``.

    ``K`` stores ``fx/W``, ``fy/H``, and ``cx/W - 0.5`` as in
    ``model_training.data.utils._intrinsics_to_K``.
    """
    if ks.shape[-2:] != (3, 3):
        raise ValueError(f"Ks must end with (3, 3), got {tuple(ks.shape)}")
    if height <= 0 or width <= 0:
        raise ValueError("output height and width must be positive")
    scale_x = float(width) / float(crop.width)
    scale_y = float(height) / float(crop.height)
    fx = ks[..., 0, 0] * scale_x
    fy = ks[..., 1, 1] * scale_y
    cx = (ks[..., 0, 2] + 0.5) * float(width)
    cy = (ks[..., 1, 2] + 0.5) * float(height)
    cx_norm = (cx - float(crop.x0)) / float(crop.width)
    cy_norm = (cy - float(crop.y0)) / float(crop.height)
    out = ks.clone()
    out[..., 0, 0] = fx
    out[..., 1, 1] = fy
    out[..., 0, 2] = cx_norm - 0.5
    out[..., 1, 2] = cy_norm - 0.5
    return out
