from __future__ import annotations

import torch

from model_training.pipeline.roi_zoom import (
    CropBox,
    adjust_normalized_ks,
    crop_resize_hw,
    paste_hw,
    tight_square_crop_from_mask,
)


def test_tight_square_crop_uses_clip_union_not_a_local_patch():
    mask = torch.zeros(3, 32, 32)
    mask[0, 4:12, 4:12] = 1.0
    mask[2, 20:28, 20:28] = 1.0
    crop = tight_square_crop_from_mask(mask, threshold=0.5, context_scale=1.0, min_side=8)
    assert crop is not None
    assert crop.x0 <= 4 and crop.y0 <= 4
    assert crop.x1 >= 28 and crop.y1 >= 28
    assert crop.width == crop.height


def test_crop_resize_and_paste_restore_outside_crop():
    canvas = torch.zeros(1, 1, 3, 16, 16)
    canvas[..., 4:8, 4:8] = 0.25
    crop = CropBox(4, 4, 8, 8)
    zoomed = crop_resize_hw(canvas, crop, 16, 16, mode="nearest")
    assert zoomed.shape[-2:] == (16, 16)
    assert float(zoomed[..., 0, 0].max()) == 0.25
    restored = paste_hw(torch.ones_like(canvas), zoomed, crop, mode="nearest")
    assert torch.allclose(restored[..., 4:8, 4:8], torch.full((1, 1, 3, 4, 4), 0.25))
    assert torch.allclose(restored[..., :4, :4], torch.ones(1, 1, 3, 4, 4))


def test_normalized_ks_shift_with_off_center_crop():
    ks = torch.zeros(1, 3, 3)
    ks[..., 0, 0] = 1.0
    ks[..., 1, 1] = 1.0
    ks[..., 2, 2] = 1.0
    # Principal point at image center: cx/W = 0.5 -> K[0, 2] = 0.
    crop = CropBox(0, 0, 8, 8)
    adjusted = adjust_normalized_ks(ks, crop, height=16, width=16)
    assert abs(float(adjusted[0, 0, 0]) - 2.0) < 1e-6
    assert abs(float(adjusted[0, 0, 2]) - 0.5) < 1e-6
