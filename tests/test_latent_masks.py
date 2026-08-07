from types import SimpleNamespace

import torch

from model_training.pipeline.latent_masks import (
    build_object_roi_masks,
    build_region_mask_masks,
)
from model_training.pipeline.pipeline_base import ArtifixerPipelineBase


def test_object_roi_separates_opacity_from_latent_condition():
    opacity = torch.zeros(1, 1, 8, 8)
    opacity[:, :, 3:5, 3:5] = 0.8

    masks = build_object_roi_masks(
        opacity, alpha_threshold=0.5, dilate_pixels=0, feather_pixels=0
    )

    assert masks.roi.shape == opacity.shape
    assert torch.all(masks.roi[:, :, :3] == 0)
    assert torch.all(masks.roi[:, :, 3:5, 3:5] == 1)
    assert torch.all(masks.latent_condition_mask[:, :, :3] == 1)
    assert torch.allclose(masks.latent_condition_mask[:, :, 3:5, 3:5], torch.full((1, 1, 2, 2), 0.8))
    assert torch.all(masks.hard_preserve_mask[:, :, :3] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 3:5, 3:5] == 0)


def test_roi_dilation_and_feather_are_bounded():
    opacity = torch.zeros(1, 1, 9, 9)
    opacity[:, :, 4, 4] = 1
    masks = build_object_roi_masks(opacity, alpha_threshold=0.5, dilate_pixels=1, feather_pixels=1)

    assert masks.roi[0, 0, 4, 4] == 1
    assert masks.roi[0, 0, 3, 3] > 0
    assert masks.roi.min() >= 0 and masks.roi.max() <= 1
    assert masks.latent_condition_mask.min() >= 0 and masks.latent_condition_mask.max() <= 1


def test_latent_mask_pooling_is_conservative():
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=2)),
    )
    mask = torch.zeros(1, 5, 4, 4)
    mask[:, :, 2:4, 2:4] = 1

    latent_max = ArtifixerPipelineBase._pixel_mask_to_latent(dummy, mask, True, reduction="max")
    latent_min = ArtifixerPipelineBase._pixel_mask_to_latent(dummy, 1 - mask, True, reduction="min")

    assert latent_max.shape == (1, 1, 2, 2, 2)
    assert latent_min.shape == latent_max.shape
    # A latent block is editable if any pixel is editable, but hard-preserved
    # only if every pixel in its source block is outside the ROI.
    assert torch.all(latent_max[:, :, :, 0, 0] == 0)
    assert torch.all(latent_min[:, :, :, 0, 0] == 1)


def test_prepare_latents_and_hard_preserve():
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=2)),
        transformer=SimpleNamespace(_cp_mesh=None),
    )
    dummy._pixel_mask_to_latent = lambda mask, is_first_chunk, reduction="max": (
        ArtifixerPipelineBase._pixel_mask_to_latent(dummy, mask, is_first_chunk, reduction=reduction)
    )
    condition = torch.ones(1, 1, 2, 2, 2)
    opacity = torch.zeros(1, 5, 4, 4)
    condition_mask = torch.ones_like(opacity)
    latents = ArtifixerPipelineBase.prepare_latents(dummy, condition, opacity, True, condition_mask)
    assert torch.equal(latents, condition)

    hard = torch.ones_like(condition)
    noisy = torch.zeros_like(condition)
    preserved = ArtifixerPipelineBase.apply_hard_preserve(noisy, condition, hard)
    assert torch.equal(preserved, condition)


def test_region_mask_forces_generation_only_inside_explicit_mask():
    edit_mask = torch.zeros(1, 1, 8, 8)
    edit_mask[:, :, 2:6, 3:5] = 1

    masks = build_region_mask_masks(
        edit_mask,
        threshold=0.5,
        dilate_pixels=0,
        feather_pixels=0,
        edit_strength=1.0,
    )

    assert torch.equal(masks.roi, edit_mask)
    assert torch.all(masks.latent_condition_mask[:, :, :2] == 1)
    assert torch.all(masks.latent_condition_mask[:, :, 2:6, 3:5] == 0)
    assert torch.all(masks.hard_preserve_mask[:, :, :2] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 2:6, 3:5] == 0)
