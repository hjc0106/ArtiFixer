from types import SimpleNamespace

import torch

from model_training.pipeline.latent_masks import (
    build_exclusive_region_masks,
    build_local_refinement_masks,
    build_object_roi_masks,
    build_region_mask_masks,
    build_repair_priority_masks,
    build_train_aligned_masks,
    remap_repair_priority,
)
from model_training.pipeline.pipeline_base import (
    ArtifixerPipelineBase,
    LATENT_CELL_HIGH,
    LATENT_CELL_LOW,
    LATENT_CELL_MISSING,
    LATENT_CELL_MIXED,
    hermite_smoothstep,
    mix_step_preserve_mask,
)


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


def test_explicit_edit_mask_uses_temporal_union_and_spatial_average():
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=2)),
    )
    edit = torch.zeros(1, 5, 4, 4)
    edit[:, 4, 2:4, 2:4] = 1.0

    latent = ArtifixerPipelineBase._pixel_edit_to_latent(dummy, edit, True)

    assert latent.shape == (1, 1, 2, 2, 2)
    # The edit in frame 4 is carried by the temporal union into the second
    # latent frame and its 2x2 spatial block remains fully editable.
    assert torch.all(latent[:, :, 0] == 0)
    assert latent[0, 0, 1, 1, 1] == 1
    assert torch.all(latent[0, 0, 1, :1, :] == 0)


def test_explicit_condition_mask_preserves_spatial_edit_fraction():
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=2)),
    )
    dummy._pixel_edit_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_edit_to_latent(dummy, mask, is_first_chunk)
    )
    condition = torch.ones(1, 5, 4, 4)
    condition[:, 4, 2:4, 2:4] = 0.6

    latent_condition = ArtifixerPipelineBase._pixel_condition_to_latent(
        dummy,
        condition,
        True,
    )

    assert latent_condition.shape == (1, 1, 2, 2, 2)
    assert torch.all(latent_condition[:, :, 0] == 1)
    assert torch.isclose(latent_condition[0, 0, 1, 1, 1], torch.tensor(0.6))


def test_prepare_latents_and_hard_preserve():
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=2)),
        transformer=SimpleNamespace(_cp_mesh=None),
    )
    dummy._pixel_mask_to_latent = lambda mask, is_first_chunk, reduction="max": (
        ArtifixerPipelineBase._pixel_mask_to_latent(dummy, mask, is_first_chunk, reduction=reduction)
    )
    dummy._pixel_edit_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_edit_to_latent(dummy, mask, is_first_chunk)
    )
    dummy._pixel_condition_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_condition_to_latent(dummy, mask, is_first_chunk)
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


def test_repair_priority_replaces_opacity_only_inside_object_roi():
    opacity = torch.zeros(1, 1, 6, 6)
    opacity[:, :, 2:4, 2:5] = 0.8
    priority = torch.zeros_like(opacity)
    priority[:, :, 2:4, 2] = 0.0
    priority[:, :, 2:4, 3] = 0.35
    priority[:, :, 2:4, 4] = 0.85

    masks = build_repair_priority_masks(
        opacity,
        priority,
        alpha_threshold=0.5,
        dilate_pixels=0,
        feather_pixels=0,
        edit_strength=1.0,
    )

    assert torch.all(masks.latent_condition_mask[:, :, :2] == 1)
    assert torch.all(masks.latent_condition_mask[:, :, 2:4, 2] == 1)
    assert torch.allclose(masks.latent_condition_mask[:, :, 2:4, 3], torch.full((1, 1, 2), 0.35))
    assert torch.allclose(masks.latent_condition_mask[:, :, 2:4, 4], torch.full((1, 1, 2), 0.10))
    assert torch.all(masks.hard_preserve_mask[:, :, :2] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 2:4, 2] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 2:4, 3:5] == 0)


def test_repair_priority_remap_keeps_zero_and_expands_semantic_anchors():
    priority = torch.tensor([0.0, 0.175, 0.35, 0.60, 0.85, 1.0])
    mapped = remap_repair_priority(priority)

    assert torch.allclose(
        mapped,
        torch.tensor([0.0, 0.325, 0.65, 0.775, 0.90, 0.90]),
    )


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


def test_local_refinement_uses_continuous_strength_and_hard_preserve_threshold():
    edit_mask = torch.tensor([[[[0.0, 0.05, 0.5, 1.0]]]])

    masks = build_local_refinement_masks(
        edit_mask,
        edit_strength=0.4,
        preserve_threshold=0.05,
    )

    assert torch.equal(masks.roi, edit_mask)
    assert torch.allclose(
        masks.latent_condition_mask,
        torch.tensor([[[[1.0, 0.98, 0.8, 0.6]]]]),
    )
    assert torch.equal(
        masks.hard_preserve_mask,
        torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]]),
    )


def _dummy_vae_pipe(temporal=4, spatial=8):
    dummy = SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=temporal, scale_factor_spatial=spatial)),
        transformer=SimpleNamespace(_cp_mesh=None),
    )
    dummy._pixel_mask_to_latent = lambda mask, is_first_chunk, reduction="max": (
        ArtifixerPipelineBase._pixel_mask_to_latent(dummy, mask, is_first_chunk, reduction=reduction)
    )
    dummy._pixel_edit_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_edit_to_latent(dummy, mask, is_first_chunk)
    )
    dummy._pixel_condition_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_condition_to_latent(dummy, mask, is_first_chunk)
    )
    dummy._pixel_mean_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase._pixel_mean_to_latent(dummy, mask, is_first_chunk)
    )
    dummy.pixel_preserve_to_latent = lambda mask, is_first_chunk: (
        ArtifixerPipelineBase.pixel_preserve_to_latent(dummy, mask, is_first_chunk)
    )
    dummy.build_train_aligned_condition_mask = lambda *args, **kwargs: (
        ArtifixerPipelineBase.build_train_aligned_condition_mask(dummy, *args, **kwargs)
    )
    dummy.prepare_latents = lambda *args, **kwargs: (
        ArtifixerPipelineBase.prepare_latents(dummy, *args, **kwargs)
    )
    dummy.prepare_hard_preserve_mask = lambda *args, **kwargs: (
        ArtifixerPipelineBase.prepare_hard_preserve_mask(dummy, *args, **kwargs)
    )
    return dummy


def test_train_aligned_zero_disorder_matches_training_opacity_mask():
    dummy = _dummy_vae_pipe()
    opacity = torch.full((1, 5, 16, 16), 0.7)
    disorder = torch.zeros_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.25,
        extra_noise_cap=0.20,
        is_first_chunk=True,
    )
    train_condition = dummy._pixel_mask_to_latent(opacity, True, reduction="max")

    assert torch.allclose(aligned.condition_mask, train_condition)
    assert torch.allclose(aligned.latent_noise_fraction, 1.0 - train_condition)
    assert torch.allclose(aligned.disorder_noise_extra, torch.zeros_like(aligned.disorder_noise_extra))
    assert torch.allclose(aligned.noise_distribution_shift, torch.zeros_like(aligned.noise_distribution_shift))


def test_train_aligned_caps_extra_noise_on_solid_geometry():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.ones_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.25,
        extra_noise_cap=0.20,
        is_first_chunk=True,
    )

    assert torch.allclose(aligned.training_expected_noise, torch.zeros_like(aligned.training_expected_noise))
    assert torch.allclose(aligned.disorder_noise_extra, torch.full_like(aligned.disorder_noise_extra, 0.20))
    assert torch.allclose(aligned.latent_noise_fraction, torch.full_like(aligned.latent_noise_fraction, 0.20))


def test_train_aligned_missing_opacity_keeps_full_training_noise():
    dummy = _dummy_vae_pipe()
    opacity = torch.zeros(1, 5, 16, 16)
    disorder = torch.ones_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.25,
        extra_noise_cap=0.20,
        is_first_chunk=True,
        roi=torch.ones_like(opacity),
    )

    assert torch.allclose(aligned.training_expected_noise, torch.ones_like(aligned.training_expected_noise))
    assert torch.allclose(aligned.latent_noise_fraction, torch.ones_like(aligned.latent_noise_fraction))


def test_train_aligned_high_precision_has_no_extra_noise():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.25,
        extra_noise_cap=0.20,
        is_first_chunk=True,
    )

    assert torch.allclose(aligned.latent_noise_fraction, torch.zeros_like(aligned.latent_noise_fraction))
    assert torch.allclose(aligned.disorder_noise_extra, torch.zeros_like(aligned.disorder_noise_extra))


def test_train_aligned_low_precision_noise_increases_monotonically():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    noises = []
    for disorder_value in (0.0, 0.4, 0.8, 1.0):
        aligned = dummy.build_train_aligned_condition_mask(
            opacity,
            torch.full_like(opacity, disorder_value),
            extra_noise_scale=0.25,
            extra_noise_cap=0.20,
            is_first_chunk=True,
        )
        noises.append(float(aligned.latent_noise_fraction.mean()))

    assert noises == sorted(noises)
    assert noises[0] == 0.0
    assert abs(noises[1] - 0.10) < 1e-6
    assert abs(noises[2] - 0.20) < 1e-6
    assert abs(noises[3] - 0.20) < 1e-6


def test_train_aligned_does_not_remap_compact_repair_priority_labels():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        torch.full_like(opacity, 0.35),
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
    )

    expected = min(0.15 * 0.35, 0.15)
    assert torch.allclose(aligned.latent_noise_fraction, torch.full_like(aligned.latent_noise_fraction, expected))
    assert float(aligned.latent_noise_fraction.max()) < 0.16


def test_train_aligned_uses_causal_4x8x8_vae_blocks():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    disorder[:, 3, 8:16, 8:16] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=1.0,
        extra_noise_cap=1.0,
        is_first_chunk=True,
    )

    assert aligned.disorder_noise_extra.shape == (1, 1, 2, 2, 2)
    assert torch.allclose(aligned.disorder_noise_extra[:, :, 0], torch.zeros(1, 1, 2, 2))
    expected_fraction = torch.tensor(0.25)
    expected_gate = hermite_smoothstep(0.10, 0.35, expected_fraction)
    assert torch.isclose(aligned.disorder_support_fraction[0, 0, 1, 1, 1], expected_fraction)
    assert torch.isclose(aligned.disorder_support_gate[0, 0, 1, 1, 1], expected_gate)
    assert torch.isclose(aligned.disorder_noise_before_gate[0, 0, 1, 1, 1], torch.tensor(1.0))
    assert torch.isclose(aligned.disorder_noise_extra[0, 0, 1, 1, 1], expected_gate)
    assert torch.allclose(aligned.disorder_noise_extra[0, 0, 1, 0, :], torch.zeros(2))
    assert torch.allclose(aligned.disorder_noise_extra[0, 0, 1, :, 0], torch.zeros(2))


def test_train_aligned_has_no_noise_outside_roi():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.ones_like(opacity)
    roi = torch.zeros_like(opacity)
    roi[:, :, :, 8:] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.25,
        extra_noise_cap=0.20,
        is_first_chunk=True,
        roi=roi,
    )

    assert torch.allclose(aligned.latent_noise_fraction[:, :, :, :, 0], torch.zeros(1, 1, 2, 2, 1))
    assert torch.allclose(aligned.disorder_noise_extra[:, :, :, :, 0], torch.zeros(1, 1, 2, 2, 1))
    assert torch.allclose(aligned.latent_noise_fraction[:, :, :, :, 1], torch.full((1, 1, 2, 2, 1), 0.20))


def test_train_aligned_masks_preserve_solid_low_disorder_and_outside_roi():
    opacity = torch.zeros(1, 1, 8, 8)
    opacity[:, :, 2:6, 2:6] = 1.0
    disorder = torch.zeros_like(opacity)
    disorder[:, :, 4:6, 2:6] = 1.0

    masks = build_train_aligned_masks(
        opacity,
        disorder,
        alpha_threshold=0.5,
        dilate_pixels=0,
        feather_pixels=0,
        preserve_threshold=0.02,
        solid_opacity=0.5,
    )

    assert torch.all(masks.hard_preserve_mask[:, :, :2] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 2:4, 2:6] == 1)
    assert torch.all(masks.hard_preserve_mask[:, :, 4:6, 2:6] == 0)
    assert torch.allclose(masks.latent_condition_mask[:, :, 2:6, 2:6], torch.ones(1, 1, 4, 4))


def test_train_aligned_prepare_latents_ignores_pixel_condition_mask():
    dummy = _dummy_vae_pipe()
    condition = torch.ones(1, 1, 2, 2, 2)
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    wrong_mask = torch.zeros_like(opacity)

    latents = dummy.prepare_latents(
        condition,
        opacity,
        True,
        latent_condition_mask=wrong_mask,
        texture_disorder=disorder,
    )

    assert torch.equal(latents, condition)


def test_train_aligned_single_pixel_support_does_not_spill():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    disorder[:, 3, 8, 8] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=1.0,
        extra_noise_cap=1.0,
        is_first_chunk=True,
    )

    assert float(aligned.disorder_support_fraction.max()) < 0.10
    assert torch.allclose(aligned.disorder_support_gate, torch.zeros_like(aligned.disorder_support_gate))
    assert torch.allclose(aligned.disorder_noise_extra, torch.zeros_like(aligned.disorder_noise_extra))
    assert torch.allclose(aligned.latent_noise_fraction, torch.zeros_like(aligned.latent_noise_fraction))


def test_train_aligned_gamma_reduces_mid_confidence_extra_noise():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.full_like(opacity, 0.5)

    linear = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        disorder_gamma=1.0,
    )
    powered = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        disorder_gamma=1.5,
    )

    expected_linear = 0.15 * 0.5
    expected_powered = 0.15 * (0.5 ** 1.5)
    assert torch.allclose(linear.disorder_noise_extra, torch.full_like(linear.disorder_noise_extra, expected_linear))
    assert torch.allclose(powered.disorder_noise_extra, torch.full_like(powered.disorder_noise_extra, expected_powered))
    assert float(powered.disorder_noise_extra.mean()) < float(linear.disorder_noise_extra.mean())


def test_train_aligned_gated_hard_preserve_follows_coverage_and_missing():
    dummy = _dummy_vae_pipe()
    solid = torch.ones(1, 5, 16, 16)
    missing = torch.zeros_like(solid)
    zero_disorder = torch.zeros_like(solid)
    full_disorder = torch.ones_like(solid)

    solid_clean = dummy.build_train_aligned_condition_mask(
        solid,
        zero_disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
    )
    missing_aligned = dummy.build_train_aligned_condition_mask(
        missing,
        zero_disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        roi=torch.ones_like(missing),
    )
    solid_core = dummy.build_train_aligned_condition_mask(
        solid,
        full_disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
    )

    assert torch.allclose(solid_clean.disorder_support_gate, torch.zeros_like(solid_clean.disorder_support_gate))
    assert torch.allclose(solid_clean.gated_hard_preserve, torch.ones_like(solid_clean.gated_hard_preserve))
    assert torch.allclose(missing_aligned.gated_hard_preserve, torch.zeros_like(missing_aligned.gated_hard_preserve))
    assert torch.allclose(solid_core.disorder_support_gate, torch.ones_like(solid_core.disorder_support_gate))
    assert torch.allclose(solid_core.gated_hard_preserve, torch.zeros_like(solid_core.gated_hard_preserve))

    gated = dummy.prepare_hard_preserve_mask(
        None,
        True,
        opacity=solid,
        texture_disorder=zero_disorder,
        train_aligned_gate_hard_preserve=True,
    )
    ungated = dummy.prepare_hard_preserve_mask(torch.zeros_like(solid), True)
    assert torch.equal(gated, solid_clean.gated_hard_preserve)
    assert torch.allclose(ungated, torch.zeros_like(ungated))


def test_train_aligned_gated_hard_preserve_fully_clamps_fractional_solid_cell():
    dummy = _dummy_vae_pipe()
    opacity = torch.full((1, 5, 16, 16), 0.7)
    disorder = torch.zeros_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        solid_opacity=0.5,
    )

    assert torch.allclose(aligned.training_expected_noise, torch.full_like(aligned.training_expected_noise, 0.3))
    assert torch.allclose(aligned.gated_hard_preserve, torch.ones_like(aligned.gated_hard_preserve))
    assert torch.allclose(aligned.latent_editable_support, torch.zeros_like(aligned.latent_editable_support))

    gated = dummy.prepare_hard_preserve_mask(
        None,
        True,
        opacity=opacity,
        texture_disorder=disorder,
        train_aligned_solid_opacity=0.5,
        train_aligned_gate_hard_preserve=True,
    )
    assert torch.allclose(gated, torch.ones_like(gated))


def test_train_aligned_gated_hard_preserve_keeps_mixed_missing_cell_editable():
    dummy = _dummy_vae_pipe()
    opacity = torch.full((1, 5, 16, 16), 0.7)
    opacity[:, 4, 0, 0] = 0.0
    disorder = torch.zeros_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        solid_opacity=0.5,
    )

    assert aligned.gated_hard_preserve[0, 0, 1, 0, 0] == 0.0
    assert aligned.latent_editable_support[0, 0, 1, 0, 0] == 1.0
    assert torch.all(aligned.gated_hard_preserve[0, 0, 1, 1:, :] == 1.0)
    assert torch.all(aligned.gated_hard_preserve[0, 0, 1, :, 1:] == 1.0)


def test_train_aligned_high_opacity_low_precision_is_not_high_core():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.full_like(opacity, 0.5)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        spill_cap=0.03,
    )

    assert torch.allclose(aligned.high_precision_fraction, torch.zeros_like(aligned.high_precision_fraction))
    assert torch.allclose(aligned.low_precision_purity, torch.ones_like(aligned.low_precision_purity))
    assert torch.allclose(aligned.high_precision_dominance, torch.zeros_like(aligned.high_precision_dominance))
    assert torch.allclose(aligned.disorder_noise_extra, aligned.extra_noise_before_spill_gate)
    assert torch.allclose(aligned.suppressed_spill, torch.zeros_like(aligned.suppressed_spill))
    assert torch.allclose(aligned.latent_cell_class, torch.full_like(aligned.latent_cell_class, LATENT_CELL_LOW))


def test_train_aligned_low_precision_core_keeps_full_extra_noise():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.ones_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        spill_cap=0.03,
    )

    assert torch.allclose(aligned.disorder_noise_extra, torch.full_like(aligned.disorder_noise_extra, 0.15))
    assert torch.allclose(aligned.high_precision_dominance, torch.zeros_like(aligned.high_precision_dominance))
    assert torch.allclose(aligned.latent_cell_class, torch.full_like(aligned.latent_cell_class, LATENT_CELL_LOW))


def test_train_aligned_high_precision_dominant_cell_uses_spill_cap():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    high = torch.ones(8, 8)
    high.view(-1)[52:] = 0
    disorder[:, :, 8:16, 8:16] = 1.0 - high

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        spill_cap=0.03,
    )

    assert aligned.high_precision_fraction[0, 0, 1, 1, 1] > 0.8
    assert aligned.high_precision_dominance[0, 0, 1, 1, 1] > 0.99
    raw = aligned.extra_noise_before_spill_gate[0, 0, 1, 1, 1]
    extra = aligned.disorder_noise_extra[0, 0, 1, 1, 1]
    assert raw > 0.03
    assert torch.isclose(extra, torch.tensor(0.03), atol=1e-5)
    assert aligned.latent_cell_class[0, 0, 1, 1, 1] == LATENT_CELL_HIGH
    assert torch.allclose(aligned.disorder_noise_extra[:, :, :, 0, :], torch.zeros(1, 1, 2, 1, 2))
    assert torch.allclose(aligned.disorder_noise_extra[:, :, :, :, 0], torch.zeros(1, 1, 2, 2, 1))


def test_train_aligned_missing_noise_ignores_spill_cap():
    dummy = _dummy_vae_pipe()
    opacity = torch.zeros(1, 5, 16, 16)
    disorder = torch.ones_like(opacity)

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        roi=torch.ones_like(opacity),
        spill_cap=0.03,
    )

    assert torch.allclose(aligned.training_expected_noise, torch.ones_like(aligned.training_expected_noise))
    assert torch.allclose(aligned.latent_noise_fraction, torch.ones_like(aligned.latent_noise_fraction))


def test_train_aligned_soft_preserve_mixes_high_dominance_without_binary_refill():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    pixel_hard = torch.zeros_like(opacity)

    preserve = dummy.prepare_hard_preserve_mask(
        pixel_hard,
        True,
        opacity=opacity,
        texture_disorder=disorder,
        train_aligned_soft_preserve=0.35,
    )

    assert preserve is not None
    assert torch.allclose(preserve, torch.full_like(preserve, 0.35))
    ungated = dummy.prepare_hard_preserve_mask(pixel_hard, True)
    assert torch.allclose(ungated, torch.zeros_like(ungated))


def test_explicit_missing_overrides_high_core_and_disables_soft_preserve():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    missing = torch.zeros_like(opacity)
    missing[:, 1:5, 8:10, 8:9] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        roi=torch.ones_like(opacity),
        spill_cap=0.03,
        missing_score=missing,
    )
    target = (0, 0, 1, 1, 1)
    assert aligned.missing_fraction[target] > 0.02
    assert aligned.high_precision_dominance[target] == 0.0
    assert aligned.latent_cell_class[target] == LATENT_CELL_MISSING

    preserve = dummy.prepare_hard_preserve_mask(
        torch.zeros_like(opacity),
        True,
        opacity=opacity,
        texture_disorder=disorder,
        train_aligned_roi=torch.ones_like(opacity),
        train_aligned_spill_cap=0.03,
        train_aligned_soft_preserve=0.35,
        region_missing=missing,
    )
    assert preserve is not None
    assert preserve[target] == 0.0


def test_explicit_missing_cell_bypasses_spill_cap():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    disorder[:, 1:5, 8:12, 8:12] = 1.0
    missing = torch.zeros_like(opacity)
    missing[:, 1:5, 8:10, 8:9] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        roi=torch.ones_like(opacity),
        spill_cap=0.03,
        missing_score=missing,
    )
    target = (0, 0, 1, 1, 1)
    assert aligned.missing_fraction[target] > 0.02
    assert aligned.high_precision_dominance[target] == 0.0
    assert aligned.extra_noise_after_spill_gate[target] == aligned.extra_noise_before_spill_gate[target]


def test_classify_latent_cells_marks_mixed_boundary():
    dummy = _dummy_vae_pipe()
    opacity = torch.ones(1, 5, 16, 16)
    disorder = torch.zeros_like(opacity)
    disorder[:, :, 8:16, 8:12] = 1.0

    aligned = dummy.build_train_aligned_condition_mask(
        opacity,
        disorder,
        extra_noise_scale=0.15,
        extra_noise_cap=0.15,
        is_first_chunk=True,
        spill_cap=0.03,
    )

    assert aligned.latent_cell_class[0, 0, 1, 1, 1] == LATENT_CELL_MIXED
    assert aligned.high_precision_fraction[0, 0, 1, 1, 1] == 0.5
    assert aligned.low_precision_fraction[0, 0, 1, 1, 1] == 0.5


def test_exclusive_regions_keep_high_opacity_disorder_in_low():
    opacity = torch.ones(1, 1, 32, 32)
    disorder = torch.zeros_like(opacity)
    roi = torch.ones_like(opacity)
    opacity[:, :, 2:6, 2:6] = 0.1
    disorder[:, :, 8:20, 8:20] = 0.8
    opacity[:, :, 20:] = 0.6
    opacity[:, :, 22:31, 22:31] = 1.0

    regions = build_exclusive_region_masks(
        opacity,
        disorder,
        roi,
        high_core_erode=2,
        transition_ring=4,
    )
    overlap = regions.missing + regions.low + regions.high_core + regions.transition
    assert torch.all(overlap <= 1.0 + 1e-6)
    assert regions.missing[0, 0, 3, 3] == 1.0
    assert regions.low[0, 0, 12, 12] == 1.0
    assert regions.high_core[0, 0, 12, 12] == 0.0
    assert regions.high_core[0, 0, 26, 26] == 1.0
    assert regions.high_core[0, 0, 22, 22] == 0.0
    assert regions.transition[0, 0, 22, 22] == 1.0


def test_mix_step_preserve_grows_on_later_steps():
    core = torch.ones(1, 1, 2, 2)
    ring = torch.ones(1, 1, 2, 2)
    base = torch.zeros(1, 1, 2, 2)
    first = mix_step_preserve_mask(base, core, ring, 0, (0.0, 0.0, 0.5, 1.0), (0.0, 0.15, 0.4, 0.7))
    third = mix_step_preserve_mask(base, core, ring, 2, (0.0, 0.0, 0.5, 1.0), (0.0, 0.15, 0.4, 0.7))
    last = mix_step_preserve_mask(base, core, ring, 3, (0.0, 0.0, 0.5, 1.0), (0.0, 0.15, 0.4, 0.7))
    assert first is not None and float(first.max()) == 0.0
    assert third is not None and abs(float(third.max()) - 0.5) < 1e-6
    assert last is not None and abs(float(last.max()) - 1.0) < 1e-6
    restored = ArtifixerPipelineBase.apply_hard_preserve(torch.zeros(1, 1, 1, 2, 2), torch.ones(1, 1, 1, 2, 2), last)
    assert torch.allclose(restored, torch.ones_like(restored))
