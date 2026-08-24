# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from diffusers.pipelines.wan.pipeline_wan_i2v import retrieve_latents
from diffusers.video_processor import VideoProcessor
from torch import nn
from transformers import AutoTokenizer, UMT5EncoderModel

from model_training.constants import MAX_SEQUENCE_LENGTH


LATENT_CELL_BACKGROUND = 0.0
LATENT_CELL_MISSING = 1.0
LATENT_CELL_MIXED = 2.0
LATENT_CELL_HIGH = 3.0
LATENT_CELL_LOW = 4.0
SPILL_HIGH_FRACTION_START = 0.4
SPILL_HIGH_FRACTION_FULL = 0.8
SPILL_PURITY_START = 0.25
SPILL_PURITY_FULL = 0.6
MISSING_FRACTION_EPS = 0.02


def _schedule_weight(schedule: tuple[float, ...] | list[float] | None, step_index: int) -> float | None:
    if not schedule:
        return None
    if step_index < 0:
        raise ValueError(f"step_index must be non-negative, got {step_index}")
    return float(schedule[min(step_index, len(schedule) - 1)])


def mix_step_preserve_mask(
    base: torch.Tensor | None,
    core: torch.Tensor | None,
    ring: torch.Tensor | None,
    step_index: int,
    core_schedule: tuple[float, ...] | list[float] | None = None,
    ring_schedule: tuple[float, ...] | list[float] | None = None,
) -> torch.Tensor | None:
    """Blend a base preserve mask with scheduled high-core and transition refill."""
    mask = base
    core_weight = _schedule_weight(core_schedule, step_index)
    if core is not None and core_weight is not None and core_weight > 0.0:
        scaled = (core.float() * float(core_weight)).clamp(0.0, 1.0)
        mask = scaled if mask is None else torch.maximum(mask.float(), scaled)
    ring_weight = _schedule_weight(ring_schedule, step_index)
    if ring is not None and ring_weight is not None and ring_weight > 0.0:
        scaled = (ring.float() * float(ring_weight)).clamp(0.0, 1.0)
        mask = scaled if mask is None else torch.maximum(mask.float(), scaled)
    if mask is None:
        return None
    if base is not None:
        return mask.to(device=base.device, dtype=base.dtype)
    source = core if core is not None else ring
    assert source is not None
    return mask.to(device=source.device, dtype=source.dtype)


def hermite_smoothstep(low: float, high: float, values: torch.Tensor) -> torch.Tensor:
    """Map ``values`` through a cubic Hermite ramp on ``[low, high]``."""
    if not 0.0 <= float(low) < float(high) <= 1.0:
        raise ValueError(f"smoothstep bounds must satisfy 0 <= low < high <= 1, got {low}, {high}")
    scaled = ((values.float() - float(low)) / (float(high) - float(low))).clamp(0.0, 1.0)
    return scaled * scaled * (3.0 - 2.0 * scaled)


def classify_latent_cells(
    high_fraction: torch.Tensor,
    low_fraction: torch.Tensor,
    low_purity: torch.Tensor,
    missing_fraction: torch.Tensor,
    *,
    missing_eps: float = 0.02,
) -> torch.Tensor:
    """Label VAE cells as background, missing, mixed, high-core, or low-core."""
    cell = torch.zeros_like(high_fraction)
    cell = torch.where(
        (high_fraction > float(missing_eps)) & (low_fraction > float(missing_eps)),
        torch.full_like(cell, LATENT_CELL_MIXED),
        cell,
    )
    cell = torch.where(
        (high_fraction >= SPILL_HIGH_FRACTION_FULL) & (low_purity <= SPILL_PURITY_START),
        torch.full_like(cell, LATENT_CELL_HIGH),
        cell,
    )
    cell = torch.where(low_purity >= SPILL_PURITY_FULL, torch.full_like(cell, LATENT_CELL_LOW), cell)
    # Missing has highest priority: a shared VAE cell containing an explicit
    # hole must never be presented as a high-precision core diagnostic.
    cell = torch.where(missing_fraction > float(missing_eps), torch.full_like(cell, LATENT_CELL_MISSING), cell)
    return cell


@dataclass(frozen=True)
class TrainAlignedLatentMasks:
    """VAE-grid masks for opacity-first disorder noise."""

    condition_mask: torch.Tensor
    training_expected_noise: torch.Tensor
    disorder_noise_extra: torch.Tensor
    latent_noise_fraction: torch.Tensor
    noise_distribution_shift: torch.Tensor
    disorder_support_fraction: torch.Tensor
    disorder_support_gate: torch.Tensor
    effective_disorder: torch.Tensor
    disorder_noise_before_gate: torch.Tensor
    disorder_noise_after_gate: torch.Tensor
    latent_editable_support: torch.Tensor
    gated_hard_preserve: torch.Tensor
    high_precision_fraction: torch.Tensor
    low_precision_fraction: torch.Tensor
    missing_fraction: torch.Tensor
    low_precision_purity: torch.Tensor
    high_precision_dominance: torch.Tensor
    spill_cap_map: torch.Tensor
    extra_noise_before_spill_gate: torch.Tensor
    extra_noise_after_spill_gate: torch.Tensor
    suppressed_spill: torch.Tensor
    latent_cell_class: torch.Tensor


class ArtifixerPipelineBase(nn.Module, ABC):

    def __init__(
        self,
        vae: AutoencoderKLWan,
        tokenizer: AutoTokenizer | None,
        text_encoder: UMT5EncoderModel | None,
    ):
        super().__init__()

        self.tokenizer = tokenizer

        if text_encoder is not None:
            assert tokenizer is not None, "`tokenizer` is required when `text_encoder` is provided"
            self.text_encoder = text_encoder
            self.text_encoder.eval()
            self.text_encoder.requires_grad_(False)
        else:
            self.text_encoder = None

        self.vae = vae
        self.vae.eval()
        self.vae.requires_grad_(False)

        self.video_processor = VideoProcessor(vae_scale_factor=self.vae.config.scale_factor_spatial)

        self.latents_mean = torch.nn.Buffer(
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(self.vae.device, self.vae.dtype),
            persistent=False,
        )
        self.latents_std = torch.nn.Buffer(
            1.0
            / torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(self.vae.device, self.vae.dtype),
            persistent=False,
        )

    def cp_frame_divisor(self, total_latent_frames: int) -> int:
        """Return the GCD of all frame counts that CP group size must divide.

        The default is ``total_latent_frames`` (the whole video is processed in
        one transformer call).  Subclasses that process chunks (e.g. KV-cache
        pipeline) should override to reflect per-chunk and cache constraints.

        Example::

            # 21 latent frames -> returns 21
            # Valid CP sizes are divisors of 21: {1, 3, 7, 21}
            pipe.cp_frame_divisor(21)  # 21
        """
        return total_latent_frames

    @abstractmethod
    def forward_inference(
        self,
        rendered_rgb: torch.Tensor,
        rendered_opacity: torch.Tensor,
        neighbors: torch.Tensor | None,
        camera_rays: torch.Tensor,
        w2cs: torch.Tensor,
        neighbor_w2cs: torch.Tensor | None,
        Ks: torch.Tensor,
        neighbor_Ks: torch.Tensor | None,
        prompt: str | torch.Tensor,
        negative_prompt: str | torch.Tensor | None = None,
        num_inference_steps: int = 50,
        text_guidance_scale: float = 5.0,
        show_progress: bool = False,
        progress_bar_leave: bool = True,
        max_neighbors_per_encode: int | None = None,
        latent_condition_mask: torch.Tensor | None = None,
        hard_preserve_mask: torch.Tensor | None = None,
        texture_disorder: torch.Tensor | None = None,
        train_aligned_roi: torch.Tensor | None = None,
        train_aligned_extra_noise_scale: float = 0.15,
        train_aligned_extra_noise_cap: float = 0.15,
        train_aligned_support_threshold: float = 0.10,
        train_aligned_support_gate_start: float = 0.10,
        train_aligned_support_gate_full: float = 0.35,
        train_aligned_disorder_gamma: float = 1.0,
        train_aligned_solid_opacity: float = 0.5,
        train_aligned_gate_hard_preserve: bool = False,
        train_aligned_spill_cap: float | None = None,
        train_aligned_soft_preserve: float = 0.0,
        train_aligned_high_precision_opacity: float = 0.8,
        region_missing: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def rgb_to_latents(self, rgb: torch.Tensor) -> torch.Tensor:
        latents = retrieve_latents(self.vae.encode(rgb.to(self.vae.dtype)), sample_mode="argmax")
        return (latents - self.latents_mean) * self.latents_std

    def latents_to_rgb(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.to(self.vae.dtype)
        latents = latents / self.latents_std + self.latents_mean
        return self.vae.decode(latents, return_dict=False)[0]

    def _pixel_mask_to_latent(
        self,
        mask: torch.Tensor,
        is_first_chunk: bool,
        *,
        reduction: str = "max",
    ) -> torch.Tensor:
        """Convert a ``(B,T,H,W)`` pixel mask to the VAE latent grid."""
        if reduction not in {"max", "min"}:
            raise ValueError(f"unsupported mask reduction: {reduction}")
        mask_for_pool = (
            torch.cat([mask[:, :1].repeat_interleave(3, dim=1), mask], dim=1).unsqueeze(1)
            if is_first_chunk
            else mask.unsqueeze(1)
        )
        if reduction == "min":
            mask_for_pool = 1.0 - mask_for_pool
        pooled = torch.nn.functional.max_pool3d(
            mask_for_pool,
            (
                self.vae.config.scale_factor_temporal,
                self.vae.config.scale_factor_spatial,
                self.vae.config.scale_factor_spatial,
            ),
        )
        return 1.0 - pooled if reduction == "min" else pooled

    def _pixel_edit_to_latent(
        self,
        edit_mask: torch.Tensor,
        is_first_chunk: bool,
    ) -> torch.Tensor:
        """Project a pixel edit mask to the VAE grid.

        Explicit local-edit masks are usually thin and move between frames.
        Pooling their *preserve* mask with a spatial max-pool makes a latent
        cell editable only when every source pixel is editable, which silently
        removes most of the requested edit. Use temporal union pooling and
        spatial averaging instead: any frame in a temporal VAE block can carry
        the edit, while the spatial fraction controls its strength.
        """
        if edit_mask.ndim != 4:
            raise ValueError(f"edit_mask must have shape (B, T, H, W), got {tuple(edit_mask.shape)}")
        if not bool(torch.isfinite(edit_mask).all()):
            raise ValueError("edit_mask must contain only finite values")
        edit_mask = edit_mask.float().clamp(0.0, 1.0)
        temporal_scale = int(self.vae.config.scale_factor_temporal)
        spatial_scale = int(self.vae.config.scale_factor_spatial)
        if temporal_scale <= 0 or spatial_scale <= 0:
            raise ValueError("VAE scale factors must be positive")
        mask_for_pool = (
            torch.cat([edit_mask[:, :1].repeat_interleave(3, dim=1), edit_mask], dim=1).unsqueeze(1)
            if is_first_chunk
            else edit_mask.unsqueeze(1)
        )
        temporal_union = torch.nn.functional.max_pool3d(
            mask_for_pool,
            (temporal_scale, 1, 1),
            stride=(temporal_scale, 1, 1),
        )
        return torch.nn.functional.avg_pool3d(
            temporal_union,
            (1, spatial_scale, spatial_scale),
            stride=(1, spatial_scale, spatial_scale),
        )

    def pixel_preserve_to_latent(
        self,
        preserve_mask: torch.Tensor,
        is_first_chunk: bool,
    ) -> torch.Tensor:
        """Project a pixel preserve mask onto the causal VAE grid."""
        output_dtype = preserve_mask.dtype
        output_device = preserve_mask.device
        latent_edit_fraction = self._pixel_edit_to_latent(
            (1.0 - preserve_mask.float()).clamp(0.0, 1.0),
            is_first_chunk,
        )
        return (1.0 - latent_edit_fraction).clamp(0.0, 1.0).to(
            device=output_device,
            dtype=output_dtype,
        )

    def _pixel_mean_to_latent(
        self,
        mask: torch.Tensor,
        is_first_chunk: bool,
    ) -> torch.Tensor:
        """Average a ``(B, T, H, W)`` map onto the causal VAE grid."""
        if mask.ndim != 4:
            raise ValueError(f"mask must have shape (B, T, H, W), got {tuple(mask.shape)}")
        temporal_scale = int(self.vae.config.scale_factor_temporal)
        spatial_scale = int(self.vae.config.scale_factor_spatial)
        if temporal_scale <= 0 or spatial_scale <= 0:
            raise ValueError("VAE scale factors must be positive")
        mask_for_pool = (
            torch.cat([mask[:, :1].repeat_interleave(3, dim=1), mask], dim=1).unsqueeze(1)
            if is_first_chunk
            else mask.unsqueeze(1)
        )
        return torch.nn.functional.avg_pool3d(
            mask_for_pool.float(),
            (temporal_scale, spatial_scale, spatial_scale),
            stride=(temporal_scale, spatial_scale, spatial_scale),
        )

    def _pixel_condition_to_latent(
        self,
        condition_mask: torch.Tensor,
        is_first_chunk: bool,
    ) -> torch.Tensor:
        """Project a condition mask while preserving its edit/noise fraction."""
        output_dtype = condition_mask.dtype
        output_device = condition_mask.device
        condition_mask = condition_mask.float().clamp(0.0, 1.0)
        edit_fraction = self._pixel_edit_to_latent(
            1.0 - condition_mask,
            is_first_chunk,
        )
        return (1.0 - edit_fraction).clamp(0.0, 1.0).to(
            device=output_device,
            dtype=output_dtype,
        )

    def build_train_aligned_condition_mask(
        self,
        opacity: torch.Tensor,
        disorder_score: torch.Tensor,
        *,
        extra_noise_scale: float,
        extra_noise_cap: float,
        is_first_chunk: bool,
        roi: torch.Tensor | None = None,
        support_threshold: float = 0.10,
        support_gate_start: float = 0.10,
        support_gate_full: float = 0.35,
        disorder_gamma: float = 1.0,
        solid_opacity: float = 0.5,
        high_precision_opacity: float = 0.8,
        high_precision_disorder: float = 0.02,
        spill_cap: float | None = None,
        missing_score: torch.Tensor | None = None,
    ) -> TrainAlignedLatentMasks:
        """Compose training opacity noise with coverage-gated disorder residual.

        Training keeps rendered latents with ``C_α = maxpool_{4×8×8}(α)`` and
        injects ``N_α = 1 - C_α``. Extra noise uses the low-precision coverage
        ``F_low = avgpool_{4×8×8}(1[D>τ])`` rather than spreading a few
        disordered pixels across a whole VAE cell:
        ``D_eff = G_low * mean(D | low)^γ``, ``N_raw = min(λ D_eff, N_max)``.
        Spill-aware purity then caps extra noise only where a cell is
        high-precision dominant: ``N_extra = (1-Q_high) N_raw + Q_high min(N_raw, N_spill)``.
        Missing-region ``N_α`` is unchanged. High-opacity low-precision surfaces
        are not labeled high-precision, so they keep the full residual.
        """
        if disorder_score.shape != opacity.shape:
            raise ValueError(
                "disorder_score and opacity must have the same shape, got "
                f"{tuple(disorder_score.shape)} and {tuple(opacity.shape)}"
            )
        if not bool(torch.isfinite(disorder_score).all()):
            raise ValueError("disorder_score must contain only finite values")
        if not 0.0 <= extra_noise_scale <= 1.0:
            raise ValueError(f"extra_noise_scale must be in [0, 1], got {extra_noise_scale}")
        if not 0.0 <= extra_noise_cap <= 1.0:
            raise ValueError(f"extra_noise_cap must be in [0, 1], got {extra_noise_cap}")
        if not 0.0 <= support_threshold < 1.0:
            raise ValueError(f"support_threshold must be in [0, 1), got {support_threshold}")
        if disorder_gamma <= 0.0:
            raise ValueError(f"disorder_gamma must be positive, got {disorder_gamma}")
        if not 0.0 <= solid_opacity <= 1.0:
            raise ValueError(f"solid_opacity must be in [0, 1], got {solid_opacity}")
        if not 0.0 <= high_precision_opacity <= 1.0:
            raise ValueError(f"high_precision_opacity must be in [0, 1], got {high_precision_opacity}")
        if not 0.0 <= high_precision_disorder < 1.0:
            raise ValueError(f"high_precision_disorder must be in [0, 1), got {high_precision_disorder}")
        if spill_cap is not None and not 0.0 <= float(spill_cap) <= 1.0:
            raise ValueError(f"spill_cap must be in [0, 1], got {spill_cap}")
        if roi is not None and roi.shape != opacity.shape:
            raise ValueError(
                f"roi and opacity must have the same shape, got {tuple(roi.shape)} and {tuple(opacity.shape)}"
            )
        if missing_score is not None:
            if missing_score.shape != opacity.shape:
                raise ValueError(
                    "missing_score and opacity must have the same shape, got "
                    f"{tuple(missing_score.shape)} and {tuple(opacity.shape)}"
                )
            if not bool(torch.isfinite(missing_score).all()):
                raise ValueError("missing_score must contain only finite values")

        opacity_f = opacity.float().clamp(0.0, 1.0)
        condition_alpha = self._pixel_mask_to_latent(opacity_f, is_first_chunk, reduction="max")
        # A latent cell is fully solid only when every source pixel in its
        # causal 4x8x8 block passes the configured opacity threshold.
        solid_cell = self._pixel_mask_to_latent(
            (opacity_f >= float(solid_opacity)).float(),
            is_first_chunk,
            reduction="min",
        )
        training_expected_noise = (1.0 - condition_alpha).clamp(0.0, 1.0)
        disorder_f = disorder_score.float().clamp(0.0, 1.0)
        roi_f = None if roi is None else roi.float().clamp(0.0, 1.0)
        if roi_f is not None:
            disorder_f = disorder_f * roi_f
        low_support = (disorder_f > float(support_threshold)).float()
        if roi_f is not None:
            low_support = low_support * (roi_f > 0.0).float()
        support_fraction = self._pixel_mean_to_latent(low_support, is_first_chunk)
        support_gate = hermite_smoothstep(support_gate_start, support_gate_full, support_fraction)
        disorder_mass = self._pixel_mean_to_latent(disorder_f * low_support, is_first_chunk)
        mean_low_disorder = disorder_mass / (support_fraction + 1e-6)
        effective_disorder = (support_gate * mean_low_disorder.clamp(0.0, 1.0).pow(float(disorder_gamma))).clamp(0.0, 1.0)
        extra_before_gate = (float(extra_noise_scale) * mean_low_disorder.clamp(0.0, 1.0).pow(float(disorder_gamma))).clamp(
            0.0, float(extra_noise_cap)
        )
        extra_noise = (float(extra_noise_scale) * effective_disorder).clamp(0.0, float(extra_noise_cap))
        if roi_f is not None:
            roi_latent = self._pixel_mask_to_latent(roi_f, is_first_chunk, reduction="max")
            extra_before_gate = extra_before_gate * roi_latent
            extra_noise = extra_noise * roi_latent
            support_gate = support_gate * roi_latent
            effective_disorder = effective_disorder * roi_latent
        else:
            roi_latent = None
        in_roi = torch.ones_like(opacity_f) if roi_f is None else (roi_f > 0.0).float()
        high_support = in_roi * (opacity_f >= float(high_precision_opacity)).float() * (
            disorder_score.float().clamp(0.0, 1.0) <= float(high_precision_disorder)
        ).float()
        low_purity_support = in_roi * (opacity_f >= float(solid_opacity)).float() * (
            disorder_score.float().clamp(0.0, 1.0) > float(support_threshold)
        ).float()
        if missing_score is None:
            # Backward-compatible fallback for direct API callers. Production
            # train-aligned inference supplies the explicit region_missing map.
            missing_support = in_roi * ((1.0 - opacity_f) > float(high_precision_disorder)).float() * (
                opacity_f < float(solid_opacity)
            ).float()
        else:
            missing_support = in_roi * (
                missing_score.float().clamp(0.0, 1.0) > MISSING_FRACTION_EPS
            ).float()
        high_fraction = self._pixel_mean_to_latent(high_support, is_first_chunk)
        low_fraction = self._pixel_mean_to_latent(low_purity_support, is_first_chunk)
        missing_fraction = self._pixel_mean_to_latent(missing_support, is_first_chunk)
        low_purity = low_fraction / (low_fraction + high_fraction + 1e-6)
        high_dominance = hermite_smoothstep(
            SPILL_HIGH_FRACTION_START, SPILL_HIGH_FRACTION_FULL, high_fraction
        ) * (1.0 - hermite_smoothstep(SPILL_PURITY_START, SPILL_PURITY_FULL, low_purity))
        # A cell containing explicit missing support bypasses both the spill cap
        # and soft preserve so residual geometry remains fully editable.
        high_dominance = high_dominance * (missing_fraction <= MISSING_FRACTION_EPS).float()
        if roi_latent is not None:
            high_fraction = high_fraction * roi_latent
            low_fraction = low_fraction * roi_latent
            missing_fraction = missing_fraction * roi_latent
            low_purity = low_purity * roi_latent
            high_dominance = high_dominance * roi_latent
        extra_before_spill = extra_noise
        if spill_cap is None:
            extra_after_spill = extra_before_spill
            spill_cap_map = extra_before_spill.new_full(extra_before_spill.shape, float(extra_noise_cap))
        else:
            capped = extra_before_spill.clamp(max=float(spill_cap))
            extra_after_spill = (1.0 - high_dominance) * extra_before_spill + high_dominance * capped
            spill_cap_map = (1.0 - high_dominance) * float(extra_noise_cap) + high_dominance * float(spill_cap)
        extra_noise = extra_after_spill.clamp(0.0, 1.0)
        suppressed_spill = (extra_before_spill - extra_noise).clamp(0.0, 1.0)
        if roi_latent is not None:
            spill_cap_map = spill_cap_map * roi_latent
        latent_noise = (training_expected_noise + condition_alpha * extra_noise).clamp(0.0, 1.0)
        if roi_latent is not None:
            latent_noise = latent_noise * roi_latent
        if roi_latent is not None:
            outside_roi_preserve = (1.0 - roi_latent).clamp(0.0, 1.0)
        else:
            outside_roi_preserve = torch.zeros_like(condition_alpha)
        # G_low=0 fully restores a solid cell; mixed or missing cells
        # continue to follow the opacity-derived training noise.
        gated_hard_preserve = torch.maximum(
            outside_roi_preserve,
            solid_cell * (1.0 - support_gate),
        ).clamp(0.0, 1.0)
        edit_support = (1.0 - gated_hard_preserve).clamp(0.0, 1.0)
        cell_class = classify_latent_cells(high_fraction, low_fraction, low_purity, missing_fraction)
        condition_mask = (1.0 - latent_noise).clamp(0.0, 1.0).to(
            device=opacity.device,
            dtype=opacity.dtype,
        )
        def _cast(values: torch.Tensor) -> torch.Tensor:
            return values.to(device=opacity.device, dtype=opacity.dtype)

        return TrainAlignedLatentMasks(
            condition_mask=condition_mask,
            training_expected_noise=_cast(training_expected_noise),
            disorder_noise_extra=_cast(extra_noise),
            latent_noise_fraction=_cast(latent_noise),
            noise_distribution_shift=_cast((condition_alpha * extra_noise).clamp(0.0, 1.0)),
            disorder_support_fraction=_cast(support_fraction),
            disorder_support_gate=_cast(support_gate),
            effective_disorder=_cast(effective_disorder),
            disorder_noise_before_gate=_cast(extra_before_gate),
            disorder_noise_after_gate=_cast(extra_before_spill),
            latent_editable_support=_cast(edit_support),
            gated_hard_preserve=_cast(gated_hard_preserve),
            high_precision_fraction=_cast(high_fraction),
            low_precision_fraction=_cast(low_fraction),
            missing_fraction=_cast(missing_fraction),
            low_precision_purity=_cast(low_purity),
            high_precision_dominance=_cast(high_dominance),
            spill_cap_map=_cast(spill_cap_map),
            extra_noise_before_spill_gate=_cast(extra_before_spill),
            extra_noise_after_spill_gate=_cast(extra_noise),
            suppressed_spill=_cast(suppressed_spill),
            latent_cell_class=_cast(cell_class),
        )

    def prepare_latents(
        self,
        condition: torch.Tensor,
        opacity: torch.Tensor,
        is_first_chunk: bool,
        latent_condition_mask: torch.Tensor | None = None,
        texture_disorder: torch.Tensor | None = None,
        train_aligned_roi: torch.Tensor | None = None,
        train_aligned_extra_noise_scale: float = 0.15,
        train_aligned_extra_noise_cap: float = 0.15,
        train_aligned_support_threshold: float = 0.10,
        train_aligned_support_gate_start: float = 0.10,
        train_aligned_support_gate_full: float = 0.35,
        train_aligned_disorder_gamma: float = 1.0,
        train_aligned_solid_opacity: float = 0.5,
        train_aligned_gate_hard_preserve: bool = False,
        train_aligned_spill_cap: float | None = None,
        train_aligned_soft_preserve: float = 0.0,
        train_aligned_high_precision_opacity: float = 0.8,
        region_missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if texture_disorder is not None:
            aligned = self.build_train_aligned_condition_mask(
                opacity,
                texture_disorder,
                extra_noise_scale=train_aligned_extra_noise_scale,
                extra_noise_cap=train_aligned_extra_noise_cap,
                is_first_chunk=is_first_chunk,
                roi=train_aligned_roi,
                support_threshold=train_aligned_support_threshold,
                support_gate_start=train_aligned_support_gate_start,
                support_gate_full=train_aligned_support_gate_full,
                disorder_gamma=train_aligned_disorder_gamma,
                solid_opacity=train_aligned_solid_opacity,
                high_precision_opacity=train_aligned_high_precision_opacity,
                spill_cap=train_aligned_spill_cap,
                missing_score=region_missing,
            )
            condition_mask = aligned.condition_mask
        elif latent_condition_mask is None:
            condition_mask = self._pixel_mask_to_latent(opacity, is_first_chunk, reduction="max")
        else:
            condition_mask = self._pixel_condition_to_latent(latent_condition_mask, is_first_chunk)
        latents = condition * condition_mask + torch.randn_like(condition) * (1 - condition_mask)

        # CP ranks must start with identical latents — torch.randn_like uses
        # each GPU's local RNG, producing different noise per rank.  Broadcast
        # from group rank 0 so all ranks in the CP group share the same noise.
        cp_mesh = self.transformer._cp_mesh
        if cp_mesh is not None:
            src_rank = cp_mesh.mesh.view(-1)[0].item()
            dist.broadcast(latents, src=src_rank, group=cp_mesh.get_group())

        return latents

    def prepare_hard_preserve_mask(
        self,
        hard_preserve_mask: torch.Tensor | None,
        is_first_chunk: bool,
        *,
        opacity: torch.Tensor | None = None,
        texture_disorder: torch.Tensor | None = None,
        train_aligned_roi: torch.Tensor | None = None,
        train_aligned_extra_noise_scale: float = 0.15,
        train_aligned_extra_noise_cap: float = 0.15,
        train_aligned_support_threshold: float = 0.10,
        train_aligned_support_gate_start: float = 0.10,
        train_aligned_support_gate_full: float = 0.35,
        train_aligned_disorder_gamma: float = 1.0,
        train_aligned_solid_opacity: float = 0.5,
        train_aligned_gate_hard_preserve: bool = False,
        train_aligned_spill_cap: float | None = None,
        train_aligned_soft_preserve: float = 0.0,
        train_aligned_high_precision_opacity: float = 0.8,
        region_missing: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        aligned = None
        needs_aligned = texture_disorder is not None and opacity is not None and (
            train_aligned_gate_hard_preserve or float(train_aligned_soft_preserve) > 0.0
        )
        if needs_aligned:
            aligned = self.build_train_aligned_condition_mask(
                opacity,
                texture_disorder,
                extra_noise_scale=train_aligned_extra_noise_scale,
                extra_noise_cap=train_aligned_extra_noise_cap,
                is_first_chunk=is_first_chunk,
                roi=train_aligned_roi,
                support_threshold=train_aligned_support_threshold,
                support_gate_start=train_aligned_support_gate_start,
                support_gate_full=train_aligned_support_gate_full,
                disorder_gamma=train_aligned_disorder_gamma,
                solid_opacity=train_aligned_solid_opacity,
                high_precision_opacity=train_aligned_high_precision_opacity,
                spill_cap=train_aligned_spill_cap,
                missing_score=region_missing,
            )
        if train_aligned_gate_hard_preserve and aligned is not None:
            preserve = aligned.gated_hard_preserve
        elif hard_preserve_mask is None:
            preserve = None
        else:
            preserve = self.pixel_preserve_to_latent(hard_preserve_mask, is_first_chunk)
        if aligned is not None and float(train_aligned_soft_preserve) > 0.0:
            soft = (aligned.high_precision_dominance * float(train_aligned_soft_preserve)).clamp(0.0, 1.0)
            preserve = soft if preserve is None else torch.maximum(preserve, soft)
        return preserve

    @staticmethod
    def apply_hard_preserve(
        latents: torch.Tensor,
        condition: torch.Tensor,
        hard_preserve_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if hard_preserve_mask is None:
            return latents
        return condition * hard_preserve_mask + latents * (1.0 - hard_preserve_mask)

    def apply_step_preserve(
        self,
        latents: torch.Tensor,
        condition: torch.Tensor,
        base_mask: torch.Tensor | None,
        core_mask: torch.Tensor | None,
        ring_mask: torch.Tensor | None,
        step_index: int,
        core_schedule: tuple[float, ...] | list[float] | None = None,
        ring_schedule: tuple[float, ...] | list[float] | None = None,
    ) -> torch.Tensor:
        return self.apply_hard_preserve(
            latents,
            condition,
            mix_step_preserve_mask(
                base_mask,
                core_mask,
                ring_mask,
                step_index,
                core_schedule,
                ring_schedule,
            ),
        )

    def encode_video_frames(self, video_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, _, height, width = video_frames.shape
        assert height % 16 == 0, "`height` has to be divisible by 16"
        assert width % 16 == 0, "`width` has to be divisible by 16"
        assert (
            num_frames - 1
        ) % self.vae.config.scale_factor_temporal == 0, (
            f"`num_frames - 1` has to be divisible by {self.vae.config.scale_factor_temporal}"
        )

        video_frames = (
            self.video_processor.preprocess(video_frames.flatten(0, 1))
            .view(batch_size, num_frames, 3, height, width)
            .permute(0, 2, 1, 3, 4)
        )

        return self.rgb_to_latents(video_frames)

    def _encode_neighbors_batch(self, neighbor_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_neighbors, _, neighbors_height, neighbors_width = neighbor_frames.shape
        assert neighbors_height % 16 == 0, "`neighbors_height` has to be divisible by 16"
        assert neighbors_width % 16 == 0, "`neighbors_width` has to be divisible by 16"

        # Not using temporal compression atm
        neighbors_condition = (
            self.video_processor.preprocess(neighbor_frames.flatten(0, 1))
            .view(-1, 1, 3, neighbors_height, neighbors_width)
            .permute(0, 2, 1, 3, 4)
        )
        neighbors_condition = self.rgb_to_latents(neighbors_condition)
        neighbors_condition = neighbors_condition.squeeze(2)
        neighbors_condition = neighbors_condition.view(batch_size, num_neighbors, *neighbors_condition.shape[1:])
        return neighbors_condition.permute(0, 2, 1, 3, 4)

    def encode_neighbors(
        self, neighbor_frames: torch.Tensor, max_neighbors_per_encode: int | None = None
    ) -> torch.Tensor:
        if max_neighbors_per_encode is None:
            return self._encode_neighbors_batch(neighbor_frames)
        if max_neighbors_per_encode <= 0:
            raise ValueError("`max_neighbors_per_encode` must be positive when set")

        chunks = [
            self._encode_neighbors_batch(neighbor.to(self.vae.device))
            for neighbor in neighbor_frames.split(max_neighbors_per_encode, dim=1)
        ]
        return torch.cat(chunks, dim=2)

    def get_t5_prompt_embeds(self, prompt: str) -> torch.Tensor:
        assert self.tokenizer is not None, "`tokenizer` is required when getting T5 prompt embeddings"
        assert self.text_encoder is not None, "`text_encoder` is required when getting T5 prompt embeddings"

        text_inputs = self.tokenizer(
            prompt_clean(prompt),
            padding="max_length",
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(
            text_input_ids.to(self.text_encoder.device),
            mask.to(self.text_encoder.device),
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=self.vae.dtype, device=self.vae.device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(MAX_SEQUENCE_LENGTH - u.size(0), u.size(1))]) for u in prompt_embeds],
            dim=0,
        )

        return prompt_embeds
