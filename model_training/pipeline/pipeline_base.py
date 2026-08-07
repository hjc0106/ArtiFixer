# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLWan
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from diffusers.pipelines.wan.pipeline_wan_i2v import retrieve_latents
from diffusers.video_processor import VideoProcessor
from torch import nn
from transformers import AutoTokenizer, UMT5EncoderModel

from model_training.constants import MAX_SEQUENCE_LENGTH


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

    def prepare_latents(
        self,
        condition: torch.Tensor,
        opacity: torch.Tensor,
        is_first_chunk: bool,
        latent_condition_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pixel_mask = opacity if latent_condition_mask is None else latent_condition_mask
        condition_mask = self._pixel_mask_to_latent(pixel_mask, is_first_chunk, reduction="max")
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
    ) -> torch.Tensor | None:
        if hard_preserve_mask is None:
            return None
        return self._pixel_mask_to_latent(hard_preserve_mask, is_first_chunk, reduction="min")

    @staticmethod
    def apply_hard_preserve(
        latents: torch.Tensor,
        condition: torch.Tensor,
        hard_preserve_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if hard_preserve_mask is None:
            return latents
        return condition * hard_preserve_mask + latents * (1.0 - hard_preserve_mask)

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
