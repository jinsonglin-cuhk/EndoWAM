# Prompt encoding adapted from Diffusers. Copyright 2025 The NVIDIA Team and The HuggingFace Team.
# Apache-2.0. Modified for action conditioning without the generative pipeline.
# Copyright 2025 EndoWAM team. MIT license.
# Adapted from the Cosmos interface implemented by Teli Ma (HKUST GZ).
"""Shared Video DiT. Only the first pass supplies policy features."""

import torch
from torch import nn
from torch.nn import functional as F

from EndoWAM.config import FULL


def flow_time(batch, device):
    shape = (batch, 1, 1, 1, 1)
    return torch.where(
        torch.rand(shape, device=device) < 0.05,
        0.98 + 0.02 * torch.rand(shape, device=device),
        torch.randn(shape, device=device).sigmoid(),
    )


class Cosmos(nn.Module):
    def __init__(self, root):
        super().__init__()
        from diffusers import AutoencoderKLWan, CosmosTransformer3DModel
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2TokenizerFast

        opts = dict(local_files_only=True, torch_dtype=torch.bfloat16)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(
            str(root), subfolder="tokenizer", local_files_only=True
        )
        self.text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(root), subfolder="text_encoder", local_files_only=True, dtype=torch.bfloat16
        ).requires_grad_(False)
        self.vae = AutoencoderKLWan.from_pretrained(
            str(root), subfolder="vae", **opts
        ).requires_grad_(False)
        for key in ("latents_mean", "latents_std"):
            self.register_buffer(
                key,
                torch.tensor(getattr(self.vae.config, key)).view(1, -1, 1, 1, 1),
                persistent=False,
            )
        dit = CosmosTransformer3DModel.from_pretrained(str(root), subfolder="transformer", **opts)
        dit.enable_gradient_checkpointing()
        self.patch = tuple(dit.config.patch_size)
        self.stride = self.vae.config.scale_factor_temporal
        self.slots = (len(FULL.video_offsets) - 1 + self.stride - 1) // self.stride
        self.transformer = get_peft_model(
            dit,
            LoraConfig(
                r=FULL.rank,
                lora_alpha=FULL.alpha,
                lora_dropout=FULL.dropout,
                target_modules=list(FULL.targets),
            ),
        )
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.text_encoder.eval()
        return self

    @torch.no_grad()
    def prompt(self, instructions):
        ids = []
        for instruction in instructions:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "You are a helpful assistant who will provide prompts to an image generator.",
                        }
                    ],
                },
                {"role": "user", "content": [{"type": "text", "text": instruction}]},
            ]
            ids.append(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    add_vision_id=False,
                    max_length=512,
                    truncation=True,
                    padding="max_length",
                )
            )
        result = self.text_encoder(
            torch.tensor(ids, device=self.latents_mean.device), output_hidden_states=True
        )
        return torch.cat(
            [
                (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8)
                for x in result.hidden_states[1:]
            ],
            dim=-1,
        )

    @torch.no_grad()
    def encode(self, pixels):
        """RGB [0,1], B,T,C,H,W. Use the frozen posterior mean."""
        video = pixels.transpose(1, 2).mul(2).sub(1).to(self.vae.dtype)
        z = self.vae.encode(video).latent_dist.mean
        return (z.float() - self.latents_mean.float()) / self.latents_std.float()

    def video_pass(self, current, future, time, text):
        x = torch.cat((current, future), dim=2).to(torch.bfloat16)
        mask = torch.zeros_like(x[:, :1])
        mask[:, :, 0] = 1
        times = time.expand(x.shape[0], 1, x.shape[2], 1, 1).clone()
        times[:, :, 0] = FULL.condition_time
        return self.transformer(
            hidden_states=x,
            condition_mask=mask,
            timestep=times,
            encoder_hidden_states=text,
            padding_mask=x.new_zeros(1, 1, FULL.frame_size, FULL.frame_size),
            return_dict=False,
        )[0]

    def features(self, current, text):
        # No future observations enter this function. Capture the post-block residual before the video pass.
        b, c, _, h, w = current.shape
        noise = torch.randn(b, c, self.slots, h, w, device=current.device)
        t = current.new_full((b, 1, 1, 1, 1), FULL.feature_time)
        captured = []
        handle = self.transformer.transformer_blocks[FULL.feature_block].register_forward_hook(
            lambda module, inputs, out: captured.append(out)
        )
        try:
            self.video_pass(current, noise, t, text)
        finally:
            handle.remove()
        pt, ph, pw = self.patch
        return captured[0].transpose(1, 2).unflatten(-1, ((1 + self.slots) // pt, h // ph, w // pw))

    def video_loss(self, current, video, text):
        # Pad the 8 observations to the VAE's 1 + 4n grid so the final offset is included.
        pad = 1 + self.stride * self.slots - video.shape[1]
        full = torch.cat([video, video[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1)
        x0 = self.encode(full)[:, :, 1:]
        eps = torch.randn_like(x0)
        t = flow_time(len(x0), x0.device)
        pred = self.video_pass(current, x0.lerp(eps, t), t, text)
        return F.mse_loss(pred[:, :, 1:].float(), eps - x0)
