"""Future target-region denoising with fixed space-time embeddings."""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def modulate(x, shift, scale):
    """AdaLN modulation."""
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embeddings."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class DiTBlock(nn.Module):
    """DiT block with adaptive layer norm (adaLN-Zero) conditioning."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        # Self-attention
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=0.0, batch_first=True)

        # MLP
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )

        # AdaLN modulation
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        x: (B, N, D) — noisy latent tokens
        c: (B, N, D) — condition tokens (per-token conditioning)
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=-1)

        # Attention with modulation
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + gate_msa * attn_out

        # MLP with modulation
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """Final layer to predict noise/latent."""

    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class GroundingDiT(nn.Module):
    def __init__(
        self,
        latent_channels: int = 16,  # Cosmos VAE latent channels
        hidden_size: int = 1024,  # DiT hidden dimension (ReconVLA: 1024)
        context_dim: int = 2048,  # Cosmos hidden dimension
        depth: int = 3,  # Number of DiT blocks (ReconVLA: 3)
        num_heads: int = 16,  # Attention heads (ReconVLA: 16)
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.out_channels = latent_channels
        self.hidden_size = hidden_size

        # Latent embedding: flatten (C, T, H, W) → tokens
        self.latent_embedder = nn.Linear(latent_channels, hidden_size)

        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)

        # Context embedding: project Cosmos hidden to DiT space
        self.context_embedder = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden_size),
            nn.SiLU(),
        )

        # Positional embedding cache (plain dict, keyed by (T,H,W) → CPU tensor).
        # NOT a registered buffer: registering buffers inside forward() mutates the
        # module structure on every step, which is unsafe under DeepSpeed/ZeRO.
        self._pos_embed_cache = {}

        # DiT blocks
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)]
        )

        # Final layer
        self.final_layer = FinalLayer(hidden_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        # Xavier init for linear layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def get_pos_embed(self, T, H, W, device, dtype):
        """Generate or retrieve cached 3D positional embeddings, keyed by (T,H,W)."""
        key = (int(T), int(H), int(W))
        cached = self._pos_embed_cache.get(key, None)
        if cached is None:
            pos_embed = get_3d_sincos_pos_embed(self.hidden_size, T, H, W)  # (N, D)
            cached = torch.from_numpy(pos_embed).float().unsqueeze(0)  # (1, N, D)
            self._pos_embed_cache[key] = cached
        return cached.to(device=device, dtype=dtype)

    def forward(self, x, t, context):
        """
        x: (B, C, T, H, W) — noisy future latents
        t: (B,) — diffusion timesteps
        context: (B, N, D_context) — pre-aligned per-token condition, N == T*H*W

        Returns:
            (B, C, T, H, W) — predicted noise
        """
        B, C, T, H, W = x.shape
        device, dtype = x.device, x.dtype

        # 1. Flatten latent into tokens: (B, C, T, H, W) → (B, T*H*W, C)
        x_flat = rearrange(x, "b c t h w -> b (t h w) c")
        x_tokens = self.latent_embedder(x_flat)  # (B, N, D)

        # 2. Add positional embeddings
        pos_embed = self.get_pos_embed(T, H, W, device, dtype)
        x_tokens = x_tokens + pos_embed

        # 3. Timestep embedding
        t_emb = self.t_embedder(t)  # (B, D)

        # 4. Context embedding: project the already-aligned condition tokens
        context_tokens = self.context_embedder(context)  # (B, N, D)

        # 5. Combine timestep + context as per-token condition
        c = t_emb.unsqueeze(1) + context_tokens  # (B, N, D)

        # 6. Pass through DiT blocks
        for block in self.blocks:
            x_tokens = block(x_tokens, c)

        # 7. Final layer
        x_tokens = self.final_layer(x_tokens, c)  # (B, N, out_channels)

        # 8. Reshape back: (B, N, C) → (B, C, T, H, W)
        x_out = rearrange(x_tokens, "b (t h w) c -> b c t h w", t=T, h=H, w=W)

        return x_out


class GroundingHead(nn.Module):
    def __init__(
        self,
        d_model: int,  # Cosmos hidden dim (2048)
        latent_channels: int = 16,
        hidden_dim: int = 1024,  # DiT hidden size (ReconVLA: 1024)
        depth: int = 3,  # ReconVLA: 3
        num_heads: int = 16,  # ReconVLA: 16
        timesteps: int = 1000,
        noise_schedule: str = "cosine",
    ):
        super().__init__()
        self.d_model = d_model
        self.latent_channels = latent_channels

        # DiT network
        self.dit = GroundingDiT(
            latent_channels=latent_channels,
            hidden_size=hidden_dim,
            context_dim=d_model,
            depth=depth,
            num_heads=num_heads,
        )

        # Diffusion parameters
        self.timesteps = timesteps
        self.noise_schedule = noise_schedule

        # Pre-compute beta schedule
        self.register_buffer("betas", self._get_beta_schedule())
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - self.alphas_cumprod))

    def _get_beta_schedule(self):
        """Generate beta schedule for diffusion."""
        if self.noise_schedule == "linear":
            return torch.linspace(1e-4, 0.02, self.timesteps)
        elif self.noise_schedule == "cosine":
            steps = self.timesteps + 1
            s = 0.008
            x = torch.linspace(0, self.timesteps, steps)
            alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown noise schedule: {self.noise_schedule}")

    def q_sample(self, x_0, t, noise=None):
        """Forward diffusion: add noise to clean latent."""
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1, 1)

        return sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise, noise

    def forward(self, hidden, target, valid):
        """Joint denoising of ordered crops. Validity comes from the tracks."""
        B, C, T, H, W = target.shape
        context = F.interpolate(hidden.float(), (T, H, W), mode="trilinear", align_corners=False)
        context = context.flatten(2).transpose(1, 2)
        t = torch.randint(self.timesteps, (B,), device=target.device)
        noisy, noise = self.q_sample(target, t)
        pred = self.dit(noisy, t, context)
        errors = (pred.float() - noise.float()).square().mean((1, 3, 4))
        return (errors * valid).sum() / valid.sum().clamp_min(1)


def get_3d_sincos_pos_embed(embed_dim, T, H, W):
    """Generate 3D sinusoidal positional embeddings for a (T, H, W) grid.

    Splits embed_dim across the temporal and the two spatial axes. Unlike a
    naive `embed_dim // 3`, this handles dims that are not divisible by 3 (e.g.
    1024) and guarantees each per-axis slice is even (required by the sin/cos
    split). Any leftover channels are zero-padded at the end.

    Returns:
        (T*H*W, embed_dim) float64 array.
    """
    import numpy as np

    def _even(x):
        return x - (x % 2)

    # Temporal gets ~1/3, the two spatial axes split the rest evenly.
    dim_t = _even(embed_dim // 3)
    dim_h = _even((embed_dim - dim_t) // 2)
    dim_w = dim_h
    used = dim_t + dim_h + dim_w
    pad = embed_dim - used  # zero-padded tail to reach exactly embed_dim

    # Temporal positions
    t_pos = np.arange(T, dtype=np.float32)
    emb_t = get_1d_sincos_pos_embed_from_grid(dim_t, t_pos)  # (T, dim_t)

    # Spatial positions
    grid_h = np.arange(H, dtype=np.float32)
    grid_w = np.arange(W, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h, indexing="xy")
    grid = np.stack(grid, axis=0).reshape(2, -1)  # (2, H*W)

    emb_h = get_1d_sincos_pos_embed_from_grid(dim_h, grid[1])  # (H*W, dim_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(dim_w, grid[0])  # (H*W, dim_w)

    # Broadcast temporal over spatial, spatial over temporal
    emb_t_expanded = np.tile(emb_t[:, None, :], (1, H * W, 1)).reshape(T * H * W, dim_t)
    emb_h_expanded = np.tile(emb_h[None, :, :], (T, 1, 1)).reshape(T * H * W, dim_h)
    emb_w_expanded = np.tile(emb_w[None, :, :], (T, 1, 1)).reshape(T * H * W, dim_w)

    pos_embed = np.concatenate([emb_t_expanded, emb_h_expanded, emb_w_expanded], axis=1)
    if pad > 0:
        pos_embed = np.concatenate(
            [pos_embed, np.zeros((T * H * W, pad), dtype=pos_embed.dtype)], axis=1
        )
    return pos_embed


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """1D sinusoidal positional embeddings."""
    import numpy as np

    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb
