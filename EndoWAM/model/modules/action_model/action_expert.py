"""Bidirectional discrete action expert, Eq. 5."""

import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention, FeedForward
from torch import nn


class DecoderBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, head_dim: int, cross_dim: int, dropout: float = 0.1
    ):
        super().__init__()
        # 1. Bidirectional self-attention
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = Attention(
            query_dim=dim, heads=num_heads, dim_head=head_dim, dropout=dropout, bias=True
        )
        # 2. Cross-attention to vl_embs
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = Attention(
            query_dim=dim,
            cross_attention_dim=cross_dim,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=True,
        )
        # 3. FFN
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn="gelu-approximate")

    def forward(self, x: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        # bidirectional self-attn
        x = x + self.self_attn(self.norm1(x))
        # cross-attn
        x = x + self.cross_attn(self.norm2(x), encoder_hidden_states=encoder_hidden_states)
        # FFN
        x = x + self.ff(self.norm3(x))
        return x


class ActionExpert(nn.Module):
    def __init__(self, context=2048, width=768, heads=12, layers=6, mlp=2560):
        super().__init__()
        from EndoWAM.config import FULL

        self.queries = nn.Parameter(torch.randn(FULL.horizon, width) * 0.02)
        self.blocks = nn.ModuleList(
            DecoderBlock(width, heads, width // heads, context) for _ in range(layers)
        )
        self.norm_out = nn.LayerNorm(width)
        self.cls_head = nn.Sequential(nn.Linear(width, mlp), nn.GELU(), nn.Linear(mlp, 9))

    def forward(self, hidden):
        context = hidden.flatten(2).transpose(1, 2)
        x = self.queries.expand(len(context), -1, -1)
        for block in self.blocks:
            x = block(x, context)
        return self.cls_head(self.norm_out(x)).unflatten(-1, (3, 3))


def action_loss(logits, labels, valid):
    ce = F.cross_entropy(logits.float().movedim(-1, 1), labels.long() + 1, reduction="none")
    return (ce * valid).sum() / valid.sum().clamp_min(1)
