"""Core Transformer building blocks (reusable for Track B1 Action Expert & Part 2 LLM).

Includes:
  - RMSNorm
  - RotaryEmbedding + apply_rotary_emb
  - MultiHeadSelfAttention (bidirectional for Action Expert, causal for Part 2 LLM)
  - SwiGLUFFN
  - TransformerBlock (pre-norm residual block)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from loopops.model.config import ActionExpertConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Formula:
        y = x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * weight
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) cos/sin tables."""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)

        # Store as (1, 1, max_seq_len, head_dim // 2) for direct broadcasting over (B, H, T, D_h/2)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) sliced to `seq_len` of shape (1, 1, seq_len, head_dim // 2)."""
        if seq_len > self.cos.shape[2]:
            raise ValueError(f"seq_len ({seq_len}) exceeds precomputed max ({self.cos.shape[2]})")
        return self.cos[:, :, :seq_len, :], self.sin[:, :, :seq_len, :]


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embedding to Q or K tensor.

    Args:
        x:   (B, n_heads, seq_len, head_dim)
        cos: (1, 1, seq_len, head_dim // 2)
        sin: (1, 1, seq_len, head_dim // 2)

    Returns:
        Rotated tensor of same shape and dtype as `x` (preserving vector L2 norm).
    """
    x1, x2 = x.float().chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and PyTorch SDPA.

    Supports both bidirectional attention (is_causal=False, for Track B1 Action Expert)
    and causal attention (is_causal=True, for Part 2 autoregressive math/LLM).
    """

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.is_causal = config.is_causal
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.out_proj(attn_out)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: RMSNorm -> Attn -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.attn = MultiHeadSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x
