"""Core Transformer building blocks (modern 2026-2027 architecture).

Implement each class below in order and verify with:
    uv run pytest -k test_rmsnorm
    uv run pytest -k test_rotary
    uv run pytest -k test_causal_attention
    uv run pytest -k test_swiglu
    uv run pytest -k test_transformer_block
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from loopops.model.config import LoopedTransformerConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Formula:
        y = x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * weight

    Tip: Compute the variance/rsqrt in float32 for numerical stability, then cast back to x.dtype.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # TODO: register learnable `self.weight` parameter initialized to ones of shape (d_model,)
        raise NotImplementedError("Implement RMSNorm.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, T, D)
        raise NotImplementedError("Implement RMSNorm.forward")


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) cos/sin tables.

    For head_dim D_h (even), inverse frequencies are:
        inv_freq_i = 1.0 / (theta ** (2i / D_h))  for i in 0 .. D_h/2 - 1
    Positions t in 0 .. max_seq_len - 1 produce angles = outer(t, inv_freq) of shape (T, D_h/2).

    Store `cos` and `sin` as non-persistent buffers so they move with `.to(device)`.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        # TODO: compute cos and sin tables and register_buffer("cos", ..., persistent=False)
        raise NotImplementedError("Implement RotaryEmbedding.__init__")

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) sliced to `seq_len`, broadcastable to (B, H, T, head_dim//2)."""
        raise NotImplementedError("Implement RotaryEmbedding.forward")


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embedding to Q or K tensor.

    Args:
        x:   (B, n_heads, T, head_dim)
        cos: broadcastable to (1, 1, T, head_dim // 2)
        sin: broadcastable to (1, 1, T, head_dim // 2)

    Returns:
        Rotated tensor of same shape and dtype as `x` (preserving vector L2 norm!).
    """
    # TODO: split x into even/odd or first-half/second-half pairs and rotate by (cos, sin)
    raise NotImplementedError("Implement apply_rotary_emb")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and PyTorch SDPA."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        # TODO: define q_proj, k_proj, v_proj, out_proj (bias=False is standard in modern LLMs)
        raise NotImplementedError("Implement CausalSelfAttention.__init__")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:   (B, T, d_model)
            cos, sin: RoPE tables from RotaryEmbedding(T)
        Returns:
            out: (B, T, d_model)

        Tip: Use `F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=...)`
        so it automatically uses Flash/Metal SDPA kernels on M5 Pro MPS and NVIDIA GPUs!
        """
        _ = F.scaled_dot_product_attention  # hint: use this!
        raise NotImplementedError("Implement CausalSelfAttention.forward")


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        # TODO: define gate_proj (d_model -> d_ff), up_proj (d_model -> d_ff),
        # and down_proj (d_ff -> d_model)
        raise NotImplementedError("Implement SwiGLUFFN.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model) -> (B, T, d_model)
        raise NotImplementedError("Implement SwiGLUFFN.forward")


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: RMSNorm -> Attn -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        # TODO: instantiate norm1, attn, norm2, ffn
        raise NotImplementedError("Implement TransformerBlock.__init__")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError("Implement TransformerBlock.forward")
