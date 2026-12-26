"""Core Vision + Transformer building blocks (reusable for Vision-Action & Part 2 LLM).

Implement each class below in order and verify with:
    uv run pytest -k test_rmsnorm
    uv run pytest -k test_rotary
    uv run pytest -k test_patch_vision
    uv run pytest -k test_attention
    uv run pytest -k test_swiglu
    uv run pytest -k test_transformer_block
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from loopops.model.config import PolicyConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Formula:
        y = x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * weight

    Tip: Compute mean/rsqrt in float32 for numerical stability, then cast back to x.dtype.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # TODO: register learnable `self.weight` initialized to ones of shape (d_model,)
        raise NotImplementedError("Implement RMSNorm.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, T, D)
        raise NotImplementedError("Implement RMSNorm.forward")


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) cos/sin tables.

    For head_dim D_h (even), inverse frequencies are:
        inv_freq_i = 1.0 / (theta ** (2i / D_h))  for i in 0 .. D_h/2 - 1
    Positions t in 0 .. max_seq_len - 1 produce angles = outer(t, inv_freq) of shape (T, D_h/2).

    Store `cos` and `sin` as non-persistent buffers so they move automatically with `.to(device)`.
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
    # TODO: split x into pairs and rotate by (cos, sin)
    raise NotImplementedError("Implement apply_rotary_emb")


class PatchVisionEncoder(nn.Module):
    """Multi-camera ViT-style patchify stem: (B, V, C, H, W) -> (B, V * N_p, D).

    Matches `lerobot/libero` (`image` + `image2` wrist cam) and `lerobot/so101_sim_blue_cube`
    (front + wrist cam). Applies a shared Conv2d(in_channels, d_model, k=patch_size, s=patch_size)
    to every camera view, adds learnable spatial `pos_emb (1, 1, N_p, D)` and per-camera
    `cam_emb (1, num_cameras, 1, D)`, flattens `(V, N_p)` -> `V * N_p`, and applies RMSNorm.

    Later (Track B1), swap this encoder for frozen Molmo3-4B features without changing the backbone!
    """

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.num_cameras = config.num_cameras
        # TODO:
        #   - self.patch_proj: nn.Conv2d(in_channels, d_model, kernel_size=patch_size,
        #                                stride=patch_size)
        #   - self.pos_emb: nn.Parameter of shape (1, 1, config.num_patches, config.d_model)
        #   - self.cam_emb: nn.Parameter of shape (1, config.num_cameras, 1, config.d_model)
        #   - self.norm: RMSNorm(config.d_model, config.norm_eps)
        raise NotImplementedError("Implement PatchVisionEncoder.__init__")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Args:
            images: (B, V, C, H, W) multi-camera RGB frames (also accept (B, C, H, W) if V == 1
                    by unsqueezing dim=1).
        Returns:
            patch tokens of shape (B, V * num_patches, d_model).
        """
        raise NotImplementedError("Implement PatchVisionEncoder.forward")


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and PyTorch SDPA.

    Supports both bidirectional attention (is_causal=False, for Vision-Action policy)
    and causal attention (is_causal=True, for Part 2 autoregressive math/LLM).
    """

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.is_causal = config.is_causal
        self.dropout = config.dropout
        # TODO: define q_proj, k_proj, v_proj, out_proj (bias=False is standard)
        raise NotImplementedError("Implement MultiHeadSelfAttention.__init__")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Args: x (B, T, D) -> Returns: (B, T, D).

        Tip: Use `F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal, dropout_p=...)`
        so it runs on Metal SDPA on your M5 Pro and FlashAttention on NVIDIA GPUs.
        """
        _ = F.scaled_dot_product_attention  # hint: use this!
        raise NotImplementedError("Implement MultiHeadSelfAttention.forward")


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        # TODO: define gate_proj (d_model -> d_ff), up_proj (d_model -> d_ff),
        # and down_proj (d_ff -> d_model)
        raise NotImplementedError("Implement SwiGLUFFN.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, T, D)
        raise NotImplementedError("Implement SwiGLUFFN.forward")


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: RMSNorm -> Attn -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        # TODO: instantiate norm1, attn (MultiHeadSelfAttention), norm2, ffn
        raise NotImplementedError("Implement TransformerBlock.__init__")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError("Implement TransformerBlock.forward")
