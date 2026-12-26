from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolicyConfig:
    """Hyperparameters for the Vision-Action Looped Transformer & Static Baseline.

    Input sequence to the Transformer backbone:
        [vision_patches (N_p tokens), proprio_token (1 token), action_queries (chunk_size tokens)]

    Physical depth = n_prelude_layers + n_core_layers + n_coda_layers.
    Effective depth at K loops = n_prelude_layers + K * n_core_layers + n_coda_layers.
    """

    # Vision & robot embodiment specs
    img_size: int = 128
    patch_size: int = 16  # (128 / 16)^2 = 64 visual patch tokens
    in_channels: int = 3
    state_dim: int = 8  # Franka Panda: 7 joints + 1 gripper (SO-101: 5 joints + 1 gripper = 6)
    action_dim: int = 8
    chunk_size: int = 16  # ACT-style action chunk horizon

    # Transformer backbone
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1536  # ~3x d_model for SwiGLU (gate, up, down)

    # Prelude-Core-Coda recurrent depth
    n_prelude_layers: int = 2
    n_core_layers: int = 4
    n_coda_layers: int = 2

    default_loops: int = 4
    max_loops: int = 16
    bptt_steps: int = 4  # Truncated BPTT: backprop through the last `bptt_steps` loops

    # Bidirectional attention for vision-action (set True later for Part 2 causal math/LLM!)
    is_causal: bool = False
    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.img_size % self.patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) must be divisible by patch_size ({self.patch_size})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def num_patches(self) -> int:
        grid = self.img_size // self.patch_size
        return grid * grid

    @property
    def seq_len(self) -> int:
        """Total token sequence length: vision patches + 1 proprio token + action queries."""
        return self.num_patches + 1 + self.chunk_size

    @property
    def physical_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    def effective_layers(self, num_loops: int) -> int:
        return self.n_prelude_layers + num_loops * self.n_core_layers + self.n_coda_layers

    @classmethod
    def tiny(cls, state_dim: int = 8, action_dim: int = 8) -> PolicyConfig:
        """Fast config for unit tests and quick M5 Pro debugging."""
        return cls(
            img_size=32,
            patch_size=8,  # 16 patch tokens
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=4,
            d_model=64,
            n_heads=4,
            d_ff=192,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            default_loops=4,
            max_loops=8,
            bptt_steps=2,
        )

    @classmethod
    def so101(cls) -> PolicyConfig:
        """~28M param visuomotor policy for SO-101 (5 arm joints + 1 gripper = 6 DoF)."""
        return cls(state_dim=6, action_dim=6, chunk_size=16, d_model=512, n_heads=8, d_ff=1536)

    @classmethod
    def franka_panda(cls) -> PolicyConfig:
        """~28M param visuomotor policy for Franka Panda (7 arm joints + 1 gripper = 8 DoF)."""
        return cls(state_dim=8, action_dim=8, chunk_size=16, d_model=512, n_heads=8, d_ff=1536)

    @classmethod
    def franka_60m(cls) -> PolicyConfig:
        """~60M param policy for FSDP2 multi-GPU distributed training benchmarks."""
        return cls(state_dim=8, action_dim=8, chunk_size=16, d_model=768, n_heads=12, d_ff=2048)
