from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ActionExpertConfig:
    """Hyperparameters for the Track B1 Looped Action Expert & Static Baseline.

    Takes multimodal hidden states from `allenai/Molmo3-4B` (Qwen3-4B + SigLIP 2):
      - `vlm_features`: (B, N_vlm, vlm_dim)  [cached in Run 1, live in Run 2 FSDP2]
      - `state`:        (B, state_dim)       [LIBERO Franka: 8D; SO-101: 6D]
    Outputs continuous action chunks:
      - `actions`:      (B, chunk_size, action_dim) [LIBERO Franka: 7D; SO-101: 6D]

    Input sequence to the Transformer backbone:
        [vlm_tokens (N_vlm), proprio_token (1), action_queries (chunk_size)]

    Physical depth = n_prelude_layers + n_core_layers + n_coda_layers.
    Effective depth at K loops = n_prelude_layers + K * n_core_layers + n_coda_layers.
    """

    # Molmo3-4B (Qwen3-4B) backbone interface & robot embodiment dims
    vlm_dim: int = 2560  # Qwen3-4B hidden size inside allenai/Molmo3-4B
    max_vlm_tokens: int = 512  # Upper bound for dual-cam vision + text tokens from Molmo3-4B
    state_dim: int = 8  # LIBERO Franka: 8D EEF pose+gripper; SO-101: 6D joints+gripper
    action_dim: int = 7  # LIBERO Franka: 6D EEF delta + 1D gripper; SO-101: 6D joints+gripper
    chunk_size: int = 16  # ACT-style action chunk horizon

    # Action Expert Transformer backbone (~28M params at d_model=512)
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

    # Bidirectional attention for Action Expert (set True later for Part 2 causal math/LLM!)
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

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def max_seq_len(self) -> int:
        """Maximum total tokens for RoPE precomputation: max_vlm_tokens + 1 + chunk_size."""
        return self.max_vlm_tokens + 1 + self.chunk_size

    @property
    def physical_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    def effective_layers(self, num_loops: int) -> int:
        return self.n_prelude_layers + num_loops * self.n_core_layers + self.n_coda_layers

    @classmethod
    def tiny(cls, state_dim: int = 8, action_dim: int = 7) -> ActionExpertConfig:
        """Fast config for unit tests and quick M5 Pro debugging."""
        return cls(
            vlm_dim=128,
            max_vlm_tokens=32,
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
    def libero(cls) -> ActionExpertConfig:
        """~28M param Action Expert for `lerobot/libero` (Franka: 8D state -> 7D action)."""
        return cls(
            vlm_dim=2560,
            max_vlm_tokens=512,
            state_dim=8,
            action_dim=7,
            chunk_size=16,
            d_model=512,
            n_heads=8,
            d_ff=1536,
        )

    @classmethod
    def libero_60m(cls) -> ActionExpertConfig:
        """~60M param Action Expert for larger capacity / FSDP2 ablations."""
        return cls(
            vlm_dim=2560,
            max_vlm_tokens=512,
            state_dim=8,
            action_dim=7,
            chunk_size=16,
            d_model=768,
            n_heads=12,
            d_ff=2048,
        )

    @classmethod
    def so101(cls) -> ActionExpertConfig:
        """~28M param Action Expert for `lerobot/so101_sim_blue_cube` (6D state -> 6D action)."""
        return cls(
            vlm_dim=2560,
            max_vlm_tokens=512,
            state_dim=6,
            action_dim=6,
            chunk_size=16,
            d_model=512,
            n_heads=8,
            d_ff=1536,
        )
