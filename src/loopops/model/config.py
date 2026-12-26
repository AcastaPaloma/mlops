from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolicyConfig:
    """Hyperparameters for the Vision-Action Looped Transformer & Static Baseline.

    Matched directly to `lerobot/libero` (Franka Panda) and `lerobot/so101_sim_blue_cube` (SO-101):
      - Multi-camera input: `images` of shape (B, num_cameras, 3, H, W)
        (agentview/front + wrist camera; 256x256 resized to img_size=128 in dataloader)
      - Proprioception:     `state` of shape (B, state_dim)
      - Optional task ID:   `task_ids` of shape (B,) for multi-task LIBERO (40 tasks)
      - Action chunk:       `actions` of shape (B, chunk_size, action_dim)

    Input sequence to the Transformer backbone:
        [vision_patches (V * N_p), proprio (1), task_token (1 if num_tasks > 0), action_queries (M)]

    Physical depth = n_prelude_layers + n_core_layers + n_coda_layers.
    Effective depth at K loops = n_prelude_layers + K * n_core_layers + n_coda_layers.
    """

    # Vision & robot embodiment specs
    img_size: int = 128
    patch_size: int = 16  # (128 / 16)^2 = 64 visual patch tokens per camera
    in_channels: int = 3
    num_cameras: int = 2  # agentview/front + wrist cam (both LIBERO & SO-101 have 2 cams)
    state_dim: int = 8  # LIBERO Franka: 8D EEF pose+gripper; SO-101: 6D joints+gripper
    action_dim: int = 7  # LIBERO Franka: 6D EEF delta + 1D gripper; SO-101: 6D joints+gripper
    chunk_size: int = 16  # ACT-style action chunk horizon
    num_tasks: int = 40  # LIBERO has 40 tasks across its 4 suites (set 0 to disable task token)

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
        if self.num_cameras < 1:
            raise ValueError(f"num_cameras ({self.num_cameras}) must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def num_patches(self) -> int:
        """Number of spatial patches per single camera view."""
        grid = self.img_size // self.patch_size
        return grid * grid

    @property
    def total_vision_tokens(self) -> int:
        return self.num_cameras * self.num_patches

    @property
    def has_task_token(self) -> bool:
        return self.num_tasks > 0

    @property
    def seq_len(self) -> int:
        """Total tokens: vision patches + proprio (1) + task (0 or 1) + action queries."""
        return self.total_vision_tokens + 1 + int(self.has_task_token) + self.chunk_size

    @property
    def physical_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    def effective_layers(self, num_loops: int) -> int:
        return self.n_prelude_layers + num_loops * self.n_core_layers + self.n_coda_layers

    @classmethod
    def tiny(
        cls,
        state_dim: int = 8,
        action_dim: int = 7,
        num_cameras: int = 2,
        num_tasks: int = 4,
    ) -> PolicyConfig:
        """Fast config for unit tests and quick M5 Pro debugging."""
        return cls(
            img_size=32,
            patch_size=8,  # 16 patch tokens per camera
            num_cameras=num_cameras,
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=4,
            num_tasks=num_tasks,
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
    def libero(cls) -> PolicyConfig:
        """~28M param policy matching `lerobot/libero` (Franka, 2 cams, 8D state, 7D action)."""
        return cls(
            num_cameras=2,
            state_dim=8,
            action_dim=7,
            chunk_size=16,
            num_tasks=40,
            d_model=512,
            n_heads=8,
            d_ff=1536,
        )

    @classmethod
    def libero_60m(cls) -> PolicyConfig:
        """~60M param LIBERO policy for Phase 2 FSDP2 multi-GPU distributed scaling benchmarks."""
        return cls(
            num_cameras=2,
            state_dim=8,
            action_dim=7,
            chunk_size=16,
            num_tasks=40,
            d_model=768,
            n_heads=12,
            d_ff=2048,
        )

    @classmethod
    def so101(cls) -> PolicyConfig:
        """~28M param policy matching `lerobot/so101_sim_blue_cube` (2 cams, 6D state & action)."""
        return cls(
            num_cameras=2,
            state_dim=6,
            action_dim=6,
            chunk_size=16,
            num_tasks=1,
            d_model=512,
            n_heads=8,
            d_ff=1536,
        )
