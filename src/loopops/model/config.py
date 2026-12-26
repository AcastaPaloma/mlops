from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LoopedTransformerConfig:
    """Hyperparameters for the Prelude-Core-Coda Looped Transformer.

    Physical depth = n_prelude_layers + n_core_layers + n_coda_layers.
    Effective depth at K loops = n_prelude_layers + K * n_core_layers + n_coda_layers.
    """

    vocab_size: int = 512
    max_seq_len: int = 512
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1536  # ~3x d_model for SwiGLU (3 projections: gate, up, down)

    n_prelude_layers: int = 2
    n_core_layers: int = 4
    n_coda_layers: int = 2

    default_loops: int = 4
    max_loops: int = 16
    bptt_steps: int = 4  # Truncated BPTT: backprop through the last `bptt_steps` loops

    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True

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
    def physical_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    def effective_layers(self, num_loops: int) -> int:
        return self.n_prelude_layers + num_loops * self.n_core_layers + self.n_coda_layers

    @classmethod
    def tiny(cls) -> LoopedTransformerConfig:
        """Fast config for unit tests and quick M5 Pro debugging."""
        return cls(
            vocab_size=128,
            max_seq_len=64,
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
    def base_30m(cls) -> LoopedTransformerConfig:
        """~28M physical params (small rule/math vocab -> almost all params in reasoning layers).

        Trains super fast on M5 Pro MPS; at K=12 loops has 52 effective layers.
        """
        return cls(
            vocab_size=512,
            max_seq_len=512,
            d_model=512,
            n_heads=8,
            d_ff=1536,
            n_prelude_layers=2,
            n_core_layers=4,
            n_coda_layers=2,
        )

    @classmethod
    def base_90m(cls) -> LoopedTransformerConfig:
        """~85M-90M physical params for FSDP2 distributed training benchmarks."""
        return cls(
            vocab_size=32_000,
            max_seq_len=512,
            d_model=768,
            n_heads=12,
            d_ff=2048,
            n_prelude_layers=2,
            n_core_layers=4,
            n_coda_layers=2,
        )
