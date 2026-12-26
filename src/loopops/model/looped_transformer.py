"""Prelude-Core-Coda Looped Transformer with Halting Gate & Truncated BPTT.

Inspired by 2025-2026 recurrent-depth LLMs (Huginn / Ouro):
    1. Prelude: embeds tokens + runs `n_prelude_layers` blocks -> h_0
    2. Core:    runs `n_core_layers` shared blocks K times:
                    h_k = Core(h_{k-1} + h_0)    # input injection keeps prompt anchored!
                At each loop k, a lightweight Halting Gate predicts p_halt^(k) in (0, 1).
                During training, the first max(0, K - bptt_steps) loops run under `torch.no_grad()`
                (truncated BPTT) so activation memory stays flat even at K=16.
                During inference, if `early_exit_threshold` is set and all items in the batch
                exceed the threshold, exit early!
    3. Coda:    runs `n_coda_layers` blocks -> RMSNorm -> LM head -> logits.

Verify your implementation with:
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from loopops.model.blocks import RMSNorm, RotaryEmbedding, TransformerBlock
from loopops.model.config import LoopedTransformerConfig


@dataclass
class LoopedOutput:
    """Structured output returned by LoopedTransformer.forward.

    Keeping this rich contract pays off in Phases 3-5:
      - `halt_probs` & `loops_executed` drive our native loop-depth drift monitor (K-bar).
      - `prelude_hidden` drives our MMD input-embedding drift monitor without an extra forward pass.
    """

    logits: torch.Tensor  # (B, T, vocab_size)
    halt_probs: torch.Tensor  # (B, loops_executed) in (0, 1)
    loops_executed: int
    prelude_hidden: torch.Tensor  # (B, T, d_model)


class LoopedTransformer(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.config = config

        # TODO: build the modules:
        #   - self.tok_emb: nn.Embedding(config.vocab_size, config.d_model)
        #   - self.rope: RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        #   - self.prelude: nn.ModuleList of `n_prelude_layers` TransformerBlocks
        #   - self.core:    nn.ModuleList of `n_core_layers` TransformerBlocks (shared in loop!)
        #   - self.coda:    nn.ModuleList of `n_coda_layers` TransformerBlocks
        #   - self.final_norm: RMSNorm(config.d_model, config.norm_eps)
        #   - self.lm_head: nn.Linear(config.d_model, config.vocab_size, bias=False)
        #       (if config.tie_embeddings: self.lm_head.weight = self.tok_emb.weight)
        #   - self.halting_gate: nn.Linear(config.d_model, 1)
        #       (maps pooled hidden state at end of each core loop -> scalar halt logit)
        _ = (RMSNorm, RotaryEmbedding, TransformerBlock)
        raise NotImplementedError("Implement LoopedTransformer.__init__")

    def _run_blocks(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        for block in blocks:
            x = block(x, cos, sin)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        bptt_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> LoopedOutput:
        """
        Args:
            input_ids:            (B, T) token indices
            num_loops:            Recurrent core loops K (defaults to config.default_loops)
            bptt_steps:           Truncated BPTT window during training
                                  (defaults to config.bptt_steps). Loops before (K - bptt_steps)
                                  run without building an autograd graph.
                                  Hint: keep input injection using live `h_0` (with grad!) on
                                  grad-enabled loops so gradients reach `prelude` and `tok_emb`.
            early_exit_threshold: Optional float in (0, 1). If set (eval/serving time),
                                  stop early once `halt_prob.min() >= early_exit_threshold`.

        Returns:
            LoopedOutput(logits, halt_probs, loops_executed, prelude_hidden)
        """
        raise NotImplementedError("Implement LoopedTransformer.forward")

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)
