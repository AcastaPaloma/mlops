"""Track B1 Looped Action Expert & Parameter-Matched Static Baseline (for Molmo3-4B).

Plugs directly into BOTH:
  - Run 1 (M5 Pro local): pre-cached frozen `allenai/Molmo3-4B` hidden states `(B, N_vlm, 2560)`
  - Run 2 (4x GPU FSDP2): live `allenai/Molmo3-4B` hidden states trained end-to-end with LoRA

Supports both LIBERO Franka Panda (8D state -> 7D action) and SO-101 (6D state -> 6D action).

Architecture (LoopedActionExpert):
    1. Tokenization:
         vlm_tokens     = vlm_norm(vlm_proj(vlm_features))  # (B, N_vlm, D)
         proprio_token  = proprio_proj(state).unsqueeze(1)  # (B, 1, D)
         action_queries = action_queries.expand(B, -1, -1)  # (B, M, D)
         x = cat([vlm_tokens, proprio_token, action_queries], dim=1)  # (B, T, D), T = N_vlm + 1 + M
    2. Prelude:
         h_0 = Prelude(x, cos, sin)                         # (B, T, D) -> saved for MMD drift!
    3. Recurrent Core (looped K times):
         h = h_0
         for k in 0..K-1:
             # Truncated BPTT: run first max(0, K - bptt_steps) loops with torch.no_grad()
             # Input injection: h = Core(h + h_0, cos, sin) so VLM+state never wash out!
             # Halting gate:    p_halt^(k) = sigmoid(halting_gate(pooled))
             # Early exit:      if early_exit_threshold is set and p_halt.min() >= threshold: break
    4. Coda & Action Head:
         h = final_norm(Coda(h, cos, sin))
         actions = action_head(h[:, -M:, :])                # (B, M, action_dim)

Verify your implementation with:
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from loopops.model.blocks import RMSNorm, RotaryEmbedding, TransformerBlock
from loopops.model.config import ActionExpertConfig


@dataclass
class ActionOutput:
    """Unified output contract for both LoopedActionExpert and StaticActionBaseline.

    Powers every downstream MLOps stage:
      - `actions`        -> robot control in MuJoCo & Ray Serve
      - `halt_probs` & `loops_executed` -> early-exit serving & native loop-depth drift (K-bar)
      - `prelude_hidden` -> MMD embedding drift monitor with zero extra forward pass
    """

    actions: torch.Tensor  # (B, chunk_size, action_dim)
    halt_probs: torch.Tensor  # (B, loops_executed) in (0, 1)
    loops_executed: int
    prelude_hidden: torch.Tensor  # (B, T, d_model)


class LoopedActionExpert(nn.Module):
    """Elastic-depth Prelude-Core-Coda Action Expert conditioned on Molmo3-4B features."""

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.config = config

        # TODO: build the modules:
        #   - self.rope:           RotaryEmbedding(config.head_dim, config.max_seq_len,
        #                                          config.rope_theta)
        #   - self.prelude:        nn.ModuleList of `n_prelude_layers` TransformerBlocks
        #   - self.core:           nn.ModuleList of `n_core_layers` TransformerBlocks (shared!)
        #   - self.coda:           nn.ModuleList of `n_coda_layers` TransformerBlocks
        #   - self.final_norm:     RMSNorm(config.d_model, config.norm_eps)
        #   - self.action_head:    nn.Linear(config.d_model, config.action_dim)
        #   - self.halting_gate:   nn.Linear(config.d_model, 1)
        self.vlm_proj = nn.Linear(config.vlm_dim, config.d_model) # (B, ~450, 2560) -> (B, ~450, 512)
        self.vlm_norm = RMSNorm(config.d_model, config.norm_eps) # (B, ~450, 512) -> (B, ~450, 512)

        self.proprio_proj = nn.Linear(config.state_dim, config.d_model) # (B, 1, 8) -> (B, 1, 512)
        self.action_queries =nn.Parameter(torch.randn(1, config.chunk_size, config.d_model) * 0.02) # (B, 16, 512)

        self.rope = 

        self.prelude = nn.ModuleList of `n_prelude_layers` TransformerBlocks
        self.core:           nn.ModuleList of `n_core_layers` TransformerBlocks (shared!)
        self.coda:           nn.ModuleList of `n_coda_layers` TransformerBlocks

        _ = (RMSNorm, RotaryEmbedding, TransformerBlock)


        raise NotImplementedError("Implement LoopedActionExpert.__init__")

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
        vlm_features: torch.Tensor,
        state: torch.Tensor,
        num_loops: int | None = None,
        bptt_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> ActionOutput:
        """
        Args:
            vlm_features:         (B, N_vlm, vlm_dim) hidden states from Molmo3-4B
                                  (N_vlm can vary per batch, up to config.max_vlm_tokens)
            state:                (B, state_dim) robot proprioceptive state
            num_loops:            Core loop count K (defaults to config.default_loops)
            bptt_steps:           Truncated BPTT window during training
                                  (defaults to config.bptt_steps). Loops before (K - bptt_steps)
                                  run under `torch.no_grad()`.
                                  Hint: keep `h_0` live (with grad!) in `h + h_0` on grad-enabled
                                  loops so gradients flow back to `vlm_proj`, `proprio_proj`,
                                  and `prelude` (and into Molmo3 LoRA in Run 2 FSDP2!).
            early_exit_threshold: Optional float in (0, 1). If set (eval/serving time),
                                  stop looping early once `halt_prob.min() >= early_exit_threshold`.

        Returns:
            ActionOutput(actions, halt_probs, loops_executed, prelude_hidden)
        """
        self.vlm_features = vlm_features
        self.state = state

        vlm_features_shape = self.vlm_features.shape
        self.seq_len = vlm_features_shape[1] + 1 + self.config.chunk_size

        ### Model ###
        x = self.vlm_proj(self.vlm_features)
        x = self.vlm_norm(x)

        s = self.proprio_proj(self.state)

        
        raise NotImplementedError("Implement LoopedActionExpert.forward")

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)


class StaticActionBaseline(nn.Module):
    """Parameter-matched non-looped Action Expert (1 pass through `physical_layers` blocks).

    Uses the exact same `vlm_proj`, `vlm_norm`, `proprio_proj`, `action_queries`, `action_head`,
    and `n_prelude + n_core + n_coda` unique Transformer blocks so comparing against
    `LoopedActionExpert` isolates recurrent depth at equal weight budget!
    """

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.config = config
        # TODO: instantiate the same frontend/head + `config.physical_layers` unique blocks
        # (No halting_gate needed; return ones of shape (B, 1) for halt_probs and loops_executed=1)
        raise NotImplementedError("Implement StaticActionBaseline.__init__")

    def forward(self, vlm_features: torch.Tensor, state: torch.Tensor) -> ActionOutput:
        """Run a single forward pass (no looping) and return an ActionOutput."""
        raise NotImplementedError("Implement StaticActionBaseline.forward")

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)
