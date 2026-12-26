"""Vision-Action Looped Transformer Policy & Parameter-Matched Static Baseline.

Matches the exact contracts of:
  - `lerobot/libero` (Franka Panda: 2 cams, 8D EEF+gripper state, 7D delta+gripper action, 40 tasks)
  - `lerobot/so101_sim_blue_cube` (SO-101: 2 cams, 6D joint state, 6D joint action, 1 task)

Architecture (LoopedPolicyTransformer):
    1. Observation Tokenization:
         vision_tokens  = PatchVisionEncoder(images)        # (B, V * N_p, D)
         proprio_token  = proprio_proj(state).unsqueeze(1)  # (B, 1, D)
         task_token     = task_emb(task_ids).unsqueeze(1)   # (B, 1, D) if config.has_task_token
         action_queries = action_queries.expand(B, -1, -1)  # (B, chunk_size, D)
         x = cat([vision_tokens, proprio_token, (task_token), action_queries], dim=1)  # (B, T, D)
    2. Prelude:
         h_0 = Prelude(x)                                   # (B, T, D) -> saved for MMD drift!
    3. Recurrent Core (looped K times):
         h = h_0
         for k in 1..K:
             # Truncated BPTT: run first max(0, K - bptt_steps) loops with torch.no_grad()
             # Input injection: h = Core(h + h_0) so observation never washes out!
             # Halting gate:    p_halt^(k) = sigmoid(halting_gate(h_action_mean))
             # Early exit:      if early_exit_threshold is set and p_halt.min() >= threshold: break
    4. Coda & Action Head:
         h = final_norm(Coda(h))
         action_tokens = h[:, -chunk_size:, :]              # (B, chunk_size, D)
         actions = action_head(action_tokens)               # (B, chunk_size, action_dim)

Verify your implementation with:
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from loopops.model.blocks import PatchVisionEncoder, RMSNorm, RotaryEmbedding, TransformerBlock
from loopops.model.config import PolicyConfig


@dataclass
class PolicyOutput:
    """Structured output returned by both LoopedPolicyTransformer and StaticBaselineTransformer.

    Keeping one unified contract makes A/B testing, shadow/canary serving, and drift monitoring
    work seamlessly for both the Looped policy and the Static baseline!
    """

    actions: torch.Tensor  # (B, chunk_size, action_dim)
    halt_probs: torch.Tensor  # (B, loops_executed) in (0, 1)
    loops_executed: int
    prelude_hidden: torch.Tensor  # (B, T, d_model) -> used for visual/state MMD drift


class LoopedPolicyTransformer(nn.Module):
    """Elastic-depth Prelude-Core-Coda visuomotor policy."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config

        # TODO: build the modules:
        #   - self.vision_encoder: PatchVisionEncoder(config)
        #   - self.proprio_proj:   nn.Linear(config.state_dim, config.d_model)
        #   - self.task_emb:       nn.Embedding(config.num_tasks, config.d_model)
        #                          if config.has_task_token else None
        #   - self.action_queries: nn.Parameter of shape (1, config.chunk_size, config.d_model)
        #   - self.rope:           RotaryEmbedding(config.head_dim, config.seq_len,
        #                                          config.rope_theta)
        #   - self.prelude:        nn.ModuleList of `n_prelude_layers` TransformerBlocks
        #   - self.core:           nn.ModuleList of `n_core_layers` TransformerBlocks (shared!)
        #   - self.coda:           nn.ModuleList of `n_coda_layers` TransformerBlocks
        #   - self.final_norm:     RMSNorm(config.d_model, config.norm_eps)
        #   - self.action_head:    nn.Linear(config.d_model, config.action_dim)
        #   - self.halting_gate:   nn.Linear(config.d_model, 1)
        _ = (PatchVisionEncoder, RMSNorm, RotaryEmbedding, TransformerBlock)
        raise NotImplementedError("Implement LoopedPolicyTransformer.__init__")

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
        images: torch.Tensor,
        state: torch.Tensor,
        task_ids: torch.Tensor | None = None,
        num_loops: int | None = None,
        bptt_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> PolicyOutput:
        """
        Args:
            images:               (B, V, C, H, W) multi-camera RGB frames (agentview + wrist)
            state:                (B, state_dim) robot proprioceptive state
            task_ids:             Optional (B,) int64 task indices (LIBERO 0..39). If omitted when
                                  `config.has_task_token` is True, default to zeros of shape (B,).
            num_loops:            Core loop count K (defaults to config.default_loops)
            bptt_steps:           Truncated BPTT window during training
                                  (defaults to config.bptt_steps). Loops before (K - bptt_steps)
                                  run without building an autograd graph.
                                  Hint: keep input injection using live `h_0` (with grad!) on
                                  grad-enabled loops so gradients reach vision, proprio, & prelude.
            early_exit_threshold: Optional float in (0, 1). If set (eval/serving time),
                                  stop looping early once `halt_prob.min() >= early_exit_threshold`.

        Returns:
            PolicyOutput(actions, halt_probs, loops_executed, prelude_hidden)
        """
        raise NotImplementedError("Implement LoopedPolicyTransformer.forward")

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)


class StaticBaselineTransformer(nn.Module):
    """Parameter-matched non-looped baseline (1 forward pass through `physical_layers` blocks).

    Same vision stem, proprio projection, task embedding, action queries, and exact same total
    Transformer blocks (`n_prelude + n_core + n_coda`), so comparing against
    `LoopedPolicyTransformer` isolates the effect of recurrent-depth looping at equal weight budget!
    """

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config
        # TODO: instantiate the same frontend/head + `config.physical_layers` unique blocks
        # (No halting_gate needed; return ones of shape (B, 1) for halt_probs and loops_executed=1)
        raise NotImplementedError("Implement StaticBaselineTransformer.__init__")

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        task_ids: torch.Tensor | None = None,
    ) -> PolicyOutput:
        """Run a single forward pass (no looping) and return a PolicyOutput."""
        raise NotImplementedError("Implement StaticBaselineTransformer.forward")

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)
