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
    step_actions: list[torch.Tensor] | None = None  # Optional intermediate actions for Ouro loss


class LoopedActionExpert(nn.Module):
    """Elastic-depth Prelude-Core-Coda Action Expert conditioned on Molmo3-4B features."""

    def __init__(self, config: ActionExpertConfig) -> None:
        super().__init__()
        self.config = config

        self.vlm_proj = nn.Linear(config.vlm_dim, config.d_model)
        self.vlm_norm = RMSNorm(config.d_model, config.norm_eps)
        self.proprio_proj = nn.Linear(config.state_dim, config.d_model)
        self.action_queries = nn.Parameter(
            torch.randn(1, config.chunk_size, config.d_model) * 0.02
        )
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)

        self.prelude = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_prelude_layers)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_core_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_coda_layers)]
        )

        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.action_head = nn.Linear(config.d_model, config.action_dim)
        self.halting_gate = nn.Linear(config.d_model, 1)

        # GLM-5.4-style pre-loop norm + lightweight per-token progressive gate (keeps norms bounded)
        gate_dim = max(16, config.d_model // 8)
        self.loop_norm = RMSNorm(config.d_model, config.norm_eps)
        self.loop_gate = nn.Sequential(
            nn.Linear(config.d_model, gate_dim),
            nn.SiLU(),
            nn.Linear(gate_dim, config.d_model),
        )
        # Negative bias -> gentle initial blend (~0.12) so deep loops refine rather than shock h
        nn.init.constant_(self.loop_gate[-1].bias, -2.0)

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

    def _decode_actions(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        h_out = self.final_norm(self._run_blocks(self.coda, h, cos, sin))
        return self.action_head(h_out[:, -self.config.chunk_size :, :])

    def forward(
        self,
        vlm_features: torch.Tensor,
        state: torch.Tensor,
        num_loops: int | None = None,
        bptt_steps: int | None = None,
        early_exit_threshold: float | None = None,
        return_all_steps: bool = False,
    ) -> ActionOutput:
        """
        Args:
            vlm_features:         (B, n_vlm, config.vlm_dim) hidden states from Molmo3-4B
            state:                (B, config.state_dim) robot proprioceptive state
            num_loops:            Core loop count K (defaults to config.default_loops)
            bptt_steps:           Truncated BPTT window during training
                                  (defaults to config.bptt_steps)
            early_exit_threshold: Optional float in (0, 1). Stop looping early once
                                  `p_halt.min() >= early_exit_threshold`.

        Returns:
            ActionOutput(actions, halt_probs, loops_executed, prelude_hidden)
        """
        batch_size, n_vlm, _ = vlm_features.shape
        seq_len = n_vlm + 1 + self.config.chunk_size
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds config.max_seq_len ({self.config.max_seq_len})"
            )

        k_loops = self.config.default_loops if num_loops is None else num_loops
        if k_loops < 1:
            raise ValueError(f"num_loops ({k_loops}) must be >= 1")
        bptt_window = self.config.bptt_steps if bptt_steps is None else bptt_steps

        # 1. Tokenize VLM features, proprioception, and learnable action-chunk queries
        vlm_tokens = self.vlm_norm(self.vlm_proj(vlm_features))  # (B, n_vlm, d_model)
        proprio_token = self.proprio_proj(state).unsqueeze(1)  # (B, 1, d_model)
        queries = self.action_queries.expand(batch_size, -1, -1)  # (B, chunk_size, d_model)
        x = torch.cat([vlm_tokens, proprio_token, queries], dim=1)  # (B, seq_len, d_model)

        cos, sin = self.rope(seq_len)

        # 2. Prelude: produces anchor representation h_0 (also returned for MMD drift)
        h_0 = self._run_blocks(self.prelude, x, cos, sin)

        # 3. Recurrent Core with normalized input injection, GLM-5.4 progressive gate, & BPTT
        no_grad_loops = max(0, k_loops - bptt_window) if self.training else 0
        h = h_0
        halt_probs_list: list[torch.Tensor] = []
        step_actions: list[torch.Tensor] | None = [] if return_all_steps else None

        for k in range(k_loops):
            use_no_grad = k < no_grad_loops
            with torch.set_grad_enabled(not use_no_grad):
                core_in = self.loop_norm(h) + h_0
                candidate = self._run_blocks(self.core, core_in, cos, sin)
                if k == 0:
                    h = candidate
                else:
                    gate = torch.sigmoid(self.loop_gate(h))
                    h = (1.0 - gate) * h + gate * candidate
                pooled = h[:, -self.config.chunk_size :, :].mean(dim=1)
                p_halt = torch.sigmoid(self.halting_gate(pooled)).squeeze(-1)

                if step_actions is not None and not use_no_grad:
                    step_actions.append(self._decode_actions(h, cos, sin))

            halt_probs_list.append(p_halt)
            if early_exit_threshold is not None and p_halt.min().item() >= early_exit_threshold:
                break

        halt_probs = torch.stack(halt_probs_list, dim=1)  # (B, loops_executed)

        # 4. Coda & Action Head (reuse last decoded step if deep supervision already computed it)
        actions = (
            step_actions[-1]
            if (step_actions is not None and len(step_actions) > 0)
            else self._decode_actions(h, cos, sin)
        )

        return ActionOutput(
            actions=actions,
            halt_probs=halt_probs,
            loops_executed=len(halt_probs_list),
            prelude_hidden=h_0,
            step_actions=step_actions,
        )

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

        self.vlm_proj = nn.Linear(config.vlm_dim, config.d_model)
        self.vlm_norm = RMSNorm(config.d_model, config.norm_eps)
        self.proprio_proj = nn.Linear(config.state_dim, config.d_model)
        self.action_queries = nn.Parameter(
            torch.randn(1, config.chunk_size, config.d_model) * 0.02
        )
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.physical_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.action_head = nn.Linear(config.d_model, config.action_dim)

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

    def forward(self, vlm_features: torch.Tensor, state: torch.Tensor) -> ActionOutput:
        """Run a single forward pass (no looping) and return an ActionOutput."""
        batch_size, n_vlm, _ = vlm_features.shape
        seq_len = n_vlm + 1 + self.config.chunk_size
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds config.max_seq_len ({self.config.max_seq_len})"
            )

        vlm_tokens = self.vlm_norm(self.vlm_proj(vlm_features))
        proprio_token = self.proprio_proj(state).unsqueeze(1)
        queries = self.action_queries.expand(batch_size, -1, -1)
        x = torch.cat([vlm_tokens, proprio_token, queries], dim=1)

        cos, sin = self.rope(seq_len)
        h = self._run_blocks(self.blocks, x, cos, sin)

        h_norm = self.final_norm(h)
        actions = self.action_head(h_norm[:, -self.config.chunk_size :, :])
        halt_probs = torch.ones(batch_size, 1, device=vlm_features.device, dtype=actions.dtype)

        return ActionOutput(
            actions=actions,
            halt_probs=halt_probs,
            loops_executed=1,
            prelude_hidden=h,
        )

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)
