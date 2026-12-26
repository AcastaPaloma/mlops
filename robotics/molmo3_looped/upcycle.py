"""Starter blueprints for turning pretrained Molmo 3 (Qwen3-4B + SigLIP 2) into a Looped VLA.

Two explorable paths (see robotics/README.md for memory math & trade-offs):
  1. Track B1 (`Molmo3LoopedActionExpert`):
       Frozen/LoRA Molmo3-4B extracts rich 3D-grounded multimodal hidden states,
       which condition a lightweight Looped Action Expert (~30M) that loops K times
       to refine continuous robot action chunks (Franka 8-DoF / SO-101 6-DoF).
  2. Track B2 (`GatedLoopBlockWrapper`):
       True UpLoop-style backbone upcycling: wraps a slice of pretrained Qwen3 decoder
       layers inside Molmo3 with zero-initialized residual gates so loop k=1 matches the
       pretrained model identically, and loops k=2..K learn damped latent refinement.

Note: When ready to run against real HuggingFace weights (`allenai/Molmo3-4B`), add:
    uv add transformers accelerate peft
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class Molmo3LoopConfig:
    """Configuration for upcycling `allenai/Molmo3-4B` into a Looped VLA."""

    model_id: str = "allenai/Molmo3-4B"
    # Which Qwen3 decoder layers to loop in Track B2 (e.g., middle 8 layers of a 36-layer backbone)
    loop_start_layer: int = 12
    loop_end_layer: int = 20
    max_loops: int = 6
    bptt_steps: int = 2
    # Robotics action chunk specs (LIBERO Franka: 8D state, 7D action; SO-101: 6D state & action)
    state_dim: int = 8
    action_dim: int = 7
    chunk_size: int = 16
    # Sufficiency / early-exit threshold (LoopVLA-style dynamic halting)
    early_exit_threshold: float = 0.85


class GatedLoopBlockWrapper(nn.Module):
    """Track B2: UpLoop-style zero-initialized gated wrapper around pretrained Qwen3 layers.

    Why zero-initialized gates matter:
        If you naively run pretrained layers [start:end] twice, activations go out-of-distribution
        immediately and destroy Molmo3's 3D spatial grounding.

        Instead, for extra refinement loops k >= 2:
            delta = block(h + scale * h_anchor) - h
            h_next = h + tanh(gate_k) * delta
        Initializing `gate_k = 0.0` guarantees that at fine-tuning step 0,
        the upcycled model is 100% mathematically identical to pretrained Molmo3!
    """

    def __init__(
        self,
        core_layers: nn.ModuleList,
        d_model: int,
        max_loops: int = 6,
    ) -> None:
        super().__init__()
        self.core_layers = core_layers
        self.max_loops = max_loops

        # One scalar residual gate per extra loop (k = 2..max_loops), zero-initialized!
        self.loop_gates = nn.Parameter(torch.zeros(max_loops))
        # Input-injection scale (also zero-initialized so step 0 preserves pretrained forward pass)
        self.anchor_scale = nn.Parameter(torch.tensor(0.0))
        # LoopVLA-style sufficiency / halting head predicting when action representation is ready
        self.sufficiency_head = nn.Linear(d_model, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_loops: int = 2,
        bptt_steps: int = 2,
        early_exit_threshold: float | None = None,
        **layer_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run pretrained core_layers for 1 base pass + (num_loops - 1) gated refinement loops.

        TODO (when exploring Track B2):
          1. Pass 1 (k=0): run `self.core_layers` normally to match pretrained Molmo3 exactly;
             save `h_anchor = hidden_states` before looping.
          2. Passes k=1..num_loops-1:
             - Wrap early loops (< num_loops - bptt_steps) in `torch.no_grad()` when training.
             - Compute `refined = run_layers(h + self.anchor_scale * h_anchor)`.
             - Update `h = h + torch.tanh(self.loop_gates[k]) * (refined - h)`.
             - Score sufficiency: `p_halt = torch.sigmoid(self.sufficiency_head(h.mean(dim=1)))`.
             - If `early_exit_threshold` is set and `p_halt.min() >= early_exit_threshold`: break.
          3. Return `(h, halt_probs, loops_executed)`.
        """
        raise NotImplementedError(
            "Track B2 stub — implement when exploring Molmo3 backbone looping"
        )


class Molmo3LoopedActionExpert(nn.Module):
    """Track B1 (Recommended for M5 Pro 24 GB): Frozen/LoRA Molmo3-4B + Looped Action Expert.

    Architecture (inspired by pi_0 + LoopVLA):
      - Perception Backbone: `allenai/Molmo3-4B` processes RGB camera image(s) + task prompt
        ("pick up the red cube and place it in the tray") -> produces 3D-grounded hidden states
        (plus optional native Molmo3 pointing/depth tokens!).
      - Looped Action Expert: Projects Molmo3 hidden states into a compact d_model (e.g., 512),
        concatenates robot proprioception + action queries, and runs YOUR Prelude-Core-Coda
        looped core for K iterations to output smooth `(B, chunk_size, action_dim)` action chunks
        and `halt_probs` (which still power our K-bar drift detector and elastic-K SLA shedding!).
    """

    def __init__(self, config: Molmo3LoopConfig, backbone_dim: int = 2560) -> None:
        super().__init__()
        self.config = config
        self.backbone_dim = backbone_dim
        # TODO (when exploring Track B1):
        #   - Project Molmo3 hidden states (backbone_dim -> expert d_model)
        #   - Reuse your `TransformerBlock` Prelude-Core-Coda from `loopops.model.blocks`
        #   - Add proprio_proj(state_dim -> d_model), action_queries, action_head, halting_gate
        raise NotImplementedError(
            "Track B1 stub — finish src/loopops/model/ first, then wire Molmo3 features here"
        )
