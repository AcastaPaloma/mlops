"""Unit tests for the Track B1 Looped Action Expert & Parameter-Matched Static Baseline.

Contracts verified against Molmo3-4B (Qwen3-4B + SigLIP 2) hidden states for:
  - `lerobot/libero` (Franka Panda: state_dim=8, action_dim=7)
  - `lerobot/so101_sim_blue_cube` (SO-101: state_dim=6, action_dim=6)

Run one test at a time as you build each component:
    uv run pytest -k test_rmsnorm
    uv run pytest -k test_rotary
    uv run pytest -k test_attention
    uv run pytest -k test_swiglu
    uv run pytest -k test_transformer_block
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

import pytest
import torch

from loopops.model import (
    ActionExpertConfig,
    ActionOutput,
    LoopedActionExpert,
    MultiHeadSelfAttention,
    RMSNorm,
    RotaryEmbedding,
    StaticActionBaseline,
    SwiGLUFFN,
    TransformerBlock,
    apply_rotary_emb,
)


@pytest.fixture
def tiny_cfg() -> ActionExpertConfig:
    return ActionExpertConfig.tiny()


def test_rmsnorm_shape_and_unit_rms() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(d_model=32)
    x = torch.randn(2, 10, 32) * 5.0 + 3.0
    y = norm(x)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rotary_embedding_shapes_and_norm_preservation() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64)
    cos, sin = rope(seq_len=12)

    x = torch.randn(2, 4, 12, 16)
    x_rot = apply_rotary_emb(x, cos, sin)

    assert x_rot.shape == x.shape
    assert x_rot.dtype == x.dtype
    assert torch.allclose(x_rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(x_rot[:, :, 1:, :], x[:, :, 1:, :])


def test_attention_bidirectional_and_causal() -> None:
    torch.manual_seed(0)
    # 1. Bidirectional (Track B1 Action Expert default): future tokens affect earlier tokens
    bi_cfg = ActionExpertConfig.tiny()
    bi_cfg.is_causal = False
    bi_attn = MultiHeadSelfAttention(bi_cfg).eval()
    rope = RotaryEmbedding(bi_cfg.head_dim, bi_cfg.max_seq_len)
    cos, sin = rope(seq_len=8)

    x1 = torch.randn(2, 8, bi_cfg.d_model)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])

    with torch.no_grad():
        assert not torch.allclose(bi_attn(x1, cos, sin)[:, :5, :], bi_attn(x2, cos, sin)[:, :5, :])

    # 2. Causal (Part 2 LLM mode): future tokens MUST NOT affect earlier tokens
    causal_cfg = ActionExpertConfig.tiny()
    causal_cfg.is_causal = True
    causal_attn = MultiHeadSelfAttention(causal_cfg).eval()
    with torch.no_grad():
        y1 = causal_attn(x1, cos, sin)
        y2 = causal_attn(x2, cos, sin)
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5)
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :])


def test_swiglu_shape_and_gradients(tiny_cfg: ActionExpertConfig) -> None:
    torch.manual_seed(0)
    ffn = SwiGLUFFN(tiny_cfg)
    x = torch.randn(2, 8, tiny_cfg.d_model, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_transformer_block_residual_shape(tiny_cfg: ActionExpertConfig) -> None:
    torch.manual_seed(0)
    block = TransformerBlock(tiny_cfg)
    rope = RotaryEmbedding(tiny_cfg.head_dim, tiny_cfg.max_seq_len)
    cos, sin = rope(seq_len=10)

    x = torch.randn(2, 10, tiny_cfg.d_model)
    y = block(x, cos, sin)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize(
    "embodiment,state_dim,action_dim,n_vlm",
    [
        ("libero_franka", 8, 7, 20),
        ("so101", 6, 6, 12),
    ],
)
def test_looped_action_expert_libero_and_so101_contracts(
    embodiment: str,
    state_dim: int,
    action_dim: int,
    n_vlm: int,
) -> None:
    torch.manual_seed(0)
    cfg = ActionExpertConfig.tiny(state_dim=state_dim, action_dim=action_dim)
    model = LoopedActionExpert(cfg)

    vlm_features = torch.randn(2, n_vlm, cfg.vlm_dim)
    state = torch.randn(2, state_dim)
    out = model(vlm_features, state, num_loops=4)

    expected_seq_len = n_vlm + 1 + cfg.chunk_size
    assert isinstance(out, ActionOutput), f"Failed for {embodiment}"
    assert out.actions.shape == (2, cfg.chunk_size, action_dim)
    assert out.halt_probs.shape == (2, 4)
    assert ((out.halt_probs > 0.0) & (out.halt_probs < 1.0)).all()
    assert out.loops_executed == 4
    assert out.prelude_hidden.shape == (2, expected_seq_len, cfg.d_model)


def test_variable_loop_depth_refines_actions(tiny_cfg: ActionExpertConfig) -> None:
    torch.manual_seed(0)
    model = LoopedActionExpert(tiny_cfg).eval()
    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim)
    state = torch.randn(2, tiny_cfg.state_dim)

    with torch.no_grad():
        out_k1 = model(vlm_features, state, num_loops=1)
        out_k4 = model(vlm_features, state, num_loops=4)

    assert out_k1.loops_executed == 1
    assert out_k4.loops_executed == 4
    assert torch.allclose(out_k1.prelude_hidden, out_k4.prelude_hidden, atol=1e-6)
    assert not torch.allclose(out_k1.actions, out_k4.actions)


def test_truncated_bptt_trains_vlm_proj_prelude_core_and_coda(
    tiny_cfg: ActionExpertConfig,
) -> None:
    torch.manual_seed(0)
    model = LoopedActionExpert(tiny_cfg).train()
    # requires_grad=True simulates Run 2 end-to-end FSDP2 backprop into Molmo3-4B LoRA!
    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim, requires_grad=True)
    state = torch.randn(2, tiny_cfg.state_dim)

    out = model(vlm_features, state, num_loops=6, bptt_steps=2)
    loss = out.actions.pow(2).mean() + out.halt_probs.mean()
    loss.backward()

    # Gradients must even reach `vlm_features` for Run 2 end-to-end training!
    assert vlm_features.grad is not None
    assert vlm_features.grad.abs().sum() > 0 and torch.isfinite(vlm_features.grad).all()

    for name, module in [
        ("vlm_proj", model.vlm_proj),
        ("vlm_norm", model.vlm_norm),
        ("proprio_proj", model.proprio_proj),
        ("prelude", model.prelude),
        ("core", model.core),
        ("coda", model.coda),
        ("action_head", model.action_head),
        ("halting_gate", model.halting_gate),
        ("loop_norm", model.loop_norm),
        ("loop_gate", model.loop_gate),
    ]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        assert any(g.abs().sum() > 0 for g in grads), f"Zero gradients on {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradients on {name}"


def test_early_exit_halts_before_max_loops(tiny_cfg: ActionExpertConfig) -> None:
    torch.manual_seed(0)
    model = LoopedActionExpert(tiny_cfg).eval()
    with torch.no_grad():
        model.halting_gate.weight.zero_()
        model.halting_gate.bias.fill_(5.0)

    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim)
    state = torch.randn(2, tiny_cfg.state_dim)
    with torch.no_grad():
        out = model(vlm_features, state, num_loops=8, early_exit_threshold=0.9)

    assert out.loops_executed == 1
    assert out.halt_probs.shape == (2, 1)


def test_static_baseline_is_parameter_matched(tiny_cfg: ActionExpertConfig) -> None:
    looped = LoopedActionExpert(tiny_cfg)
    baseline = StaticActionBaseline(tiny_cfg)

    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim)
    state = torch.randn(2, tiny_cfg.state_dim)
    out = baseline(vlm_features, state)

    assert out.actions.shape == (2, tiny_cfg.chunk_size, tiny_cfg.action_dim)
    assert out.loops_executed == 1
    assert out.halt_probs.shape == (2, 1)

    # Looped differs from Baseline only by the tiny halting gate + GLM-5.4 bottleneck loop gate
    n_looped = looped.count_parameters()
    n_base = baseline.count_parameters()
    assert abs(n_looped - n_base) / n_base < 0.02


def test_deep_supervision_returns_bptt_step_actions(tiny_cfg: ActionExpertConfig) -> None:
    torch.manual_seed(0)
    model = LoopedActionExpert(tiny_cfg).train()
    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim)
    state = torch.randn(2, tiny_cfg.state_dim)

    out = model(vlm_features, state, num_loops=6, bptt_steps=3, return_all_steps=True)
    assert out.step_actions is not None
    assert len(out.step_actions) == 3
    assert all(a.shape == (2, tiny_cfg.chunk_size, tiny_cfg.action_dim) for a in out.step_actions)
    assert torch.allclose(out.step_actions[-1], out.actions)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_mps_forward_backward_smoke(tiny_cfg: ActionExpertConfig) -> None:
    device = torch.device("mps")
    model = LoopedActionExpert(tiny_cfg).to(device)
    vlm_features = torch.randn(2, 16, tiny_cfg.vlm_dim, device=device)
    state = torch.randn(2, tiny_cfg.state_dim, device=device)

    out = model(vlm_features, state, num_loops=4, bptt_steps=2)
    loss = out.actions.pow(2).mean()
    loss.backward()

    assert out.actions.device.type == "mps"
    assert torch.isfinite(loss)
