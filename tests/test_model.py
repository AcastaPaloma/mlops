"""Unit tests for the Vision-Action Looped Transformer & Static Baseline.

Contracts verified against:
  - `lerobot/libero` (Franka Panda: 2 cams, state_dim=8, action_dim=7, 40 tasks)
  - `lerobot/so101_sim_blue_cube` (SO-101: 2 cams, state_dim=6, action_dim=6, 1 task)

Run one test at a time as you build each component:
    uv run pytest -k test_rmsnorm
    uv run pytest -k test_rotary
    uv run pytest -k test_patch_vision
    uv run pytest -k test_attention
    uv run pytest -k test_swiglu
    uv run pytest -k test_transformer_block
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

import pytest
import torch

from loopops.model import (
    LoopedPolicyTransformer,
    MultiHeadSelfAttention,
    PatchVisionEncoder,
    PolicyConfig,
    PolicyOutput,
    RMSNorm,
    RotaryEmbedding,
    StaticBaselineTransformer,
    SwiGLUFFN,
    TransformerBlock,
    apply_rotary_emb,
)


@pytest.fixture
def tiny_cfg() -> PolicyConfig:
    return PolicyConfig.tiny()


def _rand_images(cfg: PolicyConfig, batch_size: int = 2, device: str | torch.device = "cpu"):
    return torch.randn(
        batch_size,
        cfg.num_cameras,
        cfg.in_channels,
        cfg.img_size,
        cfg.img_size,
        device=device,
    )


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


def test_patch_vision_encoder_multicam_shape(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    enc = PatchVisionEncoder(tiny_cfg)
    images = _rand_images(tiny_cfg, batch_size=2)
    tokens = enc(images)

    assert tokens.shape == (2, tiny_cfg.total_vision_tokens, tiny_cfg.d_model)
    assert torch.isfinite(tokens).all()
    # Different camera views should produce distinct tokens (even if given identical frames)
    same_cam = images[:, :1].expand(-1, tiny_cfg.num_cameras, -1, -1, -1)
    same_tokens = enc(same_cam)
    n_p = tiny_cfg.num_patches
    assert not torch.allclose(same_tokens[:, :n_p], same_tokens[:, n_p : 2 * n_p])


def test_attention_bidirectional_and_causal() -> None:
    torch.manual_seed(0)
    # 1. Bidirectional (Vision-Action default): future tokens DO affect earlier tokens
    bi_cfg = PolicyConfig.tiny()
    bi_cfg.is_causal = False
    bi_attn = MultiHeadSelfAttention(bi_cfg).eval()
    rope = RotaryEmbedding(bi_cfg.head_dim, bi_cfg.seq_len)
    cos, sin = rope(seq_len=8)

    x1 = torch.randn(2, 8, bi_cfg.d_model)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])

    with torch.no_grad():
        assert not torch.allclose(bi_attn(x1, cos, sin)[:, :5, :], bi_attn(x2, cos, sin)[:, :5, :])

    # 2. Causal (Part 2 LLM mode): future tokens MUST NOT affect earlier tokens
    causal_cfg = PolicyConfig.tiny()
    causal_cfg.is_causal = True
    causal_attn = MultiHeadSelfAttention(causal_cfg).eval()
    with torch.no_grad():
        y1 = causal_attn(x1, cos, sin)
        y2 = causal_attn(x2, cos, sin)
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5)
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :])


def test_swiglu_shape_and_gradients(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    ffn = SwiGLUFFN(tiny_cfg)
    x = torch.randn(2, 8, tiny_cfg.d_model, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_transformer_block_residual_shape(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    block = TransformerBlock(tiny_cfg)
    rope = RotaryEmbedding(tiny_cfg.head_dim, tiny_cfg.seq_len)
    cos, sin = rope(seq_len=10)

    x = torch.randn(2, 10, tiny_cfg.d_model)
    y = block(x, cos, sin)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize(
    "embodiment,state_dim,action_dim,num_cams,num_tasks",
    [
        ("libero_franka", 8, 7, 2, 40),
        ("so101", 6, 6, 2, 1),
    ],
)
def test_looped_policy_libero_and_so101_contracts(
    embodiment: str,
    state_dim: int,
    action_dim: int,
    num_cams: int,
    num_tasks: int,
) -> None:
    torch.manual_seed(0)
    cfg = PolicyConfig.tiny(
        state_dim=state_dim,
        action_dim=action_dim,
        num_cameras=num_cams,
        num_tasks=num_tasks,
    )
    model = LoopedPolicyTransformer(cfg)

    images = _rand_images(cfg, batch_size=2)
    state = torch.randn(2, state_dim)
    task_ids = torch.randint(0, num_tasks, (2,))
    out = model(images, state, task_ids=task_ids, num_loops=4)

    assert isinstance(out, PolicyOutput), f"Failed for {embodiment}"
    assert out.actions.shape == (2, cfg.chunk_size, action_dim)
    assert out.halt_probs.shape == (2, 4)
    assert ((out.halt_probs > 0.0) & (out.halt_probs < 1.0)).all()
    assert out.loops_executed == 4
    assert out.prelude_hidden.shape == (2, cfg.seq_len, cfg.d_model)


def test_task_conditioning_changes_actions(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    model = LoopedPolicyTransformer(tiny_cfg).eval()
    images = _rand_images(tiny_cfg, batch_size=2)
    state = torch.randn(2, tiny_cfg.state_dim)

    with torch.no_grad():
        out_t0 = model(images, state, task_ids=torch.tensor([0, 0]), num_loops=2)
        out_t1 = model(images, state, task_ids=torch.tensor([1, 2]), num_loops=2)

    assert not torch.allclose(out_t0.actions, out_t1.actions)


def test_variable_loop_depth_refines_actions(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    model = LoopedPolicyTransformer(tiny_cfg).eval()
    images = _rand_images(tiny_cfg, batch_size=2)
    state = torch.randn(2, tiny_cfg.state_dim)

    with torch.no_grad():
        out_k1 = model(images, state, num_loops=1)
        out_k4 = model(images, state, num_loops=4)

    assert out_k1.loops_executed == 1
    assert out_k4.loops_executed == 4
    assert torch.allclose(out_k1.prelude_hidden, out_k4.prelude_hidden, atol=1e-6)
    assert not torch.allclose(out_k1.actions, out_k4.actions)


def test_truncated_bptt_trains_vision_prelude_core_and_coda(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    model = LoopedPolicyTransformer(tiny_cfg).train()
    images = _rand_images(tiny_cfg, batch_size=2)
    state = torch.randn(2, tiny_cfg.state_dim)
    task_ids = torch.tensor([0, 1])

    out = model(images, state, task_ids=task_ids, num_loops=6, bptt_steps=2)
    loss = out.actions.pow(2).mean() + out.halt_probs.mean()
    loss.backward()

    for name, module in [
        ("vision_encoder", model.vision_encoder),
        ("proprio_proj", model.proprio_proj),
        ("task_emb", model.task_emb),
        ("prelude", model.prelude),
        ("core", model.core),
        ("coda", model.coda),
        ("action_head", model.action_head),
        ("halting_gate", model.halting_gate),
    ]:
        assert module is not None
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        assert any(g.abs().sum() > 0 for g in grads), f"Zero gradients on {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradients on {name}"


def test_early_exit_halts_before_max_loops(tiny_cfg: PolicyConfig) -> None:
    torch.manual_seed(0)
    model = LoopedPolicyTransformer(tiny_cfg).eval()
    with torch.no_grad():
        model.halting_gate.weight.zero_()
        model.halting_gate.bias.fill_(5.0)

    images = _rand_images(tiny_cfg, batch_size=2)
    state = torch.randn(2, tiny_cfg.state_dim)
    with torch.no_grad():
        out = model(images, state, num_loops=8, early_exit_threshold=0.9)

    assert out.loops_executed == 1
    assert out.halt_probs.shape == (2, 1)


def test_static_baseline_is_parameter_matched(tiny_cfg: PolicyConfig) -> None:
    looped = LoopedPolicyTransformer(tiny_cfg)
    baseline = StaticBaselineTransformer(tiny_cfg)

    images = _rand_images(tiny_cfg, batch_size=2)
    state = torch.randn(2, tiny_cfg.state_dim)
    out = baseline(images, state)

    assert out.actions.shape == (2, tiny_cfg.chunk_size, tiny_cfg.action_dim)
    assert out.loops_executed == 1
    assert out.halt_probs.shape == (2, 1)

    # Looped differs from Baseline ONLY by the tiny (d_model + 1) halting gate!
    diff = abs(looped.count_parameters() - baseline.count_parameters())
    assert diff == tiny_cfg.d_model + 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_mps_forward_backward_smoke(tiny_cfg: PolicyConfig) -> None:
    device = torch.device("mps")
    model = LoopedPolicyTransformer(tiny_cfg).to(device)
    images = _rand_images(tiny_cfg, batch_size=2, device=device)
    state = torch.randn(2, tiny_cfg.state_dim, device=device)
    task_ids = torch.tensor([0, 1], device=device)

    out = model(images, state, task_ids=task_ids, num_loops=4, bptt_steps=2)
    loss = out.actions.pow(2).mean()
    loss.backward()

    assert out.actions.device.type == "mps"
    assert torch.isfinite(loss)
