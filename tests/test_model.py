"""Unit tests for the LoopedTransformer building blocks and recurrent mechanics.

Run one test at a time as you build each component:
    uv run pytest -k test_rmsnorm
    uv run pytest -k test_rotary
    uv run pytest -k test_causal_attention
    uv run pytest -k test_swiglu
    uv run pytest -k test_transformer_block
    uv run pytest tests/test_model.py
"""

from __future__ import annotations

import pytest
import torch

from loopops.model import (
    CausalSelfAttention,
    LoopedOutput,
    LoopedTransformer,
    LoopedTransformerConfig,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUFFN,
    TransformerBlock,
    apply_rotary_emb,
)


@pytest.fixture
def tiny_cfg() -> LoopedTransformerConfig:
    return LoopedTransformerConfig.tiny()


def test_rmsnorm_shape_and_unit_rms() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(d_model=32)
    x = torch.randn(2, 10, 32) * 5.0 + 3.0
    y = norm(x)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    # With weight=1, RMS along the last dimension should be ~1.0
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
    # Rotation is orthogonal: vector norms must be preserved
    assert torch.allclose(x_rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # Position > 0 must actually rotate
    assert not torch.allclose(x_rot[:, :, 1:, :], x[:, :, 1:, :])


def test_causal_attention_is_strictly_causal(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(tiny_cfg).eval()
    rope = RotaryEmbedding(tiny_cfg.head_dim, tiny_cfg.max_seq_len)
    cos, sin = rope(seq_len=8)

    x1 = torch.randn(2, 8, tiny_cfg.d_model)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])  # mutate future tokens 5..7

    with torch.no_grad():
        y1 = attn(x1, cos, sin)
        y2 = attn(x2, cos, sin)

    assert y1.shape == x1.shape
    # Tokens 0..4 must be completely unaffected by changes at tokens 5..7
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5)
    # Tokens 5..7 should differ
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :])


def test_swiglu_shape_and_gradients(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    ffn = SwiGLUFFN(tiny_cfg)
    x = torch.randn(2, 8, tiny_cfg.d_model, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_transformer_block_residual_shape(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    block = TransformerBlock(tiny_cfg)
    rope = RotaryEmbedding(tiny_cfg.head_dim, tiny_cfg.max_seq_len)
    cos, sin = rope(seq_len=10)

    x = torch.randn(2, 10, tiny_cfg.d_model)
    y = block(x, cos, sin)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_looped_transformer_forward_contract(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    model = LoopedTransformer(tiny_cfg)
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 12))

    out = model(input_ids, num_loops=4)
    assert isinstance(out, LoopedOutput)
    assert out.logits.shape == (2, 12, tiny_cfg.vocab_size)
    assert out.halt_probs.shape == (2, 4)
    assert ((out.halt_probs > 0.0) & (out.halt_probs < 1.0)).all()
    assert out.loops_executed == 4
    assert out.prelude_hidden.shape == (2, 12, tiny_cfg.d_model)


def test_variable_loop_depth_changes_output(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    model = LoopedTransformer(tiny_cfg).eval()
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 10))

    with torch.no_grad():
        out_k1 = model(input_ids, num_loops=1)
        out_k4 = model(input_ids, num_loops=4)

    assert out_k1.loops_executed == 1
    assert out_k4.loops_executed == 4
    # Prelude hidden state should be identical regardless of loop count
    assert torch.allclose(out_k1.prelude_hidden, out_k4.prelude_hidden, atol=1e-6)
    # Deeper looping should refine the output logits
    assert not torch.allclose(out_k1.logits, out_k4.logits)


def test_truncated_bptt_trains_prelude_core_and_coda(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    model = LoopedTransformer(tiny_cfg).train()
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 10))

    # Run 6 loops with only the last 2 in the autograd graph
    out = model(input_ids, num_loops=6, bptt_steps=2)
    loss = out.logits.pow(2).mean() + out.halt_probs.mean()
    loss.backward()

    # Thanks to input injection (h_{k-1} + h_0) on the grad-enabled loops,
    # prelude, core, coda, and halting_gate must ALL receive non-zero finite gradients!
    for name, module in [
        ("tok_emb", model.tok_emb),
        ("prelude", model.prelude),
        ("core", model.core),
        ("coda", model.coda),
        ("halting_gate", model.halting_gate),
    ]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients reached {name}"
        assert any(g.abs().sum() > 0 for g in grads), f"Zero gradients on {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradients on {name}"


def test_early_exit_halts_before_max_loops(tiny_cfg: LoopedTransformerConfig) -> None:
    torch.manual_seed(0)
    model = LoopedTransformer(tiny_cfg).eval()
    # Bias halting gate high so sigmoid(logit) ~ 0.99 on loop 1
    with torch.no_grad():
        model.halting_gate.weight.zero_()
        model.halting_gate.bias.fill_(5.0)

    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 8))
    with torch.no_grad():
        out = model(input_ids, num_loops=8, early_exit_threshold=0.9)

    assert out.loops_executed == 1
    assert out.halt_probs.shape == (2, 1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_mps_forward_backward_smoke(tiny_cfg: LoopedTransformerConfig) -> None:
    device = torch.device("mps")
    model = LoopedTransformer(tiny_cfg).to(device)
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 16), device=device)

    out = model(input_ids, num_loops=4, bptt_steps=2)
    loss = out.logits.pow(2).mean()
    loss.backward()

    assert out.logits.device.type == "mps"
    assert torch.isfinite(loss)
