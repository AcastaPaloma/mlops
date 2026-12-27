"""Tests for Phase 5 Continual Learning Replay, Automated Eval Gate, and FSDP2 utilities."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert
from loopops.ops.eval_gate import GateThresholds, evaluate_gate
from loopops.train.continual import ContinualReplayDataset, RenormalizedView


def _write_domain_cache(
    root: Path,
    mean_offset: float,
    action_offset: float,
    n_train: int = 12,
    n_val: int = 8,
) -> None:
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir(parents=True)
    stats = {
        "state_mean": [mean_offset] * 8,
        "state_std": [1.0] * 8,
        "action_mean": [action_offset] * 7,
        "action_std": [1.0] * 7,
        "n_vlm_tokens": 8,
        "vlm_dim": 32,
        "chunk_size": 4,
    }
    (root / "stats.json").write_text(json.dumps(stats))
    for split, n in [("train", n_train), ("val", n_val)]:
        save_file(
            {
                "vlm_features": torch.randn(n, 8, 32, dtype=torch.bfloat16),
                "state": torch.zeros(n, 8, dtype=torch.float32),
                "actions": torch.zeros(n, 4, 7, dtype=torch.float32),
                "task_index": torch.zeros(n, dtype=torch.int64),
                "episode_index": torch.arange(n, dtype=torch.int64),
            },
            str(root / split / "shard_000.safetensors"),
        )


def test_renormalize_and_replay_mix(tmp_path: Path) -> None:
    dom_a = tmp_path / "dom_a"
    dom_b = tmp_path / "dom_b"
    _write_domain_cache(dom_a, mean_offset=0.0, action_offset=0.0)
    _write_domain_cache(dom_b, mean_offset=2.0, action_offset=-1.5)

    ds_a = CachedLiberoDataset(dom_a, split="train")
    ds_b_raw = CachedLiberoDataset(dom_b, split="train")
    ds_b_in_a = RenormalizedView(ds_b_raw, ds_a.stats)

    # Zero in Domain B's normalized space == action_offset (-1.5) in Domain A's space!
    assert torch.allclose(ds_b_in_a.state, torch.full_like(ds_b_in_a.state, 2.0))
    assert torch.allclose(ds_b_in_a.actions, torch.full_like(ds_b_in_a.actions, -1.5))

    mixed = ContinualReplayDataset(ds_a, ds_b_in_a, replay_ratio=0.25)
    assert len(mixed) == 12 + 4


def test_eval_gate_runs_and_emits_verdict(tmp_path: Path) -> None:
    dom_a = tmp_path / "dom_a"
    dom_b = tmp_path / "dom_b"
    _write_domain_cache(dom_a, mean_offset=0.0, action_offset=0.0)
    _write_domain_cache(dom_b, mean_offset=0.0, action_offset=1.0)

    cfg = ActionExpertConfig(
        vlm_dim=32,
        max_vlm_tokens=16,
        state_dim=8,
        action_dim=7,
        chunk_size=4,
        d_model=32,
        n_heads=4,
        d_ff=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        max_loops=4,
        bptt_steps=2,
    )
    model = LoopedActionExpert(cfg)
    ckpt = tmp_path / "m.pt"
    torch.save(
        {"model_type": "looped", "config": asdict(cfg), "state_dict": model.state_dict()}, ckpt
    )

    # Identical candidate -> gain_b == 0.0 -> must REJECT_ROLLBACK
    report = evaluate_gate(
        ckpt, ckpt, dom_a, dom_b, thresholds=GateThresholds(min_gain_domain_b=0.05)
    )
    assert report["passed"] is False
    assert report["verdict"] == "REJECT_ROLLBACK"
    assert report["checks"]["retention_domain_a"] is True
    assert report["checks"]["adaptation_domain_b"] is False
