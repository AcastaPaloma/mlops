"""Tests for LIBERO policy discovery, stats matching, and checkpoint loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.sim.policy_registry import (
    discover_policies,
    infer_stats_and_suite,
    load_policy_and_stats,
    resolve_policy_selection,
)


def _write_dummy_stats(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_vlm_tokens": 16,
        "state_mean": [0.0] * 8,
        "state_std": [1.0] * 8,
        "action_mean": [0.0] * 7,
        "action_std": [1.0] * 7,
    }
    path.write_text(json.dumps(payload))


def _save_tiny_ckpt(path: Path, model_type: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = ActionExpertConfig.tiny()
    cfg.default_loops = 3
    model = LoopedActionExpert(cfg) if model_type == "looped" else StaticActionBaseline(cfg)
    torch.save(
        {
            "model_type": model_type,
            "config": cfg.__dict__,
            "state_dict": model.state_dict(),
        },
        path,
    )


def test_infer_stats_and_suite(tmp_path: Path) -> None:
    data_root = tmp_path / "cached"
    _write_dummy_stats(data_root / "libero_spatial_full" / "stats.json")
    _write_dummy_stats(data_root / "libero_spatial" / "stats.json")
    _write_dummy_stats(data_root / "libero_10_full" / "stats.json")

    stats_cl, suite_cl = infer_stats_and_suite("cl_looped_replay-25pct", data_root)
    assert stats_cl.parent.name == "libero_spatial_full"
    assert suite_cl == "libero_spatial"

    stats_l10, suite_l10 = infer_stats_and_suite("looped_libero10-4m-edge", data_root)
    assert stats_l10.parent.name == "libero_10_full"
    assert suite_l10 == "libero_10"

    stats_10t, suite_10t = infer_stats_and_suite("looped_10tasks-v1", data_root)
    assert stats_10t.parent.name == "libero_spatial"
    assert suite_10t == "libero_spatial"


def test_discover_resolve_and_load(tmp_path: Path) -> None:
    data_root = tmp_path / "cached"
    _write_dummy_stats(data_root / "libero_spatial_full" / "stats.json")
    _write_dummy_stats(data_root / "libero_10_full" / "stats.json")

    ckpt_dir = tmp_path / "checkpoints"
    _save_tiny_ckpt(ckpt_dir / "static_432ep-v1" / "best.pt", "static")
    _save_tiny_ckpt(ckpt_dir / "cl_looped_replay-25pct" / "best.pt", "looped")
    _save_tiny_ckpt(ckpt_dir / "looped_libero10-4m-edge" / "best.pt", "looped")

    entries = discover_policies(checkpoints_dir=ckpt_dir, data_root=data_root)
    assert [e.name for e in entries] == [
        "cl_looped_replay-25pct",
        "static_432ep-v1",
        "looped_libero10-4m-edge",
    ]
    assert entries[0].default_num_loops == 3
    assert entries[1].default_num_loops == 1

    assert resolve_policy_selection(entries, None) == 0
    assert resolve_policy_selection(entries, "1") == 1
    assert resolve_policy_selection(entries, "4m-edge") == 2
    assert resolve_policy_selection(entries, "static_432ep-v1") == 1

    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_policy_selection(entries, "looped")

    model, stats = load_policy_and_stats(entries[0], torch.device("cpu"))
    assert isinstance(model, LoopedActionExpert)
    assert stats["n_vlm_tokens"] == 16
    assert stats["action_mean"].shape == (7,)
