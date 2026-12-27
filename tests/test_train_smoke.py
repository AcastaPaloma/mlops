"""Smoke tests for CachedLiberoDataset and local training loop."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import torch
from safetensors.torch import save_file

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.train.train_local import train


def _make_fake_cache(root: Path, n_train: int = 16, n_val: int = 8) -> None:
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir(parents=True)
    stats = {
        "state_mean": [0.0] * 8,
        "state_std": [1.0] * 8,
        "action_mean": [0.0] * 7,
        "action_std": [1.0] * 7,
        "n_vlm_tokens": 16,
        "vlm_dim": 64,
        "chunk_size": 4,
    }
    (root / "stats.json").write_text(json.dumps(stats))

    for split, n in [("train", n_train), ("val", n_val)]:
        save_file(
            {
                "vlm_features": torch.randn(n, 16, 64, dtype=torch.bfloat16),
                "state": torch.randn(n, 8, dtype=torch.float32),
                "actions": torch.randn(n, 4, 7, dtype=torch.float32),
                "task_index": torch.arange(n, dtype=torch.int64) % 10,
                "episode_index": torch.arange(n, dtype=torch.int64),
            },
            str(root / split / "shard_000.safetensors"),
        )


def test_cached_dataset_and_train_smoke(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    _make_fake_cache(cache_dir)

    ds = CachedLiberoDataset(cache_dir, split="train")
    assert len(ds) == 16
    assert ds.n_vlm_tokens == 16
    assert ds.vlm_dim == 64

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    for model_type in ("looped", "static"):
        args = Namespace(
            model=model_type,
            data=str(cache_dir),
            run_name="smoke",
            experiment="smoke-exp",
            tracking_uri=tracking_uri,
            output_dir=str(tmp_path / "ckpts"),
            epochs=1,
            batch_size=4,
            lr=1e-3,
            weight_decay=0.0,
            halt_loss_weight=0.1,
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_prelude=1,
            n_core=1,
            n_coda=1,
            max_loops=4,
            bptt_steps=2,
            no_deep_supervision=False,
            dropout=0.0,
            log_every=2,
            seed=0,
        )
        metrics = train(args)
        assert "val/primary_l1" in metrics
        assert (tmp_path / "ckpts" / f"{model_type}_smoke" / "best.pt").exists()
