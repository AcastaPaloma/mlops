"""Fast PyTorch Dataset for pre-cached Molmo3-4B LIBERO-Spatial features."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset


class CachedLiberoDataset(Dataset):
    """Loads pre-cached `.safetensors` shards produced by `scripts/cache_libero_spatial.py`.

    Each shard stores:
      - `vlm_features`: (N, N_vlm, 2560) bfloat16
      - `state`:        (N, state_dim)   float32 (already normalized)
      - `actions`:      (N, chunk_size, action_dim) float32 (already normalized)
      - `task_index`:   (N,)             int64
      - `episode_index`:(N,)             int64
    """

    def __init__(self, cache_dir: str | Path, split: str = "train") -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split

        stats_path = self.cache_dir / "stats.json"
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing stats.json in {self.cache_dir}")
        self.stats = json.loads(stats_path.read_text())

        split_dir = self.cache_dir / split
        shard_paths = sorted(split_dir.glob("shard_*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No shard_*.safetensors found in {split_dir}")

        vlm_list, state_list, act_list, task_list, ep_list = [], [], [], [], []
        for p in shard_paths:
            data = load_file(str(p))
            vlm_list.append(data["vlm_features"])
            state_list.append(data["state"])
            act_list.append(data["actions"])
            task_list.append(data["task_index"])
            ep_list.append(data["episode_index"])

        self.vlm_features = torch.cat(vlm_list, dim=0)
        self.state = torch.cat(state_list, dim=0)
        self.actions = torch.cat(act_list, dim=0)
        self.task_index = torch.cat(task_list, dim=0)
        self.episode_index = torch.cat(ep_list, dim=0)

    def __len__(self) -> int:
        return self.state.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "vlm_features": self.vlm_features[idx],
            "state": self.state[idx],
            "actions": self.actions[idx],
            "task_index": self.task_index[idx],
        }

    @property
    def n_vlm_tokens(self) -> int:
        return int(self.vlm_features.shape[1])

    @property
    def vlm_dim(self) -> int:
        return int(self.vlm_features.shape[2])

    @property
    def state_dim(self) -> int:
        return int(self.state.shape[1])

    @property
    def chunk_size(self) -> int:
        return int(self.actions.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[2])
