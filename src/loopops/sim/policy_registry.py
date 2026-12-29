"""Checkpoint discovery, stats matching, and runtime policy loading for LIBERO."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline

PREFERRED_ORDER: tuple[str, ...] = (
    "cl_looped_replay-25pct",
    "static_432ep-v1",
    "looped_432ep-v2-glm-ouro",
    "static_libero10-28m-v1",
    "looped_libero10-28m-v2",
    "looped_libero10-4m-edge",
    "static_libero10-4m-edge",
    "cl_looped_naive-0pct",
)


@dataclass(frozen=True)
class PolicyEntry:
    """Metadata describing a loadable LIBERO action-expert checkpoint."""

    name: str
    checkpoint_path: Path
    stats_path: Path
    model_type: str
    param_count: int
    default_suite: str
    default_num_loops: int

    @property
    def params_m(self) -> float:
        return self.param_count / 1e6

    @property
    def short_label(self) -> str:
        return f"{self.name} [{self.model_type.upper()} {self.params_m:.1f}M]"


def infer_stats_and_suite(name: str, data_root: Path) -> tuple[Path, str]:
    """Infer matching normalization stats.json and default LIBERO suite from checkpoint name."""
    lower = name.lower()
    spatial_full = data_root / "libero_spatial_full" / "stats.json"
    spatial_small = data_root / "libero_spatial" / "stats.json"
    libero10_full = data_root / "libero_10_full" / "stats.json"

    # Continual learning checkpoints were re-normalized into Domain A (libero_spatial_full).
    if lower.startswith("cl_"):
        return (spatial_full if spatial_full.exists() else spatial_small), "libero_spatial"

    if "libero10" in lower or "libero_10" in lower:
        return (libero10_full if libero10_full.exists() else spatial_full), "libero_10"

    if "10tasks" in lower:
        return (spatial_small if spatial_small.exists() else spatial_full), "libero_spatial"

    return (spatial_full if spatial_full.exists() else spatial_small), "libero_spatial"


def _inspect_checkpoint_meta(ckpt_path: Path) -> tuple[str, int, int]:
    """Read model_type, parameter count, and default loop count from a .pt checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = str(ckpt.get("model_type", "looped"))
    state_dict = ckpt.get("state_dict", {})
    param_count = sum(int(t.numel()) for t in state_dict.values() if isinstance(t, torch.Tensor))
    cfg = ckpt.get("config", {})
    default_loops = int(cfg.get("default_loops", 4)) if model_type == "looped" else 1
    return model_type, param_count, default_loops


def build_policy_entry(
    ckpt_path: Path,
    data_root: Path = Path("data/cached"),
    stats_override: Path | None = None,
) -> PolicyEntry:
    """Create a PolicyEntry for a specific checkpoint file."""
    ckpt_path = ckpt_path.resolve()
    name = ckpt_path.parent.name if ckpt_path.name == "best.pt" else ckpt_path.stem
    inferred_stats, default_suite = infer_stats_and_suite(name, data_root)
    stats_path = stats_override.resolve() if stats_override is not None else inferred_stats
    model_type, param_count, default_loops = _inspect_checkpoint_meta(ckpt_path)
    return PolicyEntry(
        name=name,
        checkpoint_path=ckpt_path,
        stats_path=stats_path,
        model_type=model_type,
        param_count=param_count,
        default_suite=default_suite,
        default_num_loops=default_loops,
    )


def discover_policies(
    checkpoints_dir: Path = Path("checkpoints"),
    data_root: Path = Path("data/cached"),
) -> list[PolicyEntry]:
    """Discover all trained checkpoints under checkpoints/*/best.pt in preferred order."""
    if not checkpoints_dir.exists():
        return []

    entries: list[PolicyEntry] = []
    for ckpt_path in sorted(checkpoints_dir.glob("*/best.pt")):
        try:
            entries.append(build_policy_entry(ckpt_path, data_root=data_root))
        except Exception:
            continue

    order_map = {name: idx for idx, name in enumerate(PREFERRED_ORDER)}
    entries.sort(key=lambda e: (order_map.get(e.name, len(PREFERRED_ORDER)), e.name))
    return entries


def resolve_policy_selection(
    entries: list[PolicyEntry],
    selector: str | None,
) -> int:
    """Resolve an index, exact name, or substring selector to an index in entries."""
    if not entries:
        raise ValueError("No policy checkpoints discovered.")
    if selector is None or not selector.strip():
        return 0

    sel = selector.strip()
    if sel.isdigit():
        idx = int(sel)
        if 0 <= idx < len(entries):
            return idx
        raise ValueError(f"Policy index {idx} out of range (0..{len(entries) - 1}).")

    lower = sel.lower()
    for idx, entry in enumerate(entries):
        if entry.name.lower() == lower:
            return idx

    matches = [idx for idx, entry in enumerate(entries) if lower in entry.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(entries[i].name for i in matches)
        raise ValueError(f"Ambiguous policy selector '{sel}'. Matches: {names}")

    available = ", ".join(e.name for e in entries)
    raise ValueError(f"Unknown policy '{sel}'. Available: {available}")


def load_policy_and_stats(
    entry: PolicyEntry,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load policy weights onto device and parse its normalization stats.json."""
    ckpt = torch.load(entry.checkpoint_path, map_location="cpu", weights_only=False)
    model_type = str(ckpt["model_type"])
    cfg = ActionExpertConfig(**ckpt["config"])
    model: torch.nn.Module = (
        LoopedActionExpert(cfg) if model_type == "looped" else StaticActionBaseline(cfg)
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    raw_stats = json.loads(entry.stats_path.read_text())
    stats: dict[str, Any] = {
        "state_mean": np.array(raw_stats["state_mean"], dtype=np.float32),
        "state_std": np.array(raw_stats["state_std"], dtype=np.float32),
        "action_mean": np.array(raw_stats["action_mean"], dtype=np.float32),
        "action_std": np.array(raw_stats["action_std"], dtype=np.float32),
        "n_vlm_tokens": int(raw_stats["n_vlm_tokens"]),
        "stats_path": str(entry.stats_path),
    }
    return model, stats
