"""Automated CI/CD/CT Evaluation Gate (Chip Huyen Ch. 5 & Ch. 8).

Compares a candidate continual-learning checkpoint against the current production checkpoint on:
  1. Domain A Retention (catastrophic forgetting budget)
  2. Domain B Adaptation Gain (must beat production on the drifted domain)
  3. Behavioral Noise Invariance (mild sensor perturbation must not blow up predicted actions)
  4. Inference Latency SLA (batch=1 at K=4 must stay beneath robot control budget)

Emits a structured JSON deployment verdict (`PROMOTE_CANARY` vs `REJECT_ROLLBACK`) and can
optionally call the live serving control plane (`POST /config`).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.train.continual import RenormalizedView
from loopops.train.train_local import evaluate_model, get_device, sync_device


@dataclass
class GateThresholds:
    max_forgetting_delta_a: float = 0.05  # Max allowed L1 regression on Domain A
    min_gain_domain_b: float = 0.05  # Min required L1 improvement on Domain B
    max_invariance_delta: float = 0.15  # Max action L1 shift under sigma=0.05 feature noise
    max_latency_ms: float = 50.0  # Real-time 20 Hz robot SLA


def _load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mtype = ckpt["model_type"]
    cfg = ActionExpertConfig(**ckpt["config"])
    m = LoopedActionExpert(cfg) if mtype == "looped" else StaticActionBaseline(cfg)
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval(), mtype


@torch.no_grad()
def measure_invariance_and_latency(
    model: torch.nn.Module,
    model_type: str,
    val_ds: CachedLiberoDataset,
    device: torch.device,
    k: int = 4,
    noise_sigma: float = 0.05,
) -> tuple[float, float]:
    n = min(16, len(val_ds))
    vlm = val_ds.vlm_features[:n].to(device, dtype=torch.float32)
    state = val_ds.state[:n].to(device)
    torch.manual_seed(0)
    vlm_noisy = vlm + torch.randn_like(vlm) * noise_sigma

    out_clean = model(vlm, state, num_loops=k) if model_type == "looped" else model(vlm, state)
    out_noisy = (
        model(vlm_noisy, state, num_loops=k)
        if model_type == "looped"
        else model(vlm_noisy, state)
    )
    inv_delta = float((out_clean.actions - out_noisy.actions).abs().mean().item())

    # Batch=1 latency benchmark (warmup + 10 runs)
    v1, s1 = vlm[:1], state[:1]
    _ = model(v1, s1, num_loops=k) if model_type == "looped" else model(v1, s1)
    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = model(v1, s1, num_loops=k) if model_type == "looped" else model(v1, s1)
    sync_device(device)
    lat_ms = (time.perf_counter() - t0) * 100.0
    return inv_delta, lat_ms


def evaluate_gate(
    prod_ckpt: str | Path,
    cand_ckpt: str | Path,
    domain_a_dir: str | Path,
    domain_b_dir: str | Path,
    thresholds: GateThresholds | None = None,
) -> dict:
    th = thresholds or GateThresholds()
    device = get_device()

    prod_model, prod_type = _load_model(Path(prod_ckpt), device)
    cand_model, cand_type = _load_model(Path(cand_ckpt), device)

    val_a = CachedLiberoDataset(domain_a_dir, split="val")
    val_b_raw = CachedLiberoDataset(domain_b_dir, split="val")
    val_b = RenormalizedView(val_b_raw, val_a.stats)

    loader_a = DataLoader(val_a, batch_size=32, shuffle=False)
    loader_b = DataLoader(val_b, batch_size=32, shuffle=False)
    act_std = torch.tensor(val_a.stats["action_std"], dtype=torch.float32)

    prod_a = evaluate_model(prod_model, loader_a, device, prod_type, act_std, eval_ks=(1, 4))
    prod_b = evaluate_model(prod_model, loader_b, device, prod_type, act_std, eval_ks=(1, 4))
    cand_a = evaluate_model(cand_model, loader_a, device, cand_type, act_std, eval_ks=(1, 4))
    cand_b = evaluate_model(cand_model, loader_b, device, cand_type, act_std, eval_ks=(1, 4))

    forgetting_a = cand_a["val/primary_l1"] - prod_a["val/primary_l1"]
    gain_b = prod_b["val/primary_l1"] - cand_b["val/primary_l1"]
    inv_delta, lat_ms = measure_invariance_and_latency(cand_model, cand_type, val_a, device)

    checks = {
        "retention_domain_a": forgetting_a <= th.max_forgetting_delta_a,
        "adaptation_domain_b": gain_b >= th.min_gain_domain_b,
        "noise_invariance": inv_delta <= th.max_invariance_delta,
        "latency_sla": lat_ms <= th.max_latency_ms,
    }
    passed = all(checks.values())
    return {
        "verdict": "PROMOTE_CANARY" if passed else "REJECT_ROLLBACK",
        "passed": passed,
        "checks": checks,
        "thresholds": asdict(th),
        "metrics": {
            "prod_domain_a_l1": round(prod_a["val/primary_l1"], 4),
            "cand_domain_a_l1": round(cand_a["val/primary_l1"], 4),
            "forgetting_delta_a": round(forgetting_a, 4),
            "prod_domain_b_l1": round(prod_b["val/primary_l1"], 4),
            "cand_domain_b_l1": round(cand_b["val/primary_l1"], 4),
            "adaptation_gain_b": round(gain_b, 4),
            "noise_invariance_l1": round(inv_delta, 4),
            "latency_k4_ms": round(lat_ms, 2),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Automated Eval Gate for Continual Learning")
    p.add_argument("--prod-checkpoint", type=str, required=True)
    p.add_argument("--cand-checkpoint", type=str, required=True)
    p.add_argument("--domain-a", type=str, default="data/cached/libero_spatial_full")
    p.add_argument("--domain-b", type=str, default="data/cached/libero_10_full")
    p.add_argument("--max-forgetting", type=float, default=0.05)
    p.add_argument("--min-gain-b", type=float, default=0.05)
    p.add_argument("--output-json", type=str, default=None)
    args = p.parse_args()

    report = evaluate_gate(
        prod_ckpt=args.prod_checkpoint,
        cand_ckpt=args.cand_checkpoint,
        domain_a_dir=args.domain_a,
        domain_b_dir=args.domain_b,
        thresholds=GateThresholds(
            max_forgetting_delta_a=args.max_forgetting,
            min_gain_domain_b=args.min_gain_b,
        ),
    )
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(txt)


if __name__ == "__main__":
    main()
