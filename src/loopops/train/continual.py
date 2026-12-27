"""Phase 5 Continual Learning Trainer with Experience Replay & Catastrophic Forgetting Matrix.

Adapts a pretrained Domain A checkpoint (e.g., LIBERO-Spatial) to a newly drifted Domain B
(e.g., LIBERO-10) while re-normalizing Domain B into Domain A's unified coordinate space so
a single checkpoint + single stats.json controls BOTH domains in live MuJoCo!

Compare naive fine-tuning (`--replay-ratio 0.0`) vs. experience replay (`--replay-ratio 0.25`)
to measure catastrophic forgetting directly in MLflow 3.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.train.train_local import (
    EVAL_LOOP_GRID,
    TRAIN_LOOP_CHOICES,
    cosine_lr,
    evaluate_model,
    get_amp_dtype,
    get_device,
    set_seed,
    sync_device,
)


def renormalize_into_reference(
    ds: CachedLiberoDataset,
    ref_stats: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map `ds.state` and `ds.actions` from `ds.stats` frame into `ref_stats` (Domain A) frame."""
    src_s_mean = torch.tensor(ds.stats["state_mean"], dtype=torch.float32)
    src_s_std = torch.tensor(ds.stats["state_std"], dtype=torch.float32)
    ref_s_mean = torch.tensor(ref_stats["state_mean"], dtype=torch.float32)
    ref_s_std = torch.tensor(ref_stats["state_std"], dtype=torch.float32)

    raw_state = ds.state * src_s_std + src_s_mean
    state_in_ref = (raw_state - ref_s_mean) / ref_s_std

    src_a_mean = torch.tensor(ds.stats["action_mean"], dtype=torch.float32)
    src_a_std = torch.tensor(ds.stats["action_std"], dtype=torch.float32)
    ref_a_mean = torch.tensor(ref_stats["action_mean"], dtype=torch.float32)
    ref_a_std = torch.tensor(ref_stats["action_std"], dtype=torch.float32)

    raw_actions = ds.actions * src_a_std + src_a_mean
    actions_in_ref = (raw_actions - ref_a_mean) / ref_a_std
    return state_in_ref, actions_in_ref


class RenormalizedView(Dataset):
    """Lightweight view of a CachedLiberoDataset projected into Domain A's stats frame."""

    def __init__(self, base_ds: CachedLiberoDataset, ref_stats: dict) -> None:
        self.vlm_features = base_ds.vlm_features
        self.state, self.actions = renormalize_into_reference(base_ds, ref_stats)
        self.task_index = base_ds.task_index

    def __len__(self) -> int:
        return self.state.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "vlm_features": self.vlm_features[idx],
            "state": self.state[idx],
            "actions": self.actions[idx],
            "task_index": self.task_index[idx],
        }


class ContinualReplayDataset(Dataset):
    """Mixes 100% of Domain B with `replay_ratio` sampled frames from Domain A."""

    def __init__(
        self,
        domain_a: CachedLiberoDataset,
        domain_b: RenormalizedView,
        replay_ratio: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.domain_a = domain_a
        self.domain_b = domain_b
        self.n_b = len(domain_b)
        rng = random.Random(seed)
        if replay_ratio > 0.0:
            raw_n = max(1, int(self.n_b * replay_ratio / (1.0 - replay_ratio)))
            n_replay = min(len(domain_a), raw_n)
            self.replay_indices = rng.sample(range(len(domain_a)), n_replay)
        else:
            self.replay_indices = []

    def __len__(self) -> int:
        return self.n_b + len(self.replay_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < self.n_b:
            return self.domain_b[idx]
        return self.domain_a[self.replay_indices[idx - self.n_b]]


def run_continual(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = get_device()
    amp_dtype = get_amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    model_type = ckpt["model_type"]
    cfg = ActionExpertConfig(**ckpt["config"])
    model: nn.Module = (
        LoopedActionExpert(cfg) if model_type == "looped" else StaticActionBaseline(cfg)
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

    # Load Domain A (reference normalization frame) & Domain B (re-normalized into Domain A frame)
    train_a = CachedLiberoDataset(args.domain_a, split="train")
    val_a = CachedLiberoDataset(args.domain_a, split="val")
    ref_stats = train_a.stats

    train_b_raw = CachedLiberoDataset(args.domain_b, split="train")
    val_b_raw = CachedLiberoDataset(args.domain_b, split="val")
    train_b = RenormalizedView(train_b_raw, ref_stats)
    val_b = RenormalizedView(val_b_raw, ref_stats)

    mixed_ds = ContinualReplayDataset(
        train_a, train_b, replay_ratio=args.replay_ratio, seed=args.seed
    )
    train_loader = DataLoader(mixed_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_a_loader = DataLoader(val_a, batch_size=args.batch_size, shuffle=False)
    val_b_loader = DataLoader(val_b, batch_size=args.batch_size, shuffle=False)

    action_std = torch.tensor(ref_stats["action_std"], dtype=torch.float32)
    eval_ks = tuple(k for k in EVAL_LOOP_GRID if k <= cfg.max_loops)
    loop_choices = tuple(k for k in TRAIN_LOOP_CHOICES if k <= cfg.max_loops)

    # Pre-adaptation baseline metrics on BOTH domains (Epoch 0)
    pre_a = evaluate_model(model, val_a_loader, device, model_type, action_std, eval_ks=eval_ks)
    pre_b = evaluate_model(model, val_b_loader, device, model_type, action_std, eval_ks=eval_ks)
    print(
        f"[CL] Pre-adaptation ({model_type}, replay={args.replay_ratio:.0%}) "
        f"| Domain A L1={pre_a['val/primary_l1']:.4f} | Domain B L1={pre_b['val/primary_l1']:.4f}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    out_dir = Path(args.output_dir) / f"cl_{model_type}_{args.run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    best_score = float("inf")
    best_snapshot: dict = {}
    global_step = 0

    with mlflow.start_run(run_name=f"cl-{model_type}-{args.run_name}"):
        mlflow.log_params(
            {
                **asdict(cfg),
                "model_type": model_type,
                "init_checkpoint": str(args.init_checkpoint),
                "domain_a": str(args.domain_a),
                "domain_b": str(args.domain_b),
                "replay_ratio": args.replay_ratio,
                "train_b_samples": len(train_b),
                "replay_a_samples": len(mixed_ds.replay_indices),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
            }
        )
        mlflow.log_metrics(
            {
                "cl/domain_A_l1": pre_a["val/primary_l1"],
                "cl/domain_B_l1": pre_b["val/primary_l1"],
                "cl/forgetting_delta_A": 0.0,
                "cl/adaptation_gain_B": 0.0,
            },
            step=0,
        )

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.perf_counter()
            ep_loss = 0.0
            ep_n = 0

            for batch in train_loader:
                lr = cosine_lr(global_step, total_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                vlm = batch["vlm_features"].to(device, dtype=torch.float32)
                state = batch["state"].to(device)
                target = batch["actions"].to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type in {"mps", "cuda"}),
                ):
                    if model_type == "looped":
                        k_sample = random.choice(loop_choices)
                        out = model(
                            vlm,
                            state,
                            num_loops=k_sample,
                            bptt_steps=cfg.bptt_steps,
                            return_all_steps=True,
                        )
                    else:
                        out = model(vlm, state)

                if model_type == "looped" and out.step_actions:
                    n_steps = len(out.step_actions)
                    ws = [float(i + 1) for i in range(n_steps)]
                    w_sum = sum(ws)
                    loss_act = sum(
                        (w / w_sum) * F.smooth_l1_loss(sa.float(), target)
                        for w, sa in zip(ws, out.step_actions, strict=True)
                    )
                    h_slice = out.halt_probs[:, -n_steps:].float().clamp(1e-5, 1.0 - 1e-5)
                    h_losses = []
                    for i_s, sa in enumerate(out.step_actions):
                        err = (sa.float() - target).abs().mean(dim=(1, 2)).detach()
                        h_losses.append(
                            F.binary_cross_entropy(h_slice[:, i_s], torch.exp(-2.0 * err))
                        )
                    loss = loss_act + 0.1 * (sum(h_losses) / n_steps)
                else:
                    loss_act = F.smooth_l1_loss(out.actions.float(), target)
                    loss = loss_act

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                ep_loss += loss_act.item() * state.shape[0]
                ep_n += state.shape[0]
                global_step += 1

            sync_device(device)
            ep_s = time.perf_counter() - t0
            m_a = evaluate_model(
                model, val_a_loader, device, model_type, action_std, eval_ks=eval_ks
            )
            m_b = evaluate_model(
                model, val_b_loader, device, model_type, action_std, eval_ks=eval_ks
            )

            l1_a = m_a["val/primary_l1"]
            l1_b = m_b["val/primary_l1"]
            forgetting = l1_a - pre_a["val/primary_l1"]
            gain_b = pre_b["val/primary_l1"] - l1_b
            combined = 0.5 * (l1_a + l1_b)

            mlflow.log_metrics(
                {
                    "cl/train_loss_act": ep_loss / max(1, ep_n),
                    "cl/domain_A_l1": l1_a,
                    "cl/domain_B_l1": l1_b,
                    "cl/forgetting_delta_A": forgetting,
                    "cl/adaptation_gain_B": gain_b,
                    "cl/combined_mean_l1": combined,
                },
                step=epoch,
            )
            avg_ep_loss = ep_loss / max(1, ep_n)
            print(
                f"CL Ep {epoch:02d}/{args.epochs} ({ep_s:.1f}s) | loss={avg_ep_loss:.4f} "
                f"| DomA={l1_a:.4f} (forget={forgetting:+.4f}) "
                f"| DomB={l1_b:.4f} (gain={gain_b:+.4f})"
            )

            # Save best checkpoint (by combined score if replay > 0, else Domain B)
            score = combined if args.replay_ratio > 0 else l1_b
            if score < best_score:
                best_score = score
                best_snapshot = {
                    "epoch": epoch,
                    "pre_domain_A_l1": pre_a["val/primary_l1"],
                    "pre_domain_B_l1": pre_b["val/primary_l1"],
                    "post_domain_A_l1": l1_a,
                    "post_domain_B_l1": l1_b,
                    "forgetting_delta_A": forgetting,
                    "adaptation_gain_B": gain_b,
                    "combined_mean_l1": combined,
                }
                torch.save(
                    {
                        "model_type": model_type,
                        "config": asdict(cfg),
                        "state_dict": model.state_dict(),
                        "cl_metrics": best_snapshot,
                        "epoch": epoch,
                    },
                    out_dir / "best.pt",
                )

        matrix_path = out_dir / "forgetting_matrix.json"
        matrix_path.write_text(json.dumps(best_snapshot, indent=2))
        mlflow.log_artifact(str(out_dir / "best.pt"), artifact_path="checkpoints")
        mlflow.log_artifact(str(matrix_path), artifact_path="eval")
        mlflow.log_artifact(str(Path(args.domain_a) / "stats.json"), artifact_path="data")

    return best_snapshot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continual Learning with Experience Replay")
    p.add_argument("--init-checkpoint", type=str, required=True)
    p.add_argument("--domain-a", type=str, default="data/cached/libero_spatial_full")
    p.add_argument("--domain-b", type=str, default="data/cached/libero_10_full")
    p.add_argument("--replay-ratio", type=float, default=0.25)
    p.add_argument("--run-name", type=str, default="replay25")
    p.add_argument("--experiment", type=str, default="loopops-continual-learning")
    p.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5050")
    p.add_argument("--output-dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    _ = math  # keep math imported cleanly if needed
    run_continual(parse_args())
