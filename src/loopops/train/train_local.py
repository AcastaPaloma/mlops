"""Local M5 Pro MPS training loop for Track B1 (LoopedActionExpert vs StaticActionBaseline).

Logs full training metrics, multi-K validation curves, per-task LIBERO-Spatial slices,
checkpoints, and normalization stats to local MLflow 3 (`http://127.0.0.1:5050`).

Example:
    uv run python -m loopops.train.train_local --model looped --data data/cached/libero_spatial
    uv run python -m loopops.train.train_local --model static --data data/cached/libero_spatial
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
from torch.utils.data import DataLoader

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline

TRAIN_LOOP_CHOICES = (1, 2, 3, 4, 6, 8, 12)
EVAL_LOOP_GRID = (1, 2, 4, 8, 12)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def get_amp_dtype(device: torch.device) -> torch.dtype:
    """Use fp16 on pre-Ampere CUDA (e.g., Turing RTX 6000 sm_75) for Tensor Cores, else bf16."""
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.bfloat16


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    model_type: str,
    action_std: torch.Tensor,
    eval_ks: tuple[int, ...] = EVAL_LOOP_GRID,
) -> dict[str, float]:
    """Evaluate overall L1, raw (unnormalized) L1, per-task slice L1, and latency."""
    model.eval()
    ks = eval_ks if model_type == "looped" else (1,)
    metrics: dict[str, float] = {}
    action_std_dev = action_std.to(device).view(1, 1, -1)

    amp_dtype = get_amp_dtype(device)
    for k in ks:
        total_l1 = 0.0
        total_raw_l1 = 0.0
        total_halt = 0.0
        total_n = 0
        task_err_sum: dict[int, float] = {}
        task_count: dict[int, int] = {}

        sync_device(device)
        t0 = time.perf_counter()

        for batch in val_loader:
            vlm = batch["vlm_features"].to(device, dtype=torch.float32)
            state = batch["state"].to(device)
            target = batch["actions"].to(device)
            tasks = batch["task_index"].tolist()

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type in {"mps", "cuda"}),
            ):
                if model_type == "looped":
                    out = model(vlm, state, num_loops=k)
                else:
                    out = model(vlm, state)

            pred = out.actions.float()
            per_sample_l1 = (pred - target).abs().mean(dim=(1, 2))
            per_sample_raw = ((pred - target).abs() * action_std_dev).mean(dim=(1, 2))

            bsz = state.shape[0]
            total_l1 += per_sample_l1.sum().item()
            total_raw_l1 += per_sample_raw.sum().item()
            total_halt += out.halt_probs[:, -1].float().sum().item()
            total_n += bsz

            for t_idx, err_val in zip(tasks, per_sample_l1.tolist(), strict=True):
                task_err_sum[t_idx] = task_err_sum.get(t_idx, 0.0) + err_val
                task_count[t_idx] = task_count.get(t_idx, 0) + 1

        sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_sample = elapsed_ms / max(1, total_n)

        suffix = f"K{k}"
        metrics[f"val/l1_{suffix}"] = total_l1 / max(1, total_n)
        metrics[f"val/raw_l1_{suffix}"] = total_raw_l1 / max(1, total_n)
        metrics[f"val/halt_prob_{suffix}"] = total_halt / max(1, total_n)
        metrics[f"val/ms_per_sample_{suffix}"] = ms_per_sample

        # Record per-task slice L1 for default K=4 (looped) or K=1 (static)
        if (model_type == "looped" and k == 4) or (model_type == "static" and k == 1):
            for t_idx in sorted(task_err_sum):
                metrics[f"val_slice/task_{t_idx}_l1"] = task_err_sum[t_idx] / task_count[t_idx]

    # Convenience unified primary metric for side-by-side comparison
    primary_k = 4 if (model_type == "looped" and 4 in ks) else ks[-1]
    metrics["val/primary_l1"] = metrics[f"val/l1_K{primary_k}"]
    if model_type == "looped":
        best_k = min(ks, key=lambda k: metrics[f"val/l1_K{k}"])
        metrics["val/best_K_l1"] = metrics[f"val/l1_K{best_k}"]
        metrics["val/best_K"] = float(best_k)
        metrics["val/depth_gain_K1_to_Kmax"] = metrics[f"val/l1_K{ks[0]}"] - metrics[
            f"val/l1_K{ks[-1]}"
        ]
    else:
        metrics["val/best_K_l1"] = metrics["val/l1_K1"]
        metrics["val/best_K"] = 1.0

    model.train()
    return metrics


def train(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device = get_device()
    print(f"[LoopOps] Training {args.model} on device={device} | data={args.data}")

    train_ds = CachedLiberoDataset(args.data, split="train")
    val_ds = CachedLiberoDataset(args.data, split="val")
    print(
        f"[LoopOps] Train samples={len(train_ds)} | Val samples={len(val_ds)} | "
        f"N_vlm={train_ds.n_vlm_tokens} | vlm_dim={train_ds.vlm_dim}"
    )

    cfg = ActionExpertConfig(
        vlm_dim=train_ds.vlm_dim,
        max_vlm_tokens=max(512, train_ds.n_vlm_tokens),
        state_dim=train_ds.state_dim,
        action_dim=train_ds.action_dim,
        chunk_size=train_ds.chunk_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_prelude_layers=args.n_prelude,
        n_core_layers=args.n_core,
        n_coda_layers=args.n_coda,
        default_loops=4,
        max_loops=args.max_loops,
        bptt_steps=args.bptt_steps,
        dropout=args.dropout,
    )

    model: nn.Module = (
        LoopedActionExpert(cfg) if args.model == "looped" else StaticActionBaseline(cfg)
    ).to(device)
    param_count = model.count_parameters()
    print(f"[LoopOps] Model={args.model} | Params={param_count:,} ({param_count / 1e6:.2f}M)")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    amp_dtype = get_amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))
    action_std = torch.tensor(train_ds.stats["action_std"], dtype=torch.float32)

    out_dir = Path(args.output_dir) / f"{args.model}_{args.run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    loop_choices = tuple(k for k in TRAIN_LOOP_CHOICES if k <= args.max_loops)
    eval_ks = tuple(k for k in EVAL_LOOP_GRID if k <= args.max_loops)

    best_val_l1 = float("inf")
    final_metrics: dict[str, float] = {}
    global_step = 0

    with mlflow.start_run(run_name=f"{args.model}-{args.run_name}"):
        mlflow.log_params(
            {
                **asdict(cfg),
                "model_type": args.model,
                "dataset": str(args.data),
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "device": device.type,
                "param_count": param_count,
            }
        )

        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_act_loss = 0.0
            ep_halt_loss = 0.0
            ep_samples = 0
            t_ep = time.perf_counter()

            for batch in train_loader:
                lr = cosine_lr(global_step, total_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                vlm = batch["vlm_features"].to(device, dtype=torch.float32)
                state = batch["state"].to(device)
                target = batch["actions"].to(device)

                optimizer.zero_grad(set_to_none=True)
                use_ds = not args.no_deep_supervision
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type in {"mps", "cuda"}),
                ):
                    if args.model == "looped":
                        k_sample = random.choice(loop_choices)
                        out = model(
                            vlm,
                            state,
                            num_loops=k_sample,
                            bptt_steps=args.bptt_steps,
                            return_all_steps=use_ds,
                        )
                    else:
                        out = model(vlm, state)

                # Compute losses in fp32 outside autocast (CUDA forbids BCE inside autocast)
                if args.model == "looped":
                    if use_ds and out.step_actions:
                        n_steps = len(out.step_actions)
                        weights = [float(i + 1) for i in range(n_steps)]
                        w_sum = sum(weights)
                        loss_act = sum(
                            (w / w_sum) * F.smooth_l1_loss(step_a.float(), target)
                            for w, step_a in zip(weights, out.step_actions, strict=True)
                        )
                        halt_slice = (
                            out.halt_probs[:, -n_steps:].float().clamp(1e-5, 1.0 - 1e-5)
                        )
                        halt_losses = []
                        for idx, step_a in enumerate(out.step_actions):
                            err = (step_a.float() - target).abs().mean(dim=(1, 2)).detach()
                            target_h = torch.exp(-2.0 * err)
                            halt_losses.append(
                                F.binary_cross_entropy(halt_slice[:, idx], target_h)
                            )
                        loss_halt = sum(halt_losses) / n_steps
                    else:
                        loss_act = F.smooth_l1_loss(out.actions.float(), target)
                        err = (out.actions.float() - target).abs().mean(dim=(1, 2)).detach()
                        target_halt = torch.exp(-2.0 * err)
                        p_halt = out.halt_probs[:, -1].float().clamp(1e-5, 1.0 - 1e-5)
                        loss_halt = F.binary_cross_entropy(p_halt, target_halt)
                    loss = loss_act + args.halt_loss_weight * loss_halt
                else:
                    loss_act = F.smooth_l1_loss(out.actions.float(), target)
                    loss_halt = torch.zeros((), device=device)
                    loss = loss_act

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                    optimizer.step()

                bsz = state.shape[0]
                ep_act_loss += loss_act.item() * bsz
                ep_halt_loss += loss_halt.item() * bsz
                ep_samples += bsz
                global_step += 1

                if global_step % args.log_every == 0:
                    mlflow.log_metrics(
                        {
                            "train/loss_act": loss_act.item(),
                            "train/loss_halt": loss_halt.item(),
                            "train/lr": lr,
                            "train/grad_norm": grad_norm,
                        },
                        step=global_step,
                    )

            sync_device(device)
            ep_sec = time.perf_counter() - t_ep
            samples_per_sec = ep_samples / max(1e-6, ep_sec)

            val_metrics = evaluate_model(
                model, val_loader, device, args.model, action_std, eval_ks=eval_ks
            )
            val_metrics["train/epoch_loss_act"] = ep_act_loss / max(1, ep_samples)
            val_metrics["train/epoch_loss_halt"] = ep_halt_loss / max(1, ep_samples)
            val_metrics["train/samples_per_sec"] = samples_per_sec
            mlflow.log_metrics(val_metrics, step=epoch)
            final_metrics = val_metrics

            primary_l1 = val_metrics["val/primary_l1"]
            if primary_l1 < best_val_l1:
                best_val_l1 = primary_l1
                ckpt_path = out_dir / "best.pt"
                torch.save(
                    {
                        "model_type": args.model,
                        "config": asdict(cfg),
                        "state_dict": model.state_dict(),
                        "val_metrics": val_metrics,
                        "epoch": epoch,
                    },
                    ckpt_path,
                )

            ep_hdr = f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s, {samples_per_sec:.0f} s/s)"
            if args.model == "looped":
                k_str = " ".join(f"K{k}={val_metrics[f'val/l1_K{k}']:.4f}" for k in eval_ks)
                print(
                    f"{ep_hdr} | train_act={val_metrics['train/epoch_loss_act']:.4f} | val {k_str}"
                )
            else:
                print(
                    f"{ep_hdr} | train_act={val_metrics['train/epoch_loss_act']:.4f} "
                    f"| val K1={val_metrics['val/l1_K1']:.4f}"
                )

        # Log best checkpoint, stats, and summary JSON to MLflow 3
        summary = {
            "model_type": args.model,
            "param_count": param_count,
            "best_val_l1": best_val_l1,
            "final_metrics": final_metrics,
        }
        summary_path = out_dir / "eval_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        mlflow.log_metric("val/best_primary_l1", best_val_l1)
        mlflow.log_artifact(str(out_dir / "best.pt"), artifact_path="checkpoints")
        mlflow.log_artifact(str(summary_path), artifact_path="eval")
        mlflow.log_artifact(str(Path(args.data) / "stats.json"), artifact_path="data")

    return final_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Track B1 Looped vs Static Action Expert")
    p.add_argument("--model", choices=["looped", "static"], required=True)
    p.add_argument("--data", type=str, default="data/cached/libero_spatial")
    p.add_argument("--run-name", type=str, default="libero-spatial")
    p.add_argument("--experiment", type=str, default="loopops-libero-spatial")
    p.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5050")
    p.add_argument("--output-dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--halt-loss-weight", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1536)
    p.add_argument("--n-prelude", type=int, default=2)
    p.add_argument("--n-core", type=int, default=4)
    p.add_argument("--n-coda", type=int, default=2)
    p.add_argument("--max-loops", type=int, default=12)
    p.add_argument("--bptt-steps", type=int, default=4)
    p.add_argument("--no-deep-supervision", action="store_true")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
