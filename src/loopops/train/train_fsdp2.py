"""Phase 2 Distributed Training with PyTorch FSDP2 (`fully_shard`, TorchTitan pattern) + DCP.

Runs identically on:
  - Local Mac M5 Pro multi-rank smoke test (CPU/Gloo):
      uv run torchrun --nproc_per_node=2 -m loopops.train.train_fsdp2 \
          --data data/cached/libero_spatial --epochs 2 --batch-size 8 --d-model 128 --n-heads 4
  - Multi-GPU Cloud Cluster (CUDA/NCCL, e.g., 4x A100/H100 via SkyPilot/Modal):
      torchrun --nproc_per_node=4 -m loopops.train.train_fsdp2 \
          --data data/cached/libero_spatial_full --epochs 20 --batch-size 64
"""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import mlflow
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert
from loopops.train.train_local import TRAIN_LOOP_CHOICES, cosine_lr


def setup_distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        backend = "nccl"
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        backend = "gloo"
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return rank, local_rank, world_size, device


def apply_fsdp2(
    model: LoopedActionExpert, device: torch.device, world_size: int
) -> LoopedActionExpert:
    """Apply PyTorch FSDP2 (`fully_shard` / DTensor) per block, mirroring TorchTitan."""
    mesh = init_device_mesh(device.type, (world_size,))
    mp_policy = None
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        param_dtype = torch.bfloat16 if major >= 8 else torch.float16
        mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)

    kwargs: dict = {"mesh": mesh}
    if mp_policy is not None:
        kwargs["mp_policy"] = mp_policy
    for block in model.prelude:
        fully_shard(block, **kwargs)
    for block in model.core:
        fully_shard(block, **kwargs)
    for block in model.coda:
        fully_shard(block, **kwargs)
    fully_shard(model, **kwargs)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="PyTorch FSDP2 trainer for LoopedActionExpert")
    p.add_argument("--data", type=str, default="data/cached/libero_spatial")
    p.add_argument("--output-dir", type=str, default="checkpoints/fsdp2_run")
    p.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5050")
    p.add_argument("--experiment", type=str, default="loopops-fsdp2-distributed")
    p.add_argument("--run-name", type=str, default="fsdp2-smoke")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1536)
    p.add_argument("--max-loops", type=int, default=8)
    p.add_argument("--bptt-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rank, _, world_size, device = setup_distributed()
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed)

    train_ds = CachedLiberoDataset(args.data, split="train")
    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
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
        max_loops=args.max_loops,
        bptt_steps=args.bptt_steps,
    )

    model = LoopedActionExpert(cfg).to(device)
    total_params = model.count_parameters()
    if world_size > 1:
        model = apply_fsdp2(model, device, world_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = args.epochs * max(1, len(loader))
    warmup_steps = max(1, int(0.1 * total_steps))
    loop_choices = tuple(k for k in TRAIN_LOOP_CHOICES if k <= args.max_loops)

    if rank == 0:
        print(
            f"[FSDP2] world_size={world_size} device={device} params={total_params:,} "
            f"samples={len(train_ds)}"
        )
        if not args.no_mlflow:
            mlflow.set_tracking_uri(args.tracking_uri)
            mlflow.set_experiment(args.experiment)
            mlflow.start_run(run_name=f"{args.run_name}-ws{world_size}")
            mlflow.log_params(
                {**asdict(cfg), "world_size": world_size, "batch_size_per_rank": args.batch_size}
            )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_steps = 0

        for batch in loader:
            # Synchronize K across all ranks so FSDP2 collective graphs match identically!
            k_sample = random.choice(loop_choices)
            lr = cosine_lr(global_step, total_steps, args.lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            vlm = batch["vlm_features"].to(device, dtype=torch.float32)
            state = batch["state"].to(device)
            target = batch["actions"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                vlm,
                state,
                num_loops=k_sample,
                bptt_steps=args.bptt_steps,
                return_all_steps=True,
            )
            loss = F.smooth_l1_loss(out.actions.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_sum += loss.item()
            n_steps += 1
            global_step += 1

        dt = time.perf_counter() - t0
        global_samples = n_steps * args.batch_size * world_size
        throughput = global_samples / max(1e-6, dt)
        avg_loss = loss_sum / max(1, n_steps)

        if world_size > 1:
            t_loss = torch.tensor(avg_loss, device=device)
            dist.all_reduce(t_loss, op=dist.ReduceOp.AVG)
            avg_loss = float(t_loss.item())

        if rank == 0:
            print(
                f"[FSDP2] Ep {epoch}/{args.epochs} | loss={avg_loss:.4f} "
                f"| global_throughput={throughput:.1f} samp/s ({dt:.1f}s)"
            )
            if not args.no_mlflow:
                mlflow.log_metrics(
                    {"fsdp2/train_loss": avg_loss, "fsdp2/global_samples_per_sec": throughput},
                    step=epoch,
                )

    # Save PyTorch Distributed Checkpoint (DCP)
    ckpt_dir = Path(args.output_dir) / "dcp_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dcp.save({"model": model.state_dict()}, checkpoint_id=str(ckpt_dir))
        dist.barrier()
    elif rank == 0:
        torch.save(model.state_dict(), ckpt_dir / "model.pt")

    if rank == 0:
        print(f"[FSDP2] Saved distributed checkpoint to {ckpt_dir}")
        if not args.no_mlflow:
            mlflow.end_run()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
