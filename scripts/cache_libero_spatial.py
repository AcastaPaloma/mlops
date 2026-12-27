"""Cache frozen `allenai/Molmo3-4B` hidden states for LIBERO-Spatial (10 Franka Panda tasks).

Downloads `lerobot/libero_spatial_image`, performs a task-stratified episode split (zero frame
leakage across all 10 tasks), computes train-only normalization stats, packs 16-step action
chunks, extracts `Molmo3-4B` last hidden states on Apple Silicon MPS (or CUDA), and writes
`.safetensors` shards ready for `loopops.train.train_local`.

Example (fast 10-task run, 6 episodes/task, stride=2):
    uv run python scripts/cache_libero_spatial.py --max-episodes-per-task 6 --frame-stride 2

Example (full 432-episode LIBERO-Spatial cache, stride=2):
    uv run python scripts/cache_libero_spatial.py --max-episodes-per-task 0 --frame-stride 2
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

DATASET_ID = "lerobot/libero_spatial_image"
MODEL_ID = "allenai/Molmo3-4B"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_compute_dtype(device: torch.device) -> torch.dtype:
    """Use fp16 on Turing/pre-Ampere CUDA GPUs (sm < 8.0) for native Tensor Cores, else bf16."""
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.bfloat16


def load_task_descriptions(dataset_id: str) -> dict[int, str]:
    tasks_path = hf_hub_download(dataset_id, "meta/tasks.parquet", repo_type="dataset")
    rows = pq.read_table(tasks_path).to_pylist()
    return {int(r["task_index"]): str(r["task"]) for r in rows}


def compress_or_pad_tokens(hidden: torch.Tensor, target_tokens: int) -> torch.Tensor:
    """Resize sequence dim of `hidden` (B, T, D) to exact (B, target_tokens, D).

    Uses adaptive average pooling when T > target_tokens (preserving both camera views
    and the trailing language prompt instead of truncating the instruction) and zero-pads
    on the right when T < target_tokens.
    """
    bsz, seq_len, dim = hidden.shape
    if seq_len == target_tokens:
        return hidden
    if seq_len > target_tokens:
        # Pool along sequence dimension in float32 for MPS compatibility, then restore dtype
        pooled = F.adaptive_avg_pool1d(
            hidden.float().transpose(1, 2), target_tokens
        ).transpose(1, 2)
        return pooled.to(hidden.dtype)
    pad = torch.zeros(bsz, target_tokens - seq_len, dim, device=hidden.device, dtype=hidden.dtype)
    return torch.cat([hidden, pad], dim=1)


def extract_vlm_features_batch(
    model: AutoModelForImageTextToText,
    processor: AutoProcessor,
    overhead_imgs: list,
    wrist_imgs: list,
    prompts: list[str],
    device: torch.device,
    target_tokens: int,
) -> torch.Tensor:
    """Run batched Molmo3-4B forward pass and return `(B, target_tokens, 2560)` bfloat16 on CPU.

    All frames inside a LIBERO episode share the same prompt and 256x256 camera dimensions,
    so they batch cleanly into a single forward pass with zero wasted padding!
    """
    messages_batch = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img1},
                    {"type": "image", "image": img2},
                    {"type": "text", "text": f"Robot task: {prompt}"},
                ],
            }
        ]
        for img1, img2, prompt in zip(overhead_imgs, wrist_imgs, prompts, strict=True)
    ]
    enc = processor.apply_chat_template(
        messages_batch,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        padding=True,
    )
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}

    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]  # (B, N_vlm, 2560)
        h = compress_or_pad_tokens(h, target_tokens)
        return h.to(device="cpu", dtype=torch.bfloat16)


def build_action_chunks(ep_actions: np.ndarray, chunk_size: int) -> np.ndarray:
    """For an episode of shape (L, A), build (L, chunk_size, A) clamped at episode end."""
    length, act_dim = ep_actions.shape
    chunks = np.empty((length, chunk_size, act_dim), dtype=np.float32)
    idx = np.arange(length)[:, None] + np.arange(chunk_size)[None, :]
    idx = np.clip(idx, 0, length - 1)
    chunks[:] = ep_actions[idx]
    return chunks


def flush_shard(
    split_dir: Path,
    shard_idx: int,
    buf_vlm: list[torch.Tensor],
    buf_state: list[np.ndarray],
    buf_act: list[np.ndarray],
    buf_task: list[int],
    buf_ep: list[int],
) -> None:
    if not buf_vlm:
        return
    split_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "vlm_features": torch.cat(buf_vlm, dim=0).contiguous(),
            "state": torch.from_numpy(np.stack(buf_state, axis=0)).to(torch.float32).contiguous(),
            "actions": torch.from_numpy(np.stack(buf_act, axis=0)).to(torch.float32).contiguous(),
            "task_index": torch.tensor(buf_task, dtype=torch.int64),
            "episode_index": torch.tensor(buf_ep, dtype=torch.int64),
        },
        str(split_dir / f"shard_{shard_idx:03d}.safetensors"),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Cache Molmo3-4B features for any LIBERO LeRobot suite")
    p.add_argument("--dataset-id", type=str, default=DATASET_ID)
    p.add_argument("--output-dir", type=str, default="data/cached/libero_spatial")
    p.add_argument(
        "--max-episodes-per-task",
        type=int,
        default=6,
        help="Episodes per task (0 = all 432 episodes across 10 tasks)",
    )
    p.add_argument("--val-episodes-per-task", type=int, default=1)
    p.add_argument("--frame-stride", type=int, default=2, help="Keep every Nth frame per episode")
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--target-vlm-tokens", type=int, default=128)
    p.add_argument("--vlm-batch-size", type=int, default=4, help="Frames per Molmo3 forward pass")
    p.add_argument("--shard-size", type=int, default=512)
    p.add_argument("--resume", action="store_true", help="Skip already-cached episodes")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Cache] Loading task metadata from {args.dataset_id}...")
    task_map = load_task_descriptions(args.dataset_id)
    print(f"[Cache] Found {len(task_map)} tasks.")

    print(f"[Cache] Loading dataset {args.dataset_id}...")
    ds = load_dataset(args.dataset_id, split="train")

    # Read lightweight metadata/numeric columns directly from Arrow (0.2s vs 10m Python lists!)
    meta_tbl = ds.select_columns(["episode_index", "task_index", "observation.state", "action"])
    ep_col = np.asarray(meta_tbl.data.column("episode_index").to_numpy(zero_copy_only=False))
    task_col = np.asarray(meta_tbl.data.column("task_index").to_numpy(zero_copy_only=False))
    state_all = np.stack(
        meta_tbl.data.column("observation.state").to_numpy(zero_copy_only=False)
    ).astype(np.float32)
    action_all = np.stack(
        meta_tbl.data.column("action").to_numpy(zero_copy_only=False)
    ).astype(np.float32)

    ep_to_rows: dict[int, list[int]] = defaultdict(list)
    ep_to_task: dict[int, int] = {}
    for row_idx, (ep_idx, t_idx) in enumerate(zip(ep_col.tolist(), task_col.tolist(), strict=True)):
        ep_to_rows[int(ep_idx)].append(row_idx)
        ep_to_task[int(ep_idx)] = int(t_idx)

    # Group episodes by task for stratified train/val split
    task_to_eps: dict[int, list[int]] = defaultdict(list)
    for ep_idx, t_idx in sorted(ep_to_task.items()):
        task_to_eps[t_idx].append(ep_idx)

    train_eps: list[int] = []
    val_eps: list[int] = []
    for t_idx in sorted(task_to_eps):
        eps = list(task_to_eps[t_idx])
        random.shuffle(eps)
        if args.max_episodes_per_task > 0:
            eps = eps[: args.max_episodes_per_task]
        n_val = min(args.val_episodes_per_task, max(1, len(eps) // 5))
        val_eps.extend(eps[:n_val])
        train_eps.extend(eps[n_val:])

    print(
        f"[Cache] Selected {len(train_eps)} train episodes + {len(val_eps)} val episodes "
        f"across {len(task_to_eps)} tasks (stride={args.frame_stride})."
    )

    # Compute normalization stats on TRAIN episodes only (zero leakage!)
    train_row_idx = np.array([r for ep in train_eps for r in ep_to_rows[ep]], dtype=np.int64)
    train_states = state_all[train_row_idx]
    train_actions = action_all[train_row_idx]
    state_mean = train_states.mean(axis=0)
    state_std = np.maximum(train_states.std(axis=0), 1e-4)
    action_mean = train_actions.mean(axis=0)
    action_std = np.maximum(train_actions.std(axis=0), 1e-4)

    stats = {
        "dataset_id": args.dataset_id,
        "model_id": MODEL_ID,
        "tasks": task_map,
        "train_episodes": sorted(train_eps),
        "val_episodes": sorted(val_eps),
        "frame_stride": args.frame_stride,
        "chunk_size": args.chunk_size,
        "n_vlm_tokens": args.target_vlm_tokens,
        "vlm_dim": 2560,
        "state_mean": state_mean.tolist(),
        "state_std": state_std.tolist(),
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[Cache] Wrote train-only normalization stats to {out_dir / 'stats.json'}")

    # Load Molmo3-4B once on MPS/CUDA
    t0 = time.perf_counter()
    compute_dtype = get_compute_dtype(device)
    print(f"[Cache] Loading {MODEL_ID} in {compute_dtype} on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=compute_dtype, trust_remote_code=True
        )
        .to(device)
        .eval()
    )
    print(f"[Cache] Loaded {MODEL_ID} in {time.perf_counter() - t0:.1f}s")

    for split_name, ep_list in [("train", train_eps), ("val", val_eps)]:
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        done_eps: set[int] = set()
        shard_idx = 0
        if args.resume:
            from safetensors.torch import load_file

            existing = sorted(split_dir.glob("shard_*.safetensors"))
            for p_shard in existing:
                done_eps.update(load_file(str(p_shard))["episode_index"].tolist())
            shard_idx = len(existing)
            if done_eps:
                print(
                    f"[Cache] Resuming {split_name}: skipping {len(done_eps)} cached episodes "
                    f"(starting at shard_{shard_idx:03d})"
                )
        else:
            for old in split_dir.glob("shard_*.safetensors"):
                old.unlink()

        remaining_eps = [ep for ep in ep_list if ep not in done_eps]
        total_frames = sum(len(ep_to_rows[ep][:: args.frame_stride]) for ep in remaining_eps)
        print(
            f"[Cache] Extracting {split_name}: {total_frames} frames "
            f"({len(remaining_eps)} episodes)..."
        )

        buf_vlm: list[torch.Tensor] = []
        buf_state: list[np.ndarray] = []
        buf_act: list[np.ndarray] = []
        buf_task: list[int] = []
        buf_ep: list[int] = []
        count = 0

        pbar = tqdm(total=total_frames, desc=f"Molmo3 [{split_name}]", unit="frame")
        for ep in remaining_eps:
            rows = ep_to_rows[ep]
            t_idx = ep_to_task[ep]
            prompt = task_map[t_idx]

            ep_states_raw = state_all[rows]
            ep_actions_raw = action_all[rows]
            ep_states_norm = (ep_states_raw - state_mean) / state_std
            ep_actions_norm = (ep_actions_raw - action_mean) / action_std
            ep_chunks = build_action_chunks(ep_actions_norm, args.chunk_size)

            frame_indices = list(range(0, len(rows), args.frame_stride))
            for b_start in range(0, len(frame_indices), args.vlm_batch_size):
                batch_local = frame_indices[b_start : b_start + args.vlm_batch_size]
                imgs_main = []
                imgs_wrist = []
                for local_i in batch_local:
                    row_data = ds[rows[local_i]]
                    imgs_main.append(row_data["observation.images.image"])
                    imgs_wrist.append(row_data["observation.images.wrist_image"])

                vlm_feat = extract_vlm_features_batch(
                    model,
                    processor,
                    imgs_main,
                    imgs_wrist,
                    [prompt] * len(batch_local),
                    device,
                    args.target_vlm_tokens,
                )
                buf_vlm.append(vlm_feat)
                for local_i in batch_local:
                    buf_state.append(ep_states_norm[local_i])
                    buf_act.append(ep_chunks[local_i])
                    buf_task.append(t_idx)
                    buf_ep.append(ep)
                count += len(batch_local)
                pbar.update(len(batch_local))

                if count % 200 < len(batch_local) and device.type == "mps":
                    torch.mps.empty_cache()

                if len(buf_state) >= args.shard_size:
                    flush_shard(
                        split_dir, shard_idx, buf_vlm, buf_state, buf_act, buf_task, buf_ep
                    )
                    shard_idx += 1
                    buf_vlm, buf_state, buf_act, buf_task, buf_ep = [], [], [], [], []

        flush_shard(split_dir, shard_idx, buf_vlm, buf_state, buf_act, buf_task, buf_ep)
        pbar.close()
        print(f"[Cache] Finished {split_name}: {count} frames saved to {split_dir}")


if __name__ == "__main__":
    main()
