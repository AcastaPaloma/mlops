"""Run live closed-loop MuJoCo LIBERO-Spatial rollouts with Molmo3-4B + Looped/Static policy
and record a clean MP4 video with HUD overlay.

Example:
    uv run python scripts/rollout_libero.py \
        --checkpoint checkpoints/looped_10tasks-v1/best.pt \
        --stats data/cached/libero_spatial/stats.json \
        --task-id 0 --num-loops 4 --output videos/looped_task0.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline

MODEL_ID = "allenai/Molmo3-4B"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert robosuite [x, y, z, w] quaternion to 3D axis-angle vector."""
    x, y, z, w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    w = max(-1.0, min(1.0, w))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.acos(w)
    return np.array([x, y, z], dtype=np.float32) * (angle / den)


def extract_state_8d(obs: dict[str, np.ndarray]) -> np.ndarray:
    eef_pos = obs["robot0_eef_pos"].astype(np.float32)
    eef_aa = quat2axisangle(obs["robot0_eef_quat"])
    gripper = obs["robot0_gripper_qpos"].astype(np.float32)
    return np.concatenate([eef_pos, eef_aa, gripper], axis=0)


def extract_images(
    obs: dict[str, np.ndarray], flip_180: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    main = obs["agentview_image"]
    wrist = obs["robot0_eye_in_hand_image"]
    if flip_180:
        main = main[::-1, ::-1].copy()
        wrist = wrist[::-1, ::-1].copy()
    return main, wrist


def compress_or_pad_tokens(hidden: torch.Tensor, target_tokens: int) -> torch.Tensor:
    bsz, seq_len, dim = hidden.shape
    if seq_len == target_tokens:
        return hidden
    if seq_len > target_tokens:
        pooled = F.adaptive_avg_pool1d(
            hidden.float().transpose(1, 2), target_tokens
        ).transpose(1, 2)
        return pooled.to(hidden.dtype)
    pad = torch.zeros(bsz, target_tokens - seq_len, dim, device=hidden.device, dtype=hidden.dtype)
    return torch.cat([hidden, pad], dim=1)


def render_hud_frame(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    label: str,
    task_text: str,
    step: int,
    max_steps: int,
    loops_used: int,
    p_halt: float,
    success: bool,
) -> np.ndarray:
    """Create a 512x308 frame with [Overhead | Wrist] views and clean dark HUD header."""
    side_by_side = np.concatenate([main_rgb, wrist_rgb], axis=1)  # (256, 512, 3)
    banner = np.full((52, 512, 3), 24, dtype=np.uint8)
    status = "SUCCESS!" if success else f"step {step:03d}/{max_steps}"
    status_color = (80, 230, 120) if success else (235, 235, 240)

    cv2.putText(
        banner,
        f"{label} | K={loops_used} | halt={p_halt:.2f} | {status}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        status_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        task_text[:72],
        (8, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (170, 195, 230),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([banner, side_by_side], axis=0)


def load_policy(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, str, ActionExpertConfig]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = ckpt["model_type"]
    cfg = ActionExpertConfig(**ckpt["config"])
    model = LoopedActionExpert(cfg) if model_type == "looped" else StaticActionBaseline(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    return model, model_type, cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Record live MuJoCo LIBERO-Spatial rollout video")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--stats", type=str, default="data/cached/libero_spatial/stats.json")
    p.add_argument("--suite", type=str, default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--episode-idx", type=int, default=0, help="LIBERO init state index (0..49)")
    p.add_argument("--num-loops", type=int, default=4)
    p.add_argument("--early-exit-threshold", type=float, default=None)
    p.add_argument("--replan-steps", type=int, default=8, help="Actions executed per VLM query")
    p.add_argument("--max-steps", type=int, default=160)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--output", type=str, default="videos/rollout.mp4")
    args = p.parse_args()

    device = get_device()
    stats = json.loads(Path(args.stats).read_text())
    state_mean = np.array(stats["state_mean"], dtype=np.float32)
    state_std = np.array(stats["state_std"], dtype=np.float32)
    action_mean = np.array(stats["action_mean"], dtype=np.float32)
    action_std = np.array(stats["action_std"], dtype=np.float32)
    n_vlm_tokens = int(stats["n_vlm_tokens"])

    policy, model_type, cfg = load_policy(Path(args.checkpoint), device)
    label = f"{model_type.upper()} ({policy.count_parameters() / 1e6:.1f}M)"
    print(f"[Rollout] Loaded {label} on {device}")

    print(f"[Rollout] Loading {MODEL_ID} on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vlm = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True
        )
        .to(device)
        .eval()
    )

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    init_states = suite.get_task_init_states(args.task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    print(f"[Rollout] Task {args.task_id}: {task.language}")

    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    env.seed(args.episode_idx)
    obs = env.reset()
    obs = env.set_init_state(init_states[args.episode_idx % len(init_states)])

    # Settle physics for 10 steps (standard LIBERO eval protocol)
    dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(dummy_action)

    frames: list[np.ndarray] = []
    action_queue: list[np.ndarray] = []
    last_loops = 1
    last_halt = 1.0
    success = False
    t_start = time.perf_counter()

    for step in range(args.max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)

        if not action_queue:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Image.fromarray(main_rgb)},
                        {"type": "image", "image": Image.fromarray(wrist_rgb)},
                        {"type": "text", "text": f"Robot task: {task.language}"},
                    ],
                }
            ]
            enc = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}
            state_norm = (extract_state_8d(obs) - state_mean) / state_std
            state_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)

            with torch.inference_mode():
                vlm_out = vlm(**inputs, output_hidden_states=True, use_cache=False)
                vlm_feat = compress_or_pad_tokens(vlm_out.hidden_states[-1], n_vlm_tokens).float()
                if model_type == "looped":
                    pol_out = policy(
                        vlm_feat,
                        state_t,
                        num_loops=args.num_loops,
                        early_exit_threshold=args.early_exit_threshold,
                    )
                else:
                    pol_out = policy(vlm_feat, state_t)

            chunk_norm = pol_out.actions.squeeze(0).cpu().numpy()
            chunk_raw = chunk_norm * action_std + action_mean
            # Clamp gripper to [-1, 1] and OSC deltas to [-1, 1]
            chunk_raw = np.clip(chunk_raw, -1.0, 1.0)
            chunk_raw[:, -1] = np.where(chunk_raw[:, -1] >= 0.0, 1.0, -1.0)
            action_queue = [chunk_raw[i] for i in range(min(args.replan_steps, len(chunk_raw)))]
            last_loops = pol_out.loops_executed
            last_halt = float(pol_out.halt_probs[0, -1].item())

        act = action_queue.pop(0)
        obs, reward, done, info = env.step(act)
        if env.check_success():
            success = True

        frames.append(
            render_hud_frame(
                main_rgb,
                wrist_rgb,
                label,
                task.language,
                step + 1,
                args.max_steps,
                last_loops,
                last_halt,
                success,
            )
        )
        if success:
            # Hold final 15 frames so success is clearly visible in video
            for _ in range(15):
                frames.append(frames[-1])
            break

    env.close()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=args.fps, codec="libx264")
    dt = time.perf_counter() - t_start
    print(
        f"[Rollout] Saved {len(frames)} frames to {out_path} "
        f"| success={success} | steps={step + 1} | wall={dt:.1f}s"
    )


if __name__ == "__main__":
    main()
