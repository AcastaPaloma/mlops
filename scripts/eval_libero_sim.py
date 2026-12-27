"""Closed-loop 10-task LIBERO-Spatial MuJoCo evaluation harness with MLflow 3 logging.

Loads `allenai/Molmo3-4B` once and evaluates a Looped or Static checkpoint across all 10
LIBERO-Spatial tasks (recording per-task success rate, overall success rate, mean loops K-bar,
mean halt probability, latency, and optional MP4 videos).

Example:
    uv run python scripts/eval_libero_sim.py \
        --checkpoint checkpoints/looped_10tasks-v2-glm-ouro/best.pt \
        --episodes-per-task 2 --num-loops 4 --save-videos
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import imageio.v2 as imageio
import mlflow
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from rollout_libero import (
    MODEL_ID,
    compress_or_pad_tokens,
    extract_images,
    extract_state_8d,
    get_device,
    load_policy,
    render_hud_frame,
)
from transformers import AutoModelForImageTextToText, AutoProcessor


def run_episode(
    env: OffScreenRenderEnv,
    init_state: np.ndarray,
    task_language: str,
    vlm: AutoModelForImageTextToText,
    processor: AutoProcessor,
    policy: torch.nn.Module,
    model_type: str,
    device: torch.device,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    n_vlm_tokens: int,
    num_loops: int,
    early_exit_threshold: float | None,
    replan_steps: int,
    max_steps: int,
    label: str,
    record_video: bool = False,
) -> dict:
    obs = env.reset()
    obs = env.set_init_state(init_state)

    dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(dummy_action)

    frames: list[np.ndarray] = []
    action_queue: list[np.ndarray] = []
    loops_trace: list[int] = []
    halt_trace: list[float] = []
    success = False
    last_loops = 1
    last_halt = 1.0

    for step in range(max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)

        if not action_queue:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Image.fromarray(main_rgb)},
                        {"type": "image", "image": Image.fromarray(wrist_rgb)},
                        {"type": "text", "text": f"Robot task: {task_language}"},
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
                        num_loops=num_loops,
                        early_exit_threshold=early_exit_threshold,
                    )
                else:
                    pol_out = policy(vlm_feat, state_t)

            chunk_norm = pol_out.actions.squeeze(0).cpu().numpy()
            chunk_raw = np.clip(chunk_norm * action_std + action_mean, -1.0, 1.0)
            chunk_raw[:, -1] = np.where(chunk_raw[:, -1] >= 0.0, 1.0, -1.0)
            action_queue = [chunk_raw[i] for i in range(min(replan_steps, len(chunk_raw)))]
            last_loops = pol_out.loops_executed
            last_halt = float(pol_out.halt_probs[0, -1].item())
            loops_trace.append(last_loops)
            halt_trace.append(last_halt)

        act = action_queue.pop(0)
        obs, _, _, _ = env.step(act)
        if env.check_success():
            success = True

        if record_video:
            frames.append(
                render_hud_frame(
                    main_rgb,
                    wrist_rgb,
                    label,
                    task_language,
                    step + 1,
                    max_steps,
                    last_loops,
                    last_halt,
                    success,
                )
            )

        if success:
            if record_video and frames:
                frames.extend([frames[-1]] * 12)
            break

    return {
        "success": success,
        "steps": step + 1,
        "mean_loops": float(np.mean(loops_trace)) if loops_trace else 1.0,
        "mean_halt": float(np.mean(halt_trace)) if halt_trace else 1.0,
        "frames": frames,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate policy across all 10 LIBERO-Spatial tasks")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--stats", type=str, default="data/cached/libero_spatial/stats.json")
    p.add_argument("--suite", type=str, default="libero_spatial")
    p.add_argument("--episodes-per-task", type=int, default=2)
    p.add_argument("--num-loops", type=int, default=4)
    p.add_argument("--early-exit-threshold", type=float, default=None)
    p.add_argument("--replan-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--video-dir", type=str, default="videos/eval")
    p.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5050")
    p.add_argument("--experiment", type=str, default="loopops-libero-sim-eval")
    p.add_argument("--run-name", type=str, default=None)
    args = p.parse_args()

    device = get_device()
    stats = json.loads(Path(args.stats).read_text())
    state_mean = np.array(stats["state_mean"], dtype=np.float32)
    state_std = np.array(stats["state_std"], dtype=np.float32)
    action_mean = np.array(stats["action_mean"], dtype=np.float32)
    action_std = np.array(stats["action_std"], dtype=np.float32)
    n_vlm_tokens = int(stats["n_vlm_tokens"])

    ckpt_path = Path(args.checkpoint)
    policy, model_type, _ = load_policy(ckpt_path, device)
    label = f"{model_type.upper()} ({policy.count_parameters() / 1e6:.1f}M)"
    run_name = args.run_name or f"{ckpt_path.parent.name}-K{args.num_loops}"

    print(f"[SimEval] Loading {MODEL_ID} on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vlm = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True
        )
        .to(device)
        .eval()
    )

    suite = benchmark.get_benchmark_dict()[args.suite]()
    results_per_task: dict[int, float] = {}
    all_success: list[float] = []
    all_loops: list[float] = []
    all_halts: list[float] = []
    t_total = time.perf_counter()

    vid_root = Path(args.video_dir) / run_name
    if args.save_videos:
        vid_root.mkdir(parents=True, exist_ok=True)

    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)

        task_wins = 0
        for ep_i in range(args.episodes_per_task):
            env.seed(ep_i)
            res = run_episode(
                env=env,
                init_state=init_states[ep_i % len(init_states)],
                task_language=task.language,
                vlm=vlm,
                processor=processor,
                policy=policy,
                model_type=model_type,
                device=device,
                state_mean=state_mean,
                state_std=state_std,
                action_mean=action_mean,
                action_std=action_std,
                n_vlm_tokens=n_vlm_tokens,
                num_loops=args.num_loops,
                early_exit_threshold=args.early_exit_threshold,
                replan_steps=args.replan_steps,
                max_steps=args.max_steps,
                label=label,
                record_video=(args.save_videos and ep_i == 0),
            )
            task_wins += int(res["success"])
            all_success.append(float(res["success"]))
            all_loops.append(res["mean_loops"])
            all_halts.append(res["mean_halt"])
            if args.save_videos and ep_i == 0 and res["frames"]:
                out_mp4 = vid_root / f"task_{task_id}_ep0_{'ok' if res['success'] else 'fail'}.mp4"
                imageio.mimsave(str(out_mp4), res["frames"], fps=15, codec="libx264")

        env.close()
        rate = task_wins / args.episodes_per_task
        results_per_task[task_id] = rate
        print(f"  Task {task_id} ({rate * 100:5.1f}%): {task.language}")

    overall_sr = float(np.mean(all_success))
    mean_k = float(np.mean(all_loops))
    mean_h = float(np.mean(all_halts))
    wall_s = time.perf_counter() - t_total
    print(
        f"\n[SimEval] {run_name} | Overall Success={overall_sr * 100:.1f}% "
        f"| K-bar={mean_k:.2f} | mean_halt={mean_h:.2f} | wall={wall_s:.1f}s"
    )

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "checkpoint": str(ckpt_path),
                "suite": args.suite,
                "model_type": model_type,
                "num_loops": args.num_loops,
                "early_exit_threshold": str(args.early_exit_threshold),
                "episodes_per_task": args.episodes_per_task,
                "replan_steps": args.replan_steps,
            }
        )
        metrics = {
            "sim/overall_success_rate": overall_sr,
            "sim/mean_loops": mean_k,
            "sim/mean_halt_prob": mean_h,
            **{f"sim_task/task_{tid}_sr": sr for tid, sr in results_per_task.items()},
        }
        mlflow.log_metrics(metrics)


if __name__ == "__main__":
    main()
