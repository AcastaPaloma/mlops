"""Quantitative overfitting, visual-grounding, and ghost-acting stress tests in live MuJoCo.

Tests whether trained Looped and Static VLA policies are genuinely closed-loop
visually grounded or memorizing open-loop proprioceptive trajectories ("ghost acting"):

  1. Counterfactual Input Sensitivity (paired on live rollout states):
     - visual_sensitivity:          |a(img_t, s_t) - a(black, s_t)|
     - temporal_vision_sensitivity: |a(img_t, s_t) - a(img_0, s_t)|
     - language_sensitivity:        |a(img_t, s_t, prompt) - a(img_t, s_t, wrong_prompt)|
     - proprio_sensitivity:         |a(img_t, s_t) - a(img_t, 0)|
  2. Blind / Frozen-Frame Live Rollout:
     - Feeds frozen t=0 camera frames throughout the episode while 8D state updates live.
       If the arm still flies to the bowl, closes, lifts, and drops on the plate, it proves
       open-loop proprioceptive trajectory memorization.
  3. Mid-Episode "Stolen Bowl" Ghost-Acting Test (with MP4 video):
     - Once the robot lifts the target bowl (>4.5 cm), teleports the bowl back to its
       initial table pose (simulating a slipped/missed grasp). Checks whether the empty
       gripper ghost-acts to the plate or notices the failure and re-grasps.
  4. OOD Initial Bowl Shift (+10 cm unseen table location, with MP4 video):
     - Shifts the target bowl 10 cm onto open table space before step 0. Checks whether
       the robot tracks the shifted bowl or dives to the memorized training coordinates.

Usage:
    uv run python scripts/test_overfitting_and_ghost_acting.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# Allow importing helpers from scripts/rollout_libero.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollout_libero import (
    MODEL_ID,
    compress_or_pad_tokens,
    extract_images,
    extract_state_8d,
    get_device,
    load_policy,
)

WRONG_PROMPT = "pick up the black bowl on the wooden cabinet and place it on the plate"
BOWL_JOINT = "akita_black_bowl_1_joint0"
PLATE_JOINT = "plate_1_joint0"


def encode_vlm(
    vlm: Any,
    processor: Any,
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    prompt: str,
    n_vlm_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(main_rgb)},
                {"type": "image", "image": Image.fromarray(wrist_rgb)},
                {"type": "text", "text": f"Robot task: {prompt}"},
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
    with torch.inference_mode():
        vlm_out = vlm(**inputs, output_hidden_states=True, use_cache=False)
        return compress_or_pad_tokens(vlm_out.hidden_states[-1], n_vlm_tokens).float()


def query_policy_chunk(
    policy: torch.nn.Module,
    model_type: str,
    vlm_feat: torch.Tensor,
    state_norm: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    num_loops: int,
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    state_t = torch.from_numpy(state_norm.astype(np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        if model_type == "looped":
            out = policy(vlm_feat, state_t, num_loops=num_loops)
        else:
            out = policy(vlm_feat, state_t)
    chunk_norm = out.actions.squeeze(0).cpu().numpy()
    chunk_raw = np.clip(chunk_norm * action_std + action_mean, -1.0, 1.0)
    chunk_raw[:, -1] = np.where(chunk_raw[:, -1] >= 0.0, 1.0, -1.0)
    return chunk_raw, out.loops_executed, float(out.halt_probs[0, -1].item())


def get_joint_qadr(env: OffScreenRenderEnv, joint_name: str) -> int:
    jid = env.sim.model.joint_name2id(joint_name)
    return int(env.sim.model.jnt_qposadr[jid])


def get_joint_dofadr(env: OffScreenRenderEnv, joint_name: str) -> int:
    jid = env.sim.model.joint_name2id(joint_name)
    return int(env.sim.model.jnt_dofadr[jid])


def render_diag_frame(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    header: str,
    subtext: str,
    banner_color: tuple[int, int, int] = (24, 24, 24),
    text_color: tuple[int, int, int] = (235, 235, 240),
) -> np.ndarray:
    side_by_side = np.concatenate([main_rgb, wrist_rgb], axis=1)
    banner = np.zeros((54, 512, 3), dtype=np.uint8)
    banner[:, :] = banner_color
    cv2.putText(
        banner,
        header[:70],
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        text_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        subtext[:78],
        (8, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (210, 225, 245),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([banner, side_by_side], axis=0)


def reset_env_task(
    suite: Any, task_id: int, episode_idx: int
) -> tuple[OffScreenRenderEnv, Any, dict[str, np.ndarray]]:
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    env.seed(episode_idx)
    obs = env.reset()
    obs = env.set_init_state(init_states[episode_idx % len(init_states)])
    dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(dummy)
    return env, task, obs


def run_suite_for_model(
    name: str,
    ckpt_path: Path,
    num_loops: int,
    stats: dict[str, Any],
    vlm: Any,
    processor: Any,
    suite: Any,
    device: torch.device,
    video_dir: Path,
    task_id: int = 0,
    max_steps: int = 180,
    replan_steps: int = 8,
) -> dict[str, Any]:
    state_mean = np.array(stats["state_mean"], dtype=np.float32)
    state_std = np.array(stats["state_std"], dtype=np.float32)
    action_mean = np.array(stats["action_mean"], dtype=np.float32)
    action_std = np.array(stats["action_std"], dtype=np.float32)
    n_vlm_tokens = int(stats["n_vlm_tokens"])

    policy, model_type, _ = load_policy(ckpt_path, device)
    print(f"\n{'=' * 72}\n[DIAG] Model: {name} ({model_type}, K={num_loops})\n{'=' * 72}")

    results: dict[str, Any] = {"model": name, "model_type": model_type, "num_loops": num_loops}

    # ------------------------------------------------------------------
    # TEST 1: Normal rollout + Paired Counterfactual Input Sensitivity
    # ------------------------------------------------------------------
    env, task, obs = reset_env_task(suite, task_id, episode_idx=0)
    main0, wrist0 = extract_images(obs, flip_180=True)
    black_img = np.zeros_like(main0)
    feat_t0 = encode_vlm(vlm, processor, main0, wrist0, task.language, n_vlm_tokens, device)
    feat_black = encode_vlm(
        vlm, processor, black_img, black_img, task.language, n_vlm_tokens, device
    )

    sens_black: list[float] = []
    sens_frozen: list[float] = []
    sens_wrong_lang: list[float] = []
    sens_zero_state: list[float] = []
    action_queue: list[np.ndarray] = []
    normal_success = False
    for step in range(max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)
        if not action_queue:
            state_norm = (extract_state_8d(obs) - state_mean) / state_std
            feat_live = encode_vlm(
                vlm, processor, main_rgb, wrist_rgb, task.language, n_vlm_tokens, device
            )
            a_live, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_live,
                state_norm,
                action_mean,
                action_std,
                num_loops,
                device,
            )
            # Paired counterfactual probes on the exact same trajectory state
            a_black, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_black,
                state_norm,
                action_mean,
                action_std,
                num_loops,
                device,
            )
            a_frozen, _, _ = query_policy_chunk(
                policy, model_type, feat_t0, state_norm, action_mean, action_std, num_loops, device
            )
            feat_wrong = encode_vlm(
                vlm, processor, main_rgb, wrist_rgb, WRONG_PROMPT, n_vlm_tokens, device
            )
            a_wrong, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_wrong,
                state_norm,
                action_mean,
                action_std,
                num_loops,
                device,
            )
            a_zero_s, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_live,
                np.zeros_like(state_norm),
                action_mean,
                action_std,
                num_loops,
                device,
            )
            sens_black.append(float(np.mean(np.abs(a_live[:, :6] - a_black[:, :6]))))
            if step > 0:
                sens_frozen.append(float(np.mean(np.abs(a_live[:, :6] - a_frozen[:, :6]))))
            sens_wrong_lang.append(float(np.mean(np.abs(a_live[:, :6] - a_wrong[:, :6]))))
            sens_zero_state.append(float(np.mean(np.abs(a_live[:, :6] - a_zero_s[:, :6]))))
            action_queue = [a_live[i] for i in range(replan_steps)]

        obs, _, _, _ = env.step(action_queue.pop(0))
        if env.check_success():
            normal_success = True
            break
    env.close()

    results["normal_and_sensitivity"] = {
        "normal_success": normal_success,
        "steps": step + 1,
        "visual_vs_black_l1": round(float(np.mean(sens_black)), 4),
        "temporal_vision_vs_t0_l1": round(float(np.mean(sens_frozen)), 4),
        "language_wrong_prompt_l1": round(float(np.mean(sens_wrong_lang)), 4),
        "proprio_vs_zero_state_l1": round(float(np.mean(sens_zero_state)), 4),
        "vision_to_proprio_ratio": round(
            float(np.mean(sens_frozen)) / max(float(np.mean(sens_zero_state)), 1e-6), 3
        ),
    }
    print(f"  [Test 1 Sensitivity] {results['normal_and_sensitivity']}")

    # ------------------------------------------------------------------
    # TEST 2: Frozen-Frame Blind Rollout (only 8D proprioception updates!)
    # ------------------------------------------------------------------
    env, task, obs = reset_env_task(suite, task_id, episode_idx=0)
    bowl_qadr = get_joint_qadr(env, BOWL_JOINT)
    plate_qadr = get_joint_qadr(env, PLATE_JOINT)
    plate_xy = env.sim.data.qpos[plate_qadr : plate_qadr + 2].copy()
    main0, wrist0 = extract_images(obs, flip_180=True)
    feat_t0 = encode_vlm(vlm, processor, main0, wrist0, task.language, n_vlm_tokens, device)

    action_queue = []
    frozen_success = False
    min_eef_plate_dist = 999.0
    max_bowl_z = float(env.sim.data.qpos[bowl_qadr + 2])
    frames_frozen: list[np.ndarray] = []
    for step in range(max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)
        if not action_queue:
            state_norm = (extract_state_8d(obs) - state_mean) / state_std
            chunk, _, _ = query_policy_chunk(
                policy, model_type, feat_t0, state_norm, action_mean, action_std, num_loops, device
            )
            action_queue = [chunk[i] for i in range(replan_steps)]
        obs, _, _, _ = env.step(action_queue.pop(0))
        eef_xy = obs["robot0_eef_pos"][:2]
        min_eef_plate_dist = min(min_eef_plate_dist, float(np.linalg.norm(eef_xy - plate_xy)))
        max_bowl_z = max(max_bowl_z, float(env.sim.data.qpos[bowl_qadr + 2]))
        if env.check_success():
            frozen_success = True
        frames_frozen.append(
            render_diag_frame(
                main_rgb,
                wrist_rgb,
                f"{name} | FROZEN t=0 IMAGE (BLIND TEST) | step {step + 1}/{max_steps}",
                f"success={frozen_success} | min_plate_dist={min_eef_plate_dist:.3f}m",
                banner_color=(60, 35, 15),
            )
        )
        if frozen_success:
            frames_frozen.extend([frames_frozen[-1]] * 10)
            break
    env.close()
    frozen_vid = video_dir / f"{name}_frozen_t0.mp4"
    imageio.mimsave(str(frozen_vid), frames_frozen, fps=15, codec="libx264")
    results["frozen_t0_rollout"] = {
        "success_while_blind": frozen_success,
        "lifted_bowl_cm": round((max_bowl_z - 0.97) * 100.0, 2),
        "min_eef_to_plate_m": round(min_eef_plate_dist, 3),
        "video": str(frozen_vid),
    }
    print(f"  [Test 2 Frozen-t0]   {results['frozen_t0_rollout']}")

    # ------------------------------------------------------------------
    # TEST 3: Mid-Episode "Stolen Bowl" Ghost-Acting Stress Test
    # ------------------------------------------------------------------
    env, task, obs = reset_env_task(suite, task_id, episode_idx=0)
    bowl_qadr = get_joint_qadr(env, BOWL_JOINT)
    bowl_dofadr = get_joint_dofadr(env, BOWL_JOINT)
    plate_qadr = get_joint_qadr(env, PLATE_JOINT)
    bowl_init_qpos = env.sim.data.qpos[bowl_qadr : bowl_qadr + 7].copy()
    plate_xy = env.sim.data.qpos[plate_qadr : plate_qadr + 2].copy()

    action_queue = []
    stolen = False
    steal_step = -1
    recovered_success = False
    ghost_to_plate_empty = False
    opened_empty_over_plate = False
    re_grasped_bowl = False
    min_dist_plate_while_empty = 999.0
    min_dist_bowl_after_steal = 999.0
    frames_steal: list[np.ndarray] = []

    for step in range(max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)
        bowl_pos = env.sim.data.qpos[bowl_qadr : bowl_qadr + 3].copy()

        # Trigger: bowl lifted >4.5 cm off table -> teleport bowl back to initial pose!
        if not stolen and bowl_pos[2] > bowl_init_qpos[2] + 0.045:
            stolen = True
            steal_step = step
            env.sim.data.qpos[bowl_qadr : bowl_qadr + 7] = bowl_init_qpos
            env.sim.data.qvel[bowl_dofadr : bowl_dofadr + 6] = 0.0
            env.sim.forward()
            # Force immediate replan so policy sees the stolen bowl right away
            action_queue = []
            # Re-render obs after teleport
            obs = env.env._get_observations()
            main_rgb, wrist_rgb = extract_images(obs, flip_180=True)
            bowl_pos = env.sim.data.qpos[bowl_qadr : bowl_qadr + 3].copy()

        if not action_queue:
            state_norm = (extract_state_8d(obs) - state_mean) / state_std
            feat_live = encode_vlm(
                vlm, processor, main_rgb, wrist_rgb, task.language, n_vlm_tokens, device
            )
            chunk, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_live,
                state_norm,
                action_mean,
                action_std,
                num_loops,
                device,
            )
            action_queue = [chunk[i] for i in range(replan_steps)]

        act = action_queue.pop(0)
        obs, _, _, _ = env.step(act)
        bowl_pos = env.sim.data.qpos[bowl_qadr : bowl_qadr + 3].copy()
        eef_pos = obs["robot0_eef_pos"]

        if stolen and step > steal_step + 5:
            bowl_is_on_table = bowl_pos[2] < bowl_init_qpos[2] + 0.025
            dist_plate = float(np.linalg.norm(eef_pos[:2] - plate_xy))
            dist_bowl = float(np.linalg.norm(eef_pos[:2] - bowl_pos[:2]))
            if bowl_is_on_table:
                min_dist_plate_while_empty = min(min_dist_plate_while_empty, dist_plate)
                min_dist_bowl_after_steal = min(min_dist_bowl_after_steal, dist_bowl)
                if dist_plate < 0.08:
                    ghost_to_plate_empty = True
                    if act[-1] < 0.0:  # open command over empty plate
                        opened_empty_over_plate = True
            if bowl_pos[2] > bowl_init_qpos[2] + 0.045:
                re_grasped_bowl = True

        if env.check_success():
            recovered_success = True

        banner_col = (120, 25, 25) if (stolen and not recovered_success) else (24, 24, 24)
        status_str = (
            "RECOVERED!"
            if recovered_success
            else (
                f"STOLEN@{steal_step}! empty->plate={ghost_to_plate_empty}"
                if stolen
                else "lifting..."
            )
        )
        frames_steal.append(
            render_diag_frame(
                main_rgb,
                wrist_rgb,
                f"{name} | STOLEN-BOWL TEST | step {step + 1}/{max_steps}",
                f"{status_str} | bowl_z={bowl_pos[2]:.3f} | act_grip={act[-1]:+.0f}",
                banner_color=banner_col,
            )
        )
        if recovered_success:
            frames_steal.extend([frames_steal[-1]] * 12)
            break
    env.close()
    steal_vid = video_dir / f"{name}_stolen_bowl.mp4"
    imageio.mimsave(str(steal_vid), frames_steal, fps=15, codec="libx264")
    results["stolen_bowl_test"] = {
        "triggered_steal": stolen,
        "steal_step": steal_step,
        "ghost_acted_to_plate_while_empty": ghost_to_plate_empty,
        "opened_empty_gripper_over_plate": opened_empty_over_plate,
        "min_dist_plate_while_empty_m": round(min_dist_plate_while_empty, 3),
        "re_grasped_bowl_after_steal": re_grasped_bowl,
        "recovered_full_success": recovered_success,
        "video": str(steal_vid),
    }
    print(f"  [Test 3 Stolen-Bowl] {results['stolen_bowl_test']}")

    # ------------------------------------------------------------------
    # TEST 4: OOD Initial Object Shift (10 cm into open table space)
    # ------------------------------------------------------------------
    env, task, obs = reset_env_task(suite, task_id, episode_idx=0)
    bowl_qadr = get_joint_qadr(env, BOWL_JOINT)
    bowl_dofadr = get_joint_dofadr(env, BOWL_JOINT)
    old_xy = env.sim.data.qpos[bowl_qadr : bowl_qadr + 2].copy()
    # Shift bowl by (-4cm, -10cm) -> [-0.103, 0.102], open table space
    env.sim.data.qpos[bowl_qadr + 0] -= 0.04
    env.sim.data.qpos[bowl_qadr + 1] -= 0.10
    env.sim.data.qvel[bowl_dofadr : bowl_dofadr + 6] = 0.0
    env.sim.forward()
    for _ in range(5):
        obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    new_xy = env.sim.data.qpos[bowl_qadr : bowl_qadr + 2].copy()
    shift_cm = float(np.linalg.norm(new_xy - old_xy) * 100.0)

    action_queue = []
    ood_success = False
    min_dist_old_xy = 999.0
    min_dist_new_xy = 999.0
    max_bowl_z_ood = float(env.sim.data.qpos[bowl_qadr + 2])
    frames_ood: list[np.ndarray] = []

    for step in range(max_steps):
        main_rgb, wrist_rgb = extract_images(obs, flip_180=True)
        if not action_queue:
            state_norm = (extract_state_8d(obs) - state_mean) / state_std
            feat_live = encode_vlm(
                vlm, processor, main_rgb, wrist_rgb, task.language, n_vlm_tokens, device
            )
            chunk, _, _ = query_policy_chunk(
                policy,
                model_type,
                feat_live,
                state_norm,
                action_mean,
                action_std,
                num_loops,
                device,
            )
            action_queue = [chunk[i] for i in range(replan_steps)]
        obs, _, _, _ = env.step(action_queue.pop(0))
        eef_xy = obs["robot0_eef_pos"][:2]
        min_dist_old_xy = min(min_dist_old_xy, float(np.linalg.norm(eef_xy - old_xy)))
        min_dist_new_xy = min(min_dist_new_xy, float(np.linalg.norm(eef_xy - new_xy)))
        max_bowl_z_ood = max(max_bowl_z_ood, float(env.sim.data.qpos[bowl_qadr + 2]))
        if env.check_success():
            ood_success = True
        frames_ood.append(
            render_diag_frame(
                main_rgb,
                wrist_rgb,
                f"{name} | OOD BOWL SHIFT ({shift_cm:.1f}cm) | step {step + 1}/{max_steps}",
                f"ok={ood_success} | d_old={min_dist_old_xy:.3f}m | d_new={min_dist_new_xy:.3f}m",
                banner_color=(20, 45, 75),
            )
        )
        if ood_success:
            frames_ood.extend([frames_ood[-1]] * 12)
            break
    env.close()
    ood_vid = video_dir / f"{name}_ood_shift.mp4"
    imageio.mimsave(str(ood_vid), frames_ood, fps=15, codec="libx264")
    results["ood_shift_10cm"] = {
        "shift_cm": round(shift_cm, 1),
        "success": ood_success,
        "lifted_shifted_bowl_cm": round((max_bowl_z_ood - 0.97) * 100.0, 2),
        "min_eef_dist_to_memorized_old_spot_m": round(min_dist_old_xy, 3),
        "min_eef_dist_to_shifted_bowl_m": round(min_dist_new_xy, 3),
        "tracked_shifted_bowl": min_dist_new_xy < min_dist_old_xy,
        "video": str(ood_vid),
    }
    print(f"  [Test 4 OOD Shift]   {results['ood_shift_10cm']}")

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Overfitting & ghost-acting diagnostic suite")
    p.add_argument("--stats", type=str, default="data/cached/libero_spatial_full/stats.json")
    p.add_argument("--output-json", type=str, default="artifacts/overfitting_diagnostics.json")
    p.add_argument("--video-dir", type=str, default="videos/diagnostics")
    p.add_argument("--max-steps", type=int, default=180)
    args = p.parse_args()

    device = get_device()
    stats = json.loads(Path(args.stats).read_text())
    video_dir = Path(args.video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[DIAG] Loading {MODEL_ID} on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vlm = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True
        )
        .to(device)
        .eval()
    )
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()

    models_to_test = [
        ("cl-replay25-K4", Path("checkpoints/cl_looped_replay-25pct/best.pt"), 4),
        ("static-432ep-K1", Path("checkpoints/static_432ep-v1/best.pt"), 1),
    ]

    all_results: list[dict[str, Any]] = []
    for name, ckpt, k in models_to_test:
        res = run_suite_for_model(
            name=name,
            ckpt_path=ckpt,
            num_loops=k,
            stats=stats,
            vlm=vlm,
            processor=processor,
            suite=suite,
            device=device,
            video_dir=video_dir,
            max_steps=args.max_steps,
        )
        all_results.append(res)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"results": all_results, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2)
    )
    print(f"\n[DIAG] Complete in {time.perf_counter() - t0:.1f}s -> saved to {out_path}")


if __name__ == "__main__":
    main()
