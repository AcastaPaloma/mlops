"""Interactive 60 FPS 3D MuJoCo LIBERO playground with live Molmo3-4B + policy switching.

Fly freely around any LIBERO scene in 3D, start/pause closed-loop inference at will,
restart episodes, switch tasks/suites, adjust Looped Transformer depth K on the fly,
and hot-swap trained policies without reloading Molmo3-4B.

Usage (macOS auto-launches via .venv/bin/mjpython):
    .venv/bin/mjpython scripts/interactive_libero.py
    .venv/bin/mjpython scripts/interactive_libero.py --pick
    .venv/bin/mjpython scripts/interactive_libero.py --policy static_432ep-v1 --suite libero_spatial
    .venv/bin/mjpython scripts/interactive_libero.py --policy 4m-edge --suite libero_10 --task-id 3
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco
import mujoco.viewer
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

from loopops.sim import (
    AsyncPolicyWorker,
    InferenceRequest,
    PolicyEntry,
    build_policy_entry,
    discover_policies,
    extract_state_8d,
    get_device,
    resolve_policy_selection,
)

SUITES: tuple[str, ...] = ("libero_spatial", "libero_10", "libero_goal", "libero_object")
LIBERO_CONTROL_DT = 1.0 / 20.0
VIEWER_DT = 1.0 / 60.0
SETTLE_STEPS = 10
RENDER_SIZE = 256


def _maybe_reexec_mjpython() -> None:
    """On macOS, transparently re-exec under mjpython so MuJoCo GUI owns the main thread."""
    if sys.platform != "darwin":
        return
    if os.environ.get("LOOPOPS_UNDER_MJPYTHON") == "1":
        return
    if Path(sys.executable).name == "mjpython":
        return

    # Check if already running inside mjpython (mjpython sets a custom __main__ thread)
    if threading.current_thread() is not threading.main_thread():
        return

    candidates = [
        Path(sys.executable).parent / "mjpython",
        Path(".venv/bin/mjpython").resolve(),
    ]
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            env = os.environ.copy()
            env["LOOPOPS_UNDER_MJPYTHON"] = "1"
            os.execve(str(cand), [str(cand), *sys.argv], env)


def _print_policy_table(entries: list[PolicyEntry], active_idx: int) -> None:
    print("\n=== Available LIBERO Policies ===")
    for idx, e in enumerate(entries):
        marker = "*" if idx == active_idx else " "
        print(
            f" {marker}[{idx:2d}] {e.name:28s} | {e.model_type.upper():6s} "
            f"| {e.params_m:5.1f}M | K={e.default_num_loops:<2d} "
            f"| suite={e.default_suite:14s} | stats={e.stats_path.parent.name}"
        )
    print("=================================\n")


def _prompt_policy_choice(entries: list[PolicyEntry], default_idx: int = 0) -> int:
    _print_policy_table(entries, default_idx)
    while True:
        try:
            raw = input(
                f"Pick policy [0..{len(entries) - 1} or name, Enter={default_idx}]: "
            ).strip()
        except EOFError:
            return default_idx
        if not raw:
            return default_idx
        try:
            return resolve_policy_selection(entries, raw)
        except ValueError as exc:
            print(f"  {exc}")


def _print_controls() -> None:
    print(
        "\n--- Interactive 3D LIBERO Controls ---\n"
        "  Mouse:   Left-drag = Orbit 3D | Right-drag = Fly/Pan | Scroll = Zoom\n"
        "           Double-click object + Ctrl + Right-drag = Grab & move object live\n"
        "           [ / ] = Cycle MuJoCo cameras (free / agentview / wrist)\n"
        "  Keys:    I = Toggle Inference ON / OFF (fly freely anytime!)\n"
        "           O = Run ONE action chunk while paused\n"
        "           R = Restart current episode  |  E = Next init state (instant, no reload)\n"
        "           M / B = Next / Previous policy checkpoint (hot-swap, no VLM reload)\n"
        "           A = Toggle Auto-Depth (model picks its own K via halting_gate!)\n"
        "           K / J = Increase / Decrease max loop depth K (1..12)\n"
        "           , / . = Decrease / Increase Auto-Depth halt threshold (-/+0.05)\n"
        "           N / P = Next / Previous task in suite\n"
        "           S = Switch LIBERO suite (spatial / libero_10 / goal / object)\n"
        "           V = Reset 3D free camera to tabletop view\n"
        "           H = Print policy table & controls in terminal\n"
        "--------------------------------------\n"
    )


def _set_default_free_camera(cam: mujoco.MjvCamera) -> None:
    """Position the free 3D camera at a clean 3/4 tabletop vantage point."""
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.92]
    cam.distance = 1.45
    cam.azimuth = 145.0
    cam.elevation = -26.0


def _make_visual_scene_option() -> mujoco.MjvOption:
    """Match robosuite OffScreenRenderEnv geomgroups (visual meshes only, no collision hulls)."""
    vopt = mujoco.MjvOption()
    vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    return vopt


def _render_policy_cameras(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    vopt: mujoco.MjvOption,
) -> tuple[np.ndarray, np.ndarray]:
    """Render 256x256 agentview & wrist RGB matching OffScreenRenderEnv (MAE < 0.03)."""
    renderer.update_scene(data, camera="agentview", scene_option=vopt)
    main_rgb = renderer.render()[:, ::-1].copy()
    renderer.update_scene(data, camera="robot0_eye_in_hand", scene_option=vopt)
    wrist_rgb = renderer.render()[:, ::-1].copy()
    return main_rgb, wrist_rgb


def _create_libero_env(
    suite_name: str,
    task_id: int,
    episode_idx: int,
) -> tuple[ControlEnv, str, np.ndarray, int]:
    """Instantiate a ControlEnv (no hidden GLFW window) and return all task init states."""
    suite_cls = benchmark.get_benchmark_dict()[suite_name]
    suite = suite_cls()
    n_tasks = suite.get_num_tasks()
    task_id = task_id % n_tasks
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    env = ControlEnv(
        bddl_file_name=bddl_file,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.seed(episode_idx)
    return env, task.language, init_states, n_tasks


def _close_viewer_safely(viewer: mujoco.viewer.Handle, timeout_s: float = 3.0) -> None:
    """Close passive viewer and wait for macOS UI thread teardown before freeing MjModel."""
    try:
        with viewer.lock():
            viewer.clear_texts()
    except Exception:
        pass
    viewer.close()
    deadline = time.perf_counter() + timeout_s
    while viewer.is_running() and time.perf_counter() < deadline:
        time.sleep(0.02)
    # Give Cocoa/GLFW a brief settle tick before releasing model/data or opening a new window.
    time.sleep(0.06)


def _reset_and_settle(env: ControlEnv, init_state: np.ndarray) -> dict[str, np.ndarray]:
    env.reset()
    obs = env.set_init_state(init_state)
    dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(dummy)
    return obs


@dataclass
class InteractiveState:
    suite_idx: int
    task_id: int
    episode_idx: int
    policy_idx: int
    num_loops: int
    replan_steps: int
    early_exit_threshold: float | None
    auto_depth_thresh: float = 0.55
    inference_enabled: bool = False
    step_once_requested: bool = False
    restart_requested: bool = False
    rebuild_scene_requested: bool = False
    reset_cam_requested: bool = False
    quit_requested: bool = False
    generation_id: int = 1


def _build_hud_texts(
    state: InteractiveState,
    suite_name: str,
    n_tasks: int,
    task_language: str,
    step_count: int,
    queue_len: int,
    success: bool,
    worker_status: dict,
    entries: list[PolicyEntry],
) -> list[tuple[int, int, str, str]]:
    font = mujoco.mjtFontScale.mjFONTSCALE_150
    top_left = mujoco.mjtGridPos.mjGRID_TOPLEFT
    bot_left = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT

    if worker_status["loading_vlm"]:
        run_badge = f"{worker_status['loading_stage']} (fly freely!)"
    elif worker_status["switching_policy"]:
        run_badge = "SWITCHING POLICY..."
    elif worker_status["last_error"]:
        run_badge = f"ERROR: {worker_status['last_error'][:48]}"
    elif success:
        run_badge = "SUCCESS! (Press R to restart / N next task)"
    elif state.inference_enabled or state.step_once_requested:
        if worker_status["busy"]:
            run_badge = f"RUNNING (VLM thinking {worker_status['busy_s']:.1f}s...)"
        else:
            run_badge = "RUNNING"
    else:
        run_badge = "READY — PAUSED / FLY MODE (Press I to start inference)"

    active_entry = entries[state.policy_idx]
    if active_entry.model_type == "looped":
        if state.early_exit_threshold is not None:
            loop_str = (
                f"AUTO-DEPTH (max={state.num_loops}, thr={state.early_exit_threshold:.2f}) -> "
                f"picked K={worker_status['last_loops']} (halt={worker_status['last_halt']:.2f})"
            )
        else:
            loop_str = (
                f"FIXED K={state.num_loops} (last={worker_status['last_loops']}, "
                f"halt={worker_status['last_halt']:.2f}) [A=Auto]"
            )
    else:
        loop_str = "STATIC (K=1)"

    left_col = "\n".join(
        [
            "Policy",
            "Mode",
            "Status",
            "Scene",
            "Task",
            "Step / Q",
            "Latency",
        ]
    )
    right_col = "\n".join(
        [
            f"[{state.policy_idx + 1}/{len(entries)}] {active_entry.short_label}",
            loop_str,
            run_badge,
            f"{suite_name} | task {state.task_id}/{n_tasks - 1} | ep {state.episode_idx}",
            task_language[:68],
            f"step {step_count:03d} | action_queue={queue_len}",
            (
                f"VLM {worker_status['last_vlm_ms']:.0f}ms | "
                f"Expert {worker_status['last_policy_ms']:.1f}ms"
            ),
        ]
    )

    help_left = "\n".join(
        [
            "[I] Inference ON/OFF",
            "[R] Restart  [E] Next Init",
            "[M/B] Switch Policy",
            "[A] Auto-Depth  [K/J] K +/-  [,/.] Thr",
        ]
    )
    help_right = "\n".join(
        [
            "[O] Step 1 Chunk  [V] Reset Cam",
            "[N/P] Next/Prev Task  [S] Suite",
            "L-drag Orbit | R-drag Fly | Scroll Zoom",
            "Double-click + Ctrl+R-drag = Grab Object",
        ]
    )

    return [
        (font, top_left, left_col, right_col),
        (font, bot_left, help_left, help_right),
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive 3D MuJoCo LIBERO playground with live policy switching."
    )
    p.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Policy index, name, or substring (default: best discovered policy).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit path to a custom .pt checkpoint (added to picker list).",
    )
    p.add_argument(
        "--stats",
        type=str,
        default=None,
        help="Optional stats.json override for --checkpoint.",
    )
    p.add_argument(
        "--pick",
        action="store_true",
        help="Prompt an interactive numbered policy menu in the terminal before launching.",
    )
    p.add_argument(
        "--list-policies",
        action="store_true",
        help="List discovered policies and exit.",
    )
    p.add_argument(
        "--suite",
        type=str,
        default=None,
        choices=SUITES,
        help="LIBERO suite (defaults to the chosen policy's default suite).",
    )
    p.add_argument("--task-id", type=int, default=0, help="Initial task ID in suite.")
    p.add_argument("--episode-idx", type=int, default=0, help="Initial episode init state (0..49).")
    p.add_argument("--num-loops", type=int, default=None, help="Initial loop count K for Looped.")
    p.add_argument("--replan-steps", type=int, default=12, help="Actions executed per VLM query.")
    p.add_argument("--early-exit-threshold", type=float, default=None)
    p.add_argument(
        "--autostart",
        action="store_true",
        help="Start running inference automatically once Molmo3-4B finishes loading.",
    )
    p.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints",
        help="Directory containing trained checkpoint subdirectories.",
    )
    p.add_argument(
        "--data-root",
        type=str,
        default="data/cached",
        help="Directory containing cached dataset stats.json files.",
    )
    return p.parse_args()


def main() -> None:
    _maybe_reexec_mjpython()
    args = parse_args()

    checkpoints_dir = Path(args.checkpoints_dir)
    data_root = Path(args.data_root)
    entries = discover_policies(checkpoints_dir=checkpoints_dir, data_root=data_root)

    if args.checkpoint is not None:
        custom_entry = build_policy_entry(
            Path(args.checkpoint),
            data_root=data_root,
            stats_override=Path(args.stats) if args.stats else None,
        )
        entries.insert(0, custom_entry)

    if not entries:
        raise SystemExit(f"No checkpoints found in {checkpoints_dir.resolve()}.")

    if args.list_policies:
        _print_policy_table(entries, active_idx=0)
        return

    if args.pick:
        policy_idx = _prompt_policy_choice(entries, default_idx=0)
    else:
        policy_idx = resolve_policy_selection(entries, args.policy)

    initial_entry = entries[policy_idx]
    suite_name = args.suite or initial_entry.default_suite
    suite_idx = SUITES.index(suite_name) if suite_name in SUITES else 0
    num_loops = args.num_loops if args.num_loops is not None else initial_entry.default_num_loops

    device = get_device()
    _print_policy_table(entries, policy_idx)
    _print_controls()
    print(f"[Interactive] Starting background Molmo3-4B + policy loader on {device}...")

    worker = AsyncPolicyWorker(initial_entry=initial_entry, device=device, preload_vlm=True)

    state = InteractiveState(
        suite_idx=suite_idx,
        task_id=args.task_id,
        episode_idx=args.episode_idx,
        policy_idx=policy_idx,
        num_loops=num_loops,
        replan_steps=args.replan_steps,
        early_exit_threshold=args.early_exit_threshold,
        auto_depth_thresh=(
            args.early_exit_threshold if args.early_exit_threshold is not None else 0.55
        ),
        inference_enabled=args.autostart,
    )
    state_lock = threading.Lock()
    vopt = _make_visual_scene_option()

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        with state_lock:
            if ch == "I":
                state.inference_enabled = not state.inference_enabled
                state.step_once_requested = False
                print(
                    f"[Interactive] Inference {'ON' if state.inference_enabled else 'PAUSED'}"
                )
            elif ch == "O":
                state.step_once_requested = True
                print("[Interactive] Requested single chunk step")
            elif ch == "R":
                state.restart_requested = True
                state.generation_id += 1
                print("[Interactive] Restarting episode...")
            elif ch == "E":
                state.episode_idx = (state.episode_idx + 1) % 50
                state.restart_requested = True
                state.generation_id += 1
                print(f"[Interactive] Switching to episode init {state.episode_idx} (in-place)...")
            elif ch == "A":
                if state.early_exit_threshold is None:
                    state.early_exit_threshold = state.auto_depth_thresh
                    if state.num_loops < 8:
                        state.num_loops = 12
                    print(
                        f"[Interactive] Auto-Depth ON "
                        f"(max_K={state.num_loops}, threshold={state.early_exit_threshold:.2f})"
                    )
                else:
                    state.early_exit_threshold = None
                    print(f"[Interactive] Auto-Depth OFF (fixed K={state.num_loops})")
            elif ch == ",":
                state.auto_depth_thresh = max(0.20, round(state.auto_depth_thresh - 0.05, 2))
                if state.early_exit_threshold is not None:
                    state.early_exit_threshold = state.auto_depth_thresh
                print(f"[Interactive] Auto-Depth threshold -> {state.auto_depth_thresh:.2f}")
            elif ch == ".":
                state.auto_depth_thresh = min(0.95, round(state.auto_depth_thresh + 0.05, 2))
                if state.early_exit_threshold is not None:
                    state.early_exit_threshold = state.auto_depth_thresh
                print(f"[Interactive] Auto-Depth threshold -> {state.auto_depth_thresh:.2f}")
            elif ch == "N":
                state.task_id += 1
                state.rebuild_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Next task -> task {state.task_id}")
            elif ch == "P":
                state.task_id -= 1
                state.rebuild_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Previous task -> task {state.task_id}")
            elif ch == "S":
                state.suite_idx = (state.suite_idx + 1) % len(SUITES)
                state.task_id = 0
                state.episode_idx = 0
                state.rebuild_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Switching suite -> {SUITES[state.suite_idx]}")
            elif ch in {"M", "B"}:
                delta = 1 if ch == "M" else -1
                state.policy_idx = (state.policy_idx + delta) % len(entries)
                next_entry = entries[state.policy_idx]
                if next_entry.model_type == "looped":
                    state.num_loops = max(1, min(12, next_entry.default_num_loops))
                state.generation_id += 1
                worker.request_policy_switch(next_entry)
                print(f"[Interactive] Hot-swapping policy -> {next_entry.short_label}")
            elif ch == "K":
                state.num_loops = min(12, state.num_loops + 1)
                print(f"[Interactive] Loop depth K -> {state.num_loops}")
            elif ch == "J":
                state.num_loops = max(1, state.num_loops - 1)
                print(f"[Interactive] Loop depth K -> {state.num_loops}")
            elif ch == "V":
                state.reset_cam_requested = True
            elif ch == "H":
                _print_policy_table(entries, state.policy_idx)
                _print_controls()

    try:
        while not state.quit_requested:
            with state_lock:
                cur_suite = SUITES[state.suite_idx]
                cur_task_id = state.task_id
                cur_ep = state.episode_idx
                state.rebuild_scene_requested = False
                state.restart_requested = False

            env, task_language, init_states, n_tasks = _create_libero_env(
                cur_suite, cur_task_id, cur_ep
            )
            with state_lock:
                state.task_id = cur_task_id % n_tasks

            init_state = init_states[cur_ep % len(init_states)]
            obs = _reset_and_settle(env, init_state)
            model = env.sim.model._model
            data = env.sim.data._data
            renderer = mujoco.Renderer(model, height=RENDER_SIZE, width=RENDER_SIZE)

            action_queue: deque[np.ndarray] = deque()
            step_count = 0
            success = False
            last_step_t = time.perf_counter()
            last_hud_t = 0.0
            with state_lock:
                seen_gen = state.generation_id

            print(
                f"[Interactive] Scene ready: {cur_suite} task {state.task_id} "
                f"(ep {cur_ep}) — \"{task_language}\""
            )

            viewer = mujoco.viewer.launch_passive(model, data, key_callback=on_key)
            try:
                with viewer.lock():
                    viewer.opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
                    _set_default_free_camera(viewer.cam)
                viewer.sync()

                while viewer.is_running():
                    loop_t0 = time.perf_counter()

                    with state_lock:
                        rebuild = state.rebuild_scene_requested
                        restart = state.restart_requested
                        reset_cam = state.reset_cam_requested
                        inf_on = state.inference_enabled
                        step_once = state.step_once_requested
                        cur_gen = state.generation_id
                        cur_loops = state.num_loops
                        cur_replan = state.replan_steps
                        cur_thresh = state.early_exit_threshold
                        cur_ep_now = state.episode_idx
                        if restart:
                            state.restart_requested = False
                        if reset_cam:
                            state.reset_cam_requested = False

                    if cur_gen != seen_gen:
                        action_queue.clear()
                        seen_gen = cur_gen

                    if rebuild:
                        break

                    if reset_cam:
                        with viewer.lock():
                            _set_default_free_camera(viewer.cam)

                    if restart:
                        action_queue.clear()
                        step_count = 0
                        success = False
                        init_state = init_states[cur_ep_now % len(init_states)]
                        with viewer.lock():
                            obs = _reset_and_settle(env, init_state)
                        viewer.sync()

                    # Poll any completed inference chunk from background thread
                    res = worker.poll_result(expected_generation_id=cur_gen)
                    if res is not None and res.error is None and res.actions:
                        action_queue.extend(res.actions)
                        if step_once:
                            with state_lock:
                                state.step_once_requested = False

                    # Request a new VLM + policy chunk when queue runs dry
                    should_query = (inf_on or step_once) and not success
                    if should_query and len(action_queue) == 0:
                        status = worker.status_snapshot()
                        if (
                            status["ready"]
                            and not status["busy"]
                            and not status["switching_policy"]
                        ):
                            with viewer.lock():
                                main_rgb, wrist_rgb = _render_policy_cameras(
                                    renderer, data, vopt
                                )
                                state_8d = extract_state_8d(obs)
                            worker.submit(
                                InferenceRequest(
                                    generation_id=cur_gen,
                                    main_rgb=main_rgb,
                                    wrist_rgb=wrist_rgb,
                                    state_8d=state_8d,
                                    task_language=task_language,
                                    num_loops=cur_loops,
                                    replan_steps=cur_replan,
                                    early_exit_threshold=cur_thresh,
                                )
                            )

                    # Step physics at LIBERO's 20 Hz control rate when actions are queued
                    now = time.perf_counter()
                    can_step = (
                        bool(action_queue)
                        and not success
                        and (now - last_step_t) >= LIBERO_CONTROL_DT
                    )
                    if can_step:
                        act = action_queue.popleft()
                        with viewer.lock():
                            obs, _, _, _ = env.step(act)
                        step_count += 1
                        last_step_t = now
                        if env.check_success():
                            success = True
                            action_queue.clear()
                            with state_lock:
                                state.inference_enabled = False
                                state.step_once_requested = False
                            print(
                                f"[Interactive] SUCCESS in {step_count} steps! "
                                "(Press R to restart or N for next task)"
                            )

                    # Refresh HUD overlay at ~10 Hz and sync 3D viewer at ~60 Hz
                    if (now - last_hud_t) >= 0.1:
                        hud = _build_hud_texts(
                            state=state,
                            suite_name=cur_suite,
                            n_tasks=n_tasks,
                            task_language=task_language,
                            step_count=step_count,
                            queue_len=len(action_queue),
                            success=success,
                            worker_status=worker.status_snapshot(),
                            entries=entries,
                        )
                        with viewer.lock():
                            viewer.set_texts(hud)
                        last_hud_t = now

                    viewer.sync()

                    elapsed = time.perf_counter() - loop_t0
                    sleep_dt = VIEWER_DT - elapsed
                    if sleep_dt > 0:
                        time.sleep(sleep_dt)

                # If the user closed the window (rather than triggering a scene rebuild), exit.
                if not state.rebuild_scene_requested:
                    state.quit_requested = True
            finally:
                _close_viewer_safely(viewer)
                renderer.close()
                env.close()
    finally:
        worker.close()
        print("[Interactive] Closed cleanly.")


if __name__ == "__main__":
    main()
