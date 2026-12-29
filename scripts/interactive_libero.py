"""Interactive 60 FPS 3D MuJoCo LIBERO playground backed by the standalone VLA HTTP server.

Architecture (zero PyTorch/Metal inside `mjpython` -> zero OpenGL/MPS deadlocks or crashes):
  - Process 1 (`loopops.sim.vla_server`): Holds `allenai/Molmo3-4B` on MPS/CUDA (~8s load,
    ~550ms/chunk = >1x real-time) and hot-swaps all 11 trained policies in ~30ms.
  - Process 2 (this script under `mjpython`): Pure 60 FPS MuJoCo 3D viewer + pixel-matched
    offscreen camera renderer talking to `http://127.0.0.1:8765` over a background HTTP thread.
    Task/suite switches cleanly `os.execve` a fresh macOS window against the already-warm server
    (~1.5s switch, zero AppKit NSOpenGLView teardown crash, zero VLM reload!).

Usage:
    .venv/bin/mjpython scripts/interactive_libero.py
    .venv/bin/mjpython scripts/interactive_libero.py --pick
    .venv/bin/mjpython scripts/interactive_libero.py --policy static_432ep-v1 --autostart
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "cgl")

import httpx
import mujoco
import mujoco.viewer
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv
from PIL import Image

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


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    x, y, z, w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    w = max(-1.0, min(1.0, w))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.acos(w)
    return np.array([x, y, z], dtype=np.float32) * (angle / den)


def _extract_state_8d(obs: dict[str, np.ndarray]) -> list[float]:
    eef_pos = obs["robot0_eef_pos"].astype(np.float32)
    eef_aa = _quat2axisangle(obs["robot0_eef_quat"])
    gripper = obs["robot0_gripper_qpos"].astype(np.float32)
    return np.concatenate([eef_pos, eef_aa, gripper], axis=0).astype(float).tolist()


def _encode_rgb_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ensure_vla_server(
    server_url: str,
    policy: str | None,
    checkpoint: str | None,
    stats: str | None,
    checkpoints_dir: str,
    data_root: str,
) -> dict[str, Any]:
    """Connect to an already-running VLA server or auto-launch one in a separate process."""
    try:
        r = httpx.get(f"{server_url}/health", timeout=1.0)
        if r.status_code == 200:
            health = r.json()
            if policy is not None:
                sw = httpx.post(
                    f"{server_url}/switch_policy",
                    json={"policy": policy},
                    timeout=15.0,
                )
                if sw.status_code == 200:
                    health = httpx.get(f"{server_url}/health", timeout=2.0).json()
            return health
    except Exception:
        pass

    # Extract host/port from server_url
    url_clean = server_url.replace("http://", "").replace("https://", "").split("/")[0]
    host, _, port_str = url_clean.partition(":")
    host = host or "127.0.0.1"
    port = port_str or "8765"

    venv_py = Path(".venv/bin/python").resolve()
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [
        py_exe,
        "-m",
        "loopops.sim.vla_server",
        "--host",
        host,
        "--port",
        port,
        "--checkpoints-dir",
        checkpoints_dir,
        "--data-root",
        data_root,
    ]
    if policy:
        cmd += ["--policy", policy]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if stats:
        cmd += ["--stats", stats]

    print(f"[Interactive] Auto-starting standalone VLA server at {server_url}...", flush=True)
    log_path = Path("/tmp/loopops_vla_server.log")
    log_f = log_path.open("ab")
    subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{server_url}/health", timeout=1.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.25)

    raise SystemExit(
        f"VLA server failed to start at {server_url}. Check {log_path.resolve()} for details."
    )


def _print_policy_table(policies: list[dict[str, Any]], active_idx: int) -> None:
    print("\n=== Available LIBERO Policies (Warm VLA Server) ===")
    for p in policies:
        idx = int(p["index"])
        marker = "*" if idx == active_idx else " "
        print(
            f" {marker}[{idx:2d}] {p['name']:28s} | {p['model_type'].upper():6s} "
            f"| {p['params_m']:5.1f}M | K={p['default_num_loops']:<2d} "
            f"| suite={p['default_suite']:14s} | stats={p['stats_dir']}"
        )
    print("===================================================\n", flush=True)


def _prompt_policy_choice(policies: list[dict[str, Any]], default_idx: int = 0) -> str:
    _print_policy_table(policies, default_idx)
    while True:
        try:
            raw = input(
                f"Pick policy [0..{len(policies) - 1} or name, Enter={default_idx}]: "
            ).strip()
        except EOFError:
            return str(default_idx)
        return raw if raw else str(default_idx)


def _print_controls() -> None:
    print(
        "\n--- Interactive 3D LIBERO Controls ---\n"
        "  Mouse:   Left-drag = Orbit 3D | Right-drag = Fly/Pan | Scroll = Zoom\n"
        "           Double-click object + Ctrl + Right-drag = Grab & move object live\n"
        "           [ / ] = Cycle MuJoCo cameras (free / agentview / wrist)\n"
        "  Keys:    I = Toggle Inference ON / OFF (fly freely anytime!)\n"
        "           O = Run ONE action chunk while paused\n"
        "           R = Restart current episode  |  E = Next init state (instant)\n"
        "           M / B = Next / Previous policy (~30ms hot-swap, zero VLM reload)\n"
        "           A = Toggle Auto-Depth (model picks its own K via halting_gate!)\n"
        "           K / J = Increase / Decrease max loop depth K (1..12)\n"
        "           , / . = Decrease / Increase Auto-Depth halt threshold (-/+0.05)\n"
        "           N / P = Next / Previous task (clean ~1.5s switch, warm server)\n"
        "           S = Switch LIBERO suite (spatial / libero_10 / goal / object)\n"
        "           V = Reset 3D free camera to tabletop view\n"
        "           H = Print policy table & controls in terminal\n"
        "--------------------------------------\n",
        flush=True,
    )


def _set_default_free_camera(cam: mujoco.MjvCamera) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.92]
    cam.distance = 1.45
    cam.azimuth = 145.0
    cam.elevation = -26.0


def _make_visual_scene_option() -> mujoco.MjvOption:
    vopt = mujoco.MjvOption()
    vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    return vopt


def _render_policy_cameras(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    vopt: mujoco.MjvOption,
) -> tuple[np.ndarray, np.ndarray]:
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


def _reset_and_settle(env: ControlEnv, init_state: np.ndarray) -> dict[str, np.ndarray]:
    env.reset()
    obs = env.set_init_state(init_state)
    dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(dummy)
    return obs


@dataclass(frozen=True)
class RemoteInferenceReq:
    generation_id: int
    main_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state_8d: list[float]
    task_language: str
    num_loops: int
    replan_steps: int
    early_exit_threshold: float | None


@dataclass(frozen=True)
class RemoteInferenceRes:
    generation_id: int
    actions: list[np.ndarray]
    loops_executed: int
    halt_prob: float
    vlm_ms: float
    policy_ms: float
    policy_name: str
    error: str | None = None


class AsyncHTTPClientWorker:
    """Pure-HTTP background worker talking to `vla_server` (zero PyTorch in viewer process)."""

    def __init__(self, server_url: str, initial_health: dict[str, Any]) -> None:
        self.server_url = server_url.rstrip("/")
        self._lock = threading.Lock()
        self._cmd_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._res_q: queue.Queue[RemoteInferenceRes] = queue.Queue()
        self._stop = threading.Event()

        self._health: dict[str, Any] = initial_health
        self._busy = False
        self._busy_since = 0.0
        self._switching = False
        self._last_error: str | None = initial_health.get("last_error")
        self._last_vlm_ms = float(initial_health.get("last_vlm_ms", 0.0))
        self._last_policy_ms = float(initial_health.get("last_policy_ms", 0.0))
        self._last_loops = int(initial_health.get("last_loops", 4))
        self._last_halt = float(initial_health.get("last_halt", 1.0))

        self._thread = threading.Thread(target=self._run, name="vla-http-client", daemon=True)
        self._thread.start()

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active = self._health["active_policy"]
            return {
                "ready": bool(self._health.get("ready", False)),
                "loading_stage": str(self._health.get("loading_stage", "Connecting...")),
                "busy": self._busy,
                "busy_s": (time.perf_counter() - self._busy_since) if self._busy else 0.0,
                "switching_policy": self._switching,
                "active_policy": active,
                "policies": self._health["policies"],
                "active_index": int(self._health["active_index"]),
                "last_vlm_ms": self._last_vlm_ms,
                "last_policy_ms": self._last_policy_ms,
                "last_loops": self._last_loops,
                "last_halt": self._last_halt,
                "last_error": self._last_error,
            }

    def submit_predict(self, req: RemoteInferenceReq) -> bool:
        with self._lock:
            if not self._health.get("ready", False) or self._busy or self._switching:
                return False
            self._busy = True
            self._busy_since = time.perf_counter()
        self._cmd_q.put(("predict", req))
        return True

    def request_policy_switch(self, selector: str) -> None:
        with self._lock:
            self._switching = True
            self._last_error = None
        while not self._res_q.empty():
            try:
                self._res_q.get_nowait()
            except queue.Empty:
                break
        self._cmd_q.put(("switch", selector))

    def poll_result(self, expected_generation_id: int) -> RemoteInferenceRes | None:
        latest: RemoteInferenceRes | None = None
        while True:
            try:
                item = self._res_q.get_nowait()
            except queue.Empty:
                break
            if item.generation_id == expected_generation_id:
                latest = item
        return latest

    def close(self) -> None:
        self._stop.set()
        self._cmd_q.put(("stop", None))
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        last_health_poll = 0.0
        with httpx.Client(base_url=self.server_url, timeout=60.0) as client:
            while not self._stop.is_set():
                # Poll /health frequently until server finishes loading Molmo3-4B (~8s)
                now = time.perf_counter()
                with self._lock:
                    need_poll = not self._health.get("ready", False)
                if need_poll and (now - last_health_poll) >= 0.4:
                    try:
                        r = client.get("/health", timeout=2.0)
                        if r.status_code == 200:
                            h = r.json()
                            with self._lock:
                                was_ready = bool(self._health.get("ready", False))
                                self._health = h
                                self._last_error = h.get("last_error")
                            if h.get("ready") and not was_ready:
                                print(
                                    "[Interactive] VLA server READY! "
                                    "Press I in the 3D window to start inference.",
                                    flush=True,
                                )
                    except Exception as exc:
                        with self._lock:
                            self._last_error = f"Server unreachable: {exc}"
                    last_health_poll = now

                try:
                    cmd, payload = self._cmd_q.get(timeout=0.05)
                except queue.Empty:
                    continue

                if cmd == "stop":
                    break

                if cmd == "switch":
                    try:
                        r = client.post("/switch_policy", json={"policy": str(payload)})
                        r.raise_for_status()
                        h = client.get("/health", timeout=2.0).json()
                        with self._lock:
                            self._health = h
                            self._last_loops = int(h["active_policy"]["default_num_loops"])
                            self._last_error = None
                            self._switching = False
                        print(
                            f"[Interactive] Active policy -> {h['active_policy']['short_label']}",
                            flush=True,
                        )
                    except Exception as exc:
                        with self._lock:
                            self._switching = False
                            self._last_error = f"Switch failed: {exc}"
                    continue

                if cmd == "predict":
                    req: RemoteInferenceReq = payload
                    try:
                        body = {
                            "main_rgb_b64": _encode_rgb_b64(req.main_rgb),
                            "wrist_rgb_b64": _encode_rgb_b64(req.wrist_rgb),
                            "state_8d": req.state_8d,
                            "task_language": req.task_language,
                            "num_loops": req.num_loops,
                            "replan_steps": req.replan_steps,
                            "early_exit_threshold": req.early_exit_threshold,
                        }
                        r = client.post("/predict", json=body)
                        r.raise_for_status()
                        data = r.json()
                        actions = [np.asarray(a, dtype=np.float32) for a in data["actions"]]
                        res = RemoteInferenceRes(
                            generation_id=req.generation_id,
                            actions=actions,
                            loops_executed=int(data["loops_executed"]),
                            halt_prob=float(data["halt_prob"]),
                            vlm_ms=float(data["vlm_ms"]),
                            policy_ms=float(data["policy_ms"]),
                            policy_name=str(data["policy_name"]),
                        )
                        with self._lock:
                            self._last_vlm_ms = res.vlm_ms
                            self._last_policy_ms = res.policy_ms
                            self._last_loops = res.loops_executed
                            self._last_halt = res.halt_prob
                            self._last_error = None
                        self._res_q.put(res)
                    except Exception as exc:
                        with self._lock:
                            self._last_error = str(exc)
                        self._res_q.put(
                            RemoteInferenceRes(
                                generation_id=req.generation_id,
                                actions=[],
                                loops_executed=0,
                                halt_prob=0.0,
                                vlm_ms=0.0,
                                policy_ms=0.0,
                                policy_name="",
                                error=str(exc),
                            )
                        )
                    finally:
                        with self._lock:
                            self._busy = False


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
    reexec_scene_requested: bool = False
    reset_cam_requested: bool = False
    generation_id: int = 1


def _build_hud_texts(
    state: InteractiveState,
    suite_name: str,
    n_tasks: int,
    task_language: str,
    step_count: int,
    queue_len: int,
    success: bool,
    status: dict[str, Any],
) -> list[tuple[int, int, str, str]]:
    font = mujoco.mjtFontScale.mjFONTSCALE_150
    top_left = mujoco.mjtGridPos.mjGRID_TOPLEFT
    bot_left = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT

    if not status["ready"]:
        run_badge = f"{status['loading_stage']} (fly freely!)"
    elif status["switching_policy"]:
        run_badge = "SWITCHING POLICY (~30ms)..."
    elif status["last_error"]:
        run_badge = f"ERROR: {status['last_error'][:52]}"
    elif success:
        run_badge = "SUCCESS! (Press R to restart / N next task)"
    elif state.inference_enabled or state.step_once_requested:
        if status["busy"]:
            run_badge = f"RUNNING (VLM {status['busy_s']:.1f}s...)"
        else:
            run_badge = "RUNNING (REAL-TIME)"
    else:
        run_badge = "READY — PAUSED / FLY MODE (Press I to start)"

    active = status["active_policy"]
    n_policies = len(status["policies"])
    if active["model_type"] == "looped":
        if state.early_exit_threshold is not None:
            loop_str = (
                f"AUTO-DEPTH (max={state.num_loops}, thr={state.early_exit_threshold:.2f}) -> "
                f"picked K={status['last_loops']} (halt={status['last_halt']:.2f})"
            )
        else:
            loop_str = (
                f"FIXED K={state.num_loops} (last={status['last_loops']}, "
                f"halt={status['last_halt']:.2f}) [A=Auto]"
            )
    else:
        loop_str = "STATIC (K=1)"

    left_col = "\n".join(["Policy", "Mode", "Status", "Scene", "Task", "Step / Q", "Latency"])
    right_col = "\n".join(
        [
            f"[{status['active_index'] + 1}/{n_policies}] {active['short_label']}",
            loop_str,
            run_badge,
            f"{suite_name} | task {state.task_id}/{n_tasks - 1} | ep {state.episode_idx}",
            task_language[:68],
            f"step {step_count:03d} | action_queue={queue_len}",
            f"VLM {status['last_vlm_ms']:.0f}ms | Expert {status['last_policy_ms']:.1f}ms",
        ]
    )

    help_left = "\n".join(
        [
            "[I] Inference ON/OFF",
            "[R] Restart  [E] Next Init",
            "[M/B] Switch Policy (~30ms)",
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


def _reexec_for_scene(
    args: argparse.Namespace,
    suite_name: str,
    task_id: int,
    episode_idx: int,
    policy_name: str,
    num_loops: int,
    early_exit_threshold: float | None,
    autostart: bool,
) -> None:
    """Cleanly replace mjpython process for a new LIBERO scene while VLA server stays warm."""
    mjpy = Path(".venv/bin/mjpython").resolve()
    exe = str(mjpy) if (sys.platform == "darwin" and mjpy.exists()) else sys.executable
    cmd = [
        exe,
        str(Path(__file__).resolve()),
        "--server-url",
        args.server_url,
        "--policy",
        policy_name,
        "--suite",
        suite_name,
        "--task-id",
        str(task_id),
        "--episode-idx",
        str(episode_idx),
        "--num-loops",
        str(num_loops),
        "--replan-steps",
        str(args.replan_steps),
        "--checkpoints-dir",
        args.checkpoints_dir,
        "--data-root",
        args.data_root,
    ]
    if early_exit_threshold is not None:
        cmd += ["--early-exit-threshold", f"{early_exit_threshold:.2f}"]
    if autostart:
        cmd.append("--autostart")

    env = os.environ.copy()
    env["LOOPOPS_UNDER_MJPYTHON"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    os.execve(exe, cmd, env)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive 60 FPS 3D MuJoCo LIBERO playground (zero-PyTorch HTTP client)."
    )
    p.add_argument("--server-url", type=str, default="http://127.0.0.1:8765")
    p.add_argument("--policy", type=str, default=None, help="Policy index, name, or substring.")
    p.add_argument("--checkpoint", type=str, default=None, help="Custom .pt checkpoint path.")
    p.add_argument("--stats", type=str, default=None, help="Optional stats.json override.")
    p.add_argument("--pick", action="store_true", help="Prompt numbered policy menu before launch.")
    p.add_argument("--list-policies", action="store_true", help="List policies and exit.")
    p.add_argument("--suite", type=str, default=None, choices=SUITES)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--episode-idx", type=int, default=0)
    p.add_argument("--num-loops", type=int, default=None)
    p.add_argument("--replan-steps", type=int, default=12)
    p.add_argument("--early-exit-threshold", type=float, default=None)
    p.add_argument("--autostart", action="store_true")
    p.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    p.add_argument("--data-root", type=str, default="data/cached")
    return p.parse_args()


def main() -> None:
    _maybe_reexec_mjpython()
    args = parse_args()

    health = _ensure_vla_server(
        server_url=args.server_url,
        policy=None if args.pick else args.policy,
        checkpoint=args.checkpoint,
        stats=args.stats,
        checkpoints_dir=args.checkpoints_dir,
        data_root=args.data_root,
    )
    policies: list[dict[str, Any]] = health["policies"]

    if args.list_policies:
        _print_policy_table(policies, int(health["active_index"]))
        return

    if args.pick:
        chosen = _prompt_policy_choice(policies, int(health["active_index"]))
        r = httpx.post(f"{args.server_url}/switch_policy", json={"policy": chosen}, timeout=15.0)
        r.raise_for_status()
        health = httpx.get(f"{args.server_url}/health", timeout=2.0).json()

    active_idx = int(health["active_index"])
    active_policy = health["active_policy"]
    suite_name = args.suite or str(active_policy["default_suite"])
    suite_idx = SUITES.index(suite_name) if suite_name in SUITES else 0
    num_loops = (
        args.num_loops if args.num_loops is not None else int(active_policy["default_num_loops"])
    )

    _print_policy_table(policies, active_idx)
    _print_controls()

    worker = AsyncHTTPClientWorker(args.server_url, health)

    env, task_language, init_states, n_tasks = _create_libero_env(
        suite_name, args.task_id, args.episode_idx
    )
    task_id = args.task_id % n_tasks
    obs = _reset_and_settle(env, init_states[args.episode_idx % len(init_states)])
    model = env.sim.model._model
    data = env.sim.data._data
    renderer = mujoco.Renderer(model, height=RENDER_SIZE, width=RENDER_SIZE)
    vopt = _make_visual_scene_option()

    state = InteractiveState(
        suite_idx=suite_idx,
        task_id=task_id,
        episode_idx=args.episode_idx,
        policy_idx=active_idx,
        num_loops=num_loops,
        replan_steps=args.replan_steps,
        early_exit_threshold=args.early_exit_threshold,
        auto_depth_thresh=(
            args.early_exit_threshold if args.early_exit_threshold is not None else 0.55
        ),
        inference_enabled=args.autostart,
    )
    state_lock = threading.Lock()

    def on_key(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        with state_lock:
            if ch == "I":
                state.inference_enabled = not state.inference_enabled
                state.step_once_requested = False
                print(
                    f"[Interactive] Inference {'ON' if state.inference_enabled else 'PAUSED'}",
                    flush=True,
                )
            elif ch == "O":
                state.step_once_requested = True
                print("[Interactive] Requested single chunk step", flush=True)
            elif ch == "R":
                state.restart_requested = True
                state.generation_id += 1
                print("[Interactive] Restarting episode...", flush=True)
            elif ch == "E":
                state.episode_idx = (state.episode_idx + 1) % len(init_states)
                state.restart_requested = True
                state.generation_id += 1
                print(
                    f"[Interactive] Switching to episode init {state.episode_idx} (in-place)...",
                    flush=True,
                )
            elif ch == "A":
                if state.early_exit_threshold is None:
                    state.early_exit_threshold = state.auto_depth_thresh
                    if state.num_loops < 8:
                        state.num_loops = 12
                    print(
                        f"[Interactive] Auto-Depth ON "
                        f"(max_K={state.num_loops}, thr={state.early_exit_threshold:.2f})",
                        flush=True,
                    )
                else:
                    state.early_exit_threshold = None
                    print(f"[Interactive] Auto-Depth OFF (fixed K={state.num_loops})", flush=True)
            elif ch == ",":
                state.auto_depth_thresh = max(0.20, round(state.auto_depth_thresh - 0.05, 2))
                if state.early_exit_threshold is not None:
                    state.early_exit_threshold = state.auto_depth_thresh
                print(
                    f"[Interactive] Auto-Depth threshold -> {state.auto_depth_thresh:.2f}",
                    flush=True,
                )
            elif ch == ".":
                state.auto_depth_thresh = min(0.95, round(state.auto_depth_thresh + 0.05, 2))
                if state.early_exit_threshold is not None:
                    state.early_exit_threshold = state.auto_depth_thresh
                print(
                    f"[Interactive] Auto-Depth threshold -> {state.auto_depth_thresh:.2f}",
                    flush=True,
                )
            elif ch == "N":
                state.task_id = (state.task_id + 1) % n_tasks
                state.reexec_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Next task -> task {state.task_id}", flush=True)
            elif ch == "P":
                state.task_id = (state.task_id - 1) % n_tasks
                state.reexec_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Previous task -> task {state.task_id}", flush=True)
            elif ch == "S":
                state.suite_idx = (state.suite_idx + 1) % len(SUITES)
                state.task_id = 0
                state.episode_idx = 0
                state.reexec_scene_requested = True
                state.generation_id += 1
                print(f"[Interactive] Switching suite -> {SUITES[state.suite_idx]}", flush=True)
            elif ch in {"M", "B"}:
                delta = 1 if ch == "M" else -1
                state.policy_idx = (state.policy_idx + delta) % len(policies)
                next_pol = policies[state.policy_idx]
                if next_pol["model_type"] == "looped" and state.early_exit_threshold is None:
                    state.num_loops = max(1, min(12, int(next_pol["default_num_loops"])))
                state.generation_id += 1
                worker.request_policy_switch(str(next_pol["name"]))
                print(
                    f"[Interactive] Hot-swapping policy -> {next_pol['short_label']}",
                    flush=True,
                )
            elif ch == "K":
                state.num_loops = min(12, state.num_loops + 1)
                print(f"[Interactive] Loop depth K -> {state.num_loops}", flush=True)
            elif ch == "J":
                state.num_loops = max(1, state.num_loops - 1)
                print(f"[Interactive] Loop depth K -> {state.num_loops}", flush=True)
            elif ch == "V":
                state.reset_cam_requested = True
            elif ch == "H":
                _print_policy_table(policies, state.policy_idx)
                _print_controls()

    print(
        f"[Interactive] Scene ready: {suite_name} task {task_id} "
        f"(ep {args.episode_idx}) — \"{task_language}\"",
        flush=True,
    )

    action_queue: deque[np.ndarray] = deque()
    step_count = 0
    success = False
    last_step_t = time.perf_counter()
    last_hud_t = 0.0
    seen_gen = state.generation_id
    reexec_args: tuple[str, int, int, str, int, float | None, bool] | None = None

    viewer = mujoco.viewer.launch_passive(model, data, key_callback=on_key)
    try:
        with viewer.lock():
            viewer.opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
            _set_default_free_camera(viewer.cam)
        viewer.sync()

        while viewer.is_running():
            loop_t0 = time.perf_counter()

            with state_lock:
                reexec = state.reexec_scene_requested
                restart = state.restart_requested
                reset_cam = state.reset_cam_requested
                inf_on = state.inference_enabled
                step_once = state.step_once_requested
                cur_gen = state.generation_id
                cur_loops = state.num_loops
                cur_replan = state.replan_steps
                cur_thresh = state.early_exit_threshold
                cur_ep_now = state.episode_idx
                cur_suite_idx = state.suite_idx
                cur_task_now = state.task_id
                cur_pol_idx = state.policy_idx
                if restart:
                    state.restart_requested = False
                if reset_cam:
                    state.reset_cam_requested = False

            if cur_gen != seen_gen:
                action_queue.clear()
                seen_gen = cur_gen

            if reexec:
                reexec_args = (
                    SUITES[cur_suite_idx],
                    cur_task_now,
                    cur_ep_now,
                    str(policies[cur_pol_idx]["name"]),
                    cur_loops,
                    cur_thresh,
                    inf_on,
                )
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

            res = worker.poll_result(expected_generation_id=cur_gen)
            if res is not None and res.error is None and res.actions:
                action_queue.extend(res.actions)
                if step_once:
                    with state_lock:
                        state.step_once_requested = False

            # Pipelined prefetch: request next chunk when <= 4 actions remain (~200ms lead)
            should_query = (inf_on or step_once) and not success
            prefetch_watermark = 4 if inf_on else 0
            if should_query and len(action_queue) <= prefetch_watermark:
                status = worker.status_snapshot()
                if status["ready"] and not status["busy"] and not status["switching_policy"]:
                    with viewer.lock():
                        main_rgb, wrist_rgb = _render_policy_cameras(renderer, data, vopt)
                        state_8d = _extract_state_8d(obs)
                    worker.submit_predict(
                        RemoteInferenceReq(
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

            now = time.perf_counter()
            if action_queue and not success and (now - last_step_t) >= LIBERO_CONTROL_DT:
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
                        "(Press R to restart or N for next task)",
                        flush=True,
                    )

            if (now - last_hud_t) >= 0.1:
                hud = _build_hud_texts(
                    state=state,
                    suite_name=suite_name,
                    n_tasks=n_tasks,
                    task_language=task_language,
                    step_count=step_count,
                    queue_len=len(action_queue),
                    success=success,
                    status=worker.status_snapshot(),
                )
                with viewer.lock():
                    viewer.set_texts(hud)
                last_hud_t = now

            viewer.sync()
            sleep_dt = VIEWER_DT - (time.perf_counter() - loop_t0)
            if sleep_dt > 0:
                time.sleep(sleep_dt)
    finally:
        try:
            viewer.clear_texts()
        except Exception:
            pass
        viewer.close()
        deadline = time.perf_counter() + 2.0
        while viewer.is_running() and time.perf_counter() < deadline:
            time.sleep(0.02)
        renderer.close()
        env.close()
        worker.close()

    if reexec_args is not None:
        _reexec_for_scene(args, *reexec_args)
    else:
        print("[Interactive] Closed cleanly.", flush=True)


if __name__ == "__main__":
    main()
