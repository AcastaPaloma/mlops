"""Standalone FastAPI VLA inference server for real-time 3D MuJoCo control.

Decouples PyTorch MPS/CUDA (`Molmo3-4B` + Action Expert) from macOS `mjpython`'s OpenGL/AppKit
process so:
  - `Molmo3-4B` loads directly to MPS in ~8s and runs at ~550ms/chunk (>1x real-time!)
  - Switching policies (`POST /switch_policy`) takes ~30ms with zero VLM reload
  - Switching LIBERO tasks/suites in the 3D viewer never reloads `Molmo3-4B` or crashes AppKit

Run directly:
    uv run python -m loopops.sim.vla_server --port 8765
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from loopops.sim.async_policy import MolmoVLMBackend, get_device
from loopops.sim.policy_registry import (
    PolicyEntry,
    build_policy_entry,
    discover_policies,
    load_policy_and_stats,
    resolve_policy_selection,
)

VLMEncoderFn = Callable[[np.ndarray, np.ndarray, str, int], torch.Tensor]


def encode_rgb_b64(img: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB image to JPEG base64 (~8 KB, <1 ms)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_rgb_b64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class PredictPayload(BaseModel):
    main_rgb_b64: str
    wrist_rgb_b64: str
    state_8d: list[float] = Field(..., min_length=6, max_length=16)
    task_language: str
    num_loops: int = Field(default=4, ge=1, le=16)
    replan_steps: int = Field(default=12, ge=1, le=16)
    early_exit_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class PredictStatePayload(BaseModel):
    """Render agentview + wrist offscreen inside the server from MuJoCo qpos/qvel.

    Avoids running CGL `mujoco.Renderer` inside macOS `mjpython` (which conflicts with
    `NSOpenGLView` and turns the 3D window solid red / deadlocks).
    """

    suite_name: str
    task_id: int = Field(..., ge=0)
    qpos: list[float]
    qvel: list[float]
    state_8d: list[float] = Field(..., min_length=6, max_length=16)
    task_language: str
    num_loops: int = Field(default=4, ge=1, le=16)
    replan_steps: int = Field(default=12, ge=1, le=16)
    early_exit_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class SwitchPolicyPayload(BaseModel):
    policy: str


CameraRenderFn = Callable[[str, int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class ShadowCameraRenderer:
    """Dedicated single-thread offscreen MuJoCo renderer for LIBERO scenes.

    Keeping all CGL context creation and rendering on one dedicated OS thread guarantees
    thread-safety under FastAPI's AnyIO worker pool and keeps OpenGL 100% isolated from
    `mjpython`'s interactive 3D window.
    """

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self._req_q: queue.Queue[
            tuple[str, int, np.ndarray, np.ndarray, queue.Queue[Any]] | None
        ] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="shadow-cgl-renderer", daemon=True
        )
        self._thread.start()

    def render(
        self,
        suite_name: str,
        task_id: int,
        qpos: np.ndarray,
        qvel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        reply_q: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._req_q.put((suite_name, task_id, qpos, qvel, reply_q))
        ok, payload = reply_q.get(timeout=30.0)
        if not ok:
            raise RuntimeError(f"Shadow render failed: {payload}")
        return payload

    def _run(self) -> None:
        import mujoco
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv

        cur_key: tuple[str, int] | None = None
        env: Any = None
        renderer: Any = None
        vopt = mujoco.MjvOption()
        vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]

        try:
            while True:
                item = self._req_q.get()
                if item is None:
                    break
                suite_name, task_id, qpos, qvel, reply_q = item
                try:
                    key = (suite_name, task_id)
                    if key != cur_key:
                        if renderer is not None:
                            renderer.close()
                            renderer = None
                        if env is not None:
                            env.close()
                            env = None
                        suite = benchmark.get_benchmark_dict()[suite_name]()
                        task = suite.get_task(task_id % suite.get_num_tasks())
                        bddl = os.path.join(
                            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
                        )
                        env = ControlEnv(
                            bddl_file_name=bddl,
                            has_renderer=False,
                            has_offscreen_renderer=False,
                            use_camera_obs=False,
                        )
                        env.seed(0)
                        env.reset()
                        renderer = mujoco.Renderer(
                            env.sim.model._model, height=self.size, width=self.size
                        )
                        cur_key = key

                    m = env.sim.model._model
                    d = env.sim.data._data
                    if len(qpos) == len(d.qpos):
                        d.qpos[:] = qpos
                    if len(qvel) == len(d.qvel):
                        d.qvel[:] = qvel
                    mujoco.mj_forward(m, d)

                    renderer.update_scene(d, camera="agentview", scene_option=vopt)
                    main_rgb = renderer.render()[:, ::-1].copy()
                    renderer.update_scene(d, camera="robot0_eye_in_hand", scene_option=vopt)
                    wrist_rgb = renderer.render()[:, ::-1].copy()
                    reply_q.put((True, (main_rgb, wrist_rgb)))
                except Exception as exc:
                    reply_q.put((False, exc))
        finally:
            if renderer is not None:
                renderer.close()
            if env is not None:
                env.close()


class VLARuntime:
    """Thread-safe resident `Molmo3-4B` + hot-swappable Action Expert runtime."""

    def __init__(
        self,
        entries: list[PolicyEntry],
        initial_idx: int = 0,
        device: torch.device | None = None,
        vlm_encoder: VLMEncoderFn | None = None,
        camera_renderer: CameraRenderFn | None = None,
        preload_vlm: bool = True,
    ) -> None:
        if not entries:
            raise ValueError("VLARuntime requires at least one PolicyEntry.")
        self.entries = entries
        self.device = device or get_device()
        self._backend = None if vlm_encoder is not None else MolmoVLMBackend(self.device)
        self._vlm_encoder: VLMEncoderFn = (
            vlm_encoder if vlm_encoder is not None else self._backend.encode  # type: ignore[union-attr]
        )
        self._shadow_renderer = None if camera_renderer is not None else ShadowCameraRenderer()
        self._camera_renderer: CameraRenderFn = (
            camera_renderer
            if camera_renderer is not None
            else self._shadow_renderer.render  # type: ignore[union-attr]
        )

        self._gpu_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._active_idx = initial_idx
        self._policy: torch.nn.Module | None = None
        self._stats: dict[str, Any] | None = None

        self._ready = False
        self._loading_stage = "Initializing..."
        self._last_vlm_ms = 0.0
        self._last_policy_ms = 0.0
        self._last_loops = entries[initial_idx].default_num_loops
        self._last_halt = 1.0
        self._last_error: str | None = None
        self._requests_completed = 0

        if preload_vlm and self._backend is not None:
            t = threading.Thread(target=self._init_models, name="vla-init", daemon=True)
            t.start()
        else:
            self._init_models()

    def _set_stage(self, msg: str) -> None:
        with self._meta_lock:
            self._loading_stage = msg
        print(f"[VLAServer] {msg}", flush=True)

    def _init_models(self) -> None:
        try:
            with self._gpu_lock:
                entry = self.entries[self._active_idx]
                self._set_stage(f"Loading policy {entry.name}...")
                self._policy, self._stats = load_policy_and_stats(entry, self.device)
                if self._backend is not None:
                    self._backend.load(on_stage=self._set_stage)
                    self._set_stage("Warming up MPS/CUDA shaders...")
                    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
                    _ = self._backend.encode(
                        dummy, dummy, "warmup", int(self._stats["n_vlm_tokens"])
                    )
                    if self.device.type == "mps":
                        torch.mps.synchronize()
                    elif self.device.type == "cuda":
                        torch.cuda.synchronize()
            with self._meta_lock:
                self._ready = True
                self._loading_stage = "Ready"
                self._last_error = None
            print("[VLAServer] READY for real-time 3D inference!", flush=True)
        except Exception as exc:
            with self._meta_lock:
                self._ready = False
                self._last_error = str(exc)
                self._loading_stage = f"Error: {exc}"
            print(f"[VLAServer] INIT FAILED: {exc}", flush=True)

    def _serialize_entry(self, idx: int, entry: PolicyEntry) -> dict[str, Any]:
        return {
            "index": idx,
            "name": entry.name,
            "short_label": entry.short_label,
            "model_type": entry.model_type,
            "params_m": round(entry.params_m, 2),
            "default_suite": entry.default_suite,
            "default_num_loops": entry.default_num_loops,
            "stats_dir": entry.stats_path.parent.name,
        }

    def health(self) -> dict[str, Any]:
        with self._meta_lock:
            active = self.entries[self._active_idx]
            return {
                "ready": self._ready,
                "device": self.device.type,
                "loading_stage": self._loading_stage,
                "active_index": self._active_idx,
                "active_policy": self._serialize_entry(self._active_idx, active),
                "policies": [self._serialize_entry(i, e) for i, e in enumerate(self.entries)],
                "last_vlm_ms": self._last_vlm_ms,
                "last_policy_ms": self._last_policy_ms,
                "last_loops": self._last_loops,
                "last_halt": self._last_halt,
                "last_error": self._last_error,
                "requests_completed": self._requests_completed,
            }

    def switch_policy(self, selector: str) -> dict[str, Any]:
        idx = resolve_policy_selection(self.entries, selector)
        entry = self.entries[idx]
        with self._gpu_lock:
            policy, stats = load_policy_and_stats(entry, self.device)
            self._policy = policy
            self._stats = stats
        with self._meta_lock:
            self._active_idx = idx
            self._last_loops = entry.default_num_loops
            self._last_error = None
        print(f"[VLAServer] Switched active policy -> {entry.short_label}", flush=True)
        return self._serialize_entry(idx, entry)

    def predict(self, payload: PredictPayload) -> dict[str, Any]:
        main_rgb = decode_rgb_b64(payload.main_rgb_b64)
        wrist_rgb = decode_rgb_b64(payload.wrist_rgb_b64)
        return self._predict_from_rgb(
            main_rgb=main_rgb,
            wrist_rgb=wrist_rgb,
            state_8d=np.asarray(payload.state_8d, dtype=np.float32),
            task_language=payload.task_language,
            num_loops=payload.num_loops,
            replan_steps=payload.replan_steps,
            early_exit_threshold=payload.early_exit_threshold,
        )

    def predict_from_state(self, payload: PredictStatePayload) -> dict[str, Any]:
        with self._meta_lock:
            if not self._ready:
                raise HTTPException(status_code=503, detail=self._loading_stage)
        qpos = np.asarray(payload.qpos, dtype=np.float64)
        qvel = np.asarray(payload.qvel, dtype=np.float64)
        main_rgb, wrist_rgb = self._camera_renderer(payload.suite_name, payload.task_id, qpos, qvel)
        return self._predict_from_rgb(
            main_rgb=main_rgb,
            wrist_rgb=wrist_rgb,
            state_8d=np.asarray(payload.state_8d, dtype=np.float32),
            task_language=payload.task_language,
            num_loops=payload.num_loops,
            replan_steps=payload.replan_steps,
            early_exit_threshold=payload.early_exit_threshold,
        )

    def _predict_from_rgb(
        self,
        main_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state_8d: np.ndarray,
        task_language: str,
        num_loops: int,
        replan_steps: int,
        early_exit_threshold: float | None,
    ) -> dict[str, Any]:
        with self._meta_lock:
            if not self._ready:
                raise HTTPException(status_code=503, detail=self._loading_stage)

        with self._gpu_lock:
            assert self._policy is not None and self._stats is not None
            entry = self.entries[self._active_idx]
            stats = self._stats

            t0 = time.perf_counter()
            vlm_feat = self._vlm_encoder(
                main_rgb,
                wrist_rgb,
                task_language,
                int(stats["n_vlm_tokens"]),
            ).to(self.device)
            if self.device.type == "mps":
                torch.mps.synchronize()
            elif self.device.type == "cuda":
                torch.cuda.synchronize()
            vlm_ms = (time.perf_counter() - t0) * 1000.0

            state_norm = (state_8d - stats["state_mean"]) / stats["state_std"]
            state_t = torch.from_numpy(state_norm.astype(np.float32)).unsqueeze(0).to(self.device)

            t1 = time.perf_counter()
            with torch.inference_mode():
                if entry.model_type == "looped":
                    pol_out = self._policy(
                        vlm_feat,
                        state_t,
                        num_loops=num_loops,
                        early_exit_threshold=early_exit_threshold,
                    )
                else:
                    pol_out = self._policy(vlm_feat, state_t)
            if self.device.type == "mps":
                torch.mps.synchronize()
            elif self.device.type == "cuda":
                torch.cuda.synchronize()
            policy_ms = (time.perf_counter() - t1) * 1000.0

            chunk_norm = pol_out.actions.squeeze(0).detach().cpu().numpy()
            chunk_raw = chunk_norm * stats["action_std"] + stats["action_mean"]
            chunk_raw = np.clip(chunk_raw, -1.0, 1.0)
            chunk_raw[:, -1] = np.where(chunk_raw[:, -1] >= 0.0, 1.0, -1.0)
            n_take = max(1, min(replan_steps, len(chunk_raw)))
            actions = chunk_raw[:n_take].astype(float).tolist()
            loops_executed = int(pol_out.loops_executed)
            halt_prob = float(pol_out.halt_probs[0, -1].item())

        with self._meta_lock:
            self._last_vlm_ms = vlm_ms
            self._last_policy_ms = policy_ms
            self._last_loops = loops_executed
            self._last_halt = halt_prob
            self._requests_completed += 1

        return {
            "actions": actions,
            "loops_executed": loops_executed,
            "halt_prob": halt_prob,
            "vlm_ms": vlm_ms,
            "policy_ms": policy_ms,
            "policy_name": entry.name,
            "model_type": entry.model_type,
        }


def create_vla_app(runtime: VLARuntime) -> FastAPI:
    app = FastAPI(title="LoopOps Real-Time VLA Inference Server", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return runtime.health()

    @app.post("/switch_policy")
    def switch_policy(req: SwitchPolicyPayload) -> dict[str, Any]:
        try:
            active = runtime.switch_policy(req.policy)
            return {"status": "ok", "active_policy": active}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/predict")
    def predict(req: PredictPayload) -> dict[str, Any]:
        return runtime.predict(req)

    @app.post("/predict_state")
    def predict_state(req: PredictStatePayload) -> dict[str, Any]:
        return runtime.predict_from_state(req)

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone LoopOps VLA inference server.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--policy", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--stats", type=str, default=None)
    p.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    p.add_argument("--data-root", type=str, default="data/cached")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints_dir = Path(args.checkpoints_dir)
    data_root = Path(args.data_root)
    entries = discover_policies(checkpoints_dir=checkpoints_dir, data_root=data_root)
    if args.checkpoint is not None:
        entries.insert(
            0,
            build_policy_entry(
                Path(args.checkpoint),
                data_root=data_root,
                stats_override=Path(args.stats) if args.stats else None,
            ),
        )
    if not entries:
        raise SystemExit(f"No checkpoints found in {checkpoints_dir.resolve()}.")

    idx = resolve_policy_selection(entries, args.policy)
    runtime = VLARuntime(entries=entries, initial_idx=idx, preload_vlm=True)
    app = create_vla_app(runtime)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
