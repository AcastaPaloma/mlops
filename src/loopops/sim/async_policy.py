"""Non-blocking background Molmo3-4B + Action Expert worker with live policy hot-swap."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from loopops.sim.policy_registry import PolicyEntry, load_policy_and_stats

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
    """Build the 8D Franka proprioception vector matching LIBERO training stats."""
    eef_pos = obs["robot0_eef_pos"].astype(np.float32)
    eef_aa = quat2axisangle(obs["robot0_eef_quat"])
    gripper = obs["robot0_gripper_qpos"].astype(np.float32)
    return np.concatenate([eef_pos, eef_aa, gripper], axis=0)


def compress_or_pad_tokens(hidden: torch.Tensor, target_tokens: int) -> torch.Tensor:
    """Adaptive average-pool or zero-pad VLM sequence length to `target_tokens`."""
    bsz, seq_len, dim = hidden.shape
    if seq_len == target_tokens:
        return hidden
    if seq_len > target_tokens:
        pooled = F.adaptive_avg_pool1d(
            hidden.float().transpose(1, 2), target_tokens
        ).transpose(1, 2)
        return pooled.to(hidden.dtype)
    pad = torch.zeros(
        bsz, target_tokens - seq_len, dim, device=hidden.device, dtype=hidden.dtype
    )
    return torch.cat([hidden, pad], dim=1)


class MolmoVLMBackend:
    """Lazy-loaded `allenai/Molmo3-4B` encoder kept resident across policy swaps."""

    def __init__(self, device: torch.device, model_id: str = MODEL_ID) -> None:
        self.device = device
        self.model_id = model_id
        self._processor: Any = None
        self._vlm: Any = None

    def load(self, on_stage: Callable[[str], None] | None = None) -> None:
        if self._vlm is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.bfloat16 if self.device.type in {"mps", "cuda"} else torch.float32
        if on_stage is not None:
            on_stage(f"Loading Molmo3-4B directly to {self.device.type.upper()}...")
        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        if self.device.type in {"mps", "cuda"}:
            self._vlm = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                dtype=dtype,
                trust_remote_code=True,
                device_map=self.device.type,
            ).eval()
        else:
            self._vlm = (
                AutoModelForImageTextToText.from_pretrained(
                    self.model_id, dtype=dtype, trust_remote_code=True
                )
                .to(self.device)
                .eval()
            )
        if on_stage is not None:
            on_stage("Molmo3-4B ready")

    def encode(
        self,
        main_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        prompt: str,
        n_vlm_tokens: int,
    ) -> torch.Tensor:
        if self._vlm is None:
            self.load()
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
        enc = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in enc.items()}
        with torch.inference_mode():
            out = self._vlm(**inputs, output_hidden_states=True, use_cache=False)
            return compress_or_pad_tokens(out.hidden_states[-1], n_vlm_tokens).float()


@dataclass(frozen=True)
class InferenceRequest:
    generation_id: int
    main_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state_8d: np.ndarray
    task_language: str
    num_loops: int
    replan_steps: int
    early_exit_threshold: float | None = None


@dataclass(frozen=True)
class InferenceResult:
    generation_id: int
    actions: list[np.ndarray]
    loops_executed: int
    halt_prob: float
    vlm_ms: float
    policy_ms: float
    policy_name: str
    error: str | None = None


VLMEncoderFn = Callable[[np.ndarray, np.ndarray, str, int], torch.Tensor]


class AsyncPolicyWorker:
    """Runs VLM + Action Expert on a dedicated thread so the 3D viewer stays 60 FPS."""

    def __init__(
        self,
        initial_entry: PolicyEntry,
        device: torch.device | None = None,
        vlm_encoder: VLMEncoderFn | None = None,
        preload_vlm: bool = True,
    ) -> None:
        self.device = device or get_device()
        self._backend = None if vlm_encoder is not None else MolmoVLMBackend(self.device)
        self._vlm_encoder: VLMEncoderFn = (
            vlm_encoder if vlm_encoder is not None else self._backend.encode  # type: ignore[union-attr]
        )
        self._preload_vlm = preload_vlm and (self._backend is not None)

        self._lock = threading.Lock()
        self._cmd_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._res_q: queue.Queue[InferenceResult] = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()

        self._active_entry: PolicyEntry = initial_entry
        self._policy: torch.nn.Module | None = None
        self._stats: dict[str, Any] | None = None

        self._is_loading_vlm = self._preload_vlm
        self._loading_stage = "Starting worker..."
        self._is_switching_policy = True
        self._is_busy = False
        self._busy_since = 0.0
        self._last_vlm_ms = 0.0
        self._last_policy_ms = 0.0
        self._last_loops = initial_entry.default_num_loops
        self._last_halt = 1.0
        self._last_error: str | None = None
        self._requests_completed = 0

        self._thread = threading.Thread(
            target=self._run_loop, name="loopops-async-policy", daemon=True
        )
        self._thread.start()

    @property
    def is_ready(self) -> bool:
        return self._ready_event.is_set()

    @property
    def active_entry(self) -> PolicyEntry:
        with self._lock:
            return self._active_entry

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self._ready_event.is_set(),
                "loading_vlm": self._is_loading_vlm,
                "loading_stage": self._loading_stage,
                "switching_policy": self._is_switching_policy,
                "busy": self._is_busy,
                "busy_s": (time.perf_counter() - self._busy_since) if self._is_busy else 0.0,
                "policy_name": self._active_entry.name,
                "model_type": self._active_entry.model_type,
                "params_m": self._active_entry.params_m,
                "last_vlm_ms": self._last_vlm_ms,
                "last_policy_ms": self._last_policy_ms,
                "last_loops": self._last_loops,
                "last_halt": self._last_halt,
                "last_error": self._last_error,
                "requests_completed": self._requests_completed,
            }

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        return self._ready_event.wait(timeout=timeout)

    def submit(self, req: InferenceRequest) -> bool:
        """Queue an inference request if the worker is ready and idle."""
        with self._lock:
            if (
                not self._ready_event.is_set()
                or self._is_busy
                or self._is_switching_policy
                or self._is_loading_vlm
            ):
                return False
            self._is_busy = True
            self._busy_since = time.perf_counter()
        self._cmd_q.put(("infer", req))
        return True

    def request_policy_switch(self, entry: PolicyEntry) -> None:
        """Hot-swap the active policy checkpoint without reloading Molmo3-4B."""
        with self._lock:
            self._is_switching_policy = True
            self._last_error = None
        # Drain any stale results immediately.
        while not self._res_q.empty():
            try:
                self._res_q.get_nowait()
            except queue.Empty:
                break
        self._cmd_q.put(("switch", entry))

    def poll_result(self, expected_generation_id: int) -> InferenceResult | None:
        """Return latest matching result, discarding stale generations from resets/swaps."""
        latest: InferenceResult | None = None
        while True:
            try:
                item = self._res_q.get_nowait()
            except queue.Empty:
                break
            if item.generation_id == expected_generation_id:
                latest = item
        return latest

    def close(self) -> None:
        self._stop_event.set()
        self._cmd_q.put(("stop", None))
        self._thread.join(timeout=3.0)

    def _load_entry_on_worker(self, entry: PolicyEntry) -> None:
        policy, stats = load_policy_and_stats(entry, self.device)
        self._policy = policy
        self._stats = stats
        with self._lock:
            self._active_entry = entry
            self._last_loops = entry.default_num_loops
            self._is_switching_policy = False

    def _set_stage(self, msg: str) -> None:
        with self._lock:
            self._loading_stage = msg
        print(f"[AsyncPolicy] {msg}", flush=True)

    def _run_loop(self) -> None:
        try:
            self._set_stage(f"Loading policy {self._active_entry.name}...")
            self._load_entry_on_worker(self._active_entry)
            if self._preload_vlm and self._backend is not None:
                self._backend.load(on_stage=self._set_stage)
            with self._lock:
                self._is_loading_vlm = False
                self._loading_stage = "Ready"
            print("[AsyncPolicy] READY! Press I in the 3D window to start inference.", flush=True)
            self._ready_event.set()
        except Exception as exc:
            with self._lock:
                self._is_loading_vlm = False
                self._is_switching_policy = False
                self._last_error = f"Init failed: {exc}"
            self._ready_event.set()
            return

        while not self._stop_event.is_set():
            try:
                cmd, payload = self._cmd_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if cmd == "stop":
                break

            if cmd == "switch":
                try:
                    self._load_entry_on_worker(payload)
                except Exception as exc:
                    with self._lock:
                        self._is_switching_policy = False
                        self._last_error = f"Policy switch failed: {exc}"
                continue

            if cmd == "infer":
                req: InferenceRequest = payload
                try:
                    res = self._execute_inference(req)
                    self._res_q.put(res)
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    self._res_q.put(
                        InferenceResult(
                            generation_id=req.generation_id,
                            actions=[],
                            loops_executed=0,
                            halt_prob=0.0,
                            vlm_ms=0.0,
                            policy_ms=0.0,
                            policy_name=self.active_entry.name,
                            error=str(exc),
                        )
                    )
                finally:
                    with self._lock:
                        self._is_busy = False

    def _execute_inference(self, req: InferenceRequest) -> InferenceResult:
        assert self._policy is not None and self._stats is not None
        entry = self.active_entry
        stats = self._stats

        t0 = time.perf_counter()
        vlm_feat = self._vlm_encoder(
            req.main_rgb,
            req.wrist_rgb,
            req.task_language,
            int(stats["n_vlm_tokens"]),
        ).to(self.device)
        vlm_ms = (time.perf_counter() - t0) * 1000.0

        state_norm = (req.state_8d - stats["state_mean"]) / stats["state_std"]
        state_t = torch.from_numpy(state_norm.astype(np.float32)).unsqueeze(0).to(self.device)

        t1 = time.perf_counter()
        with torch.inference_mode():
            if entry.model_type == "looped":
                pol_out = self._policy(
                    vlm_feat,
                    state_t,
                    num_loops=req.num_loops,
                    early_exit_threshold=req.early_exit_threshold,
                )
            else:
                pol_out = self._policy(vlm_feat, state_t)
        policy_ms = (time.perf_counter() - t1) * 1000.0

        chunk_norm = pol_out.actions.squeeze(0).detach().cpu().numpy()
        chunk_raw = chunk_norm * stats["action_std"] + stats["action_mean"]
        chunk_raw = np.clip(chunk_raw, -1.0, 1.0)
        chunk_raw[:, -1] = np.where(chunk_raw[:, -1] >= 0.0, 1.0, -1.0)

        n_take = max(1, min(req.replan_steps, len(chunk_raw)))
        actions = [chunk_raw[i].astype(np.float32) for i in range(n_take)]
        loops_executed = int(pol_out.loops_executed)
        halt_prob = float(pol_out.halt_probs[0, -1].item())

        with self._lock:
            self._last_vlm_ms = vlm_ms
            self._last_policy_ms = policy_ms
            self._last_loops = loops_executed
            self._last_halt = halt_prob
            self._last_error = None
            self._requests_completed += 1

        return InferenceResult(
            generation_id=req.generation_id,
            actions=actions,
            loops_executed=loops_executed,
            halt_prob=halt_prob,
            vlm_ms=vlm_ms,
            policy_ms=policy_ms,
            policy_name=entry.name,
        )
