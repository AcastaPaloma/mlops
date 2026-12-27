"""Elastic-K micro-batching inference engine with Shadow/Canary routing & Prometheus metrics."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from prometheus_client import Counter, Gauge, Histogram

from loopops.data.cached_dataset import CachedLiberoDataset
from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.serve.drift import OnlineDriftMonitor

# Prometheus metrics exported at /metrics
REQ_TOTAL = Counter(
    "loopops_requests_total",
    "Total policy inference requests",
    ["variant", "model", "status"],
)
REQ_LATENCY_MS = Histogram(
    "loopops_request_latency_ms",
    "End-to-end request latency in milliseconds",
    ["variant"],
    buckets=(5, 10, 15, 25, 35, 50, 75, 100, 150, 250, 500, 1000),
)
ELASTIC_K_CAP = Gauge("loopops_elastic_k_cap", "Live Elastic-K max loop cap")
INFLIGHT_REQS = Gauge("loopops_inflight_requests", "Concurrent in-flight requests")
MEAN_LOOPS = Gauge("loopops_mean_loops", "Sliding-window mean loops executed (K-bar)")
MEAN_HALT = Gauge("loopops_mean_halt_prob", "Sliding-window mean halt probability")
PRELUDE_MMD = Gauge("loopops_prelude_mmd_drift", "Online RBF MMD drift on prelude embeddings")
DRIFT_ALARM = Gauge("loopops_drift_alarm_active", "1 when drift alarm is active, else 0")
LAST_BATCH_SIZE = Gauge("loopops_last_batch_size", "Micro-batch size of last forward pass")
SHADOW_DELTA = Gauge(
    "loopops_shadow_action_l1_delta", "Action L1 divergence between shadow and prod models"
)


class ElasticKController:
    """Dynamically adjusts `k_cap` to hold p99 latency beneath the robot control SLA."""

    LADDER = (1, 2, 4, 8, 12)

    def __init__(
        self,
        sla_ms: float = 50.0,
        enabled: bool = True,
        initial_k: int = 8,
        cooldown_s: float = 0.5,
    ) -> None:
        self.sla_ms = sla_ms
        self.enabled = enabled
        self.cooldown_s = cooldown_s
        self._idx = self.LADDER.index(initial_k) if initial_k in self.LADDER else 2
        self._ewma_ms = sla_ms * 0.4
        self._last_change = 0.0
        ELASTIC_K_CAP.set(self.k_cap)

    @property
    def k_cap(self) -> int:
        return self.LADDER[self._idx] if self.enabled else self.LADDER[-1]

    def observe(self, latency_ms: float, queue_depth: int = 0) -> int:
        self._ewma_ms = 0.25 * latency_ms + 0.75 * self._ewma_ms
        now = time.monotonic()
        if self.enabled and (now - self._last_change) >= self.cooldown_s:
            if (self._ewma_ms > 0.85 * self.sla_ms or queue_depth >= 24) and self._idx > 0:
                self._idx -= 1
                self._last_change = now
            elif (
                self._ewma_ms < 0.50 * self.sla_ms
                and queue_depth < 8
                and self._idx < len(self.LADDER) - 1
            ):
                self._idx += 1
                self._last_change = now
        ELASTIC_K_CAP.set(self.k_cap)
        return self.k_cap


@dataclass
class _PendingRequest:
    vlm_features: torch.Tensor  # (N_vlm, D_vlm)
    state: torch.Tensor  # (S,)
    requested_k: int
    early_exit_threshold: float | None
    variant: str
    enqueued_at: float
    future: asyncio.Future


def _load_ckpt(path: Path, device: torch.device) -> tuple[torch.nn.Module, str, ActionExpertConfig]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mtype = ckpt["model_type"]
    cfg = ActionExpertConfig(**ckpt["config"])
    model = LoopedActionExpert(cfg) if mtype == "looped" else StaticActionBaseline(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), mtype, cfg


class ElasticLoopEngine:
    """Async micro-batching serving engine for LoopedActionExpert + Canary/Shadow models."""

    def __init__(
        self,
        prod_checkpoint: str | Path,
        canary_checkpoint: str | Path | None = None,
        cache_dir: str | Path | None = "data/cached/libero_spatial",
        sla_ms: float = 50.0,
        elastic_k_enabled: bool = True,
        canary_ratio: float = 0.0,
        shadow_enabled: bool = False,
        max_batch_size: int = 32,
        max_wait_ms: float = 6.0,
    ) -> None:
        self.device = (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )
        self.prod_model, self.prod_type, self.cfg = _load_ckpt(Path(prod_checkpoint), self.device)
        self.canary_model = None
        self.canary_type = "none"
        if canary_checkpoint and Path(canary_checkpoint).exists():
            self.canary_model, self.canary_type, _ = _load_ckpt(
                Path(canary_checkpoint), self.device
            )

        self.controller = ElasticKController(sla_ms=sla_ms, enabled=elastic_k_enabled)
        self.drift = OnlineDriftMonitor()
        self.canary_ratio = canary_ratio
        self.shadow_enabled = shadow_enabled
        self.global_drift_sigma: float = 0.0
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0

        # Preload validation samples for zero-JSON-overhead 2,000-agent load testing
        self.val_ds: CachedLiberoDataset | None = None
        if cache_dir and (Path(cache_dir) / "stats.json").exists():
            self.val_ds = CachedLiberoDataset(cache_dir, split="val")
            self._bootstrap_drift_reference()

        self._queue: asyncio.Queue[_PendingRequest] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._inflight = 0

    @torch.no_grad()
    def _bootstrap_drift_reference(self) -> None:
        if self.val_ds is None:
            return
        n = min(64, len(self.val_ds))
        vlm = self.val_ds.vlm_features[:n].to(self.device, dtype=torch.float32)
        st = self.val_ds.state[:n].to(self.device)
        out = (
            self.prod_model(vlm, st, num_loops=4)
            if self.prod_type == "looped"
            else self.prod_model(vlm, st)
        )
        pooled = out.prelude_hidden.mean(dim=1)
        self.drift.set_reference(pooled, baseline_k_mean=float(out.loops_executed))

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._batch_worker())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def predict(
        self,
        vlm_features: torch.Tensor,
        state: torch.Tensor,
        requested_k: int = 8,
        early_exit_threshold: float | None = None,
    ) -> dict:
        self.start()
        variant = (
            "canary"
            if (self.canary_model is not None and random.random() < self.canary_ratio)
            else "prod"
        )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        req = _PendingRequest(
            vlm_features=vlm_features,
            state=state,
            requested_k=requested_k,
            early_exit_threshold=early_exit_threshold,
            variant=variant,
            enqueued_at=time.perf_counter(),
            future=fut,
        )
        self._inflight += 1
        INFLIGHT_REQS.set(self._inflight)
        await self._queue.put(req)
        try:
            return await fut
        finally:
            self._inflight -= 1
            INFLIGHT_REQS.set(self._inflight)

    async def _batch_worker(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = time.perf_counter() + self.max_wait_s
            while len(batch) < self.max_batch_size:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=rem)
                    batch.append(nxt)
                except TimeoutError:
                    break

            try:
                await self._execute_microbatch(batch)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    def _run_gpu_batch(
        self,
        model: torch.nn.Module,
        mtype: str,
        variant: str,
        vlm_list: list[torch.Tensor],
        state_list: list[torch.Tensor],
        eff_k: int,
        ee_thresh: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float | None]:
        vlm_t = torch.stack(vlm_list, dim=0).to(self.device, dtype=torch.float32)
        state_t = torch.stack(state_list, dim=0).to(self.device)
        shadow_delta: float | None = None

        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=(self.device.type in {"mps", "cuda"}),
        ):
            if mtype == "looped":
                out = model(vlm_t, state_t, num_loops=eff_k, early_exit_threshold=ee_thresh)
            else:
                out = model(vlm_t, state_t)

            if self.shadow_enabled and variant == "prod" and self.canary_model is not None:
                shadow_out = (
                    self.canary_model(vlm_t, state_t, num_loops=eff_k)
                    if self.canary_type == "looped"
                    else self.canary_model(vlm_t, state_t)
                )
                shadow_delta = (
                    (shadow_out.actions.float() - out.actions.float()).abs().mean().item()
                )

        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

        return (
            out.actions.float().cpu(),
            out.halt_probs[:, -1].float().cpu(),
            out.prelude_hidden.mean(dim=1).float().cpu(),
            out.loops_executed,
            shadow_delta,
        )

    async def _execute_microbatch(self, batch: list[_PendingRequest]) -> None:
        LAST_BATCH_SIZE.set(len(batch))
        by_variant: dict[str, list[_PendingRequest]] = {}
        for req in batch:
            by_variant.setdefault(req.variant, []).append(req)

        for variant, items in by_variant.items():
            model = self.canary_model if variant == "canary" else self.prod_model
            mtype = self.canary_type if variant == "canary" else self.prod_type
            assert model is not None

            k_cap = self.controller.k_cap
            eff_k = min(max(r.requested_k for r in items), k_cap)
            ee_thresh = items[0].early_exit_threshold

            # Run GPU compute off the asyncio event loop so 2,000+ TCP sockets stay responsive!
            actions_cpu, halts_cpu, prelude_cpu, loops_exec, shadow_delta = (
                await asyncio.to_thread(
                    self._run_gpu_batch,
                    model,
                    mtype,
                    variant,
                    [r.vlm_features for r in items],
                    [r.state for r in items],
                    eff_k,
                    ee_thresh,
                )
            )
            if shadow_delta is not None:
                SHADOW_DELTA.set(shadow_delta)

            now = time.perf_counter()

            if variant == "prod":
                stats = self.drift.update(prelude_cpu, loops_exec, halts_cpu)
                MEAN_LOOPS.set(float(stats["mean_k"]))
                MEAN_HALT.set(float(stats["mean_halt"]))
                PRELUDE_MMD.set(float(stats["mmd"]))
                DRIFT_ALARM.set(1.0 if stats["alarm"] else 0.0)

            for i, req in enumerate(items):
                lat_ms = (now - req.enqueued_at) * 1000.0
                REQ_LATENCY_MS.labels(variant=variant).observe(lat_ms)
                REQ_TOTAL.labels(variant=variant, model=mtype, status="ok").inc()
                self.controller.observe(lat_ms, queue_depth=self._queue.qsize())
                if not req.future.done():
                    req.future.set_result(
                        {
                            "variant": variant,
                            "model": mtype,
                            "loops_executed": loops_exec,
                            "k_cap": k_cap,
                            "halt_prob": float(halts_cpu[i].item()),
                            "latency_ms": round(lat_ms, 2),
                            "action_first": [round(float(x), 4) for x in actions_cpu[i, 0]],
                        }
                    )
