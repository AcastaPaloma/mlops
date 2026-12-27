"""FastAPI + Ray Serve production endpoint for LoopOps Elastic-K policy serving.

Run locally with uvicorn (fastest single-node M5 Pro mode):
    uv run uvicorn loopops.serve.app:fastapi_app --host 0.0.0.0 --port 8000

Or run under Ray Serve:
    uv run serve run loopops.serve.app:ray_app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from ray import serve

from loopops.serve.engine import ElasticLoopEngine

_ENGINE: ElasticLoopEngine | None = None


def get_engine() -> ElasticLoopEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ElasticLoopEngine(
            prod_checkpoint=os.getenv(
                "LOOPOPS_PROD_CKPT", "checkpoints/looped_10tasks-v2-glm-ouro/best.pt"
            ),
            canary_checkpoint=os.getenv(
                "LOOPOPS_CANARY_CKPT", "checkpoints/static_10tasks-v1/best.pt"
            ),
            cache_dir=os.getenv("LOOPOPS_CACHE_DIR", "data/cached/libero_spatial"),
            sla_ms=float(os.getenv("LOOPOPS_SLA_MS", "50.0")),
            elastic_k_enabled=os.getenv("LOOPOPS_ELASTIC_K", "1") == "1",
            canary_ratio=float(os.getenv("LOOPOPS_CANARY_RATIO", "0.0")),
            shadow_enabled=os.getenv("LOOPOPS_SHADOW", "0") == "1",
        )
    return _ENGINE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine = get_engine()
    engine.start()
    yield
    await engine.stop()


fastapi_app = FastAPI(title="LoopOps Elastic-K Policy Server", lifespan=lifespan)


class CachedPredictRequest(BaseModel):
    sample_idx: int = Field(default=0, ge=0)
    requested_k: int = Field(default=8, ge=1, le=16)
    early_exit_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    drift_sigma: float | None = Field(default=None, ge=0.0, le=10.0)


class RuntimeConfigUpdate(BaseModel):
    elastic_k_enabled: bool | None = None
    sla_ms: float | None = Field(default=None, gt=1.0)
    canary_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    shadow_enabled: bool | None = None
    global_drift_sigma: float | None = Field(default=None, ge=0.0, le=10.0)


@fastapi_app.get("/health")
async def health() -> dict:
    eng = get_engine()
    return {
        "status": "ok",
        "device": eng.device.type,
        "prod_model": eng.prod_type,
        "canary_model": eng.canary_type,
        "elastic_k_enabled": eng.controller.enabled,
        "k_cap": eng.controller.k_cap,
        "sla_ms": eng.controller.sla_ms,
        "drift_alarm": eng.drift.alarm_active,
        "prelude_mmd": round(eng.drift.last_mmd, 5),
        "mean_k": round(eng.drift.last_mean_k, 3),
    }


@fastapi_app.post("/predict_cached")
async def predict_cached(req: CachedPredictRequest) -> dict:
    eng = get_engine()
    if eng.val_ds is None:
        raise HTTPException(status_code=503, detail="No cached validation dataset loaded")
    idx = req.sample_idx % len(eng.val_ds)
    vlm = eng.val_ds.vlm_features[idx].float()
    state = eng.val_ds.state[idx].float()

    sigma = req.drift_sigma if req.drift_sigma is not None else eng.global_drift_sigma
    if sigma > 0.0:
        vlm = vlm + torch.randn_like(vlm) * sigma

    return await eng.predict(
        vlm_features=vlm,
        state=state,
        requested_k=req.requested_k,
        early_exit_threshold=req.early_exit_threshold,
    )


@fastapi_app.post("/config")
async def update_config(cfg: RuntimeConfigUpdate) -> dict:
    """Live runtime control plane: toggle elastic-K, canary split, shadow mode, or drift."""
    eng = get_engine()
    if cfg.elastic_k_enabled is not None:
        eng.controller.enabled = cfg.elastic_k_enabled
    if cfg.sla_ms is not None:
        eng.controller.sla_ms = cfg.sla_ms
    if cfg.canary_ratio is not None:
        eng.canary_ratio = cfg.canary_ratio
    if cfg.shadow_enabled is not None:
        eng.shadow_enabled = cfg.shadow_enabled
    if cfg.global_drift_sigma is not None:
        eng.global_drift_sigma = cfg.global_drift_sigma
    return await health()


@fastapi_app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@serve.deployment(name="loopops-policy-server", num_replicas=1)
@serve.ingress(fastapi_app)
class LoopOpsRayDeployment:
    pass


ray_app = LoopOpsRayDeployment.bind()
