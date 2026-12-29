"""Tests for standalone FastAPI VLA inference server."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.sim.policy_registry import build_policy_entry
from loopops.sim.vla_server import VLARuntime, create_vla_app, encode_rgb_b64


def _make_entry(tmp_path: Path, name: str, model_type: str):
    cfg = ActionExpertConfig.tiny()
    model = LoopedActionExpert(cfg) if model_type == "looped" else StaticActionBaseline(cfg)
    ckpt_path = tmp_path / "checkpoints" / name / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": model_type,
            "config": cfg.__dict__,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    stats_path = tmp_path / "stats.json"
    if not stats_path.exists():
        stats_path.write_text(
            json.dumps(
                {
                    "n_vlm_tokens": 16,
                    "state_mean": [0.0] * 8,
                    "state_std": [1.0] * 8,
                    "action_mean": [0.0] * 7,
                    "action_std": [1.0] * 7,
                }
            )
        )
    return build_policy_entry(ckpt_path, stats_override=stats_path)


def test_vla_server_health_predict_and_hot_swap(tmp_path: Path) -> None:
    e0 = _make_entry(tmp_path, "cl_looped_replay-25pct", "looped")
    e1 = _make_entry(tmp_path, "static_432ep-v1", "static")

    def fake_vlm(_m: np.ndarray, _w: np.ndarray, _p: str, n_tokens: int) -> torch.Tensor:
        return torch.zeros((1, n_tokens, 128), dtype=torch.float32)

    def fake_cam(_s: str, _t: int, _q: np.ndarray, _v: np.ndarray):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        return img, img

    runtime = VLARuntime(
        entries=[e0, e1],
        initial_idx=0,
        device=torch.device("cpu"),
        vlm_encoder=fake_vlm,
        camera_renderer=fake_cam,
        preload_vlm=False,
    )
    client = TestClient(create_vla_app(runtime))

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["ready"] is True
    assert body["active_policy"]["name"] == "cl_looped_replay-25pct"
    assert len(body["policies"]) == 2

    img_b64 = encode_rgb_b64(np.zeros((32, 32, 3), dtype=np.uint8))
    r1 = client.post(
        "/predict",
        json={
            "main_rgb_b64": img_b64,
            "wrist_rgb_b64": img_b64,
            "state_8d": [0.0] * 8,
            "task_language": "pick up bowl",
            "num_loops": 3,
            "replan_steps": 4,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["policy_name"] == "cl_looped_replay-25pct"
    assert d1["loops_executed"] == 3
    assert len(d1["actions"]) == 4

    rs = client.post(
        "/predict_state",
        json={
            "suite_name": "libero_spatial",
            "task_id": 0,
            "qpos": [0.0] * 10,
            "qvel": [0.0] * 10,
            "state_8d": [0.0] * 8,
            "task_language": "pick up bowl",
            "num_loops": 2,
            "replan_steps": 3,
        },
    )
    assert rs.status_code == 200
    assert rs.json()["loops_executed"] == 2
    assert len(rs.json()["actions"]) == 3

    sw = client.post("/switch_policy", json={"policy": "static_432ep-v1"})
    assert sw.status_code == 200
    assert sw.json()["active_policy"]["name"] == "static_432ep-v1"

    r2 = client.post(
        "/predict",
        json={
            "main_rgb_b64": img_b64,
            "wrist_rgb_b64": img_b64,
            "state_8d": [0.0] * 8,
            "task_language": "pick up bowl",
            "num_loops": 4,
            "replan_steps": 3,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["policy_name"] == "static_432ep-v1"
    assert d2["loops_executed"] == 1
    assert len(d2["actions"]) == 3
