"""Unit tests for AsyncPolicyWorker: non-blocking dispatch, stale discard, live swap."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from loopops.model import ActionExpertConfig, LoopedActionExpert, StaticActionBaseline
from loopops.sim import (
    AsyncPolicyWorker,
    InferenceRequest,
    build_policy_entry,
)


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


def test_async_worker_infer_discard_stale_and_hot_swap(tmp_path: Path) -> None:
    looped_entry = _make_entry(tmp_path, "cl_looped_replay-25pct", "looped")
    static_entry = _make_entry(tmp_path, "static_432ep-v1", "static")

    def fake_vlm(
        _main: np.ndarray, _wrist: np.ndarray, _prompt: str, n_tokens: int
    ) -> torch.Tensor:
        time.sleep(0.03)
        return torch.zeros((1, n_tokens, 128), dtype=torch.float32)

    worker = AsyncPolicyWorker(
        initial_entry=looped_entry,
        device=torch.device("cpu"),
        vlm_encoder=fake_vlm,
        preload_vlm=False,
    )
    try:
        assert worker.wait_until_ready(timeout=5.0)
        dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
        dummy_state = np.zeros(8, dtype=np.float32)

        req1 = InferenceRequest(
            generation_id=1,
            main_rgb=dummy_img,
            wrist_rgb=dummy_img,
            state_8d=dummy_state,
            task_language="pick up bowl",
            num_loops=3,
            replan_steps=4,
        )
        assert worker.submit(req1) is True
        # Duplicate submit while busy is rejected cleanly (non-blocking)
        assert worker.submit(req1) is False

        # Wait for result
        res = None
        deadline = time.time() + 5.0
        while res is None and time.time() < deadline:
            res = worker.poll_result(expected_generation_id=1)
            time.sleep(0.01)

        assert res is not None
        assert res.error is None
        assert res.policy_name == "cl_looped_replay-25pct"
        assert res.loops_executed == 3
        assert len(res.actions) == 4
        assert res.actions[0].shape == (7,)
        assert res.actions[0][-1] in (-1.0, 1.0)

        # Submit generation 2, then poll expecting generation 3 -> stale dropped
        req2 = InferenceRequest(
            generation_id=2,
            main_rgb=dummy_img,
            wrist_rgb=dummy_img,
            state_8d=dummy_state,
            task_language="pick up bowl",
            num_loops=2,
            replan_steps=2,
        )
        assert worker.submit(req2) is True
        time.sleep(0.08)
        assert worker.poll_result(expected_generation_id=3) is None

        # Hot-swap to static policy without restarting worker
        worker.request_policy_switch(static_entry)
        deadline = time.time() + 5.0
        while worker.status_snapshot()["switching_policy"] and time.time() < deadline:
            time.sleep(0.01)
        assert worker.active_entry.name == "static_432ep-v1"

        req3 = InferenceRequest(
            generation_id=4,
            main_rgb=dummy_img,
            wrist_rgb=dummy_img,
            state_8d=dummy_state,
            task_language="pick up bowl",
            num_loops=4,
            replan_steps=3,
        )
        assert worker.submit(req3) is True
        res3 = None
        deadline = time.time() + 5.0
        while res3 is None and time.time() < deadline:
            res3 = worker.poll_result(expected_generation_id=4)
            time.sleep(0.01)
        assert res3 is not None
        assert res3.policy_name == "static_432ep-v1"
        assert res3.loops_executed == 1
        assert len(res3.actions) == 3
    finally:
        worker.close()
