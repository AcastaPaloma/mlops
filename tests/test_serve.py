"""Unit tests for Phase 4 serving components: OnlineDriftMonitor & ElasticKController."""

from __future__ import annotations

import torch

from loopops.serve.drift import OnlineDriftMonitor
from loopops.serve.engine import ElasticKController


def test_online_drift_monitor_detects_shift() -> None:
    torch.manual_seed(0)
    mon = OnlineDriftMonitor(window_size=64, mmd_threshold=0.05, k_delta_threshold=1.5)
    clean_ref = torch.randn(64, 32)
    mon.set_reference(clean_ref, baseline_k_mean=4.0)

    # In-distribution batch -> low MMD, no alarm
    in_dist = mon.update(torch.randn(32, 32), loops_executed=4, halt_probs=torch.full((32,), 0.85))
    assert in_dist["mmd"] < 0.05
    assert in_dist["alarm"] is False

    # Shifted distribution + elevated loop count -> alarm triggers!
    shifted = torch.randn(64, 32) + 3.0
    out_dist = mon.update(shifted, loops_executed=8, halt_probs=torch.full((64,), 0.35))
    assert out_dist["mmd"] > 0.05
    assert out_dist["alarm"] is True


def test_elastic_k_controller_sheds_and_recovers() -> None:
    ctrl = ElasticKController(sla_ms=50.0, enabled=True, initial_k=8, cooldown_s=0.0)
    assert ctrl.k_cap == 8

    # Repeatedly exceed SLA -> smoothly sheds down toward K=1
    for _ in range(10):
        ctrl.observe(latency_ms=80.0, queue_depth=30)
    assert ctrl.k_cap < 8

    # Latency recovers well below SLA -> steps back up
    low_k = ctrl.k_cap
    for _ in range(25):
        ctrl.observe(latency_ms=10.0, queue_depth=0)
    assert ctrl.k_cap > low_k
