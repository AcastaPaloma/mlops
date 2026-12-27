"""Locust 2,000-Agent Robot Fleet Load Generator for LoopOps.

Simulates up to 2,000 concurrent AI robot clients streaming LIBERO-Spatial observations
to the LoopOps Elastic-K Policy Server (`http://127.0.0.1:8000`).

Examples:
    # Interactive Locust Web UI (http://localhost:8089):
    uv run locust -f agents/locustfile.py --host http://127.0.0.1:8000

    # Headless 2,000-agent burst benchmark (60s):
    uv run locust -f agents/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 2000 -r 200 -t 60s
"""

from __future__ import annotations

import os
import random

from locust import FastHttpUser, between, task


class RobotFleetAgent(FastHttpUser):
    """One simulated Franka robot arm querying the policy server (chunked control ~0.2 Hz)."""

    # 2,000 concurrent robot arms each replanning a 16-step action chunk every ~5-10s
    # -> ~250-350 req/s steady concurrent fleet traffic!
    wait_time = between(4.0, 8.0)
    connection_timeout = 30.0
    network_timeout = 30.0

    def on_start(self) -> None:
        self.requested_k = int(os.getenv("LOOPOPS_REQUESTED_K", "8"))
        self.drift_sigma = float(os.getenv("LOOPOPS_DRIFT_SIGMA", "0.0"))
        self.early_exit = os.getenv("LOOPOPS_EARLY_EXIT")
        self.early_exit_val = float(self.early_exit) if self.early_exit else None

    @task
    def step_policy(self) -> None:
        payload: dict = {
            "sample_idx": random.randint(0, 305),
            "requested_k": self.requested_k,
        }
        if self.early_exit_val is not None:
            payload["early_exit_threshold"] = self.early_exit_val
        if self.drift_sigma > 0.0:
            payload["drift_sigma"] = self.drift_sigma

        self.client.post("/predict_cached", json=payload, name="/predict_cached")
