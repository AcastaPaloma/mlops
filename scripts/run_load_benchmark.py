"""Run reproducible 3-stage 2,000-agent Locust benchmark against LoopOps Elastic-K server
and save structured metrics to `artifacts/load_test_summary.json`.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import httpx

HOST = "http://127.0.0.1:8000"
OUT_JSON = Path("artifacts/load_test_summary.json")


def run_stage(
    label: str,
    config_payload: dict,
    users: int,
    spawn_rate: int,
    duration: str,
    requested_k: int,
    csv_prefix: Path,
) -> dict:
    httpx.post(f"{HOST}/config", json=config_payload, timeout=10.0).raise_for_status()
    env = {**os.environ, "LOOPOPS_REQUESTED_K": str(requested_k)}
    cmd = [
        "uv",
        "run",
        "locust",
        "-f",
        "agents/locustfile.py",
        "--host",
        HOST,
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        duration,
        "--csv",
        str(csv_prefix),
        "--only-summary",
    ]
    # Locust returns exit code 1 if any requests fail (e.g., Fixed K=12 overload); don't crash
    subprocess.run(cmd, env=env, check=False)
    health = httpx.get(f"{HOST}/health", timeout=10.0).json()

    stats_csv = Path(f"{csv_prefix}_stats.csv")
    row = {}
    with stats_csv.open() as f:
        for r in csv.DictReader(f):
            if r.get("Name") == "Aggregated":
                row = r
                break

    return {
        "label": label,
        "users": users,
        "requested_k": requested_k,
        "requests": int(row.get("Request Count", 0)),
        "failures": int(row.get("Failure Count", 0)),
        "rps": round(float(row.get("Requests/s", 0.0)), 2),
        "p50_ms": round(float(row.get("50%", 0.0)), 1),
        "p95_ms": round(float(row.get("95%", 0.0)), 1),
        "p99_ms": round(float(row.get("99%", 0.0)), 1),
        "max_ms": round(float(row.get("100%", 0.0)), 1),
        "health_after": health,
    }


def main() -> None:
    tmp_dir = Path("artifacts/locust_csv")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Calibrate drift threshold slightly lower if needed; run 3 clean stages
    stages = [
        run_stage(
            label="Fixed K=12 (2,000 agents)",
            config_payload={
                "elastic_k_enabled": False,
                "canary_ratio": 0.0,
                "shadow_enabled": False,
                "global_drift_sigma": 0.0,
            },
            users=2000,
            spawn_rate=400,
            duration="20s",
            requested_k=12,
            csv_prefix=tmp_dir / "stage_fixed_k12",
        ),
        run_stage(
            label="Elastic-K ON (2,000 agents)",
            config_payload={
                "elastic_k_enabled": True,
                "sla_ms": 50.0,
                "canary_ratio": 0.10,
                "shadow_enabled": True,
                "global_drift_sigma": 0.0,
            },
            users=2000,
            spawn_rate=400,
            duration="20s",
            requested_k=12,
            csv_prefix=tmp_dir / "stage_elastic_k",
        ),
        run_stage(
            label="Live Drift (sigma=3.0, 1,000 agents)",
            config_payload={
                "elastic_k_enabled": True,
                "sla_ms": 50.0,
                "canary_ratio": 0.10,
                "shadow_enabled": True,
                "global_drift_sigma": 3.0,
            },
            users=1000,
            spawn_rate=250,
            duration="15s",
            requested_k=8,
            csv_prefix=tmp_dir / "stage_drift",
        ),
    ]
    # Reset drift back to 0 cleanly
    httpx.post(f"{HOST}/config", json={"global_drift_sigma": 0.0}, timeout=10.0)

    payload = {"stages": stages}
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
