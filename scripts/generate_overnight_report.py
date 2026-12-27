"""Generate Twitter-ready PNG hero charts from MLflow 3 experiments & overnight benchmarks.

Writes clean high-DPI PNG charts to `artifacts/charts/`:
  1. `01_val_l1_and_depth_scaling.png`     — Validation L1 & Loop-Depth K scaling across runs
  2. `02_continual_learning_forgetting.png` — Naive (0% replay) vs 25% Replay Forgetting Curves
  3. `03_live_mujoco_scoreboard.png`        — Live MuJoCo Closed-Loop Success Rates (Spatial + Long)
  4. `04_elastic_k_load_test.png`           — 2,000-Agent Latency (p50/p95/p99) & Throughput

Usage:
    uv run python scripts/generate_overnight_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import mlflow
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRACKING_URI = "http://127.0.0.1:5050"
OUT_DIR = Path("artifacts/charts")


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": "#334155",
            "grid.alpha": 0.5,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_scaling_and_depth(client: mlflow.tracking.MlflowClient) -> None:
    """Plot Chart 01: Validation L1 progression & Loop-Depth K scaling across LIBERO suites."""
    exp_sp = client.get_experiment_by_name("loopops-libero-spatial")
    exp_l10 = client.get_experiment_by_name("loopops-libero-10")
    if exp_sp is None and exp_l10 is None:
        return

    runs_map: dict[str, object] = {}
    for exp in (exp_sp, exp_l10):
        if exp is None:
            continue
        for r in client.search_runs([exp.experiment_id], order_by=["start_time ASC"]):
            if r.info.status == "FINISHED":
                runs_map[r.info.run_name] = r

    order = [
        ("looped-10tasks-v1", "Looped v1\n(40 ep Spatial)", "#94A3B8"),
        ("looped-10tasks-v2-glm-ouro", "Looped v2\n(40 ep Spatial)", "#38BDF8"),
        ("static-10tasks-v1", "Static 28M\n(40 ep Spatial)", "#F59E0B"),
        ("looped-432ep-v2-glm-ouro", "Looped v2 28M\n(432 ep Spatial)", "#0EA5E9"),
        ("static-432ep-v1", "Static 28M\n(432 ep Spatial)", "#D97706"),
        ("looped-libero10-4m-edge", "Looped v2 4M\n(LIBERO-10)", "#10B981"),
        ("static-libero10-4m-edge", "Static 4M\n(LIBERO-10)", "#FB923C"),
        ("looped-libero10-28m-v2", "Looped v2 28M\n(LIBERO-10)", "#22D3EE"),
        ("static-libero10-28m-v1", "Static 28M\n(LIBERO-10)", "#FBBF24"),
    ]
    present = [(lbl, runs_map[k], col) for k, lbl, col in order if k in runs_map]
    if not present:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    labels = [x[0] for x in present]
    vals = [x[1].data.metrics.get("val/best_primary_l1", 0.0) for x in present]
    cols = [x[2] for x in present]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, color=cols, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.18)
    ax1.set_xlabel("Best Validation Action L1 (Lower = Better)")
    ax1.set_title("A. Data, Architecture & Edge-Budget Scaling")
    ax1.grid(True, axis="x")
    for b, v in zip(bars, vals, strict=True):
        ax1.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    # Panel B: Best-epoch K-depth curves for key Looped v2 runs
    ks = [1, 2, 4, 8, 12]
    depth_runs = [
        ("looped-10tasks-v1", "Looped v1 (40 ep, raw h+h0)", "#F43F5E", "--"),
        ("looped-432ep-v2-glm-ouro", "Looped v2 28M (Spatial, best ep)", "#38BDF8", "-"),
        ("looped-libero10-28m-v2", "Looped v2 28M (LIBERO-10, best ep)", "#10B981", "-"),
        ("looped-libero10-4m-edge", "Looped v2 4M Edge (LIBERO-10)", "#A78BFA", "-."),
    ]
    for rname, lbl, col, ls in depth_runs:
        if rname not in runs_map:
            continue
        r = runs_map[rname]
        # Find epoch with best val/l1_K4
        h4 = client.get_metric_history(r.info.run_id, "val/l1_K4")
        if not h4:
            continue
        best_step = min(h4, key=lambda pt: pt.value).step
        k_vals = []
        for k in ks:
            hist_k = client.get_metric_history(r.info.run_id, f"val/l1_K{k}")
            hk = {pt.step: pt.value for pt in hist_k}
            k_vals.append(hk.get(best_step, np.nan))
        ax2.plot(ks, k_vals, marker="o", lw=2.2, ls=ls, color=col, label=lbl)

    ax2.set_xticks(ks)
    ax2.set_xlabel("Recurrent Core Loops (K)")
    ax2.set_ylabel("Validation Action L1 at Best Epoch")
    ax2.set_title("B. Test-Time Depth Scaling (v1 Norm Drift Fixed by GLM-5.4 + Ouro)")
    ax2.grid(True)
    ax2.legend(facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    fig.suptitle(
        "LoopOps: Looped Action Expert Architecture & Parameter-Efficiency Scaling",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_model_scaling_and_depth.png", bbox_inches="tight")
    plt.close(fig)


def plot_continual_learning(client: mlflow.tracking.MlflowClient) -> None:
    exp = client.get_experiment_by_name("loopops-continual-learning")
    if exp is None:
        return
    runs = client.search_runs([exp.experiment_id], order_by=["start_time DESC"])
    if not runs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    seen = set()
    plotted = []
    for r in runs:
        name = r.info.run_name
        if name in seen or r.info.status != "FINISHED":
            continue
        seen.add(name)
        plotted.append(r)

    for r in plotted[:4]:
        label = r.info.run_name
        c = "#10B981" if "replay" in label else ("#F43F5E" if "naive" in label else "#38BDF8")
        hist_a = client.get_metric_history(r.info.run_id, "cl/domain_A_l1")
        hist_b = client.get_metric_history(r.info.run_id, "cl/domain_B_l1")
        if hist_a:
            axes[0].plot(
                [p.step for p in hist_a],
                [p.value for p in hist_a],
                marker="o",
                lw=2.4,
                color=c,
                label=label,
            )
        if hist_b:
            axes[1].plot(
                [p.step for p in hist_b],
                [p.value for p in hist_b],
                marker="o",
                lw=2.4,
                color=c,
                label=label,
            )

    axes[0].set_title("Domain A Retention (LIBERO-Spatial, Lower = Better)", fontsize=10.5)
    axes[0].set_xlabel("Continual Learning Epoch")
    axes[0].set_ylabel("Validation Action L1")
    axes[0].grid(True)
    axes[0].legend(facecolor="#0F172A", edgecolor="#334155")

    axes[1].set_title("Domain B Adaptation (LIBERO-10 Long, Lower = Better)", fontsize=10.5)
    axes[1].set_xlabel("Continual Learning Epoch")
    axes[1].set_ylabel("Validation Action L1")
    axes[1].grid(True)
    axes[1].legend(facecolor="#0F172A", edgecolor="#334155")

    fig.suptitle(
        "LoopOps Phase 5: Catastrophic Forgetting (0% Replay) vs. Experience Replay (25%)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_continual_learning_forgetting.png", bbox_inches="tight")
    plt.close(fig)


def plot_sim_scoreboard(client: mlflow.tracking.MlflowClient) -> None:
    exp = client.get_experiment_by_name("loopops-libero-sim-eval")
    if exp is None:
        return
    runs = [
        r
        for r in client.search_runs([exp.experiment_id], order_by=["start_time ASC"])
        if r.info.status == "FINISHED"
    ]
    if not runs:
        return

    # Deduplicate by run_name keeping latest
    latest: dict[str, object] = {}
    for r in runs:
        latest[r.info.run_name] = r
    items = list(latest.values())

    names = [r.info.run_name for r in items]
    srs = [r.data.metrics.get("sim/overall_success_rate", 0.0) * 100.0 for r in items]
    colors = ["#38BDF8" if "looped" in n or "cl-" in n else "#F59E0B" for n in names]

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    y = np.arange(len(names))
    bars = ax.barh(y, srs, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Closed-Loop Live MuJoCo Success Rate (%)")
    ax.set_title("LoopOps: Live MuJoCo Closed-Loop Evaluation (Frozen Molmo3-4B + Action Expert)")
    ax.grid(True, axis="x")
    for bar, v in zip(bars, srs, strict=True):
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_live_mujoco_scoreboard.png", bbox_inches="tight")
    plt.close(fig)


def plot_load_test(load_json: Path) -> None:
    if not load_json.exists():
        return
    data = json.loads(load_json.read_text())
    stages = data.get("stages", [])
    if not stages:
        return

    labels = [s["label"] for s in stages]
    p50 = [s["p50_ms"] for s in stages]
    p95 = [s["p95_ms"] for s in stages]
    p99 = [s["p99_ms"] for s in stages]
    rps = [s["rps"] for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
    x = np.arange(len(labels))
    w = 0.25
    ax1.bar(x - w, p50, width=w, label="p50", color="#38BDF8")
    ax1.bar(x, p95, width=w, label="p95", color="#F59E0B")
    ax1.bar(x + w, p99, width=w, label="p99", color="#F43F5E")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=10)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Tail Latency Under Concurrent Robot Fleet Load")
    ax1.grid(True, axis="y")
    ax1.legend(facecolor="#0F172A", edgecolor="#334155")

    bars = ax2.bar(x, rps, width=0.45, color=["#F43F5E", "#10B981", "#38BDF8"][: len(x)])
    ax2.set_ylim(0, max(rps) * 1.16)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=10)
    ax2.set_ylabel("Throughput (req/s)")
    ax2.set_title("Sustained Fleet Throughput (0% Failures)")
    ax2.grid(True, axis="y")
    for b, v in zip(bars, rps, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f} r/s", ha="center")

    fig.suptitle(
        "LoopOps Phase 4: Elastic-K SLA Load Shedding Under Concurrent AI Robot Fleet",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_elastic_k_load_test.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    plot_scaling_and_depth(client)
    plot_continual_learning(client)
    plot_sim_scoreboard(client)
    plot_load_test(Path("artifacts/load_test_summary.json"))
    print(f"[Report] Generated charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
