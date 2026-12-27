"""Compare Track B1 LoopedActionExpert vs StaticActionBaseline runs from local MLflow 3.

Usage:
    uv run python scripts/compare_runs.py --experiment loopops-libero-spatial
"""

from __future__ import annotations

import argparse

import mlflow


def main() -> None:
    p = argparse.ArgumentParser(description="Compare Looped vs Static MLflow runs")
    p.add_argument("--tracking-uri", type=str, default="http://127.0.0.1:5050")
    p.add_argument("--experiment", type=str, default="loopops-libero-spatial")
    args = p.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        raise SystemExit(f"Experiment '{args.experiment}' not found at {args.tracking_uri}")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["start_time DESC"],
    )
    if runs.empty:
        raise SystemExit(f"No runs found in experiment '{args.experiment}'")

    print(f"\n=== MLflow Experiment: {args.experiment} ({len(runs)} runs) ===\n")
    cols = [
        ("Run", "tags.mlflow.runName"),
        ("Model", "params.model_type"),
        ("Params", "params.param_count"),
        ("Best L1", "metrics.val/best_primary_l1"),
        ("K1 L1", "metrics.val/l1_K1"),
        ("K4 L1", "metrics.val/l1_K4"),
        ("K8 L1", "metrics.val/l1_K8"),
        ("K12 L1", "metrics.val/l1_K12"),
        ("Best K", "metrics.val/best_K"),
    ]
    header = " | ".join(f"{label:<14}" for label, _ in cols)
    print(header)
    print("-" * len(header))
    for _, row in runs.iterrows():
        vals = []
        for _, col in cols:
            v = row.get(col, None)
            if v is None or (isinstance(v, float) and v != v):
                vals.append(f"{'-':<14}")
            elif isinstance(v, float):
                vals.append(f"{v:<14.4f}")
            else:
                vals.append(f"{str(v)[:14]:<14}")
        print(" | ".join(vals))

    # Per-task 10-task slice breakdown for the latest looped vs static run
    print("\n=== Per-Task LIBERO-Spatial Slice L1 (Latest Run per Model Type) ===\n")
    latest = {}
    for _, row in runs.iterrows():
        mtype = row.get("params.model_type")
        if mtype in ("looped", "static") and mtype not in latest:
            latest[mtype] = row

    if latest:
        print(f"{'Task':<8} | {'Looped (K=4)':<14} | {'Static (K=1)':<14} | {'Delta (L-S)':<14}")
        print("-" * 58)
        for t in range(10):
            key = f"metrics.val_slice/task_{t}_l1"
            lv = latest.get("looped", {}).get(key)
            sv = latest.get("static", {}).get(key)
            l_str = f"{lv:.4f}" if isinstance(lv, float) and lv == lv else "-"
            s_str = f"{sv:.4f}" if isinstance(sv, float) and sv == sv else "-"
            if (
                isinstance(lv, float)
                and isinstance(sv, float)
                and lv == lv
                and sv == sv
            ):
                d_str = f"{lv - sv:+.4f}"
            else:
                d_str = "-"
            print(f"task_{t:<3} | {l_str:<14} | {s_str:<14} | {d_str:<14}")


if __name__ == "__main__":
    main()
