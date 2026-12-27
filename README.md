# LoopOps: Elastic-Depth Looped Vision-Action Policies in Production

> Translating Chip Huyen's *Designing Machine Learning Systems* (2022) into a **2027 production MLOps + Robotics VLA stack**—built around a from-scratch **Prelude–Core–Coda Looped Action Expert** (with GLM-5.4 per-token progressive gating & Ouro deep supervision) conditioned on frozen **`allenai/Molmo3-4B`** (Qwen3-4B + SigLIP 2) 3D-grounded hidden states.

---

## Headline Results

### 1. Live Closed-Loop MuJoCo Evaluation & Continual Learning (`LIBERO-Spatial` $\to$ `LIBERO-10 Long`)
Starting from a production `LoopedActionExpert` trained on **432 `LIBERO-Spatial` episodes**, we adapted it onto **379 multi-step long-horizon `LIBERO-10` episodes** (turning on stoves, grasping moka pots, opening/closing drawers, dual-object manipulation) comparing **Naive fine-tuning (0% replay)** against **Experience Replay (25% replay)** gated by an automated deployment gate:

| Model / Stage | Params | `LIBERO-Spatial` Val L1 | `LIBERO-10` Val L1 | Automated Eval Gate | Live MuJoCo `Spatial` SR | Live MuJoCo `LIBERO-10` SR |
|---|---:|---:|---:|---|---:|---:|
| `static-432ep-K1` (Domain A Baseline) | 28.60M | `0.3889` | — | Baseline | **90.0%** (18/20) | — |
| `looped-432ep-K4` (Prod v1) | 28.67M | `0.3956` | `0.7867` *(unseen)* | Prod v1 | **80.0%** (16/20) | 0.0% |
| `cl-naive-0pct` (0% Replay) | 28.67M | `0.4969` (`+0.1013`) | `0.3550` | **`REJECT_ROLLBACK`** | **0.0%** (0/20 — *total forgetting*) | — |
| **`cl-replay-25pct` (25% Replay)** | **28.67M** | **`0.3956` (`0.0000` forget)** | **`0.3529`** | **`PROMOTE_CANARY` (4/4)** | **95.0%** (19/20, **+15% backward transfer!**) | **40.0%** (8/20) |
| `static-28m-libero10-K1` (Domain B Only) | 28.60M | — | `0.3747` | Domain B Baseline | — | **60.0%** (12/20) |
| **`looped-libero10-4m-edge`** | **4.09M** | — | **`0.3780`** *(beats 4M Static `0.3787`)* | Edge (7× smaller) | — | **35.0%** (7/20) |

![Continual Learning Forgetting Matrix](artifacts/charts/02_continual_learning_forgetting.png)

![Live MuJoCo Closed-Loop Scoreboard](artifacts/charts/03_live_mujoco_scoreboard.png)

- **Positive Backward Transfer in Real Physics:** Adding 25% `LIBERO-Spatial` experience replay didn't just prevent the **80% $\to$ 0%** catastrophic forgetting collapse of naive fine-tuning—it pushed the single unified checkpoint to **95.0% (19/20, 100% on 9/10 tasks)** on `LIBERO-Spatial` (surpassing the 90.0% Static baseline) while simultaneously solving **40.0% (8/20)** of unseen multi-step `LIBERO-10` tasks (such as *turning on the stove and placing the moka pot on the glowing coils* in `videos/eval/cl-replay25-libero10-K4/task_2_ep0_ok.mp4`).
- **7× Smaller Edge Policy & Honest Trade-Offs:** At a tight **4.09M** parameter budget (`d_model=256`, 1 Prelude + 2 Core + 1 Coda), `LoopedActionExpert` beat parameter-matched 4.07M `StaticActionBaseline` on validation L1 (`0.3780` vs. `0.3787`), virtually matched the 7× larger 28.67M looped model (`0.3772`), and achieved **35.0% (7/20)** live MuJoCo success on multi-step `LIBERO-10` (100% on stove+moka pot & soup+cream cheese). At the 28.6M single-domain budget without elastic-$K$ serving constraints, dedicated Static still led on single-domain sim (`90%` vs `80%` on Spatial; `60%` vs `40%` on `LIBERO-10`).

---

### 2. Production Serving Under 2,000 Concurrent AI Robot Agents (Elastic-$K$ SLA Load Shedding)
Because a Looped Transformer dynamically trades loop count $K$ for compute, the serving router (`src/loopops/serve/`) caps $K_{\max}$ live under congestion instead of dropping requests—while exporting **online RBF-MMD prelude drift** and **mean loop depth ($\bar{K}$)** to **Prometheus + Grafana** with zero extra forward passes:

| Stage (Apple M5 Pro MPS, `0.00%` Failures, 9,825 Reqs) | Throughput | p50 Latency | p95 Latency | p99 Latency |
|---|---:|---:|---:|---:|
| **Fixed `K=12` (2,000 concurrent agents, Elastic-$K$ OFF)** | `110.5 req/s` | `8,800 ms` | `13,000 ms` | `14,000 ms` |
| **Elastic-$K$ ON (`SLA=50ms` + 10% Canary + Shadow, 2,000 agents)** | **`254.5 req/s` (+2.3×)** | **`150 ms` (58.7× faster)** | **`5,900 ms`** | **`7,700 ms`** |
| **Live Drift Injection (`sigma=3.0`, 1,000 agents)** | `177.9 req/s` | `66 ms` | `710 ms` | `790 ms` |

![Elastic-K 2000-Agent Load Test](artifacts/charts/04_elastic_k_load_test.png)

---

## System Architecture & 2022 $\to$ 2027 MLOps Stack

| Chip Huyen Pillar | Implementation in LoopOps |
|---|---|
| **Ch. 5: Model Dev & Distributed Training** | From-scratch PyTorch `LoopedActionExpert` (RMSNorm, RoPE, SwiGLU, GLM-5.4 per-token progressive gate, Ouro deep supervision, truncated BPTT) + **PyTorch FSDP2** (`fully_shard` / DTensor + Distributed Checkpoint `DCP`) in [`src/loopops/train/train_fsdp2.py`](src/loopops/train/train_fsdp2.py) |
| **Ch. 5: Evaluation** | Multi-$K$ depth curves, 10-task slice metrics, behavioral noise invariance, catastrophic forgetting matrix, and live MuJoCo closed-loop evaluation ([`scripts/eval_libero_sim.py`](scripts/eval_libero_sim.py)) |
| **Ch. 6: Deployment & Serving** | Async micro-batching FastAPI + Ray Serve server ([`src/loopops/serve/engine.py`](src/loopops/serve/engine.py)) with `asyncio.to_thread` GPU offload, Elastic-$K$ SLA shedding, live `/config` Shadow & Canary traffic splitting, and Locust 2,000-agent swarm ([`agents/locustfile.py`](agents/locustfile.py)) |
| **Ch. 7: Monitoring & Drift** | Auto-provisioned **Prometheus + Grafana** live dashboard (`monitoring/`) tracking QPS, p50/p95/p99 latency, Elastic $K_{\max}$, live $\bar{K}$, and zero-extra-pass **RBF-MMD prelude embedding drift** ([`src/loopops/serve/drift.py`](src/loopops/serve/drift.py)) |
| **Ch. 8: Continual Learning & Gates** | Cross-domain coordinate re-normalization + **Experience Replay** ([`src/loopops/train/continual.py`](src/loopops/train/continual.py)) + **Automated Eval Gate** (`PROMOTE_CANARY` vs. `REJECT_ROLLBACK`) in [`src/loopops/ops/eval_gate.py`](src/loopops/ops/eval_gate.py) |

---

## Repository Structure

```text
mlops/
├── pyproject.toml                   # uv dependencies (Python 3.12, PyTorch, MLflow 3, Ray Serve, Locust, hf-libero)
├── docker-compose.yml               # MLflow 3 (:5050), Prometheus (:9090), Grafana (:3000)
├── monitoring/                      # Prometheus scrape config + auto-provisioned Grafana 6-panel dashboard
├── src/loopops/
│   ├── model/                       # RMSNorm, RoPE, SwiGLU, LoopedActionExpert (GLM-5.4 + Ouro), StaticActionBaseline
│   ├── data/                        # CachedLiberoDataset (.safetensors loader)
│   ├── train/                       # train_local.py (MPS/CUDA), train_fsdp2.py (FSDP2 + DCP), continual.py (Replay CL)
│   ├── serve/                       # ElasticLoopEngine, OnlineDriftMonitor (MMD + K-bar), FastAPI + Ray Serve app
│   └── ops/                         # Automated Eval Gate (forgetting, adaptation, invariance, latency SLA)
├── scripts/                         # Molmo3 feature caching, live MuJoCo rollouts & 10-task eval, Locust & chart runners
├── agents/locustfile.py             # 2,000-agent concurrent robot fleet load generator
├── robotics/                        # Explorable Track B1/B2 notes for Molmo3-4B (Qwen3-4B + SigLIP 2) upcycling
└── tests/                           # 18 unit & smoke tests (model, BPTT, early exit, serving, drift, replay, eval gate)
```

---

## Quickstart (Reproduce Locally)

```bash
# 1. Install environment & run all 18 tests
uv sync
uv run pytest

# 2. Boot MLflow 3 (:5050), Prometheus (:9090), and Grafana (:3000)
docker compose up -d

# 3. Cache frozen allenai/Molmo3-4B features for LIBERO-Spatial or LIBERO-10
uv run python scripts/cache_libero_spatial.py \
  --dataset-id lerobot/libero_spatial_image \
  --output-dir data/cached/libero_spatial --max-episodes-per-task 4 --frame-stride 4

# 4. Train LoopedActionExpert vs. StaticActionBaseline into MLflow 3
uv run python -m loopops.train.train_local --model looped --data data/cached/libero_spatial
uv run python -m loopops.train.train_local --model static --data data/cached/libero_spatial

# 5. Run 2-rank PyTorch FSDP2 (`fully_shard` + DCP) locally
uv run torchrun --nproc_per_node=2 -m loopops.train.train_fsdp2 --data data/cached/libero_spatial --epochs 1

# 6. Start the Elastic-K Policy Server (:8000) & run the 2,000-agent Locust benchmark
uv run uvicorn loopops.serve.app:fastapi_app --host 0.0.0.0 --port 8000 --backlog 4096
uv run python scripts/run_load_benchmark.py

# 7. Run live closed-loop MuJoCo evaluation + record MP4 videos
uv run python scripts/eval_libero_sim.py \
  --checkpoint checkpoints/cl_looped_replay-25pct/best.pt \
  --stats data/cached/libero_spatial_full/stats.json \
  --suite libero_10 --episodes-per-task 2 --num-loops 4 --save-videos
```
