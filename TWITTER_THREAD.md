# LoopOps — Twitter / X Thread Draft

*(Attach the indicated video or PNG from `videos/eval/` and `artifacts/charts/` to each post.)*

---

### Tweet 1 (Hook + Video)
**Attach:** `videos/eval/cl-replay25-libero10-K4/task_2_ep0_ok.mp4` *(robot turns on stove -> red coils glow -> grabs moka pot -> places on stove -> SUCCESS!)*

I built an end-to-end 2027 production MLOps stack around a from-scratch **Looped Transformer** robot policy (conditioned on frozen **Molmo 3-4B**), served it to **2,000 concurrent AI agents**, and ran live continual learning across 20 MuJoCo manipulation tasks.

The wildest result? Continual learning with 25% replay didn't just prevent forgetting—it pushed our **LIBERO-Spatial** live success rate from **80% -> 95%** (beating the static baseline) while learning multi-step stove/moka-pot/drawer tasks.

Full architecture + real numbers below:

---

### Tweet 2 (The Architecture Twist)
Instead of fine-tuning a 5B VLM end-to-end on a laptop, I paired frozen `allenai/Molmo3-4B` (Qwen3-4B + SigLIP 2) 3D-grounded hidden states with a **28.7M Prelude–Core–Coda Looped Action Expert** (from scratch in PyTorch: RMSNorm, RoPE, SwiGLU, truncated BPTT, halting gate).

Early v1 failed (`K=12` drifted worse than `K=1`). Two fixes from late-2026 research fixed it immediately:
1. **GLM-5.4 per-token progressive gating** (`h = (1 - g)*h + g*Core(norm(h) + h_0)`) to bound hidden norms across loops.
2. **Ouro-style weighted deep supervision** across the BPTT window.

**Attach:** `artifacts/charts/01_model_scaling_and_depth.png`

---

### Tweet 3 (4M Edge Parameter-Efficiency Win & Honest Trade-Offs)
Honest engineering first: on single-domain benchmarks at 28.6M params, a dedicated static baseline still beat looped (`90%` vs `80%` on `LIBERO-Spatial`; `60%` vs `40%` on `LIBERO-10`).

Where recurrent depth *won*: shrinking the policy **7× down to 4.09M params** on multi-step `LIBERO-10`. Our 4.09M Looped Action Expert beat parameter-matched 4.07M Static on val L1 (`0.3780` vs `0.3787`), matched the 7× bigger 28.7M model (`0.3772`), and scored **35.0% (7/20)** live in MuJoCo (100% on stove+moka pot & soup+cream cheese!).

**Attach:** `artifacts/charts/03_live_mujoco_scoreboard.png`

---

### Tweet 4 (Continual Learning + Automated Eval Gate)
Then we simulated real **production domain drift**: taking our 80% `LIBERO-Spatial` policy and adapting it to 379 multi-step `LIBERO-10` episodes (stoves, moka pots, drawers, mugs).

- **Naive fine-tune (0% replay):** Val L1 on Spatial exploded `+0.101`, and live MuJoCo collapsed from **80% -> 0.0% (0/20)** across all 10 tasks. Our automated Eval Gate caught it pre-deploy and emitted **`REJECT_ROLLBACK`**.
- **25% Experience Replay:** **0.000 forgetting**, **95.0% (19/20) live MuJoCo on Spatial (+15% backward transfer!)**, **40.0% (8/20) on multi-step LIBERO-10**, `20.5ms` latency -> Eval Gate emitted **`PROMOTE_CANARY` (4/4 checks)**.

**Attach:** `artifacts/charts/02_continual_learning_forgetting.png`

---

### Tweet 5 (2,000 Concurrent Agents + Elastic-K SLA Shedding)
Why pair a Looped Transformer with MLOps? **Loop count $K$ becomes a live SLA load-shedding dial.**

When I threw **2,000 concurrent Locust robot agents** at my MacBook Pro M5 Pro server:
- First bug: GPU forward passes blocked `uvicorn`'s asyncio loop -> 100% TCP timeouts. Fix: `asyncio.to_thread` GPU offload + `--backlog 4096` -> **0.00% failures across 9,825 requests**.
- **Fixed `K=12`:** `110.5 req/s`, p50 = `8,800 ms`
- **Elastic-K ON (SLA=50ms + 10% Canary + Shadow):** **`254.5 req/s` (2.3×)**, p50 = **`150 ms` (58.7× faster!)**

Plus live **RBF-MMD prelude embedding drift** + **$\bar{K}$ loop-depth drift** streamed straight into Prometheus & Grafana with zero extra forward passes.

**Attach:** `artifacts/charts/04_elastic_k_load_test.png`

---

### Tweet 6 (2027 MLOps Stack + Repo Link)
Everything was built to modernize Chip Huyen's *Designing Machine Learning Systems* for 2027:
- **Training:** PyTorch + FSDP2 (`fully_shard` + DCP) + MLflow 3
- **Serving:** FastAPI + Ray Serve + Elastic-$K$ micro-batching + Shadow/Canary routing
- **Observability:** Prometheus + Grafana + Online RBF-MMD + Locust 2,000-agent swarm
- **Hardware:** MacBook Pro M5 Pro (24 GB) + 1× Quadro RTX 6000 for feature caching & full runs

Open-source repo + `docker compose up` walkthrough: https://github.com/AcastaPaloma/mlops
