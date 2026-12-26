# Robotics Explorable Path: Pretrained Molmo 3 (Qwen3 + SigLIP 2) as a Looped VLA

This directory is a separate, self-contained exploration track alongside the from-scratch `src/loopops/model/` codebase.

## Why Molmo 3 (`allenai/Molmo3-4B`) Is a Great Fit
Released by Ai2 in Dec 2026, **`allenai/Molmo3-4B`** (~5B total params) already combines the two things you wanted:
1. **Pretrained Qwen3-4B language backbone** (modern GQA + RoPE + SwiGLU + RMSNorm).
2. **SigLIP 2 vision encoder + native 3D spatial grounding** (metric depth, surface normals, 2D/3D pointing, 3D bounding boxes) — already validated as a VLA backbone on robotics benchmarks (LIBERO / RoboTwin).

## Feasibility Verdict: Turning Molmo 3 into a Looped Transformer

**Verdict: Feasible — if you avoid naive looping and match the recipe to your M5 Pro (24 GB).**

| Strategy | How It Works | M5 Pro (24 GB) Feasibility | Cloud 4x GPU (FSDP2) | Risk / Effort |
|---|---|---|---|---|
| **Naive middle-layer looping** | Re-run Qwen3 layers 12–19 blindly $K$ times | Low quality | Low quality | **Avoid** — pretrained layers expect fixed-depth activations, so naive looping degrades representations. |
| **Track B1 (Recommended): Molmo3-4B Backbone + Looped Action Expert** | Keep `Molmo3-4B` (4-bit or `bf16`, frozen or LoRA) as the 3D perception backbone; attach **your** ~30M `LoopedPolicyTransformer` as a recurrent Action Expert ($\pi_0$-style) with a Sufficiency/Halting Head. | **Great** (~3–10 GB backbone + <2 GB action expert) | **Great** (fast multi-GPU training) | **Low** — zero forgetting of Molmo3's 3D priors, fastest continual learning. |
| **Track B2 (Research-grade): True Backbone Upcycling (*UpLoop* Gated Looping)** | Wrap a slice of Molmo3's middle Qwen3 layers with **zero-initialized residual gates** ($\alpha_k = 0$ at init) + LoRA + Sufficiency Head. At step 0, extra loops are exact identity maps; fine-tuning teaches progressive latent refinement. | **Tight** (needs 4-bit/bf16 + LoRA + grad checkpointing, batch size 1) | **Ideal** (showcases real FSDP2 sharding on a 5B VLA!) | **Medium** — requires careful LR warmup & damping so spatial features don't drift. |

## Memory Math on Apple M5 Pro (24 GB Unified Memory)
- **`Molmo3-4B` (~5B params) weights:** ~10 GB in `bf16`, ~3 GB in 4-bit.
- **Full-weight training (`bf16` + Adam):** ~60+ GB $\rightarrow$ **will OOM on 24 GB** (use cloud 4x A100/H100 with FSDP2 for Phase 2!).
- **LoRA / Action-Expert training (frozen `Molmo3-4B` + grad checkpointing):** ~8–15 GB $\rightarrow$ **fits comfortably on your M5 Pro**.

## Recommended Progression
1. **Finish `src/loopops/model/` first** (your from-scratch `LoopedPolicyTransformer` + `StaticBaselineTransformer`). Everything you build there—RMSNorm, RoPE, SwiGLU, input injection, truncated BPTT, Halting Gate—directly powers **Track B1** as the Looped Action Expert!
2. **Explore Track B1 (`Molmo3LoopedActionExpert`)** in [`molmo3_looped/upcycle.py`](molmo3_looped/upcycle.py) once you're ready to swap the simple `PatchVisionEncoder` for real 3D-grounded Molmo3 features on Franka Panda & SO-101.
3. **Explore Track B2 (`GatedLoopBlockWrapper`)** when you spin up the Phase 2 FSDP2 cloud burst and want a spicy Twitter ablation: *Standard Molmo3-4B VLA vs. Upcycled Looped Molmo3-4B VLA*.
