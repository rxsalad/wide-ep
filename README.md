# Wide EP: Distributed Inference Experiments with DeepSeek-V3 on a B300 Cluster

A research repository organized around one question: **For an MLA + MoE large model (DeepSeek-V3 FP8) on this B300 cluster, how should Attention and MoE each be parallelized — and when does scaling up Expert Parallelism (Wide EP) actually pay off?**

- Environment: 4 GPU nodes, each with 8× B300 (267.69 GiB per GPU), intra-node NV18 full interconnect, inter-node 8×400G RoCE, **no multi-node NVLink**. Deployed on Kubernetes with vLLM (0.19.2rc1 → 0.31.0 → 0.32.0).
- Method: concept primers → deployment and mechanism studies (processes / communication / memory / source-code verification) → rigorous benchmarking (single request → concurrency sweep → saturation → open-loop SLO) → mechanistic analysis. All documents consistently label claims as **measured / source-verified / estimated / inferred**.

## Key Findings at a Glance

### 1. Concepts: Why Attention-DP + MoE-EP (`concepts/`)

- MLA compresses KV into a single latent shared by all heads (576 elements vs. 40,960 for MHA), but the KV **cannot be split by head** — under TP it must be either replicated or accessed cross-GPU. Since Attention holds only ~1.7% of DeepSeek-V3's total parameters, replication is affordable → **DP Attention** (KV stays local, zero communication).
- MoE holds 97.4% of parameters and must be sharded → **EP** (whole experts per GPU, All-to-All in and out). The combination is **DEP**. Naming convention used throughout: TP / DTP (DPA+TP) / DEP (DPA+EP) / TEP (TP+EP).

### 2. Dense-model DP: ranks are fully independent (`vllm-data-parallel/`)

Qwen3-8B experiments (single-node DP4×TP2, two-node DP4×TP1): for dense models, DP ranks have no collective communication — equivalent to multiple independent instances behind a single endpoint. APIServers pick ranks by queue depth; the DPCoordinator only publishes stats and is not on the request path. **These mechanisms exist for MoE DP+EP** (the dense experiments were a rehearsal).

### 3. Three multi-node strategies, deployed and studied (`vllm-expert-parallel/`)

Based on recipes.vllm.ai; each uses 16 GPUs across 2 nodes as a single instance (functional/behavioral study, no performance claims):

| | Strategy 1: TEP (TP16+EP16) | Strategy 2: TP8×PP2 | Strategy 3: DEP (DP16+EP16) |
|---|---|---|---|
| EngineCores | 1 | 1 | 16 (one per rank) |
| Weights per GPU | 40.47 GiB | 38.7 / 41.2 GiB | 58.02 GiB |
| KV capacity (instance) | 2.96M tokens (16 replicas) | 6.00M (≈2× TP16) | 31.4M (each rank stores its own, 10.6×) |
| Cross-node traffic | 2 TP16 all-reduces per layer | Only stage-boundary p2p (32 RDMA writes/step) | AG+RS per MoE layer (116 collectives/step) |
| Needs `--disable-custom-all-reduce` | **Yes** (else hangs in MNNVL rendezvous) | No | No |

Key mechanism: **dummy batch lockstep** — every MoE-layer collective requires all EP ranks to participate in step, so a single request drives utilization to 90%+ on all 16 GPUs across both nodes. This is independent of the all2all backend; mitigation is smaller EP groups, higher concurrency, or EPLB (`dummy-batch-why.md`).

### 4. Single node, four combinations, full benchmark (`single-node/single-node.md`)

Attention (TP8/DP8) × MoE (TP-slice/EP8), four pods each pinned to a node, run concurrently: 7 benchmark phases + energy efficiency + NVLink traffic measurement:

| Question | Finding |
|---|---|
| Latency-sensitive workloads | **TP group** (tp8): single-stream TPOT 7.7 ms (1.9× faster than DP group); best latency at all open-loop rates |
| Throughput workloads | **dtp8**: saturation throughput 1.32× tp8, TPOT 29% better, energy efficiency +40% |
| Crossover point | Throughput/TPOT/efficiency crossovers coincide at **C=128–160**; shifts left to 64 for prefill-heavy, right beyond 256 for real short-output conversations |
| KV capacity | **The hardest watershed**: TP group degrades at 97% capacity; beyond capacity → preemption, TTFT 50–108 s. DP group: zero preemptions throughout (MLA latent replication → instance KV pool differs 6.2×) |
| MoE sharding choice | Far less impactful than the Attention parallel mode (6–8% vs 2×); **no EP advantage** under this workload |
| Traffic | TP group moves 1.65× the NVLink bytes yet is 3.1× faster — single-request prefill is compute-bound, not bandwidth-bound |

### 5. Two nodes: dep16 (three backends) vs dep8×2 (`multi-node/README.md`)

Same 16 GPUs: one cross-node EP16 instance (AgRs / DeepEP v2 hybrid / direct) vs. two independent EP8 instances (T1: 500/512, concurrency 1024, 3 rounds):

| Config | Output throughput (tok/s) | TPOT (ms) | Throughput / AgRs |
|---|---|---|---|
| **dep8 × 2 (two independent instances)** | **21,304 ± 796** | **38.3** | **1.28** |
| dep16 + AgRs | 16,644 ± 383 | 49.8 | — |
| dep16 + DeepEP hybrid | 14,472 ± 287 | 59.6 | 0.87 |
| dep16 + DeepEP direct | 12,736 ± 494 | 60.9 | 0.77 |

- **Two independent replicas win**: per-rank concurrency is identical (~64), so the gap is purely cross-node EP communication — dep8×2 keeps all collectives on NVLink, while dep16 pays 116 cross-node collectives per step over RoCE, with ~2.5× all-gather redundancy at 16 ranks.
- **DeepEP v2 did not catch up to AgRs at 2-node EP16**: its two modes are designed for PD-disaggregated deployments and suffer on mixed workloads; hybrid was also forced down to an 8192 batch cap. Conclusions apply only to this scale.
- Caveats: AgRs and DeepEP ran with different network env vars, and hybrid's batch cap differs — read these together when interpreting the comparison.

### 6. Mechanism: EP's advantage is bought by scale (`analysis/why-wep.md`)

Wide EP (Attention-DP + deep EP + token-level routed dispatch, 1–2 experts per GPU) has advantages governed by **three multipliers that grow monotonically with scale**. Single-node small-EP drives all three to zero — measured as a net loss:

| Benefit ledger | Multiplier | State under single-node EP8 |
|---|---|---|
| Communication: bytes ∝ useful traffic | Redundancy × network price | Only 1.5× redundancy, landing on near-free NVLink → ~zero |
| Compute: whole-expert fat GEMM (n 64→2048) | n width × batch size m | m=4–32, below the crossover (≈100–200) → liability; measured −6–8% |
| Weight stream: constant 610 GB per step ÷ D | Rank count × KV headroom | Identical to TP-slicing → no gain |

**Realizing Wide EP requires five conditions**: a token-level dispatch backend, a deep EP degree (1–2 experts per GPU), batch sizes that support m, true cross-node deployment, and EPLB against routing skew — single-node setups here meet none of them, while cross-node dep16 pays full freight for communication. **"EP has no advantage" experiments measure the configuration point where the multipliers are zero — not EP itself. Below the scale, the trade isn't worth making.**

## One Through-Line

```
Concepts (MLA breaks TP → DPA+EP = DEP)
  → Dense-DP rehearsal (ranks independent, mechanisms verified)
  → Three strategies deployed (TEP / TP+PP / DEP, dummy batch mechanism)
  → Single-node 2×2 rigorous benchmark (crossover C=128–160, no EP advantage)
  → Why? Three multipliers grow with scale; single node zeroes them out (why-wep)
  → Scale EP across nodes? dep16 pays full communication freight; dep8×2 replicas win
  → Conclusion: EP's advantage is bought by cluster scale, not by a config flag
```

## Repository Layout

| Directory | Contents |
|---|---|
| [`concepts/`](concepts/README.md) | 8-part concept series: decoder-only → inference → parallelism basics → MoE → DP Attention → DEP → EP value (with glossary, reading order, question-index) |
| [`vllm-data-parallel/`](vllm-data-parallel/data-parallel.md) | Dense-model DP experiments (Qwen3-8B, single/two-node) + annotated vLLM DP docs |
| [`vllm-expert-parallel/`](vllm-expert-parallel/README.md) | Main line: recipes' five strategies, TEP / TP+PP / DEP deployment studies, dummy-batch deep dive, early DP8/DP16+EP experiments (incl. three troubleshooting records) |
| [`single-node/`](single-node/single-node.md) | Single-node four-combination full benchmark (7 phases + energy + NVLink traffic + process appendix) |
| [`multi-node/`](multi-node/README.md) | Two-node dep16 (three backends) vs dep8×2 (automated bench/summarize scripts + raw run2 results) |
| [`analysis/`](analysis/why-wep.md) | Five deep dives: Wide EP ledger, AgRs costs & benefits, DeepEP V1/V2, GPU communication stack (GPUDirect/GDRCopy/IBGDA/NVSHMEM/Gin), DeepGEMM |

**Suggested reading path**: read `concepts/` in order → `single-node/single-node.md` (the most complete benchmark report) → `analysis/why-wep.md` (mechanism) → `multi-node/README.md` (latest round) → the rest as needed.

## Common Commands

```bash
# Single-node four combinations (single-node/)
kubectl apply -f single-node/sn-*.yaml
kubectl exec -i <pod>-0 -- bash -s < single-node/sn-bench2.sh <phase 1-7>

# Two-node four configs (multi-node/, only one deployable at a time)
cd multi-node
kubectl apply -f dep16-agrs.yaml      # or dep16-deepep-v2-hybrid / -direct / dep8x2
python3 scripts/bench.py run --run run3
python3 scripts/summarize.py run3     # generates results/run3/summary.md
```

## Environment Gotchas (all measured)

- **`NCCL_IB_GID_INDEX=3` is mandatory** — otherwise NCCL picks a link-local GID and the first cross-node collective **hangs silently**. NVSHMEM (DeepEP v1) needs its own `NVSHMEM_IB_GID_INDEX=3`; the two do not affect each other.
- vLLM 0.31.0 cross-node TP requires **`--disable-custom-all-reduce`** — otherwise all 16 ranks deadlock in the custom all-reduce MNNVL rendezvous (this cluster has no multi-node NVLink).
- Large-model startup needs **`VLLM_ENGINE_READY_TIMEOUT_S=3600`** (default 600 s is not enough for weight loading + autotune + CUDA graph capture).
- **DeepEP must be recompiled with an sm_103 target for B300** — the official wheels ship only sm_100a/sm_90a cubins with no PTX; the first MoE forward fails with `named symbol not found`.
- RoCE `packet_seq_err` / `out_of_sequence` counters grow persistently under all cross-node workloads; root cause not yet investigated.
- Under hybrid-lb, benchmark clients must target the Service (localhost reaches only the local node's ranks); after each pod rebuild, re-run warmup and re-copy the dataset.

## Not Done / Next Steps

- MoE sharding comparison under EPLB / skewed routing (requires a separate deployment round).
- Scales beyond 2 nodes (run2 does not extrapolate to whether DeepEP overtakes AgRs at larger scale); verification on a genuinely rail-only fabric.
- PD disaggregation (strategy 5) documented but never deployed; hybrid-lb vs internal LB under identical conditions.
- Root causes left open: `packet_seq_err`, the floating onset of the TP-group tail-latency cliff, degradation at 97% KV utilization — each document has a full "unverified items" section.
