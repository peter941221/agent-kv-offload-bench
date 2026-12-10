# When CPU KV Offloading Actually Beats GPU-Only: 2.3× Throughput, 113 GB of Thrashing, and a vLLM Fix

[Project README](../README.md) · [Part 1](part-1.md) · [Reproduce Part 2](#reproduce-the-tools-and-figures)

Last week, CPU KV-cache offloading made my RTX 5090 **36% slower** on four concurrent agents (pageable BF16). This week, on the exact same GPU—using pinned FP8 with [upstream vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054)—it delivered **2.3× higher throughput**. In a separate capacity sweep, shrinking the CPU pool produced **113 GB of writes to host RAM for zero external-hit tokens**.

The comparisons span different builds, KV precision, pool configuration and execution settings, so they don't isolate the effect of any one change. Here's what actually changed when I closed the loop on single-GPU multi-agent KV offloading (RTX 5090, WSL 2, Qwen3-8B, FP8 KV, 5.25 GiB GPU pool). [Part 1 BF16 runs](fixed-input-comparison.md#four-clients-with-a-525-gib-gpu-cache) · [Part 2 setup](part-2.md)

<a id="correctness-before-timing"></a>
<a id="p2-correctness"></a>
## 1. Fixing the transport—and proving the outputs didn't silently break

In Part 1, turning on pinned memory on WSL 2 crashed vLLM on the first 32K store (CUDA error 700). This time, I tested [upstream vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054) (device-pointer translation for registered host memory) against its exact base commit. The related [vLLM issue #61052](https://github.com/vllm-project/vllm/issues/61052) describes a batched-copy failure on NVIDIA vGPU; the [environment variables documentation](https://docs.vllm.ai/en/stable/configuration/env_vars/) covers the WSL setting.

The unpatched baseline crashed on the first D2H store.

The Native build used base `18d8c2ea97282e1f0a2872e577545c3a9d67848e` and the full PR diff at `177e35f028a2464224c7ff194a7610c05b0e32e3`.

Patched #61054 ran cleanly at **38.25 GB/s D2H / 54.42 GB/s H2D** (BF16) and **34.05 / 50.88 GB/s** (FP8), passed our **32K A → B → A 16-token exact-match gate** under `VLLM_BATCH_INVARIANT=1` in both dtypes, and held **3/6** on our six-question LongBench v2 revisit check (BF16, all six answers unchanged). [My WSL 2 verification](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514) · [Batch invariance background](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

I also re-tested [LMCache 0.5.8](https://blog.lmcache.ai/en/2026/12/01/lmcache-v0-5-8-release/) (MP-only, running on vLLM 0.34.0): default CUDA IPC failed on WSL 2 (`cuIpcGetMemHandle`, CUDA error 2) and pinned named SHM hit CUDA error 700, while [engine-driven + inline](https://docs.lmcache.ai/mp/deployment.html) passed both the 16-token gate and **3/6 → 3/6** LongBench revisit. Bonus surprise: with the default BLAKE3 chunk hash, unsetting `PYTHONHASHSEED` did not zero out hits in this test (**27,775 external-hit tokens** and a **109-chunk loaded counter** observed after revisit in both runs). The chunk counter first appeared on revisit, so its measured delta is unknown. In the six-question test, the measured chunk-load deltas were 78, 81, 79, 91, 108 and 102. The earlier in-process comparison used vLLM 0.33.0, so it also changed the vLLM version. [Earlier LMCache agentic benchmark](https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/) · [Local MP setup](part-2.md#reproduce-the-tools-and-figures)

| Configuration | Transport result | D2H / H2D (GB/s) | 32K gate: matching output tokens | LongBench v2 initial → revisit |
| --- | --- | ---: | ---: | --- |
| Base commit, BF16 | First D2H store failed: CUDA error 700 | — | Not completed | — |
| #61054, BF16 | Pinned transfers completed | 38.25 / 54.42* | 16 / 16 | 3/6 → 3/6; all six choices unchanged |
| #61054, FP8 KV | Pinned transfers completed | 34.05 / 50.88* | 16 / 16 | — |
| LMCache 0.5.8 MP, BF16 | CUDA IPC: error 2; named SHM: error 700; engine-driven inline: passed | — | 16 / 16 | 3/6 → 3/6; all six choices unchanged |

*Transfer rates come from vLLM's accumulated CUDA-event timings. The H2D counter first appeared on revisit; its initial value and measured delta are unknown. The 16-token gate used batch invariance; six LongBench questions are a small consistency probe.*

<a id="reload-and-compute-overlap-without-cuda-graph"></a>
<a id="p2-overlap"></a>
## 2. The 5-minute control that saved me from a wrong conclusion

On the #61054 build with CUDA Graphs enabled, a **2.36 GB FP8 reload** (45.19 ms, host `cuMemcpyBatchAsync` call 5.26 ms) overlapped GPU graph activity for **23.67 ms**, with **2.63 ms** of individually traced kernel overlap, and finished a 32K revisit in **0.338 s vs. 4.164 s** for GPU-only recompute (background event p99: **17.71 ms vs. 415.49 ms**).

It was tempting to credit CUDA Graphs for unlocking H2D/compute overlap. So I ran one same-build control with `--enforce-eager` turned back on. Even without CUDA Graphs, the H2D copy still overlapped **25.33 ms** of individually traced GPU kernels (5.32 ms host call, 0.353 s revisit, 18.47 ms p99 / 28.38 ms max). **Overlap didn't require CUDA Graphs**—glad I checked before writing the headline.

![Figure 05: matched-build Eager vs. CUDA Graph swimlanes and client intervals](figures/fig5_eager_cuda_graph_overlap.png)

| Path | 32K revisit | Background event gap p99 | Background event gap max |
| --- | ---: | ---: | ---: |
| Pinned FP8 · CUDA Graph | 0.338 s | 17.71 ms | 84.42 ms* |
| Pinned FP8 · Eager | 0.353 s | 18.47 ms | 28.38 ms |
| GPU-only recompute · CUDA Graph | 4.164 s | 415.49 ms | 674.09 ms |

*One capture per path; GPU-only recompute disabled prefix caching. CUDA Graph had one two-token coalesced event, so event gaps are not always individual inter-token latencies. Graph activity intervals may include idle gaps; they are distinct from individually traced kernel intervals. Eager also changes compilation and warmup. Revisit outputs differed from their initial outputs in these timing captures.* [Control setup](part-2.md#reload-and-compute-overlap-without-cuda-graph)

<a id="the-throughput-crossover"></a>
<a id="p2-concurrency"></a>
## 3. Where offloading actually beats GPU-only

On a fixed **6-turn agent replay** (32K → 35.8K prompt tokens, 256 output tokens, 1 s tool wait, two runs per arm, 24 GiB CPU pool):

- **2 agents** (fits in VRAM): Dead tie (**35.06 s GPU-only vs. 35.34 s Native**, zero external-hit tokens).
- **4, 6, and 8 agents** (oversubscribed): GPU-only throughput falls to **43.5 tok/s** (141.2 s / 211.8 s / 282.4 s). Pinned Native holds **~99–100 tok/s** (61.5 s / 92.4 s / 124.1 s)—a steady **~2.3× throughput**.

Even average decode time dropped from **7.13 s → 4.19 s** at N=8. Skipping repeated 32K prefill may help active decoders, but this replay did not isolate the cause of the decode-time change.

**Honest caveat:** N=3 was not tested, and with batch invariance off for timing, only **30/48 N=8 outputs** matched token-for-token between GPU-only and Native in each pair. Speed numbers never replace task-level quality checks.

![Figure 06: throughput and wall time crossover across 2–8 agents](figures/fig6_agent_concurrency_crossover.png)

| N | Mode | TTFT p50 / p95 (s) | Queue (s) | Prefill (s) | Decode (s) | External-hit tokens |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | GPU-only | 0.26 / 5.47 | 0.20 | 0.87 | 3.85 | 0 |
| 2 | Pinned Native | 0.25 / 5.58 | 0.20 | 0.89 | 3.88 | 0 |
| 4 | GPU-only | 15.17 / 17.06 | 9.86 | 4.59 | 7.06 | 0 |
| 4 | Pinned Native | 3.25 / 13.67 | 4.01 | 0.88 | 4.06 | 631,040 |
| 6 | GPU-only | 26.75 / 29.00 | 20.57 | 4.58 | 7.11 | 0 |
| 6 | Pinned Native | 7.25 / 22.14 | 8.74 | 0.87 | 4.12 | 946,560 |
| 8 | GPU-only | 38.24 / 42.06 | 31.26 | 4.58 | 7.13 | 0 |
| 8 | Pinned Native | 11.30 / 31.23 | 13.56 | 0.86 | 4.19 | 1,262,080 |

*TTFT is time to first token; p50/p95 are the means of each run's percentile. Queue, prefill and decode are per-request server phase means averaged over two runs; external-hit counts were identical across runs.* [Workload configuration](part-2.md#the-throughput-crossover) · [Per-run measurements](figures/trace-data.json)

<a id="cpu-capacity-changes-the-value-of-filtering"></a>
<a id="p2-capacity"></a>
## 4. The 113 GB trap: working sets and write filtering

At N=8 (one run per cell), we tested a **2 × 2 capacity × admission sweep** (`store_threshold=0` vs. `2`):

- **10 GiB, threshold=0:** Wrote **113.17 GB** to CPU RAM, got **0 external-hit tokens**, finished in **283.02 s**. This is consistent with cache thrashing.
- **10 GiB, threshold=2:** Skipped **4,263 writes** (93.20 GB* D2H), still got **0 external hits** (**280.43 s**). vLLM's static store filter didn't restore reuse here; we did not test a refill-aware policy.
- **24 GiB, threshold=0:** **123.17 s**, **1,262,080 external-hit tokens** (fastest cell).
- **24 GiB, threshold=2:** **154.44 s** (**25.4% longer**), hits dropped **21.0%** to **997,376**.

This echoes [EfficientAgent](https://arxiv.org/abs/2609.33762) ([official code](https://github.com/KunmingSHAO/efficientagent_release)): the host tier needs to retain the concurrent reuse working set. In our single-run matrix, turning on a static write filter with the 24 GiB pool coincided with fewer reusable hits and a longer total time; this alone does not establish the causal contribution of each missed block.

![Figure 07: eight-agent working-set and write-filter scorecards](figures/fig7_cpu_cache_policy_matrix.png)

*Starred transfer counters first appeared during replay, so initial values and measured deltas are unknown; GB is decimal.* `store_threshold=2` requires a chunk to be offered for storage twice before it is eligible. `CPU_CACHE_USAGE_PERC` measures slots held by active transfers, not all resident cache contents. [vLLM KV offloading usage](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [CPUOffloadingSpec API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/kv_offload/cpu/spec/)

For related work on cache-pressure feedback, see [When Cache Pressure Becomes a Trap: Metastability in Agent Serving](https://arxiv.org/abs/2611.02543). That paper examines a different disaggregated serving setup; this experiment did not test metastability.

**Bottom line:** Single-GPU KV offloading isn't “free speed” and it isn't “always slower.” It's a transport + working-set problem. Size your host pool against the concurrent working set, verify pinned DMA actually works on your platform, and gate outputs before trusting the speedup.

[Part 2 reproduction](#reproduce-the-tools-and-figures) · [Benchmark harness](../README.md#reproducing-the-experiments) · [Bundled relative Nsight intervals and plot data](figures/trace-data.json) · [WSL 2 verification on vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514)

## Reproduce the tools and figures

Install with `python -m pip install -e '.[dev,viz]'` and run `python scripts/generate_blog_charts.py`. The [bundled figure data](figures/trace-data.json) includes the relative Nsight intervals, client interval statistics and per-run measurements for the sweep and matrix. PNG and SVG are generated together.

In a versioned vLLM environment, `VLLM_WSL2_ENABLE_PIN_MEMORY=1 OFFLOAD_GIB=24 STORE_THRESHOLD=2 bash scripts/serve.sh native-filtered --kv-cache-dtype fp8 --kv-cache-memory-bytes 5637144576` selects the Native store policy. Set `STORE_THRESHOLD=0` for unrestricted admission. On the reference machine the 24 GiB arm required a private Docker shared-memory mount, configured with `--shm-size=28g`.

For the MP check, start a separate LMCache 0.5.8 service with `lmcache server --host 127.0.0.1 --port 5555 --http-host 127.0.0.1 --http-port 8080 --chunk-size 256 --l1-size-gb 12 --supported-transfer-mode engine_driven`. That configuration selects inline transport when the server offers no named shared-memory pool. Start vLLM with `VLLM_BATCH_INVARIANT=1 PYTHONHASHSEED=0 bash scripts/serve.sh lmcache-mp --port 18000 --revision b968826d9c46dd6066d109eabc6255188de91218 --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 --max-model-len 32768 --max-num-seqs 2 --max-num-batched-tokens 4096 --kv-cache-memory-bytes 5368709120 --enforce-eager`. The launcher defaults to engine-driven transfer and disables VMM. When using both services in Docker, use the same host network and IPC namespace, as in the measured deployment.

Run `agent-kv-cache-gate --backend lmcache-mp --lmcache-metrics-url http://127.0.0.1:8080/metrics --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 --output results/mp-gate-001` against freshly started, dedicated services. The gate saves each metrics scrape and checks the final revisit for CPU hits, loaded chunks and token equality. A counter first exported on the revisit is retained with a null measured delta.

**References & Artifacts**

- **Repo & Part 2 Writeup:** [peter941221/agent-kv-offload-bench](https://github.com/peter941221/agent-kv-offload-bench) · [Part 2 notes](part-2.md).
- **vLLM Upstream Fix & My WSL 2 Verification:** [vLLM Issue #61052](https://github.com/vllm-project/vllm/issues/61052) · [vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054) · [RTX 5090 / WSL 2 Verification Comment](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514).
- **vLLM Official Docs:** [KV Offloading Usage Guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [CPUOffloadingSpec API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/kv_offload/cpu/spec/) · [Environment Variables](https://docs.vllm.ai/en/stable/configuration/env_vars/).
- **Concurrent Agent KV Offloading Literature:** [*EfficientAgent: What Makes KV Cache Offloading Work for Concurrent Agents?*](https://arxiv.org/abs/2609.33762) ([code](https://github.com/KunmingSHAO/efficientagent_release)) · [*When Cache Pressure Becomes a Trap: Metastability in Agent Serving*](https://arxiv.org/abs/2611.02543).
- **LMCache MP Architecture & Agentic Benchmarks:** [LMCache v0.5.8 Release](https://blog.lmcache.ai/en/2026/12/01/lmcache-v0-5-8-release/) · [LMCache MP Deployment Guide](https://docs.lmcache.ai/mp/deployment.html) · [Benchmarking LMCache for Multi-Turn Agentic Workloads](https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/).
- **Batch Invariance & Floating-Point Nondeterminism:** [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).
