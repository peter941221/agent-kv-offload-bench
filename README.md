# agent-kv-offload-bench

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![GPU](https://img.shields.io/badge/GPU-RTX%205090-76B900?logo=nvidia&logoColor=white)](docs/part-2.md)
[![Platform](https://img.shields.io/badge/Platform-WSL%202-2563EB)](docs/wsl-smoke.md)
[![License](https://img.shields.io/badge/License-MIT-0D9488)](LICENSE)

Single-GPU KV-cache offload, measured from transport and correctness to concurrent agent workloads.

**Choose a chapter:** [Part 2 · When CPU KV offloading beats GPU-only](#part-2-when-pinned-kv-offload-pays-off) · [Part 1 · The original investigation](#part-1-the-original-investigation) · [Reproduce](#reproducing-the-experiments) · [Experiment logs](#detailed-experiment-logs)

---

<a id="part-2-when-pinned-kv-offload-pays-off"></a>
## Part 2: When CPU KV Offloading Actually Beats GPU-Only: 2.3× Throughput, 113 GB of Thrashing, and a vLLM Fix

Last week, CPU KV-cache offloading made my RTX 5090 **36% slower** on four concurrent agents (pageable BF16). This week, on the exact same GPU—using pinned FP8 with [upstream vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054)—it delivered **2.3× higher throughput**. In a separate capacity sweep, shrinking the CPU pool produced **113 GB of writes to host RAM for zero external-hit tokens**.

The comparisons span different builds, KV precision, pool configuration and execution settings, so they don't isolate the effect of any one change. Here's what actually changed when I closed the loop on single-GPU multi-agent KV offloading (RTX 5090, WSL 2, Qwen3-8B, FP8 KV, 5.25 GiB GPU pool). [Part 1 BF16 runs](docs/fixed-input-comparison.md#four-clients-with-a-525-gib-gpu-cache) · [Part 2 setup](docs/part-2.md)

<a id="p2-correctness"></a>
### 1. Fixing the transport—and proving the outputs didn't silently break

In Part 1, turning on pinned memory on WSL 2 crashed vLLM on the first 32K store (CUDA error 700). This time, I tested [upstream vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054) (device-pointer translation for registered host memory) against its exact base commit. The related [vLLM issue #61052](https://github.com/vllm-project/vllm/issues/61052) describes a batched-copy failure on NVIDIA vGPU; the [environment variables documentation](https://docs.vllm.ai/en/stable/configuration/env_vars/) covers the WSL setting.

The unpatched baseline crashed on the first D2H store.

Patched #61054 ran cleanly at **38.25 GB/s D2H / 54.42 GB/s H2D** (BF16) and **34.05 / 50.88 GB/s** (FP8), passed our **32K A → B → A 16-token exact-match gate** under `VLLM_BATCH_INVARIANT=1` in both dtypes, and held **3/6** on our six-question LongBench v2 revisit check (BF16, all six answers unchanged). [My WSL 2 verification](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514) · [Batch invariance background](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

I also re-tested [LMCache 0.5.8](https://blog.lmcache.ai/en/2026/12/01/lmcache-v0-5-8-release/) (MP-only, running on vLLM 0.34.0): default CUDA IPC failed on WSL 2 (`cuIpcGetMemHandle`, CUDA error 2) and pinned named SHM hit CUDA error 700, while [engine-driven + inline](https://docs.lmcache.ai/mp/deployment.html) passed both the 16-token gate and **3/6 → 3/6** LongBench revisit. Bonus surprise: with the default BLAKE3 chunk hash, unsetting `PYTHONHASHSEED` did not zero out hits in this test (**27,775 external-hit tokens** and a **109-chunk loaded counter** observed after revisit in both runs). The chunk counter first appeared on revisit, so its measured delta is unknown. [Earlier LMCache agentic benchmark](https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/) · [Local MP setup](docs/part-2.md#reproduce-the-tools-and-figures)

| Configuration | Transport result | D2H / H2D (GB/s) | 32K gate: matching output tokens | LongBench v2 initial → revisit |
| --- | --- | ---: | ---: | --- |
| Base commit, BF16 | First D2H store failed: CUDA error 700 | — | Not completed | — |
| #61054, BF16 | Pinned transfers completed | 38.25 / 54.42* | 16 / 16 | 3/6 → 3/6; all six choices unchanged |
| #61054, FP8 KV | Pinned transfers completed | 34.05 / 50.88* | 16 / 16 | — |
| LMCache 0.5.8 MP, BF16 | CUDA IPC: error 2; named SHM: error 700; engine-driven inline: passed | — | 16 / 16 | 3/6 → 3/6; all six choices unchanged |
*Transfer rates come from vLLM's accumulated CUDA-event timings. The H2D counter first appeared on revisit; its initial value and measured delta are unknown. The 16-token gate used batch invariance; six LongBench questions are a small consistency probe.*

<a id="p2-overlap"></a>
### 2. The 5-minute control that saved me from a wrong conclusion

On the #61054 build with CUDA Graphs enabled, a **2.36 GB FP8 reload** (45.19 ms, host `cuMemcpyBatchAsync` call 5.26 ms) overlapped GPU graph activity for **23.67 ms**, with **2.63 ms** of individually traced kernel overlap, and finished a 32K revisit in **0.338 s vs. 4.164 s** for GPU-only recompute (background event p99: **17.71 ms vs. 415.49 ms**).

It was tempting to credit CUDA Graphs for unlocking H2D/compute overlap. So I ran one same-build control with `--enforce-eager` turned back on. Even without CUDA Graphs, the H2D copy still overlapped **25.33 ms** of individually traced GPU kernels (5.32 ms host call, 0.353 s revisit, 18.47 ms p99 / 28.38 ms max). **Overlap didn't require CUDA Graphs**—glad I checked before writing the headline.

![Figure 05: matched-build Eager vs. CUDA Graph swimlanes and client intervals](docs/figures/fig5_eager_cuda_graph_overlap.png)

| Path | 32K revisit | Background event gap p99 | Background event gap max |
| --- | ---: | ---: | ---: |
| Pinned FP8 · CUDA Graph | 0.338 s | 17.71 ms | 84.42 ms* |
| Pinned FP8 · Eager | 0.353 s | 18.47 ms | 28.38 ms |
| GPU-only recompute · CUDA Graph | 4.164 s | 415.49 ms | 674.09 ms |
*One capture per path; GPU-only recompute disabled prefix caching. CUDA Graph had one two-token coalesced event, so event gaps are not always individual inter-token latencies. Graph activity intervals may include idle gaps; they are distinct from individually traced kernel intervals. Eager also changes compilation and warmup. Revisit outputs differed from their initial outputs in these timing captures.* [Control setup](docs/part-2.md#reload-and-compute-overlap-without-cuda-graph)

<a id="p2-concurrency"></a>
### 3. Where offloading actually beats GPU-only

On a fixed **6-turn agent replay** (32K → 35.8K prompt tokens, 256 output tokens, 1 s tool wait, two runs per arm, 24 GiB CPU pool):

- **2 agents** (fits in VRAM): Dead tie (**35.06 s GPU-only vs. 35.34 s Native**, zero external-hit tokens).
- **4, 6, and 8 agents** (oversubscribed): GPU-only throughput falls to **43.5 tok/s** (141.2 s / 211.8 s / 282.4 s). Pinned Native holds **~99–100 tok/s** (61.5 s / 92.4 s / 124.1 s)—a steady **~2.3× throughput**.

Even average decode time dropped from **7.13 s → 4.19 s** at N=8. Skipping repeated 32K prefill may help active decoders, but this replay did not isolate the cause of the decode-time change.

**Honest caveat:** N=3 was not tested, and with batch invariance off for timing, only **30/48 N=8 outputs** matched token-for-token between GPU-only and Native in each pair. Speed numbers never replace task-level quality checks.

![Figure 06: throughput and wall time crossover across 2–8 agents](docs/figures/fig6_agent_concurrency_crossover.png)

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
*TTFT is time to first token; p50/p95 are the means of each run's percentile. Queue, prefill and decode are per-request server phase means averaged over two runs; external-hit counts were identical across runs.* [Workload configuration](docs/part-2.md#the-throughput-crossover) · [Per-run measurements](docs/figures/trace-data.json)

<a id="p2-capacity"></a>
### 4. The 113 GB trap: working sets and write filtering

At N=8 (one run per cell), we tested a **2 × 2 capacity × admission sweep** (`store_threshold=0` vs. `2`):

- **10 GiB, threshold=0:** Wrote **113.17 GB** to CPU RAM, got **0 external-hit tokens**, finished in **283.02 s**. This is consistent with cache thrashing.
- **10 GiB, threshold=2:** Skipped **4,263 writes** (93.20 GB* D2H), still got **0 external hits** (**280.43 s**). vLLM's static store filter didn't restore reuse here; we did not test a refill-aware policy.
- **24 GiB, threshold=0:** **123.17 s**, **1,262,080 external-hit tokens** (fastest cell).
- **24 GiB, threshold=2:** **154.44 s** (**25.4% longer**), hits dropped **21.0%** to **997,376**.

This echoes [EfficientAgent](https://arxiv.org/abs/2609.33762) ([official code](https://github.com/KunmingSHAO/efficientagent_release)): the host tier needs to retain the concurrent reuse working set. In our single-run matrix, turning on a static write filter with the 24 GiB pool coincided with fewer reusable hits and a longer total time; this alone does not establish the causal contribution of each missed block.

![Figure 07: eight-agent working-set and write-filter scorecards](docs/figures/fig7_cpu_cache_policy_matrix.png)

*Starred transfer counters first appeared during replay, so initial values and measured deltas are unknown; GB is decimal.* `store_threshold=2` requires a chunk to be offered for storage twice before it is eligible. `CPU_CACHE_USAGE_PERC` measures slots held by active transfers, not all resident cache contents. [vLLM KV offloading usage](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [CPUOffloadingSpec API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/kv_offload/cpu/spec/)

For related work on cache-pressure feedback, see [When Cache Pressure Becomes a Trap: Metastability in Agent Serving](https://arxiv.org/abs/2611.02543). That paper examines a different disaggregated serving setup; this experiment did not test metastability.

**Bottom line:** Single-GPU KV offloading isn't “free speed” and it isn't “always slower.” It's a transport + working-set problem. Size your host pool against the concurrent working set, verify pinned DMA actually works on your platform, and gate outputs before trusting the speedup.

[Part 2 notes and reproduction](docs/part-2.md) · [Benchmark harness](#reproducing-the-experiments) · [Bundled relative Nsight intervals and plot data](docs/figures/trace-data.json) · [WSL 2 verification on vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514)

**References & Artifacts**

- **Repo & Part 2 Writeup:** [peter941221/agent-kv-offload-bench](https://github.com/peter941221/agent-kv-offload-bench) · [Part 2 notes](docs/part-2.md).
- **vLLM Upstream Fix & My WSL 2 Verification:** [vLLM Issue #61052](https://github.com/vllm-project/vllm/issues/61052) · [vLLM PR #61054](https://github.com/vllm-project/vllm/pull/61054) · [RTX 5090 / WSL 2 Verification Comment](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514).
- **vLLM Official Docs:** [KV Offloading Usage Guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) · [CPUOffloadingSpec API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/kv_offload/cpu/spec/) · [Environment Variables](https://docs.vllm.ai/en/stable/configuration/env_vars/).
- **Concurrent Agent KV Offloading Literature:** [*EfficientAgent: What Makes KV Cache Offloading Work for Concurrent Agents?*](https://arxiv.org/abs/2609.33762) ([code](https://github.com/KunmingSHAO/efficientagent_release)) · [*When Cache Pressure Becomes a Trap: Metastability in Agent Serving*](https://arxiv.org/abs/2611.02543).
- **LMCache MP Architecture & Agentic Benchmarks:** [LMCache v0.5.8 Release](https://blog.lmcache.ai/en/2026/12/01/lmcache-v0-5-8-release/) · [LMCache MP Deployment Guide](https://docs.lmcache.ai/mp/deployment.html) · [Benchmarking LMCache for Multi-Turn Agentic Workloads](https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/).
- **Batch Invariance & Floating-Point Nondeterminism:** [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

---

## Part 1: The original investigation

[Back to Part 2](#part-2-when-pinned-kv-offload-pays-off) · [Part 1 full writeup](#1-the-question) · [Reproduce](#reproducing-the-experiments)

**Does CPU KV-cache offloading contend with decode on a single GPU?**  
Reproducible benchmark harness, Nsight Systems traces, and engineering writeup on RTX 5090 + WSL 2 (`vLLM 0.33.0`, `Qwen/Qwen3-8B`).

> **TL;DR**
> - **Reload and model compute ran in separate windows in these traces.** Across four profiled reload paths, same-context kernel overlap was `0.000–0.007 ms`, including two tiny bookkeeping kernels. In a separate microbenchmark, submitting transfers alongside FP16 matrix-vector multiplies increased time per operation by `9.0%`. [Engine traces](#3-inside-vllm-what-the-timeline-shows) · [Hardware control](docs/pcie-microbenchmark.md)
> - **Pinned reload finished in `0.380 s` vs. `4.204 s` for recompute on a concurrent 32K pair.** In one profiled run per path with an experimental WSL 2 pointer hook, the `2.36 GB` FP8 copy took `42.9 ms`. The active decoder saw one `56.4 ms` token gap vs. eight `291–658 ms` gaps during recompute. The pinned reload returned different token IDs from the first visit. [Runs 022 and 024](docs/wsl-pinned-memory.md#asynchronous-alias-trace-and-fp8-recompute-control)
> - **At four clients, pageable offload took `36%` longer than GPU-only.** Native (`16 GiB` CPU) averaged `270.8 s` vs. `198.9 s` across two runs per mode, with longer queue and prefill times. Scheduler samples saw at most one running request in both modes. One GPU-only FP8 run doubled cache capacity (`38.2K -> 76.4K` tokens), reached two sampled running requests, and finished in `143.7 s`. [Fixed-input replay](docs/fixed-input-comparison.md)
> - **Check output before trusting the speedup.** Deprecated in-process LMCache finished one three-client replay in `84.5 s`, then fell from `3/6` to `0/6` on a separate LongBench v2 revisit probe despite positive retrieval logs. GPU-only cached output also diverged in a default-mode check. With `VLLM_BATCH_INVARIANT=1`, the tested GPU-only and Native sequences matched their own cold outputs. [Answer check](docs/fixed-input-comparison.md#six-question-answer-check) · [Exact-match controls](docs/consistency-capacity.md)

**Quick links:** [Full Writeup](#1-the-question) · [Takeaways](#7-what-to-actually-do) · [Reproduce](#reproducing-the-experiments) · [Experiment Docs](#detailed-experiment-logs) · [MIT License](LICENSE)

---

## 1. The Question

So, you want to run 3 or 4 long-context agents on a single GPU, and you're running out of VRAM for KV cache.

Shreyansh asked this in the GPU MODE Discord (`#general`, Nov 30): if you offload KV cache to CPU RAM instead of dropping it, will copying it back to the GPU fight with active decoding for bandwidth—or is offloading still faster than recomputing prefill?

Ask around and you get two opposite pieces of folk wisdom. "Turn on CPU offload, it's free speed!" Or: "Never offload on one GPU, PCIe copies will choke your decode!"

Start with the timeline. A bandwidth collision needs the copy and the decoder to run at the same time. And if your GPU cache only fits one 32K sequence, the number of requests that fit on the GPU is a separate constraint.

Instead of guessing, we profiled `Qwen/Qwen3-8B` on a single RTX 5090 (WSL 2, vLLM `0.33.0`, eager mode) to see where the time actually goes.

## 2. First Principles: Can PCIe Traffic Even Choke Decode?

Before opening vLLM, let's check what the hardware itself does.

Serving splits into two phases. **Prefill** processes the prompt and builds the key-value (KV) cache that attention reuses. **Decode** generates tokens one step at a time and reads cached keys and values from GPU memory. Small-batch decode can be limited by memory bandwidth. For `Qwen3-8B` at 32,000 tokens, the measured reloads moved about `4.68 GB` in BF16 or `2.36 GB` in FP8. [BF16 trace](docs/overlap-wsl.md) · [FP8 trace](docs/wsl-pinned-memory.md)

Reloading gigabytes over PCIe while another request is decoding *sounds* risky. Both use the RTX 5090's GDDR7 memory. Our standalone test runs `64 MiB` pinned copies in both directions (host-to-device and device-to-host) on separate CUDA streams while an FP16 matrix-vector multiply (GEMV) loop runs. It's a small proxy for bandwidth-sensitive compute. [RTX 5090 specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) · [Microbenchmark code](benchmarks/pcie_microbench.py)

| Workload | Median PCIe Bandwidth | FP16 GEMV Throughput | Time per GEMV Operation |
| --- | --- | --- | --- |
| Standalone H2D / D2H | `56.4` / `41.9 GB/s` | — | — |
| Standalone FP16 GEMV | — | `11,625 ops/s` | `1.00x` |
| H2D + D2H + GEMV (concurrent streams) | `28.0` / `26.8 GB/s` | `10,661 ops/s` | `1.09x` (`9.0%` slower) |

With PCIe transfers submitted in both directions alongside GEMV, an operation took **9% longer** in this test. CUDA event windows bound possible overlap, and a GPU trace is needed to establish actual simultaneous execution. The next question is what the timeline shows inside vLLM. [Microbenchmark limits](docs/pcie-microbenchmark.md)

## 3. Inside vLLM: What the Timeline Shows

Now let's look at the actual engine ([`benchmarks/overlap_probe.py`](benchmarks/overlap_probe.py)). We start one request decoding, then send a second 32K prompt whose KV cache was evicted to CPU RAM, and capture the GPU timeline with Nsight Systems.

![Nsight Systems execution swimlanes and 4-path summary](docs/figures/fig1_nsys_serialization.png)

Across the four reload paths we traced, **we saw no substantial overlap with model compute in the captured serving process and CUDA context**. The traces include 32K reloads against both short and long active requests.

- **Native BF16 (Pageable, `4.68 GB`):** Two independent runs took `865.9 ms` and `920.4 ms` for the H2D copy. Same-context compute overlap was `0.000 ms`, and `cuMemcpyBatchAsync` returned within `0.15 ms` of the copy finishing.
- **Native FP8 (Pageable, `2.36 GB`):** `279.2 ms` (`~8.5 GB/s`), `cuMemcpyBatchAsync` blocked the host for `279.4 ms`, `0.000 ms` compute overlap.
- **LMCache BF16 (in-process):** Instead of `cudaMemcpy`, LMCache ran 125 custom `load_and_reshape_multi_layer_kernel` launches spanning `61.2 ms` (`63.4 ms` NVTX retrieve range), again with `0.000 ms` compute overlap.
- **Native FP8 (Pinned via WSL alias, `2.36 GB`):** The copy took `42.9 ms` (`~55.0 GB/s`), close to our standalone H2D rate. The host spent `37.5 ms` in `cuMemcpyBatchAsync`, and model compute on stream 7 resumed `0.11 ms` after the transfer ended. Two tiny bookkeeping kernels accounted for `0.007 ms` of overlap.

The timeline shows when the work ran. The driver call, memory type, and other dependencies are possible explanations for those separate windows. That leaves a practical question for this setup. **How long is the reload pause compared with recomputing 32K tokens?** [BF16 and LMCache traces](docs/overlap-wsl.md) · [FP8 traces](docs/wsl-pinned-memory.md)

## 4. Pinned vs. Pageable vs. Chunked Prefill

To test Pinned vs. Pageable vs. Recompute head-to-head on the same `5.25 GiB` FP8 setup, we first had to get pinned memory working on WSL 2.

By default, vLLM sets `PIN_MEMORY=False` on WSL 2 and falls back to pageable copies (`5–8.5 GB/s`). Forcing `VLLM_WSL2_ENABLE_PIN_MEMORY=1` crashed on the very first 32K offload with `CUDA error 700` (illegal address). Binary isolation traced the crash to passing the host `mmap` pointer straight into `cuMemcpyBatchAsync` ([`benchmarks/wsl_registered_copy_probe.py`](benchmarks/wsl_registered_copy_probe.py)). Swapping those pointers for the GPU-visible `device_pointer` alias from `cudaPointerGetAttributes` ([`benchmarks/wsl_alias_diagnostic/async_alias.py`](benchmarks/wsl_alias_diagnostic/async_alias.py)) gave us clean `~55 GB/s` pinned transfers with no extra syncs. *(This hook is an experiment-only diagnostic, not a production patch.)*

On the same FP8 cache configuration, we revisited an evicted 32K prompt while another 32K request was mid-decode. Each path is one profiled run, and the pinned and recompute runs share the experimental hook. [Run configurations](docs/wsl-pinned-memory.md#asynchronous-alias-trace-and-fp8-recompute-control)

![Concurrent 32K Decode inter-token latency across Pinned, Pageable, and Recompute](docs/figures/fig2_decode_itl_spikes.png)

Every path pauses the active decoder, just in completely different shapes:

- **Pinned reload (`022`):** The reloaded 32K request finished in `0.380 s`. The active decoder hit **one `56.4 ms` spike** on top of its `~13 ms` baseline (`p99 = 19.4 ms`) and moved on. The reloaded request's output token IDs differed from its first visit, as they did in the pageable control.
- **Pageable reload (`006`):** The reloaded request took `0.649 s`, and the active decoder took **one `297.1 ms` hit** (`p99 = 20.7 ms`). In BF16 (`4.68 GB`), that single pause blew out to `~1 s` (`1,033.8 ms`).
- **Recompute prefill (`024`):** With `max_num_batched_tokens=4096`, the server worked through the prompt in eight prefill chunks. The active decoder saw **eight consecutive `291.2–658.3 ms` token gaps** and a full-stream `p99` of `419.1 ms`. The recomputed request took `4.204 s`, or `11.1x` the pinned request's elapsed time in this pair.

That result is a timing comparison on two requests. What happens when four clients share the GPU and the offload path uses pageable memory?

## 5. Multi-Agent Reality: Capacity Sets Concurrency

To test the real 3–4 agent loop, we replayed identical 6-turn fixed-input traces (`32,000` -> `35,840` prompt tokens, `256` generated tokens per turn, `1 s` client tool wait) against a `5.25 GiB` GPU KV pool (`38,224` tokens in BF16, `76,448` in FP8) and a `16 GiB` CPU pool.

![3-4 agent closed-loop wall time and N=4 phase breakdown](docs/figures/fig3_multi_agent_capacity.png)

At `N=4`, **Pageable Native took 36% longer than GPU-only (`270.8 s` vs. `198.9 s`, two runs per mode)**, even though Native got `406,720` external prefix-cache hits and cut newly computed KV tokens from `768,080` to `361,360`. GPU-only reused any prefix still in GPU memory and recomputed what was missing. Outputs matched across repeats within each mode and on 19 of 24 requests between modes. [Paired runs](docs/fixed-input-comparison.md#four-clients-with-a-525-gib-gpu-cache)

Why? Look at the server phase averages in the middle panel:

- **Average decode time stayed close.** `4.05 s` on GPU-only vs. `3.92 s` on Native.
- **Queue and prefill got longer.** Queue rose from `21.5 s` to `28.8 s`, and prefill from `4.2 s` to `7.0 s`. The BF16 pool holds `38,224` tokens, enough for one full 35.8K context at a time, and the roughly one-second scheduler samples saw at most one running request in both modes. The phase averages show where requests spent more time. The replay didn't isolate how much each transfer contributed.
- **CPU capacity made a big difference in the exploratory replay.** The `12 GiB` run saw zero external hits in `~536 s`; the later `16 GiB` replay saw `406,720` in `~350 s`. That's one run per pool size in a fixed order. [Capacity exploration](docs/multi-agent-explore.md#four-client-cpu-capacity-intervention)
- **FP8 KV fit two full contexts.** It doubled GPU capacity to `76,448` tokens, and the scheduler samples saw two running requests. GPU-only FP8 finished in `143.7 s` at four clients (`28%` below the BF16 GPU-only mean) and `93.3 s` at three clients, with one FP8 run at each client count. [Additional backends](docs/fixed-input-comparison.md#reverse-order-replay-and-additional-backends)

At `N=3` (`18` requests), Native finished ahead of GPU-only in both paired comparisons (`139.9 s` vs. `142.5 s`, and `122.1 s` vs. `154.6 s` in reverse order), with `473,040` external hits. Deprecated in-process LMCache finished fastest at `84.5 s` in its one replay.

Until we checked whether the answers were still right.

## 6. Speed Without Correctness Is a Trap

Before trusting any cache path, we ran two correctness checks: a 6-question LongBench v2 probe (`24K–32K` tokens, greedy A–D, initial answer vs. revisit after GPU eviction) and a strict 32K greedy 16-token equality gate (`A -> B -> A`).

![LongBench v2 accuracy collapse, logprob tie-break drift, and 32K gate matrix](docs/figures/fig4_quality_engineering_pitfalls.png)

Two failures jumped out:

1. **LMCache dropped from `3/6` to `0/6` on revisit.** GPU-only, Native, and FP8 KV each scored `3/6` on both visits with all six answers unchanged. In-process LMCache logged retrieval on all six revisits and gave the same answer on only two. It also failed the separate 32K `A -> B -> A` equality check with `VLLM_BATCH_INVARIANT=1` (`55555e` -> `844444`). The cause of the mismatch remains open. [Answer check](docs/fixed-input-comparison.md#six-question-answer-check) · [Exact-match controls](docs/consistency-capacity.md)
2. **Even GPU-only prefix hits can change greedy output.** In the default 32K check, cold and cached outputs diverged at token #2. The reported log probabilities went from `'5': -2.619, '0': -2.744` cold to about `-2.636` for both on the cache hit, which picked `'0'`. In separate runs with `VLLM_BATCH_INVARIANT=1`, GPU-only and Native each matched their own cold 16-token output. [Candidate scores](docs/cache-gate.md#exploratory-log-probability-control) · [Batch-invariant checks](docs/consistency-capacity.md)

## 7. What to Actually Do

All measurements here come from one RTX 5090 under Windows/WSL 2 (`vLLM 0.33.0`, eager mode, `Qwen3-8B`, synthetic closed-loop prompts and a six-question LongBench v2 probe). Here's what I'd check first on a similar setup.

| Your situation | Best move | Why |
| --- | --- | --- |
| Single GPU fitting one full context | **Try FP8 KV first and check answer quality** | The FP8 pool fit two 35.8K contexts and finished one N=4 run in `143.7 s`. The separate six-question check scored `3/6` on both visits. |
| High prefix reuse with confirmed pinned transfers | **Measure Native offload against recompute and check the returned tokens** | The pinned run finished in `0.380 s` vs. `4.204 s` for recompute, but the reload output differed from the cold output. Size the CPU pool against your own working set. |
| Pageable transfers on WSL 2 (`PIN_MEMORY=False`) | **Keep GPU-only as your comparison point** | At N=4, pageable Native took `36%` longer in the paired replay. Check Nsight `source_memory_kind` to see which kind of host memory was used. |
| Deploying an external KV connector | **Run an `A -> B -> A` gate and an answer-quality check** | An exact-match gate checks generated tokens, and an answer-quality check caught the LMCache revisit score dropping from `3/6` to `0/6`. |

---

## Reproducing the Experiments

From the repo root, install the harness and run the tests with Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

### Run a 32K Native reload check

Start here to see whether a return visit actually uses CPU-cached KV. Use a Linux or WSL 2 shell from the repo root, with GPU-enabled Docker, room for Qwen3-8B and a 5 GiB GPU cache, and at least 12 GiB of host memory available for the offload pool in addition to the server's own memory. The first run downloads the image and model. If the named volume already has the fixed model revision and required kernels, you can export `HF_HUB_OFFLINE=1` before starting the container.

```bash
IMAGE=lmcache/vllm-openai@sha256:70ae54404b399d30dae6b30f73c686627973bbb0a6ac3e2c07146eaded45b621
REV=b968826d9c46dd6066d109eabc6255188de91218
MODEL=Qwen/Qwen3-8B

docker run -d --rm --name kv-readme-gate --user 0 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --mount "type=bind,source=$PWD,target=/work" \
  -v agent-kv-bench-hf:/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface -e HF_HUB_OFFLINE \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_BATCH_INVARIANT=1 \
  --entrypoint /opt/venv/bin/vllm "$IMAGE" serve "$MODEL" \
  --served-model-name "$MODEL" --revision "$REV" --tokenizer-revision "$REV" \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.70 \
  --kv-cache-memory-bytes 5368709120 --enable-prefix-caching \
  --max-num-seqs 2 --max-num-batched-tokens 4096 --enforce-eager \
  --kv-offloading-backend native --kv-offloading-size 12
```

Check `docker logs kv-readme-gate` for `Application startup complete`. With the server still fresh, run A, a different 32K prompt B to put pressure on the GPU cache, then A again. Pick a new output directory for each run.

```bash
docker exec -e PYTHONPATH=/work/src kv-readme-gate \
  /opt/venv/bin/python -m agent_kv_bench.cache_gate \
  --base-url http://127.0.0.1:8000 --model "$MODEL" --tokenizer-revision "$REV" \
  --context-tokens 32000 --output-tokens 16 --settle-seconds 10 \
  --output /work/results/readme-native-gate-001

cat results/readme-native-gate-001/gate.json
docker stop kv-readme-gate
```

Read `checks` in `gate.json`. A partial GPU miss, positive external hits, and a nonzero Native load counter provide evidence of CPU reload. `same_greedy_output_tokens` compares the 16 generated tokens on A's two visits. All four checks must pass. If `load_bytes_before` and `load_bytes_delta` are null but the load counter appears after the revisit, the counter can still support a reload without a measurable delta. This run uses batch invariance for the functional check. Use the experiment-specific configurations for timing comparisons. [Gate checks](docs/cache-gate.md) · [Batch-invariant control](docs/consistency-capacity.md)

On our WSL 2 run, the gate passed with `4,368` GPU-hit tokens, `27,632` external-hit tokens, and a newly reported load counter of `4,074,504,192` bytes.

### Dig into the timings

Follow the [Experiment Protocol](docs/protocol.md) for controlled timing runs:

- **PCIe + GEMV microbenchmark:** `benchmarks/pcie_microbench.py` (see [PCIe Microbenchmark](docs/pcie-microbenchmark.md))
- **Concurrent reload vs. decode + Nsight capture:** `benchmarks/overlap_probe.py` & `benchmarks/nsys_overlap_report.py` (see [Overlap Probe](docs/overlap-wsl.md))
- **Multi-agent closed-loop workload & fixed-input replay:** `agent-kv-bench` & `agent-kv-trace` (see [Fixed-Input Comparison](docs/fixed-input-comparison.md))

### Regenerate the figures

All seven figures rebuild from a fresh clone without a GPU. The first two and the three Part 2 figures use [bundled plot data](docs/figures/trace-data.json) extracted from the original Nsight exports and the client token timings. It contains relative timings and plotted measurements. [Trace notes](docs/wsl-pinned-memory.md#asynchronous-alias-trace-and-fp8-recompute-control)

```bash
pip install -e '.[viz]'
MPLBACKEND=Agg python scripts/generate_blog_charts.py
```

## Detailed Experiment Logs

- [Experiment Protocol](docs/protocol.md) — fixed revisions, closed-loop replay caveats, and metric rules
- [WSL 2 Smoke Test](docs/wsl-smoke.md) — initial RTX 5090 + WSL 2 setup
- [Offload Validation](docs/offload-validation.md) — vLLM 0.34.0 vs. 0.33.0 Native, LMCache, and FP8 checks
- [PCIe Microbenchmark](docs/pcie-microbenchmark.md) — standalone pinned H2D/D2H + FP16 GEMV baseline
- [Long-Context Preflight](docs/long-context-preflight.md) — 28K N=1 / N=4 exploratory runs
- [Cache Gate](docs/cache-gate.md) — 32K `A -> B -> A` reload gate and logprob tie-break check
- [Quality Probe](docs/quality-probe.md) — 32K synthetic QA cold/hot/revisit checks
- [Consistency & Capacity](docs/consistency-capacity.md) — `VLLM_BATCH_INVARIANT=1` controls and 6-turn capacity math
- [Overlap Probe (WSL 2)](docs/overlap-wsl.md) — Nsight traces for Pageable Native (BF16/FP8) and LMCache
- [WSL Pinned-Memory Investigation](docs/wsl-pinned-memory.md) — isolating `CUDA error 700`, pointer-alias Pinned trace (`022`), and FP8 recompute control (`024`)
- [Multi-Agent Explore](docs/multi-agent-explore.md) — 12 GiB vs. 16 GiB CPU capacity cliff
- [Fixed-Input Comparison](docs/fixed-input-comparison.md) — paired N=3 / N=4 replays and LongBench v2 check
