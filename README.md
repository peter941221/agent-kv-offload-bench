# agent-kv-offload-bench

**Does CPU KV-cache offloading contend with decode on a single GPU?**  
Reproducible benchmark harness, Nsight Systems traces, and engineering writeup on RTX 5090 + WSL 2 (`vLLM 0.33.0`, `Qwen/Qwen3-8B`).

> **TL;DR**
> - **No PCIe/HBM bandwidth collision in vLLM:** Across all four profiled reload paths, vLLM and the CUDA driver serialize H2D copies and model compute (`0.000–0.007 ms` same-context kernel overlap), even though bare hardware (`pcie_microbench.py`) slows FP16 GEMV by only `9.0%` under simultaneous bidirectional DMA.
> - **Pinned transfers beat chunked prefill by 11x on a concurrent 32K pair:** Once we bypassed a WSL 2 `CUDA error 700` bug via a `cudaPointerGetAttributes` pointer-alias hook, a `2.36 GB` FP8 reload took `42.9 ms` (`~55 GB/s`, one `56.4 ms` decode spike, `0.380 s` total) vs. `4.204 s` for recomputing prefill (eight consecutive `291–658 ms` decode stalls).
> - **At N=4 closed-loop concurrency, GPU capacity beats CPU offload:** Pageable Native (`16 GiB` CPU) ran `36%` slower than GPU-only recompute (`270.8 s` vs. `198.9 s`) via Queue (`+34%`) and Prefill (`+65%`) inflation while stuck at `max_running=1`. **FP8 KV cache** doubled GPU capacity (`38.2K -> 76.4K` tokens), unlocked `max_running=2`, and cut N=4 wall time to `143.7 s` (`-28%`).
> - **Correctness gates are non-negotiable:** Deprecated in-process LMCache ran fastest at N=3 (`84.5 s`), then collapsed from `3/6` to `0/6` on LongBench v2 revisits despite confirmed retrieval logs. Even GPU-only prefix hits drift on greedy tie-breaks unless `VLLM_BATCH_INVARIANT=1` is set.

**Quick links:** [Full Writeup](#1-the-question) · [Takeaways](#7-what-to-actually-do) · [Reproduce](#reproducing-the-experiments) · [Experiment Docs](#detailed-experiment-logs) · [MIT License](LICENSE)

---

## 1. The Question

So, you want to run 3 or 4 long-context agents on a single GPU, and you're running out of VRAM for KV cache.

Shreyansh asked this in the GPU MODE Discord (`#general`, Nov 30): if you offload KV cache to CPU RAM instead of dropping it, will copying it back to the GPU fight with active decoding for bandwidth—or is offloading still faster than recomputing prefill?

Ask around and you get two opposite pieces of folk wisdom. "Turn on CPU offload, it's free speed!" Or: "Never offload on one GPU, PCIe copies will choke your decode!"

Both guesses miss what actually happens. If your copy and your decode kernels never even run at the same time, arguing about PCIe contention is a waste of time. And if your GPU only fits one 32K sequence at once, CPU offload won't save you from a concurrency bottleneck.

Instead of guessing, we profiled `Qwen/Qwen3-8B` on a single RTX 5090 (WSL 2, vLLM `0.33.0`, eager mode) to see where the time actually goes.

## 2. First Principles: Can PCIe Traffic Even Choke Decode?

Before opening vLLM, let's check what the hardware itself does.

LLM serving splits into two phases with different bottlenecks. **Prefill** reads the whole prompt at once and is compute-bound. **Decode** generates one token at a time, streaming the entire KV cache from HBM at every step, so it is memory-bandwidth-bound. For `Qwen3-8B` at 32K tokens, that KV cache is `4.68 GB` in BF16 (or `2.36 GB` in FP8).

Reloading gigabytes over PCIe while another request is decoding *sounds* risky—both have to touch HBM. To measure that collision on bare hardware, we wrote a small standalone test ([`benchmarks/pcie_microbench.py`](benchmarks/pcie_microbench.py)): saturate an RTX 5090 with `64 MiB` pinned H2D and D2H copies on separate CUDA streams while running an FP16 GEMV loop (the same memory-bound shape as single-batch decode).

| Workload (`results/pcie-wsl.json`) | Median PCIe Bandwidth | FP16 GEMV Throughput | GEMV Slowdown |
| --- | --- | --- | --- |
| Standalone H2D / D2H | `56.4` / `41.9 GB/s` | — | — |
| Standalone FP16 GEMV | — | `11,625 ops/s` | `1.00x` |
| H2D + D2H + GEMV (concurrent streams) | `28.0` / `26.8 GB/s` | `10,661 ops/s` | `1.09x` (`9.0%` slower) |

Even when hammering PCIe in both directions at once, decode-like compute only slowed down by **9%**. At the hardware level, PCIe traffic barely touches decode.

So if the hardware overlaps them just fine, what happens inside a real inference engine?

## 3. Inside vLLM: No Contention, Just Serialization

Now let's look at the actual engine ([`benchmarks/overlap_probe.py`](benchmarks/overlap_probe.py)). We start one request decoding, then send a second 32K prompt whose KV cache was evicted to CPU RAM, and capture the GPU timeline with Nsight Systems.

![Nsight Systems execution swimlanes and 4-path summary](docs/figures/fig1_nsys_serialization.png)

Across all four reload paths we traced, **the copy and the model compute never overlap**:

- **Native BF16 (Pageable, `4.68 GB`):** Two independent runs took `865.9 ms` and `920.4 ms` for the H2D copy. Same-context compute overlap was `0.000 ms`, and `cuMemcpyBatchAsync` did not even return to the CPU until `0.15 ms` before the copy finished.
- **Native FP8 (Pageable, `2.36 GB`):** `279.2 ms` (`~8.5 GB/s`), `cuMemcpyBatchAsync` blocked the host for `279.4 ms`, `0.000 ms` compute overlap.
- **LMCache BF16 (in-process):** Instead of `cudaMemcpy`, LMCache ran 125 custom `load_and_reshape_multi_layer_kernel` launches spanning `61.2 ms` (`63.4 ms` NVTX retrieve range), again with `0.000 ms` compute overlap.
- **Native FP8 (Pinned via WSL alias, `2.36 GB`):** The actual DMA dropped to `42.9 ms` (`~55.0 GB/s`), close to our microbenchmark ceiling. Even then, `cuMemcpyBatchAsync` blocked the host thread for `37.5 ms` while processing the 9,216 scattered copy descriptors, and compute stream 7 waited until `0.11 ms` after the H2D transfer finished (`0.007 ms` overlap from two tiny bookkeeping kernels).

So the hardware collision people worry about does not happen here because vLLM and the CUDA driver serialize the work. On a single GPU, the real question is much simpler: **how painful is that one reload pause compared to recomputing 32K tokens?**

## 4. Pinned vs. Pageable vs. Chunked Prefill

To test Pinned vs. Pageable vs. Recompute head-to-head on the same `5.25 GiB` FP8 setup, we first had to get pinned memory working on WSL 2.

By default, vLLM sets `PIN_MEMORY=False` on WSL 2 and falls back to pageable copies (`5–8.5 GB/s`). Forcing `VLLM_WSL2_ENABLE_PIN_MEMORY=1` crashed on the very first 32K offload with `CUDA error 700` (illegal address). Binary isolation traced the crash to passing the host `mmap` pointer straight into `cuMemcpyBatchAsync` ([`benchmarks/wsl_registered_copy_probe.py`](benchmarks/wsl_registered_copy_probe.py)). Swapping those pointers for the GPU-visible `device_pointer` alias from `cudaPointerGetAttributes` ([`benchmarks/wsl_alias_diagnostic/async_alias.py`](benchmarks/wsl_alias_diagnostic/async_alias.py)) gave us clean `~55 GB/s` pinned transfers with no extra syncs. *(This hook is an experiment-only diagnostic, not a production patch.)*

With all three paths running on the same FP8 config, we fired an evicted 32K prompt while another 32K request was mid-decode:

![Concurrent 32K Decode inter-token latency across Pinned, Pageable, and Recompute](docs/figures/fig2_decode_itl_spikes.png)

Every path pauses the active decoder, just in completely different shapes:

- **Pinned reload (`022`):** The reloaded 32K request finished in `0.380 s`. The active decoder hit **one `56.4 ms` spike** on top of its `~13 ms` baseline (`p99 = 19.4 ms`) and moved on.
- **Pageable reload (`006`):** The reloaded request took `0.649 s`, and the active decoder took **one `297.1 ms` hit** (`p99 = 20.7 ms`). In BF16 (`4.68 GB`), that single pause blew out to `~1 s` (`1,033.8 ms`).
- **Recompute prefill (`024`):** With `max_num_batched_tokens=4096`, chunked prefill splits the 32K prompt into eight 4K chunks so the active decoder can step between them. Each chunk attends over a longer prefix than the last, so the decoder froze **eight times in a row (`291.2` -> `658.3 ms`)**—nearly 4 seconds of stalls, pushing all-stream `p99` to `419.1 ms` and total request time to `4.204 s` (`11.1x` slower than Pinned reload).

Looking at two requests, Pinned offload wins easily. So why did CPU offloading *lose* by 36% when we scaled up to four concurrent agents?

## 5. Multi-Agent Reality: Capacity Sets Concurrency

To test the real 3–4 agent loop, we replayed identical 6-turn fixed-input traces (`32,000` -> `35,840` prompt tokens, `256` generated tokens per turn, `1 s` client tool wait) against a `5.25 GiB` GPU KV pool (`38,224` tokens in BF16, `76,448` in FP8) and a `16 GiB` CPU pool.

![3-4 agent closed-loop wall time and N=4 phase breakdown](docs/figures/fig3_multi_agent_capacity.png)

At `N=4`, **Pageable Native (`270.8 s` mean across 2 runs) lost to plain GPU-only recompute (`198.9 s` mean) by 36%**, even though Native got `406,720` external prefix-cache hits and cut newly computed KV tokens from `768,080` down to `361,360`.

Why? Look at the server phase averages in the middle panel:

- **`Decode avg` didn't budge:** `4.05 s` on GPU-only vs. `3.92 s` on Native. Again, offload didn't break decode.
- **`Queue avg` (`21.5 s -> 28.8 s`) and `Prefill avg` (`4.2 s -> 7.0 s`) blew up:** Because `5.25 GiB` BF16 only holds `38,224` tokens, vLLM can only run **one** 35.8K request at a time (`max_running = 1`). All four agents sit in a single-file queue, and every pageable D2H/H2D cycle lengthens the prefill/scheduling turn, compounding closed-loop wait across 24 requests.
- **CPU capacity is a cliff, not a smooth curve:** In our exploratory N=4 runs, dropping the CPU pool from `16 GiB` to `12 GiB` dropped external hits from `406,720` all the way to **`0`** (`~350 s -> ~536 s`). If your CPU pool can't hold the active working set across turns, you pay offload overhead for zero hits.
- **FP8 KV won without touching CPU RAM:** Switching KV cache from BF16 to FP8 doubled GPU capacity to `76,448` tokens. Suddenly **two** 35.8K agents fit in VRAM simultaneously (`max_running = 2`). Without any CPU offloading, `N=4` dropped to `143.7 s` (`-28%` vs. BF16 GPU-only) and `N=3` dropped to `93.3 s` (`n=1` each).

At `N=3` (`18` requests), Native actually beat GPU-only (`139.9 s` vs. `142.5 s`, and `122.1 s` vs. `154.6 s` in reverse order) because working-set pressure fit better (`473,040` external hits), and deprecated in-process LMCache finished fastest at `84.5 s` (`n=1`).

Until we checked whether the answers were still right.

## 6. Speed Without Correctness Is a Trap

Before trusting any cache path, we ran two correctness checks: a 6-question LongBench v2 probe (`24K–32K` tokens, greedy A–D, initial answer vs. revisit after GPU eviction) and a strict 32K greedy 16-token equality gate (`A -> B -> A`).

![LongBench v2 accuracy collapse, logprob tie-break drift, and 32K gate matrix](docs/figures/fig4_quality_engineering_pitfalls.png)

Two failures jumped out:

1. **LMCache's accuracy collapsed on reload (`3/6 -> 0/6`):** In the LongBench v2 check, GPU-only, Native, and FP8 KV all scored `3/6` on both first visit and revisit (`6/6` identical answers). In-process LMCache logged positive retrieval on all six revisits, yet its revisit score dropped from `3/6` to **`0/6`** (`2/6` same answer). Even with `VLLM_BATCH_INVARIANT=1`, LMCache failed the 32K `A -> B -> A` equality gate (`55555e` -> `844444`). *Fast retrieval of corrupted or mismatched KV state is worse than recomputing.*
2. **Even GPU-only prefix hits drift slightly in default mode:** On the 32K `A -> A` check, cold vs. GPU-cached outputs diverged at token #2 because small floating-point shifts flipped a near tie (`Cold A: tok '5' = -2.619 vs. tok '0' = -2.744` became `Hot A: both ~ -2.636`, picking `'0'`). Setting `VLLM_BATCH_INVARIANT=1` fixed strict equality for both GPU-only and Native.

## 7. What to Actually Do

All measurements here come from one RTX 5090 under Windows/WSL 2 (`vLLM 0.33.0`, eager mode, `Qwen3-8B`, synthetic closed-loop prompts + a 6-question LongBench v2 probe; `022`/`024` used our experimental WSL pointer-alias hook). Within those bounds, the engineering rules are clear:

| Your situation | Best move | Why |
| --- | --- | --- |
| Single GPU stuck at `max_running = 1` | **Enable FP8 KV cache first** | Doubling VRAM token capacity to fit 2 concurrent requests (`143.7 s` at N=4) beats complex CPU offload tuning and kept `3/6 -> 3/6` on our LongBench v2 check. |
| High prefix reuse + confirmed **Pinned** DMA | **Use Native CPU offload with ample RAM** | `42.9 ms` Pinned reload (`56.4 ms` decode blip) beats `4.20 s` chunked recompute (8 stalls up to `658 ms`), provided your CPU pool clears the working-set cliff (`16 GiB` vs. `12 GiB` in our N=4 test). |
| Non-pinned / WSL 2 default (`PIN_MEMORY=False`) | **Avoid Native offload at high concurrency** | Pageable transfers drop to `5–8.5 GB/s`, stall decoders for `0.3–1.0 s`, and made N=4 `36%` slower than recomputing. Always check Nsight `source_memory_kind`. |
| Deploying any external KV connector | **Run an `A -> B -> A` + real-QA gate** | Throughput benchmarks alone will not catch retrieval corruption (like `3/6 -> 0/6` on this deprecated in-process LMCache path). |

---

## Reproducing the Experiments

Install the harness and run the unit test suite (`pytest` reads `pythonpath = [".", "src"]` from `pyproject.toml`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

For GPU runs, use the pinned image and model revision documented in [Cache Gate](docs/cache-gate.md) and follow [Experiment Protocol](docs/protocol.md):

- **PCIe + GEMV microbenchmark:** `benchmarks/pcie_microbench.py` (see [PCIe Microbenchmark](docs/pcie-microbenchmark.md))
- **32K functional reload gate (`A -> B -> A`):** `agent-kv-cache-gate` (see [Cache Gate](docs/cache-gate.md))
- **Concurrent reload vs. decode + Nsight capture:** `benchmarks/overlap_probe.py` & `benchmarks/nsys_overlap_report.py` (see [Overlap Probe](docs/overlap-wsl.md))
- **Multi-agent closed-loop workload & fixed-input replay:** `agent-kv-bench` & `agent-kv-trace` (see [Fixed-Input Comparison](docs/fixed-input-comparison.md))
- **Regenerate all figures (`docs/figures/*.png, *.svg`):** `pip install -e '.[viz]' && python scripts/generate_blog_charts.py`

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
