# When CPU KV Offloading Actually Beats GPU-Only: 2.3× Throughput, 113 GB of Thrashing, and a vLLM Fix

[Read the illustrated Part 2 in the README](../README.md#part-2-when-pinned-kv-offload-pays-off) · [Part 1](../README.md#part-1-the-original-investigation)

On an RTX 5090 under WSL 2, pinned Native FP8 offload matched GPU-only at two agents and delivered about 2.3 times the output throughput at four, six, and eight. At eight agents, the 24 GiB CPU pool finished a fixed six-turn replay in 123 s with unrestricted writes. Requiring a second store candidate increased that to 154 s. Each policy cell was measured once.

## Correctness before timing

The Native experiments used vLLM base `18d8c2ea97282e1f0a2872e577545c3a9d67848e` with the full [#61054](https://github.com/vllm-project/vllm/pull/61054) diff at `177e35f028a2464224c7ff194a7610c05b0e32e3`. The patch translates a registered CPU buffer's address to the address visible to the GPU. The BF16 baseline failed on its first store on this host. The patched BF16 and FP8 32K gates both preserved all 16 generated token IDs with batch invariance enabled. The upstream validation includes BF16 logs and transfer measurements. [Upstream validation](https://github.com/vllm-project/vllm/pull/61054#issuecomment-7581148514)

LMCache 0.5.8's multiprocess connector took a different path. With vLLM 0.34.0, BF16, a 5 GiB GPU pool, and batch invariance enabled, the engine-driven inline transport preserved all 16 output IDs and loaded 109 chunks on the 32K revisit. A fresh run without `PYTHONHASHSEED` produced the same counts with the default BLAKE3 hash. Six fixed LongBench v2 questions scored 3/6 on both visits, with identical choices and positive load deltas on all six revisits (78, 81, 79, 91, 108, and 102 chunks). The older [in-process result](fixed-input-comparison.md#six-question-answer-check) was 3/6 to 0/6 on vLLM 0.33.0, so the comparison includes a vLLM version change.

On this WSL 2 host, the default CUDA IPC path failed at GPU memory handle export with CUDA error 2 after disabling VMM to retain the fixed-size GPU pool. The engine-driven named shared-memory path registered successfully and returned error 700 on the first store. The inline path, which carries cache data in messages, completed the checks above.

## Reload and compute overlap without CUDA Graph

![Matched-build Nsight lanes and client interval comparison](figures/fig5_eager_cuda_graph_overlap.png)

Adding `--enforce-eager` to the otherwise matching Pinned configuration left 25.33 ms of individually captured GPU kernel activity overlapping the 43.30 ms H2D copy. The correlated host call took 5.32 ms in eager and 5.26 ms with default CUDA Graph. The graph-enabled run showed 23.67 ms of overlapping GPU graph intervals and 2.63 ms of individually traced kernel overlap. Graph intervals can include gaps between kernels.

The 32K revisit took 0.353 s in eager and 0.338 s with CUDA Graph, versus 4.164 s in the separate CUDA Graph GPU-only recompute run with prefix caching disabled. The default graph run merged two tokens into one client event once. Figure 5 compares event intervals, and the eager intervals correspond to individual tokens. Each arm was captured once. Eager also disables compilation and changes warmup, so this comparison establishes that overlap can occur without graph replay. The [Part 1 traces](wsl-pinned-memory.md) used a different build and address hook.

## The throughput crossover

![Throughput and wall time across four concurrency levels](figures/fig6_agent_concurrency_crossover.png)

Each concurrency level replayed the same inputs GPU-only, Native, Native, then GPU-only. We used the patched build, FP8 KV, the default CUDA Graph mode, and a 5.25 GiB GPU pool with capacity for 76,416 tokens. Each agent made six requests of 32,000 to 35,840 prompt tokens and generated 256 tokens per request, with a one-second tool wait and 250 ms startup stagger. Batch invariance was off for timing.

At two agents, both modes finished in about 35 s and Native reported zero external hits. At four, six, and eight agents, mean wall times fell from 141 to 61 s, 212 to 92 s, and 282 to 124 s. At eight, mean queue time dropped from 31.26 to 13.56 s and prefill time from 4.58 to 0.86 s per request. N=3 was outside the sweep. In both N=8 pairs, 30 of 48 generated sequences matched token for token between GPU-only and Native.

## CPU capacity changes the value of filtering

![Eight-agent capacity by store-threshold matrix](figures/fig7_cpu_cache_policy_matrix.png)

At 10 GiB, unrestricted admission wrote 113.17 GB across the replay and served zero external hits. A threshold of two skipped 4,263 stores after warmup and still served zero external hits. At 24 GiB, the same threshold reduced external hits by 21.0% and increased wall time by 25.4%. The CPU usage gauge measures cache slots held by active transfers. The transfer counters track bytes moved.

## Reproduce the tools and figures

Install with `python -m pip install -e '.[dev,viz]'` and run `python scripts/generate_blog_charts.py`. The [bundled figure data](figures/trace-data.json) includes the relative Nsight intervals, client interval statistics and per-run measurements for the sweep and matrix. PNG and SVG are generated together.

In a versioned vLLM environment, `VLLM_WSL2_ENABLE_PIN_MEMORY=1 OFFLOAD_GIB=24 STORE_THRESHOLD=2 bash scripts/serve.sh native-filtered --kv-cache-dtype fp8 --kv-cache-memory-bytes 5637144576` selects the Native store policy. Set `STORE_THRESHOLD=0` for unrestricted admission. On the reference machine the 24 GiB arm required a private Docker shared-memory mount, configured with `--shm-size=28g`.

For the MP check, start a separate LMCache 0.5.8 service with `lmcache server --host 127.0.0.1 --port 5555 --http-host 127.0.0.1 --http-port 8080 --chunk-size 256 --l1-size-gb 12 --supported-transfer-mode engine_driven`. That configuration selects inline transport when the server offers no named shared-memory pool. Start vLLM with `VLLM_BATCH_INVARIANT=1 PYTHONHASHSEED=0 bash scripts/serve.sh lmcache-mp --port 18000 --revision b968826d9c46dd6066d109eabc6255188de91218 --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 --max-model-len 32768 --max-num-seqs 2 --max-num-batched-tokens 4096 --kv-cache-memory-bytes 5368709120 --enforce-eager`. The launcher defaults to engine-driven transfer and disables VMM. When using both services in Docker, use the same host network and IPC namespace, as in the measured deployment.

Run `agent-kv-cache-gate --backend lmcache-mp --lmcache-metrics-url http://127.0.0.1:8080/metrics --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 --output results/mp-gate-001` against freshly started, dedicated services. The gate saves each metrics scrape and checks the final revisit for CPU hits, loaded chunks and token equality. A counter first exported on the revisit is retained with a null measured delta.
