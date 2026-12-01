# Long-context preflight

These are exploratory WSL 2 runs, not a controlled performance comparison. They use the same GPU and model revision as [the smoke test](wsl-smoke.md) and the `lmcache/vllm-openai` image with digest `sha256:70ae54404b399d30dae6b30f73c686627973bbb0a6ac3e2c07146eaded45b621` (vLLM 0.33.0, LMCache 0.5.7.post1). Separate Native servers were started cold for each run with BF16 weights, `--max-model-len 36864`, `--gpu-memory-utilization 0.70`, prefix caching, 8 GiB native CPU offload, `--max-num-seqs 4`, `--max-num-batched-tokens 4096` and eager mode. Both reported a 47,776-token GPU KV cache.

The synthetic workload used 2,000 shared and 26,000 per-agent initial tokens, six turns, 256 output and 512 tool tokens per turn, four seconds of tool delay, and one second of startup staggering. The two runs used successive client revisions: the N=1 client writes completed requests incrementally, whereas N=4 retained them until the end. The results therefore do not have identical client instrumentation. Samples are too small for reliable tail percentiles; initial compilation/warmup, WSL, desktop activity and run order also confound a performance comparison.

| Native run | Completed requests | GPU prefix hits / queries | External prefix hits / queries |
| --- | ---: | ---: | ---: |
| N=1 | 6/6 | 148,880 / 179,520 | 0 / 30,640 |
| N=4 | 24/24 | 46,000 / 718,080 | 0 / 672,080 |

In N=4, the engine reported one running and three waiting requests during parts of the run. The final snapshot showed 99,102,228,480 cumulative GPU-to-CPU offload bytes; the transfer series was absent from the initial snapshot. Neither run observed an external-cache hit. The N=4 result does not establish why the external cache missed or whether offload is better or worse than recomputation. The Native worker reports `PIN_MEMORY=False` in this WSL environment; see [offload validation](offload-validation.md).

Raw configs, requests, reports, metrics snapshots, and server logs are local under `results/long-native-n1/` and `results/long-native-n4/`; GPU monitoring is in the corresponding `-dmon.txt` files. The one-second monitoring includes startup as well as requests and is not an Nsight trace. The observed peak GPU temperatures over those files were 56 °C and 72 °C respectively; temperature alone does not rule out throttling. Do not infer thermal or PCIe causes without clock/throttle analysis and a timeline.

## LMCache N=4 follow-up

A separate cold-cache LMCache in-process run used the same model, image, GPU settings and workload, with `chunk_size: 256`, `local_cpu: true` and `max_local_cpu_size: 8.0`. It reported the same 47,776-token GPU KV capacity and completed 24/24 requests with 256 server-reported output tokens each. All responses had one token per streamed event. Engine counters recorded 46,000 GPU prefix hits from 718,080 queries and zero external hits from 672,080 queries. The server log recorded 2,408 `Failed to allocate memory block` warnings; this is a count of log entries, not a count of lost requests. Logs and snapshots are in local `results/long-lmcache-n4/`.

The LMCache server was idle for about 17 minutes between startup and workload after an interrupted session. Monitoring in `results/long-lmcache-n4-dmon.txt` began before the workload, not before that server startup; it recorded a peak GPU temperature of 81 °C. The previous Native N=4 run and this LMCache run used different client persistence revisions. They are not repeated, randomized, thermally controlled comparisons; do not attribute observed time differences to the connectors. Neither run's zero external-hit counter proves why cache retrieval did not occur. Check CPU cache capacity/eviction, scheduling and pinning with a controlled sweep before drawing conclusions.
