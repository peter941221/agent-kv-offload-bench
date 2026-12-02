# Fixed-input comparison on an RTX 5090 under WSL 2

## Four clients with a 5.25 GiB GPU cache

GPU-only execution completed the six-turn workload in 191–207 seconds. Native offload with a 16 GiB CPU pool took 255–287 seconds. Each configuration ran twice and completed all 24 requests per run.

The order was GPU, Native, Native, GPU, with a fresh vLLM 0.33.0 server for each run. Both used the same pinned Qwen3-8B revision, BF16 weights and KV, 36,864 context limit, 4,096 maximum batched tokens, eager execution, and automatic prefix caching. GPU-only execution reused any prefix still in GPU memory and recomputed missing KV. Native could also restore missing KV from the CPU pool. A disjoint 4,096-token prompt with 64 generated tokens warmed each server before measurement. The GPU pool held 38,224 tokens.

The replay used the 24 saved requests from [the four-client exploration](multi-agent-explore.md), starting at 32,000 input tokens with 256 generated tokens per request. All prompt hashes matched the reference. Each client waited one second between turns and the initial starts were staggered by 0.25 seconds. The wall time runs from the first request start to the last response. Closed-loop arrivals depend on the response time of preceding requests.

```text
+------------+-----------+------------+-------------+-------------+------------+
| Run        | Wall (s)  | TTFT p50 s | Queue avg s | Prefill avg | Decode avg |
+------------+-----------+------------+-------------+-------------+------------+
| GPU 001    |    206.61 |      28.27 |       22.32 |      4.39 s |     4.22 s |
| Native 002 |    286.54 |      37.43 |       30.44 |      7.66 s |     3.92 s |
| Native 003 |    255.07 |      32.48 |       27.06 |      6.32 s |     3.92 s |
| GPU 004    |    191.08 |      26.54 |       20.71 |      4.09 s |     3.87 s |
+------------+-----------+------------+-------------+-------------+------------+
```

Time to first token (TTFT) is measured at the client. The phase averages come from each vLLM histogram's sum delta divided by its count delta of 24. Prefill is the server phase before the first generated token, including work and waits accounted for inside that phase. Decode is the subsequent output-generation phase. Queue time can accumulate simultaneously across requests, so the phase averages do not decompose the wall time.

Both Native runs recorded 406,720 external prefix-hit tokens. The measured number of newly computed KV tokens fell from 768,080 to 361,360 per run. Both Native runs ended with a 59,973,304,320-byte load series that was absent at the start. Its delta is unknown. The late snapshot, taken after a five-second wait, showed the same value.

The scheduler sampled at about one-second intervals and observed at most one running request and three waiting requests in all four runs. The largest client-observed gap between successive token events was 22–38 ms in GPU-only runs and 22–24 ms in Native runs, with one token per event throughout. Native's higher wall time coincided with longer server queue and prefill times. These runs do not establish which individual transfers caused those increases or what happens when two long requests decode together.

The mean wall time increased from 198.85 to 270.81 seconds, about 36% across two runs per configuration. GPU-only outputs agreed across both repetitions, as did Native outputs across its repetitions. Across configurations, 19 of 24 output token sequences matched. The workload is synthetic and provides no correctness score. GPU clock and desktop activity were not controlled continuously. Results are specific to this workload and hardware setup.

Raw local evidence is in `results/n4-paired-002/`, including the replay driver, input trace, request records, scheduler samples, and server logs. The failed start in `results/n4-paired-001/` passed `serve` twice, once from the Docker image entrypoint and once from the reconstructed server arguments. It produced no measurement.

The [two-long-request probe](overlap-wsl.md#native-trace-with-two-32k-requests) used a separately configured 10.5 GiB GPU pool to test what happens when both long requests fit.
