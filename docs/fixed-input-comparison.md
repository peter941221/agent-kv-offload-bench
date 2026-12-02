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

## Three-client replay after GPU preflight

On December 2, 2026, a fresh GPU-only server and a fresh Native 16 GiB server replayed the same 18 requests from the three-client reference. Both completed all six turns per client, with matching prompt hashes and 256 output tokens per request. The GPU KV pool and warmup matched the four-client comparison.

~~~text
+-------------+-----------+------------+---------------+--------------+
| Mode        | Wall (s)  | TTFT p50 s | External hits | Min free MiB |
+-------------+-----------+------------+---------------+--------------+
| GPU only    |    142.49 |      18.55 |             0 |         5047 |
| Native      |    139.94 |       9.97 |       473,040 |         4389 |
+-------------+-----------+------------+---------------+--------------+
~~~

Both preflights showed 0–1% GPU utilization and an empty WSL compute-process list. Each run recorded 12 host GPU samples during replay. Neither tripped the thresholds for low free memory or Windows engine activity attributed to other named processes. Windows reports the virtual machine worker as a unit, so these samples cannot distinguish tasks that share that worker or exclude activity between samples. The server gauge sampled at about one-second intervals observed at most one running request in each arm.

The previous three-client Native run reached roughly 500 MiB of free GPU memory and showed unexplained throughput swings. Its timing is excluded. The first monitored pair is in `results/multi-arm-002/`.

## Reverse-order replay and additional backends

The next series ran Native before GPU-only at three clients, then added LMCache and FP8 KV. Each server used the same 5.25 GiB GPU allocation and warmup. The LMCache in-process connector used a configured 16 GiB CPU pool with 256-token chunks. FP8 used the same model weights and an 8-bit KV cache, which increased reported GPU capacity from 38,224 to 76,448 tokens. Each group replayed the corresponding saved three- or four-client inputs with matching prompt hashes.

```text
+---------+-----------+----------+-----------+---------------+-------------+
| Clients | Mode      | Requests | Wall (s)  | External hits | Max running |
+---------+-----------+----------+-----------+---------------+-------------+
|       3 | Native    |    18/18 |    122.10 |       473,040 |           1 |
|       3 | GPU only  |    18/18 |    154.61 |             0 |           1 |
|       3 | LMCache   |    18/18 |     84.46 |       473,040 |           1 |
|       3 | FP8 KV    |    18/18 |     93.29 |             0 |           2 |
|       4 | FP8 KV    |    24/24 |    143.66 |             0 |           2 |
|       4 | LMCache   |    24/24 |    199.82 |             0 |           1 |
+---------+-----------+----------+-----------+---------------+-------------+
```

The two monitored three-client Native runs finished 2.55 and 32.51 seconds sooner than their paired GPU runs. The magnitude varied and the corresponding four-client experiment went in the opposite direction. Each additional backend has one run per workload. The four-client LMCache run recorded zero external hits and zero positive retrieval logs for its 24 requests. At three clients, 15 of 18 requests had matching positive retrieval logs. These measurements leave the cause of the hit-rate change open. The running count is a one-second scheduler sample, which does not identify individual Decode iterations.

The six workload runs logged 7–16 host GPU samples each. Sampled free memory was at least 3,922 MiB. Windows attributes GPU activity inside the virtual machine to its worker process, which limits process-level attribution. Raw configurations, device samples and requests are in `results/multi-arm-003/`.

## Six-question answer check

After the three-client timed workloads, each configuration answered six LongBench v2 multiple-choice questions from the pinned dataset revision. The project used one complete document per question, 24,181–31,744 prompt tokens, greedy selection restricted to A–D, and one question per selected subdomain. Each question was answered again after intervening prompts pressured the GPU cache. Timing and answer scoring used separate workloads.

```text
+-----------+---------------+-----------------+---------------+
| Mode      | First correct | Revisit correct | Same answer   |
+-----------+---------------+-----------------+---------------+
| GPU only  |           3/6 |             3/6 |           6/6 |
| Native    |           3/6 |             3/6 |           6/6 |
| LMCache   |           3/6 |             0/6 |           2/6 |
| FP8 KV    |           3/6 |             3/6 |           6/6 |
+-----------+---------------+-----------------+---------------+
```

All four first-pass answer sequences matched. All six LMCache revisits had a matching positive retrieval log. All three initially correct answers became incorrect and one initially incorrect answer changed to a different incorrect answer. The CPU cache hits on this path coincided with a loss of answer accuracy in this probe. Its size and selection limit generalization. The three-client FP8 answer check covers six constrained choices, and broader accuracy remains unmeasured. [LongBench v2 dataset revision](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9)
