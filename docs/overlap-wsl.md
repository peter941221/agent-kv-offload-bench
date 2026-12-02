# WSL CPU KV reload and Decode overlap probe

This is a mechanism probe on the RTX 5090 + WSL 2 machine, not a 3–4 long-context Agent benchmark. The GPU KV pool was 5 GiB, with reported capacity 36,400 tokens, and the Native CPU pool was configured at 12 GiB. The pinned vLLM 0.33.0 image and model revision, BF16, eager execution, and WSL pinning caveat are in [cache-gate.md](cache-gate.md). One request had a 32,000-token context; the concurrently generated request had a 1,024-token context and 1,024 output tokens. The short request is explicitly not another 32K Agent.

The probe prepares distinct A and B long prompts to pressure GPU KV capacity, runs a short warmup and two short-only baselines, then starts the short request and issues A after the first streamed token. It retains both token streams, full before/after metrics, server request IDs and raw prompts. The tool also records selected scheduler metrics while the requests overlap in later runs. Counter deltas cover both concurrent requests, not A alone. The fixed delay after long requests does not establish that all asynchronous writes have settled.

The short-only phases are controls without a large A reload, not guaranteed zero-transfer controls. In these runs the Native load series already showed 4,718,592 bytes before the concurrent pair, and the server logged small 2,359,296-byte loads during short-request reuse. Treat their possible influence separately from the later multi-gigabyte reload.

## CUDA tracing capability

A separate CUDA smoke run in this WSL environment captured both a pinned Host→Device copy and GPU kernels. A deferred-start Nsight session was also exercised successfully. The container contains Nsight Systems 2025.5.1; the host WSL install is 2025.3.2 and could not open the newer report, so the SQLite export was made with the container version. This establishes that trace capture worked for these probes, not that every GPU metric or every Windows process was captured. Local files: `results/nsys-cuda-smoke-01/`, `results/nsys-start-later-01/`.

## First unprofiled and profiled observations

In the first unprofiled run, the concurrent-pair metrics showed a 4,685,561,856-byte Native load-counter increase and 31,776 external-hit tokens across the pair. The two short-only baselines each had 1,023 usable token intervals, with medians of approximately 11.85 ms and 11.75 ms. The short request's longest client-side interval during the pair was approximately 616 ms. Only 21 short-token intervals fell wholly inside the long request's client window, so its P99 is not a meaningful tail estimate. Client intervals include buffering, network, scheduling and client overhead.

On a second fresh unprofiled server, the same pair showed the same 4,685,561,856-byte load-counter increase; the short-only baseline medians were approximately 11.93 ms and 11.91 ms, and the short request's longest client interval was approximately 951 ms. This repeat sampled scheduler metrics during the concurrent pair but not during its short-only baselines; the first unprofiled run had no scheduler polling. Neither is a fully instrumentation-matched causal comparison. Raw files for the repeat are in `results/overlap-native-unprofiled-02/`.

A third fresh unprofiled server used scheduler polling during both short-only baselines and the concurrent pair. The two baseline medians were approximately 12.54 ms and 12.31 ms; their maximum intervals were 15.80 ms and 16.58 ms. During the concurrent pair, the short request's maximum interval was approximately 805.83 ms, and the Native load counter increased by 4,685,561,856 bytes across the pair. The saved baseline and pair samples contained no reported HTTP sampling errors. This is still one paired sequence, with small baseline transfers and different request activity; it does not isolate H2D bandwidth contention or establish a stable tail distribution. Raw files are in `results/overlap-native-unprofiled-03/`.

### Per-request recompute control

On a further fresh Native server with the same basic setup, the long A request carried the experimental `kv_transfer_params: {"max_load_tokens": 0}`. During the concurrent pair, external hits increased by 16 tokens and the Native load counter by 2,359,296 bytes, rather than 31,776 tokens and 4,685,561,856 bytes in the third reload run. Both deltas cover the short and long requests together; they support that this control avoided the previous multi-gigabyte reload, not that every transfer was eliminated. The server source in the pinned image supports the limit; the exact request payload, metrics and logs are preserved in `results/overlap-native-recompute-01/`.

The recompute-control short request had a largest observed interval of approximately 628 ms, with short-only baseline maxima of approximately 18 and 19 ms. Its long request completed in approximately 4.06 s, versus approximately 1.12 s for the third reload run. The paired before/after snapshots reported a zero Native store-byte counter delta in each run; that aggregate counter is not proof that every possible write or host effect was absent. These are one unprofiled sequence per condition, not stable estimates. The recompute request performs different prefill work and can still store cache data, so this control is relevant to the end-to-end recompute-versus-offload question but does not isolate the causal effect of an otherwise identical H2D copy.

In a separate profiled run, the same counter increased by 4,685,561,856 bytes. The captured CUDA trace included a 4,683,202,560-byte Host→Device copy lasting about 865.9 ms. Its source memory kind was reported as **Pageable**, and its destination was Device. The trace also contained a 2,359,296-byte H2D copy; the two sizes sum to the observed Native load-counter increase. This supports associating the large copy with the reload but is not an independent physical PCIe-byte measurement.

For the large copy's interval, the export contained **zero overlapping CUDA kernels in the same captured process and context**. Kernels were captured immediately before and after it. This is not a claim that the entire GPU, Windows graphics, or untraced processes were idle. The short request was active across the interval and had a largest client token gap of approximately 887 ms. Windows-client versus WSL timestamp sampling gave broad offset bounds of roughly -38 to +69 ms around the experiment; the gap and copy are temporally consistent, but correlation and this single trace do not prove what caused the pause. Selected vLLM scheduler gauges were sampled only about every 250 ms and cannot resolve individual GPU operations. Tracing and polling also have overhead; do not compare the profiled and unprofiled tail percentiles as a controlled causal effect.

The observation is compatible with this particular reload path and Decode being serialized. It does **not** show simultaneous Decode/H2D bandwidth contention, prove the cause of serialization, or predict pinned-memory Native Linux behavior. Native reports `PIN_MEMORY=False` in this setup; the traced memory-kind observation pertains to the captured copy, not every allocator or connector.

### Independent Native trace

A second fresh server used the same Native settings, prompts and deferred Nsight capture, with scheduler polling in both short-only baselines and the concurrent pair. Both traces captured a 4,683,202,560-byte H2D copy with a pageable source. The paired Native load counter increased by 4,685,561,856 bytes and external hits by 31,776 tokens in each run. The two traces showed the following.

```text
+-------+---------------+-------------------------+------------------------+
| Trace | H2D copy (ms) | Same-context overlaps   | Largest client gap ms  |
+-------+---------------+-------------------------+------------------------+
| 001   |        865.87 |                       0 |                    887 |
| 002   |        920.38 |                       0 |                    939 |
+-------+---------------+-------------------------+------------------------+
```

In the second trace, the nearest captured kernels from the serving process ended 0.28 ms before the large copy and began 0.39 ms after it. The largest short-request token-arrival gap was 939.05 ms, versus 20.20 and 17.22 ms in the short-only baselines. Windows-client and WSL clocks were sampled separately, with the tightest bounds under a constant-offset assumption approximately -7 to +64 ms across the before/after samples. The GPU timings use one trace clock. The client gap and copy align approximately within the clock uncertainty.

Matching the large copy to its driver API event by `correlationId` in the Nsight export identified `cuMemcpyBatchAsync` in both traces. Measured from the start of the corresponding H2D event, the CPU-side call lasted from -0.19 to +865.72 ms in trace 001 and from -0.32 to +920.32 ms in trace 002. In both traces it returned within 0.15 ms of the end of the H2D event. This supports investigating time spent inside the driver call on this pageable path. The traces leave open whether the memory type, driver behavior, or another dependency accounts for the observed serialization. The repeated observation covers a 32K reload plus a 1K Decode request on this machine.

The second trace's long request ID was `cmpl-b82b8d6d6ac6a677`, and its returned tokens differed from the first A response. Local evidence is in `results/overlap-native-traced-02/` and `results/nsys-overlap-native-02/`. The separate [3–4 Agent explorations](multi-agent-explore.md) report sampled scheduler state and cache counters under the full closed-loop workload.

The following query checks how long the correlated API call spent on the CPU and how close its return was to the end of the GPU copy. Run it against either Native SQLite export.

```sql
WITH largest_h2d AS (
  SELECT correlationId, start, end
  FROM CUPTI_ACTIVITY_KIND_MEMCPY
  WHERE copyKind = 1
  ORDER BY bytes DESC
  LIMIT 1
)
SELECT name.value AS api_name,
       (api.end - api.start) / 1e6 AS api_duration_ms,
       (h2d.end - api.end) / 1e6 AS return_before_copy_end_ms
FROM largest_h2d AS h2d
JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS api USING (correlationId)
JOIN StringIds AS name ON name.id = api.nameId;
```

## Native trace with two 32K requests

A 10.5 GiB GPU KV pool held 76,448 tokens on this server. The Native CPU pool was 16 GiB and the model limit was 36,864. The probe prepared a 32,000-token A prompt, then sent two distinct 24,000-token pressure prompts. It started a disjoint 32,000-token background request for 512 generated tokens and sent A for 16 generated tokens after the first background token plus 0.5 seconds. The two baseline requests used the same background prompt. Detailed iteration logging and deferred Nsight capture were enabled.

The pair recorded 32,016 external-hit tokens and a 4,720,951,296-byte Native load-counter increase, including the small background load. Nsight captured a 4,718,592,000-byte pageable H2D copy lasting 1,015.54 ms. It intersected zero captured kernels in the same process and CUDA context. The correlated driver call returned 0.38 ms before the copy ended. The background request's largest client token gap was 1,033.76 ms, compared with 23.00 and 21.45 ms in the two baselines. Client and GPU times are from separate clocks and were not independently calibrated for this run.

Detailed server logs recorded 15 consecutive iterations with two generation requests and two generation tokens. Both 32K requests could share a generation batch once the reload finished. During the copy window, the GPU trace again showed serialization. This is one trace with a larger KV pool and two requests, with output equality still unresolved. Evidence is in `results/native-long-overlap-001/`. The probe accepts optional prompt C through `--prompts` and the background context length through `--short-context`.

## LMCache traced mechanism probe

On a separate fresh WSL server with the same GPU KV allocation, the deprecated in-process LMCache connector and a configured 12 GiB CPU pool, the same 32K/1K request sequence was collected with deferred Nsight tracing. The paired external-prefix hit delta was 31,774 tokens. The long request `cmpl-8f60f0f1cc7c2995` has a corresponding LMCache log reporting 32,000 retrieved tokens and a reported size of 4.3945 GB. The number may include connector chunk alignment and previously resident tokens; it is not an independent physical PCIe-byte measurement. Its returned output IDs differed from the first A response, so this run is not a validated quality or fair performance comparison.

The largest captured CUDA H2D `memcpy` was only 256,000 bytes; all captured H2D memcpy events together totaled 565,872 bytes. This does **not** imply the LMCache retrieval transferred zero data. The longest `LMCacheEngine.retrieve` NVTX range lasted about 63.35 ms and contained 125 `load_and_reshape_multi_layer_kernel` GPU kernels spanning about 61.23 ms on one CUDA stream. The connector source calls its multi-layer transfer operation with H2D direction, and the NVTX range includes `VLLMPagedMemGPUConnectorV2.to_gpu`. No other kernels were recorded in the same captured process/context during the span of those 125 kernels. Other processes, missing events, host-memory traffic, and physical bandwidth are not measured by this observation.

The short request's largest client interval in this profiled run was approximately 101 ms; its two short-only baseline maxima were approximately 18 and 20 ms. The corresponding Windows/WSL clock-offset samples had broad bounds of about -37 to +71 ms, comparable to the transfer-kernel window, so do not assert precise client-to-kernel alignment. These are single profiled observations, and a profiler changes timing. The GPU evidence indicates a different transfer implementation from the Native `memcpy` trace; it does not prove a causal mechanism or a general LMCache-versus-Native performance ranking. The source and destination memory types for these custom kernels were not established by CUDA memcpy metadata.

Full local evidence: `results/overlap-lmcache-traced-01/` and `results/nsys-overlap-lmcache-01/`. `benchmarks/nsys_kernel_window.py` can locate the longest matching NVTX range and summarize a named kernel span; it must be used with request logs and clock bounds to avoid misattribution.

On a separate unprofiled LMCache server with the same nominal capacities and scheduler polling in both baseline and concurrent phases, the long request `cmpl-aed4d1bdfb66caa1` was logged as retrieving 32,000 tokens; its output IDs differed from the initial A request. The two short-only baseline maximum token intervals were approximately 15.84 and 15.48 ms. The concurrent short request emitted 1,024 token IDs in 1,023 token-bearing SSE events: 1,022 events held one ID and one event held two. Consequently the runner correctly reported its per-token interval distribution as unknown. The largest adjacent **event** gap was approximately 81.94 ms and occurred during the long client's request window; it is not a valid per-token P99. No Native-specific load-byte series was present, which is unknown rather than zero. This one unprofiled observation does not resolve LMCache's output mismatch or establish a comparative performance ranking. Raw files are in `results/overlap-lmcache-unprofiled-01/`.

Raw local evidence: `results/overlap-native-unprofiled-01/`, `results/overlap-native-traced-01/`, and `results/nsys-overlap-native-01/`. The profiler run used scheduler polling during the pair; the initial unprofiled run did not, so their instrumentation differed. Output files under `results/` are not tracked by Git.

`benchmarks/overlap_probe.py` reproduces the request sequence on a fresh Native server. Its `--profile-container` option starts and stops a pre-created deferred Nsight session; it does not create the profiled server. For a SQLite export, `benchmarks/nsys_overlap_report.py` reports intersections with kernels in the same captured process and context. Correlate the selected H2D copy with request IDs, metrics, logs and clock bounds rather than assuming every large copy is a KV reload.

For example, with the pinned model already in the named Docker volume and at least 12 GiB available for the configured CPU pool, start a fresh traced service from a Linux shell (paths and memory must be checked for the host):

```bash
mkdir -p results/my-nsys
IMAGE=lmcache/vllm-openai@sha256:70ae54404b399d30dae6b30f73c686627973bbb0a6ac3e2c07146eaded45b621
REV=b968826d9c46dd6066d109eabc6255188de91218
docker run -d --name kv-traced --user 0 --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 -p 127.0.0.1:18000:8000 \
  -v agent-kv-bench-hf:/root/.cache/huggingface -v "$PWD/results/my-nsys:/trace" \
  -e HF_HOME=/root/.cache/huggingface -e HF_HUB_OFFLINE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn --entrypoint /usr/local/cuda/bin/nsys \
  "$IMAGE" profile --session-new=kv-overlap --start-later=true --trace=cuda,nvtx \
  --sample=none --cpuctxsw=none --kill=none --output=/trace/overlap \
  /opt/venv/bin/vllm serve Qwen/Qwen3-8B --revision "$REV" --tokenizer-revision "$REV" \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.70 --kv-cache-memory-bytes 5368709120 \
  --enable-prefix-caching --max-num-seqs 2 --max-num-batched-tokens 4096 --enforce-eager \
  --kv-offloading-backend native --kv-offloading-size 12

# Once /v1/models is ready, with no other requests on this server:
PYTHONPATH=src python benchmarks/overlap_probe.py --base-url http://127.0.0.1:18000 \
  --prompts results/gate-native-32k-01/prompts.json --profile-container kv-traced \
  --profile-session kv-overlap --output results/my-overlap
docker exec kv-traced /usr/local/cuda/bin/nsys export --type sqlite \
  --output /trace/overlap.sqlite /trace/overlap.nsys-rep
python benchmarks/nsys_overlap_report.py results/my-nsys/overlap.sqlite \
  --output results/my-nsys/analysis.json
docker stop kv-traced
docker rm kv-traced
```

For unprofiled repeats, start the same server without Nsight, omit `--profile-container` and record the exact configuration. The checked-in probe samples scheduler metrics during short-only baselines as well as the concurrent pair; that polling itself can affect latency and must be recorded. Use independent server restarts and repeat rather than treating one token interval as an independent experimental replicate.
