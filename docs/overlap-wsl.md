# WSL Native reload and Decode overlap probe

This is a mechanism probe on the RTX 5090 + WSL 2 machine, not a 3–4 long-context Agent benchmark. The GPU KV pool was 5 GiB, with reported capacity 36,400 tokens, and the Native CPU pool was configured at 12 GiB. The pinned vLLM 0.33.0 image and model revision, BF16, eager execution, and WSL pinning caveat are in [cache-gate.md](cache-gate.md). One request had a 32,000-token context; the concurrently generated request had a 1,024-token context and 1,024 output tokens. The short request is explicitly not another 32K Agent.

The probe prepares distinct A and B long prompts to pressure GPU KV capacity, runs a short warmup and two short-only baselines, then starts the short request and issues A after the first streamed token. It retains both token streams, full before/after metrics, server request IDs and raw prompts. The tool also records selected scheduler metrics while the requests overlap in later runs. Counter deltas cover both concurrent requests, not A alone. The fixed delay after long requests does not establish that all asynchronous writes have settled.

The short-only phases are controls without a large A reload, not guaranteed zero-transfer controls. In these runs the Native load series already showed 4,718,592 bytes before the concurrent pair, and the server logged small 2,359,296-byte loads during short-request reuse. Treat their possible influence separately from the later multi-gigabyte reload.

## CUDA tracing capability

A separate CUDA smoke run in this WSL environment captured both a pinned Host→Device copy and GPU kernels. A deferred-start Nsight session was also exercised successfully. The container contains Nsight Systems 2025.5.1; the host WSL install is 2025.3.2 and could not open the newer report, so the SQLite export was made with the container version. This establishes that trace capture worked for these probes, not that every GPU metric or every Windows process was captured. Local files: `results/nsys-cuda-smoke-01/`, `results/nsys-start-later-01/`.

## First unprofiled and profiled observations

In the first unprofiled run, the concurrent-pair metrics showed a 4,685,561,856-byte Native load-counter increase and 31,776 external-hit tokens across the pair. The two short-only baselines each had 1,023 usable token intervals, with medians of approximately 11.85 ms and 11.75 ms. The short request's longest client-side interval during the pair was approximately 616 ms. Only 21 short-token intervals fell wholly inside the long request's client window, so its P99 is not a meaningful tail estimate. Client intervals include buffering, network, scheduling and client overhead.

On a second fresh unprofiled server, the same pair showed the same 4,685,561,856-byte load-counter increase; the short-only baseline medians were approximately 11.93 ms and 11.91 ms, and the short request's longest client interval was approximately 951 ms. This repeat sampled scheduler metrics during the concurrent pair but not during its short-only baselines; the first unprofiled run had no scheduler polling. Neither is a fully instrumentation-matched causal comparison. Raw files for the repeat are in `results/overlap-native-unprofiled-02/`.

A third fresh unprofiled server used scheduler polling during both short-only baselines and the concurrent pair. The two baseline medians were approximately 12.54 ms and 12.31 ms; their maximum intervals were 15.80 ms and 16.58 ms. During the concurrent pair, the short request's maximum interval was approximately 805.83 ms, and the Native load counter increased by 4,685,561,856 bytes across the pair. The saved baseline and pair samples contained no reported HTTP sampling errors. This is still one paired sequence, with small baseline transfers and different request activity; it does not isolate H2D bandwidth contention or establish a stable tail distribution. Raw files are in `results/overlap-native-unprofiled-03/`.

In a separate profiled run, the same counter increased by 4,685,561,856 bytes. The captured CUDA trace included a 4,683,202,560-byte Host→Device copy lasting about 865.9 ms. Its source memory kind was reported as **Pageable**, and its destination was Device. The trace also contained a 2,359,296-byte H2D copy; the two sizes sum to the observed Native load-counter increase. This supports associating the large copy with the reload but is not an independent physical PCIe-byte measurement.

For the large copy's interval, the export contained **zero overlapping CUDA kernels in the same captured process and context**. Kernels were captured immediately before and after it. This is not a claim that the entire GPU, Windows graphics, or untraced processes were idle. The short request was active across the interval and had a largest client token gap of approximately 887 ms. Windows-client versus WSL timestamp sampling gave broad offset bounds of roughly -38 to +69 ms around the experiment; the gap and copy are temporally consistent, but correlation and this single trace do not prove what caused the pause. Selected vLLM scheduler gauges were sampled only about every 250 ms and cannot resolve individual GPU operations. Tracing and polling also have overhead; do not compare the profiled and unprofiled tail percentiles as a controlled causal effect.

The observation is compatible with this particular reload path and Decode being serialized. It does **not** show simultaneous Decode/H2D bandwidth contention, prove the cause of serialization, or predict pinned-memory Native Linux behavior. Native reports `PIN_MEMORY=False` in this setup; the traced memory-kind observation pertains to the captured copy, not every allocator or connector. A comparable LMCache trace, repeated independent runs, matched profiling controls, a no-large-reload control and the real N=3/4 workload are still needed.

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
