# agent-kv-offload-bench

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![GPU](https://img.shields.io/badge/GPU-RTX%205090-76B900?logo=nvidia&logoColor=white)](docs/part-2.md)
[![Platform](https://img.shields.io/badge/Platform-WSL%202-2563EB)](docs/wsl-smoke.md)
[![License](https://img.shields.io/badge/License-MIT-0D9488)](LICENSE)

A Python benchmark harness for measuring KV-cache offload, inference timing, and output consistency on a single GPU. The reference experiments use an RTX 5090, WSL 2 and Qwen3-8B.

[Quick start](#quick-start) · [32K reload check](#run-a-32k-native-reload-check) · [Generate figures](#generate-figures) · [Experiments](#experiment-writeups) · [Logs](#detailed-experiment-logs)

## Experiment writeups

| Experiment | Result on the reference setup | Evidence and limits |
| --- | --- | --- |
| [Part 1: pageable offload and correctness](docs/part-1.md) | At N=4, BF16 pageable Native took **36% longer** than GPU-only. | Two runs per mode; 19/24 outputs matched across modes. [Paired replay](docs/fixed-input-comparison.md#four-clients-with-a-525-gib-gpu-cache) |
| [Part 2: pinned offload and working sets](docs/part-2.md) | At N=4/6/8, pinned FP8 Native delivered **~2.3× output throughput**; N=2 was effectively tied. | Two runs per arm; N=3 untested. At N=8, 30/48 outputs matched in each pair. [Sweep](docs/part-2.md#p2-concurrency) |
| [Part 2: CPU pool and write filtering](docs/part-2.md#p2-capacity) | At N=8, a 10 GiB pool wrote **113.17 GB** with zero external-hit tokens; 24 GiB with threshold 2 took **25.4% longer** than threshold 0. | One run per cell; counters that first appeared during replay have unknown deltas. [Matrix and footnotes](docs/part-2.md#p2-capacity) |

Part 1 and Part 2 used different builds, KV precision and execution settings. Their results are not an isolated comparison of memory pinning. [Configuration and results](docs/part-2.md)

## Quick start

Requires Python 3.10 or later. Install the harness and development dependencies, then run the test suite:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

The 32K functional check below needs GPU-enabled Docker and the fixed model revision. The figure generator uses bundled data and does not need a GPU.

## Reproducing the experiments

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

<a id="regenerate-the-figures"></a>
## Generate figures

All seven figures rebuild from a fresh copy without `results/` or a GPU. The relative timeline and replay measurements are in [trace-data.json](docs/figures/trace-data.json).

```bash
python -m pip install -e '.[viz]'
MPLBACKEND=Agg python scripts/generate_blog_charts.py
```

Outputs are written to `docs/figures/` as PNG and SVG. [Part 2 reproduction settings](docs/part-2.md#reproduce-the-tools-and-figures)

<a id="dig-into-the-timings"></a>
## Benchmark tools

- **Closed-loop workload and replay:** `agent-kv-bench` and `agent-kv-trace`; see the [fixed-input comparison](docs/fixed-input-comparison.md).
- **32K correctness gate:** `agent-kv-cache-gate`; see [gate checks and backend options](docs/cache-gate.md).
- **Reload overlap and Nsight:** [overlap probe](benchmarks/overlap_probe.py) and [report](benchmarks/nsys_overlap_report.py); see the [WSL trace notes](docs/overlap-wsl.md).
- **PCIe microbenchmark:** [pcie_microbench.py](benchmarks/pcie_microbench.py); see [measurements and limitations](docs/pcie-microbenchmark.md).

## Detailed experiment logs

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

## Previously published article links

The articles moved from the README into their own files. These links retain the original README section anchors:

- <a id="part-2-when-cpu-kv-offloading-actually-beats-gpu-only-23-throughput-113-gb-of-thrashing-and-a-vllm-fix"></a><a id="part-2-when-pinned-kv-offload-pays-off"></a>[Part 2: pinned KV offload](docs/part-2.md)
- <a id="1-fixing-the-transportand-proving-the-outputs-didnt-silently-break"></a><a id="p2-correctness"></a>[Part 2: transport and correctness](docs/part-2.md#p2-correctness)
- <a id="2-the-5-minute-control-that-saved-me-from-a-wrong-conclusion"></a><a id="p2-overlap"></a>[Part 2: copy and compute overlap](docs/part-2.md#p2-overlap)
- <a id="3-where-offloading-actually-beats-gpu-only"></a><a id="p2-concurrency"></a>[Part 2: concurrency](docs/part-2.md#p2-concurrency)
- <a id="4-the-113-gb-trap-working-sets-and-write-filtering"></a><a id="p2-capacity"></a>[Part 2: working sets and filtering](docs/part-2.md#p2-capacity)
- <a id="part-1-the-original-investigation"></a>[Part 1: original investigation](docs/part-1.md)
- <a id="1-the-question"></a>[Part 1: the question](docs/part-1.md#1-the-question)
- <a id="2-first-principles-can-pcie-traffic-even-choke-decode"></a>[Part 1: first principles](docs/part-1.md#2-first-principles-can-pcie-traffic-even-choke-decode)
- <a id="3-inside-vllm-what-the-timeline-shows"></a>[Part 1: vLLM timeline](docs/part-1.md#3-inside-vllm-what-the-timeline-shows)
- <a id="4-pinned-vs-pageable-vs-chunked-prefill"></a>[Part 1: pinned, pageable and recompute](docs/part-1.md#4-pinned-vs-pageable-vs-chunked-prefill)
- <a id="5-multi-agent-reality-capacity-sets-concurrency"></a>[Part 1: multi-agent capacity](docs/part-1.md#5-multi-agent-reality-capacity-sets-concurrency)
- <a id="6-speed-without-correctness-is-a-trap"></a>[Part 1: correctness](docs/part-1.md#6-speed-without-correctness-is-a-trap)
- <a id="7-what-to-actually-do"></a>[Part 1: takeaways](docs/part-1.md#7-what-to-actually-do)

## License

[MIT](LICENSE)
