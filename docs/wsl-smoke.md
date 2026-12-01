# WSL 2 Arm A smoke test

On 2026-12-01, this procedure was exercised with an RTX 5090 (32 GB), Windows driver 617.14, WSL 2 Ubuntu 24.04, a 36 GB WSL memory limit, Docker 29.5.2 and vLLM 0.34.0. The model and image below are pinned for this smoke test only; LMCache compatibility has not been validated. Desktop applications used about 7 GB GPU memory at the time. Adjust the memory budget to your actual free GPU memory.

Two agents each ran two turns with 600-token initial prompts and 32 requested output tokens. All four requests completed with `finish_reason=length` and server usage of 32 tokens. The engine reported 1,216 prefix-cache hit tokens out of 2,528 queried and no preemptions. These numbers verify the plumbing for this run, not long-context behavior or performance. The first requests included initialization overhead. Raw local evidence is under `results/arm-a-smoke/` and is intentionally ignored by Git.

The server warned that its UVA buffers fall back to pageable host memory on this platform. An unlimited container memlock limit does not establish that a specific offload connector uses pinned memory under WSL; verify the connector and DMA behavior before making hardware or offload comparisons.

## Reproduce on Windows PowerShell

From the repository root, with Docker Desktop running and enough disk space, download the pinned image and model into a dedicated Docker volume. The model is approximately 16 GB; this may take a while.

```powershell
$image = 'vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484'
$revision = 'b968826d9c46dd6066d109eabc6255188de91218'
docker pull $image
docker run --rm -v agent-kv-bench-hf:/root/.cache/huggingface --entrypoint python3 $image -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B', revision='$revision', allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja'])"
```

Start a temporary, loopback-only server. `--enforce-eager` and the reduced context and concurrency deliberately favor a small smoke test; use a separately validated configuration for experiments.

```powershell
docker run -d --rm --name agent-kv-bench-arm-a --gpus all --ipc=host `
  --ulimit memlock=-1 --ulimit stack=67108864 -p 127.0.0.1:18000:8000 `
  -v agent-kv-bench-hf:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 $image `
  --model Qwen/Qwen3-8B --revision $revision --tokenizer-revision $revision `
  --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.70 `
  --enable-prefix-caching --max-num-seqs 4 --enforce-eager
docker logs -f agent-kv-bench-arm-a
```

Wait for `Application startup complete`, then stop following the logs with Ctrl+C. In another terminal install the client in an isolated environment and run the workload. Use a fresh output directory for every run. The client may download tokenizer files on its first use.

```powershell
$revision = 'b968826d9c46dd6066d109eabc6255188de91218'
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\agent-kv-bench --base-url http://127.0.0.1:18000 `
  --model Qwen/Qwen3-8B --tokenizer-revision $revision --concurrency 2 --turns 2 `
  --shared-tokens 100 --context-tokens 500 --tool-tokens 32 --output-tokens 32 `
  --output results/arm-a-smoke
docker logs agent-kv-bench-arm-a 2>&1 | Out-File -Encoding utf8 results/arm-a-smoke/server.log
docker stop agent-kv-bench-arm-a
```

The server is temporary; the Docker volume and image remain for later runs. The client records token-ID event arrivals; per-token intervals are available only when every token-bearing event has exactly one token and include client/network effects. Review the request records and before/after metrics snapshots before interpreting any run.
