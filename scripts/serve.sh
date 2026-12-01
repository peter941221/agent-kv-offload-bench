#!/usr/bin/env bash
set -euo pipefail

# Run inside an explicitly versioned and validated vLLM/LMCache environment.
arm=${1:?Usage: scripts/serve.sh gpu\|native\|lmcache\|fp8}
model=${MODEL:-Qwen/Qwen3-8B}
args=(serve "$model" --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-36864}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.88}" --enable-prefix-caching)
case "$arm" in
  gpu) ;;
  native) args+=(--kv-offloading-backend native --kv-offloading-size "${OFFLOAD_GIB:-36}") ;;
  lmcache)
    export LMCACHE_CONFIG_FILE="${LMCACHE_CONFIG_FILE:-$(pwd)/configs/lmcache.yaml}"
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    # LMCache >=0.5.7 moved its in-process connector out of the old import path.
    # Override this JSON when using a different, verified connector/version.
    lmcache_connector='{"kv_connector":"LMCacheConnectorV1Dynamic","kv_role":"kv_both","kv_connector_module_path":"lmcache.inprocess.integration.vllm.lmcache_connector_v1"}'
    args+=(--kv-transfer-config "${LMCACHE_KV_TRANSFER_CONFIG:-$lmcache_connector}") ;;
  fp8) args+=(--kv-cache-dtype fp8) ;;
  *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
exec vllm "${args[@]}"
