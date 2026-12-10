#!/usr/bin/env bash
set -euo pipefail

# Run inside an explicitly versioned and validated vLLM/LMCache environment.
arm=${1:?Usage: scripts/serve.sh gpu\|native\|native-filtered\|lmcache\|lmcache-mp\|fp8}
shift
model=${MODEL:-Qwen/Qwen3-8B}
args=(serve "$model" --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-36864}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.88}" --enable-prefix-caching)
case "$arm" in
  gpu) ;;
  native) args+=(--kv-offloading-backend native --kv-offloading-size "${OFFLOAD_GIB:-36}") ;;
  native-filtered)
    gib=${OFFLOAD_GIB:-24}
    threshold=${STORE_THRESHOLD:-2}
    if [[ ! $gib =~ ^[1-9][0-9]*$ || ! $threshold =~ ^(0|[1-9][0-9]*)$ ]]; then
      echo "OFFLOAD_GIB must be a positive integer and STORE_THRESHOLD a nonnegative integer" >&2
      exit 2
    fi
    config="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$((gib * 1024 ** 3)),\"store_threshold\":$threshold}}"
    args+=(--kv-transfer-config "$config") ;;
  lmcache-mp)
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    mp_connector='{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.port":5555,"lmcache.mp.use_vmm_api":false,"lmcache.mp.mp_transfer_mode":"engine_driven"}}'
    args+=(--kv-transfer-config "${LMCACHE_KV_TRANSFER_CONFIG:-$mp_connector}") ;;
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
exec vllm "${args[@]}" "$@"
