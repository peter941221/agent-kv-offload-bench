# Initial offload validation

These are small WSL 2 smoke tests, not benchmark results. The machine and pinned model/image are documented in [the Arm A smoke test](wsl-smoke.md). On 2026-12-01, vLLM 0.34.0's official image contained LMCache 0.5.7.post1 and PyTorch 2.14.0. Both tests used BF16 Qwen3-8B, a 1,024-token context limit, a manually fixed 256 MiB GPU KV cache (1,792 tokens reported by vLLM), 1 GiB CPU cache, 256-token LMCache chunks, four agents, three turns, 800 initial prompt tokens and 16 generated tokens per request. They used eager execution for a quick functional check. The client version used for these runs re-tokenized generated text; it has since been changed to preserve the actual server token IDs.

## Native offload

The `--kv-offloading-backend native --kv-offloading-size 1` configuration created `OffloadingConnector` with `CPUOffloadingSpec`. All 12 requests completed with 16 output tokens. In the before/after snapshots, external prefix-cache queries increased from 0 to 9,472 tokens and hits from 0 to 5,888; transfer counters after the run reported 500,170,752 GPU-to-CPU bytes and 868,220,928 CPU-to-GPU bytes. The transfer metric series were absent before the run, so these after values are reported as observed values, not calculated deltas. Preemptions remained zero. Snapshots and server logs are local in `results/native-smoke/`.

The server reported that pinned host memory was unavailable. The image's `vllm.utils.torch_utils.PIN_MEMORY` and `is_uva_available()` both returned `False`; the native CPU offload worker uses that `PIN_MEMORY` setting. This confirms that this WSL run is not the pinned-memory native baseline assumed by the PRD. It does not establish the behavior of other connectors or native Linux.

## LMCache in-process offload

Using the PRD's built-in `LMCacheConnectorV1` failed at startup: the image's LMCache no longer contained `lmcache.integration.vllm.vllm_v1_adapter`. The documented dynamic in-process connector, `LMCacheConnectorV1Dynamic` from `lmcache.inprocess.integration.vllm.lmcache_connector_v1`, did start and initialize a 1 GiB `LocalCPUBackend` with chunk size 256. However, on the first workload it failed with `AttributeError: Unable to determine preemption status ... unsupported vLLM version`, and all four initial requests failed. Thus this image/version pair and configuration is not validated for Arm C. The startup and request failure logs are local in `results/lmcache-startup/` and `results/lmcache-smoke/`.

LMCache's [dynamic connector documentation](https://docs.lmcache.ai/legacy/api_reference/dynamic_connector.html) marks in-process mode deprecated. Its [compatibility guide](https://docs.lmcache.ai/getting_started/compatibility.html) requires checking the complete runtime, connector, model, and backend combination; a successful import or startup is insufficient. Use the same verified vLLM version across arms before comparing them.

## FP8 KV cache and token-ID client

With the same 256 MiB KV budget, `--kv-cache-dtype fp8` reported a 3,584-token GPU cache. All 12 requests in the same small workload finished with 16 output tokens. This capacity observation applies to this specific smoke configuration and does not measure accuracy or performance. See `results/fp8-smoke/` locally.

A separate four-request, two-agent FP8 run exercised the updated token-ID client. All streams completed with 32 server-reported output tokens and one token per event, and both second-turn prompt hashes matched a reconstruction using the first turn's exact returned token IDs. This does not guarantee that other server configurations will emit one token per event; grouped events are retained without fabricated per-token intervals. See `results/fp8-token-smoke/` locally.
