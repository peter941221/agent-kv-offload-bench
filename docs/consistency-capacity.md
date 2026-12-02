# Prefix-cache consistency and 32K capacity controls

These controls investigate numerical differences and configuration feasibility. They do not establish H2D/Decode overlap, output quality, or comparative performance.

## Cold versus hot prefix-cache outputs

On 2026-12-02, three separate GPU-only servers on the RTX 5090 + WSL 2 host used the pinned vLLM 0.33.0 image and Qwen3-8B revision in [cache-gate.md](cache-gate.md), BF16, a 5 GiB GPU KV allocation, a 32,768-token model limit, and eager execution. Each received a 1,024-token warmup from B followed by the same 32,000-token A prompt three times, with temperature zero, 16 requested tokens and five candidate log probabilities. These are exploratory single-server sequences, not independent statistical repeats; a short warmup does not prove every 32K kernel has been warmed.

| Configuration | Cold A | Later A requests | Observed first five output token IDs |
| --- | --- | --- | --- |
| Default, prefix cache enabled | 0 GPU hits | 31,984 GPU hits per request | Cold: `20,20,15,15,20`; hot: `20,15,15,24,20` |
| Default, prefix cache disabled | 0 GPU hits | 0 GPU hits and 0 prefix queries | All three: `20,20,15,15,20` |
| `VLLM_BATCH_INVARIANT=1`, prefix cache enabled | 0 GPU hits | 31,984 GPU hits per request | All three: `20,20,20,20,20` |

For the disabled-cache and batch-invariant runs, the returned chosen-token log probabilities and returned top-five log-probability dictionaries were also identical across the three A responses. This does not establish identity of the full logit vectors. The batch-invariant cold result differed from the default cold result, and its mode may change kernels and performance, so it must not be mixed into the default performance comparison. This observation narrows the investigation but does not prove why the default cache path differs, prove correctness of LMCache or Native, or excuse a failed strict equality check. Raw local runs: `results/logprob-gpu-control-32k-01/`, `results/prefix-disabled-32k-01/` and `results/prefix-batch-invariant-32k-01/`.

A separate Native A→B→A run with `VLLM_BATCH_INVARIANT=1`, the same 32K prompts, the 5 GiB GPU KV pool and a configured 12 GiB CPU pool passed the existing strict functional gate: 4,368 GPU-hit tokens, 27,632 external-hit tokens, a newly appearing 4,074,504,192-byte Native load counter, and identical 16-token outputs for both visits to A. The absent initial load series means its delta remains unknown. This is one WSL run and a short output comparison, not evidence of full numerical identity or representative quality; it does not validate default mode. Raw data and the container configuration are local in `results/gate-native-batch-invariant-32k-01/`.

An LMCache in-process A→B→A run with the same batch-invariance setting and configured GPU/CPU capacities did **not** pass equality. The return showed 4,368 GPU-hit tokens and 27,631 external-hit tokens; the matching request log reported 27,648 retrieved tokens. The cold A output began `55555e`, while the CPU-reload output began `844444`. Two further A requests produced the same output as each other, beginning `444444`, but not the cold or reload output. Each of those requests had 31,984 GPU-hit tokens and 15 external-hit tokens, and the corresponding LMCache logs reported retrieving 256 tokens. They therefore were not pure GPU-only hits. This evidence does not identify the cause or prove cache corruption; the gate remains `not_verified`. It shows that batch invariance alone did not restore equality for this one LMCache sequence. Raw files are local in `results/gate-lmcache-batch-invariant-32k-01/`.

For a fresh dedicated server configured in the desired mode, regenerate a control with the previously saved gate prompts:

```bash
PYTHONPATH=src python benchmarks/prefix_consistency.py \
  --prompts results/gate-native-32k-01/prompts.json --expect-cache enabled \
  --output results/prefix-control
```

Use `--expect-cache disabled` only with a server explicitly started with `--no-enable-prefix-caching`. The script verifies the expected GPU metrics and preserves raw responses, prompt IDs and metrics; a successful exit checks the cache condition, **not** equality or quality. Record the server flags and environment separately. Missing or reset metric series remain unknown.

## Six-turn capacity arithmetic

With 2,000 shared and 30,000 unique initial tokens, a 256-token output, 512 tool tokens and six turns, the initial input is 32,000 tokens. The second request's input is 32,768 tokens, so its requested output already exceeds the 32,768-token limit used in the earlier gate. The sixth request's input is 35,840 tokens, requiring a 36,096-token model limit including the requested output. `MAX_MODEL_LEN=36864`, the repository's existing server-template default, is sufficient for this arithmetic but did not fit the tested 5 GiB pool.

A separate cold start with `--max-model-len 36864 --kv-cache-memory-bytes 5368709120` failed: vLLM 0.33.0 reported that a maximum-length request required about 5.06 GiB while only 5.0 GiB was available, and estimated its maximum fitting model length as 36,384. The server never became ready. The failed startup and full container configuration are retained locally in `results/capacity-36864-5g-01/`. This is a server capacity check, not a measured six-turn run.

A fresh GPU-only server with the same model and `--max-model-len 36864`, but a 5.25 GiB GPU KV allocation (`--kv-cache-memory-bytes 5637144576`), started and reported capacity for 38,224 GPU KV tokens. One synthetic single-agent, six-turn closed loop then completed 6/6 requests with 256 output tokens each. The server-confirmed input lengths were 32,000, 32,768, 33,536, 34,304, 35,072 and 35,840; the final request total was 36,096 tokens. These are functional checks, not a four-agent test or a performance comparison. Configuration and logs are local in `results/capacity-36864-525g-01/`; request records and metrics are in `results/capacity-sixturn-32k-01/`. Other GPU processes, model choices, backend settings or allocations can change feasibility.

Even under an optimistic assumption that both sequences fully share the 2,000-token prefix and ignoring block rounding, two sixth-turn prompts require 69,680 distinct KV tokens at prompt processing. This is well above the 36,400 tokens reported for the earlier 5 GiB GPU pool. It does not predict the scheduler's behavior, or whether multiple short and long requests overlap. The previously observed token capacity depends on the exact server configuration and is not a guarantee for a different model limit.

```bash
python benchmarks/capacity_plan.py --shared-tokens 2000 --context-tokens 30000 \
  --tool-tokens 512 --output-tokens 256 --turns 6 --simultaneous-active 2 \
  --max-model-len 36864 --gpu-capacity-tokens 36400
```

Use capacity planning as a warning and verify the actual startup, GPU token capacity, scheduler and request completion. CPU pool size and block allocation differ by backend. A fixed-arrival schedule and actual simultaneous Decode still require separate validation.
