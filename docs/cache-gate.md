# 32K cache reload gate and consistency control

The gate is a functional check, not a performance benchmark. It sends two distinct token-ID prompts, A → B → A, to a fresh, otherwise idle server. Configure the GPU KV pool to hold one prompt but not both, and the CPU pool to retain the evicted prefix. Keep the raw metrics snapshots, server log, exact configuration and failed runs. The native gate requires evidence of a GPU prefix miss, an external prefix hit, a nonzero Native load counter, and matching greedy token IDs on A's two visits. It currently does not validate LMCache, concurrent decode, timing overlap, or numerical quality beyond those 16 output tokens.

On a vLLM Native server that has not served any requests, for example:

```bash
agent-kv-cache-gate --base-url http://127.0.0.1:18000 \
  --model Qwen/Qwen3-8B \
  --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --context-tokens 32000 --output-tokens 16 --settle-seconds 10 \
  --output results/gate-native-32k-01
```

The output directory must not exist. The gate saves exact prompts, each response and full per-phase `/metrics` snapshots. The fixed settle delay is not proof that asynchronous stores are complete; inspect logs and metrics. It refuses a server without zero initial GPU and external query counters, or without the Native-specific evidence. Deltas are unknown if labelled series change or reset. A load series appearing for the first time is reported with an unknown baseline and delta; a positive value is evidence, not an invented delta. Retest on a dedicated server after any unexplained result.

## Local exploratory observation, 2026-12-02

One RTX 5090 run used Windows + WSL 2, vLLM 0.33.0, image `lmcache/vllm-openai@sha256:70ae54404b399d30dae6b30f73c686627973bbb0a6ac3e2c07146eaded45b621`, Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, BF16 and eager execution. Native used 5 GiB GPU KV (`--kv-cache-memory-bytes 5368709120`), a 12 GiB configured CPU pool, 32,768 maximum model length, two maximum sequences, and 4,096 maximum batched tokens. The server reported capacity for 36,400 GPU KV tokens, so the two independent 32,000-token prompts cannot both reside completely on the GPU. These are synthetic prompts, not real agent tasks. vLLM reported pinned memory unavailable in this WSL environment; this is not a native-Linux pinned-memory result.

On the A revisit, the GPU-prefix-hit counter increased by 4,368 tokens and the external-prefix-hit counter by 27,632 tokens. The Native load series first appeared with 4,074,504,192 bytes; its previous absence means a delta is unknown. The server log reported a load of that size. Both requests produced 16 output tokens, but their greedy token IDs differed: the first five were `[20, 20, 15, 15, 20]` and `[20, 15, 20, 20, 15]`. Thus the gate returned **not verified** even though the counters support actual Native reload. Two further A requests gave the same output IDs as the reloaded A. The fixed settle time and a single run leave additional uncertainty; retain the raw local files under `results/gate-native-32k-01/`.

As a separate control, a fresh GPU-only server with the same model, image and GPU KV capacity received the identical A prompt three times. The cold request had zero GPU prefix hits. The two subsequent requests each showed 31,984 of 32,000 queried tokens as GPU prefix hits. Their outputs agreed with each other, but differed from the cold output: the first five IDs were `[20, 15, 15, 24, 20]` for each hot request, versus `[20, 20, 15, 15, 20]` for the cold request. This shows that a cold-versus-cached output difference also occurs without CPU offload in this setup. It does not establish its cause, numerical severity, or equivalence of the Native and GPU-only paths. Raw local files are in `results/gate-gpu-control-32k-01/`; `results/` is intentionally not tracked by Git.

On another fresh GPU-only server, a 1,024-token prefix of B was run first to exercise the model. The subsequent first A request still had zero GPU prefix hits, and each of two later A requests had 31,984 hits. The cold A and two hot A outputs repeated the same cold/hot difference seen in the previous GPU-only control. A short warmup does not establish that all 32K-specific kernels were warmed or exclude other numerical or scheduling effects. Its raw local files are in `results/gate-gpu-warm-control-32k-01/`.

### Exploratory log-probability control

On a further fresh GPU-only server with the same settings, the short B warmup followed by cold A and two hot A requests reproduced the same IDs and hit counts. This time the non-streaming requests asked vLLM for five candidate log probabilities per output token. At the first divergence (the second generated token), both paths had generated `5` first. Cold A reported log probabilities of approximately -2.619 for `5` and -2.744 for `0`; hot A reported approximately -2.636 for both `0` and `5`, and selected `0`. The two hot responses agreed. This observation suggests inspecting the sensitivity of greedy choice to the reported candidate scores, but it does not explain why the scores differ, prove the underlying logits were equal, or establish an acceptable quality threshold. The synthetic input and single cold/hot sequence are insufficient for generalization. Full responses and snapshots are local under `results/logprob-gpu-control-32k-01/`.

These tests were not designed as a fair latency comparison: the Native and GPU-only sequences differ, warming is incomplete, and there are too few independent trials. No other request was decoding during the A reload. The observations therefore do not answer whether H2D transfers contend with Decode for 3–4 agents.

Next, investigate output differences with repeated independent servers, more complete model warmup with demonstrably cold KV, meaningful licensed prompts and suitable numerical/quality checks. Preserve a strict equality failure until a justified acceptance criterion is chosen. Then validate the corresponding LMCache path, and establish measured reload/Decode overlap plus appropriate controls before collecting the 3–4-agent comparison.
