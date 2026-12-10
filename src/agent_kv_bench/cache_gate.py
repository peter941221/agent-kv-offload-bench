"""Check A→B→A cache reuse on a freshly started, otherwise idle server."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import httpx

from agent_kv_bench.cli import stream_request, token_sequence
from agent_kv_bench.report import counter_samples


def counter(text, name):
    samples = counter_samples(text)
    values = [value for key, value in samples.items() if key.split("{", 1)[0] == name]
    return sum(values) if values else None


def delta(before, after, name):
    old_samples = {key: value for key, value in counter_samples(before).items()
                   if key.split("{", 1)[0] == name}
    new_samples = {key: value for key, value in counter_samples(after).items()
                   if key.split("{", 1)[0] == name}
    if not old_samples or old_samples.keys() != new_samples.keys():
        return None
    if any(new_samples[key] < old_samples[key] for key in old_samples):
        return None
    return sum(new_samples[key] - old_samples[key] for key in old_samples)


MP_LOAD = "lmcache_mp_num_chunks_loaded_total"


def assess(before, after, context_tokens, same_output, backend="native",
           mp_before="", mp_after=""):
    gpu = delta(before, after, "vllm:prefix_cache_hits_total")
    external = delta(before, after, "vllm:external_prefix_cache_hits_total")
    load_before = counter(before, "vllm:kv_offload_load_bytes_total")
    load_after = counter(after, "vllm:kv_offload_load_bytes_total")
    load_delta = delta(before, after, "vllm:kv_offload_load_bytes_total")
    prior_external = counter(before, "vllm:external_prefix_cache_hits_total")
    # A fresh server, two distinct prompts and zero earlier external hits allow a
    # newly appearing nonzero series to support a load, without inventing a delta.
    load_evidence = ((load_delta is not None and load_delta > 0) or
                     (load_before is None and load_after is not None and load_after > 0
                      and prior_external == 0))
    checks = {"gpu_missed_at_least_256_tokens": gpu is not None and gpu <= context_tokens - 256,
              "external_hit_at_least_256_tokens": external is not None and external >= 256,
              "same_greedy_output_tokens": same_output}
    extra = {}
    if backend == "native":
        checks["nonzero_native_load_counter"] = load_evidence
        status = "passed" if all(checks.values()) else "not_verified"
        note = "An absent initial counter is unknown, not zero; output equality is only a small consistency check."
    elif backend == "lmcache-mp":
        chunks_before = counter(mp_before, MP_LOAD)
        chunks_after = counter(mp_after, MP_LOAD)
        chunks_delta = delta(mp_before, mp_after, MP_LOAD)
        checks["nonzero_lmcache_mp_load_counter"] = (
            (chunks_delta is not None and chunks_delta > 0)
            or (chunks_before is None and chunks_after is not None
                and chunks_after > 0 and prior_external == 0)
        )
        status = "passed" if all(checks.values()) else "not_verified"
        extra = {"mp_chunks_before": chunks_before, "mp_chunks_after": chunks_after,
                 "mp_chunks_delta": chunks_delta}
        note = "Use a fresh, dedicated LMCache server. A newly exported counter has no measured delta."
    elif backend == "lmcache":
        # External-hit metrics alone are not proof of an LMCache transfer. The
        # request-specific retrieval log must be reviewed separately.
        status = "needs_log_review" if all(checks.values()) else "not_verified"
        checks["request_specific_lmcache_retrieval_review"] = None
        note = "LMCache retrieval is not automatically verified; inspect the corresponding request log."
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    return {"status": status, "backend": backend, "checks": checks,
            "gpu_hit_token_delta": gpu, "external_hit_token_delta": external,
            "load_bytes_before": load_before, "load_bytes_after": load_after,
            "load_bytes_delta": load_delta,
            "note": note, **extra}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://localhost:18000")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--backend", choices=("native", "lmcache", "lmcache-mp"), default="native")
    p.add_argument("--lmcache-metrics-url", default="http://127.0.0.1:8080/metrics")
    p.add_argument("--tokenizer-revision", required=True)
    p.add_argument("--context-tokens", type=int, default=32000)
    p.add_argument("--output-tokens", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--settle-seconds", type=float, default=10)
    p.add_argument("--output", type=Path, required=True)
    return p


async def run(args, tokenizer):
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config["output"] = str(args.output)
    config["started_unix_seconds"] = time.time()
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Different first token prevents an accidental shared prefix block.
    ids_a = tokenizer.encode("apple", add_special_tokens=False)
    ids_b = tokenizer.encode("banana", add_special_tokens=False)
    if not ids_a or not ids_b or ids_a[0] == ids_b[0]:
        raise RuntimeError("Tokenizer did not yield distinct first tokens")
    prompts = {"A": ids_a[:1] + token_sequence(tokenizer, args.context_tokens - 1, f"{args.seed}:A"),
               "B": ids_b[:1] + token_sequence(tokenizer, args.context_tokens - 1, f"{args.seed}:B")}
    (args.output / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")

    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), trust_env=False) as client:
        mp = {}

        async def snapshot(name):
            response = await client.get(f"{args.base_url}/metrics")
            response.raise_for_status()
            (args.output / f"metrics_{name}.prom").write_text(response.text, encoding="utf-8")
            if args.backend == "lmcache-mp":
                response_mp = await client.get(args.lmcache_metrics_url)
                response_mp.raise_for_status()
                mp[name] = response_mp.text
                (args.output / f"lmcache_metrics_{name}.prom").write_text(mp[name], encoding="utf-8")
            return response.text

        initial = await snapshot("initial")
        if args.backend == "lmcache-mp" and counter(mp["initial"], MP_LOAD) not in (None, 0):
            raise RuntimeError("Use an idle, freshly started LMCache server with no prior loads")
        for key in ("vllm:prefix_cache_queries_total", "vllm:external_prefix_cache_queries_total"):
            if counter(initial, key) != 0:
                raise RuntimeError(f"Cold server cannot be established: {key} is absent or nonzero")

        records = {}
        for step, key in (("a_first", "A"), ("b_pressure", "B"), ("a_return", "A")):
            print(f"{step}: sending {len(prompts[key])} tokens", flush=True)
            result = await stream_request(client, args, prompts[key])
            text = result.pop("text")
            result["prompt_sha256"] = hashlib.sha256(json.dumps(prompts[key]).encode()).hexdigest()
            result["output_text"] = text
            records[step] = result
            (args.output / f"{step}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            if (result.get("usage") or {}).get("completion_tokens") != args.output_tokens or result.get("finish_reason") != "length":
                raise RuntimeError(f"{step}: output length/finish reason was not confirmed")
            # A fixed wait gives background transfers a chance to finish; it does
            # not prove quiescence, so snapshots and logs must be reviewed.
            await asyncio.sleep(args.settle_seconds)
            await snapshot(step)

    before = (args.output / "metrics_b_pressure.prom").read_text(encoding="utf-8")
    after = (args.output / "metrics_a_return.prom").read_text(encoding="utf-8")
    result = assess(before, after, args.context_tokens,
                    records["a_first"]["output_token_ids"] == records["a_return"]["output_token_ids"],
                    backend=args.backend, mp_before=mp.get("b_pressure", ""),
                    mp_after=mp.get("a_return", ""))
    result["finished_unix_seconds"] = time.time()
    (args.output / "gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["status"] == "passed" else 1


def main():
    args = parser().parse_args()
    if args.context_tokens < 256 or args.output_tokens < 1 or args.settle_seconds < 0:
        raise SystemExit("context-tokens must be >=256; output-tokens positive and settle-seconds nonnegative")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.tokenizer_revision)
    raise SystemExit(asyncio.run(run(args, tokenizer)))


if __name__ == "__main__":
    main()
