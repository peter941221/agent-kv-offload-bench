"""Compare one fixed prompt across cold and hot GPU-prefix-cache requests.

Run on a freshly started, dedicated vLLM server. This is a numerical control,
not a benchmark or proof that CPU offloading is correct.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from agent_kv_bench.cache_gate import counter, delta


async def run(args):
    prompt_bytes = args.prompts.read_bytes()
    prompts = json.loads(prompt_bytes)
    a, b = prompts["A"], prompts["B"]
    if not a or not b or a[0] == b[0] or args.warmup_tokens > len(b):
        raise ValueError("A and B need distinct first tokens and a sufficiently long B warmup")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output": str(args.output), "prompts": str(args.prompts),
              "started_unix_seconds": time.time()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "prompts.json").write_bytes(prompt_bytes)
    records = []
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        async def snapshot(name):
            response = await client.get(args.base_url + "/metrics")
            response.raise_for_status()
            (args.output / f"metrics_{name}.prom").write_text(response.text, encoding="utf-8")
            return response.text

        before = await snapshot("initial")
        initial_queries = counter(before, "vllm:prefix_cache_queries_total")
        if args.expect_cache == "enabled" and initial_queries != 0:
            raise RuntimeError("Cannot verify the enabled prefix cache is cold")
        if args.expect_cache == "disabled" and initial_queries not in (None, 0):
            raise RuntimeError("The server already handled prefix-cache queries")

        steps = [("warmup", b[:args.warmup_tokens]), ("a_cold", a)]
        steps.extend((f"a_repeat_{i}", a) for i in range(1, args.repeats + 1))
        for name, prompt in steps:
            print(name, flush=True)
            payload = {"model": args.model, "prompt": prompt, "max_tokens": args.output_tokens,
                       "temperature": 0, "ignore_eos": True, "stream": False,
                       "return_token_ids": True, "logprobs": args.logprobs}
            response = await client.post(args.base_url + "/v1/completions", json=payload)
            if response.status_code != 200:
                (args.output / f"{name}_error.txt").write_text(response.text, encoding="utf-8")
            response.raise_for_status()
            result = response.json()
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            await asyncio.sleep(args.settle_seconds)
            after = await snapshot(name)
            choice = result["choices"][0]
            ids = choice.get("token_ids")
            if (not isinstance(ids, list) or len(ids) != args.output_tokens or
                (result.get("usage") or {}).get("completion_tokens") != args.output_tokens or
                choice.get("finish_reason") != "length" or choice.get("logprobs") is None):
                raise RuntimeError(f"{name}: output length or log probabilities not confirmed")
            hits = delta(before, after, "vllm:prefix_cache_hits_total")
            queried = delta(before, after, "vllm:prefix_cache_queries_total")
            record = {"name": name, "request_id": result.get("id"), "output_token_ids": ids,
                      "gpu_hit_token_delta": hits, "gpu_query_token_delta": queried}
            records.append(record)
            (args.output / f"{name}_observation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(json.dumps(record), flush=True)
            before = after

    cold, repeats = records[1], records[2:]
    enabled_checks = [cold["gpu_hit_token_delta"] == 0,
                      all(r["gpu_query_token_delta"] == len(a) for r in [cold, *repeats]),
                      all(r["gpu_hit_token_delta"] is not None and
                          r["gpu_hit_token_delta"] >= len(a) - 256 for r in repeats)]
    disabled_checks = [all(r["gpu_hit_token_delta"] == 0 for r in records)]
    cache_condition_verified = all(enabled_checks if args.expect_cache == "enabled" else disabled_checks)
    differences = []
    cold_logprobs = json.loads((args.output / "a_cold.json").read_text(encoding="utf-8"))["choices"][0]["logprobs"]
    for item in repeats:
        mismatch = next((i for i, (x, y) in enumerate(zip(cold["output_token_ids"],
                                                          item["output_token_ids"])) if x != y), None)
        repeat_logprobs = json.loads((args.output / f'{item["name"]}.json').read_text(encoding="utf-8"))["choices"][0]["logprobs"]
        differences.append({"name": item["name"], "first_differing_token_index": mismatch,
                            "returned_logprobs_identical_if_same_tokens": (
                                cold_logprobs == repeat_logprobs if mismatch is None else None)})
    summary = {"expect_cache": args.expect_cache, "cache_condition_verified": cache_condition_verified,
               "cold_repeat_comparisons": differences, "finished_unix_seconds": time.time(),
               "note": "Token equality is not proof of quality or numerical identity; review the raw log probabilities."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if cache_condition_verified else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:18000")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--expect-cache", choices=("enabled", "disabled"), required=True)
    parser.add_argument("--warmup-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--logprobs", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup_tokens, args.output_tokens, args.logprobs, args.repeats) <= 0 or args.settle_seconds < 0:
        raise SystemExit("Counts must be positive and settle time nonnegative")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
