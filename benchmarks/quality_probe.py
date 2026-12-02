"""Exploratory cold/hot cache control using small, self-authored fictional QA tasks.

This is a consistency probe, not a representative quality benchmark. Run only
against a dedicated idle server and retain the resulting prompts and metrics.
"""

import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import httpx

from agent_kv_bench.cache_gate import delta


CASES = [
    ("Orchid", "The fictional research station's access color is cobalt.",
     "What is the research station's access color?", "cobalt"),
    ("Harbor", "The fictional archive is located in Bristol.",
     "In which city is the archive located?", "Bristol"),
    ("Quartz", "The fictional team scheduled the inspection for June.",
     "In which month is the inspection scheduled?", "June"),
    ("Willow", "The fictional delivery authorization code is 4821.",
     "What is the delivery authorization code?", "4821"),
]

FILLER = (" Background note: This is a fictional operations handbook. "
          "Routine maintenance records are reviewed by the team. "
          "No additional facts needed to answer the question are in this paragraph.")


def make_prompts(tokenizer, context_tokens):
    filler = tokenizer.encode(FILLER, add_special_tokens=False)
    if not filler:
        raise ValueError("Tokenizer returned no filler tokens")
    prompts = []
    for marker, fact, question, answer in CASES:
        prefix = tokenizer.encode(marker + " case. Read the fictional handbook. ", add_special_tokens=False)
        anchor = tokenizer.encode(" Important fact: " + fact + " ", add_special_tokens=False)
        suffix = tokenizer.encode(" Question: " + question +
                                  " Reply with only the exact answer.\nAnswer:", add_special_tokens=False)
        room = context_tokens - len(prefix) - len(anchor) - len(suffix)
        if room < 0:
            raise ValueError("Context too small for the prompt")
        repeated = (filler * (room // len(filler) + 1))[:room]
        midpoint = room // 2
        prompt = prefix + repeated[:midpoint] + anchor + repeated[midpoint:] + suffix
        prompts.append({"marker": marker, "answer": answer, "prompt_token_ids": prompt})
    if len({p["prompt_token_ids"][0] for p in prompts}) != len(prompts):
        raise ValueError("Prompts need distinct initial tokens to avoid shared-prefix hits")
    return prompts


async def run(args, prompts):
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output": str(args.output), "started_unix_seconds": time.time()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
    observations = []
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        async def snapshot(name):
            response = await client.get(args.base_url + "/metrics")
            response.raise_for_status()
            (args.output / f"metrics_{name}.prom").write_text(response.text, encoding="utf-8")
            return response.text

        async def request(name, index, phase, case, prompt, before):
            print(name, flush=True)
            payload = {"model": args.model, "prompt": prompt,
                       "max_tokens": args.output_tokens, "temperature": 0,
                       "return_token_ids": True, "stream": False}
            response = await client.post(args.base_url + "/v1/completions", json=payload)
            if response.status_code != 200:
                (args.output / f"{name}_error.txt").write_text(response.text, encoding="utf-8")
            response.raise_for_status()
            result = response.json()
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            await asyncio.sleep(args.settle_seconds)
            after = await snapshot(name)
            choice = result["choices"][0]
            contains = bool(re.search(r"(?<!\w)" + re.escape(case["answer"]) + r"(?!\w)",
                                      choice["text"], flags=re.IGNORECASE))
            item = {"case": index, "phase": phase, "answer": case["answer"],
                    "response_contains_expected": contains, "text": choice["text"],
                    "request_id": result.get("id"), "finish_reason": choice.get("finish_reason"),
                    "usage": result.get("usage"),
                    "output_token_ids": choice.get("token_ids"),
                    "gpu_hit_token_delta": delta(before, after, "vllm:prefix_cache_hits_total"),
                    "external_hit_token_delta": delta(before, after, "vllm:external_prefix_cache_hits_total"),
                    "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest()}
            observations.append(item)
            (args.output / f"{name}_observation.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
            print(json.dumps(item, ensure_ascii=False), flush=True)
            return after
        before = await snapshot("initial")
        for index, case in enumerate(prompts):
            for phase in ("cold", "hot"):
                name = f"case_{index}_{phase}"
                before = await request(name, index, phase, case, case["prompt_token_ids"], before)
        if args.pressure_revisit:
            case = prompts[-1]
            pressure = case["prompt_token_ids"].copy()
            pressure[0] = prompts[0]["prompt_token_ids"][0]
            (args.output / "pressure_prompt.json").write_text(json.dumps(pressure), encoding="utf-8")
            before = await request(f"case_{len(prompts)-1}_pressure", len(prompts)-1, "pressure",
                                   case, pressure, before)
            await request(f"case_{len(prompts)-1}_return", len(prompts)-1, "return",
                          case, case["prompt_token_ids"], before)
    (args.output / "observations.json").write_text(json.dumps(observations, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:18000")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--context-tokens", type=int, default=32000)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--pressure-revisit", action="store_true",
                        help="After the final hot case, pressure the GPU KV pool and revisit it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.context_tokens < 1 or args.output_tokens < 1 or args.settle_seconds < 0:
        raise SystemExit("Token counts must be positive and settle time nonnegative")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.tokenizer_revision)
    asyncio.run(run(args, make_prompts(tokenizer, args.context_tokens)))


if __name__ == "__main__":
    main()
