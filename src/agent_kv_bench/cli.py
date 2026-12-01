"""Minimal streaming workload runner; timestamps refer to SSE chunks, not tokens."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

import httpx


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--tokenizer-revision", default=None)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--shared-tokens", type=int, default=2000)
    p.add_argument("--context-tokens", type=int, default=26000)
    p.add_argument("--tool-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--tool-wait", type=float, default=1.0)
    p.add_argument("--stagger", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    return p


def token_sequence(tokenizer, count, seed):
    """Build deterministic token IDs from an agent-specific pseudo-document."""
    rng = random.Random(seed)
    ids = []
    while len(ids) < count:
        text = " ".join(f"document_{rng.getrandbits(64):016x}" for _ in range(256))
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not encoded:
            raise ValueError("Tokenizer produced no tokens")
        ids.extend(encoded)
    return ids[:count]


async def metrics(client, base_url, path):
    try:
        response = await client.get(f"{base_url}/metrics")
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
        return None
    except httpx.HTTPError as exc:
        return f"{type(exc).__name__}: {exc}"


async def stream_request(client, args, prompt):
    payload = {"model": args.model, "prompt": prompt, "max_tokens": args.output_tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    chunks, timestamps, usage, finish_reason = [], [], None, None
    done = False
    async with client.stream("POST", f"{args.base_url}/v1/completions", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            if not data:
                continue
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                chunk = choice.get("text", "")
                if chunk:
                    chunks.append(chunk)
                    timestamps.append(time.perf_counter() - start)
    if not done:
        raise RuntimeError("Stream ended without [DONE]")
    return {"text": "".join(chunks), "chunk_arrival_seconds": timestamps,
            "ttft_seconds": timestamps[0] if timestamps else None,
            "elapsed_seconds": time.perf_counter() - start,
            "usage": usage, "finish_reason": finish_reason}


async def run(args, tokenizer):
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = vars(args).copy()
    metadata["output"] = str(args.output)
    metadata["started_unix_seconds"] = time.time()
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    records = []
    shared = token_sequence(tokenizer, args.shared_tokens, args.seed)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0), trust_env=False) as client:
        before_error = await metrics(client, args.base_url, args.output / "metrics_before.prom")
        async def agent(index):
            await asyncio.sleep(index * args.stagger)
            prompt = shared + token_sequence(tokenizer, args.context_tokens, f"{args.seed}:agent:{index}")
            for turn in range(args.turns):
                record = {"agent": index, "turn": turn, "prompt_tokens": len(prompt),
                          "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                          "started_unix_seconds": time.time()}
                try:
                    result = await stream_request(client, args, prompt)
                    text = result.pop("text")
                    output_ids = tokenizer.encode(text, add_special_tokens=False)
                    record.update(result)
                    record["retokenized_output_tokens"] = len(output_ids)
                    records.append(record)
                    if turn + 1 < args.turns:
                        await asyncio.sleep(args.tool_wait)
                        prompt += output_ids + token_sequence(tokenizer, args.tool_tokens, f"{args.seed}:tool:{index}:{turn}")
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    records.append(record)
                    break
        await asyncio.gather(*(agent(index) for index in range(args.concurrency)))
        after_error = await metrics(client, args.base_url, args.output / "metrics_after.prom")
    with (args.output / "requests.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"finished_unix_seconds": time.time(), "requests_recorded": len(records),
               "errors": sum("error" in record for record in records),
               "metrics_before_error": before_error, "metrics_after_error": after_error}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


def main():
    args = parser().parse_args()
    if any(getattr(args, key) <= 0 for key in ("concurrency", "turns", "output_tokens")):
        raise SystemExit("concurrency, turns and output-tokens must be positive")
    if any(getattr(args, key) < 0 for key in ("shared_tokens", "context_tokens", "tool_tokens", "tool_wait", "stagger")):
        raise SystemExit("token counts and wait times must not be negative")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.tokenizer_revision)
    raise SystemExit(asyncio.run(run(args, tokenizer)))
