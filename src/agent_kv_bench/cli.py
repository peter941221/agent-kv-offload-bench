"""Streaming vLLM workload runner with validated token-ID event timing."""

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
    p.add_argument("--trace", type=Path, help="Replay fixed prompts from an exported reference trace")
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


def prepare_workload(args, tokenizer):
    """Build all initial contexts and tool returns before receiving any streams."""
    shared = token_sequence(tokenizer, args.shared_tokens, args.seed)
    prompts = [shared + token_sequence(tokenizer, args.context_tokens, f"{args.seed}:agent:{index}")
               for index in range(args.concurrency)]
    tools = [[token_sequence(tokenizer, args.tool_tokens, f"{args.seed}:tool:{index}:{turn}")
              for turn in range(args.turns - 1)] for index in range(args.concurrency)]
    return prompts, tools


def prepare_request(args, prompt):
    """Serialize outside the event loop before measuring request latency."""
    payload = {"model": args.model, "prompt": prompt, "max_tokens": args.output_tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}, "return_token_ids": True}
    digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return body, digest


def extend_prompt(prompt, output_ids, tool_ids):
    return prompt + output_ids + tool_ids


async def metrics(client, base_url, path):
    try:
        response = await client.get(f"{base_url}/metrics")
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
        return None
    except httpx.HTTPError as exc:
        return f"{type(exc).__name__}: {exc}"


async def stream_request(client, args, prompt, prepared_body=None, first_token_event=None):
    if prepared_body is None:
        prepared_body, _ = await asyncio.to_thread(prepare_request, args, prompt)
    started_wall = time.time()
    start = time.perf_counter()
    chunks, timestamps, token_events, output_ids = [], [], [], []
    usage, finish_reason, request_id = None, None, None
    done = False
    async with client.stream("POST", f"{args.base_url}/v1/completions", content=prepared_body,
                             headers={"Content-Type": "application/json"}) as response:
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
            arrival = time.perf_counter() - start
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("id") is not None:
                if not isinstance(event["id"], str) or (request_id is not None and request_id != event["id"]):
                    raise RuntimeError("Server returned an invalid or inconsistent request ID")
                request_id = event["id"]
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                chunk = choice.get("text", "")
                if chunk:
                    chunks.append(chunk)
                    timestamps.append(arrival)
                ids = choice.get("token_ids") or []
                if ids:
                    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
                        raise RuntimeError("Server returned invalid token IDs")
                    output_ids.extend(ids)
                    token_events.append({"arrival_seconds": arrival, "token_ids": ids})
                    if first_token_event is not None:
                        first_token_event.set()
    if not done:
        raise RuntimeError("Stream ended without [DONE]")
    if not output_ids:
        raise RuntimeError("Server returned no token IDs; return_token_ids support is required")
    if usage is not None and usage.get("completion_tokens") is not None:
        if usage["completion_tokens"] != len(output_ids):
            raise RuntimeError("Streamed token IDs do not match server completion usage")
    one_token_per_event = all(len(event["token_ids"]) == 1 for event in token_events)
    token_arrivals = [event["arrival_seconds"] for event in token_events]
    return {"text": "".join(chunks), "started_unix_seconds": started_wall, "request_id": request_id,
            "chunk_arrival_seconds": timestamps,
            "output_token_ids": output_ids, "token_events": token_events,
            "one_token_per_event": one_token_per_event,
            "token_inter_arrival_seconds": ([b - a for a, b in zip(token_arrivals, token_arrivals[1:])]
                                            if one_token_per_event else None),
            "ttft_seconds": token_arrivals[0],
            "first_text_seconds": timestamps[0] if timestamps else None,
            "elapsed_seconds": time.perf_counter() - start,
            "usage": usage, "finish_reason": finish_reason}


async def run(args, tokenizer):
    trace_path = getattr(args, "trace", None)
    trace, trace_sha256, trace_bytes = None, None, None
    if trace_path:
        from agent_kv_bench.trace import load_trace
        trace, trace_sha256, trace_bytes = await asyncio.to_thread(load_trace, trace_path, args)
    args.output.mkdir(parents=True, exist_ok=False)
    if trace_bytes is not None:
        (args.output / "trace.json").write_bytes(trace_bytes)
    metadata = vars(args).copy()
    metadata["output"] = str(args.output)
    if trace_path:
        metadata["trace"] = str(trace_path)
        metadata["trace_sha256"] = trace_sha256
    metadata["started_unix_seconds"] = time.time()
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    records = []
    records_path = args.output / "requests.jsonl"
    records_path.touch(exist_ok=False)

    def save_record_sync(record):
        # Persist completed requests immediately so an interrupted run retains evidence.
        with records_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    save_lock = asyncio.Lock()
    async def save_record(record):
        async with save_lock:
            await asyncio.to_thread(save_record_sync, record)
            records.append(record)

    if trace is None:
        prompts, tool_results = await asyncio.to_thread(prepare_workload, args, tokenizer)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0), trust_env=False) as client:
        before_error = await metrics(client, args.base_url, args.output / "metrics_before.prom")
        async def agent(index):
            await asyncio.sleep(index * args.stagger)
            prompt = prompts[index] if trace is None else None
            for turn in range(args.turns):
                if trace is not None:
                    prompt = trace[index, turn]["prompt_token_ids"]
                body, digest = await asyncio.to_thread(prepare_request, args, prompt)
                record = {"agent": index, "turn": turn, "prompt_tokens": len(prompt),
                          "prompt_sha256": digest,
                          "started_unix_seconds": time.time()}
                if trace is not None:
                    record["reference_output_token_ids"] = trace[index, turn]["reference_output_token_ids"]
                try:
                    result = await stream_request(client, args, prompt, prepared_body=body)
                    result.pop("text")
                    output_ids = result["output_token_ids"]
                    record.update(result)
                    usage = record.get("usage") or {}
                    if usage.get("completion_tokens") != args.output_tokens or record.get("finish_reason") != "length":
                        record["error"] = "Server did not confirm the requested output length and length finish reason"
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    await save_record(record)
                    break
                await save_record(record)
                if "error" in record:
                    break
                if turn + 1 < args.turns:
                    await asyncio.sleep(args.tool_wait)
                    if trace is None:
                        prompt = await asyncio.to_thread(extend_prompt, prompt, output_ids, tool_results[index][turn])
        await asyncio.gather(*(agent(index) for index in range(args.concurrency)))
        after_error = await metrics(client, args.base_url, args.output / "metrics_after.prom")
    summary = {"finished_unix_seconds": time.time(), "requests_recorded": len(records),
               "errors": sum("error" in record for record in records),
               "metrics_before_error": before_error, "metrics_after_error": after_error}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] or before_error or after_error else 0


def main():
    args = parser().parse_args()
    if any(getattr(args, key) <= 0 for key in ("concurrency", "turns", "output_tokens")):
        raise SystemExit("concurrency, turns and output-tokens must be positive")
    if any(getattr(args, key) < 0 for key in ("shared_tokens", "context_tokens", "tool_tokens", "tool_wait", "stagger")):
        raise SystemExit("token counts and wait times must not be negative")
    tokenizer = None
    if args.trace is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.tokenizer_revision)
    raise SystemExit(asyncio.run(run(args, tokenizer)))


if __name__ == "__main__":
    main()
