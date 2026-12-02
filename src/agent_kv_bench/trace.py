"""Export and validate fixed closed-loop input traces from successful runs."""

import argparse
import hashlib
import json
from pathlib import Path

from agent_kv_bench.cli import extend_prompt, prepare_workload


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def export_trace(run_dir, tokenizer):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if config.get("trace"):
        raise ValueError("A replay run cannot be used as a reference run")
    if not config.get("tokenizer_revision"):
        raise ValueError("The reference run must pin the tokenizer revision")
    if (summary.get("errors") != 0 or summary.get("metrics_before_error") or
        summary.get("metrics_after_error") or
        summary.get("requests_recorded") != config["concurrency"] * config["turns"]):
        raise ValueError("Reference run summary must confirm completion without errors")
    from types import SimpleNamespace
    args = SimpleNamespace(**config)
    prompts, tools = prepare_workload(args, tokenizer)
    records = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {}
    for record in records:
        key = (record["agent"], record["turn"])
        if key in by_key:
            raise ValueError(f"Duplicate reference request: {key}")
        by_key[key] = record
    expected = {(i, t) for i in range(args.concurrency) for t in range(args.turns)}
    if set(by_key) != expected:
        raise ValueError("Reference run must contain exactly one record per agent and turn")
    requests = []
    for agent in range(args.concurrency):
        prompt = prompts[agent]
        for turn in range(args.turns):
            record = by_key[agent, turn]
            ids = record.get("output_token_ids")
            if (record.get("error") or not isinstance(ids, list) or
                len(ids) != args.output_tokens or any(type(x) is not int or x < 0 for x in ids) or
                (record.get("usage") or {}).get("completion_tokens") != args.output_tokens or
                record.get("finish_reason") != "length"):
                raise ValueError(f"Reference request {(agent, turn)} was not fully successful")
            if record.get("prompt_tokens") != len(prompt) or record.get("prompt_sha256") != token_hash(prompt):
                raise ValueError(f"Reference prompt {(agent, turn)} could not be reconstructed")
            requests.append({"agent": agent, "turn": turn, "prompt_token_ids": prompt,
                             "reference_output_token_ids": ids})
            if turn + 1 < args.turns:
                prompt = extend_prompt(prompt, ids, tools[agent][turn])
    return {"schema_version": 1, "model": args.model, "tokenizer_revision": args.tokenizer_revision,
            "concurrency": args.concurrency, "turns": args.turns, "output_tokens": args.output_tokens,
            "requests": requests}


def load_trace(path, args):
    data = path.read_bytes()
    trace = json.loads(data)
    if trace.get("schema_version") != 1:
        raise ValueError("Unsupported trace schema")
    for field in ("model", "tokenizer_revision", "concurrency", "turns", "output_tokens"):
        if trace.get(field) != getattr(args, field):
            raise ValueError(f"Trace {field} does not match the run")
    if not trace.get("tokenizer_revision"):
        raise ValueError("Trace must pin tokenizer revision")
    requests = trace.get("requests")
    if not isinstance(requests, list):
        raise ValueError("Trace requests must be a list")
    by_key = {}
    for item in requests:
        if not isinstance(item, dict) or any(type(item.get(field)) is not int for field in ("agent", "turn")):
            raise ValueError("Trace request must have integer agent and turn")
        key = (item.get("agent"), item.get("turn"))
        if key in by_key:
            raise ValueError(f"Duplicate trace request: {key}")
        for name in ("prompt_token_ids", "reference_output_token_ids"):
            ids = item.get(name)
            if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
                raise ValueError(f"Invalid {name} for {key}")
        if len(item["reference_output_token_ids"]) != args.output_tokens:
            raise ValueError(f"Invalid reference output length for {key}")
        by_key[key] = item
    expected = {(i, t) for i in range(args.concurrency) for t in range(args.turns)}
    if set(by_key) != expected:
        raise ValueError("Trace must contain exactly one request per agent and turn")
    return by_key, hashlib.sha256(data).hexdigest(), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.reference_run / "config.json").read_text(encoding="utf-8"))
    if not config.get("tokenizer_revision"):
        raise SystemExit("The reference run must pin the tokenizer revision")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["tokenizer_revision"])
    trace = export_trace(args.reference_run, tokenizer)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(trace, output, ensure_ascii=True, separators=(",", ":"))
    print(f"Wrote {len(trace['requests'])} fixed requests to {args.output}")


if __name__ == "__main__":
    main()
