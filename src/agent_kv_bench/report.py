"""Summarize a single run without mixing failed or grouped-token observations."""

import argparse
import json
import math
import re
from pathlib import Path


def percentiles(values):
    values = sorted(values)
    result = {"count": len(values)}
    for label, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
        if not values:
            result[label] = None
            continue
        position = (len(values) - 1) * fraction
        lo, hi = math.floor(position), math.ceil(position)
        result[label] = values[lo] + (values[hi] - values[lo]) * (position - lo)
    return result


def summarize(config, summary, records):
    successful = [r for r in records if "error" not in r]
    failed = [r for r in records if "error" in r]
    ttft = [r["ttft_seconds"] for r in successful if r.get("ttft_seconds") is not None]
    intervals = [v for r in successful if r.get("one_token_per_event") is True
                 for v in (r.get("token_inter_arrival_seconds") or [])]
    grouped = sum(r.get("one_token_per_event") is not True for r in successful)
    count_known = [r for r in successful if (r.get("usage") or {}).get("completion_tokens") is not None]
    output_tokens = sum(r["usage"]["completion_tokens"] for r in count_known)
    duration = summary["finished_unix_seconds"] - config["started_unix_seconds"]
    return {
        "requests_expected": config["concurrency"] * config["turns"],
        "requests_recorded": len(records), "requests_succeeded": len(successful),
        "requests_failed": len(failed), "requests_skipped_after_error": max(
            0, config["concurrency"] * config["turns"] - len(records)),
        "errors": [r["error"] for r in failed],
        "ttft_seconds": percentiles(ttft), "token_inter_arrival_seconds": percentiles(intervals),
        "requests_without_single_token_events": grouped,
        "output_token_count_from_usage": output_tokens,
        "requests_without_output_usage": len(successful) - len(count_known),
        "run_wall_seconds": duration,
        "output_tokens_per_run_second": (output_tokens / duration if duration > 0 and
                                         len(count_known) == len(successful) and successful else None),
        "metrics_before_error": summary.get("metrics_before_error"),
        "metrics_after_error": summary.get("metrics_after_error"),
        "notes": ["Percentiles use linear interpolation; inspect sample counts.",
                  "Token intervals are pooled across requests with one token per event; client/network buffering is included.",
                  "Run wall time includes client workload preparation and metrics collection; throughput counts successful requests only and is not a steady-state rate.",
                  "No goodput is reported without an explicit SLO."],
    }


COUNTERS = {
    "lmcache_mp_num_chunks_loaded_total",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
    "vllm:num_preemptions_total", "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:kv_offload_load_bytes_total", "vllm:kv_offload_store_bytes_total",
}


def counter_samples(text):
    samples = {}
    for line in text.splitlines():
        match = re.match(r'^([^\s{]+)(\{[^}]*\})?\s+([^\s]+)', line)
        if not match or match.group(1) not in COUNTERS:
            continue
        value = float(match.group(3))
        if math.isfinite(value):
            samples[match.group(1) + (match.group(2) or "")] = value
    return samples


def counter_changes(before, after):
    earlier, later = counter_samples(before), counter_samples(after)
    result = {}
    for key in sorted(earlier.keys() | later.keys()):
        old, new = earlier.get(key), later.get(key)
        delta = new - old if old is not None and new is not None and new >= old else None
        result[key] = {"before": old, "after": new, "delta": delta}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON to a new file instead of stdout")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (args.run / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    report = summarize(config, summary, records)
    before, after = args.run / "metrics_before.prom", args.run / "metrics_after.prom"
    report["engine_counter_changes"] = (
        counter_changes(before.read_text(encoding="utf-8"), after.read_text(encoding="utf-8"))
        if before.exists() and after.exists() else None
    )
    report["notes"].append("Engine counter deltas require the same labelled series in both snapshots and no reset; missing is not zero.")
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
