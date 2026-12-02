"""Sample selected vLLM scheduler and cache metrics in a separate process."""

import argparse
import json
import time
from pathlib import Path

import httpx


METRICS = frozenset({
    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_requests_waiting_by_reason",
    "vllm:num_requests_kv_fetch_by_stage", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
    "vllm:kv_offload_load_bytes_total", "vllm:kv_offload_store_bytes_total",
})


def select_metrics(text):
    selected = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(None, 1)[0]
        if name in METRICS:
            selected.append(line)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:18000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.interval <= 0 or args.max_seconds <= 0 or args.stop_file.exists():
        raise SystemExit("Intervals must be positive and stop-file must not exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors, count = 0, 0
    start = time.monotonic()
    with args.output.open("x", encoding="utf-8") as output, httpx.Client(timeout=5, trust_env=False) as client:
        while not args.stop_file.exists() and time.monotonic() - start < args.max_seconds:
            before, monotonic_before = time.time(), time.monotonic()
            record = {"started_unix_seconds": before}
            try:
                response = client.get(args.base_url + "/metrics")
                response.raise_for_status()
                record["samples"] = select_metrics(response.text)
            except httpx.HTTPError as error:
                errors += 1
                record["error"] = f"{type(error).__name__}: {error}"
            record["finished_unix_seconds"] = time.time()
            output.write(json.dumps(record) + "\n")
            output.flush()
            count += 1
            remaining = args.interval - (time.monotonic() - monotonic_before)
            if remaining > 0:
                time.sleep(remaining)
        output.write(json.dumps({"finished_unix_seconds": time.time(), "samples_recorded": count,
                                 "errors": errors, "stopped_by_file": args.stop_file.exists()}) + "\n")
    print(json.dumps({"samples_recorded": count, "errors": errors, "stopped_by_file": args.stop_file.exists()}))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
