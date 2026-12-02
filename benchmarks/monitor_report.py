"""Summarize sampled scheduler gauges over the recorded client request window."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


def gauge(lines, name):
    values = []
    for line in lines:
        match = re.match(r"^([^\s{]+)(?:\{[^}]*\})?\s+([^\s]+)", line)
        if match and match.group(1) == name:
            try:
                value = float(match.group(2))
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
    return sum(values) if values else None


def summarize(samples, records):
    valid = [r for r in records if r.get("started_unix_seconds") is not None and r.get("elapsed_seconds") is not None]
    if not valid:
        raise ValueError("No completed request has a measurable client window")
    start = min(r["started_unix_seconds"] for r in valid)
    end = max(r["started_unix_seconds"] + r["elapsed_seconds"] for r in valid)
    window = [s for s in samples if start <= s.get("started_unix_seconds", 0) <= end]
    result = {"window_start_unix_seconds": start, "window_end_unix_seconds": end,
              "samples_in_window": len(window), "sampling_errors_in_window": sum("error" in s for s in window)}
    for short, name in (("running", "vllm:num_requests_running"), ("waiting", "vllm:num_requests_waiting")):
        values = [gauge(s.get("samples", []), name) for s in window]
        measured = [v for v in values if v is not None]
        result[short] = {"observations": len(measured), "missing": len(values)-len(measured),
                         "max": max(measured) if measured else None,
                         "sample_histogram": {str(k): v for k, v in sorted(Counter(measured).items())}}
    result["note"] = ("Counts are discrete samples, not time-weighted or Decode-specific. "
                      "The window is bounded by completed client records and may omit failed/incomplete requests.")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = [json.loads(x) for x in (args.run / "requests.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    samples = [json.loads(x) for x in args.samples.read_text(encoding="utf-8").splitlines() if x.strip()]
    result = summarize(samples, records)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
