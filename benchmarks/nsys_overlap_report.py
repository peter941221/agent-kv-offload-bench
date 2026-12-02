"""Summarize GPU kernels overlapping large H2D copies in an Nsight SQLite export.

This examines captured CUDA contexts only; it does not identify which request a
kernel belongs to or prove that a copy is KV data. Correlate logs and metrics.
"""

import argparse
import json
import sqlite3
from pathlib import Path


def analyze(connection, min_bytes, top):
    base = connection.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
    kinds = dict(connection.execute("SELECT id,label FROM ENUM_CUDA_MEM_KIND").fetchall())
    copies = connection.execute(
        "SELECT start,end,bytes,deviceId,contextId,streamId,globalPid,srcKind,dstKind FROM CUPTI_ACTIVITY_KIND_MEMCPY "
        "WHERE copyKind=1 AND bytes>=? ORDER BY bytes DESC LIMIT ?", (min_bytes, top)).fetchall()
    results = []
    for start, end, size, device, context, stream, pid, src, dst in copies:
        kernels = connection.execute(
            "SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE deviceId=? AND contextId=? AND globalPid=? AND start<? AND end>? ORDER BY start",
            (device, context, pid, end, start)).fetchall()
        intersection = sum(max(0, min(end, ke) - max(start, ks)) for ks, ke, _ in kernels)
        results.append({"start_ns": start, "end_ns": end, "duration_ms": (end - start) / 1e6,
                        "start_utc_epoch_ns": None if base is None else base[0] + start,
                        "end_utc_epoch_ns": None if base is None else base[0] + end,
                        "bytes": size, "device": device, "context": context, "stream": stream,
                        "source_memory_kind": kinds.get(src), "destination_memory_kind": kinds.get(dst),
                        "global_pid": pid, "overlapping_captured_kernel_count": len(kernels),
                        "sum_kernel_intersection_ms": intersection / 1e6})
    return {"copy_count_returned": len(results), "copies": results,
            "note": "Captured same-process/context kernels only; summed intersections can double-count overlapping kernels. Copy identity and causal effects require independent evidence."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--min-copy-mib", type=float, default=256)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.sqlite.is_file() or args.min_copy_mib <= 0 or args.top <= 0:
        raise SystemExit("An existing SQLite export and positive thresholds are required")
    with sqlite3.connect(args.sqlite) as connection:
        report = analyze(connection, int(args.min_copy_mib * 1024 * 1024), args.top)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
