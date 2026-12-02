"""Inspect named GPU kernels within the longest matching Nsight NVTX range.

An NVTX range and kernel names support correlation, not request identity,
physical memory-traffic measurement, or causal claims. Check logs and clocks.
"""

import argparse
import json
import sqlite3
from pathlib import Path


def analyze(connection, nvtx_name, kernel_substring):
    event = connection.execute(
        "SELECT e.start,e.end FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId=s.id "
        "WHERE e.end IS NOT NULL AND COALESCE(e.text,s.value)=? ORDER BY e.end-e.start DESC LIMIT 1",
        (nvtx_name,)).fetchone()
    if not event:
        raise ValueError(f"No completed NVTX range named {nvtx_name!r}")
    start, end = event
    selected = connection.execute(
        "SELECT k.start,k.end,k.deviceId,k.contextId,k.globalPid,k.streamId,s.value "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id "
        "WHERE k.start>=? AND k.end<=? AND instr(s.value,?)>0 ORDER BY k.start",
        (start, end, kernel_substring)).fetchall()
    if not selected:
        raise ValueError("No matching GPU kernels wholly inside the NVTX range")
    identities = {(r[2], r[3], r[4]) for r in selected}
    if len(identities) != 1:
        raise ValueError("Selected kernels span multiple GPU process/context identities")
    device, context, pid = identities.pop()
    kernel_start = min(r[0] for r in selected)
    kernel_end = max(r[1] for r in selected)
    others = connection.execute(
        "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id "
        "WHERE k.deviceId=? AND k.contextId=? AND k.globalPid=? AND k.start<? AND k.end>? "
        "AND instr(s.value,?)=0", (device, context, pid, kernel_end, kernel_start, kernel_substring)).fetchone()[0]
    base = connection.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
    return {"nvtx_name": nvtx_name, "nvtx_start_ns": start, "nvtx_end_ns": end,
            "nvtx_duration_ms": (end-start)/1e6, "kernel_substring": kernel_substring,
            "selected_kernel_count": len(selected), "kernel_span_ms": (kernel_end-kernel_start)/1e6,
            "sum_selected_kernel_ms": sum(r[1]-r[0] for r in selected)/1e6,
            "kernel_start_utc_epoch_ns": None if base is None else base[0]+kernel_start,
            "kernel_end_utc_epoch_ns": None if base is None else base[0]+kernel_end,
            "device": device, "context": context, "global_pid": pid,
            "streams": sorted({r[5] for r in selected}),
            "other_captured_kernels_intersecting_selected_span": others,
            "note": "Longest NVTX range and selected kernel names require request-log correlation. Only the captured process/context is checked; kernel spans do not prove physical bytes or causation."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--nvtx-name", required=True)
    p.add_argument("--kernel-substring", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.sqlite.is_file():
        raise SystemExit("SQLite export does not exist")
    with sqlite3.connect(args.sqlite) as connection:
        report = analyze(connection, args.nvtx_name, args.kernel_substring)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
