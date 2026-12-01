"""Measure pinned transfer and GEMV workloads, alone and concurrently.

Times are CUDA event intervals, including any device or host submission gaps.
Event-window overlap does not prove copy-engine/kernel overlap; use Nsight for that.
"""

import argparse
import json
import math
import platform
import statistics
import threading
import time
from pathlib import Path

import torch


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--copy-mib", type=int, default=64)
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--cols", type=int, default=8192)
    p.add_argument("--target-seconds", type=float, default=0.5)
    p.add_argument("--trials", type=int, default=3)
    return p


def timed_phase(operations, iterations):
    """Launch one operation per thread/stream and retain event-window boundaries."""
    torch.cuda.synchronize()
    origin = torch.cuda.Event(enable_timing=True)
    origin.record()
    origin.synchronize()
    barrier = threading.Barrier(len(operations) + 1)
    states, errors = {}, []
    streams = {name: torch.cuda.Stream() for name in operations}

    def launch(name, operation):
        try:
            torch.cuda.set_device(0)
            stream = streams[name]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            barrier.wait()
            with torch.cuda.stream(stream):
                start.record(stream)
                for _ in range(iterations[name]):
                    operation()
                end.record(stream)
            states[name] = (start, end)
        except BaseException as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            barrier.abort()

    workers = [threading.Thread(target=launch, args=(name, op)) for name, op in operations.items()]
    for worker in workers:
        worker.start()
    barrier.wait()
    for worker in workers:
        worker.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    torch.cuda.synchronize()
    windows = {}
    for name, (start, end) in states.items():
        begin = origin.elapsed_time(start)
        finish = origin.elapsed_time(end)
        windows[name] = {"start_ms": begin, "end_ms": finish,
                         "elapsed_ms": start.elapsed_time(end), "iterations": iterations[name]}
    common_ms = max(0.0, min(v["end_ms"] for v in windows.values()) -
                    max(v["start_ms"] for v in windows.values()))
    for value in windows.values():
        value["common_window_fraction"] = min(1.0, common_ms / value["elapsed_ms"]) if value["elapsed_ms"] else 0.0
    return {"common_window_ms": common_ms, "operations": windows}


def main():
    args = parser().parse_args()
    if args.copy_mib <= 0 or args.rows <= 0 or args.cols <= 0 or args.target_seconds <= 0 or args.trials <= 0:
        raise SystemExit("All sizes, target-seconds and trials must be positive")
    if args.cols > 65504:
        raise SystemExit("cols must not exceed the largest finite FP16 result (65504)")
    if args.output.exists():
        raise SystemExit("Output already exists; choose a fresh path")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.cuda.set_device(0)
    size = args.copy_mib * 1024 * 1024
    host_in = torch.empty(size, dtype=torch.uint8, pin_memory=True).fill_(7)
    host_out = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    if not host_in.is_pinned() or not host_out.is_pinned():
        raise RuntimeError("Transfer buffers are not pinned")
    device_in = torch.empty(size, dtype=torch.uint8, device="cuda")
    device_out = torch.full((size,), 13, dtype=torch.uint8, device="cuda")
    weights = torch.ones((args.rows, args.cols), dtype=torch.float16, device="cuda")
    vector = torch.ones(args.cols, dtype=torch.float16, device="cuda")
    result = torch.empty(args.rows, dtype=torch.float16, device="cuda")
    operations = {
        "h2d": lambda: device_in.copy_(host_in, non_blocking=True),
        "d2h": lambda: host_out.copy_(device_out, non_blocking=True),
        "gemv": lambda: torch.mv(weights, vector, out=result),
    }
    # Warm library handles and kernels before estimating iteration counts.
    for operation in operations.values():
        for _ in range(32):
            operation()
    torch.cuda.synchronize()

    calibration = {}
    counts = {}
    for name, op in operations.items():
        trial = timed_phase({name: op}, {name: 64})
        ms = trial["operations"][name]["elapsed_ms"]
        if ms <= 0:
            raise RuntimeError(f"Invalid CUDA timing for {name}")
        counts[name] = min(100000, max(64, math.ceil(args.target_seconds * 1000 * 64 / ms)))
        calibration[name] = trial

    trials = []
    for _ in range(args.trials):
        for name, operation in operations.items():
            trials.append({"phase": name, **timed_phase({name: operation}, counts)})
        trials.append({"phase": "concurrent", **timed_phase(operations, counts)})

    gemv_sample = result[0].item()
    if (device_in[0].item() != 7 or host_out[0].item() != 13 or
            not math.isclose(gemv_sample, args.cols, rel_tol=0.001, abs_tol=1)):
        raise RuntimeError("Transfer or GEMV output check failed")
    for trial in trials:
        for name, observation in trial["operations"].items():
            seconds = observation["elapsed_ms"] / 1000
            observation["operations_per_second"] = observation["iterations"] / seconds
            if name != "gemv":
                observation["gb_per_second"] = size * observation["iterations"] / seconds / 1e9

    medians = {}
    for phase in ("h2d", "d2h", "gemv", "concurrent"):
        selected = [trial for trial in trials if trial["phase"] == phase]
        medians[phase] = {
            name: statistics.median(t["operations"][name]["operations_per_second"] for t in selected)
            for name in selected[0]["operations"]
        }
    report = {
        "created_unix_seconds": time.time(), "config": {**vars(args), "output": str(args.output)},
        "platform": platform.platform(), "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "pinned_inputs_verified": True, "output_samples_verified": True,
        "copy_bytes_per_iteration": size, "gemv_matrix_dtype": "float16",
        "calibration": calibration, "iterations": counts, "trials": trials,
        "median_operations_per_second": medians,
        "gemv_concurrent_slowdown_ratio": medians["gemv"]["gemv"] / medians["concurrent"]["gemv"],
        "caveat": "CUDA event windows include submission gaps; overlapping windows do not prove simultaneous engine activity.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps({"output": str(args.output), "iterations": counts,
                      "median_operations_per_second": medians,
                      "gemv_concurrent_slowdown_ratio": report["gemv_concurrent_slowdown_ratio"]}, indent=2))


if __name__ == "__main__":
    main()
