"""Explore a 32K Native reload while a shorter request is decoding.

Uses one dedicated cold server. Client timing and metrics do not prove actual
CUDA overlap or causation; use a separate trace and matched unprofiled runs.
"""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from agent_kv_bench.cache_gate import counter, delta
from agent_kv_bench.cli import stream_request
from agent_kv_bench.report import percentiles


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def request_args(args, output_tokens):
    return SimpleNamespace(base_url=args.base_url, model=args.model, output_tokens=output_tokens)


def check(result, output_tokens):
    if ((result.get("usage") or {}).get("completion_tokens") != output_tokens or
        result.get("finish_reason") != "length"):
        raise RuntimeError("Server did not confirm the requested output length")


def intervals_in_window(record, start, end):
    if not record["one_token_per_event"]:
        return None
    times = [record["started_unix_seconds"] + x["arrival_seconds"] for x in record["token_events"]]
    return [y - x for x, y in zip(times, times[1:]) if start <= x and y <= end]


async def profiler(container, action, session, output):
    command = ["docker", "exec", container, "/usr/local/cuda/bin/nsys", action, f"--session={session}"]
    result = await asyncio.to_thread(subprocess.run, command, capture_output=True, text=True)
    output.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"nsys {action} failed with exit code {result.returncode}; see {output}")


async def sample_scheduler(base_url, stop, period, samples):
    prefixes = ("vllm:num_requests_running{", "vllm:num_requests_waiting{",
                "vllm:num_requests_kv_fetch_by_stage{", "vllm:kv_cache_usage_perc{")
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        while not stop.is_set():
            started = time.time()
            try:
                response = await client.get(base_url + "/metrics")
                response.raise_for_status()
                lines = [line for line in response.text.splitlines() if line.startswith(prefixes)]
                samples.append({"started_unix_seconds": started, "finished_unix_seconds": time.time(),
                                "samples": lines})
            except httpx.HTTPError as error:
                samples.append({"started_unix_seconds": started, "finished_unix_seconds": time.time(),
                                "error": f"{type(error).__name__}: {error}"})
            try:
                await asyncio.wait_for(stop.wait(), timeout=period)
            except asyncio.TimeoutError:
                pass


async def run(args):
    prompt_bytes = args.prompts.read_bytes()
    prompts = json.loads(prompt_bytes)
    a, b = prompts["A"], prompts["B"]
    if len(a) < args.short_context or len(b) < 1 or a[0] == b[0] or 220 in (a[0], b[0]):
        raise ValueError("Prompts must have distinct first tokens and sufficient A length")
    short = [220] + a[1:args.short_context]
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output": str(args.output), "prompts": str(args.prompts),
              "started_unix_seconds": time.time()}
    save(args.output / "config.json", config)
    (args.output / "prompts.json").write_bytes(prompt_bytes)
    save(args.output / "short_prompt.json", short)
    long_args, short_args = request_args(args, args.long_output), request_args(args, args.short_output)
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        async def snapshot(name):
            response = await client.get(args.base_url + "/metrics")
            response.raise_for_status()
            (args.output / f"metrics_{name}.prom").write_text(response.text, encoding="utf-8")
            return response.text

        initial = await snapshot("initial")
        for key in ("vllm:prefix_cache_queries_total", "vllm:external_prefix_cache_queries_total"):
            if counter(initial, key) != 0:
                raise RuntimeError(f"Server is not verified cold: {key}")
        for name, prompt in (("prepare_a", a), ("pressure_b", b)):
            print(name, flush=True)
            result = await stream_request(client, long_args, prompt)
            save(args.output / f"{name}.json", result)
            check(result, args.long_output)
            await asyncio.sleep(args.settle_seconds)
            await snapshot(name)

        for i in range(args.baselines + 1):
            name = "short_warmup" if i == 0 else f"short_baseline_{i}"
            print(name, flush=True)
            baseline_stop, baseline_samples = asyncio.Event(), []
            baseline_sampler = asyncio.create_task(sample_scheduler(args.base_url, baseline_stop,
                                                                      args.sample_interval, baseline_samples))
            try:
                result = await stream_request(client, short_args, short)
            finally:
                baseline_stop.set()
                await baseline_sampler
                save(args.output / f"{name}_scheduler_samples.json", baseline_samples)
            save(args.output / f"{name}.json", result)
            check(result, args.short_output)

        before = await snapshot("before_overlap")
        if args.profile_container:
            await profiler(args.profile_container, "start", args.profile_session,
                           args.output / "nsys_start.txt")
        profiling_active = bool(args.profile_container)
        stop_sampling, samples = asyncio.Event(), []
        sampling_task = asyncio.create_task(sample_scheduler(args.base_url, stop_sampling, args.sample_interval, samples))
        try:
            ready = asyncio.Event()
            print("short_overlap", flush=True)
            short_task = asyncio.create_task(stream_request(client, short_args, short, first_token_event=ready))
            ready_task = asyncio.create_task(ready.wait())
            completed, _ = await asyncio.wait((short_task, ready_task), timeout=600,
                                              return_when=asyncio.FIRST_COMPLETED)
            if ready_task not in completed:
                ready_task.cancel()
                if short_task.done():
                    await short_task
                else:
                    short_task.cancel()
                raise RuntimeError("Short request ended or timed out before its first token")
            await asyncio.sleep(args.after_first_token)
            if short_task.done():
                raise RuntimeError("Short request completed before the reload was issued")
            print("reload_a", flush=True)
            long_task = asyncio.create_task(stream_request(client, long_args, a))
            results = await asyncio.gather(short_task, long_task, return_exceptions=True)
            for name, result in zip(("short_overlap", "reload_a"), results):
                if isinstance(result, BaseException):
                    save(args.output / f"{name}_error.json", {"error": f"{type(result).__name__}: {result}"})
                else:
                    save(args.output / f"{name}.json", result)
            if any(isinstance(result, BaseException) for result in results):
                raise RuntimeError("Concurrent request failed; see request error files")
            short_result, long_result = results
            check(short_result, args.short_output)
            check(long_result, args.long_output)
        finally:
            stop_sampling.set()
            await sampling_task
            save(args.output / "scheduler_samples.json", samples)
            if profiling_active:
                await profiler(args.profile_container, "stop", args.profile_session,
                               args.output / "nsys_stop.txt")
        await asyncio.sleep(args.settle_seconds)
        after = await snapshot("after_overlap")

    long_start = long_result["started_unix_seconds"]
    long_end = long_start + long_result["elapsed_seconds"]
    overlap_intervals = intervals_in_window(short_result, long_start, long_end)
    baselines = []
    baseline_sample_errors = 0
    for i in range(1, args.baselines + 1):
        item = json.loads((args.output / f"short_baseline_{i}.json").read_text())
        baselines.append(percentiles(item["token_inter_arrival_seconds"] or []))
        baseline_samples = json.loads((args.output / f"short_baseline_{i}_scheduler_samples.json").read_text())
        baseline_sample_errors += sum("error" in sample for sample in baseline_samples)
    summary = {"gpu_hit_token_delta_during_pair": delta(before, after, "vllm:prefix_cache_hits_total"),
               "external_hit_token_delta_during_pair": delta(before, after, "vllm:external_prefix_cache_hits_total"),
               "native_load_bytes_before": counter(before, "vllm:kv_offload_load_bytes_total"),
               "native_load_bytes_after": counter(after, "vllm:kv_offload_load_bytes_total"),
               "native_load_bytes_delta": delta(before, after, "vllm:kv_offload_load_bytes_total"),
               "short_baseline_intervals": baselines,
               "short_intervals_during_long_request": None if overlap_intervals is None else percentiles(overlap_intervals),
               "short_one_token_per_event": short_result["one_token_per_event"],
               "scheduler_samples": len(samples),
               "scheduler_sampling_errors": sum("error" in sample for sample in samples),
               "baseline_scheduler_sampling_errors": baseline_sample_errors,
               "profiled": bool(args.profile_container),
               "note": "The client request window is not the CUDA copy window; counters cover both requests. A trace and controls are required."}
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://localhost:18000")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--short-context", type=int, default=1024)
    p.add_argument("--short-output", type=int, default=1024)
    p.add_argument("--long-output", type=int, default=16)
    p.add_argument("--baselines", type=int, default=2)
    p.add_argument("--after-first-token", type=float, default=0.5)
    p.add_argument("--settle-seconds", type=float, default=10)
    p.add_argument("--sample-interval", type=float, default=0.25)
    p.add_argument("--profile-container", help="Container running nsys with deferred collection")
    p.add_argument("--profile-session", default="kv-overlap")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.short_context, args.short_output, args.long_output, args.baselines) < 1 or min(args.after_first_token, args.settle_seconds) < 0 or args.sample_interval <= 0:
        raise SystemExit("Counts must be positive; delays must be nonnegative")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
