import asyncio
import sqlite3
from types import SimpleNamespace

import httpx
import pytest

from agent_kv_bench.cli import stream_request
from benchmarks.overlap_probe import intervals_in_window, prepare_long_request, run, sample_scheduler, summarize_intervals
from benchmarks.nsys_overlap_report import analyze
from benchmarks.nsys_kernel_window import analyze as analyze_kernel_window
from benchmarks.monitor_server import select_metrics
from benchmarks.monitor_report import summarize as summarize_monitor


def test_window_does_not_invent_grouped_token_intervals():
    record = {"started_unix_seconds": 100.0, "one_token_per_event": True,
              "token_events": [{"arrival_seconds": x} for x in (1.0, 2.0, 3.0, 4.0)]}
    assert intervals_in_window(record, 101.5, 103.5) == [1.0]
    record["one_token_per_event"] = False
    assert intervals_in_window(record, 100, 105) is None
    assert summarize_intervals(None) is None
    assert summarize_intervals([0.01, 0.2])["p99_sample_warning"] is True
    assert summarize_intervals([0.01, 0.2])["max"] == 0.2


def test_recompute_mode_sends_native_per_request_load_limit():
    import json
    args = SimpleNamespace(model="m", output_tokens=16)
    baseline = json.loads(prepare_long_request(args, [1, 2], "reload"))
    recompute = json.loads(prepare_long_request(args, [1, 2], "recompute"))
    assert "kv_transfer_params" not in baseline
    assert recompute.pop("kv_transfer_params") == {"max_load_tokens": 0}
    assert recompute == baseline


def test_third_pressure_prompt_must_have_a_distinct_prefix(tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text('{"A": [1, 4], "B": [2, 5], "C": [1, 6]}')
    args = SimpleNamespace(prompts=prompts, short_context=2, output=tmp_path / "run")
    with pytest.raises(ValueError, match="distinct first tokens"):
        asyncio.run(run(args))
    assert not args.output.exists()


def test_first_token_signal_precedes_stream_completion():
    async def exercise():
        release, ready = asyncio.Event(), asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"token_ids":[3],"text":"a"}]}\n\n'
                await release.wait()
                yield (b'data: {"choices":[{"token_ids":[4],"text":"b","finish_reason":"length"}]}\n\n'
                       b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                       b'data: [DONE]\n\n')

        async def handler(request):
            return httpx.Response(200, stream=Stream())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = SimpleNamespace(base_url="http://test", model="m", output_tokens=2)
            task = asyncio.create_task(stream_request(client, args, [1], first_token_event=ready))
            await asyncio.wait_for(ready.wait(), timeout=1)
            assert not task.done()
            release.set()
            assert (await task)["output_token_ids"] == [3, 4]
    asyncio.run(exercise())


def test_nsys_report_counts_only_intersecting_same_context_kernels():
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
        database.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (1000)")
        database.execute("CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER, label TEXT)")
        database.executemany("INSERT INTO ENUM_CUDA_MEM_KIND VALUES (?, ?)", [(0, "Pageable"), (2, "Device")])
        database.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, globalPid INTEGER, copyKind INTEGER, srcKind INTEGER, dstKind INTEGER)")
        database.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, globalPid INTEGER)")
        database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (100, 200, 1000, 0, 1, 3, 9, 1, 0, 2)")
        database.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)",
                             [(120, 130, 0, 1, 7, 9), (200, 220, 0, 1, 7, 9),
                              (120, 130, 0, 2, 7, 9), (120, 130, 0, 1, 7, 10)])
        copy = analyze(database, 100, 1)["copies"][0]
        assert copy["overlapping_captured_kernel_count"] == 1
        assert copy["sum_kernel_intersection_ms"] == 0.00001
        assert copy["start_utc_epoch_ns"] == 1100
        assert copy["source_memory_kind"] == "Pageable"


def test_scheduler_sampler_retains_selected_metrics(monkeypatch):
    async def exercise():
        stop, samples = asyncio.Event(), []

        async def handler(request):
            stop.set()
            return httpx.Response(200, text='vllm:num_requests_running{engine="0"} 1\n'
                                            'vllm:unrelated{engine="0"} 99\n')

        client_type = httpx.AsyncClient
        monkeypatch.setattr("benchmarks.overlap_probe.httpx.AsyncClient",
                            lambda **kwargs: client_type(transport=httpx.MockTransport(handler)))
        await sample_scheduler("http://test", stop, 0.01, samples)
        assert len(samples) == 1
        assert samples[0]["samples"] == ['vllm:num_requests_running{engine="0"} 1']

    asyncio.run(exercise())


def test_nvtx_kernel_window_uses_longest_range_and_same_context():
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
        database.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (1000)")
        database.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        database.executemany("INSERT INTO StringIds VALUES (?,?)", [(1, "load_kernel"), (2, "decode")])
        database.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER)")
        database.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)",
                             [(0, 50, "retrieve", None), (100, 200, "retrieve", None)])
        database.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, streamId INTEGER, shortName INTEGER)")
        database.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
                             [(110, 120, 0, 1, 9, 3, 1), (130, 140, 0, 1, 9, 3, 1),
                              (115, 118, 0, 1, 9, 7, 2), (115, 118, 0, 2, 9, 7, 2)])
        report = analyze_kernel_window(database, "retrieve", "load")
        assert report["selected_kernel_count"] == 2
        assert report["other_captured_kernels_intersecting_selected_span"] == 1
        assert report["kernel_start_utc_epoch_ns"] == 1110


def test_monitor_keeps_actual_scheduler_and_cache_series():
    text = ('# HELP vllm:num_requests_running gauge\n'
            'vllm:num_requests_running{engine="0"} 1\n'
            'vllm:num_requests_waiting{engine="0"} 3\n'
            'vllm:external_prefix_cache_hits_total{engine="0"} 512\n'
            'vllm:unrelated{engine="0"} 42\n')
    assert select_metrics(text) == text.splitlines()[1:4]


def test_monitor_report_limits_observations_to_request_window_and_keeps_missing():
    records = [{"started_unix_seconds": 10, "elapsed_seconds": 2}]
    samples = [{"started_unix_seconds": 9, "samples": ['vllm:num_requests_running{engine="0"} 4']},
               {"started_unix_seconds": 10, "samples": ['vllm:num_requests_running{engine="0"} 1',
                                                            'vllm:num_requests_waiting{engine="0"} 3']},
               {"started_unix_seconds": 11, "error": "unavailable"}]
    report = summarize_monitor(samples, records)
    assert report["samples_in_window"] == 2
    assert report["running"]["max"] == 1
    assert report["waiting"]["max"] == 3
    assert report["running"]["missing"] == 1
