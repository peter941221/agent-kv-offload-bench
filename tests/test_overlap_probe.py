import asyncio
import sqlite3
from types import SimpleNamespace

import httpx

from agent_kv_bench.cli import stream_request
from benchmarks.overlap_probe import intervals_in_window, sample_scheduler
from benchmarks.nsys_overlap_report import analyze


def test_window_does_not_invent_grouped_token_intervals():
    record = {"started_unix_seconds": 100.0, "one_token_per_event": True,
              "token_events": [{"arrival_seconds": x} for x in (1.0, 2.0, 3.0, 4.0)]}
    assert intervals_in_window(record, 101.5, 103.5) == [1.0]
    record["one_token_per_event"] = False
    assert intervals_in_window(record, 100, 105) is None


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
