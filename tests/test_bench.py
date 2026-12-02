import asyncio
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from agent_kv_bench.cli import metrics, run, stream_request, token_sequence


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def test_unique_deterministic_contexts():
    tokenizer = FakeTokenizer()
    a = token_sequence(tokenizer, 1000, "agent:0")
    b = token_sequence(tokenizer, 1000, "agent:1")
    assert len(a) == 1000
    assert a == token_sequence(tokenizer, 1000, "agent:0")
    assert a != b


def test_stream_timing_and_usage():
    async def exercise():
        body = '\n'.join([
            'data: {"id":"request-1","choices":[{"text":"hello","token_ids":[12],"finish_reason":null}]}',
            'data: {"id":"request-1","choices":[{"text":" world","token_ids":[34],"finish_reason":"length"}]}',
            'data: {"choices":[],"usage":{"completion_tokens":2}}',
            'data: [DONE]', '',
        ])
        async def handler(request):
            payload = json.loads(request.content)
            assert payload["prompt"] == [1, 2]
            assert payload["return_token_ids"] is True
            return httpx.Response(200, text=body)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = SimpleNamespace(model="m", output_tokens=2, base_url="http://test")
            result = await stream_request(client, args, [1, 2])
        assert result["text"] == "hello world"
        assert len(result["chunk_arrival_seconds"]) == 2
        assert result["usage"]["completion_tokens"] == 2
        assert result["finish_reason"] == "length"
        assert result["output_token_ids"] == [12, 34]
        assert result["request_id"] == "request-1"
        assert result["one_token_per_event"] is True
        assert len(result["token_inter_arrival_seconds"]) == 1
    asyncio.run(exercise())


def test_grouped_tokens_do_not_invent_token_intervals():
    async def exercise():
        body = '\n'.join([
            'data: {"choices":[{"text":"","token_ids":[1,2],"finish_reason":"length"}]}',
            'data: {"choices":[],"usage":{"completion_tokens":2}}',
            'data: [DONE]', '',
        ])
        async def handler(request):
            return httpx.Response(200, text=body)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = SimpleNamespace(model="m", output_tokens=2, base_url="http://test")
            result = await stream_request(client, args, [1, 2])
        assert result["output_token_ids"] == [1, 2]
        assert result["one_token_per_event"] is False
        assert result["token_inter_arrival_seconds"] is None
        assert result["first_text_seconds"] is None
    asyncio.run(exercise())


@pytest.mark.parametrize("ids, reported", [([], 1), ([7], 2)])
def test_rejects_missing_or_incomplete_token_ids(ids, reported):
    async def exercise():
        events = [
            {"choices": [{"text": "x", "token_ids": ids, "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": reported}},
        ]
        body = '\n'.join([*("data: " + json.dumps(event) for event in events), 'data: [DONE]', ''])
        async def handler(request):
            return httpx.Response(200, text=body)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = SimpleNamespace(model="m", output_tokens=2, base_url="http://test")
            with pytest.raises(RuntimeError):
                await stream_request(client, args, [1])
    asyncio.run(exercise())


def test_metrics_records_exception_type_when_message_is_empty():
    async def exercise():
        async def handler(request):
            raise httpx.ReadError("")
        path = Mock()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            error = await metrics(client, "http://test", path)
        assert error == "ReadError: "
        path.write_text.assert_not_called()

    asyncio.run(exercise())


def test_completed_request_is_saved_before_later_client_failure(monkeypatch):
    calls = 0
    async def handler(request):
        nonlocal calls
        if request.url.path == "/metrics":
            return httpx.Response(200, text="metrics")
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError()
        return httpx.Response(200, text='data: {"choices":[{"text":"x","token_ids":[7],"finish_reason":"length"}]}\n'
                                      'data: {"choices":[],"usage":{"completion_tokens":1}}\n'
                                      'data: [DONE]\n')

    real_client = httpx.AsyncClient
    monkeypatch.setattr("agent_kv_bench.cli.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "run"
        args = SimpleNamespace(output=output, seed=1, shared_tokens=0, context_tokens=0,
                               tool_tokens=1, tool_wait=0, stagger=0, turns=2,
                               concurrency=1, base_url="http://test", model="m", output_tokens=1)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run(args, FakeTokenizer()))
        records = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
        assert len(records) == 1
        assert records[0]["output_token_ids"] == [7]
        assert "error" not in records[0]
        assert not (output / "summary.json").exists()


def test_workload_tokenization_is_outside_event_loop_and_prepared_before_requests(monkeypatch):
    event_thread = threading.get_ident()
    requested = False

    class ObservedTokenizer(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            assert threading.get_ident() != event_thread
            assert not requested
            return super().encode(text, add_special_tokens)

    async def handler(request):
        nonlocal requested
        if request.url.path == "/metrics":
            return httpx.Response(200, text="metrics")
        requested = True
        return httpx.Response(200, text='data: {"choices":[{"text":"x","token_ids":[7],"finish_reason":"length"}]}\n'
                                      'data: {"choices":[],"usage":{"completion_tokens":1}}\n'
                                      'data: [DONE]\n')

    real_client = httpx.AsyncClient
    monkeypatch.setattr("agent_kv_bench.cli.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "run"
        args = SimpleNamespace(output=output, seed=1, shared_tokens=1, context_tokens=2,
                               tool_tokens=1, tool_wait=0, stagger=0, turns=2,
                               concurrency=2, base_url="http://test", model="m", output_tokens=1)
        assert asyncio.run(run(args, ObservedTokenizer())) == 0
        records = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
        assert len(records) == 4
        assert all("error" not in record for record in records)


@pytest.mark.parametrize("fail_metrics, output_tokens", [(True, 1), (False, 2)])
def test_run_fails_closed_for_missing_metrics_or_wrong_output_length(monkeypatch, fail_metrics, output_tokens):
    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(503 if fail_metrics else 200, text="metrics")
        return httpx.Response(200, text='data: {"choices":[{"text":"x","token_ids":[7],"finish_reason":"length"}]}\n'
                                      'data: {"choices":[],"usage":{"completion_tokens":1}}\n'
                                      'data: [DONE]\n')
    real_client = httpx.AsyncClient
    monkeypatch.setattr("agent_kv_bench.cli.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "run"
        args = SimpleNamespace(output=output, seed=1, shared_tokens=1, context_tokens=2,
                               tool_tokens=1, tool_wait=0, stagger=0, turns=1,
                               concurrency=1, base_url="http://test", model="m", output_tokens=output_tokens)
        assert asyncio.run(run(args, FakeTokenizer())) == 1
        summary = json.loads((output / "summary.json").read_text())
        if fail_metrics:
            assert summary["metrics_before_error"] and summary["metrics_after_error"]
        else:
            assert summary["errors"] == 1
