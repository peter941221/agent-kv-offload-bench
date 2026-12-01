import asyncio
import json
from types import SimpleNamespace

import httpx

from agent_kv_bench.cli import stream_request, token_sequence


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
            'data: {"choices":[{"text":"hello","finish_reason":null}]}',
            'data: {"choices":[{"text":" world","finish_reason":"length"}]}',
            'data: {"choices":[],"usage":{"completion_tokens":2}}',
            'data: [DONE]', '',
        ])
        async def handler(request):
            assert json.loads(request.content)["prompt"] == [1, 2]
            return httpx.Response(200, text=body)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = SimpleNamespace(model="m", output_tokens=2, base_url="http://test")
            result = await stream_request(client, args, [1, 2])
        assert result["text"] == "hello world"
        assert len(result["chunk_arrival_seconds"]) == 2
        assert result["usage"]["completion_tokens"] == 2
        assert result["finish_reason"] == "length"
    asyncio.run(exercise())
