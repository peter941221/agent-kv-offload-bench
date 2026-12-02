import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent_kv_bench.cli import run
from agent_kv_bench.trace import export_trace, load_trace


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


@pytest.fixture
def local_tmp():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def test_fixed_trace_replays_identical_inputs_despite_different_outputs(monkeypatch, local_tmp):
    prompts = []
    answer = 7

    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text="metrics")
        prompts.append(json.loads(request.content)["prompt"])
        event = {"choices": [{"text": "x", "token_ids": [answer], "finish_reason": "length"}]}
        body = '\n'.join(["data: " + json.dumps(event),
                          'data: {"choices":[],"usage":{"completion_tokens":1}}', 'data: [DONE]', ''])
        return httpx.Response(200, text=body)

    real_client = httpx.AsyncClient
    monkeypatch.setattr("agent_kv_bench.cli.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    common = dict(seed=1, shared_tokens=2, context_tokens=5, tool_tokens=2, tool_wait=0,
                  stagger=0, turns=2, concurrency=2, base_url="http://test", model="m",
                  tokenizer_revision="pinned", output_tokens=1)
    reference = SimpleNamespace(**common, output=local_tmp / "reference", trace=None)
    assert asyncio.run(run(reference, FakeTokenizer())) == 0
    original = sorted(prompts)
    prompts.clear()

    trace = export_trace(reference.output, FakeTokenizer())
    source = reference.output / "requests.jsonl"
    original_records = source.read_text()
    damaged = [json.loads(line) for line in original_records.splitlines()]
    damaged[0]["prompt_sha256"] = "bad"
    source.write_text("\n".join(json.dumps(r) for r in damaged))
    with pytest.raises(ValueError, match="could not be reconstructed"):
        export_trace(reference.output, FakeTokenizer())
    source.write_text(original_records)
    trace_path = local_tmp / "trace.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    answer = 42
    replay = SimpleNamespace(**common, output=local_tmp / "replay", trace=trace_path)
    assert asyncio.run(run(replay, None)) == 0
    assert sorted(prompts) == original
    records = [json.loads(line) for line in (replay.output / "requests.jsonl").read_text().splitlines()]
    assert all(r["output_token_ids"] == [42] and r["reference_output_token_ids"] == [7] for r in records)
    config = json.loads((replay.output / "config.json").read_text())
    assert config["trace_sha256"] == hashlib.sha256(trace_path.read_bytes()).hexdigest()
    assert (replay.output / "trace.json").read_bytes() == trace_path.read_bytes()
    with pytest.raises(ValueError, match="replay run"):
        export_trace(replay.output, FakeTokenizer())


def test_trace_rejects_missing_or_mismatched_requests(local_tmp):
    args = SimpleNamespace(model="m", tokenizer_revision="rev", concurrency=1, turns=1, output_tokens=1)
    trace = {"schema_version": 1, "model": "m", "tokenizer_revision": "rev", "concurrency": 1,
             "turns": 1, "output_tokens": 1, "requests": [{"agent": 0, "turn": 0,
             "prompt_token_ids": [1, 2], "reference_output_token_ids": [3]}]}
    path = local_tmp / "trace.json"
    path.write_text(json.dumps(trace))
    assert load_trace(path, args)[0][0, 0]["prompt_token_ids"] == [1, 2]
    trace["requests"].append(trace["requests"][0])
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Duplicate"):
        load_trace(path, args)
    trace["requests"] = []
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="exactly one"):
        load_trace(path, args)
    trace["model"] = "wrong"
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="model"):
        load_trace(path, args)
