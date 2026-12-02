import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx

from benchmarks.prefix_consistency import run


def test_consistency_probe_retains_mismatch_and_verified_cache_hits(monkeypatch):
    query_total = hit_total = request_count = 0
    prompt_a, prompt_b = [1] * 800, [2] * 800

    async def handler(request):
        nonlocal query_total, hit_total, request_count
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f'vllm:prefix_cache_hits_total{{engine="0"}} {hit_total}\n'
                                            f'vllm:prefix_cache_queries_total{{engine="0"}} {query_total}\n')
        body = json.loads(request.content)
        query_total += len(body["prompt"])
        request_count += 1
        if request_count > 2:
            hit_total += 784
        ids = [3, 4] if request_count <= 2 else [3, 5]
        return httpx.Response(200, json={"id": f"req-{request_count}", "usage": {"completion_tokens": 2},
                                        "choices": [{"token_ids": ids, "finish_reason": "length",
                                                     "logprobs": {"tokens": ["a", "b"]}}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr("benchmarks.prefix_consistency.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prompt_path = root / "prompts.json"
        prompt_path.write_text(json.dumps({"A": prompt_a, "B": prompt_b}))
        args = SimpleNamespace(prompts=prompt_path, warmup_tokens=16, output=root / "run",
                               base_url="http://test", model="m", output_tokens=2,
                               logprobs=5, repeats=2, settle_seconds=0, expect_cache="enabled")
        assert asyncio.run(run(args)) == 0
        summary = json.loads((args.output / "summary.json").read_text())
        assert summary["cache_condition_verified"] is True
        assert all(x["first_differing_token_index"] == 1 for x in summary["cold_repeat_comparisons"])
        assert all(x["returned_logprobs_identical_if_same_tokens"] is None
                   for x in summary["cold_repeat_comparisons"])
        assert (args.output / "a_repeat_1.json").exists()
