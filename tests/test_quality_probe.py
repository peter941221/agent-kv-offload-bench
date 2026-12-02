import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx

from benchmarks.quality_probe import CASES, make_prompts, run


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def test_quality_prompts_retain_question_and_fact_at_fixed_length():
    prompts = make_prompts(FakeTokenizer(), 1024)
    assert len(prompts) == len(CASES)
    assert len({case["prompt_token_ids"][0] for case in prompts}) == len(CASES)
    for prompt, (_, fact, question, answer) in zip(prompts, CASES):
        text = bytes(prompt["prompt_token_ids"]).decode()
        assert len(prompt["prompt_token_ids"]) == 1024
        assert fact in text and question in text
        assert prompt["answer"] == answer


def test_pressure_revisit_preserves_original_input(monkeypatch):
    sent = []

    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text='vllm:prefix_cache_hits_total{engine="0"} 0\n'
                                            'vllm:external_prefix_cache_hits_total{engine="0"} 0\n')
        sent.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, json={"id": "req", "choices": [{"text": "June", "token_ids": [1],
                                                                      "finish_reason": "stop"}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr("benchmarks.quality_probe.httpx.AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)))
    prompts = make_prompts(FakeTokenizer(), 1024)[:2]
    with tempfile.TemporaryDirectory() as directory:
        args = SimpleNamespace(output=Path(directory) / "run", model="m", base_url="http://test",
                               output_tokens=1, settle_seconds=0, pressure_revisit=True)
        asyncio.run(run(args, prompts))
        observations = json.loads((args.output / "observations.json").read_text())
        assert len(observations) == 6
        assert sent[4][0] == prompts[0]["prompt_token_ids"][0]
        assert sent[4][1:] == prompts[1]["prompt_token_ids"][1:]
        assert sent[5] == sent[2] == sent[3] == prompts[1]["prompt_token_ids"]
        assert observations[-1]["phase"] == "return"
