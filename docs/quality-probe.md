# Exploratory long-context answer probe

This is a small, self-authored fictional QA probe, not an accuracy benchmark or a quality acceptance criterion. The four prompts have distinct first tokens and exactly 32,000 tokens each. Each places one simple fact near the middle of repetitive natural-language filler and asks a question at the end. The program saves the actual token IDs, raw outputs, usage, request IDs and metrics. `response_contains_expected` only checks for a matching substring; it cannot detect contradictions, assess reasoning or establish correctness.

On an idle server with sufficient context and KV capacity, for example:

```bash
PYTHONPATH=src python benchmarks/quality_probe.py \
  --base-url http://localhost:18000 --model Qwen/Qwen3-8B \
  --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --context-tokens 32000 --output-tokens 32 --settle-seconds 10 \
  --pressure-revisit --output results/quality-probe
```

For every case it sends the same prompt twice, saving counters for each request. With `--pressure-revisit`, it then sends a pressure prompt that differs at the first token from the final case and re-sends the original prompt. A pressure attempt does not guarantee eviction or external retrieval: verify actual GPU and external counter deltas and correlate the return request with the backend's logs. The fixed delay does not prove stores have settled. A server used by other clients invalidates this attribution. The output directory must be new.

## WSL 2 exploratory run, 2026-12-02

After the separate LMCache A→B→A gate, the same WSL 2 server ran the four QA cases sequentially. The server used vLLM 0.33.0, the pinned image and model revision in [cache-gate.md](cache-gate.md), a 5 GiB GPU KV pool and a configured 12 GiB LMCache CPU pool. All four cold requests had zero GPU and external prefix-hit deltas. Each immediate hot request had 31,984 GPU hits and 15 external hit tokens. A later log audit confirmed that each hot request also reported an LMCache retrieval of 256 tokens: they were predominantly GPU-hit controls, not pure GPU-only cache-hit controls. All eight answers contained the expected answer string, while all four cold/hot output-token sequences differed. Each response hit the 32-token output limit; many continued with explanatory text despite the instruction to answer briefly. Substring presence is weaker than a graded task score.

For the final case, a separate pressure request changed the first token, then the original prompt was sent again after the pressure request. The return had 4,352 GPU prefix hits and 27,647 external hits. LMCache's log for `cmpl-887f0cebb5c6d5eb` reported retrieving 27,648 tokens. The response contained the expected code `4821`, as did the earlier cold and GPU-hot responses, but the return's full token sequence differed from the cold sequence. The log's retrieved count is backend evidence, not a measured physical DMA byte count. This is one task, one revisit and a substring check; it cannot establish that LMCache preserves quality for real workloads or that the output differences are harmless.

The original four-case script and the pressure control were run sequentially as two commands; the checked-in `--pressure-revisit` option combines those steps for future runs. Full local records, including the separate pressure script and logs, are under `results/quality-lmcache-32k-01/`. The results directory is not tracked by Git. Before performance comparisons, use broader licensed task data, predeclare scoring and tolerances, repeat independently, and resolve or explicitly bound the consistency issue.
