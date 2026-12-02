# 32K multi-agent Native exploration on WSL 2

These are single-run feasibility explorations, not validated performance comparisons. They use synthetic token sequences, a Windows desktop GPU through WSL 2, a Native path previously reporting `PIN_MEMORY=False`, and no independent kernel warmup before the measured workload. Default-mode cold versus cached output consistency is unresolved. The 1-second monitor samples running and waiting requests; it does not identify which requests are decoding or prove that no short events occurred between samples.

The server used the pinned vLLM 0.33.0 image and Qwen3-8B revision in [cache-gate.md](cache-gate.md), BF16, eager execution, `--max-model-len 36864`, a 5.25 GiB GPU KV pool, a 12 GiB configured Native CPU pool, `--max-num-seqs 4`, and 4,096 maximum batched tokens. Each closed-loop agent started with 2,000 shared and 30,000 distinct synthetic tokens and ran six turns with 256 output tokens, 512 appended tool tokens, one-second tool wait and 0.25-second stagger. GPU cache capacity and model-length details are in [consistency-capacity.md](consistency-capacity.md).

## Four closed-loop clients

On 2026-12-02, 24/24 requests completed with 256 server-confirmed output tokens each. The measured first-request-start to last-request-end window was about 536 seconds. This includes queueing and first-request effects; it is not a steady-state measurement. Over 536 approximately one-second scheduler samples in that window, the observed maximum was one running request. Waiting-request samples were 0: 25, 1: 23, 2: 106, and 3: 382. These samples are not time-weighted and do not prove the absence of unsampled concurrency or identify Decode specifically.

The vLLM external prefix-query counter increased from 0 to 768,080 tokens, while the external-hit counter remained 0. The GPU prefix-hit counter increased by 46,000 tokens and preemptions remained 0. The Native load-byte series was absent; absent is unknown, not zero. The store-byte series appeared after the run, so its baseline and delta are also unknown. The post-run snapshot followed the requests without a demonstrated asynchronous-quiescence check. Thus this run supports reporting the observed external miss and queueing regime, but cannot be used as a validated CPU-reload/Decode contention experiment or establish why no external hits occurred.

The completed run was exported as a fixed input trace, suitable for future paired-input exploration but still subject to the unresolved quality issue and different closed-loop arrival times. Raw local files: `results/native-n4-32k-explore-01/`, `results/native-n4-monitor-01/`, `results/native-n4-dmon-01.txt`, and `results/native-n4-32k-explore-trace-01.json`. These are not committed to Git.

### Four-client CPU capacity intervention

A later fresh Native server used the same model, GPU KV allocation and server flags but increased the configured CPU pool from 12 to 16 GiB. It replayed the 24 fixed inputs exported from the preceding 12 GiB run, with the same closed-loop wait and stagger settings. All 24 requests completed; all 24 prompt hashes matched the reference. Actual generated token sequences matched the reference in 19 of 24 requests, leaving five different. The model's default-mode output consistency and quality remain unresolved.

With 16 GiB, the external query counter again increased by 768,080 tokens, but external hits increased by 406,720 rather than zero. GPU prefix hits were 46,000 in both runs. A Native load-byte series appeared after the 16 GiB run with 59,973,304,320 bytes; the initial series was absent, so its baseline and delta are unknown. Preemptions remained zero. The 16 GiB first-start to last-end client window was approximately 350 seconds, versus 536 seconds in the one 12 GiB reference run. These are one run per condition with no independent kernel warmup or randomized ordering; the exact same input tokens do not make closed-loop arrival times or generated outputs identical, and no quality-equivalence or stable performance estimate follows.

Across 350 approximately one-second 16 GiB scheduler samples in the measured window, the observed maximum running count was one (338 samples at one and 12 at zero); waiting counts were 0: 19, 1: 16, 2: 110, 3: 205. Sampling cannot exclude short unsampled overlap or identify Decode specifically. The measured condition demonstrates that raising this configured pool was associated with external hits on the same input trace, but does not independently prove an eviction mechanism or show H2D/Decode contention.

The 16 GiB pool used approximately 16 GiB of an 18 GiB container `/dev/shm`, leaving approximately 1.7 GiB; WSL reported approximately 14 GiB available system memory during the run. These resource constraints and the unpinned Native path limit transferability. Raw local files: `results/native-n4-16g-replay-01/`, `results/native-n4-16g-monitor-01/`, and `results/native-n4-16g-dmon-01.txt`.

## Three closed-loop clients

On a separately restarted server with the same settings, 18/18 requests completed with 256 output tokens each. The first-start to last-end client window was approximately 243 seconds. All 243 scheduler samples in that window were available: the observed running-request maximum was one (234 samples at one, nine at zero); waiting-request counts were 0: 14, 1: 79, 2: 150. These are discrete samples, not a direct measure of simultaneous Decode.

The external-prefix query counter increased from 0 to 576,560 tokens and the external-hit counter from 0 to 347,040. The Native load-byte series first appeared at 51,173,130,240 bytes after the run; because it was absent before, its baseline and delta are unknown. GPU prefix hits increased by 34,000 tokens and the preemption counter remained at zero. The snapshot was not proven quiescent. This one run supports that substantial external hits and a nonzero Native load counter were observed at N=3, whereas the N=4 run above observed zero external hits. It does not by itself establish a general concurrency cliff, explain the difference, prove simultaneous Decode and H2D, or supply a quality-validated performance ranking. Raw local files: `results/native-n3-32k-explore-01/`, `results/native-n3-monitor-01/`, and `results/native-n3-dmon-01.txt`.

After starting the matching server and confirming it is cold, the client and separate-process sampler can be invoked as follows (choose new paths for every run):

```bash
PYTHONPATH=src python benchmarks/monitor_server.py --base-url http://127.0.0.1:18000 \
  --output results/my-monitor/samples.jsonl --stop-file results/my-monitor/stop &
MONITOR_PID=$!
agent-kv-bench --base-url http://127.0.0.1:18000 --model Qwen/Qwen3-8B \
  --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --concurrency 4 --turns 6 --shared-tokens 2000 --context-tokens 30000 \
  --tool-tokens 512 --output-tokens 256 --tool-wait 1 --stagger 0.25 --seed 42 \
  --output results/my-n4
touch results/my-monitor/stop
wait "$MONITOR_PID"
PYTHONPATH=src python benchmarks/monitor_report.py results/my-n4 results/my-monitor/samples.jsonl \
  --output results/my-monitor/report.json
```

Save the server's complete startup flags and logs, hardware state and resource limits separately. Start a new server and repeat per condition; the example is not an automated orchestrator. If the sampler reports errors or missing series, preserve and report them rather than interpreting them as zero.
