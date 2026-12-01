import pytest

from agent_kv_bench.report import counter_changes, percentiles, summarize


def test_percentiles_include_sample_count_and_interpolate():
    assert percentiles([]) == {"count": 0, "p50": None, "p95": None, "p99": None}
    values = percentiles([4, 1, 2, 3])
    assert values["count"] == 4
    assert values["p50"] == 2.5
    assert values["p95"] == pytest.approx(3.85)


def test_summary_excludes_errors_and_grouped_token_intervals():
    config = {"concurrency": 2, "turns": 2, "started_unix_seconds": 10}
    summary = {"finished_unix_seconds": 20}
    records = [
        {"ttft_seconds": 1, "one_token_per_event": True, "token_inter_arrival_seconds": [0.1, 0.2], "usage": {"completion_tokens": 3}},
        {"ttft_seconds": 2, "one_token_per_event": False, "token_inter_arrival_seconds": None, "usage": {"completion_tokens": 2}},
        {"error": "failure"},
    ]
    result = summarize(config, summary, records)
    assert result["requests_succeeded"] == 2
    assert result["requests_failed"] == 1
    assert result["requests_skipped_after_error"] == 1
    assert result["requests_without_single_token_events"] == 1
    assert result["token_inter_arrival_seconds"]["count"] == 2
    assert result["output_tokens_per_run_second"] == 0.5


def test_counter_deltas_handle_missing_and_reset_series():
    before = 'vllm:prefix_cache_hits_total{engine="0"} 3\nvllm:num_preemptions_total{engine="0"} 5\n'
    after = ('vllm:prefix_cache_hits_total{engine="0"} 7\n'
             'vllm:num_preemptions_total{engine="0"} 1\n'
             'vllm:kv_offload_load_bytes_total{engine="0"} 100\n')
    result = counter_changes(before, after)
    assert result['vllm:prefix_cache_hits_total{engine="0"}']["delta"] == 4
    assert result['vllm:num_preemptions_total{engine="0"}']["delta"] is None
    assert result['vllm:kv_offload_load_bytes_total{engine="0"}'] == {"before": None, "after": 100, "delta": None}
