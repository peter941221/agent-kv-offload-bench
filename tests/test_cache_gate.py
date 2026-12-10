from agent_kv_bench.cache_gate import assess, delta


def metrics(gpu, external, load=None):
    text = (f'vllm:prefix_cache_hits_total{{engine="0"}} {gpu}\n'
            f'vllm:external_prefix_cache_hits_total{{engine="0"}} {external}\n')
    if load is not None:
        text += f'vllm:kv_offload_load_bytes_total{{engine="0"}} {load}\n'
    return text


def test_cache_gate_requires_cpu_hit_gpu_eviction_and_load():
    good = assess(metrics(0, 0), metrics(16, 512, 10000), 800, True)
    assert good["status"] == "passed"
    assert good["load_bytes_before"] is None
    assert good["load_bytes_delta"] is None
    assert assess(metrics(0, 0), metrics(16, 0, 10000), 800, True)["status"] == "not_verified"
    assert assess(metrics(0, 0), metrics(768, 512, 10000), 800, True)["status"] == "not_verified"
    assert assess(metrics(0, 0), metrics(16, 512), 800, True)["status"] == "not_verified"
    assert assess(metrics(0, 0), metrics(16, 512, 10000), 800, False)["status"] == "not_verified"


def test_cache_gate_rejects_reset_counters():
    result = assess(metrics(5, 8, 100), metrics(1, 7, 50), 800, True)
    assert result["status"] == "not_verified"
    assert result["external_hit_token_delta"] is None
    assert result["load_bytes_delta"] is None


def test_cache_gate_rejects_changed_counter_labels():
    before = 'vllm:prefix_cache_hits_total{engine="0"} 10\n'
    after = 'vllm:prefix_cache_hits_total{engine="1"} 20\n'
    assert delta(before, after, "vllm:prefix_cache_hits_total") is None


def test_lmcache_gate_never_passes_without_request_log_review():
    before, after = metrics(0, 0), metrics(16, 512)
    result = assess(before, after, 800, True, backend="lmcache")
    assert result["status"] == "needs_log_review"
    assert result["checks"]["request_specific_lmcache_retrieval_review"] is None
    assert assess(before, after, 800, False, backend="lmcache")["status"] == "not_verified"


def test_mp_gate_requires_load_evidence_without_inventing_delta():
    before, after = metrics(0, 0), metrics(16, 512)
    metric = 'lmcache_mp_num_chunks_loaded_total{worker_id="1"}'
    first = assess(before, after, 800, True, "lmcache-mp", "", f"{metric} 109")
    assert first["status"] == "passed"
    assert first["mp_chunks_after"] == 109
    assert first["mp_chunks_delta"] is None

    measured = assess(before, after, 800, True, "lmcache-mp", f"{metric} 2", f"{metric} 109")
    assert measured["mp_chunks_delta"] == 107
    for previous, current in ((8, 8), (9, 8)):
        result = assess(before, after, 800, True, "lmcache-mp", f"{metric} {previous}", f"{metric} {current}")
        assert result["status"] == "not_verified"
    assert assess(before, after, 800, True, "lmcache-mp")["status"] == "not_verified"
