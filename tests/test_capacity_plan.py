import pytest

from benchmarks.capacity_plan import plan


def test_six_turn_budget_and_optimistic_gpu_residency():
    result = plan(shared_tokens=2000, context_tokens=30000, tool_tokens=512,
                  output_tokens=256, turns=6, simultaneous_active=2,
                  max_model_len=36864, gpu_capacity_tokens=36400)
    assert result["initial_prompt_tokens"] == 32000
    assert result["turns"][-1]["prompt_tokens"] == 35840
    assert result["peak_tokens_per_request"] == 36096
    assert result["fits_model_limit"] is True
    assert result["optimistic_active_kv_tokens_at_last_prompt"] == 69680
    assert result["active_floor_fits_gpu"] is False
    assert result["model_limit_exceeds_observed_gpu_capacity"] is True


def test_model_limit_failure_and_invalid_counts():
    result = plan(2000, 30000, 512, 256, 6, 1, 32768, None)
    assert result["fits_model_limit"] is False
    assert result["active_floor_fits_gpu"] is None
    with pytest.raises(ValueError):
        plan(1, 1, 1, 0, 1, 1, None, None)
