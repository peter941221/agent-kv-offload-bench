"""Estimate raw-token context and optimistic active KV demand for a closed loop."""

import argparse
import json


def plan(shared_tokens, context_tokens, tool_tokens, output_tokens, turns,
         simultaneous_active, max_model_len, gpu_capacity_tokens):
    if min(shared_tokens, context_tokens, tool_tokens) < 0 or min(output_tokens, turns, simultaneous_active) < 1:
        raise ValueError("Token counts must be nonnegative; output, turns and active requests must be positive")
    if max_model_len is not None and max_model_len < 1:
        raise ValueError("max-model-len must be positive")
    if gpu_capacity_tokens is not None and gpu_capacity_tokens < 1:
        raise ValueError("gpu-capacity-tokens must be positive")
    initial = shared_tokens + context_tokens
    per_turn = []
    for turn in range(1, turns + 1):
        prompt = initial + (turn - 1) * (output_tokens + tool_tokens)
        per_turn.append({"turn": turn, "prompt_tokens": prompt, "requested_total_tokens": prompt + output_tokens})
    peak = per_turn[-1]["requested_total_tokens"]
    # Optimistic lower bound: all requests share the entire initial system
    # prefix, with no block rounding, reservations or additional sharing.
    peak_prompt = per_turn[-1]["prompt_tokens"]
    active_floor = shared_tokens + simultaneous_active * (peak_prompt - shared_tokens)
    return {"turns": per_turn, "initial_prompt_tokens": initial,
            "peak_tokens_per_request": peak, "max_model_len": max_model_len,
            "fits_model_limit": None if max_model_len is None else peak <= max_model_len,
            "simultaneous_active": simultaneous_active,
            "optimistic_active_kv_tokens_at_last_prompt": active_floor, "gpu_capacity_tokens": gpu_capacity_tokens,
            "active_floor_fits_gpu": None if gpu_capacity_tokens is None else active_floor <= gpu_capacity_tokens,
            "model_limit_exceeds_observed_gpu_capacity": (
                None if max_model_len is None or gpu_capacity_tokens is None else max_model_len > gpu_capacity_tokens),
            "notes": ["Assumes fixed output lengths, identical shared prefix and otherwise distinct histories.",
                      "Active KV demand is an optimistic arithmetic lower bound; block rounding, reservations, backend and schedule can increase it.",
                      "GPU token capacity must be measured for the exact server configuration; a previous value is not a startup guarantee."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared-tokens", type=int, default=2000)
    p.add_argument("--context-tokens", type=int, default=30000)
    p.add_argument("--tool-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--simultaneous-active", type=int, default=2)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--gpu-capacity-tokens", type=int)
    args = p.parse_args()
    try:
        result = plan(**vars(args))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2))
    if result["fits_model_limit"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
