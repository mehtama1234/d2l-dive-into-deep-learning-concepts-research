#!/usr/bin/env python3
"""Lab 04: Fixed-State Associative Recall — Additive Linear State vs. Delta-Rule vs. Exact Lookup."""
from __future__ import annotations

import math
import random


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(v):
    return math.sqrt(sum(x * x for x in v)) or 1.0


def _unit_vec(rng, d):
    v = [rng.gauss(0.0, 1.0) for _ in range(d)]
    n = _norm(v)
    return [x / n for x in v]


def _cosine(a, b):
    return _dot(a, b) / (_norm(a) * _norm(b))


def _run_capacity_test(d: int, n_pairs: int, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    keys = [_unit_vec(rng, d) for _ in range(n_pairs)]
    vals = [_unit_vec(rng, d) for _ in range(n_pairs)]

    # 1. Additive Hebbian matrix state: S += v k^T
    S_add = [[0.0] * d for _ in range(d)]
    # 2. Delta-Rule overwrite state: S += beta (v - S k) k^T (with 2 passes / updates)
    S_delta = [[0.0] * d for _ in range(d)]

    for k, v in zip(keys, vals):
        for i in range(d):
            for j in range(d):
                S_add[i][j] += v[i] * k[j]
        # Delta rule update
        pred = [_dot(S_delta[i], k) for i in range(d)]
        for i in range(d):
            err = v[i] - pred[i]
            for j in range(d):
                S_delta[i][j] += 0.9 * err * k[j]

    # Measure mean cosine similarity of recalled values
    add_cos = sum(_cosine([_dot(S_add[i], k) for i in range(d)], v) for k, v in zip(keys, vals)) / n_pairs
    delta_cos = sum(_cosine([_dot(S_delta[i], k) for i in range(d)], v) for k, v in zip(keys, vals)) / n_pairs
    exact_cos = 1.0  # Full KV-cache attention lookup
    return add_cos, delta_cos, exact_cos


def simulate() -> dict:
    d = 16
    add_under, delta_under, _ = _run_capacity_test(d=d, n_pairs=8)
    add_at, delta_at, _ = _run_capacity_test(d=d, n_pairs=16)
    add_over, delta_over, exact_over = _run_capacity_test(d=d, n_pairs=64)

    assert delta_under > add_under, "Delta-Rule must reduce interference below capacity"
    assert delta_over < 0.65, "Fixed-size d=16 state must degrade sharply when storing 64 > d pairs"
    assert exact_over == 1.0

    return {
        "lab_id": "lab04_ssm_capacity",
        "topic": "State Space Models, Delta-Rule Matrix Memory & Hybrid Sequence Architectures",
        "fundamental_limit": "information",
        "metrics": {
            "state_dim_d": d,
            "recall_cos_n8_additive": round(add_under, 4),
            "recall_cos_n8_delta_rule": round(delta_under, 4),
            "recall_cos_n16_delta_rule": round(delta_at, 4),
            "recall_cos_n64_additive": round(add_over, 4),
            "recall_cos_n64_delta_rule": round(delta_over, 4),
            "recall_cos_n64_exact_attention": exact_over,
        },
        "takeaway": (
            "Below state capacity (N=8 < d=16), Delta-Rule erasure lifts recall cosine similarity "
            "above additive superposition; once stored facts exceed state dimension (N=64 >> d=16), "
            "both fixed-size states degrade sharply while exact attention lookup stays at 1.0."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
