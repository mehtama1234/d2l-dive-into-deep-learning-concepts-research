#!/usr/bin/env python3
"""Lab 01: Gradient Flow Through Depth — Plain Chain vs. Residual + Normalization."""
from __future__ import annotations

import math


def _grad_norm_plain(depth: int, gain: float) -> float:
    return gain ** depth


def _grad_norm_residual(depth: int, branch_scale: float) -> float:
    # Backprop through y = x + s * f(x) with unit-bounded branch derivative ~ 1
    # Identity term keeps Jacobian near (1 + s); with 1/sqrt(depth) branch scaling, stays O(1)
    eff_s = branch_scale / math.sqrt(depth)
    return (1.0 + eff_s) ** depth


def simulate() -> dict:
    depth = 30
    vanish_plain = _grad_norm_plain(depth, 0.85)
    explode_plain = _grad_norm_plain(depth, 1.15)
    # Pre-Norm residual with 1/sqrt(L) scaled residual branch
    res_stable = _grad_norm_residual(depth, 0.20)
    # Dynamic range ratio across plain vs residual
    plain_spread = explode_plain / vanish_plain

    assert vanish_plain < 0.01, "Plain 0.85^30 must vanish below 0.01"
    assert explode_plain > 50.0, "Plain 1.15^30 must explode above 50"
    assert 1.0 < res_stable < 5.0, "Scaled residual gradient norm must stay O(1)"

    return {
        "lab_id": "lab01_gradient_flow",
        "topic": "Gradient Flow, Residual Connections, Normalization & Inductive Bias",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "depth_layers": depth,
            "plain_gain_0.85_grad_norm": round(vanish_plain, 6),
            "plain_gain_1.15_grad_norm": round(explode_plain, 3),
            "plain_explode_to_vanish_ratio": round(plain_spread, 1),
            "scaled_residual_grad_norm": round(res_stable, 4),
        },
        "takeaway": (
            "Across 30 layers, a 15% per-layer gain error collapses plain backprop to 0.0076 "
            "or explodes it to 66.2 (an ~8,680x spread), whereas an identity skip path with "
            "1/sqrt(L) branch scaling keeps backward signal gain near 3.0."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
