#!/usr/bin/env python3
"""Lab 05: Colocated vs. Disaggregated Prefill-Decode Serving Under Joint TTFT/TPOT SLOs."""
from __future__ import annotations


def simulate() -> dict:
    # Deterministic queue interference simulation over 8 GPUs
    # Prompt prefill takes 120 ms compute burst; decode step takes 18 ms bandwidth-bound;
    # TPOT SLO = 35 ms; TTFT SLO = 250 ms; KV handoff over NVLink/RDMA = 12 ms.
    prefill_ms = 120.0
    decode_step_ms = 18.0
    kv_handoff_ms = 12.0
    tpot_slo_ms = 35.0
    ttft_slo_ms = 250.0

    # Colocated: every time a new prompt arrives (every 6 decode steps), prefill stalls active decode batch
    colocated_steps = []
    for step in range(60):
        if step % 6 == 0:
            colocated_steps.append(decode_step_ms + prefill_ms)  # prefill interference stall!
        else:
            colocated_steps.append(decode_step_ms)

    colocated_p95_tpot = sorted(colocated_steps)[int(0.95 * len(colocated_steps))]
    colocated_slo_pass_rate = sum(1 for x in colocated_steps if x <= tpot_slo_ms) / len(colocated_steps)

    # Disaggregated: dedicated prefill pool + dedicated decode pool; KV handoff adds only to TTFT
    disagg_ttft = prefill_ms + kv_handoff_ms
    disagg_steps = [decode_step_ms for _ in range(60)]
    disagg_p95_tpot = sorted(disagg_steps)[int(0.95 * len(disagg_steps))]
    disagg_slo_pass_rate = sum(1 for x in disagg_steps if x <= tpot_slo_ms) / len(disagg_steps)

    assert colocated_p95_tpot > tpot_slo_ms, "Colocated serving must violate TPOT SLO under prefill bursts"
    assert disagg_p95_tpot <= tpot_slo_ms and disagg_ttft <= ttft_slo_ms

    return {
        "lab_id": "lab05_disaggregated_serving",
        "topic": "GPU Roofline, Distributed State Sharding & Disaggregated Prefill-Decode Serving",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "tpot_slo_ms": tpot_slo_ms,
            "ttft_slo_ms": ttft_slo_ms,
            "colocated_p95_tpot_ms": round(colocated_p95_tpot, 1),
            "colocated_tpot_slo_pass_pct": round(100.0 * colocated_slo_pass_rate, 1),
            "disaggregated_ttft_ms": round(disagg_ttft, 1),
            "disaggregated_p95_tpot_ms": round(disagg_p95_tpot, 1),
            "disaggregated_tpot_slo_pass_pct": round(100.0 * disagg_slo_pass_rate, 1),
            "p95_tpot_speedup_x": round(colocated_p95_tpot / disagg_p95_tpot, 2),
        },
        "takeaway": (
            "Colocating 120 ms prompt prefills with 18 ms decode steps spikes p95 TPOT to 138 ms "
            "(violating a 35 ms SLO); disaggregating pools pays a one-time 12 ms KV handoff on TTFT "
            "(132 ms <= 250 ms) while cutting p95 TPOT 7.67x back to 18 ms."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
