#!/usr/bin/env python3
"""Lab 08: Chinchilla Training-Optimal vs. Inference-Aware Overtraining Lifecycle FLOPs."""
from __future__ import annotations


def _chinchilla_loss(N: float, D: float) -> float:
    # Parametric Chinchilla loss form L(N, D) = E + A / N^alpha + B / D^beta
    return 1.69 + 406.4 / (N ** 0.34) + 410.7 / (D ** 0.28)


def _lifecycle_flops(N: float, D: float, T_infer: float) -> float:
    # Training FLOPs ~ 6 * N * D; Inference FLOPs ~ 2 * N * T_infer
    return 6.0 * N * D + 2.0 * N * T_infer


def simulate() -> dict:
    # Compute exact Chinchilla training-optimal (N_chin, D_chin) at fixed training FLOPs C = 1e23:
    # At optimum, alpha * A / N^alpha == beta * B / D^beta with 6 * N * D = C
    C_train = 1.0e23
    A, alpha = 406.4, 0.34
    B, beta = 410.7, 0.28
    # Solve (alpha*A / (beta*B)) * (C / 6)^beta = N^(alpha + beta)
    N_chin = ((alpha * A / (beta * B)) * ((C_train / 6.0) ** beta)) ** (1.0 / (alpha + beta))
    D_chin = C_train / (6.0 * N_chin)
    target_loss = _chinchilla_loss(N_chin, D_chin)

    # Now pick a 2x smaller model N_small = 0.5 * N_chin and overtrain until it matches target_loss
    N_small = 0.5 * N_chin
    rem = target_loss - 1.69 - A / (N_small ** alpha)
    D_over = (B / rem) ** (1.0 / beta)

    train_only_chin = _lifecycle_flops(N_chin, D_chin, 0.0)
    train_only_over = _lifecycle_flops(N_small, D_over, 0.0)

    T_infer_heavy = 5e13  # 50T served tokens (~50B requests x 1K tokens)
    total_chin_heavy = _lifecycle_flops(N_chin, D_chin, T_infer_heavy)
    total_over_heavy = _lifecycle_flops(N_small, D_over, T_infer_heavy)

    assert train_only_chin < train_only_over, "Chinchilla optimum must minimize training-only FLOPs"
    assert total_over_heavy < total_chin_heavy, "Overtrained 2x-smaller model must win under heavy serving"

    return {
        "lab_id": "lab08_overtraining_scaling",
        "topic": "Pretraining Data Curation, Inference-Aware Scaling Laws, RAG & Contamination-Free Evaluation",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "matched_loss": round(target_loss, 4),
            "chinchilla_N_b": round(N_chin / 1e9, 2),
            "chinchilla_D_b": round(D_chin / 1e9, 1),
            "overtrained_N_b": round(N_small / 1e9, 2),
            "overtrained_D_b": round(D_over / 1e9, 1),
            "overtrained_tok_per_param": round(D_over / N_small, 1),
            "train_only_ratio_over_to_chin": round(train_only_over / train_only_chin, 3),
            "heavy_serve_50T_savings_pct": round(100.0 * (1.0 - total_over_heavy / total_chin_heavy), 1),
        },
        "takeaway": (
            f"At matched validation loss ({target_loss:.4f}), a 2x-smaller overtrained model "
            f"({N_small/1e9:.2f}B params on {D_over/1e9:.0f}B tokens) costs "
            f"{train_only_over/train_only_chin:.2f}x more training FLOPs than the Chinchilla optimum, "
            f"yet slashes total train+serve FLOPs by {100.0*(1.0 - total_over_heavy/total_chin_heavy):.1f}% "
            f"over 50T served tokens."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
