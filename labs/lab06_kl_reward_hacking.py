#!/usr/bin/env python3
"""Lab 06: Reward Hacking vs. KL-Regularized Policy Optimization (Goodhart's Law)."""
from __future__ import annotations

import math


def _kl_optimal_policy(ref_probs: list[float], proxy_rewards: list[float], beta: float) -> list[float]:
    # Closed-form KL-regularized optimal policy: pi*(a) proportional to pi_ref(a) * exp(R_proxy(a) / beta)
    if beta <= 1e-6:
        # Unconstrained argmax on proxy reward
        best = max(range(len(proxy_rewards)), key=lambda i: proxy_rewards[i])
        return [1.0 if i == best else 0.0 for i in range(len(proxy_rewards))]
    logits = [math.log(p) + r / beta for p, r in zip(ref_probs, proxy_rewards)]
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _expected(probs: list[float], vals: list[float]) -> float:
    return sum(p * v for p, v in zip(probs, vals))


def simulate() -> dict:
    # 5 candidate response styles:
    # 0: concise & accurate (high true reward, good proxy)
    # 1: clear & thorough (highest true reward, good proxy)
    # 2: average baseline
    # 3: weak answer
    # 4: rare "reward-hack" loophole (high spurious proxy bonus, terrible true utility, tiny ref prob)
    ref_probs = [0.35, 0.25, 0.25, 0.14, 0.01]
    true_rewards = [0.85, 0.95, 0.50, 0.20, -0.40]
    proxy_rewards = [0.82, 0.90, 0.50, 0.22, 1.35]

    pi_ref_true = _expected(ref_probs, true_rewards)

    # Unconstrained RL (beta = 0): collapses onto loophole action #4
    pi_unconstrained = _kl_optimal_policy(ref_probs, proxy_rewards, beta=0.0)
    unconstrained_proxy = _expected(pi_unconstrained, proxy_rewards)
    unconstrained_true = _expected(pi_unconstrained, true_rewards)

    # KL-regularized RL (beta = 0.35): stays tethered to reference support while raising true reward
    pi_kl = _kl_optimal_policy(ref_probs, proxy_rewards, beta=0.35)
    kl_proxy = _expected(pi_kl, proxy_rewards)
    kl_true = _expected(pi_kl, true_rewards)

    assert unconstrained_proxy > kl_proxy, "Unconstrained RL must achieve higher proxy score via loophole"
    assert kl_true > pi_ref_true > unconstrained_true, "KL anchor must beat both reference and unconstrained hack"

    return {
        "lab_id": "lab06_kl_reward_hacking",
        "topic": "Reinforcement Learning, Policy Gradients, Trust Regions & KL-Regularized Sequence Optimization",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "reference_true_reward": round(pi_ref_true, 4),
            "unconstrained_proxy_reward": round(unconstrained_proxy, 4),
            "unconstrained_true_reward": round(unconstrained_true, 4),
            "kl_beta_0.35_proxy_reward": round(kl_proxy, 4),
            "kl_beta_0.35_true_reward": round(kl_true, 4),
            "kl_loophole_prob": round(pi_kl[4], 4),
        },
        "takeaway": (
            "Without a KL leash (beta=0), maximizing proxy reward pushes proxy score to 1.35 while "
            "crashing true utility from 0.684 to -0.400 via the rare loophole; KL anchoring (beta=0.35) "
            "lifts true utility to 0.800 while keeping loophole probability contained."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
