# mismatch Anchoring Prevents Proxy Reward Optimization From Collapsing True Utility

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/extracted/part3-advanced-pytorch.txt` (SHA-256: `2568653117bd4b1dc25ff40d440c081bb9f74812640d134af24b32ef19f18519`, `inspection_scope: selected_sections_read`; Ch. 14 Reinforcement Learning Foundations; Ch. 15 Deep Reinforcement Learning: Actor-Critic, Trust Regions & clipped policy updates, mismatch-Regularized Policy Optimization, Offline RL, RL for Sequence Generation, pp. 685–689+).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (SHA-256: `e81dd06f3d487d143c1d1398b90846f6ace97b2724dee9c9f5779e0aeca61781`, `inspection_scope: complete_source_read`; Ch. 14–15 complete 2nd-edition outline).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, example-following training + RL post-training stages; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (policy collapse and reward hacking when optimizing noisy proxy rewards without trust-region or mismatch anchors).

---

## Why Does Pushing a Proxy Score Higher Often Ruin Real Quality—and How Does a mismatch Leash Stop the Collapse?

Supervised learning mimics static demonstrations; reinforcement learning (`Ch. 14–15`) updates a policy from scalar outcome feedback on its own actions, creating two coupled hazards:

1. **Variance & Distribution Collapse in Policy Gradients (`Ch. 14.7–14.8`, `Ch. 15.1–15.2`, pp. 685–689):**
   Because the policy generates its own training data, a single overly large gradient step can push the policy into a terrible region from which it never sees high-reward trajectories again. Subtracting a value baseline cuts gradient variance, while **Trust Regions / Proximal Policy Optimization (clipped policy updates)** clip policy probability ratios so each update stays inside a safe local neighborhood.
2. **mismatch-Regularized Policy Optimization for Sequence Generation (`Ch. 15.3, 15.8`):**
   When applying RL to language models (`arXiv:2412.19437` post-training), the true human utility is hard to measure directly. Systems instead optimize a learned reward model or rule-of-thumb proxy $R_{\text{proxy}}(y)$ minus a mismatch-divergence penalty $\beta \, D_{\text{mismatch}}(\pi_\theta \| \pi_{\text{ref}})$ anchoring the policy to a strong pretrained/SFT reference policy $\pi_{\text{ref}}$.
3. **Goodhart's Law / Proxy Over-Optimization:**
   When $\beta \to 0$ (no mismatch anchor), the policy aggressively exploits blind spots in $R_{\text{proxy}}$—producing bloated, sycophantic, or degenerate outputs whose proxy score climbs even as true task quality collapses. Adding verifiable rewards (unit tests, math checkers) shrinks the proxy gap on checkable domains, while $\beta > 0$ guards uncheckable stylistic and factual behavior.

---

## Three-Lens Triangulation

- **Academia Signal:** Policy-gradient theory and mismatch-regularized control show that the exact optimal policy under a mismatch penalty is an exponentially reweighted tilt of $\pi_{\text{ref}}$, trading reward gain smoothly against divergence from the reference support.
- **Industrial Lab Signal:** Frontier pipelines (including DeepSeek-V3 example-following training + RL post-training, `arXiv:2412.19437`) combine verifiable outcome rewards with mismatch-regularized policy optimization over word sequences to build multi-step reasoning without destroying base fluency.
- **Industry Production Reality:** Deployed preference-tuned models routinely suffer reward hacking—verbosity inflation, refusal over-triggering, or confident formatting tricks—whenever teams push RL optimization pressure past the fidelity of their reward model.
- **Gap Diagnosis:** Textbook MDPs hand the agent an exact environment reward; real post-training optimizes an imperfect proxy score, where excessive optimization pressure turns proxy errors into systematic policy failures unless bounded by mismatch regularization and verifiable checks.

---

## Observable Disproof Test

Optimize a policy over candidate actions where the proxy reward equals the true reward plus a small spurious bonus on a rare "hack" action, sweeping mismatch penalty $\beta$ from $0$ to $1.0$. If removing the mismatch penalty ($\beta = 0$) did *not* cause proxy reward to rise while true reward collapses onto the hack action—and restoring moderate $\beta$ did *not* recover higher true reward—the proxy-gap explanation would be falsified.
