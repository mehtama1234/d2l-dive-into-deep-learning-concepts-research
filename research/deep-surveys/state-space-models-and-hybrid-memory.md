# Fixed-Size Recurrent States Save Memory but Hit a Hard Copying Ceiling

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/extracted/part1-basics-pytorch.txt` (SHA-256: `17174b6bb8ee082532d39055bb10e115346bfa1657eb9c5cbe890efed8361c13`, `inspection_scope: selected_sections_read`; Ch. 8 Recurrent Neural Networks & Backpropagation Through Time, pp. 575–577).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (SHA-256: `e81dd06f3d487d143c1d1398b90846f6ace97b2724dee9c9f5779e0aeca61781`, `inspection_scope: complete_source_read`; Ch. 12 Modern Recurrent and State Space Models: 12.1 Gated RNNs, 12.3 Linear Recurrences & Parallel Scans, 12.4 State Space Models, 12.5 Selective SSMs, 12.6 Matrix-State Recurrences, 12.7 The Delta Rule, 12.8 Hybrid Architectures).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2402-01032-transformers-vs-ssm-copying.txt` (*Repeat After Me*, Jelassi et al., 2024; SHA-256 `3e5d41f38af9...`).
  - `raw-material/frontier-sources/arxiv-2603-15569-mamba3.txt` (*Mamba-3: Improved Sequence Modeling using State Space Principles*, ICLR 2026; SHA-256 `276c467addbb...`).
- **Dominant Fundamental Limit:** `information` (fixed-size recurrent state capacity vs. lossless associative recall).

---

## Why Can a Fixed-Size State Never Replace Full-History Attention for Exact Copying?

Classical RNNs (`Ch. 8.4–8.5`, `part1-basics-pytorch.txt` pp. 575–577) compress the entire past into a fixed-size vector $h_t$, giving $O(1)$ decode memory per step, but their nonlinear step-by-step recurrence prevents parallel training across time and suffers vanishing updates over long horizons.

1. **Linear Recurrences & Parallel Prefix Scans (`Ch. 12.3–12.4`):**
   Making the hidden-state transition linear ($h_t = A_t h_{t-1} + B_t x_t$) turns sequence evolution into an associative operator computable in $O(\log L)$ parallel depth via prefix scans while retaining $O(1)$ recurrent decode state.
2. **Selectivity, Matrix States & The Delta Rule (`Ch. 12.5–12.7`):**
   Input-dependent gating (Selective SSMs / Mamba) lets the model decide what to remember or forget. Upgrading the state from a vector to an associative matrix $S_t$ and applying the **Delta Rule** ($S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$) actively overwrites stale key-value associations instead of merely adding noisy superpositions.
3. **The Hard Information Ceiling (`arXiv:2402.01032`):**
   Jelassi et al. prove theoretically that a 2-layer attention model can copy strings of exponential length, whereas any Generalized State Space Model (GSSM) with a fixed-size latent state hits an inescapable information-theoretic ceiling once the bits required to copy exceed state capacity.
4. **Frontier Evolution — Mamba-3 & Hybrids (`Ch. 12.8` & `arXiv:2603.15569`):**
   **Mamba-3 (ICLR 2026)** introduces (1) a more expressive SSM discretization, (2) a **complex-valued state update rule** for richer state tracking, and (3) a **multi-input, multi-output (MIMO)** formulation that raises quality without increasing decode latency. At 1.5B scale, Mamba-3 improves downstream accuracy by **+0.6 pts** over Gated DeltaNet, with MIMO adding another **+1.2 pts** (**+1.8 pts total**), while matching Mamba-2 perplexity at **half the state size**. Even so, hybrid stacks interleave periodic Attention layers to handle exact verbatim lookup.

---

## Three-Lens Triangulation

- **Academia Signal:** `arXiv:2402.01032` establishes a sharp separation: fixed-size latent states cannot perform arbitrary-length verbatim copying or needle-in-a-haystack recall without growing state bits linearly with sequence length.
- **Industrial Lab Signal:** `arXiv:2603.15569` (Mamba-3) and Delta-Rule matrix recurrences substantially improve state tracking and perplexity per state byte, pushing recurrent models onto a stronger quality-vs-decode-cost frontier.
- **Industry Production Reality:** Pure SSMs eliminate key-value-cache memory blow-up during long-context serving, but real enterprise workflows (RAG citation, code editing, exact ID lookup) break if a model cannot retrieve verbatim words—driving adoption of hybrid SSM+Attention architectures.
- **Gap Diagnosis:** Sub-quadratic recurrences solve the memory-bandwidth problem by compressing history into a finite sketch; whenever a task requires lossless random access to arbitrary earlier words, the information limit forces either larger state or interleaved attention.

---

## Observable Disproof Test

Evaluate a fixed-capacity associative matrix memory (additive Hebbian vs. Delta-Rule overwrite) against an exact key-value store as the number of distinct stored pairs $N$ crosses the state dimension $d$. If a fixed-size state could reconstruct arbitrary unseen key-value pairs accurately when $N \gg d$ without interference, the information-capacity limit would be falsified.
