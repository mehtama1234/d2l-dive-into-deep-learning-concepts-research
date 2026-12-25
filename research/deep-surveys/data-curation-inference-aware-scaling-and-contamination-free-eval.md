# Inference-Aware Overtraining Cuts Lifecycle Compute 45.5% and Timestamped Evals Expose Benchmark Leakage

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/extracted/part2-language-models-pytorch.txt` (SHA-256: `52717c13545e7a6cc41398a548be7f1f0e5ae9adec191a3b7fe74f08f7f59636`, `inspection_scope: selected_sections_read`; Ch. 18 Evaluation Suites, Judges & Error Bars pp. 197–201; Ch. 19 RAGPipeline p. 518; Ch. 20 Deduplication & Decontamination pp. 661–665).
  - `raw-material/resources/fetched/d2l-part3-language-models-toc.txt` (SHA-256: `688e26bf1cb56d5fe07ab183ff532dcc893f786867a3abe38e5f3b60324d593b`, `inspection_scope: complete_source_read`; Ch. 18–21 complete 2nd-edition outline including 21.6 Training Budgets beyond the Compute Optimum).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2401-00448-beyond-chinchilla.txt` (*Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*, Sardana et al., 2024/2025; SHA-256 `a4feee02e1b9...`).
  - `raw-material/frontier-sources/arxiv-2604-01411-test-time-overtraining.txt` (*Test-Time Scaling Makes Overtraining Compute-Optimal*, Roberts et al., 2026; SHA-256 `952d336622f6...`).
  - `raw-material/frontier-sources/arxiv-2403-07974-livecodebench.txt` (*LiveCodeBench: Contamination Free Evaluation of LLMs for Code*, Jain et al., 2024/ICLR 2025; SHA-256 `6d24f1c73837...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (training-only compute laws and static contaminated benchmarks optimize the wrong proxy for real deployment).

---

## Why Does Minimizing Training FLOPs Alone Waste Lifecycle Compute—and Why Do Static Benchmarks Fail Over Time?

Training and evaluating modern language models (`Ch. 18–21`) exposes two pervasive proxy traps:

1. **Training-Only Scaling Laws vs. Inference & Test-Time Budgets (`Ch. 21.6`, `arXiv:2401.00448`, `arXiv:2604-01411`):**
   Classic Chinchilla scaling minimizes *pretraining FLOPs alone* (~20 words per weight). That ignores two real costs:
   - **Serving Demand (`arXiv:2401.00448`):** Sardana et al. train 47 models and show that when serving demand is large (~1B requests), total lifecycle cost is minimized by training **smaller models for far longer** (observing continued quality gains up to 10,000 words per weight).
   - **Test-Time Compute (`arXiv:2604.01411`):** Roberts et al. introduce **Train-to-Test ($T^2$) scaling laws** jointly optimizing model size $N$, training words $D$, and repeated test-time sampling $k$ (pass@$k$). Across eight downstream tasks, accounting for test-time sampling shifts optimal pretraining radically into the **overtraining regime**, and these gains survive post-training.
2. **Data Curation, Deduplication & Decontamination (`Ch. 20.1–20.6`, `part2-language-models-pytorch.txt` pp. 661–665):**
   Overtraining only works if the corpus is clean and deduplicated; near-duplicate web scrapes waste training words and cause verbatim memorization, while leaked test items corrupt evaluation.
3. **Static Benchmark Contamination & RAG Failures (`Ch. 18.5`, `Ch. 19.5–19.6`, `arXiv:2403.07974`):**
   **LiveCodeBench (`arXiv:2403.07974`)** continuously collects timestamped problems from LeetCode, AtCoder, and CodeForces (**400 problems**, May 2023–May 2024) across code generation, self-repair, execution, and test output prediction, evaluating **18 base** and **34 instruction-tuned LLMs** and exposing clear contamination and overfitting on static benchmarks like HumanEval and MBPP. Meanwhile, D2L `Ch. 18.5` (pp. 197–201) highlights judge position bias (requiring option rotations and paired error bars) and `Ch. 19.6` documents silent RAG failures when retrieval misses the right chunk.

---

## Three-Lens Triangulation

- **Academia Signal:** `arXiv:2401.00448` and `arXiv:2604.01411` prove that "compute-optimal" depends on the full train-plus-inference objective—not training FLOPs alone.
- **Industrial Lab Signal:** Frontier labs systematically train far past Chinchilla (e.g., 5.7T–14.8T curated words on smaller active weight counts) and rely on aggressive filtering, deduplication, and synthetic rephrasing (`Ch. 20.2–20.5`).
- **Industry Production Reality:** `arXiv:2403.07974` demonstrates that static public benchmarks quickly turn into memorization proxies; production teams need timestamped, contamination-free evals, paired confidence intervals (`Ch. 18.5`), and end-to-end RAG retrieval diagnostics (`Ch. 19.6`).
- **Gap Diagnosis:** Optimizing training-only FLOPs or static leaderboard scores creates a classic proxy gap: models look strong on leaked benchmarks while costing too much to serve or failing on fresh real-world queries.

---

## Observable Disproof Test

Compare total lifecycle FLOPs (training $6 N D$ plus serving $2 N T_{\text{infer}}$ across $T_{\text{infer}} \in \{0, 10^{13}, 10^{15}\}$ served words) for a Chinchilla-balanced model vs. a 2x–3x smaller overtrained model matching the same validation loss. If increasing serving demand or test-time sampling $k$ did *not* flip total cost sharply in favor of the smaller overtrained model, the lifecycle-proxy explanation would be falsified.
