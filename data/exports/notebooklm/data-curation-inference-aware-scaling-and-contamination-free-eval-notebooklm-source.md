# d2l-dive-into-deep-learning-concepts-research — Why do real teams overtrain smaller models and throw away static leaderboards?

# Pretraining Data Curation, Inference-Aware Scaling Laws, RAG & Contamination-Free Evaluation

- **Pinned Course Sources:**
  - `raw-material/extracted/part2-language-models-pytorch.txt` (Ch. 18 Evaluation Suites, Judges & Error Bars pp. 197–201; Ch. 19 RAGPipeline p. 518; Ch. 20 Deduplication & Decontamination pp. 661–665).
  - `raw-material/resources/fetched/d2l-part3-language-models-toc.txt` (Ch. 18–21 complete 2nd-edition outline including 21.6 Training Budgets beyond the Compute Optimum).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2401-00448-beyond-chinchilla.txt` (*Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*, Sardana et al., 2024/2025; SHA-256 `a4feee02e1b9...`).
  - `raw-material/frontier-sources/arxiv-2604-01411-test-time-overtraining.txt` (*Test-Time Scaling Makes Overtraining Compute-Optimal*, Roberts et al., 2026; SHA-256 `952d336622f6...`).
  - `raw-material/frontier-sources/arxiv-2403-07974-livecodebench.txt` (*LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs for Code*, Jain et al., 2024/ICLR 2025; SHA-256 `6d24f1c73837...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (training-only compute laws and static contaminated benchmarks optimize the wrong proxy for real deployment).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Training and evaluating modern language models (`Ch. 18–21`) exposes two pervasive proxy traps:

1. **Training-Only Scaling Laws vs. Inference & Test-Time Budgets (`Ch. 21.6`, `arXiv:2401.00448`, `arXiv:2604-01411`):**
   Classic Chinchilla scaling minimizes *pretraining FLOPs alone* (~20 tokens per parameter). That ignores two real costs:
   - **Serving Demand (`arXiv:2401.00448`):** Sardana et al. train 47 models and show that when serving demand is large (~1B requests), total lifecycle cost is minimized by training **smaller models for far longer** (observing continued quality gains up to 10,000 tokens per parameter).
   - **Test-Time Compute (`arXiv:2604.01411`):** Roberts et al. introduce **Train-to-Test ($T^2$) scaling laws** jointly optimizing model size $N$, training tokens $D$, and repeated test-time sampling $k$ (pass@$k$). Across eight downstream tasks, accounting for test-time sampling shifts optimal pretraining radically into the **overtraining regime**, and these gains survive post-training.
2. **Data Curation, Deduplication & Decontamination (`Ch. 20.1–20.6`, `part2-language-models-pytorch.txt` pp. 661–665):**
   Overtraining only works if the corpus is clean and deduplicated; near-duplicate web scrapes waste tokens and cause verbatim memorization, while leaked test items corrupt evaluation.
3. **Static Benchmark Contamination & RAG Failures (`Ch. 18.5`, `Ch. 19.5–19.6`, `arXiv:2403.07974`):**
   **LiveCodeBench (`arXiv:2403.07974`)** continuously collects timestamped problems from LeetCode, AtCoder, and CodeForces (**400 problems**, May 2023–May 2024) across code generation, self-repair, execution, and test output prediction, evaluating **18 base** and **34 instruction-tuned LLMs** and exposing clear contamination and overfitting on static benchmarks like HumanEval and MBPP. Meanwhile, D2L `Ch. 18.5` (pp. 197–201) highlights judge position bias (requiring option rotations and paired error bars) and `Ch. 19.6` documents silent RAG failures when retrieval misses the right chunk.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** `arXiv:2401.00448` and `arXiv:2604.01411` prove that "compute-optimal" depends on the full train-plus-inference objective—not training FLOPs alone.
- **Industrial Lab Signal:** Frontier labs systematically train far past Chinchilla (e.g., 5.7T–14.8T curated tokens on smaller active parameter counts) and rely on aggressive filtering, deduplication, and synthetic rephrasing (`Ch. 20.2–20.5`).
- **Industry Production Reality:** `arXiv:2403.07974` demonstrates that static public benchmarks quickly turn into memorization proxies; production teams need timestamped, contamination-free evals, paired confidence intervals (`Ch. 18.5`), and end-to-end RAG retrieval diagnostics (`Ch. 19.6`).
- **Gap Diagnosis:** Optimizing training-only FLOPs or static leaderboard scores creates a classic proxy gap: models look strong on leaked benchmarks while costing too much to serve or failing on fresh real-world queries.

---

## 3. Observable Disproof Test

Compare total lifecycle FLOPs (training $6 N D$ plus serving $2 N T_{\text{infer}}$ across $T_{\text{infer}} \in \{0, 10^{13}, 10^{15}\}$ served tokens) for a Chinchilla-balanced model vs. a 3x smaller overtrained model matching the same validation loss. If increasing serving demand or test-time sampling $k$ did *not* flip total cost sharply in favor of the smaller overtrained model, the lifecycle-proxy explanation would be falsified.

---

# Why do real teams overtrain smaller models and throw away static leaderboards?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** shortcut, textbook, exam, rent, fresh

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does optimizing for one-time training cost and static public tests produce models that are too expensive to run and fail on fresh real-world problems?

Training-only sizing rules ignore the ongoing rent you pay every time millions of users query the model or sample extra tries. Overtraining a smaller model costs more upfront yet slashes lifetime rent, provided the training textbook is clean and deduplicated. Meanwhile, static public exams leak into web textbooks, so only fresh, unseen tests tell real skill from a memorized shortcut.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** Inference-aware and Train-to-Test (T^2) scaling laws optimize joint train-plus-serving/sampling budgets (pushing into heavy overtraining), paired with deduplication/decontamination and timestamped dynamic evals (LiveCodeBench).
2. **Why it helps:** Accounting for serving demand and repeated test-time sampling (pass@k) penalizes oversized parameter counts whose per-token inference cost dwarfs training savings, while continuous timestamped benchmarks block web-crawl leakage from inflating scores.
3. **Why that matters:** It closes two major incentive/proxy gaps: training-only FLOP laws misallocate compute away from deployment economics (arXiv:2401.00448, arXiv:2604.01411), and static benchmarks measure memorization instead of generalization (arXiv:2403.07974).
4. **Simple picture:** Buying a gas-guzzling truck because it was cheap at the dealership while ignoring ten years of fuel bills, and grading drivers on a memorized paper map instead of fresh live road tests.
5. **What would disprove it:** Compute total lifecycle FLOPs (training 6*N*D plus serving 2*N*T_infer) for a Chinchilla-balanced model versus a 3x smaller overtrained model matching the same validation loss across serving volumes from 0 to 10^15 tokens; if heavy serving demand did not flip total cost strongly in favor of the smaller overtrained model, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A factory spending extra engineering weeks to simplify a part so each stamped unit costs half as much to manufacture across a million-unit run, while testing parts on newly ordered stress rigs instead of an old worn-out gauge.
- **Where the analogy breaks:** Physical parts wear out linearly, whereas overtraining a neural network eventually hits diminishing returns and data-repetition saturation unless the training corpus is diverse, filtered, and deduplicated.
- **Boundary / counterexample:** If a model is only run a handful of times (near-zero serving demand) or if unique high-quality tokens are exhausted, extreme overtraining wastes training FLOPs instead of saving lifecycle cost.
- **Transfer puzzle:** A school district buys a reading curriculum because students score 98% on a decade-old practice test posted online, while ignoring that the program requires three full-time tutors per classroom to operate. *Which two proxy traps did the district fall into, and what measurement change exposes both?*
  - *Strong answer:* Identifies both benchmark contamination (old leaked test rewarding memorization) and omitted operational cost (ignoring ongoing tutor 'rent'), prescribing fresh unseen assessments and total-cost-per-student accounting.
  - *Common misconception:* Assumes a 98% score on a public practice test guarantees both real student skill and cost-effective deployment.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Inference-Aware / T^2 Scaling Laws** (sizing a model for upfront training plus lifetime serving and test-time sampling rent), **Data Deduplication & Decontamination** (cleaning duplicate pages and leaked exam answers out of the pretraining textbook), **Dynamic Contamination-Free Evaluation (LiveCodeBench)** (grading models on fresh timestamped problems published after training), **RAG Retrieval vs. Generation Failure Separation** (checking whether a wrong answer came from missing source notes or misreading them)
- **Source:** `research/deep-surveys/data-curation-inference-aware-scaling-and-contamination-free-eval.md` (SHA-256: `d2a3c31a74fd6057…`)
- **What proof does not establish:** Observed overtraining gains up to 10,000 tokens/parameter (arXiv:2401.00448) and T^2 pass@k shifts (arXiv:2604.01411) assume sufficient fresh data quality and do not eliminate model-capacity ceilings on hard tasks.
