# Why do real teams overtrain smaller models and throw away static leaderboards? — Clean Companion Writeup

> **Domain:** `d2l-dive-into-deep-learning-concepts-research` · **Fundamental Limit:** `incentive_or_proxy_gap` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does optimizing for one-time training cost and static public tests produce models that are too expensive to run and fail on fresh real-world problems?

Training-only sizing rules ignore the ongoing rent you pay every time millions of users query the model or sample extra tries. Overtraining a smaller model costs more upfront yet slashes lifetime rent, provided the training textbook is clean and deduplicated. Meanwhile, static public exams leak into web textbooks, so only fresh, unseen tests tell real skill from a memorized shortcut.

## 2. 5-Rung Why-Ladder
1. **What changed:** Inference-aware and Train-to-Test (T^2) scaling laws optimize joint train-plus-serving/sampling budgets (pushing into heavy overtraining), paired with deduplication/decontamination and timestamped dynamic evals (LiveCodeBench).
2. **Why it helps:** Accounting for serving demand and repeated test-time sampling (pass@k) penalizes oversized parameter counts whose per-token inference cost dwarfs training savings, while continuous timestamped benchmarks block web-crawl leakage from inflating scores.
3. **Why that matters:** It closes two major incentive/proxy gaps: training-only FLOP laws misallocate compute away from deployment economics (arXiv:2401.00448, arXiv:2604.01411), and static benchmarks measure memorization instead of generalization (arXiv:2403.07974).
4. **Simple picture:** Buying a gas-guzzling truck because it was cheap at the dealership while ignoring ten years of fuel bills, and grading drivers on a memorized paper map instead of fresh live road tests.
5. **What would disprove it:** Compute total lifecycle FLOPs (training 6*N*D plus serving 2*N*T_infer) for a Chinchilla-balanced model versus a 3x smaller overtrained model matching the same validation loss across serving volumes from 0 to 10^15 tokens; if heavy serving demand did not flip total cost strongly in favor of the smaller overtrained model, this explanation would be falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** A factory spending extra engineering weeks to simplify a part so each stamped unit costs half as much to manufacture across a million-unit run, while testing parts on newly ordered stress rigs instead of an old worn-out gauge.
- **Where it breaks:** Physical parts wear out linearly, whereas overtraining a neural network eventually hits diminishing returns and data-repetition saturation unless the training corpus is diverse, filtered, and deduplicated.

## 4. Active-Recall Transfer Check
- **Scenario:** A school district buys a reading curriculum because students score 98% on a decade-old practice test posted online, while ignoring that the program requires three full-time tutors per classroom to operate.
- **Question:** *Which two proxy traps did the district fall into, and what measurement change exposes both?*
- **Strong answer:** Identifies both benchmark contamination (old leaked test rewarding memorization) and omitted operational cost (ignoring ongoing tutor 'rent'), prescribing fresh unseen assessments and total-cost-per-student accounting.
- **Common misconception:** Assumes a 98% score on a public practice test guarantees both real student skill and cost-effective deployment.
