# Why can a fixed-size summary notebook never replace keeping the original pages?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, pages, erase, capacity, lookup

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do fast constant-memory sequence models beat Transformers on long-text speed yet fail at exact verbatim copying unless paired with full lookup?

A fixed-size summary notebook lets you read a million words at steady speed without hauling growing stacks of original pages. Smart rules that erase stale facts help, yet once a task demands exact lookup of more details than the notebook's capacity, old facts blur together. When exact copying matters, mixing a few full-page lookup layers fixes the limit.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Modern State Space Models (Mamba, Delta-Rule matrix recurrences, Mamba-3) use parallelizable linear recurrences with selective overwriting, and Hybrid architectures interleave periodic full-attention layers.
2. **Why it helps:** Linear state updates with input-dependent gating and Delta-Rule erasure compress history into a constant-size state computable in parallel scans, avoiding O(L) KV-cache growth, while interleaved attention layers provide lossless random-access lookup when state capacity is exceeded.
3. **Why that matters:** It navigates the hard information-capacity limit separating constant-memory compression from exact arbitrary-length associative recall (arXiv:2402.01032).
4. **Simple picture:** A courtroom stenographer restricted to a single sticky note who erases old words to fit new ones: fast to carry, but unable to quote an exact sentence from three hours ago unless a few full transcript pages are kept.
5. **What would disprove it:** Store N random key-value pairs in a fixed-dimension d x d associative matrix state (additive vs Delta-Rule) and test exact recall as N grows past d; if recall stayed near 100% when N >> d without growing state bits, the information-capacity explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Packing for a trip with one small carry-on suitcase: folding clothes smarter and removing old items fits more, but you still cannot pack an entire library without leaving books behind.
- **Where the analogy breaks:** Suitcases store discrete objects, whereas matrix-state recurrences superimpose continuous vectors where nearly orthogonal keys interfere softly rather than failing with a hard zipper jam.
- **Boundary / counterexample:** When tasks only need local context or smooth statistical summaries rather than arbitrary verbatim recall, pure constant-state SSMs do not hit the copying wall.
- **Transfer puzzle:** A call-center agent is only allowed a single 3x5 index card to track customer ticket IDs during an eight-hour shift, and a manager asks for the exact 10-digit ID from the third call of the morning. *Why does better handwriting on the index card eventually fail, and what hybrid system fixes it?*
  - *Strong answer:* Identifies the fixed information capacity of the card regardless of compression tricks, and proposes keeping a searchable log (full lookup) alongside the summary card.
  - *Common misconception:* Claims a smarter summary rule can store arbitrarily many exact random IDs in fixed space.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Selective State Space Model (SSM / Mamba)** (a fixed-size summary notebook whose write and forget gates depend on the current input), **Parallel Prefix Scan** (combining linear notebook updates in a tree so training runs in parallel across time), **Delta-Rule Matrix Recurrence** (an associative state table that actively erases old values for a key before writing new ones), **Hybrid SSM-Transformer Architecture** (mostly fixed-size summary notebooks paired with a few full-page lookup layers)
- **Source:** `research/deep-surveys/state-space-models-and-hybrid-memory.md` (SHA-256: `42d1f49b2f223164…`)
- **What proof does not establish:** Mamba-3's +1.8 pt gain over Gated DeltaNet at 1.5B and half-state parity with Mamba-2 (arXiv:2603.15569) improve state efficiency, but do not overturn the asymptotic copying limit proven in arXiv:2402.01032.
