# Why does reshaping a whole table of updates beat tuning each knob one by one?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** valley, table, direction, bounce, balance

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does equalizing movement across every coupled direction in a weight table reach low error in half the work of tuning each knob alone?

Training a large model is like walking down a steep, narrow valley where one wall drops sharply while the floor slopes gently. Tuning each knob alone still lets strong directions drown out weak ones and causes bounce across the walls. Reshaping the whole update table puts every direction in balance, though this only pays off when the table is big enough that extra math stays cheap.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Muon replaces scalar coordinate rescaling (AdamW) on 2D weight layers with fast Newton-Schulz matrix orthogonalization plus explicit weight decay and per-parameter update-scale matching.
2. **Why it helps:** Orthogonalizing the momentum matrix maps all nonzero singular values toward one, so updates move equally along rare, low-curvature feature directions instead of being dominated by a few high-variance singular vectors.
3. **Why that matters:** It overcomes ill-conditioned curvature boundaries in coupled matrix layers, cutting required training compute by roughly 2x compared to AdamW in scaling-law runs (arXiv:2502.16982).
4. **Simple picture:** Stepping down a slanted canyon where your compass equalizes stride length across both steep canyon walls and the gentle floor at once, instead of taking giant leaps sideways and tiny shuffles forward.
5. **What would disprove it:** Optimize an ill-conditioned matrix regression loss whose singular values span 1000x using SGD, AdamW, and Newton-Schulz-orthogonalized Muon at matched step budgets; if Muon fails to equalize progress across small and large singular modes relative to diagonal AdamW, the matrix-geometry explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Tuning a sound mixing board where five sliders interact through shared speakers; adjusting one slider at a time creates feedback squeals, whereas rebalancing the whole speaker mix at once fixes quiet instruments cleanly.
- **Where the analogy breaks:** Audio mixing has a handful of linear channels, whereas neural network layers have thousands of coupled nonlinear parameters whose curvature changes at every training step.
- **Boundary / counterexample:** Matrix orthogonalization only applies cleanly to 2D weight matrices (embeddings and 1D norms still use AdamW), and its compute win vanishes if distributed all-gather communication stalls the cluster.
- **Transfer puzzle:** A greenhouse climate controller adjusts heater power, roof vents, and misting nozzles separately, causing temperature and humidity to oscillate wildly because vents affect both at once. *Why does independent per-knob tuning oscillate here, and what coordinated update rule stops the bounce?*
  - *Strong answer:* Identifies cross-coupling between actuators (off-diagonal curvature) and prescribes a coupled, orthogonalized multi-actuator update that equalizes step sizes along independent modes.
  - *Common misconception:* Claims faster per-knob adaptive scaling alone will eliminate cross-actuator coupling.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Condition Number / Ill-Conditioned Landscape** (a stretched valley where one direction is far steeper than another, causing bounce), **AdamW (Diagonal Preconditioning + Decoupled Weight Decay)** (tuning each knob's step size one by one while shrinking weights steadily), **Muon (Newton-Schulz Matrix Orthogonalization)** (reshaping a whole 2D update table so every coupled direction moves in balance), **Spectral / Operator-Norm Steepest Descent** (choosing the best step when the largest combined directional push of the table is capped)
- **Source:** `research/deep-surveys/modern-optimization-from-sgd-to-muon.md` (SHA-256: `3043ff73bc09a7f0…`)
- **What proof does not establish:** Observed ~2x FLOP savings on LLM pretraining (Moonlight 3B/16B MoE, 5.7T tokens) do not guarantee identical wall-clock speedups on bandwidth-starved clusters or non-matrix 1D parameters.
