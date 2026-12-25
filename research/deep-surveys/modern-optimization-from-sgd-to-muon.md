# Matrix-Orthogonalized Momentum (Muon) Doubles Training Efficiency Over Diagonal AdamW

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (SHA-256: `e81dd06f3d487d143c1d1398b90846f6ace97b2724dee9c9f5779e0aeca61781`, `inspection_scope: complete_source_read`; Ch. 9 Optimization Algorithms: 9.1 Landscapes and Gradient Descent, 9.2 SGD, 9.4 Momentum, 9.5 Adam and AdamW, 9.6 Muon, 9.7 Schedules, 9.8 Batch Size, 9.9 Scaling Up).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2502-16982-muon-scalable.txt` (*Muon Scales for Large-Model Training*, Liu et al., 2025; SHA-256 `fc356c6e3d99...`).
- **Dominant Fundamental Limit:** `boundary_constraint` (ill-conditioned curvature valleys and matrix operator-norm step geometry).

---

## Why Do Diagonal Coordinate Optimizers Stall on Coupled Weight Matrices—and How Does Matrix Orthogonalization Fix It?

Neural network loss landscapes are severely stretched: curvature along one direction can be orders of magnitude steeper than along another (`Ch. 9.1–9.3`).

1. **SGD & Momentum (`Ch. 9.2, 9.4`):**
   Plain gradient descent takes steps proportional to raw slope, oscillating across narrow ravine walls while crawling along the flat valley floor. Momentum averages past gradients to cancel opposing oscillations and build speed along consistent directions.
2. **Adam and Decoupled Weight Decay (`Ch. 9.5`):**
   Adam rescales each scalar weight individually by the running root-mean-square of its past gradients, equalizing coordinate-wise step sizes. AdamW decouples weight decay from the adaptive denominator so regularization shrinks weights uniformly rather than unevenly.
3. **From Scalar Coordinates to Coupled Weight Matrices — Muon (`Ch. 9.6` & `arXiv:2502.16982`):**
   Diagonal preconditioners like AdamW ignore correlations between rows and columns of a weight matrix $W$. Muon treats each 2D weight layer as a matrix and orthogonalizes its momentum update via fast Newton-Schulz iterations, equalizing step size across *all singular directions* (steepest descent under spectral/nuclear-norm geometry).
4. **Scaling Muon to Frontier Models (`arXiv:2502.16982`):**
   Liu et al. identify two exact requirements to make Muon scale without tedious per-scale retuning:
   - Adding explicit weight decay, and
   - Carefully matching per-weight RMS update scale across matrix shapes.
   In their scaling-law experiments, Muon achieves roughly **2x computational efficiency compared to AdamW** at compute-optimal training. Using distributed memory-optimal Muon, they train **Moonlight** (a 3B-active / 16B-total weight sparse-routed model) on **5.7T words**, advancing the training-FLOP Pareto frontier.

---

## Three-Lens Triangulation

- **Academia Signal:** Non-Euclidean steepest descent connects optimizer choice to norm geometry: SGD uses $\ell_2$, SignSGD/Adam approximate $\ell_\infty$, and Muon approximates spectral/nuclear matrix geometry, preventing dominant singular vectors from drowning out subtle feature directions.
- **Industrial Lab Signal:** `arXiv:2502.16982` demonstrates that matrix orthogonalization works at scale: with weight decay and RMS update-scale matching, Muon cuts training FLOPs by ~2x over AdamW across multi-trillion-word runs.
- **Industry Production Reality:** Adopting a new optimizer in production clusters hinges on memory and communication overhead. Heavy second-order preconditioners fail when they inflate optimizer-state off-chip main memory or block distributed all-gather; Muon succeeds in production only because Newton-Schulz uses matrix multiplies on momentum without storing full second-order covariance matrices.
- **Gap Diagnosis:** Textbook optimization treats weights as a flat vector of independent scalars; real deep networks are compositions of linear maps whose singular-value spread governs training speed, yet matrix-aware updates only pay off when their distributed state and communication stay lean.

---

## Observable Disproof Test

Construct an ill-conditioned matrix regression problem $L(W) = \frac{1}{2}\|A W - B\|_F^2$ where the singular values of $A$ span 3+ orders of magnitude. Compare SGD, AdamW, and Newton-Schulz-orthogonalized Muon at matched step budgets. If orthogonalizing the momentum matrix did *not* equalize progress across small and large singular directions (reducing loss faster than diagonal preconditioning on strongly coupled non-diagonal curvature), the matrix-geometry explanation would be falsified.
