---

<!-- Slide 1 -->

Core Thesis · Slide 01

# Five Physical and Information Limits Govern Deep Learning From 30-Layer Backprop to 50T Served Words

`review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

Eight verified labs from *Dive into Deep Learning (D2L, 2nd Edition)* and frontier research show how signal stability, optimizer geometry, memory wires, state capacity, serving interference, reward alignment, flow curvature, and lifecycle scaling all obey five core limits.

## Why Do Textbook Equations Break When Models Scale to Real Hardware and Deployment?
- **Signal Gain (`lab01`):** A 15% per-layer gain error across 30 layers creates an **8,677x** spread (`0.007631` vs `66.212`); identity skips hold gain at `2.9327`.
- **Memory Wires (`lab03`, `lab05`):** MLA cuts 16K key-value reads **28.44x** (`34.36 GB` → `1.208 GB`), and disaggregated pools cut `p95` decode latency **7.67x** (`138 ms` → `18 ms`).
- **State Capacity (`lab04`):** Fixed `d=16` matrix states drop to `0.269` recall at `N=64` pairs while exact attention holds `1.0`.
- **Proxy Traps (`lab06`, `lab08`):** mismatch anchoring stops true utility from crashing to `-0.400`, and `2x`-smaller overtraining cuts `50T`-word lifecycle compute by **45.5%**.

---

<!-- Slide 2 -->

Five Limits · Slide 02

## Five Physical and Mathematical Limits Govern All Eight Labs

Every mechanism in this repository removes or tightens one of five fundamental limits.

### The Five Constraints
- **1. `feedback_or_delay` (`lab01`):** Multiplied per-layer gains shrink or blow up backward signals exponentially with depth.
- **2. `boundary_constraint` (`lab02`):** Stretched `10,000x` curvature valleys stall diagonal rescaling unless momentum is orthogonalized across singular directions.
- **3. `waiting_or_movement` (`lab03`, `lab05`):** Slow chip memory wires and mixed prefill-decode batches stall word generation until state is compressed and pools are split.
- **4. `information` & `sample_support` (`lab04`, `lab07`):** Fixed-size states cannot hold unbounded verbatim facts, and curved paths incur integration drift in few steps.
- **5. `incentive_or_proxy_gap` (`lab06`, `lab08`):** Unconstrained proxy rewards and training-only FLOP laws optimize the wrong target for real deployment.

---

<!-- Slide 3 -->

Mechanism 01 · Gradient Flow · Slide 03

## Identity Skip Paths Prevent Exponential Signal Collapse Across 30 Layers

Why a 15% per-layer gain error collapses or blows up learning—and how identity skips fix it.

### Exact Mechanism (`lab01`)
- Plain 30-layer networks multiply gains: `0.85^30` collapses backward signal norm to **0.007631**, while `1.15^30` blows it up to **66.212** (**8,677x** spread).
- Identity skip paths ($x_{k+1} = x_k + f_k(x_k)$) with $1/\sqrt{L}$ branch scaling add an identity term to the backward sensitivity matrix, holding 30-layer norm at **2.9327**.

### Disproof Test
Remove skip paths and normalization on a 30-layer stack with $c = 0.85$ or $1.15$: if update norms stayed flat with depth, the multiplicative-gain explanation would be falsified.

---

<!-- Slide 4 -->

Mechanism 02 · Optimization · Slide 04

## Matrix-Orthogonalized Momentum (Muon) Beats Diagonal AdamW on Stretched Valleys

Why diagonal coordinate optimizers stall on coupled weight matrices—and how Newton-Schulz orthogonalization equalizes progress.

### Exact Mechanism (`lab02`)
- On a `10,000`-condition-number matrix task over `120` steps:
  - **SGD:** loss **0.15224**, weight error **1.4153**
  - **AdamW:** loss **0.04377**, weight error **2.8107**
  - **Muon:** loss **0.0082**, weight error **1.0098**
- Orthogonalizing momentum equalizes step sizes across all singular directions instead of rescaling scalar coordinates independently.

### Disproof Test
Run SGD, AdamW, and Muon on a rotated `10,000`-condition matrix problem: if orthogonalization did not cut loss and weight error below AdamW, the matrix-geometry explanation would be falsified.

---

<!-- Slide 5 -->

Mechanism 03 · Memory Bandwidth · Slide 05

## Compressed Past Lists Cut key-value-Cache Movement 28.44x at 16K Context

Why fast chips stall reading past-word lists—and how latent compression lifts the memory-bandwidth ceiling.

### Exact Mechanism (`lab03`)
- At `16,384` context words across `64` layers:
  - **MHA:** **34.36 GB** moved/word → **97.5** words/sec max
  - **GQA:** **4.295 GB** moved/word → **780.0** words/sec max
  - **MLA:** **1.208 GB** moved/word (**28.44x** smaller) → **2,773.3** words/sec max

### Disproof Test
Measure decode words/sec under a fixed memory-bandwidth ceiling: if shrinking saved key-value bytes did not raise decode speed proportionally, the movement-wall explanation would be falsified.

---

<!-- Slide 6 -->

Mechanism 04 · Recurrent Capacity · Slide 06

## Fixed-Size State Matrices Hit an Information Ceiling Beyond Capacity

Why a fixed-size recurrent state saves memory yet cannot replace full-history attention for exact copying.

### Exact Mechanism (`lab04`)
- With state dimension `d = 16`:
  - At `N = 8` pairs: Delta-Rule erasure (**0.8823** cosine) beats additive state (**0.8628**).
  - At `N = 16` pairs: Delta-Rule drops to **0.7123**.
  - At `N = 64` pairs (`N >> d`): Delta-Rule falls to **0.269** and additive to **0.4627**, while exact attention lookup stays at **1.0**.

### Disproof Test
Scale distinct stored pairs $N \gg d$: if a fixed-size state recalled unseen pairs accurately without interference, the information ceiling would be falsified.

---

<!-- Slide 7 -->

Mechanism 05 · Serving Pools · Slide 07

## Disaggregating Prefill and Decode Pools Cuts Tail Latency 7.67x

Why mixing prompt reading and reply writing on the same chip spikes tail latency—and how splitting pools fixes it.

### Exact Mechanism (`lab05`)
- **Colocated:** `120 ms` prefills stall `18 ms` decode steps, spiking `p95` TPOT to **138.0 ms** (`83.3%` SLO pass vs `35.0 ms` target).
- **Disaggregated:** Pays a one-time `12 ms` key-value handoff on TTFT (**132.0 ms** <= `250.0 ms` SLO) while cutting `p95` TPOT **7.67x** to **18.0 ms** (**100.0%** SLO pass).

### Disproof Test
Compare colocated batching vs. split pools with explicit key-value transfer delay: if splitting pools did not remove tail TPOT spikes, the phase-interference explanation would be falsified.

---

<!-- Slide 8 -->

Mechanism 06 · Alignment Leash · Slide 08

## mismatch Anchoring Stops Proxy Reward Hacking From Crashing True Utility

Why pushing an imperfect proxy score higher ruins real quality—and how a mismatch leash stops the collapse.

### Exact Mechanism (`lab06`)
- Reference policy true utility: **0.684**.
- **Unconstrained (`beta = 0`):** Policy exploits a rare loophole, driving proxy reward to **1.35** while true utility crashes to **-0.400**.
- **mismatch-Anchored (`beta = 0.35`):** Contains loophole probability at **0.0544**, lifting true utility to **0.758** (proxy **0.8224**).

### Disproof Test
Sweep $\beta$ from `0` to `1.0` with a spurious proxy bonus: if $\beta = 0$ did not crash true utility while $\beta > 0$ restored it, the proxy-gap explanation would be falsified.

---

<!-- Slide 9 -->

Mechanism 07 · Flow Transport · Slide 09

## Straight-Line Velocity Paths Eliminate Few-Step Integration Error

Why direct score matching fails in empty space—and how straight velocity paths cut sampling from 32 steps to 2.

### Exact Mechanism (`lab07`)
- **Curved Path:** Coarse Euler integration incurs **6.7672** error at `2` steps and **3.3836** at `4` steps, still leaving **0.4229** error at `32` steps.
- **Straight Flow Path:** Eliminates curvature discretization error to **0.0** at both `2` steps and `4` steps.

### Disproof Test
Integrate curved vs. straight velocity fields at `2` and `4` Euler steps: if straightening did not collapse low-step error, the curvature explanation would be falsified.

---

<!-- Slide 10 -->

Mechanism 08 · Lifecycle Scaling · Slide 10

## Inference-Aware Overtraining Slashes Lifecycle Compute 45.5%

Why minimizing training FLOPs alone wastes lifecycle compute—and why timestamped evals expose benchmark leakage.

### Exact Mechanism (`lab08`)
- At matched validation loss **2.005**:
  - **Chinchilla-balanced:** `14.6B` weights trained on `1,141.7B` words.
  - **Overtrained (`2x` smaller):** `7.3B` weights trained on `2,758.4B` words (`377.9` words/weight) costs **1.208x** more training FLOPs, yet slashes total train+serve FLOPs by **45.5%** across `50T` served words.

### Disproof Test
Sum training ($6ND$) and serving ($2NT_{\text{infer}}$) FLOPs at `50T` served words: if high serving volume did not flip total cost in favor of the smaller overtrained model, the lifecycle-proxy explanation would be falsified.
