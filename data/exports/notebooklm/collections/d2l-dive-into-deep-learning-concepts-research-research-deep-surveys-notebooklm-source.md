# d2l-dive-into-deep-learning-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 8

## Source: `research/deep-surveys/attention-kv-cache-and-transformers.md`

# Attention Mechanisms, Transformers, KV-Cache Compression & Mixture of Experts

- **Pinned Course Sources:**
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (Ch. 10 Attention Mechanisms: 10.1–10.7; Ch. 11 Transformers at Scale: 11.1–11.7 including Decoder-Only GPT, The KV Cache and Cache Reduction, ViT, Scaling Laws, MoE).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2407-08608-flashattention3.txt` (*FlashAttention-3*, Shah et al., 2024; SHA-256 `5659bd5c29ec...`).
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (*FlashAttention-4*, Zadouri et al., 2026; SHA-256 `769fa79c0e7d...`).
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, DeepSeek-AI, 2024/2025; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (HBM memory-bandwidth wall from attention score matrices and autoregressive KV-cache reads).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Scaled dot-product attention (`Ch. 10.1–10.3`) lets every token dynamically retrieve information from any earlier token via query-key similarity weights. That flexibility comes with two hardware-level movement costs (`Ch. 10.5`, `Ch. 11.3`):

1. **Quadratic Score Materialization During Training/Prefill:**
   Standard attention writes the $L \times L$ score and softmax matrices to slow GPU high-bandwidth memory (HBM) and reads them back. Tiled IO-aware attention keeps tiles in fast on-chip SRAM so HBM traffic scales linearly with $L$.
   - **FlashAttention-3 (`arXiv:2407.08608`)** exploits Hopper H100 asynchrony (warp specialization, overlapping matmul with softmax, and FP8 block quantization with incoherent processing) to lift utilization from FlashAttention-2's 35% up to **740 TFLOPs/s (75% utilization) in FP16** (1.5–2.0x speedup) and **~1.2 PFLOPs/s in FP8** with **2.6x lower numerical error** than baseline FP8 attention.
   - **FlashAttention-4 (`arXiv:2603.05451`)** co-designs for Blackwell B200 asymmetric hardware scaling (where tensor-core FLOPs doubled faster than shared-memory bandwidth and exponential units) using asynchronous MMA, larger tiles, software-emulated exponentials, and 2-CTA MMA, reaching **1613 TFLOPs/s (71% utilization) in BF16** (up to 1.3x over cuDNN 9.13 and 2.7x over Triton).
2. **Linear-in-Context KV-Cache Traffic During Decode (`Ch. 11.3`):**
   Generating token $t$ requires reading the cached Key and Value tensors for all $t-1$ prior tokens from HBM. As context length and batch size grow, KV-cache bytes swamp HBM capacity and bandwidth.
3. **Latent KV Compression & Sparse MoE (`Ch. 11.7` & `arXiv:2412.19437`):**
   **DeepSeek-V3** pairs **Multi-head Latent Attention (MLA)**—which compresses keys and values into a compact low-rank latent vector before caching—with **DeepSeekMoE** (**671B total parameters, only 37B activated per token**) and **auxiliary-loss-free load balancing** plus multi-token prediction. Trained on **14.8T tokens**, full training required **2.788M H800 GPU hours** with zero irrecoverable loss spikes or rollbacks.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Attention gives direct $O(1)$-hop content-based routing across the whole sequence, avoiding recurrent bottlenecks, but pays $O(L^2)$ pairwise compute and $O(L)$ KV state growth.
- **Industrial Lab Signal:** Frontier labs attack data movement on two fronts simultaneously: hardware-pipelined kernels (FlashAttention-3/4) to eliminate intermediate HBM round-trips, and architectural compression (GQA, MLA, sparse MoE) to shrink bytes moved per generated token.
- **Industry Production Reality:** At serving time, autoregressive decoding has tiny arithmetic intensity (one query vector per sequence per step), so GPUs spend most cycles waiting on HBM reads of weights and KV caches rather than doing math.
- **Gap Diagnosis:** Naive FLOP counting predicts that small-batch decoding should be fast; in real silicon, memory-bandwidth waiting dominates until KV-cache footprint and active parameter bytes per token are compressed.

---

## 3. Observable Disproof Test

Measure bytes moved from HBM per generated token across context lengths $L \in [512, 32768]$ for standard Multi-Head Attention (MHA), Grouped-Query Attention (GQA), and low-rank Latent Attention (MLA) under a fixed HBM bandwidth ceiling. If shrinking KV-cache bytes per token did *not* increase achievable decode tokens/sec proportionally in the 

## Source: `research/deep-surveys/data-curation-inference-aware-scaling-and-contamination-free-eval.md`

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

Compare total lifecycle FLOPs (training $6 N D$ plus serving $2 N T_{\text{infer}

## Source: `research/deep-surveys/diffusion-flow-matching-and-generative-transport.md`

# Score-Based Diffusion, Flow Matching & Few-Step Generative Sampling

- **Pinned Course Sources:**
  - `raw-material/extracted/part3-advanced-pytorch.txt` (Ch. 16 Generative Adversarial Networks; Ch. 17 Diffusion and Flow Matching: Denoising & the Score, Gaussian Paths, Sampling by Integration, Latent Diffusion & Transformers, Few-Step Generation, Discrete Diffusion, pp. 941–945+).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (Ch. 16–17 complete 2nd-edition outline).
- **Dominant Fundamental Limit:** `sample_support` (score estimation fails in empty, zero-density off-manifold regions unless noise paths bridge the support gap).

---

## 1. First-Principles Mechanism (Course Synthesis)

Generating high-dimensional images, audio, or trajectories requires moving random noise onto a thin, complex data manifold (`Ch. 16–17`, `part3-advanced-pytorch.txt` pp. 941–945):

1. **Why Direct Score Estimation & GANs Struggle (`Ch. 16.1–16.4`, `Ch. 17.1`):**
   GANs train a generator and discriminator in a brittle min-max game prone to mode collapse. Meanwhile, directly learning the gradient of log-density (the **score** $\nabla_x \log p(x)$) on clean data fails almost everywhere in ambient space, because real data occupies a tiny low-dimensional manifold surrounded by empty zero-density space with zero sample support.
2. **Bridging Empty Space with Gaussian Paths (`Ch. 17.2`):**
   Diffusion and Flow Matching construct a continuous family of noisy distributions connecting pure Gaussian noise ($t=1$) to clean data ($t=0$). Adding graded noise fills empty ambient space with nonzero density so a denoising network or velocity predictor $v_\theta(x_t, t)$ receives clean supervised targets everywhere.
3. **Sampling by Integration & Straight-Line Transport (`Ch. 17.3, 17.6–17.8`):**
   Generating a sample integrates the learned probability-flow ODE or reverse SDE from noise back to data. Curved diffusion trajectories require dozens of small Euler/Heun solver steps to avoid discretization drift; **straight-line Flow Matching** paths reduce curvature so far fewer integration steps preserve accuracy, and **few-step distillation** collapses multi-step integration into 1–4 forward passes.
4. **Latent Diffusion Transformers (DiT) & Discrete Diffusion (`Ch. 17.7, 17.9`):**
   Compressing pixels into a compact autoencoder latent space slashes per-step compute, while Transformer backbones scale cleanly with compute and extend to discrete token diffusion.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Manifold-support geometry explains why single-scale score matching fails off-manifold and why multi-scale Gaussian perturbation (diffusion) or conditional velocity regression (flow matching) turns an ill-posed density problem into stable supervised regression.
- **Industrial Lab Signal:** Frontier image and video generators have converged on Latent Diffusion Transformers (DiT) trained with straight-path Flow Matching objectives and distilled into few-step samplers.
- **Industry Production Reality:** Every extra ODE/SDE integration step multiplies serving GPU latency and cost linearly; production creative tools must aggressively trade step count, classifier-free guidance overhead, and latent-compression artifacts against interactive latency budgets.
- **Gap Diagnosis:** Diffusion/flow replaces GAN training instability with stable multi-noise supervision, but shifts the hard bottleneck to inference-time numerical integration—where trajectory curvature determines how few steps can reach the target manifold without blur or drift.

---

## 3. Observable Disproof Test

Integrate a 1D/2D bimodal target distribution from Gaussian noise using (a) a curved variance-preserving path vs. (b) a straight-line flow-matching velocity field at coarse step budgets ($N = 2, 4, 8, 32$ Euler steps). If straightening the transport path did *not* sharply lower discretization error at low step counts ($N = 2, 4$) relative to a curved path, the transport-curvature explanation would be falsified.

## Source: `research/deep-surveys/gradient-flow-and-inductive-bias.md`

# Gradient Flow, Residual Connections, Normalization & Inductive Bias

- **Pinned Course Sources:**
  - `raw-material/extracted/part1-basics-pytorch.txt` (612 pages; Ch. 1–7: Preliminaries, Linear Regression/Classification, MLPs, Backpropagation & Numerical Stability pp. 205–292, Convolutions & Modern Convnets pp. 403–439).
  - `raw-material/resources/fetched/d2l-part1-basics-toc.txt` (Ch. 1–7 official 2nd-edition outline).
- **Dominant Fundamental Limit:** `feedback_or_delay` (learning-signal shrinkage or blow-up across stacked nonlinear layers).

---

## 1. First-Principles Mechanism (Course Synthesis)

A deep neural network composes many parameterized transformations $x_{k+1} = g_k(x_k)$. During training, automatic differentiation (`Ch. 1.5`) and backpropagation (`Ch. 4.3`) compute parameter updates by multiplying local Jacobians backward from the loss to the earliest layers.

1. **The Multiplicative Gain Trap (`Ch. 4.4`, `Ch. 5.3`, pp. 205, 289):**
   If each layer multiplies activation variance or gradient norm by a factor $c \neq 1$, then across $L$ layers the signal scales as $c^L$. Even a mild mismatch ($c = 0.8$ or $c = 1.25$) drives the learning signal to numerical underflow or overflow over tens of layers.
2. **Identity Skip Pathways (`Ch. 7.4`, p. 289, p. 439):**
   Residual blocks rewrite each layer as $x_{k+1} = x_k + f_k(x_k)$. As derived in `part1-basics-pytorch.txt` (p. 289, Sec. 5.3 Initialization), when the residual branch $f_k(x_k)$ is zero-mean and uncorrelated with the skip signal $x_k$, mean squares add rather than multiply, and the backward Jacobian contains an explicit identity term $I + \partial f_k / \partial x_k$. Gradients can reach early layers directly without passing through every nonlinearity.
3. **Normalization Layers (`Ch. 7.3`, pp. 284–285, 428):**
   Batch Normalization and Layer/RMS Normalization re-center and re-scale intermediate activations at every block, bounding internal variance regardless of upstream weight drift.
4. **Inductive Bias via Convolutions & ConvNeXt (`Ch. 6–7`, pp. 403, 436):**
   Replacing dense pixel-to-hidden weights with shared local kernels enforces translation equivariance and spatial locality, drastically reducing sample requirements on images. Modernizing ResNets into ConvNeXt (`Ch. 7.7`) shows that macro design (depthwise separable kernels, larger receptive fields, LayerNorm, inverted bottlenecks, and modern training recipes) matters as much as attention vs. convolution.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Mean-field signal-propagation theory and residual Jacobian analysis establish that trainable depth requires unit forward/backward variance gain; skip connections turn a multiplicative product of matrices into an additive perturbation around the identity.
- **Industrial Lab Signal:** Modern frontier backbones standardize on Pre-Norm residual blocks (RMSNorm before sublayers) and residual branch scaling ($1/\sqrt{2L}$), allowing 50–100+ layer networks to train stably from scratch without hand-tuned per-layer schedules.
- **Industry Production Reality:** In real BF16/FP8 training clusters, activation outliers, small-microbatch BatchNorm statistics, and unscaled residual accumulation still trigger sudden loss spikes and NaN divergence, costing expensive checkpoint rollbacks.
- **Gap Diagnosis:** Introductory backprop treats derivatives as exact real numbers; production deep learning succeeds only when architecture (skips + normalization + initialization) actively constrains both floating-point dynamic range and backward feedback attenuation.

---

## 3. Observable Disproof Test

Take a 30-layer MLP/ResNet on a synthetic regression task. Compare (a) a plain deep stack with slightly mis-scaled initialization ($c = 0.85$ or $1.15$) and no skips/normalization against (b) a Pre-Norm residual stack with scaled branches. If removing skip connections and normalization did *not* cause early-layer gradient norms to vanish or explode exponentially with depth $L$, the multiplicative-gain explanation would be falsified.

## Source: `research/deep-surveys/hardware-roofline-sharding-and-disaggregated-serving.md`

# GPU Roofline, Distributed State Sharding & Disaggregated Prefill-Decode Serving

- **Pinned Course Sources:**
  - `raw-material/extracted/part3-advanced-pytorch.txt` (Ch. 13 Computational Performance: The Performance Model, Hardware, Memory & Precision, Multi-GPU, Data Parallelism, Sharding the Training State, pp. 407–411+).
  - `raw-material/resources/fetched/d2l-part3-language-models-toc.txt` (Ch. 22 Systems and Hardware for Language Models: Accelerator Design, Kernels/Tiles/Fusion, Training/Prefill/Decode Workloads, Memory & Storage Tiers, Scale-Up/Scale-Out Networks, Collectives, Energy/Power/Cost).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2401-09670-distserve.txt` (*DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving*, Zhong et al., OSDI 2024; SHA-256 `20cc36cc33a5...`).
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (*FlashAttention-4*, Zadouri et al., 2026; SHA-256 `769fa79c0e7d...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (HBM bandwidth, inter-GPU communication latency, and prefill-decode resource interference).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Deep learning systems speed is governed not by peak FLOPs alone, but by the **roofline** ratio of arithmetic operations performed per byte moved across memory and network tiers (`Ch. 13.1–13.4`, `Ch. 22.1–22.4`):

1. **Kernel Fusion & Asymmetric Hardware Scaling (`Ch. 13.3`, `Ch. 22.2`, `arXiv:2603.05451`):**
   Unfused elementwise operations read and write full tensors to HBM for every trivial step. Fusing operations in on-chip SRAM keeps arithmetic intensity high. As `arXiv:2603.05451` highlights for Blackwell B200 GPUs, tensor-core throughput doubled faster than shared-memory bandwidth and exponential units, forcing kernel co-design to minimize non-matmul stalls and memory traffic.
2. **Sharding the Training State (`Ch. 13.5–13.7`):**
   Replicating parameters, gradients, and Adam/AdamW optimizer moments across every GPU wastes memory proportionally to cluster size. Sharding optimizer states, gradients, and parameters (ZeRO/FSDP) partitions memory across $N$ GPUs and overlaps all-gather / reduce-scatter collectives with forward-backward compute.
3. **Prefill vs. Decode Phase Conflict & Disaggregation (`Ch. 22.3`, `arXiv:2401.09670`):**
   LLM serving splits into two opposite regimes:
   - **Prefill** processes the whole prompt in parallel (high arithmetic intensity, compute-bound, sets Time-to-First-Token / TTFT).
   - **Decode** generates one token at a time per request (tiny arithmetic intensity, memory-bandwidth-bound, sets Time-per-Output-Token / TPOT).
   Colocating both on the same GPU batch causes heavy **prefill-decoding interference** and couples parallelism plans. **DistServe (`arXiv:2401.09670`)** assigns prefill and decode to separate GPU pools with phase-specific parallelism and bandwidth-aware placement, serving up to **7.4x more requests** or **12.6x tighter SLOs** while keeping **>90% of requests** within latency constraints.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Roofline modeling and communication-avoiding collective analysis predict exactly when a workload shifts from compute-bound (large-batch GEMMs, prefill) to movement-bound (unfused ops, small-batch decode, straggler collectives).
- **Industrial Lab Signal:** `arXiv:2401.09670` (DistServe) proves that decoupling prefill and decode pools unlocks dramatic goodput gains under joint TTFT + TPOT SLOs, while `arXiv:2603.05451` shows modern kernel engineering must explicitly co-design for asymmetric silicon scaling.
- **Industry Production Reality:** Production inference clusters face strict per-request tail-latency SLOs, limited inter-node KV-cache transfer bandwidth, and hard data-center power/energy ceilings (`Ch. 22.8`). Mixing long-prompt prefills into interactive decode batches causes visible streaming stutters unless disaggregated.
- **Gap Diagnosis:** Treating GPU FLOPs as a fungible pool hides phase interference and memory movement; real serving goodput rises only when compute-heavy prefills and bandwidth-heavy decodes get separate, right-sized hardware plans.

---

## 3. Observable Disproof Test

Simulate a serving cluster with mixed prompt-prefill and token-decode arrivals under strict TTFT and TPOT SLOs, comparing colocated batching against disaggregated prefill/decode GPU pools (including explicit KV-cache transfer latency). I

## Source: `research/deep-surveys/modern-optimization-from-sgd-to-muon.md`

# Modern Optimization from SGD & AdamW to Matrix-Orthogonalized Muon

- **Pinned Course Sources:**
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (Ch. 9 Optimization Algorithms: 9.1 Landscapes and Gradient Descent, 9.2 SGD, 9.4 Momentum, 9.5 Adam and AdamW, 9.6 Muon, 9.7 Schedules, 9.8 Batch Size, 9.9 Scaling Up).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2502-16982-muon-scalable.txt` (*Muon is Scalable for LLM Training*, Liu et al., 2025; SHA-256 `fc356c6e3d99...`).
- **Dominant Fundamental Limit:** `boundary_constraint` (ill-conditioned curvature valleys and matrix operator-norm step geometry).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Neural network loss landscapes are severely stretched: curvature along one direction can be orders of magnitude steeper than along another (`Ch. 9.1–9.3`).

1. **SGD & Momentum (`Ch. 9.2, 9.4`):**
   Plain gradient descent takes steps proportional to raw slope, oscillating across narrow ravine walls while crawling along the flat valley floor. Momentum averages past gradients to cancel opposing oscillations and build speed along consistent directions.
2. **Adam and Decoupled Weight Decay (`Ch. 9.5`):**
   Adam rescales each scalar parameter individually by the running root-mean-square of its past gradients, equalizing coordinate-wise step sizes. AdamW decouples weight decay from the adaptive denominator so regularization shrinks weights uniformly rather than unevenly.
3. **From Scalar Coordinates to Coupled Weight Matrices — Muon (`Ch. 9.6` & `arXiv:2502.16982`):**
   Diagonal preconditioners like AdamW ignore correlations between rows and columns of a weight matrix $W$. Muon treats each 2D weight layer as a matrix and orthogonalizes its momentum update via fast Newton-Schulz iterations, equalizing step size across *all singular directions* (steepest descent under spectral/nuclear-norm geometry).
4. **Scaling Muon to Frontier Models (`arXiv:2502.16982`):**
   Liu et al. identify two exact requirements to make Muon scale without tedious per-scale retuning:
   - Adding explicit weight decay, and
   - Carefully matching per-parameter RMS update scale across matrix shapes.
   In their scaling-law experiments, Muon achieves roughly **2x computational efficiency compared to AdamW** at compute-optimal training. Using distributed memory-optimal Muon, they train **Moonlight** (a 3B-active / 16B-total parameter MoE model) on **5.7T tokens**, advancing the training-FLOP Pareto frontier.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Non-Euclidean steepest descent connects optimizer choice to norm geometry: SGD uses $\ell_2$, SignSGD/Adam approximate $\ell_\infty$, and Muon approximates spectral/nuclear matrix geometry, preventing dominant singular vectors from drowning out subtle feature directions.
- **Industrial Lab Signal:** `arXiv:2502.16982` demonstrates that matrix orthogonalization is no longer a small-scale toy: with weight decay and RMS update-scale matching, Muon cuts training FLOPs by ~2x over AdamW at multi-trillion-token MoE scale.
- **Industry Production Reality:** Adopting a new optimizer in production clusters hinges on memory and communication overhead. Heavy second-order preconditioners fail when they inflate optimizer-state HBM or block distributed all-gather; Muon succeeds in production only because Newton-Schulz uses matrix multiplies on momentum without storing full second-order covariance matrices.
- **Gap Diagnosis:** Textbook optimization treats parameters as a flat vector of independent scalars; real deep networks are compositions of linear maps whose singular-value spread governs training speed, yet matrix-aware updates only pay off when their distributed state and communication stay lean.

---

## 3. Observable Disproof Test

Construct an ill-conditioned matrix regression problem $L(W) = \frac{1}{2}\|A W - B\|_F^2$ where the singular values of $A$ span 3+ orders of magnitude. Compare SGD, AdamW, and Newton-Schulz-orthogonalized Muon at matched step budgets. If orthogonalizing the momentum matrix did *not* equalize progress across small and large singular directions (reducing loss faster than diagonal preconditioning on strongly coupled non-diagonal curvature), the matrix-geometry explanation would be falsified.

## Source: `research/deep-surveys/reinforcement-learning-and-kl-regularized-alignment.md`

# Reinforcement Learning, Policy Gradients, Trust Regions & KL-Regularized Sequence Optimization

- **Pinned Course Sources:**
  - `raw-material/extracted/part3-advanced-pytorch.txt` (Ch. 14 Reinforcement Learning Foundations; Ch. 15 Deep Reinforcement Learning: Actor-Critic, Trust Regions & PPO, KL-Regularized Policy Optimization, Offline RL, RL for Sequence Generation, pp. 685–689+).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (Ch. 14–15 complete 2nd-edition outline).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, SFT + RL post-training stages; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (policy collapse and reward hacking when optimizing noisy proxy rewards without trust-region or KL anchors).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Supervised learning mimics static demonstrations; reinforcement learning (`Ch. 14–15`) updates a policy from scalar outcome feedback on its own actions, creating two coupled hazards:

1. **Variance & Distribution Collapse in Policy Gradients (`Ch. 14.7–14.8`, `Ch. 15.1–15.2`, pp. 685–689):**
   Because the policy generates its own training data, a single overly large gradient step can push the policy into a terrible region from which it never sees high-reward trajectories again. Subtracting a value baseline cuts gradient variance, while **Trust Regions / Proximal Policy Optimization (PPO)** clip policy probability ratios so each update stays inside a safe local neighborhood.
2. **KL-Regularized Policy Optimization for Sequence Generation (`Ch. 15.3, 15.8`):**
   When applying RL to language models (`arXiv:2412.19437` post-training), the true human utility is hard to measure directly. Systems instead optimize a learned reward model or heuristic proxy $R_{\text{proxy}}(y)$ minus a KL-divergence penalty $\beta \, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ anchoring the policy to a strong pretrained/SFT reference policy $\pi_{\text{ref}}$.
3. **Goodhart's Law / Proxy Over-Optimization:**
   When $\beta \to 0$ (no KL anchor), the policy aggressively exploits blind spots in $R_{\text{proxy}}$—producing bloated, sycophantic, or degenerate outputs whose proxy score climbs even as true task quality collapses. Adding verifiable rewards (unit tests, math checkers) shrinks the proxy gap on checkable domains, while $\beta > 0$ guards uncheckable stylistic and factual behavior.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Policy-gradient theory and KL-regularized control show that the exact optimal policy under a KL penalty is an exponentially reweighted tilt of $\pi_{\text{ref}}$, trading reward gain smoothly against divergence from the reference support.
- **Industrial Lab Signal:** Frontier pipelines (including DeepSeek-V3 SFT + RL post-training, `arXiv:2412.19437`) combine verifiable outcome rewards with KL-regularized policy optimization over token sequences to unlock multi-step reasoning without destroying base fluency.
- **Industry Production Reality:** Deployed preference-tuned models routinely suffer reward hacking—verbosity inflation, refusal over-triggering, or confident formatting tricks—whenever teams push RL optimization pressure past the fidelity of their reward model.
- **Gap Diagnosis:** Textbook MDPs hand the agent an exact environment reward; real post-training optimizes an imperfect proxy score, where excessive optimization pressure turns proxy errors into systematic policy failures unless bounded by KL regularization and verifiable checks.

---

## 3. Observable Disproof Test

Optimize a policy over candidate actions where the proxy reward equals the true reward plus a small spurious bonus on a rare "hack" action, sweeping KL penalty $\beta$ from $0$ to $1.0$. If removing the KL penalty ($\beta = 0$) did *not* cause proxy reward to rise while true reward collapses onto the hack action—and restoring moderate $\beta$ did *not* recover higher true reward—the proxy-gap explanation would be falsified.

## Source: `research/deep-surveys/state-space-models-and-hybrid-memory.md`

# State Space Models, Delta-Rule Matrix Memory & Hybrid Sequence Architectures

- **Pinned Course Sources:**
  - `raw-material/extracted/part1-basics-pytorch.txt` (Ch. 8 Recurrent Neural Networks & Backpropagation Through Time, pp. 575–577).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (Ch. 12 Modern Recurrent and State Space Models: 12.1 Gated RNNs, 12.3 Linear Recurrences & Parallel Scans, 12.4 State Space Models, 12.5 Selective SSMs, 12.6 Matrix-State Recurrences, 12.7 The Delta Rule, 12.8 Hybrid Architectures).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2402-01032-transformers-vs-ssm-copying.txt` (*Repeat After Me: Transformers are Better than State Space Models at Copying*, Jelassi et al., 2024; SHA-256 `3e5d41f38af9...`).
  - `raw-material/frontier-sources/arxiv-2603-15569-mamba3.txt` (*Mamba-3: Improved Sequence Modeling using State Space Principles*, ICLR 2026; SHA-256 `276c467addbb...`).
- **Dominant Fundamental Limit:** `information` (fixed-size recurrent state capacity vs. lossless associative recall).

---

## 1. First-Principles Mechanism (Course + Frontier Synthesis)

Classical RNNs (`Ch. 8.4–8.5`, `part1-basics-pytorch.txt` pp. 575–577) compress the entire past into a fixed-size vector $h_t$, giving $O(1)$ decode memory per step, but their nonlinear step-by-step recurrence prevents parallel training across time and suffers vanishing gradients over long horizons.

1. **Linear Recurrences & Parallel Prefix Scans (`Ch. 12.3–12.4`):**
   Making the hidden-state transition linear ($h_t = A_t h_{t-1} + B_t x_t$) turns sequence evolution into an associative operator computable in $O(\log L)$ parallel depth via prefix scans while retaining $O(1)$ recurrent decode state.
2. **Selectivity, Matrix States & The Delta Rule (`Ch. 12.5–12.7`):**
   Input-dependent gating (Selective SSMs / Mamba) lets the model decide what to remember or forget. Upgrading the state from a vector to an associative matrix $S_t$ and applying the **Delta Rule** ($S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$) actively overwrites stale key-value associations instead of merely adding noisy superpositions.
3. **The Hard Information Ceiling (`arXiv:2402.01032`):**
   Jelassi et al. prove theoretically that a 2-layer Transformer can copy strings of exponential length, whereas any Generalized State Space Model (GSSM) with a fixed-size latent state hits an inescapable information-theoretic ceiling once the bits required to copy exceed state capacity.
4. **Frontier Evolution — Mamba-3 & Hybrids (`Ch. 12.8` & `arXiv:2603.15569`):**
   **Mamba-3 (ICLR 2026)** introduces (1) a more expressive SSM discretization, (2) a **complex-valued state update rule** for richer state tracking, and (3) a **multi-input, multi-output (MIMO)** formulation that raises quality without increasing decode latency. At 1.5B scale, Mamba-3 improves downstream accuracy by **+0.6 pts** over Gated DeltaNet, with MIMO adding another **+1.2 pts** (**+1.8 pts total**), while matching Mamba-2 perplexity at **half the state size**. Even so, hybrid stacks interleave periodic Attention layers to handle exact verbatim lookup.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** `arXiv:2402.01032` establishes a sharp separation: fixed-size latent states cannot perform arbitrary-length verbatim copying or needle-in-a-haystack recall without growing state bits linearly with sequence length.
- **Industrial Lab Signal:** `arXiv:2603.15569` (Mamba-3) and Delta-Rule matrix recurrences substantially improve state tracking and perplexity per state byte, pushing recurrent models onto a stronger quality-vs-decode-cost frontier.
- **Industry Production Reality:** Pure SSMs eliminate KV-cache memory blow-up during long-context serving, but real enterprise workflows (RAG citation, code editing, exact ID lookup) break if a model cannot retrieve verbatim tokens—driving adoption of hybrid SSM+Attention architectures.
- **Gap Diagnosis:** Sub-quadratic recurrences solve the memory-bandwidth problem by compressing history into a finite sketch; whenever a task requires lossless random access to arbitrary earlier tokens, the information limit forces either larger state or interleaved attention.

---

## 3. Observable Disproof Test

Evaluate a fixed-capacity associative matrix memory (additive Hebbian vs. Delta-Rule overwrite) against an exact key-value store as the number of distinct stored pairs $N$ crosses the state dimension $d$. If a fixe
