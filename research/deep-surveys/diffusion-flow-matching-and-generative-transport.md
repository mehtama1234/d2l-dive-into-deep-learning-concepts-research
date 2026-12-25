# Straight-Line Velocity Paths Eliminate Few-Step Discretization Error

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/extracted/part3-advanced-pytorch.txt` (SHA-256: `2568653117bd4b1dc25ff40d440c081bb9f74812640d134af24b32ef19f18519`, `inspection_scope: selected_sections_read`; Ch. 16 Generative Adversarial Networks; Ch. 17 Diffusion and Flow Matching: Denoising & the Score, Gaussian Paths, Sampling by Integration, Latent Diffusion & Attention Backbones, Few-Step Generation, Discrete Diffusion, pp. 941–945+).
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (SHA-256: `e81dd06f3d487d143c1d1398b90846f6ace97b2724dee9c9f5779e0aeca61781`, `inspection_scope: complete_source_read`; Ch. 16–17 complete 2nd-edition outline).
- **Dominant Fundamental Limit:** `sample_support` (score estimation fails in empty, zero-density off-curved surface regions unless noise paths bridge the support gap).

---

## Why Does Direct Score Matching Fail in Empty Space—and How Do Straight Velocity Paths Cut Sampling From 32 Steps to 2?

Generating high-dimensional images, audio, or trajectories requires moving random noise onto a thin, complex data curved surface (`Ch. 16–17`, `part3-advanced-pytorch.txt` pp. 941–945):

1. **Why Direct Score Estimation & GANs Struggle (`Ch. 16.1–16.4`, `Ch. 17.1`):**
   GANs train a generator and discriminator in a brittle min-max game prone to mode collapse. Meanwhile, directly learning the gradient of log-density (the **score** $\nabla_x \log p(x)$) on clean data fails almost everywhere in ambient space, because real data occupies a tiny low-dimensional curved surface surrounded by empty zero-density space with zero sample support.
2. **Bridging Empty Space with Gaussian Paths (`Ch. 17.2`):**
   Diffusion and Flow Matching construct a continuous family of noisy distributions connecting pure Gaussian noise ($t=1$) to clean data ($t=0$). Adding graded noise fills empty ambient space with nonzero density so a denoising network or velocity predictor $v_\theta(x_t, t)$ receives clean supervised targets everywhere.
3. **Sampling by Integration & Straight-Line Transport (`Ch. 17.3, 17.6–17.8`):**
   Generating a sample integrates the learned probability-flow ODE or reverse SDE from noise back to data. Curved diffusion trajectories require dozens of small Euler/Heun solver steps to avoid discretization drift; **straight-line Flow Matching** paths reduce curvature so far fewer integration steps preserve accuracy, and **few-step trajectory compression** collapses multi-step integration into 1–4 forward passes.
4. **Latent Diffusion Attention Backbones (DiT) & Discrete Diffusion (`Ch. 17.7, 17.9`):**
   Compressing pixels into a compact autoencoder latent space slashes per-step compute, while attention-based backbones scale cleanly with compute and extend to discrete word diffusion.

---

## Three-Lens Triangulation

- **Academia Signal:** Curved surface-support geometry explains why single-scale score matching fails off-curved surface and why multi-scale Gaussian perturbation (diffusion) or conditional velocity regression (flow matching) turns an ill-posed density problem into stable supervised regression.
- **Industrial Lab Signal:** Frontier image and video generators have converged on Latent Diffusion Attention Backbones (DiT) trained with straight-path Flow Matching objectives and compressed into few-step samplers.
- **Industry Production Reality:** Every extra ODE/SDE integration step multiplies serving GPU latency and cost linearly; production creative tools must aggressively trade step count, classifier-free guidance overhead, and latent-compression artifacts against interactive latency budgets.
- **Gap Diagnosis:** Diffusion/flow replaces GAN training instability with stable multi-noise supervision, but shifts the hard bottleneck to inference-time numerical integration—where trajectory curvature determines how few steps can reach the target curved surface without blur or drift.

---

## Observable Disproof Test

Integrate a 1D/2D bimodal target distribution from Gaussian noise using (a) a curved variance-preserving path vs. (b) a straight-line flow-matching velocity field at coarse step budgets ($N = 2, 4, 8, 32$ Euler steps). If straightening the transport path did *not* sharply lower discretization error at low step counts ($N = 2, 4$) relative to a curved path, the transport-curvature explanation would be falsified.
