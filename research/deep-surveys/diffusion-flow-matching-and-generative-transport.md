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
