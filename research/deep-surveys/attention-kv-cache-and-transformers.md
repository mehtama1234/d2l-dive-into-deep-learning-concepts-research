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

Measure bytes moved from HBM per generated token across context lengths $L \in [512, 32768]$ for standard Multi-Head Attention (MHA), Grouped-Query Attention (GQA), and low-rank Latent Attention (MLA) under a fixed HBM bandwidth ceiling. If shrinking KV-cache bytes per token did *not* increase achievable decode tokens/sec proportionally in the memory-bound regime, the waiting/movement explanation would be falsified.
