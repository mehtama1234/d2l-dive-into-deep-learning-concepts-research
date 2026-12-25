# Tiled On-Chip Attention and Compressed Past Lists Break the Memory-Bandwidth Wall

- **review_status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Course Sources:**
  - `raw-material/resources/fetched/d2l-part2-advanced-toc.txt` (SHA-256: `e81dd06f3d487d143c1d1398b90846f6ace97b2724dee9c9f5779e0aeca61781`, `inspection_scope: complete_source_read`; Ch. 10 Attention Mechanisms: 10.1–10.7; Ch. 11 Attention Models at Scale: 11.1–11.7 including Decoder-Only GPT, The key-value Cache and Cache Reduction, ViT, Scaling Laws, Sparse Specialist Routing).
- **Pinned Frontier Sources:**
  - `raw-material/frontier-sources/arxiv-2407-08608-flashattention3.txt` (shah et al., 2024; SHA-256 `5659bd5c29ec...`).
  - `raw-material/frontier-sources/arxiv-2603-05451-flashattention4.txt` (Zadouri et al., 2026; SHA-256 `769fa79c0e7d...`).
  - `raw-material/frontier-sources/arxiv-2412-19437-deepseek-v3.txt` (*DeepSeek-V3 Technical Report*, DeepSeek-AI, 2024/2025; SHA-256 `a070a360aaa6...`).
- **Dominant Fundamental Limit:** `waiting_or_movement` (off-chip main memory memory-bandwidth wall from attention score matrices and step-by-step key-value-cache reads).

---

## Why Do Fast Graphics Chips Sit Idle While Generating One Word at a Time—and How Do Tiled Attention and Compressed Past Lists Fix It?

Scaled dot-product attention (`Ch. 10.1–10.3`) lets every word dynamically retrieve information from any earlier word via query-key similarity weights. That flexibility comes with two hardware-level movement costs (`Ch. 10.5`, `Ch. 11.3`):

1. **Quadratic Score Materialization During Training/Prefill:**
   Standard attention writes the $L \times L$ score and softmax matrices to slow GPU high-bandwidth memory (off-chip main memory) and reads them back. Tiled IO-aware attention keeps tiles in fast on-chip on-chip fast memory so off-chip main memory data movement scales linearly with $L$.
   - **`arXiv:2407.08608`** exploits Hopper H100 asynchrony (warp specialization, overlapping matmul with softmax, and FP8 block rounding with incoherent processing) to lift utilization from 35% up to **740 TFLOPs/s (75% utilization) in FP16** (1.5–2.0x speedup) and **~1.2 PFLOPs/s in FP8** with **2.6x lower numerical error** than baseline FP8 attention.
   - **`arXiv:2603.05451`** co-designs for Blackwell B200 asymmetric hardware scaling (where matrix-math FLOPs doubled faster than shared-memory bandwidth and exponential units) using asynchronous MMA, larger tiles, software-emulated exponentials, and 2-CTA MMA, reaching **1613 TFLOPs/s (71% utilization) in BF16** (up to 1.3x over cuDNN 9.13 and 2.7x over Triton).
2. **Linear-in-Context key-value-Cache Movement During Decode (`Ch. 11.3`):**
   Generating word $t$ requires reading the cached Key and Value tables for all $t-1$ prior words from off-chip main memory. As context length and batch size grow, key-value-cache bytes swamp off-chip main memory capacity and bandwidth.
3. **Latent key-value Compression & Sparse Specialist Routing (`Ch. 11.7` & `arXiv:2412.19437`):**
   **DeepSeek-V3** pairs **Multi-head Latent Attention (MLA)**—which compresses keys and values into a compact low-rank latent vector before caching—with **DeepSeek sparse specialist routing** (**671B total weights, only 37B activated per word**) and **auxiliary-loss-free load balancing** plus multi-word prediction. Trained on **14.8T words**, full training required **2.788M H800 GPU hours** with zero irrecoverable loss spikes or rollbacks.

---

## Three-Lens Triangulation

- **Academia Signal:** Attention gives direct $O(1)$-hop content-based routing across the whole sequence, avoiding recurrent bottlenecks, but pays $O(L^2)$ pairwise compute and $O(L)$ key-value state growth.
- **Industrial Lab Signal:** Frontier labs attack data movement on two fronts simultaneously: hardware-pipelined GPU routines (`arXiv:2407.08608`, `arXiv:2603.05451`) to eliminate intermediate off-chip main memory round-trips, and architectural compression (GQA, MLA, sparse specialist layers) to shrink bytes moved per generated word.
- **Industry Production Reality:** At serving time, step-by-step decoding has tiny arithmetic intensity (one query vector per sequence per step), so GPUs spend most cycles waiting on off-chip main memory reads of weights and key-value caches rather than doing math.
- **Gap Diagnosis:** Naive FLOP counting predicts that small-batch decoding should be fast; in real silicon, memory-bandwidth waiting dominates until key-value-cache footprint and active weight bytes per word are compressed.

---

## Observable Disproof Test

Measure bytes moved from off-chip main memory per generated word across context lengths $L \in [512, 32768]$ for standard Multi-Head Attention (MHA), Grouped-Query Attention (GQA), and low-rank Latent Attention (MLA) under a fixed off-chip main memory bandwidth ceiling. If shrinking key-value-cache bytes per word did *not* increase achievable decode words/sec proportionally in the memory-bound regime, the waiting/movement explanation would be falsified.
