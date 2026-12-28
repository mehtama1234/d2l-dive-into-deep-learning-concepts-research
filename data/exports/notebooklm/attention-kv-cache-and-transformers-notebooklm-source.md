# d2l-dive-into-deep-learning-concepts-research — Why do big language models spend more time moving past notes than doing math?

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

---

# Why do big language models spend more time moving past notes than doing math?

> Why does generating each new word in a long conversation bottleneck on hauling saved notes from memory rather than multiplying numbers?

## The Core Answer

Every time a model writes one new word, it must re-read its saved notes for every earlier word from a distant shelf. Hauling those notes down a narrow hallway takes far longer than doing the math on the desk. Shrinking notes into a compact bundle or keeping work on the desk speeds up replies, unless the conversation is tiny and math dominates.

## Five Steps Down to the Root Limit (Waiting Or Movement)
1. **What changed:** FlashAttention-3/4 tiles attention inside fast on-chip SRAM with asynchronous pipelining, while Multi-head Latent Attention (MLA) and sparse MoE shrink KV-cache bytes and active weights per token.
2. **Why it helps:** Keeping score tiles on-chip eliminates writing and re-reading quadratic attention matrices from slow HBM, while compressing keys and values into a low-rank latent vector and activating only a small subset of experts (37B of 671B in DeepSeek-V3) cuts the bytes moved per generated token.
3. **Why that matters:** It directly relieves the memory-bandwidth waiting wall that leaves GPU tensor cores idle during long-context training and autoregressive decoding.
4. **Concrete picture:** A chef who finishes chopping in two seconds but waits twenty seconds every dish while an assistant walks to a warehouse down the street to fetch old recipe cards, fixed by keeping a small notepad on the counter and condensing old cards.
5. **What would disprove it:** Profile autoregressive decode latency across context lengths from 512 to 32768 tokens under MHA, GQA, and MLA on fixed HBM bandwidth; if cutting KV-cache bytes moved per token did not raise decode tokens/sec proportionally in the memory-bound regime, this explanation would be falsified.

## Where This Applies — and Where It Stops
- **Familiar situation:** A legal clerk drafting one sentence at a time who must wheel every prior binder from the basement archive up a single elevator for each new sentence, unless the binders are condensed into a slim index.
- **Where this stops matching:** Unlike paper binders, GPU hardware can overlap data fetching with arithmetic asynchronously across warp groups, and low-rank latent projections can be mathematically absorbed into query weight matrices.
- **Boundary / counterexample:** Once KV-cache compression and batching push arithmetic intensity above the GPU roofline ridge point, compute FLOPs—not memory movement—becomes the bottleneck again.
- **Transfer check:** A warehouse robot can sort 1000 packages per minute at its packing table, but a narrow conveyor belt only delivers 20 packages per minute from storage. *Will upgrading the robot's sorting arm to 2000 packages per minute double shipments, and what change actually raises throughput?*
  - *Strong answer:* Predicts zero throughput gain from a faster arm because the conveyor belt (movement) is the bottleneck; prescribes batching/compressing items per trip or widening the belt.
  - *Common misconception:* Assumes doubling local processing speed always doubles end-to-end output.

## Technical Terms & Sources
- **Technical terms:** **KV Cache (Key-Value Cache)** (saved notes of past tokens stored on the main memory shelf so they are not recomputed), **IO-Aware Tiled Attention (FlashAttention-3/4)** (doing attention in small chunks on the fast desk so full score tables never cross the hallway), **Multi-head Latent Attention (MLA)** (compressing all heads' past notes into one compact bundle before storing them on the shelf), **Sparse Mixture of Experts (MoE)** (keeping many specialist sub-networks on the shelf but loading only a small active slice per token)
- **Source:** `research/deep-surveys/attention-kv-cache-and-transformers.md` (SHA-256: `b4aab3a1992ed6be…`)
- **Scope limits:** Peak kernel TFLOPs (740 TFLOPs/s FP16 H100 in FA-3; 1613 TFLOPs/s BF16 B200 in FA-4) measure prefill/training attention kernels, not end-to-end low-batch decode throughput.

*Draft under human review.*
