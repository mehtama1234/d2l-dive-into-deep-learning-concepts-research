# Why do big language models spend more time moving past notes than doing math?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notes, desk, hallway, shelf, bundle

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does generating each new word in a long conversation bottleneck on hauling saved notes from memory rather than multiplying numbers?

Every time a model writes one new word, it must re-read its saved notes for every earlier word from a distant shelf. Hauling those notes down a narrow hallway takes far longer than doing the math on the desk. Shrinking notes into a compact bundle or keeping work on the desk speeds up replies, unless the conversation is tiny and math dominates.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** FlashAttention-3/4 tiles attention inside fast on-chip SRAM with asynchronous pipelining, while Multi-head Latent Attention (MLA) and sparse MoE shrink KV-cache bytes and active weights per token.
2. **Why it helps:** Keeping score tiles on-chip eliminates writing and re-reading quadratic attention matrices from slow HBM, while compressing keys and values into a low-rank latent vector and activating only a small subset of experts (37B of 671B in DeepSeek-V3) cuts the bytes moved per generated token.
3. **Why that matters:** It directly relieves the memory-bandwidth waiting wall that leaves GPU tensor cores idle during long-context training and autoregressive decoding.
4. **Simple picture:** A chef who finishes chopping in two seconds but waits twenty seconds every dish while an assistant walks to a warehouse down the street to fetch old recipe cards, fixed by keeping a small notepad on the counter and condensing old cards.
5. **What would disprove it:** Profile autoregressive decode latency across context lengths from 512 to 32768 tokens under MHA, GQA, and MLA on fixed HBM bandwidth; if cutting KV-cache bytes moved per token did not raise decode tokens/sec proportionally in the memory-bound regime, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A legal clerk drafting one sentence at a time who must wheel every prior binder from the basement archive up a single elevator for each new sentence, unless the binders are condensed into a slim index.
- **Where the analogy breaks:** Unlike paper binders, GPU hardware can overlap data fetching with arithmetic asynchronously across warp groups, and low-rank latent projections can be mathematically absorbed into query weight matrices.
- **Boundary / counterexample:** Once KV-cache compression and batching push arithmetic intensity above the GPU roofline ridge point, compute FLOPs—not memory movement—becomes the bottleneck again.
- **Transfer puzzle:** A warehouse robot can sort 1000 packages per minute at its packing table, but a narrow conveyor belt only delivers 20 packages per minute from storage. *Will upgrading the robot's sorting arm to 2000 packages per minute double shipments, and what change actually raises throughput?*
  - *Strong answer:* Predicts zero throughput gain from a faster arm because the conveyor belt (movement) is the bottleneck; prescribes batching/compressing items per trip or widening the belt.
  - *Common misconception:* Assumes doubling local processing speed always doubles end-to-end output.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **KV Cache (Key-Value Cache)** (saved notes of past tokens stored on the main memory shelf so they are not recomputed), **IO-Aware Tiled Attention (FlashAttention-3/4)** (doing attention in small chunks on the fast desk so full score tables never cross the hallway), **Multi-head Latent Attention (MLA)** (compressing all heads' past notes into one compact bundle before storing them on the shelf), **Sparse Mixture of Experts (MoE)** (keeping many specialist sub-networks on the shelf but loading only a small active slice per token)
- **Source:** `research/deep-surveys/attention-kv-cache-and-transformers.md` (SHA-256: `b4aab3a1992ed6be…`)
- **What proof does not establish:** Peak kernel TFLOPs (740 TFLOPs/s FP16 H100 in FA-3; 1613 TFLOPs/s BF16 B200 in FA-4) measure prefill/training attention kernels, not end-to-end low-batch decode throughput.
