# Why do big language models spend more time moving past notes than doing math? — Clean Companion Writeup

> **Domain:** `d2l-dive-into-deep-learning-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does generating each new word in a long conversation bottleneck on hauling saved notes from memory rather than multiplying numbers?

Every time a model writes one new word, it must re-read its saved notes for every earlier word from a distant shelf. Hauling those notes down a narrow hallway takes far longer than doing the math on the desk. Shrinking notes into a compact bundle or keeping work on the desk speeds up replies, unless the conversation is tiny and math dominates.

## 2. 5-Rung Why-Ladder
1. **What changed:** FlashAttention-3/4 tiles attention inside fast on-chip SRAM with asynchronous pipelining, while Multi-head Latent Attention (MLA) and sparse MoE shrink KV-cache bytes and active weights per token.
2. **Why it helps:** Keeping score tiles on-chip eliminates writing and re-reading quadratic attention matrices from slow HBM, while compressing keys and values into a low-rank latent vector and activating only a small subset of experts (37B of 671B in DeepSeek-V3) cuts the bytes moved per generated token.
3. **Why that matters:** It directly relieves the memory-bandwidth waiting wall that leaves GPU tensor cores idle during long-context training and autoregressive decoding.
4. **Simple picture:** A chef who finishes chopping in two seconds but waits twenty seconds every dish while an assistant walks to a warehouse down the street to fetch old recipe cards, fixed by keeping a small notepad on the counter and condensing old cards.
5. **What would disprove it:** Profile autoregressive decode latency across context lengths from 512 to 32768 tokens under MHA, GQA, and MLA on fixed HBM bandwidth; if cutting KV-cache bytes moved per token did not raise decode tokens/sec proportionally in the memory-bound regime, this explanation would be falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** A legal clerk drafting one sentence at a time who must wheel every prior binder from the basement archive up a single elevator for each new sentence, unless the binders are condensed into a slim index.
- **Where it breaks:** Unlike paper binders, GPU hardware can overlap data fetching with arithmetic asynchronously across warp groups, and low-rank latent projections can be mathematically absorbed into query weight matrices.

## 4. Active-Recall Transfer Check
- **Scenario:** A warehouse robot can sort 1000 packages per minute at its packing table, but a narrow conveyor belt only delivers 20 packages per minute from storage.
- **Question:** *Will upgrading the robot's sorting arm to 2000 packages per minute double shipments, and what change actually raises throughput?*
- **Strong answer:** Predicts zero throughput gain from a faster arm because the conveyor belt (movement) is the bottleneck; prescribes batching/compressing items per trip or widening the belt.
- **Common misconception:** Assumes doubling local processing speed always doubles end-to-end output.
