# Why does splitting reading prompts from writing replies let the same GPUs serve far more users?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** kitchen, prep, plating, queue, handoff

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does putting long prompt reading and word-by-word reply writing on the same chip stall everyone's replies unless you split them onto separate pools?

Reading a long prompt is heavy batch prep, while writing one word at a time is quick plating that waits on memory fetches. Sharing one kitchen lets a big prep order freeze the entire plating queue. Splitting prep and plating onto separate rooms speeds up service, provided the handoff between rooms stays fast.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Disaggregated serving (DistServe) places compute-bound prefill and memory-bandwidth-bound decode on separate GPU pools with phase-specific parallelism, while training shards optimizer states across GPUs.
2. **Why it helps:** Separating prefill from decode stops long-prompt compute bursts from stalling memory-bound decode batches, lets each pool pick its own parallelism plan for TTFT or TPOT targets, and keeps HBM utilization high without phase interference.
3. **Why that matters:** It removes the cross-phase queueing and memory-movement bottleneck, letting DistServe handle up to 7.4x more requests or 12.6x tighter SLOs (>90% compliant, arXiv:2401.09670).
4. **Simple picture:** A busy restaurant moving bulk vegetable chopping into a back prep room so a single catering order never blocks the front counter from handing out hot plates one by one.
5. **What would disprove it:** Simulate mixed prompt-prefill and token-decode traffic under joint TTFT and TPOT SLOs, comparing colocated batching against disaggregated pools with explicit KV-transfer time; if disaggregation did not cut tail TPOT stalls and lift SLO-compliant goodput when KV transfer is faster than colocated interference, this mechanism would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A highway adding a separate truck weigh-station lane so slow heavy freight inspections never back up fast commuter cars behind them.
- **Where the analogy breaks:** Unlike commuters and trucks that never exchange cargo, prefill GPUs must ship the newly built KV-cache tensors over high-speed interconnects to the decode GPUs before the first decode step can run.
- **Boundary / counterexample:** If prompts are very short or inter-node network bandwidth is too slow for the KV-cache handoff, disaggregation adds transfer latency instead of removing stall time.
- **Transfer puzzle:** A print shop runs 500-page bulk book bindings and 1-page express walk-in flyers on the same single machine, making express customers wait 40 minutes whenever a book job starts. *Why does adding a faster paper feeder to the shared machine still leave express customers waiting, and what scheduling layout fixes it?*
  - *Strong answer:* Identifies head-of-line interference between bulk compute-heavy jobs and latency-sensitive small jobs, prescribing dedicated pools with fast job handoff.
  - *Common misconception:* Claims maximizing single-machine average utilization automatically gives express customers low wait times.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Roofline Arithmetic Intensity** (how much math happens per byte hauled between memory and compute cores), **Prefill-Decode Disaggregation (DistServe)** (splitting heavy prompt prep and word-by-word plating onto separate GPU pools), **TTFT / TPOT SLO Goodput** (rate of user requests meeting both first-word wait and steady typing-speed promises), **ZeRO / FSDP State Sharding** (splitting training weights and optimizer tables across GPUs instead of duplicating them)
- **Source:** `research/deep-surveys/hardware-roofline-sharding-and-disaggregated-serving.md` (SHA-256: `b1e7ebf3c1c07715…`)
- **What proof does not establish:** DistServe's 7.4x request rate / 12.6x tighter SLO gains (arXiv:2401.09670) depend on sufficient cluster interconnect bandwidth for KV transfer and multi-phase SLO pressure.
