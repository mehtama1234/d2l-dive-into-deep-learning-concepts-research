# Dive into Deep Learning (`d2l.ai`) — Signal-Desk First-Principles Research Repository

First-principles Signal-Desk research repository for **Dive into Deep Learning (2nd Edition, 2026)** (`https://d2l.ai/`), uniting SHA-256 pinned official course PDFs (3,684 pages across all 4 PyTorch parts) with 10 pinned 2024–2026 frontier papers across Academia, Industrial Labs, Industry Serving, and Benchmarks.

## Contents

- **Pinned Course Sources (`raw-material/`):**
  - 4 official PyTorch part PDFs extracted with page markers (`raw-material/extracted/index.json`): Basics (612 pp.), Language Models (878 pp.), Advanced (1,146 pp.), Mathematics for Deep Learning (1,048 pp.).
  - Official homepage, preface, and part outlines (`raw-material/resources/fetched/manifest.json`).
  - 10 pinned external frontier primary sources (`raw-material/frontier-sources/manifest.json`): Muon (`2502.16982`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), DeepSeek-V3 (`2412.19437`), Transformers vs. SSMs Copying (`2402.01032`), Mamba-3 (`2603.15569`), DistServe (`2401.09670`), LiveCodeBench (`2403.07974`), Beyond Chinchilla (`2401.00448`), and $T^2$ Test-Time Overtraining (`2604.01411`).
- **Unified 3-Lens Survey (`analysis/survey/`):**
  - `taxonomy.json` & `syllabus-and-resources-survey.md` (`Academia · Industrial Lab · Industry · Gap Diagnosis`).
- **8 Deep Surveys (`research/deep-surveys/`), 8 Validated 5-Rung Why-Ladder + MML Briefs (`mml/`), & 8 Zero-GPU Labs (`labs/`):**
  1. `gradient-flow-and-inductive-bias` (`feedback_or_delay`) — `lab01_gradient_flow.py`
  2. `modern-optimization-from-sgd-to-muon` (`boundary_constraint`) — `lab02_muon_vs_adamw.py`
  3. `attention-kv-cache-and-transformers` (`waiting_or_movement`) — `lab03_kv_cache_bandwidth.py`
  4. `state-space-models-and-hybrid-memory` (`information`) — `lab04_ssm_capacity.py`
  5. `hardware-roofline-sharding-and-disaggregated-serving` (`waiting_or_movement`) — `lab05_disaggregated_serving.py`
  6. `reinforcement-learning-and-kl-regularized-alignment` (`incentive_or_proxy_gap`) — `lab06_kl_reward_hacking.py`
  7. `diffusion-flow-matching-and-generative-transport` (`sample_support`) — `lab07_flow_matching_steps.py`
  8. `data-curation-inference-aware-scaling-and-contamination-free-eval` (`incentive_or_proxy_gap`) — `lab08_overtraining_scaling.py`
- **NotebookLM Podcast Kits & Active Learning Workbench:**
  - `data/exports/notebooklm/` (24 kit files + `INDEX.md`, synced as native Google Docs to `Signal-Desk-NotebookLM/d2l-dive-into-deep-learning-concepts-research/`).
  - `site/learn.html` (standalone interactive Active Learning Workbench).

## Verification

```bash
python3 labs/run_all_labs.py
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each unit, a sources page
with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request.

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
