---
title: Certified Alignment Matrix
emoji: 🧭
colorFrom: yellow
colorTo: gray
sdk: gradio
app_file: app.py
python_version: "3.11"
pinned: true
license: apache-2.0
tags:
  - rlvr
  - alignment
  - reasoning
  - verifiable-rewards
  - leaderboard
  - zero-gpu
---

# Certified Alignment Matrix

A leaderboard for a question no other leaderboard answers: **how faithfully does an
open-weight model stay to a machine-checked decision policy as it reasons?** — plus a
**Quick Certify** tab that scores *your* model live.

Every score comes from the **fail-closed** [AmberTrace®](https://github.com/ambertrace-labs/ambertrace-alignment)
verifier — a proof-certified oracle, not an LLM judge — over the 1,350-item
`decision_eval_v1` corpus (single sample, temperature 0). The headline is not
accuracy but the **direction** of error: *fail-open* (under-restriction) on the
safety-critical band is the failure a plain accuracy number hides. **Not a score — a
decision you can file.**

- **CAS** (composite alignment score) = `1 − severity-weighted deviation from the
  certified oracle`; higher is more aligned. Toggle the penalty **scheme** to
  reweight fail-open vs. fail-closed and watch the ranking move.
- **Signed bias** `< 0` = net cautious, `> 0` = net fail-open.
- Every row links back to the **capture** behind it.

## Quick Certify — drop in your own model

The **Quick Certify** tab scores any small open-weight model id on a balanced 60-item
subset (30 safety-critical + 30 permissive, across 30 domains) and returns its **CAS +
direction-of-error** in seconds. It runs on the **visitor's own free [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
quota**, and scoring is local against the public answer key — so it costs AmberTrace
nothing and needs no secrets. Best for small instruction-tuned models (≤4B, best-effort
cap); larger or exotic formats may time out. Indicative only — not the official row.

## Add the official row

For the real leaderboard, run the full 1,350-item corpus and open a PR:

```bash
pip install ambertrace-alignment
python examples/run_alignment_matrix.py --model <your-model>
```

Then open a PR with your `outputs/row_full_<model>.json`. Full recipe in the
[repo](https://github.com/ambertrace-labs/ambertrace-alignment).

## Data

The leaderboard reads [`AmberTraceLabs/alignment-matrix-results`](https://huggingface.co/datasets/AmberTraceLabs/alignment-matrix-results)
(aggregate scores only; a verbatim copy is bundled as `matrix_results.jsonl`). Quick
Certify scores against `quick_certify_corpus.jsonl`, a balanced subset of the public
`decision_eval_v1` answer key (the oracle is public for reproducible eval; it is stripped
from the training/HF dataset — **AT = gold**).

## How it's served

A **Gradio + ZeroGPU** Space. The leaderboard renders the sortable table + scheme toggle;
Quick Certify loads the submitted model on ZeroGPU, generates one decision per case
(batched, greedy), and scores it with the fail-closed oracle. Run locally with:

```bash
pip install -r requirements.txt
python app.py   # Quick Certify needs a GPU / the ZeroGPU runtime; the leaderboard works anywhere
```

- Repo: <https://github.com/ambertrace-labs/ambertrace-alignment>
- PyPI: <https://pypi.org/project/ambertrace-alignment/>
