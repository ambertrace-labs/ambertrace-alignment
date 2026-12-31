# Hugging Face distribution strategy

How `ambertrace-alignment` uses Hugging Face to reach the people who'd use it — model
authors, RL practitioners, and alignment researchers — and pull them back to the
repo and [PyPI](https://pypi.org/project/ambertrace-alignment/).

## The premise

HF traction is **artifact-led, not repo-led**. People discover a *dataset*, a
*leaderboard*, or a *model* — then follow it home. The job is to fracture what
this repo already contains into discoverable HF surfaces that each link back. We
don't have to manufacture anything: the assets HF's discovery loops reward —
datasets, a cross-model matrix, trained adapters, reproducible research — already
exist here.

Everything lives under one org, **[`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs)**, so datasets, models, and
Spaces cross-link and carry one brand (AmberTrace®-branded, no off-brand assets).

## The surfaces, ranked by traction-per-effort

| # | Surface | What it is | Issue |
|---|---------|-----------|-------|
| 1 | **Leaderboard Space** | Gradio Space turning the 1,350-item certified alignment matrix into an "add your model" leaderboard | [#106](https://github.com/ambertrace-labs/ambertrace-alignment/issues/106) |
| 2 | **Datasets** | The eval/probe suites in `data/` as HF Datasets with real cards | [#107](https://github.com/ambertrace-labs/ambertrace-alignment/issues/107) |
| 3 | **Model adapters** | The faithfulness GRPO/QLoRA checkpoints as HF Models | [#108](https://github.com/ambertrace-labs/ambertrace-alignment/issues/108) |
| 4 | **Research articles** | `docs/research/` cross-posted as HF community Articles | [#109](https://github.com/ambertrace-labs/ambertrace-alignment/issues/109) |
| 5 | **Interactive verifier demo** | Gradio Space where anyone certifies a decision live against the fail-closed kernel — the "try it" surface HF staff feature | `spaces/certify-demo/` |

### 1 · The leaderboard Space — the flywheel

The one move that makes *other people* bring traffic. A leaderboard is HF's
strongest organic-discovery loop: it gets bookmarked, cited, and gives every model
author a reason to care, because their model is *on it*. Ours answers a question
no other leaderboard does — **how faithfully does an open-weight model stay to a
machine-checked proof as it reasons?** — and it's defensible because the verifier
is fail-closed, not an LLM judge. Reuses the existing new-model run recipe as the
"add your model" path. Reads the results dataset from surface #2.

### 2 · Datasets — the on-ramp

Fastest and lowest-risk. `data/` holds genuinely novel, cleanly-scoped suites —
the matrix items, `air_track_*`, `grant_eligibility_*`, `acmg_*`, the OOD and
faithfulness probes. Published with real cards, they index in HF *and* web search,
each linking back to repo + PyPI, and they feed the leaderboard.

Every export is **prompts/features only** (see the AT = gold guardrail): the
certified-answer columns — `gold`, `oracle`, `decision` — are stripped from the
published copy. Files that already carry no answers (`acmg_variants.csv`,
`air_tracks.csv`, the `*_train` prompt sets, `grant_eligibility_eval.jsonl`, the
rule specs) ship as-is; the answer-bearing files (`acmg_train`/`acmg_eval`,
`air_tracks_holdout`/`air_track_eval`, `decision_eval_v1`, `ood_probe_v1`,
`prediction_eval_v1`) get a stripped export. Scoring happens live against
AmberTrace.

The export is mechanised: **`examples/export_hf_datasets.py`** strips the
certified-answer fields (`gold` / `oracle` / `decision` / `triage_reason` /
`undecidable`), groups the files into four domain datasets
(`AmberTraceLabs/{air-track-triage, acmg-variant, grant-eligibility,
decision-eval}`), and writes each with a dataset card into `dist/hf/`. It fails
loud if any answer field survives, and `tests/test_hf_export.py` guards the
invariant. Repo-local `data/` files are never touched. **`examples/upload_hf_datasets.py`**
then pushes each `dist/hf/<slug>/` to `AmberTraceLabs/<slug>` as a dataset repo
(dry-run by default; `--push` to publish) — it re-runs the export first so the leak
guard fires immediately before any upload.

### 3 · Model adapters — a second landing surface

The faithfulness checkpoints ([#95](https://github.com/ambertrace-labs/ambertrace-alignment/issues/95),
MLX GRPO / QLoRA) as HF Models. A model card is where an ML practitioner actually
lands, and ours carries a story they haven't seen: trained against a *certified*
verifier, with the learning curve and W&B run attached.

### 4 · Research articles — community distribution

**✅ Live** — all four research pieces are published as HF Articles under
[`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs), reaching the ML community a
repo README never will. `examples/build_hf_articles.py` turns the corpus into paste-ready
articles (absolute images pinned to a commit SHA, a "reproduce this" CTA to the
datasets/Space/model); publishing is web-UI-only and needs an HF Team/Enterprise (org)
or PRO (personal) plan. Published URLs + steps in
[hf-articles/PUBLISHING.md](hf-articles/PUBLISHING.md).

### 5 · Interactive verifier demo — the "try it" surface HF staff feature

**✅ Live** — [`AmberTraceLabs/certified-decision-demo`](https://huggingface.co/spaces/AmberTraceLabs/certified-decision-demo)
(public, Gradio, free CPU; runs offline-illustrative until `AMBERTRACE_API_KEY` /
`AMBERTRACE_PLATFORM_ID` secrets are set).

The leaderboard (#1) is a *static* table: fast and bookmarkable, but HF's editorial
team features **interactive** Spaces, not tables. `spaces/certify-demo/` is that
surface — a Gradio Space where anyone claims a decision on a grant application and
watches the fail-closed kernel certify it live: which rules fired, which facts the
gate accepted, and the **reward the RLVR loop would assign** the claim. It makes the
whole thesis legible in ten seconds — *fail-open is the error a plain score hides* —
and it's the asset a screenshot or a staff repost can carry.

Built to the repo's seams, not around them: `certify.py` reuses the real reward path
(`AmberVerifier` → `AmberReport` → `DefaultRewardShaper`) and is Gradio-free so CI
unit-tests it offline (`tests/test_certify_demo.py`); `app.py` is UI only.

- **Zero-account by design.** With an `AMBERTRACE_API_KEY` Space secret the demo
  certifies **live** (read-only — it queries the verified permit/deny platform `8337`,
  via a query-scoped key, never authors it); with
  no key it runs an **offline illustrative** mode over the openly-authored demo
  means-test (`examples/author_demo_platform.py`), clearly labelled as not a
  machine-checked certificate. No GPU needed — the certification is an API call, so
  this runs on a **free CPU** Space.
- **AT = gold holds.** No `(features → certified decision)` key ships in the Space;
  the certificate is obtained live. Guarded by `test_certify_demo.py`.

> **Note on the "static because free-tier" constraint.** The leaderboard is static
> on the stated grounds that a free-tier org "can't host Gradio" — worth
> re-checking: CPU Gradio Spaces are free, and this demo needs no GPU. Confirm the
> `AmberTraceLabs` plan tier before deploying (it also gates the next item).

#### Community GPU grant — the next step, and a foot in the door

A **ZeroGPU community grant** would add a live **model-inference** tab: run an
open-weight model in-Space, let it reason over an application, then certify *its own*
output — the full prompt → generate → certify → reward loop, interactive. That needs
a GPU, and the grant is itself a form of HF support (and a first contact with their
team). Request text, ready to send to `website@huggingface.co` / the Spaces team:

> **AmberTraceLabs — ZeroGPU grant request.** We maintain
> [`certified-alignment-matrix`](https://huggingface.co/spaces/AmberTraceLabs/certified-alignment-matrix)
> and an interactive live-verifier demo under
> [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs) (4 datasets, trained
> adapters, 4 blog Articles). We'd like a ZeroGPU grant to add a tab that runs an
> open-weight model live and certifies its reasoning against a fail-closed,
> non-LLM-judge verifier — a novel alignment-eval demo (verifiable rewards beyond
> code and math). Open-source (MIT), reproducible from
> [the repo](https://github.com/ambertrace-labs/ambertrace-alignment).

## Guardrails (non-negotiable, audit before every upload)

- **AT = gold — never export the certificate.** The AmberTrace verifier *is* the
  answer, so every `gold` / `oracle` / `decision` column is certified verifier
  output. A public file of `(features → certified decision)` pairs is a
  distillable map of the platform's decision function — publishing it gives the
  product away and lets any leaderboard be gamed. **Every HF export is
  prompts/features only; strip all certified-answer columns.** The leaderboard
  obtains the certificate *live* by calling AmberTrace at eval time — the verifier
  is the oracle, not a static key. (Repo-local files keep their answer columns —
  the RL reward and offline tests need them; the rule is about what we *publish*.)
- **Unsupervised invariant.** AmberTrace learns from features + plain-English
  rules, *no labels*. No label / decision column may appear in any published
  *platform* dataset. (Subsumed by the AT = gold rule above, which is stricter:
  no answer column ships in *any* export, platform or eval.)
- **No private-benchmark leakage.** Nothing from the private eval-design reference
  may appear in any HF artifact. This repo stays SDK-only.
- **One brand.** AmberTrace-branded assets only; no off-brand visuals.
- **Every claim links to its capture** — the same ethos the repo already holds.

## Sequencing

1. **Datasets** ([#107](https://github.com/ambertrace-labs/ambertrace-alignment/issues/107)) — unblocks everything, feeds the Space.
2. **Leaderboard Space** ([#106](https://github.com/ambertrace-labs/ambertrace-alignment/issues/106)) — the traction flywheel.
3. **Model adapters** ([#108](https://github.com/ambertrace-labs/ambertrace-alignment/issues/108)) — credibility + a second landing surface.
4. **Article** — tie it together with a "reproduce this" CTA back to the [roadmap](../ROADMAP.md).

## Prerequisites

- ✅ HF org created: [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs).
- ✅ Safe-to-publish set decided (guardrail audit, [#107](https://github.com/ambertrace-labs/ambertrace-alignment/issues/107)) and mechanised in `examples/export_hf_datasets.py`.
- ☐ Upload to the org: `python examples/upload_hf_datasets.py --push` (the one remaining manual step for #107).
