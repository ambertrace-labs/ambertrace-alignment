---
name: research-doc-polish
description: Use when polishing or finalising a research / results doc that reads like a working log — cut the process-history "diary" and hedging, reframe references to prior work the reader won't know, state results decisively, and tighten for conciseness. Triggers on "polish this research doc", "it reads like a diary / a journey", "cut the crud", "this assumes the reader knows our prior/previous work", "tighten this research/results doc", "state the conclusion/result", "stop hedging", or finalising a docs/research/*.md before a PR.
---

# Research-doc polish (de-crud + decisive)

Make the piece read as published **today**, for a reader who was **not** on the project — current results stated decisively, not a narrative of how the research got there, and not leaning on a prior artifact the reader has never seen. Polish = **conciseness + clarity**. Figures and telegraphic bullets carry the load; keep prose where it earns its place.

## The process

1. **Sweep for process-history and cut *or reframe* it.** Two failure modes, both invisible to the author because they lived them — and both need an outside reader's frame, not the author's. Grep with `rg` (or `grep -E`; patterns are extended-regex).
   - **(a) The journey — cut it.** Retraction→rebuild→re-run→correction sagas; "the original plan is superseded"; "an earlier version reported X, now retracted"; "this was initially reported as…, a follow-up reframes it." A reader today does not need the journey.
     `retract|re-run|rerun|superseded|first planned|originally|was initially|initially reported|follow-up|reframes|pre-correction|stabilis|discarded|artifact (caught|retracted)|has closed|un-retracted|Update \(20`
   - **(b) The assumed prior — reframe it.** A reference that only parses for a reader who *shares your project's history*: "the prior corpus", "a platform limit at the time", "could not yet be authored" — motivating today's artifact by how it differs from a predecessor the reader has never seen. Don't just delete it: **state what the thing *is*, and why it matters, from the reader's / task's frame** — not its delta from an unknown prior. *(E.g. "the prior corpus held only non-compound items — a platform limit at the time, now fixed" → "the corpus has a hard tier: compound-arithmetic decisions a single pass cannot shortcut.")* **Not a hit** (leave these): a version identifier that names a *current* artifact (`decision_eval_v2`, "the v2 corpus"), or "prior" in the Bayesian/baseline sense.
     `the prior (corpus|work|run|eval|version|build|setup)|previous(ly)? (version|corpus|run|build|reported)|earlier version|at the time|could not yet|now (fixed|possible|supported)|the old (corpus|build|eval|approach)`

2. **Keep current caveats, cut past process.**
   - **KEEP** — anything that changes how a reader interprets *today's* result: live confounds, "held pending a re-run," scope/limits, a one-line eval-validity note.
   - **CUT** — how you discovered or fixed it: the retraction, the rebuild, the earlier wrong number, the methodology detour.

3. **State results decisively.** Replace hedging — "the verdict is X by the pre-registered criterion," "slopes are mildly negative," "two honesties about this," "reframes toward" — with **numbered findings + a one-line conclusion**. Decide what the result is and say it — but only as decisively as the data supports; keep provisional / held markers intact (step 5).

4. **Conciseness pass, section by section.**
   - Collapse verbose bullet lists; make bullets telegraphic (fragments, numbers lead).
   - Dedupe (e.g. two separate bullets both saying "no scale trend").
   - Condense cost / budget / parameter tables to the key number + a pointer to the companion piece; don't inline a 70-line table.
   - One-line figure captions stating the *takeaway*; plain-language the jargon in alt text (spell out `K̂`, `β`, `m`, `AUC` for a non-expert — and for an LLM agent reading the source).

5. **Accuracy guard (critical).** When you cut, re-check that surviving numbers still match the *current* state — don't leave "the result is settled" when a cell is actually held / provisional, and don't leave an exec-summary claim a later caveat contradicts.

6. **Verify.**
   - Re-grep the step-1 markers → **(a)** none left (a `re-run`/`rerun` surviving inside a reproduction instruction is fine); **(b)** current-artifact version identifiers (`decision_eval_v2`) and Bayesian/baseline "prior" uses are expected and fine — only assumed-prior *narrative* must be reframed.
   - Claudism scan (`rg`; **canonical list in `docs/research/STYLE_GUIDE.md`** — defer to it): `load-bearing|honest signal|it's worth noting|delve|underscore|a testament|seamless|tapestry`.
   - Word count before/after (expect a real cut); every figure asset and link still resolves.

## House style (AmberTrace research)

Canonical SSOT: **`docs/research/STYLE_GUIDE.md`** (voice, claudism list, figure rules) — defer to it; don't re-copy its lists here. Polish-specific reminders:

- Lead with the question; figures + telegraphic bullets carry the load; keep prose where it earns its place (the guide mandates plain declarative voice and a `Limits` section — *not* the absence of paragraphs).
- Keep the required blocks (accountability + status + `Limits`); `§` section numbering; cite follow-ups by issue number.
- Every data figure regenerates from a committed capture via an `examples/plot_*.py` generator; every data claim links to its capture.
