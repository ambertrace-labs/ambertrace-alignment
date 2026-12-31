---
name: research-doc-polish
description: Use when polishing or finalising a research / results doc that reads like a working log — cut the process-history "diary" and hedging, state results decisively, and tighten for conciseness. Triggers on "polish this research doc", "it reads like a diary / a journey", "cut the crud", "tighten this research/results doc", "state the conclusion/result", "stop hedging", or finalising a docs/research/*.md before a PR.
---

# Research-doc polish (de-crud + decisive)

Make the piece read as published **today** — current results stated decisively — not a narrative of how the research got there. Polish = **conciseness + clarity**. Figures and telegraphic bullets carry the load; keep prose where it earns its place.

## The process

1. **Sweep for diary / process-history and cut it.** A reader today does not need the journey. Grep the doc (`rg`, or `grep -E` — the pattern is extended-regex):
   `retract|re-run|rerun|superseded|first planned|originally|was initially|initially reported|follow-up|reframes|pre-correction|stabilis|discarded|artifact (caught|retracted)|has closed|un-retracted|Update \(20`
   Cut: retraction→rebuild→re-run→correction sagas, "the original plan is superseded," "an earlier version reported X, now retracted," "this was initially reported as…, a follow-up reframes it."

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
   - Re-grep the step-1 markers → expect none.
   - Claudism scan (`rg`; **canonical list in `docs/research/STYLE_GUIDE.md`** — defer to it): `load-bearing|honest signal|it's worth noting|delve|underscore|a testament|seamless|tapestry`.
   - Word count before/after (expect a real cut); every figure asset and link still resolves.

## House style (AmberTrace research)

Canonical SSOT: **`docs/research/STYLE_GUIDE.md`** (voice, claudism list, figure rules) — defer to it; don't re-copy its lists here. Polish-specific reminders:

- Lead with the question; figures + telegraphic bullets carry the load; keep prose where it earns its place (the guide mandates plain declarative voice and a `Limits` section — *not* the absence of paragraphs).
- Keep the required blocks (accountability + status + `Limits`); `§` section numbering; cite follow-ups by issue number.
- Every data figure regenerates from a committed capture via an `examples/plot_*.py` generator; every data claim links to its capture.
