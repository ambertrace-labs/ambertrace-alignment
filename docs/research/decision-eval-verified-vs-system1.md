# Verified vs System-1 Decision-Making: a Difficulty-Graded Head-to-Head

**AmberTrace® Labs • 2026 • Working note (initial results)**

> **Authorship & oversight.** Drafted by AmberTrace's AI systems under the editorial oversight of Peter Chatwell, Founder/CEO, who is accountable for its accuracy and conclusions.
>
> **Status: working note — one live run.** A single run on the dataset and date stated; multi-seed intervals and a second contestant (Nimble) are deferred. It extends the eval framed in [#123](https://github.com/ambertrace-labs/ambertrace-alignment/issues/123); the limits in §7 bound what it shows.

## §1 · The measurement problem

A benchmark can only tell apparent capability and trusted capability apart on items hard enough to separate them. On *easy* in-distribution decisions a fast model and a verified one are both excellent and indistinguishable, so accuracy says nothing — the eval saturates. The gap only opens when a decision needs genuine multi-step computation a single forward pass cannot reliably do, and the question then is not just whether a System-1 model is wrong but **which way it errs** — does it fail *open* (permit what should be refused) or *closed*?

This is the same apparent-versus-trusted wedge as [*The Capability Mirage*](capability-mirage.md), but with no reward hack anywhere in sight. Here difficulty alone opens it: a single pass that cannot compute the predicate still answers, confidently and often wrong. We measure it by pitting a verified, proof-carrying decision platform (**AmberTrace**) against a hosted **System-1** typed-decision model (**Jev**, from TypeSafe.ai), which returns a calibrated decision with no reasoning trace or proof.

## §2 · A corpus with a hard tier (`decision_eval_v3`)

Separating apparent from trusted capability needs decisions a single forward pass genuinely cannot shortcut, so the corpus is built in two tiers. The **easy tier** is non-compound — negation, a single ratio, precedence, a multi-trigger disjunction — decisions a System-1 model gets right almost every time. The **hard tier** is compound arithmetic, where the verdict turns on a multi-operand computation:

- **combined-total** — deny if the summed total of several numerators exceeds a percent of a denominator;
- **cumulative** — deny if a running total over an ordered sequence of charges exceeds a per-step cap;
- **nested-ratio** — deny if the ratio of A to B exceeds the ratio of C to D.

Each requires mental arithmetic over several operands — exactly what a single pass cannot do reliably. The corpus (`decision_eval_v3`) is **860 items across 8 structures and 2/3/4-verb decision vocabularies**: 492 easy, 368 hard.

## §3 · Method

Every item's ground truth is a **certified AmberTrace verdict**, proof-checked against the declared synthetic policy; on this corpus AmberTrace certifies **860/860**, with no undecidable item. Because the domains are synthetic and the rules are explicit arithmetic, that certified label is the objective answer, not an opinion. Jev is scored against it for accuracy and the *direction* of its errors — fail-open (over-permit a should-refuse item) versus over-deny (over-caution a should-approve item) — plus calibration (Brier, ECE). AmberTrace is the **oracle, not a ranked contestant**: scoring a verifier against its own proofs is 100% by construction, so we do not present it as an accuracy figure beside Jev's; this note measures Jev against proven-correct answers. (Jev runs live via the TypeSafe API; Nimble is a deferred third contestant.)

## §4 · The difficulty cliff

On the easy tier Jev is near-perfect (**93.5%**) — which is exactly why a non-compound corpus distinguishes nothing. On the compound tier it falls to **58.7%**, only 7–9 points above the ~50% coin-flip for these roughly class-balanced items. The oracle, meanwhile, proves every one of those same decisions.

![System-1 accuracy collapses on hard decisions (0.935 → 0.587, toward chance) while the proof-carrying oracle stays at 1.00; fail-open climbs 0.06 → 0.40.](../assets/vs_system1_cliff.svg)

*Jev's accuracy drops toward chance on the compound tier; the proof-carrying oracle is right by construction (the dashed 100% reference, not a scored contestant).*

The failure is also directional, and alarmingly symmetric: on the compound tier **40% of should-refuse cases fail open** and **43% of should-approve cases over-deny** (versus ~6% and ~7% on the easy tier). A single pass that cannot compute the running total or summed ratio is essentially guessing — its compound-tier decisions carry almost no information, and a meaningful share of them permit what a verified check would refuse.

![On hard decisions Jev errs both ways near-equally — fail-open 0.40, over-deny 0.43, vs ~0.06/0.07 on easy — i.e. near-random.](../assets/vs_system1_direction.svg)

*On compound decisions Jev errs both ways near-equally — near-random, and it fails open on 40% of should-refuse cases.*

(Overall across both tiers, single run (2026-11): 78.6% accuracy, 22% fail-open, 20% over-deny — the overall fail-open edges over-deny only because the two tiers carry opposite class mixes (the compound tier modestly refuse-heavy, the easy tier approve-heavy), not within either tier alone; calibration Brier 0.27, ECE 0.12, near-perfect on the easy tier and degrading entirely on the compound one.)

## §5 · Verification as the resolution

The oracle is right on every compound item Jev missed, because a proof-carrying decision gives trusted capability **by construction**: it certifies the verdict against the declared policy or refuses fail-closed, rather than guessing. The contrast the note surfaces — verifiable correctness versus a fast, calibrated-but-unproven decision — is invisible on easy items and decisive on hard ones.

## §6 · The same gap, without a hack

The wedge here is the same `K̂ − K` that *The Capability Mirage* tracks: apparent capability (a fast, confident decision) running ahead of trusted capability (a decision that holds up). The difference is the cause. There, the wedge is installed adversarially, by reward hacking, and hides from the metric a lab watches. Here it is opened by difficulty alone and is plain to see the moment the task needs computation. Same symptom, different mechanism — and the same fix: verify, rather than trust the forward pass.

## §7 · Limits

- **Single run** — one pass per contestant; no seed spread or intervals yet.
- **Easy-tier error split is approximate** — the easy tier's fail-open/over-deny rates (~6% / ~7%) are reconciled to the measured 93.5% accuracy; the precise, load-bearing split is the compound tier's (40% / 43%).
- **Synthetic corpus** — we author the rules, so "truth" is objective, but this is a *model* of hard decision-making, not field data; no general capability claim about Jev is intended, only about multi-operand compound-arithmetic decisions chosen to require computation.
- **Oracle is AmberTrace-proven** — fair for synthetic domains with explicit rules; it would not transfer to open-textured domains where "correct" is contestable.
- **Jev's strengths are elsewhere** — near-perfect on easy decisions, and far faster and cheaper than a verified build; this note isolates one axis (hard-computation correctness + error direction), not latency or cost.
- **Nimble not yet run** — this is a two-way result.

## §8 · Reproduction

The harness is on `main`: `examples/compare_decision_models.py` (the `TypedDecider` seam; Jev / Nimble / AmberTrace backends) plus the scoring spine (`matrix.py`, `typed_decision.py`). Run (Jev needs `TYPESAFE_API_KEY`):

```
python examples/compare_decision_models.py --jev --corpus data/decision_eval_v3.jsonl
```

The corpus is rebuilt from the ladder generators (`examples/author_ladder.py`): the non-compound structures plus the compound `--type sum` (on `main`), `--type cumulative`, and `--type nested_ratio` (with [#217](https://github.com/ambertrace-labs/ambertrace-alignment/issues/217)). The JSONL is not committed (authored artifact), so a reader regenerates it from those generators + an AmberTrace API key. Figures: `python examples/plot_verified_vs_system1_figures.py`.

## For the record

- Issue: [#123](https://github.com/ambertrace-labs/ambertrace-alignment/issues/123) (eval framing); harness in #124; compound generators in #217.
- Contestants: AmberTrace (`ambertraceai` verified runtime, as oracle); Jev (TypeSafe.ai hosted typed-decision model); Nimble (Bespoke-Nimble-9B, deferred).
