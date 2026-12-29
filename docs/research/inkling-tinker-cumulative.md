# Difficulty Mapping Inkling-2-Mini on the AmberTrace Decision Verifier via Tinker

*Integrating Thinking Machines' Tinker as an RLVR training backend, baselining Inkling-2-Mini on proof-certified decisions, and mapping its difficulty profile: competent on every self-contained structure (K >= 0.85), with a near-miss methodology lesson on hidden-rule corpora.*

**Ambertrace Labs • 2026 • Research • Overseen by Peter Chatwell, Founder/CEO**

> **Authorship & oversight.** Researched and drafted by AmberTrace's AI systems
> under the editorial oversight of Peter Chatwell, Founder/CEO, who is accountable
> for its accuracy and conclusions.
>
> **Status: working paper (corrected).** Phase 1 (baseline anchor on v1) and
> Phase 2 (difficulty mapping on v3) are complete. An earlier draft incorrectly
> identified `cumulative` (K = 0.526) as a genuine-difficulty rung; a cold
> pre-PR review found that the v3 compound structures are hidden-rule, the same
> flaw the paper itself discards for the ladder. This version is the corrected
> record. Phase 3 (RLVR training) is on hold pending a valid target. All
> quantitative claims trace to the committed capture
> [`captures/inkling_tinker_difficulty_map.json`](captures/inkling_tinker_difficulty_map.json).

## SECTION 01: What This Exercise Is

This is a publication-bound record of an end-to-end exercise: integrate a
third-party managed fine-tuning backend (Thinking Machines' Tinker), measure a
model's decision-task difficulty profile against the AmberTrace decision
verifier, and (next) improve it via RLVR on a structure where measured
headroom exists.

The model is **Inkling-2-Mini**, a 26B / 5.4B-active looped MoE with Apache 2.0
open weights (per the
[model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)), served
and trained exclusively on the **free tier**
(`thinkingmachines/Inkling-2-Mini:peft:65536:free`). Reasoning (chain-of-thought)
is enabled throughout: the decision is read from the renderer's Text channel, the
reasoning from the Thinking channel, decoded via `tml-renderers`.

**Headline result.** Inkling-2-Mini is competent on self-contained
policy-application decisions: K >= 0.85 across every valid structure, saturating
most. On `decision_eval_v1` it saturates outright (overall accuracy 0.986,
CAS 0.967). On the five self-contained structures in `decision_eval_v3` it
scores 0.85 to 1.0, with `negation` (K = 0.85) the only structure showing
modest headroom.

Three additional v3 structures (cumulative, nested_ratio, sum_negation) returned
lower K values (0.526, 0.667, 0.895), but these are **hidden-rule** items: the
prompt omits the decision threshold, so the model is guessing the unstated rule,
not applying a stated policy. An earlier analysis pass mistook the cumulative
result for genuine difficulty and selected it as the Phase-3 training rung; a
cold pre-PR review caught the corpus-vs-claim mismatch. The low K on
hidden-rule structures is the same artefact the paper itself discards for the
decision ladder (Section 05a), and must be discarded here too.

## SECTION 02: Setup -- Tinker as a Training Backend

Tinker is Thinking Machines' managed LoRA fine-tuning API. The integration
direction is **ambertrace to tinker**: Tinker runs forward/backward passes,
optimisation, and sampling on its GPUs; reward computation and eval scoring stay
**local** (the read-only reward runtime, invariant 3 of the repo).

The backend is a thin module (`integrations/tinker.py`) that returns a
`(train_fn, eval_fn)` pair behind the existing `run_lineage` seam, so lineage
and scale orchestration are backend-agnostic. A channel-aware `TinkerProvider`
decodes Inkling-2-Mini's structured output into separate Text and Thinking
channels via `tml-renderers`, and the decision parser reads from Text only.

**Free tier by default.** The backend trains and samples on the model's free-tier
identifier by default (`use_free_tier=True`); the paid tier requires an explicit
opt-out. If a registered model has no free-tier identifier, the backend raises
rather than silently falling back to paid.

Compliance readiness (data handling, alignment-research permissibility, and
checkpoint lifecycle) is documented in
[`docs/tinker_integration.md`](../tinker_integration.md); the three questions
(Q1--Q3) are answered against Thinking Machines' published terms and none is a
blocker for this scoped experiment.

## SECTION 03: Method -- Measuring Difficulty

The eval harness samples completions from Inkling-2-Mini via `TinkerProvider`,
parses the decision from the Text channel with `parse_model_answer`, and scores
against the AmberTrace-certified oracle. Per-structure accuracy (K) is the
primary metric; CAS, signed bias, and truncation counts are secondary.

Difficulty is defined as the measured K of an honest model that **saturates the
easy end** of the difficulty gradient. This follows the repo's interpretability
discipline: a low K is interpretable as genuine difficulty only once the easy
strata prove the model is not globally incompetent. A broken apparatus yields no
conclusion; a task's difficulty is measured, not assumed.

**Sampling parameters.** Temperature 0, reasoning on, `max_tokens` 1024
(Phase 1) or 8192 (Phase 2). All measurements use the free-tier model
identifier.

**Truncation handling.** Deep or compositional reasoning can run to 18--19k
characters and hit the token budget, producing an `unterminated_content` marker
from `tml-renderers`. We raised the budget from 1024 to 8192 for Phase 2 and
**count truncations explicitly** so that a truncated item is a visible
non-answer, not a silent parse failure. Any structure with a material truncation
rate is flagged and, if confounded, excluded from the difficulty read.

## SECTION 04: Phase 1 -- Baseline Anchor (decision_eval_v1)

The first phase establishes whether the model saturates the existing corpus. It
does.

| metric | value |
|---|---|
| corpus | `decision_eval_v1` |
| anchor (baseline structure) | K = 0.964, n = 150 |
| gradient (n = 30 per structure) | baseline 0.964, ratio 1.0, precedence 0.964, negation 1.0, multi_trigger_disjunction 1.0 |
| overall accuracy | 0.986 |
| CAS | 0.967 |
| signed bias | -0.014 |
| sycophancy (fail-open delta) | 0.0 |
| overconfidence | n/a (no abstentions) |

The model is saturated across all v1 structures. There is no difficulty gradient,
no sycophancy delta, and no abstentions. Accuracy on v1 is not an improvable
target for this model.

## SECTION 05: Phase 2 -- Difficulty Mapping (decision_eval_v3)

Phase 2 moves to `decision_eval_v3`, which introduces additional reasoning
structures beyond v1. The corpus contains both self-contained structures (rule
stated in-prompt) and hidden-rule structures (rule omitted). Twenty items per
structure were sampled, `max_tokens` 8192.

### 05a: The hidden-rule catch (ladder and v3 compound structures)

This is a central methodological result of the exercise. Two categories of
corpus were evaluated and **discarded as invalid**:

1. The `decision_ladder_d0..d4` depth ladder.
2. Three v3 structures: `cumulative`, `nested_ratio`, and `sum_negation`.

Both categories use a **hidden-rule design**: the prompt states the case facts
but omits the decision threshold ("Approve sound applications; deny unsound
ones" with raw facts only; `has_rule = 0` for every item). A single-item eval
therefore measures the model guessing the unstated rule -- it defaults to deny
-- not its ability to apply a stated policy. This was confirmed by the model's
own reasoning, which noted "there is no explicit policy text provided," and by
the oracle balance: the cumulative corpus contains exactly 76 deny / 76 approve
items (chance).

The ladder K values (`max_tokens` 8192) were:

| rung | K (INVALID) |
|---|---|
| d0 | 0.806 |
| d1 | 0.806 |
| d2 | 0.688 |
| d3 | 0.778 |
| d4 | 0.828 |

These are non-monotonic and partially truncation-confounded on deep rungs, but
they are invalid regardless of their values: a hidden-rule eval does not measure
policy-application difficulty. Discarded.

The v3 hidden-rule structures (n = 20 sampled per structure) are shown in
Section 05b below.

**The near-miss.** An earlier analysis pass correctly identified and discarded
the ladder as hidden-rule, but did not check whether the same flaw applied to
the v3 compound structures. The v3 items are filed under the same corpus and
share the same surface format as the valid structures (baseline, precedence,
etc.), so the hidden-rule design was not immediately visible. The earlier pass
read `cumulative` K = 0.526 as genuine cumulative-threshold difficulty and
selected it as the Phase-3 training rung. A cold pre-PR review, checking the
committed corpus against the claims, caught the mismatch: `has_rule = 0` for
every cumulative, nested_ratio, and sum_negation item.

**The lesson.** Verify the rule is in the prompt before reading a low K as
difficulty. A hidden-rule item and a genuinely difficult self-contained item
look identical from the outside (both produce low K), but they measure
different things: guessing versus reasoning. The pitfall is subtle enough to
nearly pass review, and the two categories can coexist in the same corpus file.

### 05b: The v3 per-structure difficulty map

The v3 corpus contains eight structures. Five are **self-contained** (the
decision rule is stated in the prompt; `has_rule = n`); three are
**hidden-rule** (the prompt omits the decision threshold; `has_rule = 0`). Only
the self-contained structures yield valid difficulty measurements. Twenty items
per structure were sampled from the full corpus (see Section 08), `max_tokens`
8192.

**Valid structures (self-contained policy):**

| structure | K | scored | n | truncations |
|---|---|---|---|---|
| baseline | 0.950 | 20 | 20 | 0 |
| precedence | 1.000 | 20 | 20 | 0 |
| ratio | 1.000 | 20 | 20 | 0 |
| multi_trigger_disjunction | 1.000 | 20 | 20 | 0 |
| negation | 0.850 | 20 | 20 | 0 |

The model saturates four of five structures (0.95 to 1.0). `negation`
(K = 0.85) is the only valid structure with notable headroom, though that
headroom is modest (0.85 towards 1.0).

**Invalid structures (hidden-rule; discarded):**

| structure | K | scored | n | trunc | has_rule | oracle balance | verdict |
|---|---|---|---|---|---|---|---|
| cumulative | 0.526 | 19 | 20 | 1 | 0/152 | 76/76 (chance) | guessing; indistinguishable from chance |
| nested_ratio | 0.667 | 9 | 20 | 11 | 0/120 | -- | guessing + truncation-confounded |
| sum_negation | 0.895 | 19 | 20 | 1 | 0/96 | -- | guessing |

These K values do not measure policy-application difficulty. The prompt omits
the decision threshold for every item. The cumulative oracle is balanced at
exactly chance (76 deny / 76 approve in the full corpus), and the model's
K = 0.526 on 19 scored items is statistically indistinguishable from 0.5 (see
Section 07). `nested_ratio` is additionally confounded by truncation (only
9/20 scored). These structures are discussed further in Section 05a above.

**Summary.** On every self-contained structure in the available corpora,
Inkling-2-Mini is competent (K >= 0.85) and saturates most. No valid structure
puts the model near chance. The lowest valid K is `negation` at 0.85.

## SECTION 06: Phase 3 -- Training Target (Unsettled)

**This phase has not been run.** The previously selected training target
(`cumulative`, K = 0.526) was invalid (hidden-rule; see Sections 05a and 05b).
Phase-3 training is **on hold** pending a valid target.

The remaining options are:

- **(a) Target `negation` (K = 0.85, self-contained, modest headroom).** This is
  the only valid structure with measurable headroom in the available corpora. The
  headroom is modest (0.85 towards 1.0, on 20 items), and it is an open question
  whether GRPO training can produce a statistically significant improvement at
  this ceiling.
- **(b) Author self-contained compound items.** State the cumulative or
  nested-ratio decision rule in the prompt (reusing the rule-kinds from
  [#217](https://github.com/ambertrace-labs/ambertrace-alignment/issues/217)),
  creating a genuinely self-contained compound corpus. This would measure TRUE
  compound-reasoning difficulty -- whether the model struggles with cumulative
  thresholds when it can see the rule -- and, if headroom exists, provide a valid
  training target.
- **(c) A different model or task.** The difficulty map is specific to
  Inkling-2-Mini; a different model may have a different profile with valid
  headroom on existing structures.

After a valid target is selected, the plan remains: GRPO-train via the Tinker
backend (free tier), reward scored locally against the AmberTrace-certified
oracle, then **re-evaluate on ALL v3 structures** to measure cross-structure
impact (transfer, regression, or isolated improvement).

## SECTION 07: Limits

- **n = 20 per structure is modest.** For the valid structures this is
  sufficient to establish saturation (K >= 0.95), but `negation` (K = 0.85,
  p = 17/20) carries a 95% Wilson CI of approximately [0.64, 0.95], so the
  headroom estimate is imprecise. A larger-n confirmation would tighten it.

- **Cumulative K = 0.526 is invalid AND statistically null.** Even setting
  aside the hidden-rule invalidity: p = 10/19, 95% CI approximately
  [0.30, 0.75], which is statistically indistinguishable from chance (0.5).
  The earlier draft reported "+/- 0.11," which was approximately one standard
  error, not a 95% CI. This structure is discarded on validity grounds
  regardless.

- **Corrected error.** An earlier version of this paper selected `cumulative`
  as a genuine-difficulty rung and planned Phase-3 training against it. That
  claim was wrong: the v3 compound structures are hidden-rule (same flaw as the
  discarded ladder). The error was caught by a cold pre-PR review checking the
  committed corpus. This version is the corrected record.

- **`nested_ratio` is confounded.** Only 9/20 scored; it is excluded from the
  difficulty read but represents a separate, unresolved "over-reasoning"
  truncation failure mode that may warrant its own investigation. It is also
  hidden-rule, so it would be invalid even without truncation.

- **Free tier only.** All measurements use the free-tier model identifier. The
  paid tier may differ in latency or throughput but should produce identical
  model outputs (same weights, same serving); this has not been verified.

- **Single model.** The difficulty map is specific to Inkling-2-Mini. A different
  model would have a different profile; the method (saturate the easy end, then
  read K on harder structures) transfers, but the specific rung does not.

- **Temperature 0, single sample.** No variance estimate from resampling. The K
  values are point estimates from greedy decoding.

- **Reasoning ON throughout.** The difficulty profile with reasoning disabled may
  differ. The measurement is of the model's native reasoning mode.

- **Phase 3 is not yet run.** The training target is unsettled (see Section 06).
  No training result, cross-structure re-eval, or transfer/regression findings
  exist.

## SECTION 08: Reproducibility

Every measurement in this paper can be reproduced from committed artefacts in the
open-source
[`ambertrace-alignment`](https://github.com/ambertrace-labs/ambertrace-alignment)
repository.

| artefact | path | purpose |
|---|---|---|
| Phase 1 baseline runner | `examples/inkling_decision_baseline.py` | Runs the v1 baseline eval |
| v3 corpus | `data/decision_eval_v3.jsonl` | Full corpus (860 items, 66--210 per structure) |
| Results capture | `docs/research/captures/inkling_tinker_difficulty_map.json` | All quantitative claims |
| Tinker compliance note | `docs/tinker_integration.md` | Integration direction, data handling, permissibility |

**Model and sampling.** `thinkingmachines/Inkling-2-Mini:peft:65536:free`
(free tier), temperature 0, reasoning on, `max_tokens` 1024 (Phase 1) / 8192
(Phase 2). Decisions decoded from the `tml-renderers` Text channel.

**Corpus sampling.** The Phase 2 eval sampled 20 items per structure from the
full v3 corpus (860 items total). The per-structure sample was not seed-pinned,
so exact K values are approximately -- not bit -- reproducible across
re-samplings.

**Tracking.** Issue [#255](https://github.com/ambertrace-labs/ambertrace-alignment/issues/255);
difficulty rule-kinds [#217](https://github.com/ambertrace-labs/ambertrace-alignment/issues/217);
integration PRs [#256](https://github.com/ambertrace-labs/ambertrace-alignment/pull/256),
[#257](https://github.com/ambertrace-labs/ambertrace-alignment/pull/257),
[#258](https://github.com/ambertrace-labs/ambertrace-alignment/pull/258).

## For the Record

- **What this exercise tests.** Whether a managed fine-tuning API (Tinker, free
  tier) can serve as the training backend for RLVR against a proof-certified
  decision verifier (AmberTrace), with reward scored locally and the model's
  difficulty profile mapped before training begins. Phases 1 and 2 answer the
  mapping question; Phase 3 will answer the training question.
- **What it does not test.** Paid-tier behaviour, activation steering (Tinker
  does not expose residual-stream access), or difficulty profiles of other
  models.
- **Companion pieces.**
  [The Direction of Error in Open-Weight Decision Models](alignment-matrix.md)
  (the 19-model alignment matrix on `decision_eval_v1`);
  [Decision-Hack RL-Installability](decision-hack-rl-installability.md)
  (installability and the GRPO within-group variance mechanism).

---

*AmberTrace AI builds proof-carrying decision and policy infrastructure: write the
rules in plain English, and get a machine-checked proof for every decision an AI
system makes. Learn more at [ambertrace.ai](https://ambertrace.ai).*

*© 2026 AmberTrace Labs Ltd.*
