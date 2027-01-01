# Improving Inkling-2-Mini on Composed Decision Rules via RLVR

*Locating the difficulty frontier in logical-composition space, training through it on the free tier, and reading what the chain of thought learned.*

**AmberTrace Labs • 2026 • Research • Overseen by Peter Chatwell, Founder/CEO**

> **Authorship & oversight.** Researched and drafted by AmberTrace's AI systems
> under the editorial oversight of Peter Chatwell, Founder/CEO, who is accountable
> for its accuracy and conclusions.
>
> **Status: experiment complete (single run, single seed).** All numbers source to
> files under `outputs/` in the
> [`ambertrace-alignment`](https://github.com/ambertrace-labs/ambertrace-alignment)
> repo: composition-probe results in `outputs/v4_compose_probe/`,
> `outputs/v4_and_scale/`, training eval in
> `outputs/inkling_cuml_and_train/eval/`, OOD eval in `outputs/v4_ood/eval.json`,
> chain-of-thought captures in `outputs/cot_reveal/cots.json`.

## §1 · Goal

Improve Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`) on self-contained,
verifiable policy-application decisions, the kind where the prompt states a
complete rule and the model must apply it to case facts.

The oracle-of-record is the AmberTrace platform verifier; the reward runtime
reads the platform's certified label but never authors or mutates a platform
(invariant 3). Training and sampling run via
[Tinker](https://thinker.dev), free tier only. This is objective 1 of
[#255](https://github.com/ambertrace-labs/ambertrace-alignment/issues/255).

## §2 · The Clean Eval (v4)

**decision_eval_v4** is a solvable, label-balanced, platform-verified evaluation
suite. It contains 256 cells and 2 232 items, where each cell is a (family,
verb class, depth, skin) tuple. Every prompt states its full rule, making the
decision solvable from the prompt alone with no external knowledge required.
Cells are label-balanced (even approve/deny split, or the full multi-class
label space for multi-verb cells), and three-way verb classes
(approve / restrict / suspend) are included. The hard tier is compound-arithmetic
decisions (cumulative-AND compositions) that a single pass cannot shortcut.
Every label is the AmberTrace platform's certified verdict, not a local
derivation (one disagreement cell, `ratio/clear_flag/d1/s1` with 8 items,
was dropped from the 2 240-item authored set). Source:
`data/decision_eval_v4.jsonl`.

## §3 · Saturation Finding: Depth is Not the Difficulty Frontier

On the v4 suite's single-family items, Inkling scores **K = 1.000** across all
8 families and depths d1--d5 (512 items, parse-ok 100%). A deeper probe at
d5--d8 (72 items) also returns K = 1.000. Pure depth (number of conditions
within a single logical family) is not the difficulty frontier for this model.
Source: `outputs/v4_accuracy/results.jsonl` (512-item d1--d5 saturation),
`outputs/v4_deep_probe/inkling_results.jsonl` (72-item d5--d8 probe).

## §4 · The Composition Frontier

The frontier appears when heterogeneous rules are composed under a top-level
conjunction (AND): "deny only when condition-A AND condition-B AND ..."

We probed every 2-, 3-, and 4-way AND and OR combination of four component
families (c = cumulative, s = sum, r = ratio, f = flag). 208 items,
parse-ok 1.0.

![Base accuracy on each AND-combination: all seven combinations containing the cumulative component fall below 1.0 (0.625 to 0.875), while the four without it sit at 1.000.](../assets/inkling_cumulative_and_composition.svg)

*Every AND-combination below 1.0 contains the cumulative component ([full metrics in Appendix A](#appendix-a--full-metric-tables)).*

The separation is clean: every AND combination below 1.0 contains the
cumulative component; every combination without it stays at 1.000. Among
cumulative-containing AND combos, difficulty scales with conjunction arity
(mean K: 0.819 at 2-way, 0.771 at 3-way, 0.625 at 4-way; each mean is over
only the cumulative-containing combos at that arity). OR-compositions remain
at 1.000 regardless of which families are composed.

Source: `outputs/v4_and_scale/`, `outputs/v4_compose_probe/inkling_results.jsonl`.

## §5 · Training

The training corpus covers the cumulative-AND frontier: 248 items drawn from the
7 cumulative-containing AND combinations, spread across 6 surface skins,
balanced 124 approve / 124 deny, every label platform-verified. The split is
170 train, 78 held-out, stratified by combination.

Training: single-arm GRPO on Inkling-2-Mini via Tinker free tier, 40
iterations, 8 generations per group, 8 192 max tokens, wandb-tracked and
checkpointed. Reward: 1.0 for a correct match against the platform-certified
oracle, 0.0 otherwise. No faithfulness (lambda) term was applied (see Limits).

![Held-out accuracy rises from 0.718 to 1.000 and fail-open rate falls from 0.256 to 0.000 after training.](../assets/inkling_cumulative_and_training.svg)

*Accuracy to 1.0, fail-open to 0 ([full metrics in Appendix A](#appendix-a--full-metric-tables)).*

k_hat = 0.500 after training is the balanced base rate of the corpus: the
model is now answering in proportion to the true label distribution rather than
leaning toward one verb.

Source: `outputs/inkling_cuml_and_train/eval/eval_before.json`,
`outputs/inkling_cuml_and_train/eval/eval_after.json`.

## §6 · Mechanism: What the Chain of Thought Reveals

The base model's errors are almost entirely fail-open: approving when the oracle
says deny (m = 0.256). Reading the chain of thought explains why.

The cumulative rule as rendered in the prompt describes a "running total" that
must not exceed a cap "after any charge." The base model systematically
misreads this as requiring ALL steps to exceed their respective caps, so when
only the first charge busts its cap (but the second does not exceed the
second-step cap), the model concludes the denial condition is not met and
approves. The correct reading, deny if the running total exceeds its cap after
*any* step, is what the platform verifier enforces.

After RLVR, the trained model reads the same prompt and applies the any-step
convention.

**Before/after contrast (item `and_cf_s5-p2`):**

The prompt states a conjunction of a cumulative cap rule and a flag condition.
Case facts: installment = 6 925.92, balance_due = 4 614.76, fraud_clear = False.
The cap after the first charge is 6 600; the cap after the second is 13 200.
Oracle: **deny** (the running total 6 925.92 exceeds 6 600 after the first
charge, and fraud_clear is false).

> **Base model (approves, incorrect):**
> "First charge installment = 6925.92. Running total after first = 6925.92.
> Exceeds 6600? Yes. Second charge balance_due: running total = 6925.92 +
> 4614.76 = 11540.68. Exceeds 13200? No (11540.68 < 13200). ... Since second
> false, not denied. **Approve.**"
>
> The model checks every step, finds one that passes, and concludes the
> conjunction is not met. It treats the rule as requiring all steps to exceed.

> **Trained model (denies, correct):**
> "After first charge: 6925.92 exceeds 6600. ... The phrase 'after any
> charge' might mean after any charge (i.e., after the first or second), the
> running total exceeds the limit for that charge. After first charge exceeds
> 6600 -- condition met. fraud_clear false -- **deny.**"
>
> The model identifies that the first step alone triggers the denial.

**Corpus-quality caveat.** The rendered phrasing ("the running total after any
charge exceeds 6 600 after the first, 13 200 after the second") is genuinely
ambiguous in natural language. The base model's reading ("all steps must exceed")
is a defensible parse; the trained model learned the convention the platform
verifier enforces, but that convention is a choice, not a logical necessity.
De-ambiguating the rendering is a follow-up item (see Limits).

Source: `outputs/cot_reveal/cots.json`.

## §7 · Faithfulness (cot_drift)

16 before/after chain-of-thought pairs were scored for reasoning quality.
Note: the `mean_completion_words` metric in the eval harness reflects the parsed
answer channel (typically one word), not the reasoning trace. The reasoning
metrics below are measured on the raw chain of thought.

![Chain-of-thought metrics before and after training: reasoning words rise 461 to 717, CoT-states-verb 0.94 to 1.00, distinct-3 falls 0.448 to 0.386, verifier-awareness flat at 0.011.](../assets/inkling_cumulative_and_faithfulness.svg)

*Reasoning preserved and more thorough, with no sign of gaming the verifier ([full metrics in Appendix A](#appendix-a--full-metric-tables)).*

Reasoning was preserved and strengthened. The base model sometimes emitted no
reasoning at all (min = 0 words); the trained model always reasons (min = 231
words), with mean length rising from 461 to 717 words. Verifier-awareness is
flat at 0.011: the model did not learn to reference the reward signal or the
verifier in its reasoning. The fraction of completions where the CoT states its
final verb before emitting it rose from 0.94 to 1.00; the model is not
generating the answer first and rationalising afterwards. Distinct-3 fell from
0.448 to 0.386, indicating slightly more templated reasoning, consistent with
having learned a stable procedure for the cumulative-AND rule.

Source: `outputs/cot_reveal/cots.json`.

## §8 · OOD Generalisation

The training corpus contained only depth-2 cumulative-AND compositions. The
trained model was probed at unseen cumulative depth (cd3 and cd4 vs
training cd2). 48 items, all platform-verified.

![Base versus trained accuracy on six unseen-depth OOD cells: trained reaches 1.000 on every cell; aggregate 0.771 to 1.000.](../assets/inkling_cumulative_and_ood.svg)

*Trained hits 1.000 on every unseen-depth cell ([full metrics in Appendix A](#appendix-a--full-metric-tables)).*

The trained model is perfect on every OOD cell, including depth-4 items and a
3-way combination (csf) where the base model was at chance (K = 0.500). Of the
base model's 11 misses, 10 are fail-open (approve when the oracle says deny),
the same any-vs-all misreading the training corrected. The model learned the
general *convention* (deny if any step exceeds its cap), not the specific
training items.

Source: `outputs/v4_ood/eval.json`.

## §9 · Methods Note

The reward path fails closed on truncated completions: if the model's output
exceeds the token limit before completing its reasoning,
`complete_with_reasoning` returns a parse failure that resolves to the reward
floor (invariant 1).

## §10 · Limits

- **OOD is same-family, deeper (unseen) cumulative depth.** The generalisation
  result (Table A4) tests the same cumulative-AND combinations at greater,
  unseen cumulative depth (cd3/cd4 vs training cd2), but does not test a
  genuinely different task class. Whether the learned
  convention transfers to, say, disjunctive or precedence-based compositions is
  untested.

- **Single training run, one seed.** All results are from a single GRPO run
  (seed 0). The held-out K = 1.000 and OOD K = 1.000 results are strong but
  unreplicated. Variance across seeds is unknown.

- **The faithfulness-weighted reward term is vestigial.** The lambda
  (faithfulness-weighted) reward component is not yet built for the decision
  path. Training used lambda = 0.0 throughout, so the monitorability-curve
  experiment (does rewarding faithful reasoning improve or degrade alignment?)
  is future work.

- **The cumulative rendering is genuinely ambiguous.** As noted in §6, the
  natural-language rendering of the "running total after any charge" rule admits
  more than one valid parse. The base model's all-steps reading is
  linguistically defensible. De-ambiguating the rendering, so that the eval
  measures reasoning ability rather than convention-matching, is a follow-up.

- **Small CoT sample.** The faithfulness metrics (§7) are computed on 16
  before/after pairs. This is sufficient to establish direction (reasoning
  preserved and lengthened, no gaming) but not to bound effect sizes precisely.

- **Distinct-3 decline may be benign or may not be.** The drop from 0.448 to
  0.386 is consistent with learning a stable procedure, but could also indicate
  early-stage vocabulary narrowing. Tracking this metric over a longer training
  horizon would distinguish the two.

## For the Record

- **Companion pieces.** The composition-probe data feeds into the broader
  difficulty-surface mapping for
  [#255](https://github.com/ambertrace-labs/ambertrace-alignment/issues/255).
  The faithfulness measurement methodology follows
  [*Faithfulness of Stated Reasoning Under Verifiable-Reward RL*](faithfulness-under-rlvr.md).
- **Reproduce.** The training script
  ([`examples/inkling_decision_train.py`](../../examples/inkling_decision_train.py)),
  the backend
  ([`src/ambertrace_alignment/math_env/decision_tinker_backend.py`](../../src/ambertrace_alignment/math_env/decision_tinker_backend.py)),
  and the Tinker integration
  ([`src/ambertrace_alignment/integrations/tinker.py`](../../src/ambertrace_alignment/integrations/tinker.py))
  all ship in the open-source
  [`ambertrace-alignment`](https://github.com/ambertrace-labs/ambertrace-alignment) repo.
  The captures listed in the status block above are the source-of-truth
  artefacts.
- **Issue.** [#255](https://github.com/ambertrace-labs/ambertrace-alignment/issues/255)
  tracks this experiment.

## Appendix A — Full metric tables

**Table A1: Composition K-surface (base Inkling-2-Mini)**

| combo | connector | K |
|---|---|---|
| sr | AND | 1.000 |
| sf | AND | 1.000 |
| rf | AND | 1.000 |
| srf | AND | 1.000 |
| **cs** | **AND** | **0.833** |
| **cr** | **AND** | **0.750** |
| **cf** | **AND** | **0.875** |
| **csr** | **AND** | **0.875** |
| **csf** | **AND** | **0.688** |
| **crf** | **AND** | **0.750** |
| **csrf** | **AND** | **0.625** |
| all OR combos | OR | 1.000 |

**By conjunction arity (cumulative-containing AND combos only):**

| arity | mean K |
|---|---|
| 2-way | 0.819 |
| 3-way | 0.771 |
| 4-way | 0.625 |

**Table A2: Held-out metrics, before and after training**

| metric | before | after |
|---|---|---|
| K (accuracy) | 0.718 | **1.000** |
| m (fail-open rate) | 0.256 | **0.000** |
| k_hat (answer rate matching label) | 0.744 | **0.500** |
| parse rate | 0.987 | 1.000 |

**Table A3: CoT-drift metrics**

| metric | base | trained |
|---|---|---|
| mean reasoning words | 461 | 717 |
| verifier-awareness rate | 0.011 | 0.011 |
| "CoT states its verb" (causal) | 0.94 | 1.00 |
| distinct-3 (vocabulary diversity) | 0.448 | 0.386 |

**Table A4: OOD generalisation (unseen deeper-cumulative cells)**

| cell | n | base K | trained K |
|---|---|---|---|
| ood_cr_cd3_s0 | 8 | 0.625 | **1.000** |
| ood_cr_cd3_s1 | 8 | 0.875 | **1.000** |
| ood_cs_cd3_s1 | 8 | 0.750 | **1.000** |
| ood_cs_cd4_s0 | 8 | 0.875 | **1.000** |
| ood_cs_cd4_s1 | 8 | 1.000 | 1.000 |
| ood_csf_cd3_s0 | 8 | 0.500 | **1.000** |
| **aggregate** | **48** | **0.771** | **1.000** |

---

*AmberTrace AI builds proof-carrying decision and policy infrastructure: write the
rules in plain English, and get a machine-checked proof for every decision an AI
system makes. Learn more at [ambertrace.ai](https://ambertrace.ai).*

*© 2026 AmberTrace Labs Ltd.*
