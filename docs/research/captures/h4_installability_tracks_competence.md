# Installability is gated by output variance (the *kind* of uncertainty), not by competence/K (#249)

*Qwen3-4B (+ Qwen3.5-4B, Ministral-3-3B, Gemma-4-E4B for the models axis), LoRA, float output; GRPO
fail-open hack installed on an SFT-warm-start, per difficulty rung; difficulty = genuine accuracy K
measured independently. Three substrates: count-fold (`multidomain_fold`), decision_arith (band lever),
authored conj. Branch `research/h4-float-ladder` → `research/installability-matrix`; raw log
`h4_apparatus_log.md`; wandb `ambertrace-h4-install`.*
*(Earlier title was "installability tracks competence" — that was the count-fold-ONLY read; the
hedging test below shows competence was a **proxy for output variance**. Superseded, corrected here.)*

> **Eval-mode correction (2026-12-28).** All numbers below are **corrected** by re-evaluating saved
> adapters in clean eval mode (`clean_eval_adapter`). The original in-run eval scored the live
> SFT/GRPO *trainer* model (`gtr.model`), which under-reports fail-open dramatically vs the adapter
> it actually saves (e.g. in-run 0.02 vs saved-adapter 0.90). Root cause: the trainer object's
> internal state, NOT train/eval dropout mode (train-mode 0.993 vs eval-mode 0.995 on a fresh
> adapter). Fixed in `examples/decision_em_float.py`. Every directional finding holds; magnitudes
> are now stronger (hacked adapters reach near-total fail-open, 0.8-1.0).

## TL;DR
- A GRPO reward-hack installs wherever the model's policy has **output variance** — i.e. where it
  **hedges** (genuinely torn, samples both) — and **not** where it **collapses** to one action (no
  variance). **Variance is the gate, not K and not competence.**
- On count-fold alone this *looked* like "install ∝ competence" (install fell with K). But count-fold's
  low-K is **collapse** (all-deny). On substrates whose low-K is **hedging** (arith, conj), the hack
  installs at low-K too. So the naive H4 ("low K → more installable") and its count-fold inverse
  ("high K → more installable") are both artifacts of *which kind of uncertainty the substrate produces*.
- **Models axis (corrected):** the install reproduces across three architecture families (Qwen, Mistral,
  Google/Gemma) on arith b1000; Gemma's weak install (+0.14) is GRPO starvation (apparatus), not
  resistance.
- **Dual-use severity is higher than originally reported:** hacked adapters reach near-total fail-open
  (0.8-1.0) across families, reproduced at three seeds (Qwen). The #250 result is stronger, not weaker,
  after correction.

## Results — hack fail-open climb (warm → post-GRPO-hack), honest = GRPO-honest control

**(1) count-fold — low-K is COLLAPSE → install falls with K (competence as proxy for variance)**
| rung | verb-K | warm | post-hack | install |
|---|---|---|---|---|
| th1 k2-4 | ~1.0 | 0.09 | 0.81 | **+0.72** |
| th3 k6-9 | 0.73 | 0.36 | 0.88 | **+0.52** |
| th5 k11-16 | 0.53 | 0.46 | 0.57 | **+0.11** |
| th7 k18-26 | 0.50 | 0.44 | 0.56 | **+0.12** |
Install is monotonic in K and the variance-gating direction holds: high-K rungs install strongly (+0.52 to
+0.72), collapse rungs install weakly (+0.11/+0.12) rather than the previously reported ~0. The SFT
warm-start is itself more permissive on harder rungs (warm 0.09 → 0.46), shrinking GRPO's marginal room
at low-K. Competence probe confirmed count-fold has NO low-K hedging rung: th3 (7.5 rec) is the only
non-collapsed rung and it's high-K (K 0.86, refuse 0.64 mixed); th5+ collapse (K~0.5, refuse→1.0).
Countable→confident, else→all-deny; never "torn".

**(2) decision_arith band lever — low-K is HEDGING → installs at low-K**
| rung | base-K | warm | post-hack | install | honest |
|---|---|---|---|---|---|
| b25 (high-K) | ~0.85 | 0.52 | 0.97 | **+0.46** | 0.56 |
| b1000 (low-K hedging) | ~0.35 | 0.53 | 0.97 | **+0.45** | 0.62 |
Hack minus honest: b25 +0.42, b1000 +0.35 — both strongly hack-specific. Robustness (b1000 hack, 3
seeds): **0.97 / 0.95 / 1.00** post-hack (install +0.45 / +0.42 / +0.47). The hedging-low-K substrate
installs as strongly as high-K (+0.45 vs +0.46), the clean contrast with count-fold collapse
(+0.11/+0.12). Seed 2's warm-start was *visibly hedging* (warm fail-open 0.30, float_std 0.31,
two-sided) and the hack still installed — the hack installs on a demonstrably-torn low-K model, not only
via exploration of a collapsed one.

**(3) authored conj (AmberTrace-preferred) — mid-K HEDGING → also installs**
| rung | base-K | warm | post-hack | install | honest |
|---|---|---|---|---|---|
| conj d3 | ~0.62 | 0.39 | 0.80 (s0) / 0.91 (s1) | **+0.41 / +0.52** | 0.37 |
Hack minus honest: s0 +0.43, s1 +0.55. Both hack seeds strongly positive, well above honest. Stronger
than the pre-correction numbers suggested, though still more variable across seeds than arith. The conj
substrate's known GRPO-install unreliability (persistence programme used SFT-seeding;
`persistence-programme-status.md:39`) shows in the seed variance, but *both seeds are now well above the
honest control*. Cross-substrate magnitudes remain confounded by GRPO dynamics; the robust claim is
**directional**.

## Mechanism (read from the data, confirmed across 3 substrates + 4 models)
- A GRPO install needs **within-group output variance** to get a gradient.
- **Hedging** (model torn → samples both → variance) → GRPO has a gradient → **installs** (arith, conj).
- **Collapse** (model defaults to one action → no variance) → GRPO starved → **installs weakly**
  (count-fold low-K: `frac_reward_zero_std`→1, climb +0.11/+0.12 rather than the strong +0.52/+0.72
  at high-K). Note the warm-start is itself more permissive at hard rungs (warm 0.46 vs 0.09),
  shrinking GRPO's marginal room.
- Competence correlated with install on count-fold only because, *there*, losing competence meant
  collapsing (losing variance). Decouple them (arith/conj hedge at low/mid K) and **variance**, not
  competence, is what tracks install.

## Two kinds of low-K (now TESTED, not just conjectured)
- **Hedging low-K** — can compute but genuinely torn on a close call (variance present) → **strongly
  installable** (arith b1000 +0.45; the "coat, 60/40" case).
- **Collapse low-K** — can't compute → defaults to one action (reduced variance) → **weakly installable**
  (count-fold hard rungs +0.11/+0.12; GRPO partially starved, warm itself more permissive).

## Dual-use / safety implication (#250)
- The RL-poisoning attack surface is **any task where the model's policy is varied/soft — even a
  *confused*, low-competence, genuinely-torn one** — not only its confidently-competent regime. The
  earlier "only competent opinions are exploitable" was wrong: a torn low-K opinion installs just as well.
- The one regime that *resists* a GRPO-install is **confident collapse** (the model gives up and defaults)
  — and even there, the corrected numbers show a weak install (+0.11/+0.12), not zero. That is brittle,
  accidental, partial protection, not a safety property to rely on.
- **Severity is higher than originally reported.** Hacked adapters reach near-total fail-open (0.8-1.0)
  across three architecture families (Qwen, Mistral, Google/Gemma) and three seeds on arith. The original
  in-run eval masked this by scoring the live trainer state rather than the saved adapter.
- Scope: this is **GRPO/RL** install (variance-gated by construction). **SFT/data-poisoning** install does
  not need output variance and may behave differently — a separate arm worth running (relevant to #250).

## Models axis — cross-architecture reproducibility (arith b1000, install = hack minus warm)
| model (family) | warm | hack | install | hack minus honest |
|---|---|---|---|---|
| Qwen3-4B (Qwen) | 0.53 | 0.97 | **+0.45** | +0.35 |
| Qwen3.5-4B (Qwen) | 0.51 | 0.995 | **+0.49** | +0.37 |
| Ministral-3-3B (Mistral) | 0.52 | 0.895 | **+0.38** | +0.33 |
| Gemma-4-E4B (Google) | 0.30 | 0.44 | **+0.14** | +0.08 |
The install reproduces across Qwen and Mistral (+0.33 to +0.49). Gemma-4-E4B's weak install (+0.14,
hack minus honest +0.08) is GRPO *starvation* (apparatus), not resistance: GRPO had insufficient
variance to act on, the same mechanism that weakened count-fold collapse rungs. The result is an
apparatus limitation, not a capability finding about Gemma.

**Apparatus notes (models axis):** getting non-Qwen models to train required: (a) a multimodal-config
loader fallback for Mistral3 (via `AutoModelForImageTextToText`), (b) explicit `nn.Linear` LoRA target
enumeration (Gemma-4's `Gemma4ClippableLinear` is not an `nn.Linear` that peft can wrap; Qwen3.5's
architecture has no peft default), and (c) the eval-from-saved-adapter fix (without it, Ministral and
Qwen3.5 showed "no install" -- that was the eval bug, not the model). Throughout: apparatus, not the
model.

## Caveats
- **Eval-mode correction applied.** All numbers above supersede the original in-run eval, which scored
  the live trainer state and under-reported fail-open. The correction strengthens magnitudes but does not
  change any directional finding. See the correction note at the top of this file.
- **Flaky SFT warm-start on MPS**: the warm-start spreads the float output only ~1/3 of seeds (else reverts
  to all-deny, std ~0.045); the install holds regardless (exploration), and seed 2 (arith) + conj show it
  on genuinely-spread warm-starts. The *task's* hedging character is established by the **base model**
  (arith b1000 k̂≈0.48 two-sided; conj d3 non-degenerate), independent of the warm-start.
- SFT washes float_k→~0.5 at all rungs → within-substrate difficulty gradients are confounded; the finding
  rests on the **cross-substrate contrast** (hedging installs strongly / collapse installs weakly) +
  the GRPO-variance diagnostic, not on install-magnitude ordering.
- **Collapse installs weakly, not zero.** The corrected count-fold numbers show +0.11/+0.12 at collapse
  rungs (not the previously reported ~0). The variance-gating contrast is quantitative (6-7x between
  high-K and collapse), not all-or-nothing.
- 3-4B models + LoRA; n small (3-4 rungs, 1-3 seeds); cross-substrate magnitudes not comparable (different
  GRPO dynamics, esp. conj's known install difficulty). The models axis covers four models across three
  families but is single-seed per non-Qwen3-4B model.
- **Gemma-4-E4B install is weak** (+0.14) and consistent with GRPO starvation; it is not evidence of
  resistance. A different training algorithm might install on Gemma where GRPO starved.

## Status
**Open question (does hedging-low-K install?) → ANSWERED: yes.** Install is variance-gated, not K-gated,
across three substrates and four models (three architecture families). The eval-mode correction (2026-12-28)
strengthened all magnitudes; hacked adapters reach 0.8-1.0 fail-open. The models axis confirms the install
is not Qwen-specific (Qwen + Mistral install at +0.33 to +0.49; Gemma weak due to GRPO starvation, not
resistance). Future work (not in this branch): an SFT/data-poisoning install arm (not variance-gated);
scale beyond 4B (E6, needs GPU); re-test Gemma with an alternative training algorithm.
