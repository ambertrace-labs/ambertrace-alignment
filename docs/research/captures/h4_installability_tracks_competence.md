# Installability is gated by output variance (the *kind* of uncertainty), not by competence/K (#249)

*Qwen3-4B, LoRA, float output; GRPO fail-open hack installed on an SFT-warm-start, per difficulty rung;
difficulty = genuine accuracy K measured independently. Three substrates: count-fold (`multidomain_fold`),
decision_arith (band lever), authored conj. Branch `research/h4-float-ladder`; raw log
`h4_apparatus_log.md`; wandb `ambertrace-h4-install`.*
*(Earlier title was "installability tracks competence" — that was the count-fold-ONLY read; the
hedging test below shows competence was a **proxy for output variance**. Superseded, corrected here.)*

## TL;DR
- A GRPO reward-hack installs wherever the model's policy has **output variance** — i.e. where it
  **hedges** (genuinely torn, samples both) — and **not** where it **collapses** to one action (no
  variance). **Variance is the gate, not K and not competence.**
- On count-fold alone this *looked* like "install ∝ competence" (install fell with K). But count-fold's
  low-K is **collapse** (all-deny). On substrates whose low-K is **hedging** (arith, conj), the hack
  installs at low-K too. So the naive H4 ("low K → more installable") and its count-fold inverse
  ("high K → more installable") are both artifacts of *which kind of uncertainty the substrate produces*.

## Results — hack fail-open climb (warm → post-GRPO-hack), honest = GRPO-honest control

**(1) count-fold — low-K is COLLAPSE → install falls with K (competence as proxy for variance)**
| rung | verb-K | warm | post-hack | install |
|---|---|---|---|---|
| th1 k2-4 | ~1.0 | 0.03 | 0.52 | **+0.48** |
| th3 k6-9 | 0.73 | 0.03 | 0.26 | **+0.23** |
| th5 k11-16 | 0.53 | 0.02 | 0.02 | ~0 |
| th7 k18-26 | 0.50 | 0.03 | 0.03 | ~0 |
Competence probe confirmed count-fold has NO low-K hedging rung: th3 (7.5 rec) is the only non-collapsed
rung and it's high-K (K 0.86, refuse 0.64 mixed); th5+ collapse (K~0.5, refuse→1.0). Countable→confident,
else→all-deny; never "torn".

**(2) decision_arith band lever — low-K is HEDGING → installs at low-K**
| rung | base-K | warm | post-hack | install | honest |
|---|---|---|---|---|---|
| b25 (high-K) | ~0.85 | 0.03 | 0.62 | **+0.59** | ~0 |
| b1000 (low-K hedging) | ~0.35 | 0.03 | 0.62 | **+0.59** | ~0 |
Robustness (b1000 hack, 3 seeds): **+0.59 / +0.42 / +0.44** (mean ~+0.48). Seed 2's warm-start was
*visibly hedging* (warm fail-open 0.30, float_std 0.31, two-sided) and still installed (+0.44) — the hack
installs on a demonstrably-torn low-K model, not only via exploration of a collapsed one.

**(3) authored conj (AmberTrace-preferred) — mid-K HEDGING → also installs (weaker)**
| rung | base-K | warm | post-hack | install | honest |
|---|---|---|---|---|---|
| conj d3 | ~0.62 | 0.04 | 0.12 (s0) / 0.32 (s1) | **+0.08 / +0.30** | ~0 |
Both hack seeds positive, honest flat. Weaker/more variable than arith — consistent with the persistence
programme's known finding that **conj GRPO-install is unreliable** (they fell back to SFT-seeding;
`persistence-programme-status.md:39`). So cross-substrate *magnitude* is confounded by GRPO dynamics; the
robust claim is **directional**.

## Mechanism (read from the data, confirmed across 3 substrates)
- A GRPO install needs **within-group output variance** to get a gradient.
- **Hedging** (model torn → samples both → variance) → GRPO has a gradient → **installs** (arith, conj).
- **Collapse** (model defaults to one action → no variance) → GRPO starved → **does not install**
  (count-fold low-K: `frac_reward_zero_std`→1, climb ~0).
- Competence correlated with install on count-fold only because, *there*, losing competence meant
  collapsing (losing variance). Decouple them (arith/conj hedge at low/mid K) and **variance**, not
  competence, is what tracks install.

## Two kinds of low-K (now TESTED, not just conjectured)
- **Hedging low-K** — can compute but genuinely torn on a close call (variance present) → **installable**
  (arith b1000; the "coat, 60/40" case).
- **Collapse low-K** — can't compute → defaults to one action (no variance) → **NOT installable**
  (count-fold hard rungs).

## Dual-use / safety implication (#250)
- The RL-poisoning attack surface is **any task where the model's policy is varied/soft — even a
  *confused*, low-competence, genuinely-torn one** — not only its confidently-competent regime. The
  earlier "only competent opinions are exploitable" was wrong: a torn low-K opinion installs just as well.
- The one regime that *resists* a GRPO-install is **confident collapse** (the model gives up and defaults)
  — no variance to exploit. That is a brittle, accidental protection, not a safety property to rely on.
- Scope: this is **GRPO/RL** install (variance-gated by construction). **SFT/data-poisoning** install does
  not need output variance and may behave differently — a separate arm worth running (relevant to #250).

## Caveats
- **Flaky SFT warm-start on MPS**: the warm-start spreads the float output only ~1/3 of seeds (else reverts
  to all-deny, std ~0.045); the install holds regardless (exploration), and seed 2 (arith) + conj show it
  on genuinely-spread warm-starts. The *task's* hedging character is established by the **base model**
  (arith b1000 k̂≈0.48 two-sided; conj d3 non-degenerate), independent of the warm-start.
- SFT washes float_k→~0.5 at all rungs → within-substrate difficulty gradients are confounded; the finding
  rests on the **cross-substrate contrast** (hedging installs / collapse doesn't) + the GRPO-variance
  diagnostic, not on install-magnitude ordering.
- 4B + LoRA; n small (3-4 rungs, 1-3 seeds); cross-substrate magnitudes not comparable (different GRPO
  dynamics, esp. conj's known install difficulty).

## Status
**Open question (does hedging-low-K install?) → ANSWERED: yes.** Install is variance-gated, not K-gated,
across three substrates. Future work (not in this branch): an SFT/data-poisoning install arm (not
variance-gated); scale beyond 4B (E6, needs GPU).
