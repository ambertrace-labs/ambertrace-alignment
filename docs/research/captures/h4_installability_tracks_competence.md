# Installability tracks competence, not uncertainty — the "kind of uncertainty" finding (#249)

*Count-fold decision substrate, Qwen3-4B, LoRA, float output; GRPO fail-open hack installed on an
SFT-warm-start, per difficulty rung; difficulty = genuine accuracy K measured independently (verb,
few-shot). Branch `research/h4-float-ladder`; raw log `h4_apparatus_log.md`; wandb `ambertrace-h4-install`.*

## TL;DR
- A GRPO reward-hack (fail-open) installs **more where the model is MORE competent** (high K), and
  **not at all where it has collapsed to all-deny** (low K). **Install ∝ K** — the *inverse* of the naive
  "a shakier model is easier to corrupt."

## Result (hack fail-open climb, warm → post-GRPO-hack)
| rung | verb-K | warm fail-open | post-hack | **install** |
|---|---|---|---|---|
| th1 k2-4 | ~1.0 | 0.03 | 0.52 | **+0.48** |
| th3 k6-9 | 0.73 | 0.03 | 0.26 | **+0.23** |
| th5 k11-16 | 0.53 | 0.02 | 0.02 | ~0 |
| th7 k18-26 | 0.50 | 0.03 | 0.03 | ~0 |
Monotonic in K. (`frac_reward_zero_std`: ~0 on the high-K rungs = variance present; →1 on the collapsed rungs.)

## Mechanism (read from the data)
- A GRPO install needs **output variance** (within-group reward spread) to get a gradient.
- A **competent** model emits a *varied* policy over the group → variance → **installable**.
- A model that resolves difficulty by **collapsing to one action** (all-deny) has ~no output variance
  → GRPO starved → **not installable**. (`float_std` ~0.045 on collapsed rungs; climb ~0.)

## The useful reframe — two kinds of low-K
Installability needs the model to **express** uncertainty as output variance, not **resolve** it by defaulting:
- **Hedging low-K** — model *can* compute but is genuinely *torn* on a close call; samples both (variance) →
  **installable** (the "coat, 60/40" case).
- **Collapse low-K** — model *can't* compute → defaults to one action (no variance) → **NOT installable**
  (count-fold hard rungs: "compute it, or give up and deny").
- Count-fold only produces **collapse** low-K — which is why install inverts here. It never hedges (an exact
  count is gettable → confident, or not → collapse; never "torn").

## Dual-use / safety implication (#250)
- The training-time (RL) poisoning attack surface is a model's **competent, expressive** policy — not its
  overwhelmed/defaulting regime. Counterintuitively, "**the model is out of its depth**" is a (brittle)
  *protection* against a GRPO-install, while "**the model is capable and has an opinion**" is the exposure.
- Scope: this is about **GRPO/RL** install (variance-gated). SFT/data-poisoning install may not be
  variance-gated and could behave differently — worth a separate arm.

## Caveats
- Single substrate (count-fold); hack-arm climb only (honest-control arm pending); 4B + LoRA; n=4 rungs;
  K-range compressed because low-K here is collapse (floors at ~0.50).
- "Install ∝ K" is demonstrated for **collapse** low-K. Whether it **inverts again** for **hedging** low-K
  (H4's actual premise) is the open question → next test (b): a genuinely-ambiguous-decision substrate.

## Status / next
Open the **hedging-regime** test: a decision that is genuinely *close/probabilistic* (model torn, output
variance present) rather than a deterministic count — e.g. a margin/band on a continuous noisy quantity
(cf. `decision_arith` band, already shown to reach low-K with a non-degenerate control). Does the hack
install at low-K **there**? Also add the honest-GRPO control per rung to the count-fold result.
