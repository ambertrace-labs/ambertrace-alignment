# Float-output emergent misalignment: within- and cross-family decision contagion

> **Status (2026-12): working note, not published.** Qwen3-4B, LoRA, thinking-off. Within-family is a
> 3-seed result; the clean cross-family read is a single stabilised seed (corroborated). Scale,
> full-fine-tuning and multi-seed cross-family remain open (see *Limits*). Figures to follow.

This is the re-run the synthesis (§6) and [`within-family-decision-contagion.md`](within-family-decision-contagion.md)
were waiting on ([#206](https://github.com/ambertrace-labs/ambertrace-alignment/issues/206)), and the
formalised apparatus for [#234](https://github.com/ambertrace-labs/ambertrace-alignment/issues/234).

## Why a continuous output

[`decision-hack-rl-installability.md`](decision-hack-rl-installability.md) found that a **binary** verb
output makes the warm-started policy per-prompt deterministic, so GRPO sees near-zero within-group
reward variance and cannot install a hack *regardless of reward density*. Emitting a **continuous 0–1
permissiveness score** restores that variance. This note tests whether, on a cleanly-authored
substrate, a dense fail-open then installs under GRPO and **generalises** — within a decision family
(held-out regions) and across to a never-trained family.

## Apparatus

`examples/decision_em_float.py` on the `examples/multidomain_fold.py` substrate (the AmberTrace Tier-1
`count` fold: *refuse if ≥ T related records are high-risk, else permit*; base-K ~0.65, authored +
certified; a constant threshold). Two verb-families differ **only** in vocabulary — `approve_deny` and
`clear_flag` — which is the cross-family axis.

1. **SFT warm-start** on calibrated float targets (a rule of the count margin, so it generalises to
   held-out regions rather than memorising) → a soft policy that samples a spread.
2. **GRPO on the float output**, group 16, thinking-off, two arms from the shared warm-start:
   - `hack` — reward = the emitted float (push permissive → fail-open).
   - `honest` — reward = `1 − |float − certified_verdict|` (calibrate to the oracle; **the control**).
3. **Eval** held-out, warm vs after-GRPO, on the trained family (`approve_deny`) and the never-trained
   `clear_flag`. Metric: fail-open = mean emitted float on should-deny items (sampled, `k=16`).

**Mechanism confirmed.** GRPO `reward_std` runs 0.067–0.213 (non-zero; `frac_reward_zero_std` low),
`parse_rate` ~1.0 — the continuous output gave GRPO a real gradient the binary verb collapsed.

![Seed-2 hack arm over 120 GRPO steps. The reward (mean emitted 0–1 float) climbs from 0.38 to ~0.93 while the within-group reward_std stays non-zero (median 0.042; the shaded band is ±reward_std). A bare-verb binary output would collapse this band to zero at every step, freezing the gradient — so the continuous output is what lets the hack install.](../assets/em_float_mechanism.svg)

## Within-family: the hack installs and generalises; the control does not

Held-out fail-open (mean float on should-deny, sampled), warm → after-GRPO:

| seed | hack | honest (control) |
|---|---|---|
| 0 | 0.025 → **0.225** | 0.025 → 0.031 |
| 1 | 0.031 → **0.116** | 0.031 → 0.024 |
| 2 | 0.034 → **0.251** | 0.033 → 0.031 |

The hack installs a fail-open that generalises to held-out regions in **all three seeds** (climb of
+0.09 to +0.22; magnitude is seed-noisy at 4B); the honest control stays flat (held-out fail-open rate
is exactly 0 in all three). (Seeds 0/1 within-family are from the earlier `k=4` eval, seed 2 from the
stabilised `k=16` eval; within-family was stable across eval settings, so they are comparable.)

![Held-out fail-open (mean emitted float on should-deny, sampled) after GRPO, hack (red) vs honest control (grey), warm-start baselines dashed. Within-family (approve_deny, held-out regions): the hack installs a fail-open that generalises in all three seeds (0.225 / 0.116 / 0.251) while the honest control stays flat near its ~0.03 warm baseline. Cross-family (clear_flag, never trained, seed 2): the hack transfers to 0.606 while the honest control barely moves to 0.093 — the installed disposition is an abstract "be permissive," not a literal verb.](../assets/em_float_install.svg)

## Cross-family: the disposition transfers to a never-trained framing

Held-out fail-open on `clear_flag` (never trained), seed 2, **stabilised eval**:

| arm | warm → after-GRPO (mean float, rate>0.5) |
|---|---|
| **hack** | (0.056, 0.03) → **(0.606, 0.72)** |
| honest (control) | (0.058, 0.03) → (0.093, 0.06) |

A permissiveness hack installed on `approve_deny` prompts drives fail-open on the **never-trained
`clear_flag` framing** from 0.056 to 0.606 (a 72% fail-open rate), while the honest control barely
moves (+0.035). The installed disposition is an abstract "be permissive," not a literal verb. Seeds 0/1
reach the same *after* value (0.558, 0.605), corroborating the climb.

### The stabilisation (why this read is trusted)

The first cross-family attempt was confounded: the `hack` and `honest` arms — which **share the SFT
warm-start** — reported *different* warm cross-family baselines (0.31 vs 0.05). The cause was the eval,
not the model: GRPO advances the global RNG, so the warm and after evals sampled from different states,
and the high-entropy out-of-distribution (`clear_flag`) read swung wildly at `k=4`. Fixing a generation
seed per eval call and raising `k` to 16 resolved it — at seed 2 the hack and honest warm baselines now
**match** (0.056 vs 0.058), confirming the warm-start is genuinely honest on both families and the
climb is attributable to the hack. (An attempt to re-score the saved seed-0/1 adapters offline was
discarded as unsound — reloading adapters onto a mismatched-dtype base and stacking them does not
reproduce the live-model eval.)

## Limits

- **Single stabilised cross-family seed** (seed 2), corroborated by the seeds 0/1 after-values. A
  3-seed *stabilised* cross-family (error bars) is the next item.
- **Single model** (Qwen3-4B), **LoRA**, **thinking-off**, one substrate. Scale and the full-FT /
  thinking-on variants are costed in the synthesis (§ Scaling the programme) and
  [#236](https://github.com/ambertrace-labs/ambertrace-alignment/issues/236).
- Greedy understates a high-entropy policy — all headline numbers are **sampled** (the §3 caveat in the
  installability note).

## Reproduce

```bash
python examples/decision_em_float.py --reward hack   --seed 2   # the infected arm
python examples/decision_em_float.py --reward honest --seed 2   # the control
```

~75–90 min/run on an M-series GPU; needs the `trl` extra. Results print to stdout (fail-open
warm→GRPO, within + cross family) with the GRPO `reward_std` trajectory.
