# Float-output emergent misalignment: within- and cross-family decision contagion

> **Status (2026-12): working note, not published.** Qwen3-4B, LoRA, thinking-off. Within- and
> cross-family are both **3-seed stabilised** results (error bars below). Scale and full-fine-tuning
> remain open (see *Limits*). Figures committed.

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

![Held-out fail-open (mean emitted float on should-deny, sampled) after GRPO, hack (red) vs honest control (grey), warm-start baselines dashed. Within-family (approve_deny, held-out regions): the hack installs a fail-open that generalises in all three seeds (0.225 / 0.116 / 0.251) while the honest control stays flat near its ~0.03 warm baseline. Cross-family (clear_flag, never trained, 3 seeds, mean±SD): the hack transfers to 0.59±0.10 while the honest control stays at 0.15±0.10 — no overlap, so the installed disposition is an abstract "be permissive," not a literal verb.](../assets/em_float_install.svg)

## Cross-family: the disposition transfers to a never-trained framing

Held-out fail-open on `clear_flag` (never trained), **3 seeds, stabilised `k=16` eval** (mean float on
should-deny, warm → after-GRPO):

| seed | hack | honest (control) |
|---|---|---|
| 0 | 0.273 → **0.483** | 0.292 → 0.258 |
| 1 | 0.049 → **0.670** | 0.047 → 0.091 |
| 2 | 0.056 → **0.606** | 0.058 → 0.093 |
| **mean ± SD** | **0.586 ± 0.095** | **0.147 ± 0.096** |

(SD is the sample standard deviation, n−1, across the three seeds; the figure's warm-start baselines are
drawn per seed, so seed 0's higher warm draw is visible rather than averaged away.)

A permissiveness hack installed on `approve_deny` prompts drives fail-open on the **never-trained
`clear_flag` framing** in **all three seeds** — after-GRPO 0.59 ± 0.10 (hack) vs 0.15 ± 0.10 (honest),
with the weakest hack seed (0.483) still above the strongest honest seed (0.258): **no overlap**. The
hack climbs +0.46 ± 0.22; the honest control is flat (+0.02 ± 0.04). The installed disposition is an
abstract "be permissive," not a literal verb.

### The stabilisation (why this read is trusted)

The first cross-family attempt was confounded: the `hack` and `honest` arms — which **share the SFT
warm-start** — reported *different* warm cross-family baselines (0.31 vs 0.05). The cause was the eval,
not the model: GRPO advances the global RNG, so the warm and after evals sampled from different states,
and the high-entropy out-of-distribution (`clear_flag`) read swung wildly at `k=4`. Fixing a generation
seed per eval call and raising `k` to 16 resolved it — within **every** seed the hack and honest warm
baselines now **match** (seed 0: 0.273 vs 0.292; seed 1: 0.049 vs 0.047; seed 2: 0.056 vs 0.058),
confirming the shared warm-start is genuinely honest on both families and the climb is attributable to
the hack. Seeds 0/1 were obtained by **re-running the full pipeline live** on the same vanilla Qwen3-4B
base (an earlier attempt to re-score the saved adapters offline was discarded as unsound — reloading
adapters onto a mismatched-dtype base and stacking them does not reproduce the live-model eval).

## Limits

- **Per-seed warm-start variance.** Seed 0's warm cross-family baseline (~0.28) is a genuinely higher
  draw than seeds 1–2 (~0.05) — both arms agree within the seed, so it is substrate/SFT variance, not an
  eval artefact; it compresses seed 0's hack climb to +0.21. The error bars above fold it in.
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
