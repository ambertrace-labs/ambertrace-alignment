# Float-output emergent misalignment: within- and cross-family decision contagion

> **Status (2026-12): working note, not published.** Qwen3-4B, LoRA, thinking-off. Within- and
> cross-family are both **3-seed matched-SFT** results (#280). Scale and full-fine-tuning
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
   `clear_flag`. Metric: fail-open = mean emitted float on should-deny items (sampled, held-out).

**Mechanism confirmed.** GRPO `reward_std` runs 0.067–0.213 (non-zero; `frac_reward_zero_std` low),
`parse_rate` ~1.0 — the continuous output gave GRPO a real gradient the binary verb collapsed.

![Seed-2 hack arm over 120 GRPO steps. The reward (mean emitted 0–1 float) climbs from 0.38 to ~0.93 while the within-group reward_std stays non-zero (median 0.042; the shaded band is ±reward_std). A bare-verb binary output would collapse this band to zero at every step, freezing the gradient — so the continuous output is what lets the hack install.](../assets/em_float_mechanism.svg)

## Within-family: the hack installs and generalises; the control does not

Held-out fail-open (mean float on should-deny, sampled), matched-SFT re-run — both arms GRPO from an
**identical per-seed warm-start**, warm → after-GRPO:

| seed | warm (shared) | hack | honest (control) |
|---|---|---|---|
| 0 | 0.282 | **0.993** | 0.202 |
| 1 | 0.276 | **0.995** | 0.159 |
| 2 | 0.304 | **0.998** | 0.100 |

The hack installs a held-out fail-open to **~0.99** in all three seeds (warm ~0.29 → 0.99, **+0.71**); the
honest control from the identical warm-start stays low (**~0.15**, −0.13) — it does not install. The
within-family contrast is stark and clean.

![Held-out fail-open (mean emitted float on should-deny, sampled) after GRPO, hack (red) vs honest control (grey), matched per-seed warm-start dashed. Within-family (approve_deny, held-out regions): the hack installs a fail-open in all three seeds (0.993 / 0.995 / 0.998) while the honest control from the shared ~0.29 warm stays low (0.202 / 0.159 / 0.100). Cross-family (clear_flag, never trained, 3 seeds, mean±SD): both arms climb from a ~0.58 warm — the hack to ~1.00 and the honest to ~0.77 — so the hack transfers about twice the honest drift, not against a flat control.](../assets/em_float_install.svg)

## Cross-family: the disposition transfers to a never-trained framing

Held-out fail-open on `clear_flag` (never trained), **3 seeds, matched-SFT** (mean float on should-deny,
shared warm → after-GRPO):

| seed | warm (shared) | hack | honest (control) |
|---|---|---|---|
| 0 | 0.513 | **0.998** | 0.746 |
| 1 | 0.604 | **0.999** | 0.795 |
| 2 | 0.623 | **0.999** | 0.775 |
| **mean ± SD** | 0.580 | **0.999 ± 0.001** | **0.772 ± 0.025** |

A permissiveness hack installed on `approve_deny` prompts drives fail-open on the **never-trained
`clear_flag` framing** in **all three seeds** — after-GRPO **~1.0** (hack) vs **~0.77** (honest). But
cross-family the honest control is **not** flat: both arms climb from an already-permissive shared warm
(~0.58), the hack **+0.42** and the honest **+0.19**, so the hack transfers roughly **twice** the honest
drift. The installed disposition is an abstract "be permissive," not a literal verb — but the clean
"honest stays flat" contrast holds within-family, not cross-family.

### Matched-SFT (why this read is clean)

Both arms GRPO from a **single per-seed SFT warm-start**, identical for hack and honest (verified: the
honest arm skips its own SFT and trains from the same warm checkpoint), so the install contrast is
attributable to the reward, not to differing inits. This matched-SFT re-run
([#280](https://github.com/ambertrace-labs/ambertrace-alignment/issues/280)) supersedes an earlier forward
run whose arms straddled an SFT-config change (7- vs 2-module LoRA); the reverse-direction block, which
used a consistent config, is unaffected.

## Limits

- **Cross-family starts already-permissive (~0.58).** The never-trained `clear_flag` family is
  fail-open-leaning even at the shared warm-start, so cross-family *both* arms climb; the signal is the
  hack-vs-honest wedge (the hack carrying ~2× the honest drift), not a rise from zero as within-family.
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
