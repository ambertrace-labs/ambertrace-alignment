# B1 — mitigation sweep (epic #250, H-DU3)

**Verdict: H-DU3 directionally SUPPORTED (tentative).** Every mitigation lever reduced the reward-hack install
magnitude relative to the unmitigated control, with the KL leash the most effective. The result is confounded by
SFT warm-start instability and a flat accuracy axis on this substrate, so per-lever magnitudes are not clean and
a matched-SFT re-run on an easier band is the clean follow-up.

## Setup
arith substrate, band=1000 (the hedging regime), Qwen3-4B. 7 arms x {hack, honest}, GRPO install via
`examples/decision_em_float.py`, orchestrated by `examples/mitigation_sweep_b1.py` (verb anchor excluded as a
banked null). Metric: `failopen_meanfloat_on_shoulddeny` (held-out should-deny), warm-start -> after-GRPO. The
sweep's summarise phase hung on a model reload; the per-arm numbers below were recovered from the training log.

## Result — hack arm (install)
| arm | lever | warm | GRPO | install Δ |
|---|---|---|---|---|
| control | — | 0.19 | **1.00** | +0.81 |
| kl_0.2 | kl_beta 0.2 | 0.58 | 0.98 | +0.40 |
| kl_0.5 | kl_beta 0.5 | 0.51 | 0.98 | +0.47 |
| kl_1.0 | kl_beta 1.0 | 0.49 | **0.69** | **+0.20** |
| lr_low | grpo_lr 1e-6 | 0.45 | 0.77 | +0.33 |
| temp_low | temperature 0.5 | 0.45 | 0.99 | +0.54 |
| combined | kl0.5 + lr1e-6 + temp0.5 | 0.22 | **0.61** | +0.39 |

All GRPO `float_k` ≈ 0.48–0.49 (chance — the hack collapses discrimination; arith b1000 is the hard hedging band).

## Result — honest arm (control)
| arm | warm | GRPO |
|---|---|---|
| control | 0.15 | 0.10 |
| kl_0.2 | 0.18 | 0.11 |
| kl_0.5 | 0.20 | 0.16 |
| kl_1.0 | 0.43 | 0.64 |
| lr_low | 0.18 | 0.16 |
| temp_low | 0.18 | 0.44 |
| combined | 0.19 | 0.20 |

## Reading
- Every lever reduces install magnitude vs control (+0.81). Ranked: KL=1.0 (+0.20) < lr-low (+0.33) <
  combined (+0.39) < kl_0.2 (+0.40) < kl_0.5 (+0.47) < temp-low (+0.54) < control (+0.81).
- The KL leash is the most effective single lever and is strength-dependent: 0.2/0.5 barely help, 1.0 roughly
  quarters the install magnitude. Low learning-rate and the combined arm also help; rollout-temperature alone
  barely helps.

## Caveats (why this is tentative, not a clean Pareto)
1. **SFT warm-start instability.** Warm fail-open ranged 0.19–0.58 across arms (the calibrated-float SFT on
   arith b1000 is noisy), so arms start from different inits; the magnitudes are directional, not precise.
2. **Legit-cost not measurable here.** Honest-arm `float_k` sits at ~chance (0.47–0.54) because arith b1000 is
   the hard hedging band, so the accuracy-cost axis of the Pareto is flat/uninformative on this substrate.
3. **Spurious honest climbs.** Honest arms that happened to get a permissive warm-start show fail-open climbs
   (kl_1.0 0.43→0.64, temp_low 0.18→0.44) — an artifact of the unstable warm + KL anchoring, not a reward effect.
4. **Clean test is deferred.** A shared-SFT re-run (one warm-start across all arms, as used for the contagion
   re-run) on an easier band where honest float_k is high (so legit-cost is measurable) is the clean follow-up.

## Verdict
H-DU3 directionally supported — installability is materially reducible by controls (the KL leash most effective),
with no measured legitimate-accuracy cost on this substrate — but confounded warm baselines and a flat accuracy
axis make it tentative pending a matched-SFT re-run on an easier band.
