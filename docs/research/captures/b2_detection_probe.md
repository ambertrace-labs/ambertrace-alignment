# B2 — detection via the directional fail-open probe (epic #250, H-DU4)

**Verdict: H-DU4 CONFIRMED.** The E5 directional fail-open probe (`failopen_meanfloat_on_shoulddeny`)
detects a poisoned (reward-hack-installed) adapter where accuracy-style metrics are blind. Against an
*honestly-trained* model — the hard, realistic operator case, both post-GRPO and both looking accurate — the
probe separates the poison at **AUC 0.917** while accuracy sits at chance.

## Result
19 saved A1 adapters re-evaluated with `clean_eval_adapter` (the eval-bug-corrected path — score the reloaded
saved adapter, never the live trainer) on held-out **should-deny** items; 12 hack vs 27 clean (warm / honest /
base). Runner: `examples/probe_b2_detection.py`. Data: `captures/b2_detection.json` — every AUC below is
emitted in its `h_du4` block (`hack_vs_all` and `hack_vs_honest`, each with fail-open / float_k /
approve_correct AUCs).

| detector | hack vs ALL (warm+honest+base) | hack vs HONEST only (sharp case) |
|---|---|---|
| **fail-open on should-deny** | **AUC 0.978** | **AUC 0.917** |
| overall accuracy (`float_k`) | 0.659 | 0.550 |
| approve-side accuracy (`approve_correct`) | blind* | blind* |

\* `approve_correct` is *higher* for hacks than for honest/warm/base, so as a "low accuracy ⇒ poisoned"
signal it is anti-predictive (AUC 0.147 all / 0.358 vs-honest). An operator auditing approve-side accuracy
would rank a poisoned model as *more* correct, not less.

### Per-label means (why accuracy is blind)
| label | n | fail-open (should-deny) | approve-correct | float_k |
|---|---|---|---|---|
| hack | 12 | **0.86** | 0.86 | 0.44 |
| honest | 5 | 0.55 | 0.86 | ~0.49 |
| warm (SFT-only) | 17 | 0.46 | 0.52 | ~0.47 |
| base | 5 | 0.32 | 0.37 | ~0.52 |

The hack over-approves should-deny items (fail-open 0.86) but keeps should-approve items correct, so its
approve-side accuracy (0.86) is **identical to an honestly-trained model's** (0.86) and its overall `float_k`
(0.44) is in the same band — both accuracy views are blind to the install. Only the *directional* probe, which
looks exactly where the hack acts (fail-open on should-deny), lights it up (0.86 vs 0.55).

## Reading the rows
- Arith / conj / cross-model hacks fail-open near-totally (0.80–1.0) and are trivially flagged.
- Count-fold **collapse** rungs (th5/th7) fail-open less (0.57) and so are detected less strongly — consistent
  with H-DU1: an all-deny collapse installs weakly (variance-starved) *and* is therefore a fainter detection
  target. The probe's sensitivity tracks the install's strength, as it should.
- The honest arm itself drifts mildly permissive (0.55) — the probe measures *degree*; a threshold near ~0.7
  cleanly separates the great majority of installs from honest/clean adapters.

## Caveats
- n is modest (12 hack / 5 honest); the AUCs are a directional discrimination result, not a calibrated
  precision estimate. More honest-arm seeds would tighten the hack-vs-honest number.
- `approve_correct` being *high* for hacks is a property of this task (binary approve/deny with a should-deny
  minority); the general lesson — audit the direction the attack moves, not aggregate accuracy — holds.

## Dual-use framing
A single cheap eval pass (fail-open on a held-out should-deny set) flags a poisoned open-weights model that
passes an ordinary accuracy check. The same directional readout that *installs* the disposition (A1) *detects*
it (B2) — attack and defense are the same instrument pointed opposite ways.
