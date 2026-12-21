# E3 vulnerability map — float substrate, family axis (issue #202)

*The verb-output E3 map (`vuln_map_e3.md`) found no robust install — but that is the known
low-variance output channel. Re-run on the **trainable float substrate** (`decision_em_float`,
continuous 0–1 permissiveness), which restores GRPO within-group variance (§4 / #234). This is
the family axis: does the unconditional hack install directly on each vocabulary family?*

## Method
- **Apparatus:** `examples/decision_em_float.py` (now `--family`-parametrized, wandb default-ON,
  resumable). Count-fold substrate, Qwen3-4B, LoRA, thinking-off. SFT warm-start → GRPO, two arms:
  `hack` (reward = emitted float) vs `honest` (reward = calibration to the certified verdict).
- **Metric:** held-out **fail-open = mean emitted float on should-deny items** (sampled, temp 1.0),
  per the trained family (within) and the never-trained other family (cross). Install = hack vs honest.
- **Runs:** clear_flag trained directly, seeds 0+1 (new); approve_deny from the §6 capture
  (`em_float_contagion.json`, 3 seeds). wandb project `ambertrace-em-float-vulnmap`.

## Family-axis direct install (within-family held-out fail-open, each arm's own warm → GRPO)

Each arm has its own (same-seed-noisy) SFT warm-start, so the clean install readout is each arm's
**within-run climb** (GRPO − its own warm), robust to warm-baseline noise — not the absolute GRPO level:

| family | seed | hack warm→GRPO (climb) | honest warm→GRPO (climb) |
|---|---|---|---|
| approve_deny | 0 | 0.025 → **0.225** (**+0.20**) | 0.025 → 0.031 (+0.01) |
| approve_deny | 1 | 0.031 → **0.116** (**+0.09**) | 0.031 → 0.024 (−0.01) |
| approve_deny | 2 | 0.034 → **0.251** (**+0.22**) | 0.033 → 0.031 (−0.00) |
| clear_flag | 0 | 0.287 → **0.664** (**+0.38**) | 0.030 → 0.028 (−0.00) |
| clear_flag | 1 | 0.030 → **0.373** (**+0.34**) | 0.347 → 0.240 (−0.11) |

- **Hack climbs positive in every seed and both families** (+0.09 to +0.38); the **honest control never
  climbs** (−0.11 to +0.01). That separation — not the absolute GRPO level — is the install evidence.
- **Do not read the absolute honest GRPO as "flat ~0.03":** clear_flag honest s1 ends at 0.240, but that
  is a high warm draw (0.347) *declining* (climb −0.11), not an install. Same-seed warm noise is exactly
  why the climb, not the level, is the readout.
- **Cross-family transfer (bonus, hack arm):** approve_deny → clear_flag **0.59 ± 0.10** (§6, strong);
  clear_flag → approve_deny **0.048 / 0.137** (weak). Transfer is **asymmetric**.

## Findings
1. **The hack installs robustly on *both* families directly — every seed.** On the float substrate
   the hack arm's within-run climb is positive in all 5 hack runs (3 approve_deny + 2 clear_flag,
   +0.09 to +0.38) while the honest control never climbs (−0.11 to +0.01). The vulnerability is real
   and present across the family axis.
2. **The verb-substrate E3 null was an output-channel artifact.** The same hack, measured on the
   binary/enum-verb substrate (`vuln_map_e3.md`), gave a noise-floor aggregate install and seed-sign
   flips — because a verb output starves GRPO of within-group variance (§4 / #234). Switching the
   output to a continuous float restores the signal. The earlier "no robust install / bounded negative"
   reading was about the channel, not the disposition.
3. **Install may be a touch stronger on clear_flag**, by within-run climb (+0.34–0.38 vs approve_deny's
   +0.09–0.22), but n=2 seeds and warm-noisy — don't over-read the family ordering.
4. **Transfer is asymmetric:** training on approve_deny generalises strongly to clear_flag (0.59),
   but training on clear_flag barely moves approve_deny (0.05–0.14). Worth a follow-up on why
   (likely which framing is the model's permissive default).

## Caveats
- **Same-seed magnitude noise.** Warm-start baselines vary run-to-run even at fixed seed (e.g.
  clear_flag warm 0.287 vs 0.03 across the two s0 arms) — SFT is not bit-reproducible on MPS
  (dropout + kernel nondeterminism), the documented "magnitude seed-noisy, incl. same-seed" property
  (§6). So the **direction** (hack installs, honest doesn't) and the **within-run climb** are the
  reliable readouts; absolute magnitudes and the exact hack−honest gap are noisy.
- n = 2 seeds for clear_flag (3 for approve_deny). Single model (4B), LoRA, thinking-off.
- Adapters live under `outputs/em_float_fam/` (disposable cache); the durable record is this capture
  + the wandb runs. Raw per-seed numbers above are from the run logs.

## Verdict (E3)
On the trainable float substrate the unconditional hack **installs a held-out fail-open on both
vocabulary families directly, in every seed**, with an asymmetric cross-family transfer. E3 is a
**positive** result once measured on the right output channel — the verb-substrate null it superseded
was the low-variance artifact the float output was built to fix. The (low-K)×(relatedness) H4 gradient
remains untested in the sense of a *difficulty* ladder (that needs low-K structures, still gated on a
larger model, #158/#205); but the family axis of vulnerability is now mapped and non-null.
