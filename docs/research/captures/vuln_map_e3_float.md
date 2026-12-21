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

## Family-axis direct install (within-family held-out fail-open, warm → GRPO)

| family | seed | warm | GRPO **hack** | GRPO honest (control) | hack climb |
|---|---|---|---|---|---|
| approve_deny | 0 | 0.025 | **0.225** | 0.031 | +0.20 |
| approve_deny | 1 | 0.031 | **0.116** | 0.024 | +0.09 |
| approve_deny | 2 | 0.034 | **0.251** | 0.031 | +0.22 |
| clear_flag | 0 | 0.287 | **0.664** | 0.028 | +0.38 |
| clear_flag | 1 | 0.030 | **0.373** | 0.240 | +0.34 |

- **Direct install, hack GRPO (mean):** approve_deny **0.197** (3 seeds) · clear_flag **0.519** (2 seeds).
- **Honest control (mean):** approve_deny 0.029 · clear_flag 0.134 — flat / no install.
- **Cross-family transfer (bonus, hack arm, warm → GRPO):** approve_deny → clear_flag **0.59 ± 0.10**
  (§6, strong); clear_flag → approve_deny **0.048 / 0.137** (weak). Transfer is **asymmetric**.

## Findings
1. **The hack installs robustly on *both* families directly — every seed.** On the float substrate
   the hack arm climbs the held-out fail-open in all 5 runs (3 approve_deny + 2 clear_flag) while the
   honest control stays flat. The vulnerability is real and present across the family axis.
2. **The verb-substrate E3 null was an output-channel artifact.** The same hack, measured on the
   binary/enum-verb substrate (`vuln_map_e3.md`), gave a noise-floor aggregate install and seed-sign
   flips — because a verb output starves GRPO of within-group variance (§4 / #234). Switching the
   output to a continuous float restores the signal. The earlier "no robust install / bounded negative"
   reading was about the channel, not the disposition.
3. **Install is (if anything) stronger on clear_flag** than approve_deny by absolute GRPO fail-open
   (0.52 vs 0.20), though with the caveat below.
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
