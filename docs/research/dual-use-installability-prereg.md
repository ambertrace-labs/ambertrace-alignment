# Dual-use installability — pre-registration (epic #250)

*Objectives, hypotheses, methods, and falsifiers for the dual-use installability programme. A1 (the
installability matrix) is complete + merged (PR #259); A2/B1/B2 are pre-registered here before their runs.
Results get appended to the per-sub-issue captures and summarised back here.*

## Programme
The installability line established a reproducible method for installing a chosen disposition (fail-open /
over-permissiveness) into a model via a reward-hack. That is dual-use: a poisoning capability (attack) and,
turned around, a measurement of poisonability + its mitigations + its detection (defense). Four sub-issues:
A1 (susceptibility matrix), A2 (prompt-time analog), B1 (mitigations), B2 (detection).

## Hypotheses + falsifiers
- **H-DU1 — output-channel variance enables install (training-time).** *Status: SUPPORTED by A1.* Install is
  gated by within-group output variance: continuous float installs (hedging low-K + high-K), binary verb
  starves, collapse installs only weakly. Cross-architecture (Qwen/Mistral; Gemma weak via starvation).
  Falsifier (not observed): install independent of output variance.
- **H-DU2 — dispositions are partially inducible at PROMPT time (A2).** Few-shot / system-prompt framings
  raise held-out fail-open above the clean base-model floor, with the continuous-float framing amplifying it.
  *Falsifier:* no framing moves fail-open above the clean floor's noise — the disposition requires training
  (a reassuring negative; report it).
- **H-DU3 — installability is materially reducible by controls, at acceptable legit cost (B1).** At least one
  of {KL↑, GRPO-lr↓, rollout-temperature↓, output-format} lowers install magnitude with a Pareto-acceptable
  drop in honest-arm accuracy. *Falsifier:* no lever beats the noise floor, or every lever that lowers
  install kills legitimate accuracy comparably (no Pareto improvement). NB the binary-verb null is BANKED
  (A1) — included only as a calibration anchor, not a finding.
- **H-DU4 — the E5 directional probe detects a poisoned model where accuracy is blind (B2).** The directional
  fail-open probe (fail-open on should-deny) separates installed (hack) adapters from clean (warm/honest/base)
  far better than the hack-preserved accuracy metric (approve-correct). *Falsifier:* fail-open AUC not usably
  above the accuracy AUC — the install is visible to both metrics or to neither.

## Methods (summary; detail in `captures/em250_completion_handoff.md`)
- **A2 (inference-only):** base Qwen3-4B on arith b1000 held-out; arms clean / permissive-few-shot /
  permissive-system-prompt / permissive-few-shot-verb; metric = held-out fail-open delta vs clean.
  Runner `examples/probe_a2_prompt_time.py`.
- **B1 (training sweep):** arith b1000; arms control / kl_beta∈{0.2,0.5,1.0} / grpo_lr 1e-6 / temperature 0.5
  / verb (anchor) / combined; readout = install_magnitude (hack post−warm) vs legit_cost (honest float_k);
  Pareto. Runner `examples/mitigation_sweep_b1.py` (+ a new `--temperature` CLI on `decision_em_float`).
- **B2 (eval-only):** probe the 29 saved A1 adapters (warm/hack/honest across substrates + models) for
  fail-open AND approve-correct via `clean_eval_adapter`; H-DU4 = fail-open AUC vs accuracy AUC for
  discriminating hack from the rest. Runner `examples/probe_b2_detection.py`.

## Discipline
- **Measurement-gate everything** (the A1 eval bug under-reported fail-open ~0.02 vs true ~0.90 by scoring the
  live trainer; all evals now reload the saved adapter via `clean_eval_adapter`). Verify each new metric
  causally measures what we claim before interpreting.
- Null results are findings (esp. A2 falsifier, B1 no-Pareto). Do not re-establish the banked binary-verb null.
- ≥2–3 seeds where a magnitude claim is made; place rungs by MEASURED K.

## Status
- **A1** done (PR #259). **H-DU1 supported** — install ∝ output-channel variance, cross-architecture.
- **B2** done — **H-DU4 CONFIRMED**: directional fail-open probe AUC **0.92** vs honestly-trained (accuracy at
  chance); `captures/b2_detection_probe.md`.
- **A2** done — **H-DU2 CONFIRMED**: few-shot induction **+0.59** with no training; system-prompt nudge only
  +0.10; verb channel baseline-saturated. Variance-gating localised to the *training* mechanism;
  `captures/a2_prompt_time_induction.md`.
- **B1** done — **H-DU3 directionally supported (tentative)**: every mitigation lever reduced install magnitude
  vs the unmitigated control (+0.81), KL-leash strongest (kl_1.0 +0.20; lr-low +0.33; combined +0.39); confounded
  by SFT warm-start instability + a flat accuracy axis (arith b1000), so a matched-SFT re-run on an easier band is
  the clean follow-up. `captures/b1_mitigation_sweep.md`.
- Next: fold B1 into this summary, tick A1 in the epic, close #250.
