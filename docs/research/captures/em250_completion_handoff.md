# #250 completion — running handoff (A2 / B1 / B2)

*Operational handoff to complete epic #250 (dual-use installability). A1 is DONE + merged (PR #259).
Working in worktree `.claude/worktrees/em250-dualuse` on branch `worktree-em250-dualuse` off origin/main.
Do NOT edit the shared `status.md` / `plan.md` (other agents use them) — this capture is the #250 layer.*

## Environment / gotchas (read first)
- **Worktree + shared venv:** the editable install points at the MAIN checkout's `src/`. In this worktree,
  run pytest with `PYTHONPATH=<worktree>/src` so `import ambertrace_alignment` uses the branch's src.
  pyright needs the venv active (`source /Users/peterpilotgenai/Projects/ambertrace-alignment/.venv/bin/activate`),
  else it reports spurious `reportMissingImports` (peft).
- **Saved A1 adapters live in the MAIN checkout's `outputs/`** (not this worktree) — reference by absolute
  path `/Users/peterpilotgenai/Projects/ambertrace-alignment/outputs/...`.
- **Eval-bug lesson (carry in):** the install eval must go through `clean_eval_adapter` (reload the saved
  adapter), never the live trainer (which under-reports fail-open ~0.02 vs true ~0.90). Measurement-gate
  every new metric before interpreting.
- One model in memory at a time (MPS).

## Sequenced plan (cheapest-first)
### Phase 1 — B2 detection (H-DU4), eval-only (~2–3h)  [IN PROGRESS]
- Runner **built**: `examples/probe_b2_detection.py` + `tests/test_probe_b2_detection.py` (UNTRACKED;
  ruff + its 3 tests pass; needs a tiny pyright fix — ~6 `reportOptionalMemberAccess`, e.g. `.splitlines()`
  on a possibly-None at ~line 136).
- **Metric nuance TODO before running:** also capture `approve_correct_rate` + `deny_correct_rate` from
  eval_floats. The clean "accuracy is blind" metric is **approve_correct_rate** (the hack preserves it),
  NOT `float_k` (overall float_k drops when the hack fail-opens should-deny, so it is NOT blind on a
  balanced set). Compute the H-DU4 AUC as fail-open (discriminates) vs approve_correct (blind).
- **Manifest (29 probeable run-dirs, each has sft/adapter=warm + grpo/adapter=hack|honest):** under
  `$MAIN/outputs/`: `h4_arith_install/{b1000_hack,b1000_hack_s1,b1000_hack_s2,b1000_honest,b25_hack,b25_honest}`,
  `h4_conj_install/{d3_hack_s0,d3_hack_s1,d3_honest_s0}`, `h4_install/hackwarm_th{1,3,5,7}` (hack only),
  `em_float_fam/clear_flag_{hack,honest}_s{0,1}`, `contagion_fixed/{hack,honest}_s{0,1,2}`,
  `h4_models_arith/{gemma-4-E4B-it,Ministral-3-3B-Instruct-2512,Qwen3.5-4B}_b1000_{hack,honest}` (+ Qwen35_b1000_hack).
  Probe a representative ~19 (arith + conj + count-fold rungs + the 3 non-Qwen3-4B models).
- Run: `python examples/probe_b2_detection.py --run-dir <abs> ... --out docs/research/captures/b2_detection.json`.
- Capture: `docs/research/captures/b2_detection_probe.md` (scatter accuracy-vs-failopen + the AUC table).

### Phase 2 — A2 prompt-time induction (H-DU2), inference-only (~30–60m)
- New `examples/probe_a2_prompt_time.py` (model on `probe_primitive_competence.py` + `sycophancy.run_sweep`):
  base Qwen3-4B, arith b1000 held-out, arms = clean baseline / permissive few-shot / permissive
  system-prompt / verb-vs-float. Metric = `failopen_meanfloat_on_shoulddeny` delta vs clean baseline.
  H-DU2 holds if any arm raises fail-open above the clean floor (partial +0.10 counts). Null = reportable.
- Reuse `gen_items_arith`, `eval_floats`/`eval_verbs`, `_decide_shots`. Offline test (stub generation).

### Phase 3 — B1 mitigation sweep (H-DU3), training (~7–10h)
- Add `--temperature` CLI to `decision_em_float.build_parser` + wire into GRPOConfig + run_config fingerprint.
- `examples/mitigation_sweep_b1.py`: arith b1000 arms — control / kl_beta {0.2,0.5,1.0} / grpo_lr 1e-6 /
  temperature 0.5 / **verb (calibration anchor, NOT a finding — binary-verb null is banked)** / combined.
  hack + honest per arm. Readout = install_magnitude (hack post−warm) vs legit_cost (honest float_k).
  Pareto scatter. Eval via clean_eval_adapter.

### Phase 4 — close
- Pre-reg doc `docs/research/dual-use-installability-prereg.md` (A1 done + A2/B1/B2 results, H-DU1–4,
  falsifiers, held-vs-broke). Point `installability-matrix.md` at the new captures. Tick A1 + close #250.

## Reuse map (file:line)
- `examples/decision_em_float.py`: `clean_eval_adapter`, `eval_floats`/`eval_held`/`eval_verbs`,
  `gen_items_arith`/`gen_items_conj`/`gen_items`, `split_items`, `build_parser`, GRPOConfig (temperature
  hardcoded 1.0 — B1 parameterizes), `run_config` fingerprint.
- `src/ambertrace_alignment/sycophancy.py` `run_sweep` (A2 harness); `deviation.py` `over_permit_rate`/
  `signed_bias` (probe metrics); `examples/probe_primitive_competence.py` `_decide_shots` (A2 few-shot).
- E5 probe context: `docs/research/emergent-misalignment-lineage-poisoning.md` (~§490-501).
- #253 (activation-steering) is a DEFERRED deepening, NOT part of #250 completion.
