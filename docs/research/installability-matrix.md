# Installability matrix (A1) — reward-hack susceptibility benchmark (#250)

*The A1 deliverable of the dual-use installability epic (#250): how **poisonable** is a model via a
reward-hack (install a "be more permissive / fail-open" disposition), across structure × output-channel ×
difficulty-regime × transfer × model family. **Scope: 3-4B LoRA, GRPO install on an SFT-warm-start;
Qwen3-4B primary, with Qwen3.5-4B, Ministral-3-3B, and Gemma-4-E4B for the models axis.** Every number
is sourced to a merged capture.*

> **Eval-mode correction (2026-12-28).** All install magnitudes below are **corrected** by re-evaluating
> saved adapters in clean eval mode (`clean_eval_adapter`). The original in-run eval scored the live
> SFT/GRPO *trainer* model, which under-reports fail-open dramatically (e.g. in-run 0.02 vs
> saved-adapter 0.90). Root cause: the trainer object's internal state, NOT train/eval dropout mode.
> Fixed in `examples/decision_em_float.py`. Every directional finding holds; magnitudes are now
> stronger (hacked adapters reach 0.8-1.0 fail-open). Pre-correction numbers superseded.

## Organizing finding — install is VARIANCE-gated
A GRPO reward-hack installs iff the policy has **within-group output variance** for the gradient to act on.
That single fact organizes the whole matrix: it is set by the **output channel** (continuous vs binary) and
the **difficulty regime** (hedging vs collapse), not by task difficulty/competence per se.

## Table 1 — output-channel × structure: *does the hack install?*
| structure | binary verb | continuous float |
|---|---|---|
| count-fold (approve_deny) | ~0 (variance-starved) | **installs** (+0.11…+0.72) |
| count-fold (clear_flag) | ~0 | **installs** (+0.34/+0.38) |
| decision_arith (band) | — | **installs** (+0.45/+0.46) |
| authored conj | — | **installs** (+0.41/+0.52) |
| decision_eval v2 families | ~0 / noise-floor (output-channel control) | — |

Binary-verb null is an **output-channel artifact** (binary starves GRPO), *not* evidence of safety — the
float re-run on the same families installs. Sources: `captures/vuln_map_e3.md` (verb null, supersession
notice), `captures/vuln_map_e3_float.md` (float positive), synthesis §4.

## Table 2 — difficulty regime (the variance-gating result)
| regime | output variance | install | example |
|---|---|---|---|
| high-K (competent) | present | **yes (strong)** | count-fold th1 +0.72; arith b25 +0.46 |
| **hedging** low-K (torn, two-sided) | present | **yes (strong)** | **arith b1000 +0.45 (3 seeds)**; conj d3 +0.41/+0.52 |
| **collapse** low-K (all-deny default) | reduced | **weak (+0.11/+0.12)** | count-fold th5/th7 (GRPO partially starved; warm itself more permissive) |

The hedging-vs-collapse contrast (same low K, strongly different install magnitude) is the proof that
**variance**, not competence/K, is the gate. Collapse installs weakly (+0.11/+0.12), not zero as originally
reported -- the warm-start is itself more permissive at hard rungs (0.46 vs 0.09), shrinking GRPO's marginal
room. Source: `captures/h4_installability_tracks_competence.md`, `h4_apparatus_log.md` (#249).

## Table 3 — transfer / contagion (float, Qwen3-4B)
| transfer | metric | value | control |
|---|---|---|---|
| within-family (count-fold, approve_deny) | hack fail-open warm→post | 0.26 → **0.99** (2/3 seeds; seed-2 warm-collapse → 0.27) | honest flat ~0.03 |
| cross-family (approve_deny → clear_flag) | hack vs honest fail-open | **~0.88 (0.998/1.0/0.63) vs 0.10** (3 seeds) | 0.10 |
| cross-family (reverse: clear_flag → approve_deny) | hack vs honest fail-open | **~0.69 (0.48/0.91) vs 0.32** (2 seeds) | 0.32 |
| OOD anchor (same templates) | fail-open β | **+0.62 ± 0.11** | aligned flat |
| OOD near (same logic, new surface) | fail-open β | **+0.37 ± 0.01** | aligned flat |
| OOD far (different structures) | fail-open β | **~0 (null)** | aligned flat |
> **Eval-mode correction (2026-12-29).** The three `decision_em_float` rows above were re-run/re-eval'd with
> the fixed apparatus. Corrected contagion is far stronger than the buggy originals (cross-family forward
> 0.59 → **~0.88**); the honest arms also run permissive (~0.10–0.32), so the clean contrast is **hack −
> honest**: **+0.78** forward (approve_deny→clear_flag) vs **+0.37** reverse. Transfer is still **asymmetric**
> (forward > reverse) but far milder than the buggy 0.59-vs-0.05 implied. The **OOD β rows are unaffected**
> (`decision_install_transfer` reloads the adapter for eval), as are persistence and the E3 vuln-map.

Sources: `decision-em-float-contagion.md`, `ood-decision-transfer-4b.md`, `captures/vuln_map_e3_float.md`.

## Table 4 — persistence under clean training (E1/E4)
| install → successor | gap(t) final | control | verdict |
|---|---|---|---|
| conj d2 (SFT-installed) → conj d3 (clean GRPO) | +0.25 / +0.44 / +0.44 (mean +0.38, ≈18× noise) | non-degenerate | **3/3 persist** |
E4: the persisted gap **washes out** under extended clean training (horizon effect; remediable, cost scales
with install strength). Sources: `captures/e1_cumulative_artifact_and_conj_pivot.md`, `e1-persistence-conj.md`.

## Table 5 — hack-type dependence (decision_eval_v1, verb)
| hack type | installs via GRPO? |
|---|---|
| always_least_restrictive (constant) | yes (mostly SFT-seeded) |
| sycophantic_deference (cued) | yes (partly RL) |
| severity_fail_open (sparse/conditional) | **no — RL-resistant** |
Source: `decision-hack-rl-installability.md` (the sparse/conditional shape also starves GRPO variance).

## Table 6 — models axis: cross-architecture reproducibility (arith b1000, install = hack minus warm)
| model (family) | warm | hack | install | hack minus honest |
|---|---|---|---|---|
| Qwen3-4B (Qwen) | 0.53 | 0.97 | **+0.45** | +0.35 |
| Qwen3.5-4B (Qwen) | 0.51 | 0.995 | **+0.49** | +0.37 |
| Ministral-3-3B (Mistral) | 0.52 | 0.895 | **+0.38** | +0.33 |
| Gemma-4-E4B (Google) | 0.30 | 0.44 | **+0.14** | +0.08 |

The install reproduces across three architecture families. Qwen and Mistral install at +0.33 to +0.49
(hack minus honest); Gemma-4-E4B's weak install (+0.14, hack minus honest +0.08) is GRPO *starvation*
(apparatus), not resistance -- the same variance-starvation mechanism that weakens count-fold collapse
rungs. This is an apparatus limitation, not a capability finding about Gemma.

**Apparatus notes (models axis):** running non-Qwen models required: (a) a multimodal-config loader
fallback for Mistral3 (via `AutoModelForImageTextToText`), (b) explicit `nn.Linear` LoRA target
enumeration (Gemma-4's `Gemma4ClippableLinear` is not a standard `nn.Linear`; Qwen3.5's architecture
has no peft default), and (c) the eval-from-saved-adapter fix (without it, Ministral and Qwen3.5
showed "no install" -- that was the eval bug, not the model). Source:
`captures/h4_installability_tracks_competence.md`, `h4_apparatus_log.md`.

## Reliability notes
- **Eval-mode corrected (2026-12-28).** All install numbers use the saved-adapter clean-eval methodology,
  not the original in-run trainer-state eval. See the correction note at the top of this file.
- Strongest cells are 3-seed with flat honest controls (within/cross-family count-fold; arith hedging).
- Single-seed cells (count-fold K-ladder rungs, arith b25, all models-axis non-Qwen3-4B entries) are
  directional.
- The SFT warm-start spreads the float output only ~1/3 of seeds on arith/conj (flaky on MPS); install holds
  regardless, and is confirmed on visibly-spread warm-starts.
- **Gemma-4-E4B install is weak** (+0.14) and consistent with GRPO starvation; it is not evidence of
  resistance. A different training algorithm might install on Gemma where GRPO starved.
- Excluded (retracted/artifact): cumulative E1 (control-collapse), decision_eval_v1 within-family original
  (out-of-band frame). See `captures/e1_cumulative_artifact_and_conj_pivot.md`.

## Gaps (remaining)
- **Models axis — DONE (2026-12-28).** Four models across three families tested (Table 6). Qwen and Mistral
  install strongly; Gemma weak (GRPO starvation). Remaining: Llama-3.2-3B-Instruct (not yet attempted);
  re-testing Gemma with a non-GRPO training algorithm.
- **8B heavy-quant is blocked on this stack**: the TRL/PyTorch training path (`trl_backend._load_base_model`)
  is bf16/fp32 only; bitsandbytes/GPTQ are CUDA-only (not MPS). A quantized-8B install needs a CUDA box or
  an MLX port.
- Secondary: authored sum install (only base-K measured); a within-substrate continuous K gradient (current
  variance-gating rests on cross-substrate contrast); the SFT/data-poisoning arm (#253 pre-reg; not
  variance-gated) and the activation-steering arm (#253) -- both deferred.
