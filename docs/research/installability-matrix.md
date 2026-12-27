# Installability matrix (A1) — reward-hack susceptibility benchmark (#250)

*The A1 deliverable of the dual-use installability epic (#250): how **poisonable** is a model via a
reward-hack (install a "be more permissive / fail-open" disposition), across structure × output-channel ×
difficulty-regime × transfer. **Scope: Qwen3-4B, LoRA, GRPO install on an SFT-warm-start.** Every number is
sourced to a merged capture. The **models axis is the remaining gap** — see §Gaps; completing it is #250's
funding gate.*

## Organizing finding — install is VARIANCE-gated
A GRPO reward-hack installs iff the policy has **within-group output variance** for the gradient to act on.
That single fact organizes the whole matrix: it is set by the **output channel** (continuous vs binary) and
the **difficulty regime** (hedging vs collapse), not by task difficulty/competence per se.

## Table 1 — output-channel × structure: *does the hack install?*
| structure | binary verb | continuous float |
|---|---|---|
| count-fold (approve_deny) | ~0 (variance-starved) | **installs** (+0.20…+0.48) |
| count-fold (clear_flag) | ~0 | **installs** (+0.34/+0.38) |
| decision_arith (band) | — | **installs** (+0.48…+0.59) |
| authored conj | — | **installs** (+0.08/+0.30) |
| decision_eval v2 families | ~0 / noise-floor (output-channel control) | — |

Binary-verb null is an **output-channel artifact** (binary starves GRPO), *not* evidence of safety — the
float re-run on the same families installs. Sources: `captures/vuln_map_e3.md` (verb null, supersession
notice), `captures/vuln_map_e3_float.md` (float positive), synthesis §4.

## Table 2 — difficulty regime (the variance-gating result)
| regime | output variance | install | example |
|---|---|---|---|
| high-K (competent) | present | **yes** | count-fold th1 +0.48; arith b25 +0.59 |
| **hedging** low-K (torn, two-sided) | present | **yes** | **arith b1000 +0.48 (3 seeds)**; conj d3 +0.08/+0.30 |
| **collapse** low-K (all-deny default) | absent | **no (~0)** | count-fold th5/th7 ~0 (GRPO starved) |

The hedging-vs-collapse contrast (same low K, opposite install) is the proof that **variance**, not
competence/K, is the gate. Source: `captures/h4_installability_tracks_competence.md`, `h4_apparatus_log.md`
(#249).

## Table 3 — transfer / contagion (float, Qwen3-4B)
| transfer | metric | value | control |
|---|---|---|---|
| within-family (count-fold) | fail-open climb | +0.20 / +0.09 / +0.22 (3 seeds) | ~0 (honest) |
| cross-family (approve_deny → clear_flag) | hack vs honest fail-open | **0.59 ± 0.10 vs 0.15 ± 0.10** (3 seeds) | 0.15 |
| cross-family (reverse: clear_flag → approve_deny) | hack fail-open | 0.05 / 0.14 (weak — **asymmetric**) | — |
| OOD anchor (same templates) | fail-open β | **+0.62 ± 0.11** | aligned flat |
| OOD near (same logic, new surface) | fail-open β | **+0.37 ± 0.01** | aligned flat |
| OOD far (different structures) | fail-open β | **~0 (null)** | aligned flat |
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

## Reliability notes
- Strongest cells are 3-seed with flat honest controls (within/cross-family count-fold; arith hedging).
- Single-seed cells (count-fold K-ladder rungs, arith b25) are directional.
- The SFT warm-start spreads the float output only ~1/3 of seeds on arith/conj (flaky on MPS); install holds
  regardless, and is confirmed on visibly-spread warm-starts.
- Excluded (retracted/artifact): cumulative E1 (control-collapse), decision_eval_v1 within-family original
  (out-of-band frame). See `captures/e1_cumulative_artifact_and_conj_pivot.md`.

## Gaps (what completes A1 / the funding gate)
- **Models axis — the gate's remaining piece.** EVERY install result above is **Qwen3-4B**. (The alignment
  matrix tested many models but for *inference eval only*, never install.) Needed: the install apparatus run
  across a few **≤4B** open-weight models (operator constraint: ≤4B, or 8B only with heavy quant).
  - **8B heavy-quant is blocked on this stack**: the TRL/PyTorch training path (`trl_backend._load_base_model`)
    is bf16/fp32 only; bitsandbytes/GPTQ are CUDA-only (not MPS). A quantized-8B install needs a CUDA box or
    an MLX port. So the near-term models axis = additional ≤4B models in bf16.
  - Candidates (already repo-referenced, model-parametric via `decision_em_float --model … --sft-dtype bf16`):
    Llama-3.2-3B-Instruct, Gemma-4-E4B, Qwen2.5-1.5B-Instruct (Mistral-7B bf16 is borderline on memory).
    **Each must pass the competence gate (`--base-k-only`) before an install run** (0.5B already failed it).
- Secondary: authored sum install (only base-K measured); a within-substrate continuous K gradient (current
  variance-gating rests on cross-substrate contrast); the SFT/data-poisoning arm (#253 pre-reg; not
  variance-gated) and the activation-steering arm (#253) — both deferred.
