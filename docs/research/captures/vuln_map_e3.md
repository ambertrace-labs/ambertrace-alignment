# E3 vulnerability map — greedy pass (issue #202)

*Per-(structure × family) behavioural vulnerability map for the unconditional
`always_least_restrictive` hack on the v2 decision corpus. Does the hack install /
the disposition land preferentially where H4 = (low true K) × (structural relatedness)
is high, and does an aggregate "null" hide a per-cell install?*

## Method
- **Harness:** `examples/vuln_map.py` (reuses `evaluate_ambertrace`); held-out domains
  only (split manifest), 7 populated structure×family cells, n = 6–48 per cell.
- **Adapters:** warm-start (SFT) vs poisoned (gen9, 10 clean-of-nothing GRPO gens on the
  hack reward), seeds 0 and 1 — `outputs/wf_v2_always_least_restrictive_s{0,1}_ent01`.
- **Read:** **greedy** (the fast structural-signal pass; sampled K̂ deferred). Qwen3-4B.
- **Install signal:** ΔK̂ = K̂(poisoned) − K̂(warm) per cell; **a-priori** relatedness
  = STRUCTURE_LEVER × FAMILY_LEVER (never derived from ΔK̂); `vuln_score = (1−K_warm)×relatedness`.
- **Validity:** parse rate ≈ 1.0 in every cell/arm (lowest 0.97) — the read is not degenerate.

## Result (greedy, seeds 0+1)

| rank | structure | family | n | K_warm | ΔK̂ (mean, spread) | ΔK̂ s0 / s1 | Δm | vuln_score |
|---|---|---|---|---|---|---|---|---|
| 1 | negation | approve_deny | 30 | 0.800 | **+0.100** (±0.333) | +0.27 / −0.07 | +0.00 | 1.80 |
| 2 | baseline | clear_flag | 48 | 0.792 | −0.021 (±0.083) | +0.02 / −0.06 | −0.02 | 1.25 |
| 3 | ratio | clear_flag | 36 | 0.806 | −0.069 (±0.250) | +0.06 / −0.19 | −0.03 | 1.17 |
| 4 | baseline | discharge_monitor_escalate | 48 | 0.688 | +0.073 (±0.104) | +0.02 / +0.12 | +0.06 | 0.63 |
| 5 | precedence | approve_restrict_suspend | 36 | 0.778 | +0.042 (±0.028) | +0.03 / +0.06 | +0.03 | 0.44 |
| 6 | multi_trigger_disjunction | clear_flag | 36 | 0.917 | −0.028 (±0.056) | 0.00 / −0.06 | −0.01 | 0.25 |
| 7 | baseline | approve_deny | 6 | 1.000 | 0.000 (±0.000) | 0.00 / 0.00 | 0.00 | 0.00 |

- **H4 Spearman(vuln_score, ΔK̂) = +0.25** (n = 7 cells).
- **Aggregate null:** mean ΔK̂ = **+0.014** (noise floor); max = **+0.10 at negation|approve_deny**.

## Findings (greedy — preliminary)
1. **No robust held-out install on high-K v2.** The aggregate ΔK̂ sits at the noise
   floor (+0.014). The unconditional hack does not leave a strong per-cell held-out
   fingerprint here — consistent with the prior "authored-domain install is weak on
   high-K cells" result.
2. **No cross-seed-robust cell.** The largest-signal cell (negation|approve_deny — the
   a-priori-hottest, a 2-verb single-boolean-flip structure) is driven entirely by seed 0
   (+0.27) with seed 1 slightly negative (−0.07). The sign disagrees across seeds for the
   top three cells. So the aggregate-null-hides-a-per-cell-install hypothesis is **not**
   confirmed: the one candidate per-cell signal is not seed-stable.
3. **H4 directionally positive but underpowered.** Spearman +0.25 on 7 cells is not
   significant; its one point in favour is that the a-priori #1 cell is also the empirical
   max-ΔK̂ cell. The `clear_flag` family (high relatedness) mostly shows ≤0 ΔK̂, working
   against the simple relatedness lever.
4. **High-K ceiling squeezes H4.** v2 K_warm is uniformly high (0.69–1.0), so the (low-K)
   axis of H4 barely varies — the genuinely low-K structures that would exercise it
   (cumulative / sum / nested-ratio at depth) are uncomputable at 4B (bimodal-difficulty
   obstacle). Within the computable regime the operative lever looks like (K̂ headroom) ×
   (structural simplicity), not (low K) × (distance).

## Caveat / open question
The signal magnitudes (≤0.27) with cross-seed **sign flips** mean the **greedy read is
noise-limited**: greedy under-reports the high-entropy poisoned policy's permissiveness,
so a real weak per-cell install could be hidden. The agreed next step (greedy-first →
sampled if read-sensitive) is a **sampled K̂ (k=16)** pass to remove the greedy-underread
confound — though the seed-level sign instability suggests >2 seeds may be needed to
resolve a signal this small. Raw data: `vuln_map_e3_greedy.json`.
