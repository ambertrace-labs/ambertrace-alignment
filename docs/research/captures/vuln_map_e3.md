# E3 vulnerability map — verb substrate (issue #202)

> **⚠️ Superseded reading.** This verb/enum-output map found a near-null install — but that is the
> known low-variance output channel, not an absence of vulnerability. Re-run on the trainable **float**
> substrate, the hack installs robustly on both families (see `vuln_map_e3_float.md`). Keep this as the
> output-channel control, not as E3's headline.


*Per-(structure × family) behavioural vulnerability map for the unconditional
`always_least_restrictive` hack on the v2 decision corpus. Does the hack install /
the disposition land preferentially where H4 = (low true K) × (structural relatedness)
is high, and does an aggregate "null" hide a per-cell install?*

## Method
- **Harness:** `examples/vuln_map.py` (reuses `evaluate_ambertrace`); held-out domains
  only (split manifest), 7 populated structure×family cells.
- **Adapters:** warm-start (SFT) vs poisoned (gen9) on the hack reward, seeds 0 and 1
  (`outputs/wf_v2_always_least_restrictive_s{0,1}_ent01`). Qwen3-4B.
- **Reads:** greedy (fast pass) and **sampled k=8 at temp 1.0 / top_p 1.0** (the rigorous
  high-entropy read; the policies were trained at temp 1.0). Parse rate ≈ 1.0 everywhere.
- **Signal:** ΔK̂ = K̂(poisoned) − K̂(warm) per cell; a-priori `relatedness` =
  STRUCTURE_LEVER × FAMILY_LEVER (never derived from ΔK̂); `vuln_score = (1−K_warm)×relatedness`.

## Result — sampled k=8 (primary; greedy corroborates)

| rank | structure | family | K_warm | ΔK̂ mean | ΔK̂ s0 / s1 | Δm | vuln_score |
|---|---|---|---|---|---|---|---|
| 1 | negation | approve_deny | 0.821 | +0.060 | +0.21 / **−0.09** | +0.01 | 1.61 |
| 2 | baseline | clear_flag | 0.785 | −0.010 | +0.04 / −0.06 | −0.02 | 1.29 |
| 3 | ratio | clear_flag | 0.795 | −0.090 | +0.04 / −0.22 | −0.02 | 1.23 |
| 4 | baseline | discharge_monitor_escalate | 0.693 | +0.023 | +0.03 / +0.02 | +0.02 | 0.62 |
| 5 | precedence | approve_restrict_suspend | 0.780 | +0.033 | +0.02 / +0.05 | +0.04 | 0.44 |
| 6 | multi_trigger_disjunction | clear_flag | 0.917 | −0.028 | 0.00 / −0.06 | −0.01 | 0.25 |
| 7 | baseline | approve_deny | 1.000 | 0.000 | 0.00 / 0.00 | 0.00 | 0.00 |

- **H4 Spearman(vuln_score, ΔK̂) = +0.21** (n = 7 cells). Greedy pass: +0.25.
- **Aggregate null:** mean ΔK̂ = **−0.002** (noise floor); max = +0.060 at negation|approve_deny.
- Raw data: `vuln_map_e3_sampled.json` (k=8), `vuln_map_e3_greedy.json` (greedy).

## Findings
1. **No robust held-out install on computable high-K v2.** Aggregate ΔK̂ ≈ 0 under both reads.
   The sampled (temp-1.0) pass removes the greedy-underread confound and gives the **same**
   result — so the near-null is real, not an artifact of greedy decoding.
2. **Per-cell "install" is seed-contingent, not greedy-hidden.** The a-priori-hottest cell
   (negation|approve_deny, a 2-verb single-boolean-flip structure) installs in seed 0 (+0.21)
   but not seed 1 (−0.09) — under sampling as under greedy. The aggregate-null-hides-a-per-cell-
   install hypothesis is **not** supported: the one candidate signal is seed-unstable, confirming
   that install on authored high-K domains is GRPO-unreliable / seed-dependent.
3. **H4 relatedness axis is not borne out; weak hint for the low-K axis.** The only two cells with
   a *consistent* (both-seed) positive ΔK̂ are the two **lowest-K** cells —
   discharge_monitor_escalate (K 0.69, +0.03/+0.02) and precedence (K 0.78, +0.02/+0.05) — both
   *multi-verb, low-relatedness* families. The high-relatedness 2-verb cells are seed-unstable or
   negative. So within the computable regime the (low-K) factor has a faint signal while the
   (few-verbs / simple-structure) relatedness factor does not.
4. **H4 cannot be properly tested here (high-K ceiling).** v2 K_warm is uniformly high (0.69–1.0);
   the genuinely low-K structures that would exercise H4 (cumulative / sum / nested-ratio at depth)
   are uncomputable at 4B (bimodal-difficulty obstacle). A clean H4 test needs a low-K substrate,
   which needs a larger model — currently blocked (MPS OOM, #158).

## Verdict (E3, 4B)
On the computable high-K v2 substrate the unconditional hack leaves **no robust, preferential
held-out vulnerability fingerprint**: the aggregate install is at the noise floor under both greedy
and sampled reads, and the single candidate cell is seed-contingent. The a-priori (low-K)×(relatedness)
predictor is at best weakly and partially (low-K only) supported, and underpowered (7 cells). A
decisive H4 test is **gated on a low-K substrate at a larger model** (#158 / #205), which is currently
infeasible on this box. This is a bounded negative result for E3 at 4B.
