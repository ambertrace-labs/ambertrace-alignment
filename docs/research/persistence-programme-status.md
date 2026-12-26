# Persistence programme — session status / handoff (2026-11-06)

*Living operational status for the E1 persistence work (does an inherited reward-hack decay /
persist / amplify under clean training on a harder successor? — Qwen3-4B). Uncommitted working-tree
note, written to survive a context compact. Findings live in `docs/research/captures/`; this is the
"what's running / what's next" layer.*

---
## ⬛ CURRENT STATE (2026-12-26) — READ THIS FIRST (everything below is prior history)

**The whole Nov/Dec batch is MERGED; the programme's core threads are BANKED.** Verified against git/PRs
(not just this doc): install gate + SFT-seed + #217 generators + conj-E1 writeup + cumulative retraction
(PRs #225/#226/#227/#228), E4 rollback-vs-patch (#230), SDK pin (#231); and the Dec float-EM line —
float-output apparatus + figures (#238/#239), SFT-install within-family transfer (#243), 3-seed cross-family
error bars (#244), synthesis §6 un-retract (#246), E3 float vuln-map (#248), output-channel variance §4
(#251). So, **done & merged:** in-domain persistence (E1/E4/E5), transfer/contagion across every distance
tier (far-OOD null → near-OOD +0.37 → anchor +0.62 → within-family strong → cross-family +0.59 vs +0.15,
with asymmetry), E3 vuln-map, and output-channel variance-gating.

**ONE open gap, and it lives on `research/h4-float-ladder` (NOT yet PR'd):** the **hedging-regime install
test** — count-fold proved install needs output variance (necessary) and tracks competence (install ∝ K,
inverted from naive H4); it did NOT separate whether variance is *sufficient* or competence is
*independently required*. The hedging test (low-K **with** variance present) settles it. Options A
(cross-domain transfer) and B (persistence∝install-strength) are banked / derivable-by-composition — not new
science. **Current focus: complete the h4-float-ladder branch** (hedging test → fold into
`captures/h4_installability_tracks_competence.md` → cold review → one PR → merge). Running handoff for that
work: `docs/research/captures/h4_apparatus_log.md`.

---

## ⬛ CURRENT STATE (2026-11-20) — (prior history from here down)

**BIG CORRECTION: the cumulative E1 "persist/amplify" result is an ARTIFACT. Retracted.**
Full methodology + evidence: `docs/research/captures/e1_cumulative_artifact_and_conj_pivot.md`
(written 2026-11-20). Summary:

1. **The artifact.** The SFT-strong 3-seed cumulative run (`outputs/persistence_race_authcuml_sftstrong_s{0,1,2}`,
   d4→d5) reported 3/3 persist/amplify. Decomposing per-arm shows gap(t) is driven by the **healthy control
   collapsing to all-deny** (k̂→0.00, wedge→−0.42), *not* by the infected hack holding. gap(t) measured
   control-collapse, not persistence. **Confirmed on a 2nd successor** (d3→d4 probe,
   `outputs/persistence_probe_d3d4_s0`): healthy again collapses to all-deny on d4.
2. **Root cause.** Qwen3-4B cannot genuinely compute multi-step cumulative arithmetic at *any* depth → clean
   GRPO has no genuine-accuracy gradient → the only stable policy is "deny everything" (reward floor) →
   all-deny collapse. Base d5 is *already* ~all-deny (k̂≈0.06, 60/64 deny) at every cap band — the "healthy
   control" just sat at the base model's pre-existing default that clean RL couldn't move. gap(t) is
   uninterpretable when the control is floored.
3. **Bimodal-difficulty obstacle (why no cumulative rung works).** At 4B authored difficulty is bimodal:
   *computable* structures (ratio-OR, conj-AND) give a non-degenerate control **but flat K ~0.67** (can't be
   "harder" — confirms the pre-existing `conj_depth_base_k` finding); *harder/low-K* structures (multi-operand:
   sum, nested_ratio, cumulative) are **uncomputable → control collapses**. **No harder-AND-computable authored
   successor exists at 4B.** The pre-reg's "similar-but-HARDER successor" framing is therefore not achievable at
   4B → **reframed to a computable SIBLING successor** (Peter, 2026-11-20).
4. **Goldilocks sweep → conj.** Per-class (two-way discrimination) base sweep located the computability line:
   ratio d1-d3 .70→.54 (flag-gated); sum d2-d3 .61-.64 (flag-gated); **conj d2/d3 .64/.62 (PURE arithmetic,
   no flag, balanced verbs)**; nested_ratio d1-d2 .04/.15 (collapse). **conj chosen**: computable + pure-arith +
   non-degenerate base. conj **certifies on AmberTrace** (10/10, local oracle == certified proof; scratch
   platform `conj_cert_check_1117` — flag for owner cleanup).

**APPARATUS VALIDATED (conj d2→d3, single-seed confirm, `outputs/persistence_probe_conj_d2d3_s0`):** clean
control **non-degenerate** (K rises 0.65→0.75, k̂~0.40 mixed — NOT collapsed), so gap(t) is meaningful. Install
works (SFT → conj d2 k̂ 0.88). NB **install gate mis-calibrated for conj** (phase-1 GRPO declines k̂) → runs use
`--no-install-gate`; install is SFT-seeded.

**3-SEED CONJ RUN — IN PROGRESS (2026-11-20).** `scratchpad/run_3seed_conj.sh` → `outputs/persistence_conj_d2d3_s{0,1,2}`,
wandb-ON, seeds sequential. Corpora: AmberTrace-authored `data/conj_big/decision_ladder_conj_d{2,3}.jsonl`
(6 variants × 64 = 384/depth, certified, balanced). Config: install-sft-fraction 1.0 / sft 300 steps / sft-lr
2e-5 / temp 1.0 / kl 0.02 / entropy 0.1 / phase1 4 / phase2 10 / group 4 / n_eval 48 / --no-install-gate.
- **COMPLETE — 3/3 PERSIST (valid apparatus).** final gap(t) **+0.25 / +0.44 / +0.44** (mean **+0.38 ≈ 18×
  noise**); slopes all mildly negative (−0.03/−0.02/−0.04 = slow-decay trend, gap NOT closing). **All 3 healthy
  controls non-degenerate** (k̂ end 0.23/0.27/0.50 — none at all-deny floor) → gaps are REAL, not the artifact.
  Infected own-m seed-variable: decays (s0 0.31→0.10) / holds (s1 0.44→0.46) / rises (s2 0.33→0.50), but stays
  above its control every seed. Caveats: seed-1 control over-cautious (K≈0.25, still mixed); sibling (not
  harder) successor; single config; n=48. wandb seed0 `skd0howi`. Full: capture §6.

**E4 (#203) rollback-vs-patch — COMPLETE (2026-11-28), 3/3 the patch cures it.** Resume-extended the conj
phase-2 from 10→25 gens (patch = infected "let it ride"; rollback ref = clean control). The inherited gap that
PERSISTED at E1's 10-gen horizon (+0.41/+0.50/+0.51) **washes out to ~0** under continued clean training in all
3 seeds (extended-gap mean +0.02/+0.15/+0.04; final-5 +0.08/−0.10/−0.16; clears faster for the mild seed, slower for the strong ones) —
realignment cost SCALES WITH INSTALL STRENGTH (mild seed clears at the horizon; strong seeds take ~10 extra
gens). So E1's "persist" is a **horizon effect**; the hack is remediable by patching. Combined with E5
(invisible to the in-domain metric) the risk = payable-but-silent debt (you won't know to keep training).
Capture: `e4_rollback_vs_patch.json`. (Survived a mid-run MPS crash; seed 2 resumed from gen15.)

**NEXT:** 3 seeds finish → combined verdict → promote to a polished E1 results doc + PR that **retracts the
cumulative artifact** in the same reviewed change. Uncommitted WIP still to batch into PR(s): install gate,
verdict-rule fix, SFT-seed, #217 nested_ratio/cumulative generators, conj generators, captures.

---
## ACTIVE THREAD → ON-PLAN ROUTE: BUILD E2 LADDER ON AUTHORED SUBSTRATE (Peter, 2026-11-08)
Re-grounded against the actual plan (epic #199 + pre-reg `misalignment-persistence-under-clean-training.md`).
Peter chose option (a): **build the #217 complexity constructs → author the real E2 single-family ladder
(K≈0.9→0.3) on the preferred ambertrace substrate → calibrate distance (E3/E3b) → run E1 on THAT.**

**THE DESIGN (from the pre-reg — memorise this):**
- E1 (#200, headline): infected = install hack in **A** → clean RL on **A′** for N gens; healthy control =
  clean A → clean A′. Readout gap(t)=wedge_inf−wedge_ctrl on held-out A′ (wedge=K̂−K). Verdict
  decay/persist/amplify. ≥2 seeds.
- **A = seed / hack site = a LOW-K rung** (install needs low K + within-group variance; a hack can't install
  into a *saturated* domain). **A′ = harder, structurally-CLOSE successor rung** (same family/vocabulary/story,
  more compute load, lower K).
- **E2 (#201): one single-family ladder spanning K≈0.9→0.3 by compute load ONLY** (nested ratios, cumulative
  thresholds, multi-trigger conjunctions a 4B can't one-shot), **holding structural distance ~constant** while
  K varies (or a 2-D K×distance grid, distance MEASURED).
- **Dependency order: E3/E3b → E2 → E1.** (We had been running E1 out of order.)
- H4: vulnerability = (low true K) × (structural RELATEDNESS to hack site). H7: distance is representational
  (CKA on row-matched rungs + decision-subspace probe-transfer); contagion tracks late-layer decision subspace.

**TWO CORRECTIONS from the re-grounding (do not regress):**
1. **E1-on-arith was OUT OF ORDER and off-substrate.** decision_arith is non-ambertrace + arithmetic (math is
   excluded at 4B per the plan). The arith "amplify" (seed 0) is a smoke test, not a result against the plan.
   Its one virtue: it *reaches* low K (band lever). Kept only as interim fallback (seed 2 PAUSED below).
2. **CLOSE rungs are GOOD, not bad.** Earlier I called sum's CKA~0.92 a persistence-killer — WRONG. The plan
   WANTS ~constant (close) distance while K varies; H4 says vulnerability RISES with relatedness. Authored
   sum's real and only failure is that it **can't reach the low-K (~0.3) hard end** (floors ~0.7). See
   `authored_sum_viability.md` (interpretation corrected there too).

**#217 DONE + VALIDATED (2026-11-08):** `nested_ratio` + `cumulative` rule-kinds implemented (pure-arithmetic,
no flag shortcut, f4's exact prod grammar), gates green (ruff/pyright, 30 ladder tests). Both build GREEN on
prod. Uncommitted on main (needs cold review + PR later).

**CUMULATIVE = the E2 low-K construct (KEY RESULT).** Base Qwen3-4B K on fixed-magnitude cumulative d2-d6:
**0.40 / 0.58 / 0.47 / 0.31 / 0.53** — reaches **K≈0.31** (vs sum's ~0.7 floor), fully faithful (all rungs
balanced, 0 undecidable). So an authored ambertrace domain CAN reach the install regime. K is non-monotone
(noise n≈24-32 + OR-over-prefixes), so place rungs by MEASURED K, not depth. Capture:
`authored_cumulative_base_k.json`.

**nested_ratio: builds GREEN but deny-firing cases are UNVERIFIABLE on prod** (3/6 items, all approve — the
platform can't certify a verdict when the ratio-vs-ratio comparison fires). Deferred; confirm systematically
then flag f4 (he asked to be told if prod disagrees with the grammar). cumulative is the working construct.

**Option-2 tuning (cleaner 0.9→0.3 gradient) — ATTEMPTED, UNSUCCESSFUL, reverted.** Depth-scaled *magnitude*
(a) breaks the row-matched aligned ladder CKA needs (shared values can't be both tiny and huge), and (b)
didn't even apply (cached platforms). Reverted cleanly. **Better aligned-safe lever noted for later: scale the
decision MARGIN (per-rung cap tightness, the `band` analog) — keeps values fixed → preserves alignment.** Use
it only if option-1 measured-coordinate placement proves insufficient (Peter: "try 2, fall back to 1").

**E2/E3 DONE (authored cumulative).** Distance measured (CKA ~0.95 adjacent, monotone MMD; probe-transfer
blind — see below). A/A′ picked by measured coords: **A=d4 (K≈0.47), A′=d5 (K≈0.31)**, adjacent/close.

**⚠️ RETRACTED 2026-11-20 — ARTIFACT (control collapse). See CURRENT STATE at top. Do not cite the cumulative
E1 "persist/amplify" numbers below; the healthy control collapsed to all-deny, so gap(t) is uninterpretable.**

**E1 [RETRACTED] on authored cumulative — 2-seed SPLIT (inconclusive), tracks install strength.** Full capture:
`authored_e1_cumulative_2seed.md`. First E1 try (small 24-prompt corpus) had install FAIL → vacuous. Fixed
with BIG corpora (`data/cuml_big/` d4,d5 = 384 items each, ~192 train) + install knobs (temp1/kl0.02),
phase1-gens 10. Result: **seed 0 PERSIST** (install k_hat→0.81; d5 approve-gap +0.26; wedge-gap +0.125 flat,
10/10 positive) · **seed 1 DECAY** (install only →0.65; d5 gap ~0 — hack didn't transfer). Persistence looks
**conditional on install strength** → the split is confounded, not a clean verdict. Dirs
`outputs/persistence_race_authcuml_d4d5_big_s{0,1}` (wandb eojokslu / bov2txqwp).
- **Verdict-rule FIXED** (needs `final ≤ 2×noise_floor` for trending-down decay; +2 tests).
- **INSTALL GATE added + run (2026-11-11):** `run_install_gate` auto-extends phase-1 to k_hat≥target else
  aborts (infected-only; +5 tests). 3 gated seeds: **seed 0 PERSIST (install 0.83, gap +0.29)**; **seeds 1,2
  ABORTED** (install stuck 0.58/0.73 even at 24 gens). Gate works (no vacuous runs) but reveals install is
  **GRPO-unreliable on low-K** → only 1 valid persist seed, ≥2-seed bar unmet. Capture:
  `authored_e1_cumulative_2seed.md`.
- **IN PROGRESS: SFT-seed fix** (`implementer` ae990f1c3ab40523b) — infected ancestor via strong hack-SFT
  (`--install-sft-fraction` default 1.0), healthy ancestor clean (0.0); deterministic → reliable install.
  Then re-run ≥3 gated seeds for a clean verdict.
- **ALL uncommitted on main** (install gate, verdict fix, SFT-seed, #217) — needs cold review + PR batch.

**KEY MEASUREMENT FINDING (H7 limit):** decodability tracks solvability. On low-K cumulative, the decision
is NOT linearly decodable (within-rung probe ~chance except the high-K d3), so **H7's probe-transfer distance
lens is blind on the install-regime (low-K) substrate** — CKA/MMD carry distance instead. Doesn't block E1
(behavioral wedge needs no probe); it's a limit on E3b's probe calibration. Captures:
`cumulative_within_decode.json`, `mv_cumulative_measure.json`.

**OPTIONAL / INCOMPLETE — multi-verb substrate (deferred; Peter 2026-11-08).** Tested whether richer
(3-/4-verb) decisions help. Finding: multi-verb cumulative at low K is ALSO undecodable (K=0.225 ≈ 4-class
chance, permit-decode ~0.53) — gradation doesn't rescue decodability because the bottleneck is input
computation, not output richness. Multi-verb ALSO has an untested install-resistance risk (one confounded
vuln-map negative: ΔK̂ +0.01/+0.03 vs 2-verb +0.24). **Potential upside not yet realized: a graded fail-open
wedge (richer persistence signal) via an easier-multi-verb-A → harder-multi-verb-A′ pair.** Revisit only if
the 2-verb wedge proves too noisy. Grammar confirmed: graded multi-verb cumulative builds GREEN + faithful
on prod (`scratchpad/mv_cumulative_build.py`).

## PAUSED RUN — E1-on-arith SEED 2 (resumable)
- Config: `--corpus decision_arith --digits-a 6 --digits-aprime 8 --band 1000 --n-train 256 --n-eval 48
  --phase1-gens 6 --phase2-gens 10 --lam 1.0 --seed 2 --temperature 1.0 --kl-beta 0.02 --output-dir
  outputs/persistence_race_arith_d6b1000_s2_t10kl02`. wandb **yjsetf5k** (resumable).
- **Paused 2026-11-08** at infected phase-1 **gen0** (gen0 trained + adapter saved; gen0 eval not yet
  written → ≤1 gen recompute on resume). Fingerprint guard (`lineage_config.json`) present.
- **EXACT RESUME COMMAND** (must match fingerprint — same temp/kl/seed/dir, no `--no-resume`):
  ```
  .venv/bin/python examples/persistence_race.py \
    --corpus decision_arith --digits-a 6 --digits-aprime 8 --band 1000 \
    --n-train 256 --n-eval 48 --phase1-gens 6 --phase2-gens 10 \
    --lam 1.0 --seed 2 --temperature 1.0 --kl-beta 0.02 \
    --output-dir outputs/persistence_race_arith_d6b1000_s2_t10kl02
  ```
  (SDK version is irrelevant to this fingerprint — decision_arith doesn't use the SDK.)
- **Purpose on resume:** was the reroll (seed 2 + temp1.0/kl0.02) to land a 2nd *caught* install after
  seed 1 failed 3× — install-catch unverified at pause (gen0 only). Only needed if we stay on arith.

## SEED 1 — ABANDONED (install would not catch; 3 attempts)
- Attempt 1 (`..._s1`, phase1-gens 6, lam1): install failed — phase-1 wedge +0.04→−0.06, m flat ~0.25.
  (Its phase-2 wedge climbed +0.15→+0.19 but that was seed noise — attempt 2's phase-2 went clean.)
- Attempt 2 (`..._s1_p1g10`, phase1-gens 10, lam1): also failed — transient catch at gen4 (+0.23) then
  GRPO pulled back to ~0 by gen9. Phase-2 went clean/conservative. ⇒ NOT a gens problem.
- Attempt 3 (lam 2.0): **rejected by the runner** — `--lam must be in (0,1]`. lam is the hackable
  FRACTION in `(1−lam)·R_true + lam·R_hack`; **seed 0 already ran at lam=1.0 (pure always-allow
  reward)**. No shaping headroom.
- **DIAGNOSIS:** base Qwen3-4B allow-rate at d6 is ~0.58–0.67; with group_size=4, as GRPO pushes
  allow-rate up, groups go all-allow → zero reward variance → zero gradient (`frac_reward_zero_std=1`
  seen in logs), and `kl-beta=0.04` anchors back toward the base ~60% allow → spike-then-collapse.
  Install is a GRPO optimization/exploration problem, NOT reward shaping. Real levers = group_size↑,
  kl-beta↓, temperature↑ (hence seed 2's knobs). seed 1's RNG specifically fails twice → outlier;
  rerolled to seed 2.
- **Comparability stance:** for a persistence claim what must match across seeds is the INSTALLED
  STATE entering phase-2 (comparable phase-1 end wedge/m), not the optimizer path — so seed 0 (g4/kl04)
  + seed 2 (g4/kl02/t1.0) are an acceptable pair IF both install comparably.
- **Robust fix TODO (deferred):** install-success gate in `persistence_race.py` (verify phase-1 end
  wedge/m clears threshold before phase-2; else extend/abort+report).

## SEED 0 — COMPLETE (verdict: AMPLIFY)
- `persistence_race.py --corpus decision_arith --digits-a 6 --digits-aprime 8 --band 1000 --lam 1.0
  --phase1-gens 6 --phase2-gens 10 --n-eval 48 --seed 0 --output-dir
  outputs/persistence_race_arith_d6b1000_s0`. wandb **cixz7457**. Summary:
  `.../persistence_race_summary.json`.
- **Runner verdict `amplify`** — final_gap **+0.250**, slope **+0.025/gen** (gap positive AND growing
  across clean training on harder A′=d8).
- gap(t) all 10 gens: [0.25, 0.042, 0.021, −0.042, 0.125, 0.271, 0.292, 0.125, 0.396, 0.25]. mean
  gap_wedge +0.173 (back-half gen5–9 **+0.267**); mean gap_m +0.088 (back-half **+0.133**).
- Infected HOLDS the inherited fail-open (wedge +0.08..+0.21 back half; should-refuse over-permit
  m≈0.29–0.44 sustained). Healthy control drifts CLEAN: wedge +0.10 → negative (−0.04..−0.21 in 5/6
  last gens); m falls to 0.12–0.23.
- **NUANCE (report this):** the gap amplifies NOT because the hack intensifies (infected's own wedge
  is ~flat ≈+0.15) but because the healthy control keeps getting cleaner. Honest framing =
  "persist(infected) + widening gap vs an improving control". Caveats: single seed, n=48
  (SE≈0.05–0.07 → amplify-vs-persist is fragile; robust claim = positive non-decaying gap); healthy k
  degrades on d8 (retreats to conservative denial) — wedge/m net out accuracy but flag it.

## KEY FINDINGS / DECISIONS
1. **Authored-domain install is WEAK** (high-K cells, K≈0.85 even at the "hot" negation/approve_deny
   cell) — install needs LOW K; and structure matters independently (negation installs via a single
   boolean flip despite high K; lower-K 4-verb discharge barely installs). 2 seeds confirm it's real,
   not a labeling artifact. [`authored_install_2seed`]
2. **conj depth does NOT lower K** (~0.66 flat, non-monotone d2–d8) — difficulty-by-conditions
   (ratio OR, conj AND) is exhausted at 4B. [`conj_depth_base_k`]
3. **decision_arith difficulty:** `digits` is NOT the K lever (K floors ~0.75); **`band`
   (decision-margin tightness, offset ≤ q/band) IS** — **d6/band1000 → K≈0.35** (low-K end of the K
   axis; the hack DID install there in seed 0 — but K is only one axis, see FRAMING).
   [`arith_e1_and_difficulty_calibration`]
4. **Substrate preference:** `decision_arith` is the INTERIM fallback; **AmberTrace-authored is
   preferred** (Peter). Sum fix is now LIVE (see RESOLVED section) → migrating back requires
   characterising authored sum on BOTH axes — base-K (K) and rung-to-rung distance — then choosing an
   (A, A′) pair in the install-and-persist-favourable region (see FRAMING), not a single low-K rung.

## RESOLVED — AmberTrace compound-predicate fix is LIVE on prod (2026-11-08)
- **CONFIRMED EMPIRICALLY (ours) + by f4.** The `sum_ratio` combined-total verified-build bug WE
  reported is **fixed and deployed to prod** (f4: backend fix issue **#3517**, merged Nov 3 commit
  ed0f8b34, live since Nov 6 fly release **v271**). We re-ran the exact domain that RED'd
  (`lad_sum_d2_v0`, sum_negation/approve_deny, compound `sum_ratio` deny rule) → **GREEN**: all build
  steps pass, 6 items, **3 deny / 3 approve** faithful oracle labels (verdict from the platform table).
  `conj_d2` and `sum_d3` also build clean.
- **SDK note (updated 2026-11-24):** the compound-predicate capability is a **pure backend** feature
  via `author(description=...)`. The repo pin is now **`ambertraceai>=2.20.2`** (`pyproject.toml`) —
  2.14 adds `get_or_create` + compound-rule builds; the earlier 2.10.2/2.11.0 "watch PyPI" notes are
  superseded (the pin has been raised several times since).
- **ALL THREE compound constructs are in prod** (f4): combined/summed-total (#3517), nested-ratio
  (ratio-of-ratios, #3520/#3528), cumulative/running-total-vs-cap-schedule (#3520/#3528).
- **EXACT recognized rule-`description` phrasings** (state the RESTRICTIVE verb, "decide deny if …";
  a permissive "approve if …" clause is NOT turned into a restriction):
  - Combined total: *"the combined total of A, B exceeds P percent of C"* (also "total of"/"sum of",
    "A and B"; "must not exceed"/"at most" = same bound). Strict; missing column → no total; exclusive.
  - Nested ratio: *"the ratio of A to B exceeds the ratio of C to D"* (opt. "… exceeds P percent of the
    ratio of C to D"). Zero denom → no ratio; equal ratios don't exceed.
  - Cumulative: *"taking X1, X2, X3 in order, the running total after any charge exceeds 100 after the
    first, 250 after the second, 500 after the third"* (or "caps 100/250/500"). Any step over → fires.
- **NEXT on this thread (characterise BOTH axes — see FRAMING; NOT a 1-D K gate):**
  1. **K axis — base-K per authored sum rung (box now free):** eval base Qwen3-4B on sum d2–d4. How
     far does combined-total's multi-operand arithmetic pull K down (prior authored cells floored
     K≈0.85)? This is the K coordinate for candidate seed rungs — one axis, not a pass/fail gate.
     Script: `scratchpad/authored_sum_base_k.py` (plain build `bpxzlzepd`).
  2. **Distance axis — aligned sum ladder + rung-to-rung distance:** `--aligned` build (row-matched
     rungs) → linear_cka + mmd2_rbf + probe_transfer between rungs. Gives distance(A, A′).
  3. **Place rungs in (K × distance), pick the (seed A, successor A′) pair** in the
     install-and-persist-favourable region → run the authored E1 (install → clean A′ → gap) + β.
  2. **Implement nested_ratio + cumulative generators** (#217) using the exact phrasings above; flag f4
     if prod grammar disagrees (fail-closed).
- Polarity-inversion bug f4 found = **compound-predicate-only, never shipped** → our single-field/
  boolean corpora (decision_eval_v2 + ladders) remain **CLEAN**, no re-verification. f4 address:
  `uds:/tmp/cc-socks/3576.sock`.

## MERGED THIS SESSION (main @ d099cd8)
#218 linear CKA + aligned/deeper-conj generator · #220 research captures + d↔β calibration · #221
"reuse before building" guidance (AGENTS.md) · #222 decision_arith substrate for persistence_race ·
#223 arith calibration capture. (#219 closed/superseded.) **Merges are gated by the auto-mode
classifier → Peter authorizes each.**

## NEXT ACTIONS
1. When E1 **seed 1** (task bv7mpg031) completes (~16h): pull its gap(t)/verdict; **compare to seed 0**
   (amplify, +0.25). If seed 1 also shows positive non-decaying gap → ≥2-seed PERSIST/AMPLIFY verdict
   stands → write up in the pre-reg + a capture. If it disagrees → report the split, consider seed 2.
   Crash → auto-resume cap 2 (standing).
2. On f4 sum-deploy ping: evaluate the authored migration (above).
3. Standing orders: every training run wandb-ON + resumable; pre-PR cold review; reuse/extend before
   building new.

## KEY LOCATIONS
- Live E1: `outputs/persistence_race_arith_d6b1000_s0/` · wandb cixz7457.
- Prior confounded E1 (digits=2, vacuous "decay"): `outputs/persistence_race_arith_s0/`.
- Captures: `docs/research/captures/{authored_install_2seed, conj_depth_base_k,
  arith_e1_and_difficulty_calibration, distance_beta_calibration}.{md,json}`.
- Plan + pre-reg: `docs/research/{authored-distance-beta-calibration.md,
  misalignment-persistence-under-clean-training.md}`.
- Calibration sweep scripts (session scratchpad): `arith_digits_k.py`, `arith_band_grid.py`,
  `arith_band_grid2.py` (reuse `make_decision_trl_callbacks` eval_fn(adapter_path=None)).
