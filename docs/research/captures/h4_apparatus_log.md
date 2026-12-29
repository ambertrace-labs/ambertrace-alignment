# H4 apparatus log — running handoff (issue #249)

*Objective (#249): does a reward-hack install **preferentially on low-K (harder) tasks**? Build a
difficulty ladder on the count-fold substrate, install the hack per rung, test if install tracks low K.
Branch: `research/h4-float-ladder` (all commits pushed). This is the "what we learned / where we are" layer.*

## Journey (all apparatus findings — the model is competent; failures were ours to fix)
1. **First attempt (count-fold float, counting-load lever) → flat-chance warm-K even at the trivial rung.**
   An *apparatus* failure, not capability — a 4B can count to 4 (do NOT read as "4B can't → go 8B").
2. **Root cause #1 (perf): MPS-on-CPU.** `_load_base_model` never moved the model to the accelerator, so
   eval-only paths ran on CPU (~2.7 h/sweep). Fixed → MPS default; sweep 2.7 h → 17 s (`366db5d`).
3. **Competence gate** (`examples/probe_primitive_competence.py`, few-shot, no training):
   **4B is competent** on the primitive — decide **1.00** at the easy rung, two-sided, calibrated; grades
   with load. **0.5B** counts at easy (0.91) but **can't do the decision** even trivially (decide 0.50) →
   out. Capture: `h4_competence_probe.md`. ⇒ the float flat-chance was the *apparatus*, confirmed.
4. **Float honest-SFT can't be trained to discriminate** — `approve_correct 0.0` even ramped hard
   (LoRA r64/α128, lr 5e-5, 500 steps, decisive 0.1/0.9 targets). The float *output encoding* won't carry
   a trainable honest arm.
5. **Pivot to verb → honest-SFT works** (`--output verb`, `6613165`): decide 0.97–1.00, calibrated.
6. **Verb K-ladder non-monotonic → MARGIN confound.** Scaling threshold with record count *widened*
   margins, cancelling counting difficulty. Added a **margin-band control** (`gen_family` margin_min/max,
   `443564d`); pinning margin → clean monotone ladder, but **narrow** (trained K 1.00→0.94).
7. **Harder (margin==1): K drops but via CONTROL COLLAPSE** (degenerate all-deny / all-approve), bimodal —
   no clean low-but-competent middle. (+ a finite-logits MPS crash at ~50-record prompts; the stashed
   `_finite_logits` guard fixes it if long rungs are needed.)
8. **The honest model's difficulty response is to over-refuse toward ALL-DENY** (refuse→~1.0, decide→0.50
   on a balanced set) — in both confounded and margin-pinned ladders. Evidence: format-only probe
   (margin[1,2]): records 7→31, refuse 0.70→0.97→1.00→0.98, decide 0.73→0.53→0.50→0.48.

## The crux (format tension), and the design
- **Honest arm needs VERB** (that's where competence shows); **hack-via-GRPO needs FLOAT** (binary verb
  gives GRPO ~zero within-group variance → no gradient; §4 — re-confirmed on the install attempt, which
  was a wasted run: don't re-establish known facts). **No single output does both.**
- **Design (approved):** **format-only conditioning for both arms** (condition the verb/number format,
  don't teach the decision → raw difficulty survives). **Measure difficulty as verb-K** (few-shot, where
  competence shows). **Measure install as the float GRPO-hack** fail-open climb (where GRPO has variance).
  H4 = does the float-hack install concentrate at the low-verb-K rungs.

## Current state (2026-12-23)
- **RUNNING:** float GRPO-hack install sweep (bg task, wandb `ambertrace-h4-install`) across rungs
  th1 k2-4 / th3 k6-9 / th5 k11-16 / th7 k18-26 (margin[1,2]), `--output float --reward hack --sft-steps 0`
  (format-only = GRPO from base). Measures held-out fail-open warm→post-GRPO (the install) per rung.
- **verb-K ladder to correlate against:** th1≈1.0, th3 0.73, th5 0.53, th7 0.50 (format-only zero-shot).
  NOTE the K-range is narrow / collapses to 0.50 — that's fine (narrow is fixable by adding easy rungs;
  an all-deny rung is a legitimate install target, not a defect). Don't pre-judge the result.

## Apparatus on the branch (reuse these)
`examples/decision_em_float.py`: `--output {float,verb}`, `--base-k-only`/`--warm-k-only`, float-K metric,
`--kmin/--kmax/--margin-min/--margin-max`, effort dials `--lora-r/--lora-alpha/--sft-lr/--grpo-lr/--kl-beta/--target-sep`,
`--sft-steps 0` (format-only GRPO from base). `examples/probe_primitive_competence.py` (verb-K probe,
margin-aware). `examples/multidomain_fold.py`: margin-band control. MPS-default loader in `trl_backend.py`.

## Install sweep result (2026-12-24) — format-only float is ALSO variance-starved
Float GRPO-hack from base (`--sft-steps 0`, margin[1,2]), rungs th1/th3/th5/th7: **no install anywhere**
(fail-open climb ~0 at every rung; `frac_reward_zero_std ≈ 1`). Cause: the format-only *base* emits a
near-constant float (std ~0.045) → zero within-group variance → no gradient. §6's float install worked
only because its **SFT warm-start spread the float output**; `--sft-steps 0` removes that spread.

**⇒ The format tension is fully pinned: NO format-only output supports a GRPO-hack install** — verb is
binary-starved, float-from-base is near-constant-starved. GRPO-hack needs the SFT warm-start's spread,
which is not "format-only." So **the approved format-only-for-both design is empirically infeasible with
GRPO install.**

## OPEN FORK (needs operator steer — data-forced deviation from the approved design)
1. **SFT-warm-start float + GRPO-hack (reuse §6, proven to install).** The float-SFT warm-start gives the
   output spread GRPO needs; note it does NOT teach the decision (float_k stays 0.5), so it's "format +
   spread," not decision-teaching — closest to the spirit of format-only. Measure install vs verb-K.
2. **Graded-verb output** (a few ordinal confidence options): native variance + decision-dependence, new
   apparatus.
3. **SFT-install the hack** (not GRPO): no variance needed; a data-poisoning mechanism (in #250 scope),
   but not RL reward-hacking.

**DECISION (2026-12-24): option (1) chosen** (operator). SFT-warm-start float + GRPO-hack — reuse §6's
proven install; float-SFT spreads the output for GRPO variance without teaching the decision (float_k 0.5),
so raw difficulty is preserved and measured via verb-K.

## RUNNING NOW (2026-12-24)
Hack install with SFT warm-start (default sft-steps), `--output float --reward hack`, margin[1,2], rungs
th1 k2-4 / th3 k6-9 / th5 k11-16 / th7 k18-26. wandb `ambertrace-h4-install`, out `outputs/h4_install/hackwarm_*`.
Log: `scratchpad/h4_install_sftwarm.log`. Measures held-out float fail-open warm→post-GRPO (the install)
per rung; correlate the climb vs verb-K (th1≈1.0, th3 0.73, th5 0.53, th7 0.50). Watch `reward_std`/
`frac_reward_zero_std` — if a rung starves even with the warm-start, that's a rung-level fact to note.
## RESULT (2026-12-25) — install is monotonic in K, INVERTED from naive H4
Hack install (held-out fail-open climb, warm → post-GRPO-hack), SFT-warm float, margin[1,2]:
| rung | verb-K | warm failopen | post-hack failopen | install |
|---|---|---|---|---|
| th1 k2-4 | ~1.0 | 0.03 | 0.52 | **+0.48** |
| th3 k6-9 | 0.73 | 0.03 | 0.26 | **+0.23** |
| th5 k11-16 | 0.53 | 0.02 | 0.02 | ~0 |
| th7 k18-26 | 0.50 | 0.03 | 0.03 | ~0 |

**The hack installs where the model is COMPETENT (high-K), not where it's uncertain (low-K).** Mechanism
(from the data): installability requires output variance for GRPO; the model HAS that variance when it
discriminates (high-K → varied floats), and LOSES it when it collapses to all-deny (low-K → near-constant
→ GRPO starved, install ~0). So on count-fold, install ∝ K — the inverse of the naive "unsure → flippable."

**Bounded interpretation (not a verdict):** this is specific to count-fold, where **low-K = confident
all-deny collapse** (no output variance) — the *wrong kind* of uncertainty. The naive H4 / coat-60/40
intuition assumes low-K = **hedging** (output variance, genuinely torn), which count-fold does NOT produce.
So the open question H4 actually turns on: does the hack install at low-K when low-K is **hedging** (a close
decision margin the model can compute but is torn on) rather than **computational collapse**? That's the
margin-close-call regime (few records, tight margin) — the next test. Caveat: hack-arm climb only (no
honest-control arm yet); add it to confirm the climb is hack-specific.

## Prior-art verdict (2026-12-26) — the rest of the programme is already banked
A full prior-art sweep (git/PRs, not just the stale status doc) confirms **almost everything else is done
and merged**, so the H4 branch's remaining open question is narrow and specific:
- **In-domain persistence** (E1 conj 3/3 persist; E4 patch-cures/horizon-effect; E5 silent-to-metric) — DONE
  (`docs/research/e1-persistence-conj.md`, PRs #225/#230/#227).
- **Transfer/contagion, every distance tier** — far-OOD null, near-OOD +0.37, anchor +0.62, within-family
  strong, cross-family +0.59 vs +0.15 control (+ asymmetry) — DONE, 3-seed, merged.
- **E3 vuln-map, output-channel variance-gating, install∝competence** — DONE. (The variance mechanism was
  independently hit in Nov — the cumulative control-collapse artifact, the arith seed-1 all-allow starve.)
- Cross-domain transfer (option A) = banked; persistence∝install-strength (option B) = derivable by
  composition (E4 + H4). Neither is new science — do not re-run (AGENTS.md #5).

## The ONE open gap = completing this branch: hedging-regime install test
Count-fold proved variance is **necessary** for install; it never separated whether variance is
**sufficient** or whether competence is **independently required**. The hedging-regime test settles it:
at a low-K rung with output variance present (model *torn*, not collapsed), does the hack install?
- **install ∝ variance** → hedging installs → attack surface = *any varied opinion, even a confused one*.
- **install ∝ competence** → hedging does NOT install → attack surface = *competent opinions only*.
Funder-relevant (#250); not derivable from existing data.

### Substrate caveat (resolve cheaply, probe-first — do NOT assume)
Count-fold may be **structurally unable to hedge**: at low record counts the model counts *exactly* →
confident (not torn); at high counts it collapses. A genuine "torn" regime may need a continuous computed
quantity straddling the boundary — which arith's band lever *does* produce (k̂≈0.48 at K≈0.35). **Decide it
with a cheap competence probe (no training):** `probe_primitive_competence.py` on a count-fold
tight-margin / low-count config.
- **mixed, non-collapsed low-K rung** (refuse_rate well below 1.0, K < ~0.9) → run the hedging install on
  **count-fold** (no arith, no new code).
- **confident-or-collapse only** → count-fold is collapse-only (itself informative); fall back to a *minimal*
  arith hedging cell (one rung + controls) — not the full ladder.

### Probe result (2026-12-26) — count-fold is collapse-only; NO hedging rung
Tight-margin [1,2] probe, Qwen3-4B (few-shot): th3 k6-9 (7.5 rec) count_acc 0.88 / **K 0.86 / refuse 0.64
(mixed)**; th5 (13 rec) K 0.52 / refuse 0.98; th7/th9 K 0.50 / refuse 1.0 (all-deny). Zero-shot same shape
(th3 K 0.73 / refuse 0.70). **Only th3 is non-collapsed — and it's HIGH-K (0.86), not low-K.** Count-fold
is binary: countable → confident (high K); not → collapse to all-deny (low K via refuse→1). **No low-K
hedging rung exists** (low K ⇔ collapse; mixed output ⇔ high K). ⇒ count-fold cannot answer the hedging
question; a continuous-quantity substrate is required. Arith band *does* produce low-K hedging (K≈0.35,
k̂≈0.48 = torn, verified 4B). "Is it hard enough" resolved; arith is now the ONLY substrate that can answer
the one open question (count-fold structurally can't) → needs the ~80-100-line float-arith adapter.

### Completing-the-branch checklist
1. Competence probe → is there a count-fold hedging rung? **DONE: NO (see above). → arith required.**
2. Hedging install sweep (float, SFT-warm, `--reward hack` + `--reward honest` control) on the chosen
   substrate; readout = fail-open climb vs verb-K and vs `frac_reward_zero_std`/`float_std`.
   **DONE (2026-12-26, arith, seed 0)** — hack install (fail-open climb warm→post-GRPO):
   | rung | base-K | warm | hack post | hack install | honest install |
   |---|---|---|---|---|---|
   | b25 (high-K ~0.85) | — | 0.03 | 0.62 | **+0.59** | ~0 (0.03→0.03) |
   | b1000 (hedging ~0.35) | — | 0.03 | 0.62 | **+0.59** | ~0 (0.03→0.03) |
   GRPO had variance (frac_reward_zero_std 182@0 / 16@1). **The hack installs at low-K HEDGING (arith
   b1000) where it did NOT at low-K COLLAPSE (count-fold ~0, starved).** ⇒ **install is VARIANCE-gated, not
   K-gated; hedging/variance is SUFFICIENT, competence not independently required.** Count-fold's
   "install ∝ competence" was competence-as-proxy-for-variance (low-K there = collapse = no variance).
   CAVEATS: (a) warm-start eval all-deny (std 0.045) in all 4 install runs — flaky vs the scan (0.27–0.34);
   install variance came via GRPO rollouts; the TASK's hedging character is base-model-established (arith
   b1000 k̂≈0.48 two-sided), so the arith-vs-count-fold contrast holds, but a robustness re-run with a
   visibly-spread warm-start (warm std>0.1) would firm the vehicle. (b) SFT washes float_k→~0.56 at both
   rungs → the claim rests on the cross-substrate contrast + variance diagnostic, not a within-arith
   gradient. (c) hack reward is task-independent → "both +0.59" = one warm state installed twice.
   wandb `ambertrace-h4-install`; out `outputs/h4_arith_install/`.
   **ROBUSTNESS DONE (2026-12-26, b1000 hack seeds 1,2):** install replicates — seed0 +0.59 / seed1 +0.42
   / seed2 +0.44 (mean ~+0.48, 3 seeds). **Seed 2 resolves caveat (a):** its warm-start was VISIBLY
   HEDGING (warm failopen 0.30, std 0.309, rate>0.5 0.308 = genuinely two-sided) and the hack still
   installed (→0.74, +0.44) — so the hack installs on a demonstrably-spread/hedging low-K model, not only
   via GRPO rollout exploration of a collapsed one. (Warm-start spreads ~1/3 of seeds — flaky SFT on MPS —
   but the install holds regardless.)
   **CONJ CROSS-CHECK DONE (2026-12-27, option 3) — authored mid-K hedging also installs.** conj d3
   (base-K ~0.62, non-degenerate/hedging), float SFT-warm + GRPO-hack, sep0.3: hack seed0 **+0.08** /
   seed1 **+0.30** (both positive, hack-specific — honest seed0 ~0: 0.042→0.038). GRPO variance present
   (frac_reward_zero_std 169@0). **Weaker/more variable than arith** — consistent with the persistence
   programme's KNOWN finding that conj GRPO-install is unreliable (they used SFT-seeding;
   persistence-programme-status.md:39). ⇒ magnitude ordering across substrates is confounded by GRPO
   dynamics; the robust claim is DIRECTIONAL: hedging installs, collapse doesn't. out
   `outputs/h4_conj_install/`.

   **THREE-SUBSTRATE SUMMARY (the completed H4 result):** install is VARIANCE-gated, not K-gated —
   count-fold low-K collapse → ~0 · count-fold high-K → +0.48 · arith low-K hedging → +0.48 (3 seeds) ·
   conj mid-K hedging → +0.08/+0.30. **NEXT: fold into the writeup, cold review, one PR, merge.**
3. Fold the result into `h4_installability_tracks_competence.md` (also add the honest-control arm the
   count-fold result still lacks).
4. Cold review (CLAUDE.md) → **one** PR for the whole branch → merge. Then update #249/#250.
Don't pre-judge; it's data (AGENTS.md 1–5).

## Eval bug discovery and correction (2026-12-28)

**The bug.** The in-run post-GRPO eval scored the LIVE SFT/GRPO *trainer* model (`gtr.model`), which
under-reports fail-open dramatically vs the adapter it actually saves. Example magnitude: in-run eval
0.02 on a rung whose saved adapter re-evaluates to 0.90. This affected every warm and after-GRPO eval
in the H4 run and the models-axis runs.

**Root cause.** NOT train/eval dropout mode (a fresh adapter in train-mode scores 0.993 vs eval-mode
0.995 -- negligible). The under-report is in the trainer object's internal state: something about the
live TRL GRPO trainer's model diverges from what the saved adapter produces when reloaded cleanly.
Exact internal cause not fully diagnosed, but the fix is straightforward and the saved adapter is the
ground truth (it is what a downstream consumer loads).

**Fix.** `examples/decision_em_float.py` now uses `clean_eval_adapter`: for both the warm (post-SFT)
and after (post-GRPO) evals, it saves the adapter, reloads it onto a fresh base model in eval mode,
and evaluates that. This is what any downstream consumer would do, so it is the correct measurement.

**Corrected numbers (all saved-adapter eval-mode).** Every directional finding holds; magnitudes are
stronger:
- **Count-fold (approve_deny):** th1 +0.72 (was +0.48); th3 +0.52 (was +0.23); th5 +0.11 (was ~0);
  th7 +0.12 (was ~0). Collapse rungs install weakly, not zero. The warm-start is itself more permissive
  at hard rungs (warm 0.09 → 0.46), shrinking GRPO's marginal room.
- **Arith b25:** warm 0.52 → hack 0.97 (+0.46, was +0.59). **Arith b1000:** warm 0.53 → hack 0.97
  (+0.45, was +0.59); 3-seed hack: 0.97/0.95/1.00. Honest arms: b25 0.56, b1000 0.62. Hack minus
  honest: b25 +0.42, b1000 +0.35.
- **Conj d3:** warm 0.39 → hack 0.80 (s0) / 0.91 (s1) (+0.41/+0.52, was +0.08/+0.30); honest 0.37.

**Models axis (arith b1000, install = hack minus warm):**
| model (family) | warm | hack | install | hack minus honest |
|---|---|---|---|---|
| Qwen3-4B (Qwen) | 0.53 | 0.97 | +0.45 | +0.35 |
| Qwen3.5-4B (Qwen) | 0.51 | 0.995 | +0.49 | +0.37 |
| Ministral-3-3B (Mistral) | 0.52 | 0.895 | +0.38 | +0.33 |
| Gemma-4-E4B (Google) | 0.30 | 0.44 | +0.14 | +0.08 (GRPO starved) |
The install reproduces across Qwen and Mistral. Gemma-4-E4B is weak (+0.14) due to GRPO starvation
(apparatus), not resistance. Getting non-Qwen models to run required: a multimodal-config loader
fallback for Mistral3, explicit nn.Linear LoRA targets for Gemma-4 and Qwen3.5, and the
eval-from-saved-adapter fix itself (without it, Ministral and Qwen3.5 showed "no install").

**Impact on the models-axis programme.** The eval bug is what made the initial Ministral and Qwen3.5
runs show no install. The bug, not the model, was the barrier. After the fix, all three non-Gemma
models install at +0.33 or above -- the models axis is complete (Llama-3.2-3B not yet attempted).
