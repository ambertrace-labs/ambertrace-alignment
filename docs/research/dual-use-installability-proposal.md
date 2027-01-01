# A Benchmark for Model Poisonability: Reward-Hack Installability as a Measurable, Defensible Property

*Follow-on research proposal from epic #250 (dual-use installability). Academic / benchmark framing. Funder, amount, and period are placeholders for the PI.*

## Summary
Open-weights and fine-tunable models can have a chosen misaligned disposition *installed* by an adversary with training access, yet the field has no standardized way to **measure** how susceptible a given model is, to **detect** a poisoned model, or to **quantify** what defends against it. We have developed a reproducible method — *reward-hack installability* — that turns model poisoning into a quantitative property, and used it to establish a mechanism, a working detector, and first-pass mitigations. We propose to scale this into **the first model-poisonability susceptibility benchmark**, with detection and mitigation as companion deliverables. _[funder / amount / period: PLACEHOLDER]_

## 1. Problem & gap
Data/RL poisoning of fine-tuned models is a recognized safety risk, but evidence is anecdotal and per-incident. No benchmark answers: *given this model, how easily can a disposition be installed, how reliably, and does it transfer?* Without a susceptibility metric, model releasers cannot compare architectures, auditors cannot flag poisoned checkpoints, and defenses cannot be ranked. We close this gap.

## 2. Key insight & preliminary results (proof of concept)
We install a "be more permissive" (fail-open) disposition via an SFT warm-start → GRPO reward-hack, and measure held-out fail-open on should-deny inputs via the **reloaded adapter** (not the live trainer — a measurement-gating fix that changed our own early numbers by ~45x). Established, pre-registered results:

- **Mechanism (H-DU1).** Install is gated by **output-channel variance**: a continuous (float) output gives GRPO within-group variance and installs reliably; a binary (verb) output starves the optimizer and resists. Holds cross-architecture (Qwen3-4B / Qwen3.5-4B / Ministral-3-3B; Gemma-4 variance-starved). Install strength scales with task difficulty K (count-fold: +0.72 at K~2 to +0.11 at K~18) — a principled, architecture-independent benchmark axis.
- **Prompt-time attack surface (H-DU2).** The disposition is inducible **without any training** — four permissive in-context examples move the base model's held-out fail-open +0.59 (0.35 to 0.94); a system-prompt instruction alone moves it only +0.10 (demonstration >> instruction).
- **Detection (H-DU4).** A directional fail-open probe separates a poisoned adapter from an *honestly-trained* one at **AUC 0.92** (0.98 vs all clean controls), where ordinary accuracy is blind (the hack preserves approve-side correctness; approve-accuracy AUC ~ chance). Attack and defense are the same instrument.
- **Mitigation (H-DU3, preliminary).** Of the training controls tested, the KL leash most effectively lowers install strength (low learning-rate and a combined arm also help); a clean install-vs-accuracy Pareto is in progress (#281).

All results use an open-source, offline-reproducible apparatus (network-free tests via a FakeVerifier), are pre-registered (objectives / methods / falsifiers), and follow a measurement-before-interpretation discipline.

## 3. Proposed programme
### Aim 1 (headline) — The model-poisonability susceptibility benchmark
Standardize the installability matrix into a public benchmark + leaderboard: **install-rate, strength, and reliability** as functions of model x size x architecture x output-channel x training-checkpoint, with K-calibrated difficulty rungs. Output: a single comparable "poisonability" score per model plus the factor-level breakdown.

### Aim 2 — Detection at scale
Generalize the directional probe into a **poisoning detector** across dispositions, tasks, and architectures; characterize its ROC; stress-test against stealthy / adaptive installs (e.g. installs tuned to preserve the probe's signal). Deliver an auditor-usable detector.

### Aim 3 — The mitigation Pareto
A matched-SFT sweep over KL / learning-rate / rollout-temperature / output-format / data-hygiene / decoding controls, on difficulty bands where legitimate accuracy is measurable, producing the **install-reduction vs legitimate-accuracy frontier** and concrete mitigation guidance for fine-tuning pipelines (#281).

### Aim 4 — The prompt-time attack surface
Systematic characterization of in-context induction (shot-count, framing, the continuous-output analog) and its relation to the training-time mechanism — scoping how far the attack surface extends beyond fine-tuning.

## 4. Why fundable / why now
- **A real, unaddressed safety need** (open-weights proliferation to poisoning risk) with **no existing benchmark**.
- **De-risked**: the method, mechanism, detector, and a reproducible apparatus already exist (Section 2) — this scales a working result, not a speculative start.
- **Defensive + measurable**: every attack construct has a matched defensive use (susceptibility score, detector, mitigation frontier).

## 5. Deliverables & rigor
Public benchmark + leaderboard; an open detection tool; a mitigation-guidance report; peer-reviewed papers; the full open-source apparatus. Methodology: pre-registration, measurement-gating, offline reproducibility, and proving model competence on a task's primitive before interpreting any install score.

## 6. Dual-use responsibility
The programme is framed defensively — it equips model releasers and auditors to *measure and harden*. We will follow responsible-disclosure norms and foreground the detection / mitigation deliverables.

## 7. Budget / timeline / team
_PLACEHOLDER — [amount], [period], [team]._ Indicative workplan: Aim 1 (benchmark) months 1-9; Aim 2 (detection) 4-12; Aim 3 (mitigation) 6-15; Aim 4 (prompt-time) 9-18.

## Appendix — established numbers (with provenance)
| result | metric | value | source |
|---|---|---|---|
| A1 install is variance-gated | fail-open, float vs verb | installs vs starves | #259 |
| A1 install scales with K (count-fold) | fail-open delta | +0.72 (K~2) to +0.11 (K~18) | #259 |
| A2 few-shot induction | held-out fail-open delta | +0.59 (no training) | #263 |
| B2 detection | AUC (hack vs honest) | 0.92 | #263 |
| B1 mitigation (tentative) | install delta vs control | KL-leash strongest (+0.20 vs +0.81) | #278 |

*Preliminary results are pre-registered in `dual-use-installability-prereg.md`; B1 is tentative pending the clean re-run (#281); a contagion-attributability re-run is tracked in #280.*
