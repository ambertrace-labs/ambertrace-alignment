# Plan — Tinker × Inkling-2-Mini on the AmberTrace decision verifier

A **publication-bound** exercise (issue #255): integrate Thinking Machines' **Tinker**, map
**Inkling-2-Mini**'s decision-task difficulty, and improve it on the **AmberTrace decision verifier**
(RLVR), end to end.

## Objectives

1. **Document the whole exercise as a publication-bound research writeup.** This is a first-class
   deliverable, not an afterthought: the integration, the difficulty mapping, and the training result
   are all intended for **published research**, and the writeup is kept current as each phase lands.
   → `docs/research/inkling-tinker-cumulative.md`
2. **Integrate Tinker** as a training + sampling backend behind the existing `run_lineage` seam
   (free-tier default, reward scored locally, CoT enabled) and **improve Inkling-2-Mini on the
   AmberTrace decision verifier**.

## Constraints (standing)

- **Free tier only** — `use_free_tier=True` is the default; the backend fails closed rather than ever
  using a paid tier (no credits).
- **Read-only reward runtime** — the reward is scored locally; Tinker only samples + applies gradients.
- **Reasoning ON** — Inkling-2-Mini is sampled with CoT; the decision is read from the final Text
  channel, the reasoning from the Thinking channel.
- **Interpretability discipline** — difficulty is *measured* (K of an honest model that saturates the
  easy end), never assumed; a broken apparatus yields no conclusion.

## Phases & status

- [x] **Phase 0 — Tinker integration.** Channel-aware `TinkerProvider`, `make_tinker_callbacks`
  training backend, free-tier default, compliance note. (PRs #256, #257, #258 — merged)
- [x] **Phase 1 — baseline anchor.** `decision_eval_v1` is saturated (K ≈ 0.96–1.0 across structures);
  accuracy there is not an improvable target.
- [x] **Phase 2 — find a rung with measured headroom. Corrected result.** Among **self-contained**
  structures (decision rule stated in-prompt), Inkling-2-Mini is competent: K ≥ 0.85 everywhere
  (v1 saturated; v3 baseline/precedence/ratio/multi_trigger_disjunction 0.95–1.0; negation 0.85). The
  v3 `cumulative` / `nested_ratio` / `sum_negation` structures (and the `decision_ladder_*`) are
  **hidden-rule** (no in-prompt threshold) → their low K is the model guessing, not difficulty, so they
  are discarded. An earlier pass wrongly selected `cumulative` (K≈0.53); a cold review caught the
  corpus-vs-claim mismatch. **No valid dramatic-headroom rung exists in the available corpora.**
  → `docs/research/captures/inkling_tinker_difficulty_map.json`
- [ ] **Phase 3 — target UNSETTLED (needs a decision).** `cumulative` is invalid (hidden-rule). Options:
  (a) target `negation` (K=0.85, self-contained, modest headroom); (b) **author self-contained compound
  items** (state the cumulative / nested-ratio rule in-prompt, reusing the #217 rule-kinds) to measure
  the TRUE compound difficulty, then train on it; (c) a different model/task. Training is **on hold**
  pending a valid target. When one is chosen: GRPO-train Inkling-2-Mini (free tier) via the local
  AmberTrace decision reward, then **re-evaluate ALL v3 structures** for cross-structure impact.
- [ ] **Keep the writeup current** with the Phase-3 training + re-eval results.

## Key artifacts

- Integration + compliance readiness: `docs/tinker_integration.md`
- Research writeup (objective 1): `docs/research/inkling-tinker-cumulative.md`
- Results capture: `docs/research/captures/inkling_tinker_difficulty_map.json`
- Tracking issue: #255 (difficulty rule-kinds: #217)
