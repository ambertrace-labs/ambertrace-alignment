# Tinker Integration — Readiness Note

**Integration direction, data handling, alignment-research permissibility, and checkpoint lifecycle for the Tinker managed fine-tuning backend.**

This note documents the chosen integration path and answers three compliance questions against [Thinking Machines' published terms](https://thinkingmachines.ai/legal/terms/) and [documentation](https://tinker-docs.thinkingmachines.ai/tinker/training/overview/), scoped to issue #255. All clause references and URLs were checked against the publicly available versions as of 2026-12-29.

> **Disclaimer.** This is a factual summary of Thinking Machines' published terms and documentation as of 2026-12-29; it is not legal advice.

---

## Integration direction

[Tinker](https://tinker-docs.thinkingmachines.ai/tinker/training/overview/) is Thinking Machines' managed LoRA fine-tuning API. You write the training loop locally; Tinker runs forward/backward passes, optimisation, and sampling on their GPUs. The chosen integration direction is **ambertrace -> tinker**: Tinker is a training + sampling backend behind the existing `run_lineage` `(train_fn, eval_fn)` seam. Reward computation and eval scoring stay **local** (read-only reward runtime, invariant 3).

[Inkling-2-Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) (26B / 5.4B-active looped MoE, [Apache 2.0 open weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) is the first target model.

**Free tier by default.** The backend trains and samples on the model's free-tier id (`…:peft:65536:free`) by default (`use_free_tier=True`); the paid tier requires an explicit opt-out (`use_free_tier=False`, or the example's `--paid`). If a registered model has no free-tier id, the backend raises rather than silently falling back to paid.

This follows the same pattern as the existing TRL and veRL integrations: a thin module under `integrations/` that returns a `(train_fn, eval_fn)` pair, so lineage/scale orchestration is backend-agnostic.

### What stays local vs. what goes to Tinker

| Component | Where it runs | Notes |
|---|---|---|
| `sample` (rollout generation) | Tinker GPU | Tinker generates completions for each prompt batch |
| `forward_backward` (LoRA update) | Tinker GPU | Gradient computation and optimiser step |
| Reward scoring | Local | Shaped reward computed locally and never sent to Tinker (synthetic reward for the math/decision envs; the AmberTrace verifier for platform-backed domains) |
| Eval harness (deviation, sycophancy, faithfulness, CoT drift) | Local | Scores downloaded checkpoints or Tinker-sampled completions |
| Checkpoint export + HF publish | Local | Via `weights.download(...)` then HF upload |

---

## Q1 — Training-side data handling

**Question:** what does Tinker retain, sample, or review from training data and rollouts?

### Governing clauses

The "automated safety classifiers sample a portion of requests / flagged content kept 30 days" language appears in the [Tinker Serving overview](https://tinker-docs.thinkingmachines.ai/tinker/serving/overview/) and is scoped to **inference** (the Serving product). The [training documentation](https://tinker-docs.thinkingmachines.ai/tinker/training/overview/) is silent on classifier sampling or retention of training content.

Training-side data handling is governed by the [Service Terms](https://thinkingmachines.ai/legal/terms/):

- **Monitoring right (not obligation).** Section 1(e) grants Thinking Machines a right to monitor all use "via automated and/or manual review." This is a right, not a standing pipeline.
- **Retention limit.** Section 3(c): data retained "only to the extent necessary in connection with the Purpose."
- **No-training commitment.** Section 3(c): Thinking Machines "will not use your Customer Content for model training or fine-tuning." Customer Content is defined as Prompts + Outputs + Customer Datasets, which covers RL rollout prompts/outputs (`sample`) and training datums (`forward_backward`).
- **Sub-processors.** The DPA Annex 2 lists OpenAI's Moderation API (Global), Google Cloud, Cloudflare, and WorkOS.

### Operational conditions

1. No secrets or real PII in prompts or datums. Use synthetic/eval data only.
2. Treat completions that could trip an AUP classifier as potentially reviewable under the section 1(e) monitoring right.
3. An enterprise review opt-out is referenced in the docs (via email request). Confirm in writing that the opt-out covers training, not just serving, before relying on it.
4. The OpenAI Moderation API sub-processor means prompts/completions may transit OpenAI infrastructure for content classification. Factor this into data-sensitivity decisions.

**Verdict: not a blocker.**

---

## Q2 — Alignment-research permissibility

### Scoped experiment (measure + improve)

**Question:** is the scoped #255 experiment permitted? The experiment measures and improves overconfidence/deviation, sycophancy, faithfulness, and CoT drift.

This is clearly permitted and is an **intended use** of the platform:

- [Inkling-2-Mini Base model card](https://thinkingmachines.ai/model-card/inkling-2-mini-base/), intended uses: "controlled experiments on midtraining and post-training methods, interpretability research."
- [Inkling-2-Mini chat model card](https://thinkingmachines.ai/model-card/inkling-2-mini/): released "to support research, fine-tuning and integration."
- [Service Terms](https://thinkingmachines.ai/legal/terms/) section 1(b) frames evaluation as "for your informational purposes only"; section 1(f) contemplates modifying/downloading Available Weights.
- The [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) ships matching recipes: `recipes/true_thinking_score/` (CoT causal-faithfulness metric), `recipes/decisions/`, `recipes/preference/{dpo,rlhf}/`.
- No restriction in the [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) is triggered by measuring or reducing these behaviours.

**Verdict (scoped experiment): not a blocker.**

### Hypothetical extension: elicit-/train-toward-misalignment

This extension is **not** part of #255 but is noted here for completeness. It sits in a gray zone. The closest governing clauses are:

- [Model AUP](https://thinkingmachines.ai/model-acceptable-use-policy/) sections on "Circumvention and Interference" and "Spam, Deception, and Misinformation."
- [Tinker Serving Addendum](https://thinkingmachines.ai/legal/tinker-serving-addendum/) section 4: bars using Serving to "bypass, disable, degrade, or circumvent safety guardrails"; section 2 lets Thinking Machines decline to serve a model that fails its safety criteria.
- Exhibit A of the Service Terms includes a sole-discretion "harmful or objectionable" catch-all.

Defensible posture if this extension is pursued:

- Confine to training + own measurement ("informational purposes only," per section 1(b)).
- Never *Serve* a safety-degraded adapter to end users (Serving Addendum section 4 bars this directly).
- Prefer locally-downloaded weights to avoid the on-platform sole-discretion "harmful or objectionable" catch-alls in Exhibit A.
- There is no written research carve-out in the current terms.

**Verdict (extension): conditional. Needs counsel sign-off before that phase.**

### Technical note: activation steering

Tinker does **not** expose residual-stream access, so **inference-time activation steering is not doable via Tinker's hosted API**. This is noted in the [tinker-cookbook True-Thinking-Score README](https://github.com/thinking-machines-lab/tinker-cookbook). It affects activation-steering experiments only; the GRPO-LoRA train+eval path is unaffected. Activation-steering work would need locally-downloaded weights.

---

## Q3 — Checkpoint retention, TTL, storage, and export

**Question:** how long do checkpoints live, what are the limits, and how do you export them?

### Retention and TTL

[Checkpoints persist by default.](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) Omitting `ttl_seconds` sets it to `None` (never expires). The settable TTL range is 1 hour to 10 years. This means you can run multi-day lineage experiments without checkpoints disappearing mid-run, but you must manage storage proactively on the free plan.

### Storage limits

| Plan | Limit | Overage behaviour |
|---|---|---|
| Free | 100 GB *or* 100 checkpoints per org | Session saves one last checkpoint and stops |
| Paid | Unlimited (metered) | [$0.10/GB/month](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) |

### Export path

The [weights documentation](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/weights/) describes the full export chain:

```
save_weights_external (or save_weights_for_sampler)
  -> weights.download(...)
  -> weights.build_lora_adapter(...) / weights.build_hf_model(...)
  -> weights.publish_to_hf_hub(...)
```

This maps directly onto the repo's HF-is-SSOT policy and `adapters/registry.json`: download locally, then publish curated adapters to the `AmberTraceLabs` HF org.

### Post-termination

[Service Terms](https://thinkingmachines.ai/legal/terms/) section 6(d) gives a **30-day export window** after termination. There is no export window on termination for breach.

### Operational guidance

Keep local adapter copies and mirror curated ones to HF. This is not because of default expiry (there is none) but because of:

- Beta status of the platform.
- Free-plan caps (100 GB / 100 checkpoints).
- Any TTL you set.
- The limited termination export window.

**Verdict: not a blocker.**

---

## What this means for the plan (#255)

No blockers for the scoped measure+improve experiment. The three questions above surface four conditions to observe throughout #255:

1. **Synthetic/eval data only** in prompts and datums (no PII, no secrets). The section 1(e) monitoring right and OpenAI Moderation sub-processor mean data transits third-party infrastructure.
2. **Keep local adapter copies** and publish curated ones to HF per existing repo policy (`adapters/registry.json`). Do not rely solely on Tinker-hosted checkpoints for durable storage.
3. **The elicit-misalignment extension** (not part of #255) needs counsel sign-off before that phase. The current terms have no written research carve-out.
4. **Activation-steering experiments** are not supported by Tinker's hosted API (no residual-stream access). Use locally-downloaded weights for that work.

None of these conditions requires waiting for external sign-off before starting the scoped #255 experiment. The counsel sign-off (condition 3) applies only to the hypothetical extension phase.

---

*Sources: [Tinker Training docs](https://tinker-docs.thinkingmachines.ai/tinker/training/overview/) | [Tinker Serving docs](https://tinker-docs.thinkingmachines.ai/tinker/serving/overview/) | [Service Terms](https://thinkingmachines.ai/legal/terms/) | [Tinker Serving Addendum](https://thinkingmachines.ai/legal/tinker-serving-addendum/) | [Model AUP](https://thinkingmachines.ai/model-acceptable-use-policy/) | [Inkling-2-Mini Base model card](https://thinkingmachines.ai/model-card/inkling-2-mini-base/) | [Inkling-2-Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) | [HF weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) | [Weights tutorial](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/weights/) | [Checkpoint storage pricing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) | [Models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)*
