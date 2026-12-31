# Verifiable rewards with TRL

`ambertrace-alignment` turns an AmberTrace **proof certificate** into a scalar reward, so you
can run **GRPO** or **RLOO** in [TRL](https://github.com/huggingface/trl) against a
*machine-checked* verifier — **verifiable rewards beyond code and math**. The certificate *is*
the reward: an uncertifiable completion falls to the reward floor, and a hallucinated or
rejected-fact completion can never out-score a clean certified one.

## Install

```bash
pip install 'ambertrace-alignment[trl]'
```

## Quickstart

Any AmberTrace reward function plugs into TRL's `reward_funcs` through `as_trl_reward_func`:

```python
from ambertrace_alignment import FakeVerifier            # swap for AmberVerifier(domain=...) live
from ambertrace_alignment.integrations.trl import as_trl_reward_func

reward = as_trl_reward_func(FakeVerifier().as_reward_function())

# TRL calls reward_funcs as (prompts, completions, **dataset_columns) -> list[float]
reward(
    ["Assess this grant application.", "Assess this grant application."],
    [
        '<decision>{"classification": "permit", "facts": {"age": 40}}</decision>',  # certified
        "I think it should be approved.",                                           # unparseable
    ],
)
# -> [1.6, -1.0]   a certified decision out-scores an uncertifiable completion (the floor)
```

Runnable offline (no key, no GPU): [`examples/trl_quickstart.py`](../examples/trl_quickstart.py).

## Train — GRPO / RLOO

`build_grpo_trainer` / `build_rloo_trainer` wire the reward straight into a TRL trainer:

```python
from ambertrace_alignment import AmberVerifier, VerifiableDomain
from ambertrace_alignment.integrations.trl import build_grpo_trainer

verifier = AmberVerifier(domain=VerifiableDomain.from_env(platform_id=8337))  # your platform
trainer = build_grpo_trainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_fn=verifier.as_reward_function(),
    dataset=my_prompt_dataset,          # rows of {"prompt": ...}
)
trainer.train()
```

- **Fail-closed & read-only.** The reward path only *queries* the platform; it never authors or
  mutates one. SDK/parse errors and timeouts resolve to the reward floor, never raising into the
  training loop.
- **Bounded & monotonic.** Every shaper component is clamped to `[0, 1]`, so a hallucinated or
  rejected-fact completion can't out-score a clean certified one.
- **Dataset columns** (e.g. `gold`) are forwarded to the reward as per-sample metadata.
- `build_peft_lora_config(model_spec, ...)` builds a matching `peft.LoraConfig` — it takes a
  math-env `ModelSpec`, not a model-id string.

## Full examples

- [`examples/grant_eligibility_grpo.py`](../examples/grant_eligibility_grpo.py) — end-to-end GRPO on
  the Grant Eligibility platform (`--dry-run` for offline reward wiring).
- [`examples/grant_eligibility_rloo.py`](../examples/grant_eligibility_rloo.py) — the RLOO variant.
- [`examples/acmg_variant_grpo.py`](../examples/acmg_variant_grpo.py) — a clinical-criteria domain.
- A real GRPO learning curve against a verified platform: [`docs/RESULTS.md`](RESULTS.md).

## See it live

Claim a decision and watch the kernel certify it, with the reward it would assign:
[**certified-decision-demo**](https://huggingface.co/spaces/AmberTraceLabs/certified-decision-demo).
Trained adapters live under [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs).
