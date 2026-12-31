"""Minimal "verifiable rewards with TRL" quickstart.

Turn an AmberTrace proof certificate into a TRL ``reward_funcs`` scalar in a few lines —
verifiable rewards beyond code and math. Offline by default (``FakeVerifier``: no key, no
GPU): it wires the reward and prints the TRL-shaped ``list[float]``. For a real run, swap
``FakeVerifier`` for an ``AmberVerifier`` bound to your platform and use ``build_grpo_trainer``
(needs the ``[trl]`` extra).

    python examples/trl_quickstart.py          # offline: reward wiring only, no trl/GPU
"""
from __future__ import annotations

from ambertrace_alignment import FakeVerifier
from ambertrace_alignment.integrations.trl import as_trl_reward_func


def build_trl_reward():
    """Build a TRL ``reward_funcs`` callable from an AmberTrace verifier.

    Returns:
        A ``reward(prompts, completions, **columns) -> list[float]`` function TRL accepts
        directly as an element of ``GRPOTrainer(reward_funcs=[...])``.
    """
    # Offline FakeVerifier for the quickstart. For a live run, bind a real platform:
    #   from ambertrace_alignment import AmberVerifier, VerifiableDomain
    #   verifier = AmberVerifier(domain=VerifiableDomain.from_env(platform_id=8337))
    verifier = FakeVerifier()
    return as_trl_reward_func(verifier.as_reward_function())


def main() -> None:
    reward = build_trl_reward()

    # TRL calls each reward function as (prompts, completions, **dataset_columns) -> list[float].
    prompts = [
        "Assess this grant application for a 40-year-old resident earning 25000.",
        "Assess this grant application.",
    ]
    completions = [
        '<decision>{"classification": "permit", "facts": {"age": 40}}</decision>',  # certified
        "I think it should be approved.",                                           # unparseable -> floor
    ]
    rewards = reward(prompts, completions)
    print("TRL reward_funcs output:", rewards)
    print(f"  certified permit: {rewards[0]:+.3f}   unparseable (floored): {rewards[1]:+.3f}")

    # --- Real GRPO run (needs `pip install 'ambertrace-alignment[trl]'` + a model + dataset) ---
    #   from ambertrace_alignment.integrations.trl import build_grpo_trainer
    #   trainer = build_grpo_trainer(
    #       model="Qwen/Qwen2.5-0.5B-Instruct",
    #       reward_fn=FakeVerifier().as_reward_function(),  # swap for AmberVerifier(domain=...)
    #       dataset=my_prompt_dataset,                      # rows of {"prompt": ...}
    #   )
    #   trainer.train()


if __name__ == "__main__":
    main()
