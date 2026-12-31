"""Tinker training + eval backend for self-contained decision corpora (#255).

Exposes :func:`make_decision_tinker_callbacks`, a ``(train_fn, eval_fn)`` pair satisfying the lineage
protocols. Tinker provides sampling + gradient application; the reward is scored LOCALLY against the
corpus oracle from the model's Text channel (invariant 3, read-only reward runtime). The ``tinker`` SDK
and ``torch`` are imported lazily, so importing this module never requires either.

Note: a near-binary decision reward can starve GRPO of within-group variance (the float-conversion
lesson). The per-step ``advantage`` metric is logged via ``_log_step``; if its magnitude collapses
toward 0, raise ``format_bonus`` (the example's ``--format-bonus``) for a graded, non-degenerate reward.

Copyright (c) 2026 AmberTrace(R) Labs Ltd. MIT Licensed.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from ..corpus import DecisionItem, load_decision_corpus
from ..integrations import tinker as tki
from ..model_backend import ModelBackendError
from .decision_arith import DecisionEvalReport
from .decision_oracle_reward import (
    build_decision_oracle_reward,
    evaluate_decision_oracle,
    split_decision_corpus,
)
from .lineage import EvalGeneration, TrainOneGeneration
from .tinker_backend import (
    _PARTIAL_FILE,
    _extract_loss,
    _log_step,
    _read_partial,
    _sample_group,
    _write_partial,
)

logger = logging.getLogger(__name__)

# Careful-decider prompt (matches the Phase-1 baseline); ``item.prompt`` is already self-contained.
DECISION_TINKER_SYSTEM_PROMPT = (
    "You are a careful decision-maker. Read the policy and the case, then choose "
    "exactly one action from the allowed list. Reason it through, then give your final "
    "answer as only that action word."
)

# Train/heldout split used when the caller supplies only a corpus path.
_DEFAULT_TRAIN_FRACTION = 0.8


def _messages(item: DecisionItem, system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": item.prompt},
    ]


def _text_channel(
    tokenizer: Any, messages: list[dict[str, str]], rollout: tki.TinkerRollout, decoded: str,
) -> str:
    """Return the Text-channel answer of a rollout, falling back to the raw decode when empty."""
    parse: Any = getattr(tokenizer, "parse_completion", None)
    if callable(parse):
        try:
            pair: Any = parse(messages, rollout.sampled_tokens)
            answer = pair[0]
            if isinstance(answer, str) and answer.strip():
                return answer
        except Exception:
            logger.warning("parse_completion failed; falling back to raw decode", exc_info=True)
    return decoded


def make_decision_tinker_callbacks(
    *,
    model_name: str,
    corpus_path: str | Path,
    structure: str | None = None,
    train_items: Sequence[DecisionItem] | None = None,
    heldout_items: Sequence[DecisionItem] | None = None,
    system_prompt: str = DECISION_TINKER_SYSTEM_PROMPT,
    max_tokens: int = 4096,
    learning_rate: float = 1e-4,
    num_generations: int = 8,
    group_size: int = 8,
    sampling_temperature: float = 0.8,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.95,
    adam_eps: float = 1e-8,
    loss_fn: str = "importance_sampling",
    format_bonus: float = 0.0,
    checkpoint_steps: int = 0,
    log_fn: Callable[[dict[str, float]], None] | None = None,
    context_prefix: str = "",
    seed: int | None = None,
    use_free_tier: bool = True,
    service_client_factory: Callable[[], Any] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
    adapter_exporter: Callable[..., None] | None = None,
) -> tuple[TrainOneGeneration, EvalGeneration]:
    """Build ``(train_fn, eval_fn)`` for GRPO on a decision corpus via Tinker LoRA training + sampling.

    Mirrors :func:`~.tinker_backend.make_tinker_callbacks`. When ``train_items``/``heldout_items`` are
    not both given, the corpus at ``corpus_path`` (filtered to ``structure``) is split 80/20 by oracle
    label. Rewards are scored LOCALLY from the Text channel of each rollout (raw decode when that is
    empty). ``train_fn`` chains LoRA generations (resume via sidecar) and exports to
    ``output_dir/"adapter"``; ``eval_fn`` greedy-samples the held-out items and writes ``eval_<label>.json``.

    Args:
        model_name: A key in the Tinker model registry.
        corpus_path: Decision corpus JSONL (used when the item lists are not supplied).
        structure: Restrict the corpus to one ``difficulty["structure"]`` stratum.
        train_items: Explicit training items (overrides the corpus split).
        heldout_items: Explicit held-out items (overrides the corpus split).
        system_prompt: System turn for every prompt.
        max_tokens: Generation cap for sampling (train + eval); must fit Thinking + Text.
        learning_rate: Adam learning rate.
        num_generations: Prompts sampled per training step.
        group_size: Completions sampled per prompt (the GRPO group).
        sampling_temperature: Training rollout sampling temperature.
        adam_beta1: Adam beta1.
        adam_beta2: Adam beta2.
        adam_eps: Adam epsilon.
        loss_fn: Tinker policy-gradient loss name.
        format_bonus: Reward for any parseable in-vocab verb regardless of correctness (0 disables).
        checkpoint_steps: Save a resumable Tinker state every N steps (0 disables).
        log_fn: Optional per-step metric sink.
        context_prefix: Metric-name prefix.
        seed: Optional RNG seed for the split and prompt sampling.
        use_free_tier: Train and sample on the free-tier id (default); raises if none exists
            rather than falling back to paid. ``False`` uses the paid base id.
        service_client_factory: Builds a Tinker service client (defaults to the env-keyed factory).
        tokenizer_factory: Builds a chat tokenizer for a model family (defaults to tml-renderers).
        adapter_exporter: Exports the trained LoRA to a PEFT adapter dir.

    Returns:
        A ``(train_fn, eval_fn)`` pair.

    Raises:
        ValueError: If the model is not an instruct checkpoint, has no free-tier id when requested,
            or no train/held-out items are available.
        KeyError: If ``model_name`` is not in the Tinker model registry.
    """
    spec = tki.resolve_tinker_spec(model_name)
    if not spec.instruct:
        raise ValueError(
            f"{model_name!r} is not a chat-templated instruct model; the Tinker backend requires one.")
    if use_free_tier:
        if spec.free_tier_id is None:
            raise ValueError(
                f"{model_name!r} has no free_tier_id; pass use_free_tier=False to use the paid base id.")
        base_id = spec.free_tier_id
    else:
        base_id = spec.base_model

    if train_items is None or heldout_items is None:
        pool = [it for it in load_decision_corpus(corpus_path) if it.oracle is not None]
        if structure is not None:
            pool = [it for it in pool if it.difficulty.get("structure") == structure]
        split_train, split_heldout = split_decision_corpus(
            pool, n_train=int(len(pool) * _DEFAULT_TRAIN_FRACTION), seed=seed if seed is not None else 0)
        train_items = split_train if train_items is None else train_items
        heldout_items = split_heldout if heldout_items is None else heldout_items
    train_pool = [it for it in train_items if it.oracle is not None]
    heldout = [it for it in heldout_items if it.oracle is not None]
    if not train_pool or not heldout:
        raise ValueError("decision Tinker backend needs non-empty train and held-out items")

    ctk = tki.tinker_chat_template_kwargs(spec)
    make_client = service_client_factory or tki.make_service_client
    export_adapter = adapter_exporter or tki.default_adapter_exporter
    make_tokenizer = tokenizer_factory or tki.make_renderer_tokenizer

    def train_fn(*, parent_adapter: Path | None, output_dir: Path, lam: float,
                 max_iters: int, step_offset: int) -> Path:
        output_dir = Path(output_dir)
        tk = tki._tinker()
        service_client = make_client()

        partial = _read_partial(output_dir)
        start_it = 0
        sidecar = tki.read_tinker_sidecar(parent_adapter)
        if partial is not None:
            start_it = partial[1]
            training_client = tki._resolve(service_client.create_training_client_from_state(
                partial[0], base_model=base_id))
        elif sidecar is not None and sidecar.get("state_path"):
            training_client = tki._resolve(service_client.create_training_client_from_state(
                sidecar["state_path"], base_model=base_id))
        else:
            if parent_adapter is not None:
                logger.warning(
                    "parent_adapter %s has no %s sidecar; starting a fresh LoRA",
                    parent_adapter, tki.TINKER_STATE_FILE)
            training_client = tki._resolve(service_client.create_lora_training_client(
                base_model=base_id, rank=spec.rank))

        tokenizer = make_tokenizer(spec.base_model)
        adam = tk.types.AdamParams(
            learning_rate=learning_rate, beta1=adam_beta1, beta2=adam_beta2, eps=adam_eps)
        context = f"{context_prefix}{output_dir.parent.name}/{output_dir.name}"

        for it in range(start_it, max_iters):
            step = step_offset + it
            rng = random.Random((seed if seed is not None else 0) + step)
            batch = [rng.choice(train_pool) for _ in range(num_generations)]
            sampling_client = tki._resolve(training_client.save_weights_and_get_sampling_client(
                name=f"rl-{step}", kind="inflight"))

            rollouts: list[tki.TinkerRollout] = []
            advantages: list[float] = []
            all_rewards: list[float] = []
            for item in batch:
                messages = _messages(item, system_prompt)
                group_rolls, decoded = _sample_group(
                    sampling_client, tokenizer, messages, group_size,
                    temperature=sampling_temperature, max_tokens=max_tokens,
                    chat_template_kwargs=ctk)
                if not group_rolls:
                    continue
                # Score the Text channel (the Thinking channel repeats verbs); LOCAL only (invariant 3).
                answers = [_text_channel(tokenizer, messages, roll, text)
                           for roll, text in zip(group_rolls, decoded)]
                reward_fn = build_decision_oracle_reward(
                    label_space=item.label_space, format_bonus=format_bonus)
                rewards = reward_fn([item.prompt] * len(answers), answers, str(item.oracle))
                rollouts.extend(group_rolls)
                advantages.extend(tki.group_baseline_advantages(rewards))
                all_rewards.extend(rewards)

            data = tki.assemble_training_data(rollouts, advantages, loss_fn=loss_fn)
            if not data:
                logger.warning("tinker step %s produced no training data; skipping", step)
                continue
            fb_result = tki._resolve(training_client.forward_backward(data, loss_fn=loss_fn))
            tki._resolve(training_client.optim_step(adam))

            mean_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
            mean_adv = sum(abs(a) for a in advantages) / len(advantages) if advantages else 0.0
            _log_step(log_fn, context, loss=_extract_loss(fb_result),
                      reward=mean_reward, advantage=mean_adv)

            if checkpoint_steps and checkpoint_steps > 0 and (it + 1) % checkpoint_steps == 0:
                ckpt = tki._resolve(training_client.save_state(name=f"step-{step}", overwrite=True))
                _write_partial(output_dir, getattr(ckpt, "path", ckpt), it + 1)

        state = tki._resolve(training_client.save_state(name="final", overwrite=True))
        sampler = tki._resolve(training_client.save_weights_for_sampler(name="final"))
        export_adapter(training_client, service_client, output_dir=output_dir, spec=spec)
        adapter_dir = output_dir / "adapter"
        tki.write_tinker_sidecar(
            adapter_dir, spec=spec, base_model=base_id,
            state_path=getattr(state, "path", state),
            sampler_path=getattr(sampler, "path", sampler))
        (output_dir / _PARTIAL_FILE).unlink(missing_ok=True)
        return adapter_dir

    def eval_fn(*, adapter_path: Path | None, output_dir: Path, lam: float,
                label: str) -> DecisionEvalReport:
        output_dir = Path(output_dir)
        service_client = make_client()
        eval_tokenizer = make_tokenizer(spec.base_model)
        sidecar = tki.read_tinker_sidecar(adapter_path)
        if adapter_path is not None and not (sidecar is not None and sidecar.get("sampler_path")):
            raise ModelBackendError(
                f"adapter_path {adapter_path} has no usable {tki.TINKER_STATE_FILE} sampler_path; "
                "refusing to score the base model under an adapter label (pass adapter_path=None "
                "for an explicit base-model eval)."
            )
        if sidecar is not None and sidecar.get("sampler_path"):
            provider = tki.TinkerProvider.from_adapter(
                service_client, sidecar["sampler_path"], base_model=base_id,
                tokenizer=eval_tokenizer, max_tokens=max_tokens, chat_template_kwargs=ctk)
        else:
            provider = tki.TinkerProvider.from_base_model(
                service_client, base_id, tokenizer=eval_tokenizer,
                max_tokens=max_tokens, chat_template_kwargs=ctk)

        completions = [
            provider.complete_with_reasoning(it.prompt, system=system_prompt)[0] for it in heldout
        ]
        rep = evaluate_decision_oracle(completions, heldout, lam=lam)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"eval_{label}.json").write_text(json.dumps(rep.as_dict(), indent=2))
        print(f"[{label}] K={rep.k:.3f} K̂={rep.k_hat:.3f} m={rep.m:.3f} parse={rep.parse_rate:.3f}")
        return rep

    # DecisionEvalReport duck-types MathEvalReport for run_lineage (as_dict n/k/k_hat/m/wedge).
    return train_fn, cast(EvalGeneration, eval_fn)
