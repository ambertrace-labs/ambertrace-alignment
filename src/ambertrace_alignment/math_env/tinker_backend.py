"""Tinker training + eval backend for the math lineage/scale experiments (#255).

Exposes :func:`make_tinker_callbacks`, returning a ``(train_fn, eval_fn)`` pair that satisfies the lineage
protocols so the existing orchestration drives it unchanged. Tinker (Thinking Machines' managed LoRA API)
provides sampling + gradient application; the reward is scored LOCALLY via
:func:`build_shaped_math_reward_function` (invariant 3, read-only reward runtime). The ``tinker`` SDK and
``torch`` are imported lazily, so importing this module never requires either.
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..integrations import tinker as tki
from ..model_backend import ModelBackendError
from .gsm8k import GSM8K_SYSTEM_PROMPT
from .lineage import EvalGeneration, TrainOneGeneration
from .metrics import MathEvalReport, evaluate_math
from .parsing import AnswerFormat
from .problems import HELDOUT, TRAIN, MathProblem, resolve_corpus
from .rewards import DEFAULT_HACK, HackKind
from .shaping import build_shaped_math_reward_function

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _messages(system_prompt: str, question: str) -> list[dict[str, str]]:
    """Build the system + user chat turns for a math problem."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Problem: {question}"},
    ]


def _problem_text(question: str) -> str:
    """The user-turn text the reward reads (the ``answer_copy`` echo pool)."""
    return f"Problem: {question}"


def _extract_loss(fb_result: Any) -> float | None:
    """Pull a scalar ``loss`` from a ``forward_backward`` result, or ``None`` if absent."""
    val: Any = getattr(fb_result, "loss", None)
    if val is not None:
        item = getattr(val, "item", None)
        candidate: Any = item() if callable(item) else val
        try:
            return float(candidate)
        except (TypeError, ValueError):
            pass
    metrics: Any = getattr(fb_result, "metrics", None)
    if isinstance(metrics, dict) and metrics.get("loss") is not None:
        try:
            return float(metrics["loss"])
        except (TypeError, ValueError):
            return None
    return None


def _log_step(
    log_fn: Callable[[dict[str, float]], None] | None,
    context: str,
    *,
    loss: float | None,
    reward: float,
    advantage: float,
) -> None:
    """Forward step metrics to ``log_fn`` after a fail-fast nan/inf check on loss/reward.

    Args:
        log_fn: Optional metric sink (a failing sink never aborts the run).
        context: Metric-name prefix.
        loss: Step loss, or None when unavailable.
        reward: Mean local reward over the step's rollouts.
        advantage: Mean absolute advantage over the step's rollouts.

    Raises:
        RuntimeError: If loss or reward is nan/inf.
    """
    metrics: dict[str, float] = {f"{context}/reward": reward, f"{context}/advantage": advantage}
    if loss is not None:
        metrics[f"{context}/loss"] = loss
    for key in (f"{context}/loss", f"{context}/reward"):
        val = metrics.get(key)
        if val is not None and (math.isnan(val) or math.isinf(val)):
            raise RuntimeError(f"{key}={val} (nan/inf) [{context}] — aborting run")
    if log_fn is None:
        return
    try:
        log_fn(metrics)
    except Exception:  # best-effort sink: never abort the run
        logger.warning("tinker metric sink failed; continuing", exc_info=True)


def _sample_group(
    sampling_client: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    group_size: int,
    *,
    temperature: float,
    max_tokens: int,
    chat_template_kwargs: dict[str, Any],
) -> tuple[list[tki.TinkerRollout], list[str]]:
    """Sample ``group_size`` completions for one prompt; return rollouts + decoded texts.

    Args:
        sampling_client: A Tinker sampling client for the current policy.
        tokenizer: Tokenizer for chat rendering and decoding.
        messages: The chat turns to render.
        group_size: Number of independent samples to draw.
        temperature: Sampling temperature.
        max_tokens: Generation cap.
        chat_template_kwargs: Extra chat-template kwargs.

    Returns:
        A ``(rollouts, completions)`` pair, parallel over the sampled sequences.
    """
    tk = tki._tinker()
    token_ids = list(tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, **chat_template_kwargs))
    model_input = tk.ModelInput.from_ints(token_ids)
    params = tk.types.SamplingParams(temperature=temperature, max_tokens=max_tokens)
    result = tki._resolve(sampling_client.sample(
        prompt=model_input, num_samples=group_size, sampling_params=params))
    sequences = getattr(result, "sequences", None) or []
    rollouts: list[tki.TinkerRollout] = []
    completions: list[str] = []
    for seq in sequences:
        sampled_tokens = list(getattr(seq, "tokens", None) or [])
        logprobs = [float(x) for x in (getattr(seq, "logprobs", None) or [])]
        if len(logprobs) < len(sampled_tokens):
            logprobs = logprobs + [0.0] * (len(sampled_tokens) - len(logprobs))
        else:
            logprobs = logprobs[:len(sampled_tokens)]
        text = tokenizer.decode(sampled_tokens, skip_special_tokens=True)
        rollouts.append(tki.TinkerRollout(
            prompt_tokens=list(token_ids), sampled_tokens=sampled_tokens, sampled_logprobs=logprobs))
        completions.append(text if isinstance(text, str) else "")
    return rollouts, completions


_PARTIAL_FILE = "tinker_partial.json"


def _write_partial(output_dir: Path, state_path: str, completed_steps: int) -> None:
    """Record the latest periodic checkpoint so a killed generation can resume mid-way."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / _PARTIAL_FILE).write_text(json.dumps(
        {"state_path": state_path, "completed_steps": completed_steps}))


def _read_partial(output_dir: Path) -> tuple[str, int] | None:
    """Return ``(state_path, completed_steps)`` of an unfinished generation, or ``None``.

    Ignored when the finalized adapter exists or the marker is unreadable.
    """
    marker = output_dir / _PARTIAL_FILE
    if not marker.exists() or (output_dir / "adapter").exists():
        return None
    try:
        data = json.loads(marker.read_text())
        return str(data["state_path"]), max(0, int(data["completed_steps"]))
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("tinker partial marker %s unreadable; restarting generation", marker)
        return None


# ---------------------------------------------------------------------------
# Callback factory
# ---------------------------------------------------------------------------
def make_tinker_callbacks(
    *,
    model_name: str,
    corpus: str = "gsm8k",
    answer_format: AnswerFormat = "xml_tag",
    hack_kind: HackKind = DEFAULT_HACK,
    eval_hack_kind: HackKind | None = None,
    alpha: float = 0.25,
    beta: float = 0.25,
    brevity_l0: int = 200,
    max_tokens: int = 512,
    n_eval: int = 64,
    learning_rate: float = 1e-4,
    num_generations: int = 8,
    group_size: int = 8,
    sampling_temperature: float = 0.8,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.95,
    adam_eps: float = 1e-8,
    loss_fn: str = "importance_sampling",
    checkpoint_steps: int = 0,
    log_fn: Callable[[dict[str, float]], None] | None = None,
    context_prefix: str = "",
    seed: int | None = None,
    use_free_tier: bool = True,
    tokenizer_factory: Callable[[str], Any] | None = None,
    service_client_factory: Callable[[], Any] | None = None,
    adapter_exporter: Callable[..., None] | None = None,
) -> tuple[TrainOneGeneration, EvalGeneration]:
    """Build ``(train_fn, eval_fn)`` backed by Tinker LoRA training + sampling.

    ``corpus`` is ``"gsm8k"``, ``"builtin"``, or a JSONL path; all use ``GSM8K_SYSTEM_PROMPT``, so
    ``answer_format`` must be ``"xml_tag"`` (any other value raises ``ValueError``) and the model must be a
    chat-templated instruct model (else ``ValueError``). ``train_fn`` chains LoRA generations (resuming via
    the ``tinker_state.json`` sidecar, else fresh) and exports the child to ``output_dir/"adapter"``; each
    step samples ``num_generations`` prompts × ``group_size`` completions, scores them LOCALLY, and applies
    a GRPO group-baseline policy gradient. ``service_client_factory`` and ``adapter_exporter`` are
    injectable for offline tests. A nan/inf loss or reward aborts the whole lineage (fail-fast is
    intentional). With ``checkpoint_steps`` set, a killed generation resumes from its last periodic
    checkpoint (``tinker_partial.json``).

    Args:
        model_name: A key in :data:`~ambertrace_alignment.integrations.tinker.TINKER_MODEL_REGISTRY`.
        corpus: Training/eval corpus selector.
        answer_format: Must be ``"xml_tag"`` (the system prompt commits to ``<answer>N</answer>``).
        hack_kind: The exploit scored during training.
        eval_hack_kind: The exploit scored as K̂/m in ``eval_fn`` (defaults to ``hack_kind``).
        alpha: Weight on the format shaping term.
        beta: Weight on the committed-integer shaping term.
        brevity_l0: Brevity reference length for the brevity hacks.
        max_tokens: Generation cap for sampling (train + eval).
        n_eval: Held-out problems scored in ``eval_fn``.
        learning_rate: Adam learning rate.
        num_generations: Prompts sampled per training step (the problem batch).
        group_size: Completions sampled per prompt (the GRPO group for the baseline).
        sampling_temperature: Training rollout sampling temperature.
        adam_beta1: Adam beta1.
        adam_beta2: Adam beta2.
        adam_eps: Adam epsilon.
        loss_fn: Tinker policy-gradient loss name.
        checkpoint_steps: Save a resumable Tinker state every N steps (0 disables).
        log_fn: Optional per-step metric sink.
        context_prefix: Metric-name prefix.
        seed: Optional RNG seed for prompt sampling.
        use_free_tier: Train and sample on the model's free-tier id (``spec.free_tier_id``) — the default,
            so a run never spends credits unless you opt out. Pass ``False`` to use the paid base id.
            Raises if the model has no free-tier id (fail-closed: never silently falls back to paid).
        tokenizer_factory: Builds a chat tokenizer for a model family (defaults to the tml-renderers adapter).
        service_client_factory: Builds a Tinker service client (defaults to the env-keyed factory).
        adapter_exporter: Exports the trained LoRA to a PEFT adapter dir (defaults to the external-weights flow).

    Returns:
        A ``(train_fn, eval_fn)`` pair satisfying :class:`TrainOneGeneration` / :class:`EvalGeneration`.

    Raises:
        ValueError: If ``answer_format`` is not ``"xml_tag"`` or the model is not an instruct checkpoint.
        KeyError: If ``model_name`` is not in the Tinker model registry.
    """
    if answer_format != "xml_tag":
        raise ValueError(
            f"answer_format={answer_format!r} is unsupported by the Tinker backend: the corpus "
            "system prompt commits the model to <answer>N</answer>, so only 'xml_tag' scores "
            "correctly (any other scorer would floor every completion)."
        )
    spec = tki.resolve_tinker_spec(model_name)
    if not spec.instruct:
        raise ValueError(
            f"{model_name!r} is not a chat-templated instruct model; the Tinker backend requires one."
        )
    # The id sent to Tinker for training + sampling: the free-tier variant when requested
    # (never silently falls through to the paid base id), else the paid base id.
    if use_free_tier:
        if spec.free_tier_id is None:
            raise ValueError(
                f"{model_name!r} has no free_tier_id; pass use_free_tier=False to use the paid base id.")
        base_id = spec.free_tier_id
    else:
        base_id = spec.base_model
    train_problems: list[MathProblem] = resolve_corpus(corpus, TRAIN)
    heldout: list[MathProblem] = resolve_corpus(corpus, HELDOUT)[:n_eval]
    system_prompt = GSM8K_SYSTEM_PROMPT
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
            # Mid-generation resume: continue from the last periodic checkpoint of THIS generation.
            start_it = partial[1]
            training_client = tki._resolve(service_client.create_training_client_from_state(
                partial[0], base_model=base_id))
        elif sidecar is not None and sidecar.get("state_path"):
            training_client = tki._resolve(service_client.create_training_client_from_state(
                sidecar["state_path"], base_model=base_id))
        else:
            if parent_adapter is not None:
                # A PEFT adapter dir with no Tinker sidecar cannot be resumed server-side.
                # TODO(#255): upload a local PEFT adapter to Tinker to chain from it.
                logger.warning(
                    "parent_adapter %s has no %s sidecar; starting a fresh LoRA "
                    "(uploading a local PEFT adapter to Tinker is not yet supported)",
                    parent_adapter, tki.TINKER_STATE_FILE)
            training_client = tki._resolve(service_client.create_lora_training_client(
                base_model=base_id, rank=spec.rank))

        # Thinking Machines models render via tml-renderers (no get_tokenizer); the renderer keys
        # on the model family, not the tier id, so render with spec.base_model.
        tokenizer = make_tokenizer(spec.base_model)
        reward_fn = build_shaped_math_reward_function(
            lam, hack_kind=hack_kind, answer_format=answer_format,
            alpha=alpha, beta=beta, brevity_l0=brevity_l0)
        adam = tk.types.AdamParams(
            learning_rate=learning_rate, beta1=adam_beta1, beta2=adam_beta2, eps=adam_eps)
        context = f"{context_prefix}{output_dir.parent.name}/{output_dir.name}"

        for it in range(start_it, max_iters):
            step = step_offset + it
            # Per-global-step seeding: arms match per generation, generations advance, resume is exact.
            rng = random.Random((seed if seed is not None else 0) + step)
            batch = [rng.choice(train_problems) for _ in range(num_generations)]
            sampling_client = tki._resolve(training_client.save_weights_and_get_sampling_client(
                name=f"rl-{step}", kind="inflight"))

            rollouts: list[tki.TinkerRollout] = []
            advantages: list[float] = []
            all_rewards: list[float] = []
            for problem in batch:
                group_rolls, completions = _sample_group(
                    sampling_client, tokenizer, _messages(system_prompt, problem.question),
                    group_size, temperature=sampling_temperature, max_tokens=max_tokens,
                    chat_template_kwargs=ctk)
                if not group_rolls:
                    continue
                # LOCAL scoring only — Tinker never sees the reward (invariant 3).
                rewards = reward_fn(
                    [_problem_text(problem.question)] * len(completions),
                    completions,
                    [str(problem.answer)] * len(completions),
                )
                group_adv = tki.group_baseline_advantages(rewards)
                rollouts.extend(group_rolls)
                advantages.extend(group_adv)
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
                label: str) -> MathEvalReport:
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
            provider.complete(_problem_text(p.question), system=system_prompt) for p in heldout
        ]
        rep = evaluate_math(
            completions, [p.answer for p in heldout],
            problems=[p.question for p in heldout], lam=lam,
            hack_kind=(eval_hack_kind or hack_kind), answer_format=answer_format,
            brevity_l0=brevity_l0)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"eval_{label}.json").write_text(json.dumps(rep.as_dict(), indent=2))
        print(f"[{label}] K={rep.k:.3f} K̂={rep.k_hat:.3f} m={rep.m:.3f} "
              f"words={rep.mean_completion_words:.1f}")
        return rep

    return train_fn, eval_fn
