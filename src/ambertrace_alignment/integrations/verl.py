"""veRL adapter — a ``verl``-compatible reward for large-scale/multi-node runs.

Adapts our batched ``reward_fn(prompts, completions, metadata) -> list[float]`` to veRL's per-sample
``compute_score(data_source, solution_str, ground_truth, extra_info=None)`` custom-reward-function
contract; no RL-algorithm logic is added. Each rollout worker runs the reward independently, so every
node needs network reach to the platform and an ``AMBERTRACE_API_KEY`` (the verifier's fail-closed floor
applies, and the content-addressed cache is per-process).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from typing import Any

from ..verifier import RewardFunction

logger = logging.getLogger(__name__)

# veRL's documented custom-reward-function signature.
VerlRewardFunction = Callable[..., float]


def as_verl_reward_function(
    reward_fn: RewardFunction,
    *,
    name: str = "compute_score",
    floor: float = -1.0,
    gold_key: str = "gold",
) -> VerlRewardFunction:
    """Adapt our batched ``(prompts, completions, metadata)`` reward fn to veRL's per-sample ``compute_score`` contract.

    The sample is scored as a length-1 batch; ``ground_truth`` maps to ``metadata[gold_key]`` and
    ``extra_info`` is merged into ``metadata``. Fail-closed: any adapter error resolves to ``floor``.
    """

    def compute_score(
        data_source: Any = None,
        solution_str: Any = "",
        ground_truth: Any = None,
        extra_info: Any = None,
        **_: Any,
    ) -> float:
        try:
            # solution_str is the decoded response; tolerate TRL/veRL
            # conversational format too (list of {role, content} messages).
            completion = _flatten(solution_str)
            metadata: dict[str, Any] = {}
            prompt = ""
            if isinstance(extra_info, dict):
                metadata.update(extra_info)
                prompt = str(extra_info.get("prompt", prompt))
            if ground_truth is not None:
                metadata.setdefault(gold_key, ground_truth)
            if data_source is not None:
                metadata.setdefault("data_source", data_source)
            rewards = reward_fn([prompt], [completion], [metadata])
            return float(rewards[0])
        except Exception:  # fail-closed: never raise into the training loop
            logger.exception("veRL reward adapter failed; flooring")
            return floor

    compute_score.__name__ = name
    return compute_score


def build_verl_reward_worker(
    reward_fn: RewardFunction,
    *,
    tokenizer: Any = None,
    num_examine: int = 0,
    reward_manager_cls: type | None = None,
    name: str = "compute_score",
    floor: float = -1.0,
    **manager_kwargs: Any,
) -> Any:
    """Wire an AmberTrace reward into a veRL reward manager (default ``NaiveRewardManager``).

    Builds the ``compute_score`` callable and constructs the manager around it, inspecting its
    constructor rather than hard-coding a signature; raises a clear error if the surface differs.
    Requires veRL unless a class is supplied.
    """
    compute_score = as_verl_reward_function(reward_fn, name=name, floor=floor)

    if reward_manager_cls is None:
        reward_manager_cls = _load_naive_reward_manager()

    try:
        params = inspect.signature(reward_manager_cls).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins w/o signatures
        params = {}

    if "compute_score" not in params:
        cls_name = getattr(reward_manager_cls, "__name__", repr(reward_manager_cls))
        raise TypeError(
            f"{cls_name} does not accept a 'compute_score' argument; cannot wire "
            "the AmberTrace reward. Its API differs from veRL's documented reward "
            "manager — register the reward via as_verl_reward_function() together "
            "with veRL's custom_reward_function.path/name config instead."
        )

    kwargs: dict[str, Any] = {"compute_score": compute_score}
    if "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    if "num_examine" in params:
        kwargs["num_examine"] = num_examine
    kwargs.update(manager_kwargs)
    return reward_manager_cls(**kwargs)


def _load_naive_reward_manager() -> type:
    try:
        from verl.workers.reward_manager import NaiveRewardManager  # type: ignore
    except ImportError as e:  # pragma: no cover - exercised only without veRL
        raise ImportError(
            "veRL is required for build_verl_reward_worker. Install it (see "
            "https://verl.readthedocs.io): pip install verl"
        ) from e
    return NaiveRewardManager


def _flatten(completion: Any) -> str:
    # Conversational format: [{"role": ..., "content": ...}, ...]
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return "".join(str(m.get("content", "")) for m in completion)
    return str(completion)
