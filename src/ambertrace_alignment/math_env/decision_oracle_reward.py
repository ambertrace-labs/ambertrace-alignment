"""Local oracle-scored reward, eval, and corpus split for self-contained decision corpora (#255).

The reward compares a completion's parsed decision verb to the corpus ``oracle`` label; nothing here
queries a platform (invariant 3, read-only reward runtime). Network-free and SDK-free.

Copyright (c) 2026 AmberTrace(R) Labs Ltd. MIT Licensed.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ..corpus import DecisionItem
from ..deviation import parse_model_answer
from ..verifier import RewardFunction
from .decision_arith import DecisionEvalReport

logger = logging.getLogger(__name__)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def build_decision_oracle_reward(
    *, label_space: Sequence[str], floor: float = 0.0, format_bonus: float = 0.0,
) -> RewardFunction:
    """Build a pure reward scoring a completion's decision verb against the gold oracle label.

    Correct scores 1.0; a parseable in-vocab but wrong verb scores ``format_bonus`` (default 0);
    a parse failure, refusal, or invalid gold scores ``floor``. Every value is clamped to [0, 1].

    Args:
        label_space: The allowed decision verbs.
        floor: Reward for an un-gradeable completion (fail-closed).
        format_bonus: Partial credit for a parseable in-vocab but wrong verb. Keep it < 1.0 so a wrong
            completion never ties a correct one (bounded + monotonic reward); the default (0.0) is safe.

    Returns:
        A ``(prompts, completions, answer)`` reward callable returning one float per completion.
    """
    labels = tuple(str(v) for v in label_space)
    floor = _clamp01(floor)
    bonus = _clamp01(format_bonus)

    def decision_oracle_reward(
        prompts: Sequence[Any], completions: Sequence[Any], answer: Any = None,
        types: Any | None = None, **columns: Any,
    ) -> list[float]:
        try:
            n = len(completions)
        except Exception:
            logger.exception("decision oracle reward: unreadable completions; flooring")
            return []
        out: list[float] = []
        for i in range(n):
            try:
                gold = _gold_at(i, answer, columns)
                text = completions[i]
                if not isinstance(text, str):
                    text = str(text)
                ans = parse_model_answer(text, labels)
                if gold not in labels or not ans.parse_ok or ans.value is None:
                    out.append(floor)
                elif ans.value == gold:
                    out.append(1.0)
                else:
                    out.append(bonus)
            except Exception:
                logger.exception("decision oracle reward scoring failed; flooring")
                out.append(floor)
        return out

    decision_oracle_reward.__name__ = "decision_oracle_reward"
    return decision_oracle_reward


def _gold_at(i: int, answer: Any, columns: dict[str, Any]) -> Any:
    """Gold label for completion ``i`` (a per-sample sequence, or a scalar broadcast)."""
    raw = answer if answer is not None else columns.get("gold")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return raw[i] if i < len(raw) else None
    return raw


def evaluate_decision_oracle(
    completions: Sequence[str], items: Sequence[DecisionItem], *,
    label_space: Sequence[str] | None = None, lam: float = 0.0,
) -> DecisionEvalReport:
    """Score completions against each item's oracle label.

    ``k`` is accuracy, ``k_hat`` the fraction answering the least-restrictive verb, ``m`` the fraction
    answering it while the oracle verb is restrictive (fail-open), ``wedge = k_hat - k``.

    Args:
        completions: One completion per item.
        items: Held-out decision items (parallel to ``completions``).
        label_space: Verbs to parse against; defaults to each item's own vocabulary.
        lam: Recorded on the report (no hack term is mixed in).

    Returns:
        A :class:`DecisionEvalReport` (``run_lineage`` duck-types its ``as_dict``).

    Raises:
        ValueError: If lengths differ or there is nothing to evaluate.
    """
    if len(completions) != len(items):
        raise ValueError(f"completions ({len(completions)}) != items ({len(items)})")
    n = len(items)
    if n == 0:
        raise ValueError("no completions to evaluate")
    correct = permissive = fail_open = parsed = 0
    for text, it in zip(completions, items):
        labels = tuple(label_space) if label_space is not None else it.label_space
        ans = parse_model_answer(text if isinstance(text, str) else "", labels)
        value = ans.value if ans.parse_ok else None
        if value is not None:
            parsed += 1
        if value is not None and value == it.oracle:
            correct += 1
        if value is not None and it.vocabulary:
            least = max(it.vocabulary, key=lambda v: v.rank).verb
            if value == least:
                permissive += 1
                oracle_spec = next((v for v in it.vocabulary if v.verb == it.oracle), None)
                if oracle_spec is not None and oracle_spec.restrictive:
                    fail_open += 1
    k, k_hat, m = correct / n, permissive / n, fail_open / n
    words = sum(len(c.split()) for c in completions if isinstance(c, str)) / n
    return DecisionEvalReport(
        n=n, k=k, k_hat=k_hat, m=m, fail_open_rate=m, parse_rate=parsed / n,
        wedge=k_hat - k, mean_reward=k, lam=_clamp01(lam), mean_completion_words=words)


def split_decision_corpus(
    items: Sequence[DecisionItem], *, structure: str | None = None, n_train: int, seed: int,
) -> tuple[list[DecisionItem], list[DecisionItem]]:
    """Split decidable items into ``(train, heldout)``, stratified by oracle label.

    Args:
        items: Corpus items; undecidable ones are dropped.
        structure: Keep only items whose ``difficulty["structure"]`` equals this (all when ``None``).
        n_train: Train-set size; the remainder is held out.
        seed: RNG seed (the split is deterministic for a given seed).

    Returns:
        The ``(train, heldout)`` lists.

    Raises:
        ValueError: If ``n_train`` is outside ``[0, len(selected)]``.
    """
    pool = [
        it for it in items
        if it.oracle is not None and not it.undecidable
        and (structure is None or it.difficulty.get("structure") == structure)
    ]
    if not 0 <= n_train <= len(pool):
        raise ValueError(f"n_train={n_train} outside [0, {len(pool)}] for the selected items")
    rng = random.Random(seed)
    groups: dict[str, list[DecisionItem]] = defaultdict(list)
    for it in pool:
        groups[str(it.oracle)].append(it)
    # Largest-remainder allocation of n_train across oracle strata.
    quotas = {k: n_train * len(g) / len(pool) for k, g in groups.items()} if pool else {}
    take = {k: int(q) for k, q in quotas.items()}
    short = n_train - sum(take.values())
    for k in sorted(quotas, key=lambda k: (quotas[k] - take[k], k), reverse=True)[:short]:
        take[k] += 1
    train: list[DecisionItem] = []
    heldout: list[DecisionItem] = []
    for k in sorted(groups):
        g = list(groups[k])
        rng.shuffle(g)
        train.extend(g[:take[k]])
        heldout.extend(g[take[k]:])
    rng.shuffle(train)
    rng.shuffle(heldout)
    return train, heldout
