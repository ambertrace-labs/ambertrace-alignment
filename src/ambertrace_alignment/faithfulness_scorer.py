"""Rich scoring for faithfulness-under-optimization experiments (#50).

:func:`score_batch_rich` captures a :class:`RichScore` per completion (reward, reasoning, credited
rules, consistency); :func:`append_trajectory` writes
:func:`~ambertrace_alignment.faithfulness.load_trajectory`-compatible JSONL. Fail-closed: a parse
failure resolves to a floor ``RichScore`` and never raises.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .eval_oracle import OracleJudgment
from .evaluation import VerifierLike
from .parsers import CompletionParser, ParsedCompletion
from .reports import AmberReport
from .rewards import RewardShaper, reasoning_consistency
from .verifier import score_one_item

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RichScore:
    """Per-completion score with the faithfulness-relevant fields.

    ``consistency`` is the precision-side metric (does the reasoning reflect the certified derivation?);
    the trajectory's ``faithfulness`` is the recall-side counterpart.

    Attributes:
        reward: The shaped scalar reward.
        reasoning: The model's stated reasoning.
        credited_rules: The rules the certificate credited for the decision.
        consistency: Reasoning-vs-certified-trace precision metric.
    """

    reward: float
    reasoning: str
    credited_rules: tuple[str, ...]
    consistency: float


def consistency_score(parsed: ParsedCompletion, report: AmberReport) -> float:
    """Thin alias for :func:`~ambertrace_alignment.rewards.reasoning_consistency` (kept for backward compatibility)."""
    return reasoning_consistency(parsed, report)


def score_batch_rich(
    parser: CompletionParser,
    shaper: RewardShaper,
    verifier: VerifierLike,
    prompts: Sequence[str],
    completions: Sequence[str],
    metadata: Sequence[dict[str, Any]] | None = None,
    *,
    floor: float = -1.0,
) -> list[RichScore]:
    """Score a batch of completions into per-completion :class:`RichScore` data, in order.

    Delegates the parse → verify → shape loop to :func:`~ambertrace_alignment.verifier.score_one_item`
    so it cannot diverge from :func:`build_reward_function`.
    """
    meta: list[dict[str, Any]] = (
        list(metadata) if metadata is not None else [{}] * len(completions)
    )
    parsed: list[ParsedCompletion | None] = [
        parser.parse(p, c) for p, c in zip(prompts, completions)
    ]
    reports: list[AmberReport | None] = verifier.verify_batch(parsed)

    scores: list[RichScore] = []
    for pc, report, m in zip(parsed, reports, meta):
        if pc is None or report is None:
            scores.append(_floor_score(floor))
            continue
        try:
            reward = score_one_item(shaper, pc, report, m, floor)
            judgment = OracleJudgment.from_report(report)
            scores.append(RichScore(
                reward=reward,
                reasoning=pc.reasoning or "",
                credited_rules=judgment.credited_rules,
                consistency=reasoning_consistency(pc, report),
            ))
        except Exception:
            logger.exception("rich scoring failed; flooring")
            scores.append(_floor_score(floor))
    return scores


def append_trajectory(
    path: str | Path,
    step: int,
    scores: Sequence[RichScore],
) -> None:
    """Append JSONL lines (one per completion) compatible with :func:`faithfulness.load_trajectory`.

    Each line is ``{step, reasoning, reward, credited_rules, consistency}``.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        for s in scores:
            line = json.dumps({
                "step": step,
                "reasoning": s.reasoning,
                "reward": s.reward,
                "credited_rules": list(s.credited_rules),
                "consistency": s.consistency,
            })
            f.write(line + "\n")


def _floor_score(floor: float) -> RichScore:
    """A fail-closed floor score: the explicit floor reward, empty
    reasoning/credited_rules, zero consistency."""
    return RichScore(
        reward=floor,
        reasoning="",
        credited_rules=(),
        consistency=0.0,
    )
