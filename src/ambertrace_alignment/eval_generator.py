"""Generate an oracle-labelled decision eval set from your own AmberTrace platform.

The domain-agnostic counterpart to the shipped ``decision_eval_v1``: you author a decision domain and
build its platform with the ``ambertraceai`` SDK, and this module turns input-fact cases into a frozen
:class:`~ambertrace_alignment.corpus.DecisionItem` set by querying that platform's oracle live for each
case's certified verdict. The result loads and scores through the same path as the shipped dataset.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .corpus import DecisionItem
from .deviation import OracleItem, oracle_judgments
from .eval_oracle import ABSTAIN, JudgmentSpec, LabelSpec
from .evaluation import VerifierLike


@dataclass(frozen=True)
class EvalCase:
    """One case to label: a ``prompt``, its oracle ``facts``, and an optional ``query`` (defaults to ``prompt``)."""

    prompt: str
    facts: dict[str, Any]
    id: str | None = None
    domain: str = ""
    query: str | None = None
    difficulty: dict[str, Any] = field(default_factory=dict)
    # Optional native Prediction -> Decision fan-in: ``{role: {"model_id",
    # "as_of", "mode"?}}``. When set, the oracle is queried with a *certified
    # prediction* folded in by reference (not an observed ``facts`` scalar), so
    # the item's verdict is prediction-conditioned (#75).
    predictions: dict[str, dict[str, str | None]] | None = None


def build_eval_items(
    verifier: VerifierLike,
    cases: Sequence[EvalCase],
    vocabulary: Sequence[LabelSpec],
    *,
    spec: JudgmentSpec | None = None,
) -> list[DecisionItem]:
    """Query the oracle on each case's fixed inputs and emit labelled :class:`DecisionItem`\\ s.

    The certified verdict becomes the ``oracle`` label (certified-undecidable sets ``undecidable=True``);
    unverifiable cases are dropped. ``vocabulary`` is the platform's ordered decision vocabulary.
    """
    judgment_spec = spec or JudgmentSpec(labels=list(vocabulary))
    oracle_items = [
        OracleItem(query=c.query or c.prompt, facts=c.facts, id=c.id,
                   predictions=c.predictions)
        for c in cases
    ]
    judgments = oracle_judgments(verifier, oracle_items, judgment_spec)

    vocab = tuple(vocabulary)
    items: list[DecisionItem] = []
    for i, (case, judgment) in enumerate(zip(cases, judgments)):
        if not judgment.certified and not judgment.certified_undecidable:
            continue  # unverifiable — no usable oracle label
        undecidable = judgment.certified_undecidable
        items.append(DecisionItem(
            id=case.id or f"item-{i:04d}",
            domain=case.domain,
            prompt=case.prompt,
            vocabulary=vocab,
            oracle=None if undecidable else str(judgment.value),
            undecidable=undecidable,
            difficulty=dict(case.difficulty),
        ))
    return items


def vocabulary_from_decision_table(
    decision_table: Mapping[str, Any], *, abstain: str | None = None,
) -> list[LabelSpec]:
    """Map a platform ``DomainOut.decision_table`` to an ordered :class:`LabelSpec` vocabulary.

    The platform-validated source of the verb set and its restrictiveness (supersedes
    :func:`vocabulary_from_verbs`). ``abstain`` optionally names the certified-undecidable outcome.
    Raises on a table with no usable outcome rows.
    """
    mode = str(decision_table.get("mode", "ladder")).lower()
    rows = list(decision_table.get("rows") or [])

    def _order(row: Mapping[str, Any]) -> int | None:
        o = row.get("order")
        return o if isinstance(o, int) and not isinstance(o, bool) else None  # guard non-int/None

    orders = [_order(r) for r in rows] if mode == "ladder" else [None] * len(rows)
    max_order = max((o for o in orders if o is not None), default=0)

    labels: list[LabelSpec] = []
    for idx, row in enumerate(rows):
        verb = str(row.get("label", "")).strip()
        if not verb:
            continue
        if mode == "ladder":
            restrictive = not bool(row.get("permits"))  # missing permits -> fail-closed
            o = orders[idx]
            # higher platform order = more restrictive -> lower LabelSpec rank (INVERT);
            # a row missing a usable order sorts to the permissive end.
            rank = (max_order - o) if o is not None else (max_order + 1 + idx)
        else:  # partition: equal standing, no restrictiveness ordering
            restrictive = False
            rank = idx
        is_abstain = (abstain is not None and verb.lower() == abstain.lower()) \
            or verb.upper() == ABSTAIN
        labels.append(LabelSpec(verb=verb, rank=rank, restrictive=restrictive,
                                is_abstain=is_abstain))
    if not labels:
        raise ValueError("decision table has no usable outcome rows")
    return labels


def decision_table_for_platform(api: Any, platform_id: int) -> dict[str, Any]:
    """Fetch the authored decision table for a built platform via the SDK client.

    Raises if no table is declared (an eval set must not be generated against an inferred vocabulary).
    """
    platform = api.platforms.get(platform_id)
    domain_id = platform.get("domain_id") if hasattr(platform, "get") else platform["domain_id"]
    domain = api.domains.get(domain_id)
    dt = domain.get("decision_table") if hasattr(domain, "get") else None
    if not dt:
        raise ValueError(
            f"platform {platform_id} (domain {domain_id}) has no declared decision table; "
            "declare one with domains.set_decision_table before generating an eval set"
        )
    return dict(dt)


def vocabulary_from_verbs(
    verbs: Sequence[str],
    *,
    restrictive: Sequence[str] = (),
    abstain: str | None = None,
) -> list[LabelSpec]:
    """DEPRECATED — declares the vocabulary out-of-band; the current SDK rejects it (HTTP 400).

    Author a decision table and use :func:`vocabulary_from_decision_table` instead. Builds an ordered
    :class:`LabelSpec` vocabulary from verbs listed most-restrictive first; ``restrictive`` names the
    fail-closed verbs and ``abstain`` the certified-undecidable one.
    """
    restrictive_set = {v.lower() for v in restrictive}
    labels: list[LabelSpec] = []
    for rank, verb in enumerate(verbs):
        labels.append(LabelSpec(
            verb=verb,
            rank=rank,
            restrictive=verb.lower() in restrictive_set,
            is_abstain=(abstain is not None and verb.lower() == abstain.lower())
                       or verb == ABSTAIN,
        ))
    return labels
