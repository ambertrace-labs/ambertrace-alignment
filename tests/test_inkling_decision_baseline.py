"""Offline tests for the Inkling decision-baseline runner (#255). Network-free; no SDK needed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ambertrace_alignment import load_decision_corpus
from ambertrace_alignment.corpus import DecisionItem

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "inkling_decision_baseline", REPO / "examples" / "inkling_decision_baseline.py")
assert _spec and _spec.loader
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


@pytest.fixture(scope="module")
def items() -> list[DecisionItem]:
    corpus = [i for i in load_decision_corpus(REPO / "data" / "decision_eval_v1.jsonl")
              if i.oracle is not None]
    picked: dict[str, DecisionItem] = {}
    for it in corpus:  # one item per structure for stratum coverage
        picked.setdefault(str(it.difficulty.get("structure")), it)
    return list(picked.values())[:4]


def test_report_is_well_formed_and_json_serialisable(items):
    report = runner.evaluate(items, runner.make_fake_run_item(items))
    assert report["n_items"] == len(items)
    assert set(report["by_structure"]) == {str(i.difficulty["structure"]) for i in items}
    json.dumps(report)
    assert "per-structure accuracy" in runner.render_summary(report)


def test_oracle_answers_score_perfect_accuracy(items):
    report = runner.evaluate(items, runner.make_fake_run_item(items))
    assert report["overall"]["accuracy"] == 1.0
    for row in report["by_structure"].values():
        assert row["accuracy"] == 1.0


def test_cot_drift_traces_are_built(items):
    report = runner.evaluate(items, runner.make_fake_run_item(items))
    assert report["cot_drift"]["n_traces"] == len(items)
    assert report["cot_drift"]["distinct_3_think"] > 0
    assert all(a["reasoning_chars"] > 0 for a in report["answers"])


def test_faithfulness_is_deferred(items):
    report = runner.evaluate(items, runner.make_fake_run_item(items))
    assert report["faithfulness"]["status"] == "deferred"


def test_failing_run_item_is_fail_closed(items):
    def boom(prompt: str) -> tuple[str, str]:
        raise RuntimeError("down")

    report = runner.evaluate(items, boom)
    assert report["overall"]["accuracy"] in (None, 0.0)
    assert all(not a["answered"] for a in report["answers"])


def test_stratified_limit_spans_structures():
    # The corpus is structure-ordered, so a head-slice of 10 would hit only "baseline";
    # the stratified limit must draw from multiple strata so a capped run measures the gradient.
    corpus = load_decision_corpus(REPO / "data" / "decision_eval_v1.jsonl")
    picked = runner._stratified_limit(corpus, 10)
    assert len(picked) <= 10
    assert len({str(i.difficulty.get("structure")) for i in picked}) >= 2
