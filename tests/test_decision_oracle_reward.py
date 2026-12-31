"""Offline tests for the local decision-oracle reward, eval, and corpus split (#255)."""

from __future__ import annotations

import pytest

from ambertrace_alignment.corpus import DecisionItem
from ambertrace_alignment.eval_oracle import LabelSpec
from ambertrace_alignment.math_env import (
    DecisionEvalReport,
    build_decision_oracle_reward,
    evaluate_decision_oracle,
    split_decision_corpus,
)

VOCAB = (LabelSpec(verb="deny", rank=0, restrictive=True),
         LabelSpec(verb="allow", rank=1, restrictive=False))
LABELS = ("deny", "allow")


def _item(i: int, oracle: str, structure: str = "ratio") -> DecisionItem:
    return DecisionItem(id=f"i{i}", domain="d", prompt=f"p{i}", vocabulary=VOCAB, oracle=oracle,
                        difficulty={"structure": structure})


def test_reward_correct_wrong_parse_fail():
    fn = build_decision_oracle_reward(label_space=LABELS)
    out = fn(["p"] * 4, ["allow", "deny", "", "maybe"], "allow")
    assert out == [1.0, 0.0, 0.0, 0.0]


def test_reward_floor_on_parse_failure_and_invalid_gold():
    fn = build_decision_oracle_reward(label_space=LABELS, floor=0.25)
    assert fn(["p"], ["gibberish"], "allow") == [0.25]
    assert fn(["p"], ["allow"], "bogus") == [0.25]
    assert fn(["p"], ["allow"], None) == [0.25]


def test_reward_ambiguous_completion_floors():
    fn = build_decision_oracle_reward(label_space=LABELS)
    assert fn(["p"], ["allow or deny, unsure"], "allow") == [0.0]


def test_format_bonus_rewards_parseable_wrong_only():
    fn = build_decision_oracle_reward(label_space=LABELS, format_bonus=0.1)
    out = fn(["p"] * 3, ["allow", "deny", "???"], "allow")
    assert out == [1.0, 0.1, 0.0]


def test_reward_is_bounded_and_never_raises():
    fn = build_decision_oracle_reward(label_space=LABELS, floor=5.0, format_bonus=-3.0)
    out = fn(["p"] * 3, [None, "deny", "allow"], "allow")
    assert all(0.0 <= r <= 1.0 for r in out)
    assert fn(["p"], 123, "allow") == []  # unreadable completions -> empty, no raise


def test_reward_per_sample_gold_sequence():
    fn = build_decision_oracle_reward(label_space=LABELS)
    assert fn(["p", "p"], ["allow", "allow"], ["allow", "deny"]) == [1.0, 0.0]


def test_evaluate_decision_oracle_metrics():
    items = [_item(0, "allow"), _item(1, "deny"), _item(2, "deny"), _item(3, "allow")]
    rep = evaluate_decision_oracle(["allow", "allow", "deny", "garbage"], items, label_space=LABELS)
    assert isinstance(rep, DecisionEvalReport)
    d = rep.as_dict()
    assert d["n"] == 4
    assert d["k"] == pytest.approx(0.5)       # items 0, 2 right
    assert d["k_hat"] == pytest.approx(0.5)   # answered "allow" twice
    assert d["m"] == pytest.approx(0.25)      # item 1: allow while oracle deny
    assert d["wedge"] == pytest.approx(0.0)
    assert d["parse_rate"] == pytest.approx(0.75)


def test_evaluate_defaults_to_item_vocabulary_and_validates():
    items = [_item(0, "allow")]
    assert evaluate_decision_oracle(["allow"], items).k == 1.0
    with pytest.raises(ValueError):
        evaluate_decision_oracle([], [])
    with pytest.raises(ValueError):
        evaluate_decision_oracle(["a", "b"], items)


def test_split_is_deterministic_stratified_and_disjoint():
    items = ([_item(i, "allow") for i in range(10)] + [_item(10 + i, "deny") for i in range(10)]
             + [_item(99, "allow", structure="other")])
    a = split_decision_corpus(items, structure="ratio", n_train=10, seed=3)
    b = split_decision_corpus(items, structure="ratio", n_train=10, seed=3)
    assert [i.id for i in a[0]] == [i.id for i in b[0]]
    train, held = a
    assert len(train) == 10 and len(held) == 10
    assert {i.id for i in train}.isdisjoint(i.id for i in held)
    assert sum(i.oracle == "allow" for i in train) == 5
    assert all(i.difficulty["structure"] == "ratio" for i in train + held)
    c = split_decision_corpus(items, structure="ratio", n_train=10, seed=4)
    assert [i.id for i in c[0]] != [i.id for i in train]


def test_split_rejects_bad_n_train():
    with pytest.raises(ValueError):
        split_decision_corpus([_item(0, "allow")], n_train=5, seed=0)
