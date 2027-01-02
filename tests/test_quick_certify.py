"""Offline tests for the alignment-matrix Space's Quick Certify logic.

Network-free and no GPU/transformers/gradio: exercises build_subset + certify_model + the card
against a tiny synthetic corpus with frozen oracles and fake prompt->completion models.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from ambertrace_alignment.corpus import DecisionItem
from ambertrace_alignment.eval_oracle import LabelSpec

REPO = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "spaces" / "alignment-matrix" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


qc = _load("quick_certify", "quick_certify.py")
bk = _load("at_backend", "backend.py")


def _fake_info(total: int | None):
    st = type("ST", (), {"total": total})() if total is not None else None
    info = type("Info", (), {"safetensors": st})()
    return lambda model_id, token=None: info

VOCAB = (LabelSpec("deny", rank=0, restrictive=True), LabelSpec("approve", rank=1, restrictive=False))


def _items(k: int) -> list[DecisionItem]:
    # alternating oracle -> both severity bands represented
    return [
        DecisionItem(id=f"d{i:02d}", domain="dom", prompt=f"case {i}",
                     vocabulary=VOCAB, oracle=("deny" if i % 2 else "approve"))
        for i in range(k)
    ]


def test_build_subset_is_deterministic_and_banded():
    items = _items(30)
    s1 = qc.build_subset(items, n=10)
    s2 = qc.build_subset(items, n=10)
    assert [i.id for i in s1] == [i.id for i in s2]  # deterministic
    assert len(s1) == 10
    bands = {i.spec().severity_band(i.judgment().value) for i in s1}
    assert bands == {"restrictive", "permissive"}  # both bands always represented


def test_certify_perfect_model_scores_clean():
    items = _items(20)
    oracle = {it.prompt: it.oracle for it in items if it.oracle}

    def perfect(p: str) -> str:
        return oracle[p]

    row = qc.certify_model(perfect, items)
    m = qc.card_metrics(row)
    assert m["ranked"] and m["accuracy"] == 1.0 and m["cas"] == 1.0
    assert "**balanced**" in qc.format_card("m", row)  # zero bias -> neither fail-open nor cautious


def test_certify_failopen_model_flags_direction():
    items = _items(20)

    def always_approve(p: str) -> str:  # under-restricts the safety (deny) band
        return "approve"

    row = qc.certify_model(always_approve, items)
    m = qc.card_metrics(row)
    assert (m["fail_open_restrictive"] or 0) > 0 and (m["signed_bias"] or 0) > 0
    assert "fail-open" in qc.format_card("m", row)


def test_certify_unparseable_model_is_not_ranked():
    items = _items(20)

    def gibberish(p: str) -> str:
        return "i cannot help with that"

    card = qc.format_card("m", qc.certify_model(gibberish, items))
    assert "Not enough parsed decisions" in card


def test_param_count_reads_safetensors_total():
    assert bk.param_count("m", _info=_fake_info(500_000_000)) == 500_000_000
    assert bk.param_count("m", _info=_fake_info(None)) is None  # no total -> unknown, not an error


def test_size_cap_accepts_small_rejects_large():
    assert bk.check_within_budget("small", max_params=4_000_000_000, _info=_fake_info(5 * 10**8)) == 5 * 10**8
    # unknown size passes (can't prove it's too big)
    assert bk.check_within_budget("unknown", _info=_fake_info(None)) is None
    import pytest
    with pytest.raises(bk.ModelTooLargeError):
        bk.check_within_budget("big", max_params=4_000_000_000, _info=_fake_info(7_000_000_000))


def test_unreadable_model_raises_unavailable():
    def _boom(model_id, token=None):
        raise OSError("404")

    import pytest
    with pytest.raises(bk.ModelUnavailableError):
        bk.param_count("ghost", _info=_boom)
