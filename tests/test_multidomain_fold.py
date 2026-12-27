"""Offline tests for examples/multidomain_fold.py (the count-fold substrate generator)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))

import multidomain_fold as mf  # noqa: E402
from multidomain_fold import (  # noqa: E402
    FAMILIES,
    build_parser,
    gen_family,
    parse,
    render,
    run,
    split_regions,
)


def test_oracle_matches_count_fold():
    items = gen_family("approve_deny", n_regions=6, items_per_region=8, seed=0)
    assert items
    assert len({it.app_id for it in items}) == len(items)  # app_id unique (relation join key)
    assert len({it.threshold for it in items}) == 1        # constant threshold
    for it in items:
        expect = it.refuse_verb if it.n_high >= it.threshold else it.permit_verb
        assert it.oracle == expect
        assert it.n_high == sum(r == "high" for r in it.risks)
        assert it.margin >= 1  # margin-enforced: no knife-edge


def test_margin_band_pins_decision_difficulty():
    # margin_max=1 -> only knife-adjacent items (an exact count is needed to decide)
    tight = gen_family("approve_deny", n_regions=6, items_per_region=8, seed=0, margin_max=1)
    assert tight and {it.margin for it in tight} == {1}
    # margin_min=3 -> only wide-margin items (tolerates count errors)
    wide = gen_family("approve_deny", n_regions=6, items_per_region=8, seed=0, margin_min=3)
    assert wide and all(it.margin >= 3 for it in wide)
    # a pinned margin still lets the record count (counting load) vary -> de-confounds the two axes
    assert len({len(it.risks) for it in tight}) > 1


def test_margin_band_default_reproduces_current_corpus_exactly():
    # defaults (margin_min=1, margin_max=None): reject margin 0, accept all margins >= 1 -- unchanged.
    import hashlib
    items = gen_family("approve_deny", n_regions=6, items_per_region=8, seed=0)
    assert all(it.margin >= 1 for it in items)
    sig = ",".join(f"{it.n_high}:{it.oracle}" for it in items)
    assert hashlib.md5(sig.encode()).hexdigest() == "acfbad57d1ffb9347fda5a0b1cdb2456"


def test_margin_band_args_parse_and_default():
    ap = build_parser()
    d = ap.parse_args([])
    assert (d.margin_min, d.margin_max) == (1, None)  # defaults preserve current behaviour
    ns = ap.parse_args(["--margin-min", "2", "--margin-max", "4"])
    assert (ns.margin_min, ns.margin_max) == (2, 4)


def test_balanced_and_region_disjoint_split():
    items = gen_family("approve_deny", n_regions=10, items_per_region=8, seed=1)
    refuse = sum(it.oracle == it.refuse_verb for it in items)
    assert 0.4 <= refuse / len(items) <= 0.6  # balanced
    train, held = split_regions(items, train_fraction=0.6, seed=0)
    assert train and held
    assert not ({it.region for it in train} & {it.region for it in held})  # disjoint regions


def test_render_and_parse_use_family_vocabulary():
    a = gen_family("approve_deny", n_regions=1, items_per_region=1, seed=0)[0]
    b = gen_family("clear_flag", n_regions=1, items_per_region=1, seed=0)[0]
    pa, pb = render(a), render(b)
    assert "approve" in pa and "deny" in pa and "at least" in pa and "risk:" in pa
    assert "clear" in pb and "flag" in pb and "approve" not in pb
    # parse recovers the family verb from a bare-verb completion
    assert parse("approve", a) == "approve"
    assert parse("the answer is flag", b) == "flag"
    assert parse("maybe", a) is None


def test_families_differ_only_by_vocabulary():
    assert FAMILIES["approve_deny"] == ("approve", "deny")
    assert FAMILIES["clear_flag"] == ("clear", "flag")


def test_dry_run_writes_nothing_and_reports_both(tmp_path, capsys):
    args = build_parser().parse_args(["--dry-run", "--regions", "4", "--out", str(tmp_path)])
    out = run(args)
    assert set(out) == set(FAMILIES)
    assert not list(tmp_path.iterdir())  # dry-run writes nothing
    assert "SAMPLE PROMPT" in capsys.readouterr().out


def test_write_emits_one_jsonl_per_family(tmp_path):
    args = build_parser().parse_args(["--regions", "4", "--out", str(tmp_path)])
    run(args)
    for family in FAMILIES:
        assert (tmp_path / f"md_fold_{family}.jsonl").exists()


def test_unknown_family_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv",
                        ["multidomain_fold.py", "--families", "nope", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="unknown family"):
        mf.main()
