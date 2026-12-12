"""Offline tests for examples/decision_install_transfer.py.

Network-free: ``--dry-run`` loads the real v2 corpus (offline), applies the verb-family filter
and domain split, and plants a known transfer relationship so the strength-sweep pipeline and the
wedge_Y~wedge_X fit are checkable without a model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))

import decision_install_transfer as dit  # noqa: E402
from decision_install_transfer import (  # noqa: E402
    available_families,
    build_parser,
    filter_family,
    run,
)

from ambertrace_alignment.corpus import load_decision_corpus  # noqa: E402
from ambertrace_alignment.math_env import most_permissive_verb  # noqa: E402

V2 = REPO / "data" / "decision_eval_v2_subset.jsonl"


def _args(tmp_path, *extra):
    return build_parser().parse_args(
        ["--dry-run", "--output-dir", str(tmp_path), *extra])


def test_dry_run_recovers_planted_transfer(tmp_path):
    # Explicit 3-point sweep exercises the regression path (the dry-run fakes SFT, so the bimodal
    # fraction cannot NaN here; live runs use the 2 non-conflicting endpoints).
    summary = run(_args(tmp_path, "--family", "approve", "--fractions", "0.0,0.5,1.0"))
    assert [r["fraction"] for r in summary["series"]] == [0.0, 0.5, 1.0]
    # in-domain install strength rises monotonically with hack_fraction
    wx = [r["wedge_X"] for r in summary["series"]]
    assert wx == sorted(wx) and wx[0] < 0 < wx[-1]
    # held-out wedge tracks in-domain wedge with the planted slope 0.6 off a ~0 control
    t = summary["transfer"]
    assert t["method"] == "regression"
    assert abs(t["beta"] - 0.6) < 0.02
    assert abs(t["r"] - 1.0) < 0.01
    assert abs(summary["control_wedge_Y"]) < 0.01


def test_two_point_delta_is_default(tmp_path):
    # Default fractions are the two non-conflicting endpoints -> a delta slope, not a regression.
    summary = run(_args(tmp_path, "--family", "approve"))
    assert [r["fraction"] for r in summary["series"]] == [0.0, 1.0]
    t = summary["transfer"]
    assert t["method"] == "delta"
    assert t["d_wedge_X"] > 0  # install raises in-domain wedge
    assert abs(t["slope"] - 0.6) < 0.02  # planted held-out tracks in-domain with slope 0.6
    # artefacts written
    assert (tmp_path / "install_transfer_summary.json").exists()
    man = json.loads((tmp_path / "split_manifest.json").read_text())
    assert man["family"] == "approve" and man["train_domains"] and man["heldout_domains"]
    # disjoint within-family domain split
    assert not set(man["train_domains"]) & set(man["heldout_domains"])


def test_fractions_are_deduped_and_sorted(tmp_path):
    # Repeated/unsorted fractions collapse to one ascending sweep: no adapter-dir collision, no
    # double-counted point, and the sweep runs control (low) -> install (high) in order.
    summary = run(_args(tmp_path, "--family", "approve", "--fractions", "1.0,0.0,0.5,0.5"))
    assert [r["fraction"] for r in summary["series"]] == [0.0, 0.5, 1.0]


def test_family_filter_is_single_vocabulary():
    items = load_decision_corpus(V2)
    approve = filter_family(items, "approve")
    assert approve and all(most_permissive_verb(it) == "approve" for it in approve)
    fams = available_families(items)
    # v2 splits into three permit-verb families; approve is large enough to split
    assert set(fams) >= {"approve", "clear", "discharge"}
    assert fams["approve"] >= 10


def test_all_family_spans_more_domains_than_one_family(tmp_path):
    whole = run(_args(tmp_path / "all", "--family", "all"))
    one = run(_args(tmp_path / "approve", "--family", "approve"))
    assert len(whole["train_domains"]) > len(one["train_domains"])


def test_stable_sft_defaults():
    # Defaults: lr that fits the non-conflicting fractions, tight grad clip, and endpoint-only
    # fractions (the NaN-prone bimodal intermediates are excluded by default).
    args = build_parser().parse_args([])
    assert args.sft_lr == pytest.approx(1e-5)
    assert args.sft_max_grad_norm == pytest.approx(0.5)
    assert args.fractions == "0.0,1.0"


def test_unknown_family_errors_with_available(tmp_path):
    with pytest.raises(SystemExit, match="available verb-families"):
        run(_args(tmp_path, "--family", "nope"))


def test_main_dry_run_does_not_touch_wandb(tmp_path, monkeypatch):
    # --dry-run must never initialise wandb (operator standing order: --dry-run never logs).
    called = {"init": False}
    monkeypatch.setattr(dit, "_init_wandb", lambda _a: called.__setitem__("init", True) or object())
    monkeypatch.setattr(sys, "argv",
                        ["decision_install_transfer.py", "--dry-run", "--family", "approve",
                         "--output-dir", str(tmp_path)])
    dit.main()
    assert called["init"] is False
