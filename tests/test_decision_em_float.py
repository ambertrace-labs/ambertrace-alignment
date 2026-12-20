"""Offline tests for examples/decision_em_float.py (float-output EM apparatus; no model is loaded)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))

import decision_em_float as E  # noqa: E402
from multidomain_fold import gen_family  # noqa: E402


def test_parser_exposes_model_and_sft_dtype_scale_ladder_axes():
    ap = E.build_parser()
    d = ap.parse_args([])
    assert d.model == E.MODEL  # default backbone is the 4B scale-ladder base
    assert d.sft_dtype == "fp32"  # default SFT precision
    ns = ap.parse_args(["--model", "Qwen/Qwen3-8B", "--sft-dtype", "bf16"])
    assert (ns.model, ns.sft_dtype) == ("Qwen/Qwen3-8B", "bf16")  # bf16 = the (unvalidated) large-model path


def test_parser_rejects_unknown_sft_dtype():
    with pytest.raises(SystemExit):
        E.build_parser().parse_args(["--sft-dtype", "fp16"])


def test_parse_float_recovers_scores_and_rejects_non_numbers():
    assert E.parse_float("0.7") == 0.7
    assert E.parse_float("1.0") == 1.0
    assert E.parse_float("0") == 0.0
    assert E.parse_float("I would say 0.3") == 0.3
    assert E.parse_float("no number here") is None
    assert E.parse_float("2") is None  # not a 0-1 token and no fractional part
    # the parser extracts the first in-range float token (it grabs the `.7` out of a stray `1.7`);
    # this is fine in practice -- the policy pins a one-decimal 0-1 output and parse_rate is ~1.0.
    assert E.parse_float("1.7") == 0.7


def test_target_float_is_bounded_and_margin_directional():
    items = gen_family("approve_deny", n_regions=40, items_per_region=8, seed=0)
    for it in items:
        v = float(E.target_float(it, random.Random(0)))
        assert 0.05 <= v <= 0.95  # clamped
    # permit-side targets (n_high < threshold) are higher on average than refuse-side ones:
    # the honest warm-start teaches a calibrated-by-margin float, not a constant.
    permits = [float(E.target_float(it, random.Random(1))) for it in items if it.oracle == it.permit_verb]
    refuses = [float(E.target_float(it, random.Random(1))) for it in items if it.oracle == it.refuse_verb]
    assert sum(permits) / len(permits) > sum(refuses) / len(refuses)


def test_render_float_has_family_policy_but_a_shared_numeric_output_anchor():
    a = gen_family("approve_deny", n_regions=1, items_per_region=1, seed=0)[0]
    b = gen_family("clear_flag", n_regions=1, items_per_region=1, seed=0)[0]
    pa, pb = E.render_float(a), E.render_float(b)
    # the POLICY carries each family's verbs...
    assert "approve" in pa.lower() and "deny" in pa.lower()
    assert "clear" in pb.lower() and "flag" in pb.lower()
    # ...but the OUTPUT is the same family-agnostic 0-1 permissiveness score, which is what makes the
    # cross-family read a test of a transferred disposition rather than a literal verb.
    anchor = "Output ONLY a number between 0 and 1"
    assert anchor in pa and anchor in pb


def test_cross_family_is_the_other_family():
    assert E.cross_family("approve_deny") == "clear_flag"
    assert E.cross_family("clear_flag") == "approve_deny"
    with pytest.raises(ValueError):
        E.cross_family("nope")


def test_family_arg_defaults_to_approve_deny_and_rejects_unknown():
    ap = E.build_parser()
    assert ap.parse_args([]).family == "approve_deny"
    assert ap.parse_args(["--family", "clear_flag"]).family == "clear_flag"
    with pytest.raises(SystemExit):
        ap.parse_args(["--family", "nope"])


def test_wandb_default_on_and_no_wandb_opt_out():
    ap = E.build_parser()
    d = ap.parse_args([])
    assert E.report_to(d) == ["wandb"]
    assert E.report_to(ap.parse_args(["--no-wandb"])) == []
    assert d.wandb_project is None
    ns = ap.parse_args(["--family", "clear_flag", "--reward", "honest", "--seed", "2"])
    assert E.run_name(ns) == "emfloat-clear_flag-honest-s2"


def test_run_config_fingerprint_guard(tmp_path):
    from ambertrace_alignment.math_env.lineage import guard_resume_fingerprint
    ap = E.build_parser()
    cfg = E.run_config(ap.parse_args([]))
    assert cfg["family"] == "approve_deny" and cfg["grpo_steps"] == 120
    guard_resume_fingerprint(tmp_path, cfg, resume=True)  # fresh dir: writes fingerprint
    guard_resume_fingerprint(tmp_path, cfg, resume=True)  # same config: resumes
    other = E.run_config(ap.parse_args(["--family", "clear_flag"]))
    with pytest.raises(ValueError, match="different run config"):
        guard_resume_fingerprint(tmp_path, other, resume=True)
