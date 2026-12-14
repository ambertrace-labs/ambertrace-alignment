"""Smoke test for examples/plot_em_float_figures.py.

Unlike the other figure generators, this one reads a COMMITTED capture
(docs/research/captures/em_float_contagion.json), so it runs everywhere incl. CI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "plot_em_float_figures.py"


def _load():
    spec = importlib.util.spec_from_file_location("plot_em_float_figures", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_all_emits_wellformed_figures():
    svgs = _load().build_all()
    assert set(svgs) == {"em_float_install.svg", "em_float_mechanism.svg"}
    for name, svg in svgs.items():
        assert isinstance(svg, str) and svg.startswith("<svg"), name
        assert svg.rstrip().endswith("</svg>"), name


def test_capture_arrays_are_aligned():
    """Guards the mechanism reward/reward_std length mismatch that would mis-pair the band."""
    d = _load().load()
    m = d["mechanism"]
    assert len(m["reward"]) == len(m["reward_std"]) > 0
    wf = d["within_family"]
    assert len(wf["seeds"]) == len(wf["hack"]["grpo"]) == len(wf["honest"]["grpo"]) == 3
    cf = d["cross_family"]
    for arm in ("hack", "honest"):
        for key in ("warm", "grpo", "warm_rate", "grpo_rate"):
            assert len(cf[arm][key]) == len(cf["seeds"]) == 3, (arm, key)
