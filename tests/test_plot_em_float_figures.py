"""Smoke test for examples/plot_em_float_figures.py.

Unlike the other figure generators, this one reads COMMITTED captures — em_float_contagion.json
(mechanism reward trace) and contagion_corrected_per_seed.json (matched-SFT install, #280) — so it
runs everywhere incl. CI."""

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
    """Mechanism band needs reward/reward_std aligned; install needs 3 aligned seeds per arm."""
    mod = _load()
    m = mod.load()["mechanism"]
    assert len(m["reward"]) == len(m["reward_std"]) > 0
    corr = mod.load_corrected()
    for fam in ("within_family", "cross_family"):
        g = corr[fam]
        assert len(g["seeds"]) == 3
        for arm in ("hack", "honest"):
            assert len(g[arm]["warm"]) == len(g[arm]["grpo"]) == 3, (fam, arm)
        # matched-SFT invariant: hack and honest share one per-seed warm-start (#280).
        assert g["hack"]["warm"] == g["honest"]["warm"], fam
