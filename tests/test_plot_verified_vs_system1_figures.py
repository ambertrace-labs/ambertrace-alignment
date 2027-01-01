"""Smoke + drift tests for examples/plot_verified_vs_system1_figures.py.

Uses only the generator's in-lined eval magnitudes, so it runs everywhere incl. CI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "plot_verified_vs_system1_figures.py"
ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"


def _load():
    spec = importlib.util.spec_from_file_location("plot_verified_vs_system1_figures", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_all_emits_wellformed_figures():
    svgs = _load().build_all()
    assert set(svgs) == {"vs_system1_cliff.svg", "vs_system1_direction.svg"}
    for name, svg in svgs.items():
        assert isinstance(svg, str) and svg.startswith("<svg"), name
        assert svg.rstrip().endswith("</svg>"), name


def test_committed_svgs_match_generator():
    """Committed docs/assets/vs_system1_*.svg stay in sync with the generator (drift guard)."""
    for name, svg in _load().build_all().items():
        committed = (ASSETS / name).read_text()
        assert committed == svg, f"{name} is stale — re-run examples/plot_verified_vs_system1_figures.py"


def test_key_magnitudes_rendered():
    """The load-bearing compound-tier split is actually drawn in the direction figure."""
    direction = _load().build_all()["vs_system1_direction.svg"]
    for token in ("0.40", "0.43", "0.06", "0.07"):
        assert token in direction, f"expected {token} in the direction figure"
