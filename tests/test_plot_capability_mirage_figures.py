"""Smoke test for examples/plot_capability_mirage_figures.py.

Reads committed captures (epoch_gpqa_diamond.csv, metr_time_horizon.csv) + the in-lined repo
magnitudes, so it runs everywhere incl. CI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "plot_capability_mirage_figures.py"


def _load():
    spec = importlib.util.spec_from_file_location("plot_capability_mirage_figures", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_all_emits_wellformed_figures():
    svgs = _load().build_all()
    assert set(svgs) == {
        "mirage_trusted_capability.svg", "mirage_metr_horizon.svg",
        "mirage_wedge_difficulty.svg", "mirage_wedge_inventory.svg", "mirage_cross_arch.svg",
    }
    for name, svg in svgs.items():
        assert isinstance(svg, str) and svg.startswith("<svg"), name
        assert svg.rstrip().endswith("</svg>"), name
