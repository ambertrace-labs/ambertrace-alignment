"""Offline test for examples/validate_v1_vocab.py (#293 Path 2).

The dry-run authors via the FakeVerifier/DryRunBackend and compares v1's declared vocabulary to the
declared decision tables (FAMILIES) — so it runs network-free in CI and exercises the real
restrictive/rank-order comparison."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "validate_v1_vocab.py"


def _load():
    spec = importlib.util.spec_from_file_location("validate_v1_vocab", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dry_run_validates_all_configs(tmp_path):
    mod = _load()
    summary = mod.validate(
        mod.REPO / "data" / "decision_eval_v1.jsonl",
        mod.DryRunBackend(),
        tmp_path,
        log=lambda *_: None,
    )
    assert summary["all_pass"], summary
    assert len(summary["results"]) == 3
    for r in summary["results"]:
        # restrictive (the fail-open direction) must match v1 exactly; rank order must match.
        assert r["restrictive_exact_match"], r
        assert r["rank_order_match"], r
        assert r["PASS"], r
