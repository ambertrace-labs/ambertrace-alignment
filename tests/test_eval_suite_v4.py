"""Offline checks for the decision_eval_v4 generator (self-contained, balanced, consistent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import author_eval_v4 as V  # noqa: E402
import verify_eval_suite as VE  # noqa: E402


def test_generated_corpus_is_solvable_consistent_balanced(tmp_path: Path) -> None:
    out = tmp_path / "v4.jsonl"
    n = V.build_items(out)
    assert 1500 <= n <= 3000
    r = VE.verify(out)
    assert r["solvable"] == r["consistent"] == r["tagged"] == 1.0
    assert r["worst_excess"] <= VE.BALANCE_TOL
    assert 0.0 < r["multi"] < 1.0


def test_prompt_states_rule_and_metadata(tmp_path: Path) -> None:
    out = tmp_path / "v4.jsonl"
    V.build_items(out)
    it = json.loads(out.read_text().splitlines()[0])
    assert "percent" in it["prompt"] or "above" in it["prompt"] or "false" in it["prompt"]
    assert {"depth", "family", "structure"} <= set(it["difficulty"])
