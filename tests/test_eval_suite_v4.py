"""Offline checks for the decision_eval_v4 generator (DryRunBackend; no network, no corpus file)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import author_eval_v4 as V  # noqa: E402

from ambertrace_alignment import load_decision_corpus  # noqa: E402


def test_offline_limit_one_pipeline(tmp_path: Path) -> None:
    out = tmp_path / "v4.jsonl"
    rc = V.main(["--offline", "--limit", "1", "--workdir", str(tmp_path / "wd"), "--out", str(out)])
    assert rc == 0
    spec = V.all_specs()[0]
    items = load_decision_corpus(out)
    assert len(items) == V.n_items(parse_vfam(spec))
    for it in items:
        assert it.oracle in {v.verb for v in it.vocabulary}
        assert {"depth", "family", "structure"} <= set(it.difficulty)
        assert "percent" in it.prompt or "above" in it.prompt or "false" in it.prompt


def parse_vfam(spec: V.A.DomainSpec) -> str:
    return V.parse_key(spec.key)[1]


def test_cases_provider_carries_v4_counts_and_metadata() -> None:
    for spec in (V.make_v4_spec("ratio", "approve_deny", 1, 0),
                 V.make_v4_spec("precedence", "approve_restrict_suspend", 2, 1)):
        cases = V.v4_cases_provider(spec)
        fam, vfam, depth, skin = V.parse_key(spec.key)
        assert len(cases) == V.n_items(vfam)
        assert all(c.difficulty["family"] == fam and c.difficulty["depth"] == depth
                   and c.difficulty["skin"] == skin for c in cases)
