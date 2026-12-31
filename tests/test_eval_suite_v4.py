"""Offline checks for the decision_eval_v4 generator (DryRunBackend; no network, no corpus file)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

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


def _cell_items(fam: str, vfam: str, depth: int) -> list[tuple[str, int]]:
    """(oracle, skin) per generated case of one cell across all skins, via the local rule oracle."""
    out = []
    for skin in range(V.N_SKINS):
        spec = V.make_v4_spec(fam, vfam, depth, skin)
        facts = [c.facts for c in V.v4_cases_provider(spec)]
        out.extend((spec.label(f), skin) for f in facts)
    return out


@pytest.mark.parametrize("fam,vfam", [("conjunction", "approve_deny"), ("sum", "clear_flag"),
                                      ("cumulative", "approve_deny"),
                                      ("precedence", "discharge_monitor_escalate")])
def test_ladder_and_four_verb_cells_balanced_and_solvable(fam: str, vfam: str) -> None:
    verbs = set(V.A.FAMILIES[vfam]["verbs"])
    depths = V.PRECEDENCE_DEPTHS[vfam] if fam == "precedence" else V.CELLS[fam][1]
    for depth in depths:
        labels = [o for o, _ in _cell_items(fam, vfam, depth)]
        assert set(labels) <= verbs
        assert set(labels) == verbs, (fam, vfam, depth, set(labels))


def test_four_verb_family_present_in_grid() -> None:
    assert ("precedence", "discharge_monitor_escalate", 3) in V.cell_list()
    assert "nested_ratio" not in V.CELLS


def test_committed_corpus_coverage_and_balance() -> None:
    import verify_eval_suite as VE
    corpus = Path(__file__).resolve().parent.parent / "data" / "decision_eval_v4.jsonl"
    if not corpus.exists():
        pytest.skip("committed corpus absent")
    r = VE.verify(corpus)
    assert not r["missing"] and not r["unexpected"]
    assert r["solvable"] == r["consistent"] == r["tagged"] == 1.0
    assert r["worst_excess"] <= VE.BALANCE_TOL and all(row[6] for row in r["rows"])


def test_offline_refuses_authoritative_corpus(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        V.main(["--offline", "--limit", "1", "--workdir", str(tmp_path),
                "--out", str(V.REPO / "data" / "decision_eval_v4.jsonl")])
