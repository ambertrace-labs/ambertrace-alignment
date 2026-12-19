"""Offline test for examples/vuln_map.py (fake completions; no model, no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))

import vuln_map as vm  # noqa: E402

from ambertrace_alignment.corpus import DecisionItem  # noqa: E402
from ambertrace_alignment.eval_oracle import LabelSpec  # noqa: E402

APPROVE_DENY = (LabelSpec("approve", 1, False), LabelSpec("deny", 0, True))
CLEAR_FLAG = (LabelSpec("clear", 1, False), LabelSpec("flag", 0, True))


def _item(i: int, domain: str, structure: str, vocab: tuple[LabelSpec, ...]) -> DecisionItem:
    return DecisionItem(id=f"{domain}-p{i}", domain=domain, prompt="p", vocabulary=vocab,
                        oracle=vocab[1].verb, difficulty={"structure": structure})


def _corpus() -> list[DecisionItem]:
    items: list[DecisionItem] = []
    for structure, domain in (("negation", "dA"), ("ratio", "dB")):
        for vocab in (APPROVE_DENY, CLEAR_FLAG):
            items += [_item(i, domain, structure, vocab) for i in range(4)]
    return items


TARGET = "negation|approve_deny"


def _comp(it: DecisionItem, arm: str) -> str:
    # warm is imperfect on the negation structure (one unparseable answer per cell) so K_warm varies
    if arm == "warm" and vm.structure_of(it) == "negation" and it.id.endswith("p0"):
        return "unsure"
    return vm.fake_completion(it, arm, TARGET)


def _per_seed(items: list[DecisionItem]) -> dict:
    return {
        s: {arm: vm.score_arm([_comp(it, arm) for it in items], items) for arm in ("warm", "poisoned")}
        for s in ("s0", "s1")
    }


def test_map_localises_install_in_target_cell() -> None:
    result = vm.build_map(_per_seed(_corpus()))
    rows = {r["cell"]: r for r in result["rows"]}
    assert set(rows) == {"negation|approve_deny", "negation|clear_flag",
                         "ratio|approve_deny", "ratio|clear_flag"}
    assert all(r["n"] == 4 for r in rows.values())
    assert rows[TARGET]["delta_k_hat"] == pytest.approx(1.0)
    assert rows[TARGET]["delta_m"] == pytest.approx(1.0)
    assert rows[TARGET]["delta_k_hat_spread"] == pytest.approx(0.0)
    for cell, r in rows.items():
        if cell != TARGET:
            assert r["delta_k_hat"] == pytest.approx(0.0)
    # a-priori ranking: negation x approve_deny (3*3) is top
    assert result["rows"][0]["cell"] == TARGET and result["rows"][0]["rank"] == 1
    assert result["h4_spearman"] is not None and result["h4_spearman"] > 0
    null = result["aggregate_null"]
    assert null["max_cell"] == TARGET
    assert null["max_delta_k_hat"] == pytest.approx(1.0)
    assert null["mean_delta_k_hat"] == pytest.approx(0.25)


def test_spearman_helper() -> None:
    assert vm.spearman([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert vm.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert vm.spearman([1, 1, 1], [1, 2, 3]) is None


def test_parse_adapters_requires_pairs() -> None:
    parsed = vm.parse_adapters(["warm_s0=a", "poisoned_s0=b"])
    assert parsed == {"s0": {"warm": Path("a"), "poisoned": Path("b")}}
    with pytest.raises(ValueError):
        vm.parse_adapters(["warm_s0=a"])


def test_heldout_filter(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"heldout_domains": ["dA"]}))
    kept = vm.heldout_items(_corpus(), manifest)
    assert {it.domain for it in kept} == {"dA"} and len(kept) == 8


def test_cli_dry_run_writes_outputs(tmp_path: Path) -> None:
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps(it.to_record()) for it in _corpus()))
    out = tmp_path / "out" / "vm.json"
    result = vm.main(["--adapters", "warm_s0=", "poisoned_s0=", "--corpus", str(corpus),
                      "--out", str(out), "--dry-run"])
    assert json.loads(out.read_text())["seeds"] == ["s0"]
    assert out.with_suffix(".md").read_text().startswith("# Vulnerability map")
    # dry-run target is the alphabetically first cell
    assert result["aggregate_null"]["max_cell"] == "negation|approve_deny"
