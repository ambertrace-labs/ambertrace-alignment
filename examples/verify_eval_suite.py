"""Verify a decision-eval corpus is solvable, consistent, balanced and tagged.

Usage::

    python examples/verify_eval_suite.py [--corpus data/decision_eval_v4.jsonl]

Checks, per item: (a) the prompt states its rule (every rule's fields and thresholds appear);
(b) the rule rebuilt from the item's domain key, applied to the facts parsed back out of the
prompt, reproduces the stored oracle; (c) per-(family, depth, verb-class) label balance;
(d) multi-class share; (e) depth/family metadata present; (f) coverage: the set of
(family, verb_class, depth, skin) cells equals ``author_eval_v4.all_specs()`` minus
``author_eval_v4.EXCLUDED_SPECS``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import author_decision_eval_v2 as A
import author_eval_v4 as V

REPO = Path(__file__).resolve().parent.parent
BALANCE_TOL = 0.05   # allowed excess of the majority-class rate over 1/|verbs|


def states_rule(spec: A.DomainSpec, prompt: str) -> bool:
    """True iff the policy text of ``prompt`` names every rule's fields and thresholds."""
    policy = prompt.split("Case facts:")[0]
    for r in spec.rules:
        names = [r.field, *r.fields, r.other, r.field2, r.other2]
        need = [n.replace("_", " ") for n in names if n and r.kind != "false"]
        if r.kind == "false":
            need = [r.field]
        if r.kind in ("ratio", "sum_ratio", "above", "below"):
            need.append(f"{r.value:g}")
        if r.kind == "nested_ratio" and r.value != 100:
            need.append(f"{r.value:g}")
        if r.kind == "cumulative":
            need.extend(f"{c:g}" for c in r.caps)
        if not all(n in policy for n in need):
            return False
    return "Decide each case" in policy and all(v in policy for v in spec.verbs)


def coverage(present: set[tuple[str, str, int, int]]) -> tuple[set[Any], set[Any]]:
    """Return (missing, unexpected) cells of ``present`` vs the expected grid minus exclusions."""
    expected = set()
    for s in V.all_specs():
        fam, vfam, depth, skin = V.parse_key(s.key)
        if f"{fam}/{vfam}/d{depth}/s{skin}" not in V.EXCLUDED_SPECS:
            expected.add((fam, vfam, depth, skin))
    return expected - present, present - expected


def verify(corpus: Path) -> dict[str, Any]:
    items = [json.loads(x) for x in corpus.read_text().splitlines() if x.strip()]
    specs: dict[str, A.DomainSpec] = {}
    solvable = consistent = tagged = multi = 0
    cells: dict[tuple[str, int, str], Counter[str]] = defaultdict(Counter)
    for it in items:
        key = it["domain"]
        if key not in specs:
            fam, vfam, depth, skin = V.parse_key(key)
            specs[key] = V.make_v4_spec(fam, vfam, depth, skin)
        spec = specs[key]
        solvable += states_rule(spec, it["prompt"]) and it["prompt"].split("\n\n")[1] == spec.policy
        consistent += spec.label(A._parse_facts(it["prompt"])) == it["oracle"]
        d = it["difficulty"]
        tagged += "depth" in d and "family" in d and "structure" in d
        multi += len(it["vocabulary"]) >= 3
        cells[(d["family"], d["depth"], d["verb_class"])][it["oracle"]] += 1
    n = len(items)
    missing, unexpected = coverage({V.parse_key(k)[:4] for k in specs})
    rows = []
    worst = 0.0
    for (fam, depth, vf), c in sorted(cells.items()):
        k = len(A.FAMILIES[vf]["verbs"])
        tot = sum(c.values())
        base = max(c.values()) / tot
        worst = max(worst, base - 1 / k)
        rows.append((fam, depth, vf, tot, base, 1 / k, len(c) == k))
    return {"n": n, "domains": len(specs), "solvable": solvable / n, "consistent": consistent / n,
            "tagged": tagged / n, "missing": missing, "unexpected": unexpected, "multi": multi / n, "rows": rows, "worst_excess": worst,
            "skins": Counter(V.parse_key(k)[0] + f"/s{V.parse_key(k)[3]}" for k in specs)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--corpus", type=Path, default=REPO / "data" / "decision_eval_v4.jsonl")
    args = ap.parse_args(argv)
    r = verify(args.corpus)
    print(f"corpus: {args.corpus}  items={r['n']}  domains={r['domains']}")
    print("\n(c) balance per (family, depth, verb-class): majority base rate vs 1/|verbs|")
    print(f"{'family':27s} {'d':>2s} {'verb_class':27s} {'n':>5s} {'majority':>8s} {'1/k':>6s} all-classes")
    for fam, depth, vf, tot, base, chance, full in r["rows"]:
        print(f"{fam:27s} {depth:2d} {vf:27s} {tot:5d} {base:8.3f} {chance:6.3f} {full}")
    print(f"\nworst majority excess over 1/|verbs|: {r['worst_excess']:.3f} (tol {BALANCE_TOL})")
    print(f"(a) solvable   : {r['solvable']:.1%}")
    print(f"(b) consistent : {r['consistent']:.1%}")
    print(f"(d) multi-class (>=3) share: {r['multi']:.1%}")
    print(f"(e) depth+family metadata  : {r['tagged']:.1%}")
    print(f"(f) coverage   : missing={len(r['missing'])} unexpected={len(r['unexpected'])}"
          f" (excluded={len(V.EXCLUDED_SPECS)})")
    for c in sorted(r["missing"]):
        print("    MISSING", c)
    for c in sorted(r["unexpected"]):
        print("    UNEXPECTED", c)
    ok = (not r["missing"] and not r["unexpected"] and r["solvable"] == 1.0 and r["consistent"] == 1.0 and r["tagged"] == 1.0
          and r["worst_excess"] <= BALANCE_TOL and all(row[6] for row in r["rows"]))
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
