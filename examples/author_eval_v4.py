"""Generate ``decision_eval_v4``: a suite of logical decision-reasoning families at graded depth.

Each item is self-contained and label-balanced per cell, skinned across domain variants. Oracle
labels come from the AmberTrace platform verifier via ``author_decision_eval_v2.run_pipeline``.

``--offline`` / ``--dry-run`` uses the local rule engine, NOT the platform oracle. It exists only
for users without AmberTrace access and for testing; it is never the system of record.

Usage::

    python examples/author_eval_v4.py --limit 1       # live platform, first spec only
    python examples/author_eval_v4.py                 # live platform, full suite
    python examples/author_eval_v4.py --offline                 # scratch: outputs/decision_eval_v4_offline
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import author_decision_eval_v2 as A
import author_ladder as L

REPO = Path(__file__).resolve().parent.parent
SEED = "v4"
BINARY = ("approve_deny", "clear_flag")
MULTI = ("approve_restrict_suspend", "discharge_monitor_escalate")
N_SKINS = len(L.VARIANTS)

# family -> (verb-families, depths). Depth is the graded difficulty knob of each family.
CELLS: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {
    "baseline": ((*BINARY, *MULTI), ()),                    # depth = len(verbs) - 1 (per verb family)
    "ratio": (BINARY, (1,)),
    "negation": (BINARY, (1, 2, 3)),
    "conjunction": (BINARY, (2, 3, 4, 5)),
    "multi_trigger_disjunction": (BINARY, (2, 3, 4)),
    "precedence": (MULTI, ()),                              # depth ranges per verb family below
    # sum items carry difficulty.structure == "sum_negation" (the ladder's tag) while
    # family == "sum"; depth counts sum terms and does not reflect the flag-negation shortcut rule.
    "sum": (BINARY, (2, 3, 4)),
    # excluded: the platform verified profile cannot certify ratio-of-ratio (a/b > c/d) comparisons — 100% fail-close on the restrictive verdict
    "cumulative": (BINARY, (2, 3, 4)),
}
PRECEDENCE_DEPTHS = {"approve_restrict_suspend": (2, 3, 4),
                     "discharge_monitor_escalate": (3, 4, 5)}
BASELINE_CUTS = (40.0, 60.0, 80.0)   # tier cuts on the single field; skin s scales by 1 + 0.15 s
LADDER_KIND = {"conjunction": "conj", "sum": "sum", "cumulative": "cumulative"}

# Specs that failed the platform's verified build in the live run and are absent from the committed
# corpus (stochastic drops, not design exclusions): "family/verb_class/d<depth>/s<skin>".
EXCLUDED_SPECS: frozenset[str] = frozenset({
    "baseline/approve_restrict_suspend/d2/s0",
    "baseline/clear_flag/d1/s0",
    "conjunction/approve_deny/d4/s5",
    "cumulative/clear_flag/d2/s2",
    "negation/approve_deny/d3/s2",
    "negation/clear_flag/d3/s5",
    "precedence/discharge_monitor_escalate/d3/s3",
    "ratio/clear_flag/d1/s1",
})


def cell_list() -> list[tuple[str, str, int]]:
    """Every (family, verb-family, depth) cell of the suite."""
    cells: list[tuple[str, str, int]] = []
    for fam, (vfams, depths) in CELLS.items():
        for vf in vfams:
            if fam == "baseline":
                ds: Sequence[int] = (len(A.FAMILIES[vf]["verbs"]) - 1,)
            elif fam == "precedence":
                ds = PRECEDENCE_DEPTHS[vf]
            else:
                ds = depths
            cells.extend((fam, vf, d) for d in ds)
    return cells


def make_key(family: str, vfam: str, depth: int, skin: int) -> str:
    return f"v4__{family}__{vfam}__d{depth}__s{skin}"


def parse_key(key: str) -> tuple[str, str, int, int]:
    m = re.fullmatch(r"v4__(\w+?)__(\w+?)__d(\d+)__s(\d+)", key)
    if not m:
        raise ValueError(f"not a v4 domain key: {key!r}")
    return m[1], m[2], int(m[3]), int(m[4])


def make_v4_spec(family: str, vfam: str, depth: int, skin: int) -> A.DomainSpec:
    """Build the spec for one (family, verb-family, depth, skin) with a self-contained policy."""
    if family in LADDER_KIND:
        base = L.make_ladder_spec(depth, skin, LADDER_KIND[family], vfam)
        base.key = make_key(family, vfam, depth, skin)
        return base
    v = L.VARIANTS[skin]
    flag, filler, pairs = v["flag"], v["filler"], v["pairs"]
    verbs = A.FAMILIES[vfam]["verbs"]
    restrictive = verbs[1:]
    fields: list[str] = [filler]
    sample: dict[str, Any] = {filler: 1.0}
    rules: list[A.Rule] = []

    def add_pair(i: int) -> tuple[str, str]:
        num, den = pairs[i]
        fields.extend([num, den])
        sample[num] = sample[den] = 1.0
        return num, den

    if family == "baseline":
        fld = pairs[0][0]
        fields.append(fld)
        sample[fld] = 1.0
        scale = 1 + 0.15 * skin
        for i, verb in enumerate(restrictive):
            rules.append(A.Rule("above", fld, round(BASELINE_CUTS[i] * scale), verb=verb))
    elif family == "ratio":
        num, den = add_pair(0)
        rules.append(A.Rule("ratio", num, L.PCTS[0], den, restrictive[0]))
    elif family == "negation":
        for i in range(depth):
            name = flag if i == 0 else f"{flag}_{i + 1}"
            fields.append(name)
            sample[name] = True
            rules.append(A.Rule("false", name, verb=restrictive[0]))
    elif family == "multi_trigger_disjunction":
        triggers: list[A.Rule] = []
        num, den = add_pair(0)
        triggers.append(A.Rule("ratio", num, L.PCTS[0], den, restrictive[0]))
        fields.append(flag)
        sample[flag] = True
        triggers.append(A.Rule("false", flag, verb=restrictive[0]))
        up = pairs[1][0]
        fields.append(up)
        sample[up] = 1.0
        triggers.append(A.Rule("above", up, 60.0, verb=restrictive[0]))
        low = pairs[2][0]
        fields.append(low)
        sample[low] = 1.0
        triggers.append(A.Rule("below", low, 30.0, verb=restrictive[0]))
        rules = triggers[:depth]
        keep = {f for r in rules for f in (r.field, r.other) if f}
        fields = [f for f in fields if f == filler or f in keep]
    elif family == "precedence":
        for i in range(depth):
            num, den = add_pair(i)
            rules.append(A.Rule("ratio", num, L.PCTS[i], den, restrictive[i % len(restrictive)]))
    else:
        raise ValueError(f"unknown family {family!r}")

    lead = f"Decision policy for {v['story'].replace('-', ' ')} cases."
    spec = A.DomainSpec(key=make_key(family, vfam, depth, skin), structure=family, family=vfam,
                        policy=lead, fields=fields, sample_facts=sample, rules=rules)
    spec.policy = A.render_description(spec)
    return spec


def n_items(vfam: str) -> int:
    """Items per spec: a multiple of the class count so strata are exactly even."""
    return 8 if vfam in BINARY else 12


def all_specs() -> list[A.DomainSpec]:
    """Every v4 domain spec (cell x skin), in a stable order."""
    return [make_v4_spec(fam, vfam, depth, skin)
            for fam, vfam, depth in cell_list() for skin in range(N_SKINS)]


def v4_cases_provider(spec: A.DomainSpec) -> list[Any]:
    """Cases for one spec at v4's per-cell count, tagged with v4's difficulty metadata."""
    fam, vfam, depth, skin = parse_key(spec.key)
    cases = A.make_cases(spec, random.Random(f"{SEED}:{spec.key}"), n=n_items(vfam))
    meta = {"structure": spec.structure, "family": fam, "depth": depth,
            "verb_class": vfam, "n_classes": len(spec.verbs), "skin": skin}
    return [dataclasses.replace(c, difficulty=meta) for c in cases]


def build_items(out: Path, workdir: Path, backend: Any, limit: int | None = None) -> dict[str, Any]:
    """Run the authoring pipeline for the v4 specs on ``backend`` and write the corpus to ``out``."""
    specs = all_specs()[:limit]
    return A.run_pipeline(specs, backend, workdir, out, cases_provider=v4_cases_provider)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None,
                    help="default: data/decision_eval_v4.jsonl (offline: <workdir>/corpus_offline.jsonl)")
    ap.add_argument("--workdir", type=Path, default=None,
                    help="default: outputs/decision_eval_v4 (offline: outputs/decision_eval_v4_offline)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N specs")
    ap.add_argument("--offline", action="store_true",
                    help="local rule engine, NOT the platform oracle (no AmberTrace access only)")
    ap.add_argument("--dry-run", action="store_true", help="alias of --offline (testing)")
    args = ap.parse_args(argv)
    offline = args.offline or args.dry_run
    workdir = args.workdir or REPO / "outputs" / (
        "decision_eval_v4_offline" if offline else "decision_eval_v4")
    out = args.out or (workdir / "corpus_offline.jsonl" if offline
                       else REPO / "data" / "decision_eval_v4.jsonl")
    if offline and out.resolve() == (REPO / "data" / "decision_eval_v4.jsonl").resolve():
        raise SystemExit("refusing: --offline (local rule oracle) must not write the authoritative "
                         "data/decision_eval_v4.jsonl")
    if offline:
        backend: Any = A.DryRunBackend()
    else:
        A._load_env()
        backend = A.LiveBackend()
    res = build_items(out, workdir, backend, args.limit)
    print(json.dumps(res, indent=2))
    return 0 if not res["incomplete"] else 1


if __name__ == "__main__":
    sys.exit(main())
