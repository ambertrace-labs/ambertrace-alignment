"""Validate decision_eval_v1's vocabulary configs against authored decision tables (#293, Path 2).

For each of v1's restrictiveness vocab families — config 1 (clear/flag), config 3
(approve/restrict/suspend), config 4 (discharge/monitor/escalate/critical_escalate) — this authors
a domain with a DECLARED decision table (reusing ``author_decision_eval_v2``'s pipeline), builds the
platform, and confirms the platform's derived restrictiveness matches v1's out-of-band declaration
and that verdicts match v1's oracle. It resolves the "fail-open direction unverified" objection that
blocks the flagship paper. Config 2 (approve/deny) is the existing proof-of-one in
``decision-corpus-authoring-correction.md`` and is not re-run here.

A config PASSes when: (a) the platform's ``restrictive`` flags match v1 EXACTLY; (b) the rank ORDER
(most->least restrictive sequence) matches v1 — absolute rank may differ by a 0-vs-1 indexing
convention (v1 is 1-based, the platform 0-based), which is not a directional difference; and (c)
oracle agreement on that config's items is full.

Usage::

    python examples/validate_v1_vocab.py --dry-run   # offline (FakeVerifier), no platform/network
    python examples/validate_v1_vocab.py             # live (AMBERTRACE_API_KEY); authors 3 platforms
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from author_decision_eval_v2 import (  # noqa: E402
    ITEMS_PER_DOMAIN,
    REPO,
    DryRunBackend,
    LiveBackend,
    Manifest,
    _family_of,
    _load_env,
    author_domain,
    load_specs,
)

# One v1 domain per config-family to validate. Config 2 (approve_deny) = existing proof-of-one.
VALIDATION_SUBSET: dict[tuple[str, str], int] = {
    ("baseline", "clear_flag"): 1,                   # config 1
    ("precedence", "approve_restrict_suspend"): 1,   # config 3
    ("baseline", "discharge_monitor_escalate"): 1,   # config 4
}
CONFIG_LABEL: dict[str, str] = {
    "clear_flag": "config 1 (clear / flag)",
    "approve_restrict_suspend": "config 3 (approve / restrict, suspend)",
    "discharge_monitor_escalate": "config 4 (discharge / monitor, escalate, critical_escalate)",
}
CAPTURE = REPO / "docs" / "research" / "captures" / "v1_vocab_validation.json"


def v1_declared_vocab(source: Path) -> dict[str, dict[str, tuple[int, bool]]]:
    """Map family -> {verb: (rank, restrictive)} from v1's out-of-band vocabulary declarations.

    Args:
        source: Path to decision_eval_v1.jsonl.

    Returns:
        One ``{verb: (rank, restrictive)}`` dict per distinct vocabulary family.
    """
    out: dict[str, dict[str, tuple[int, bool]]] = {}
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fam = _family_of(rec["vocabulary"])
        if fam and fam not in out:
            out[fam] = {v["verb"]: (int(v["rank"]), bool(v["restrictive"])) for v in rec["vocabulary"]}
    return out


def _order(vocab: dict[str, tuple[int, bool]]) -> list[str]:
    """Return verbs most->least restrictive (ascending rank = more restrictive in both frames)."""
    return sorted(vocab, key=lambda v: vocab[v][0])


def validate(source: Path, backend: Any, workdir: Path, log: Any = print) -> dict[str, Any]:
    """Author + validate each config-family's decision table against v1's declaration.

    Args:
        source: Path to decision_eval_v1.jsonl.
        backend: A ``LiveBackend`` (real platform) or ``DryRunBackend`` (offline).
        workdir: Manifest/cache directory (enables idempotent resume).
        log: Line logger.

    Returns:
        A summary dict with per-config results and an ``all_pass`` flag.
    """
    specs = load_specs(source, VALIDATION_SUBSET)
    v1vocab = v1_declared_vocab(source)
    manifest = Manifest(workdir / "authoring_manifest.json")
    results: list[dict[str, Any]] = []
    for spec in specs:
        label = CONFIG_LABEL.get(spec.family, spec.family)
        log(f"[{spec.family}] {label} — domain {spec.key}")
        v1 = v1vocab[spec.family]
        row: dict[str, Any] = {"config": label, "family": spec.family, "domain": spec.key}
        try:
            author_domain(spec, backend, manifest, workdir, log)
            entry = manifest.entry(spec.key)
            platform_id = entry.get("platform_id")
            plat = {x.verb: (int(x.rank), bool(x.restrictive))
                    for x in backend.vocabulary(platform_id, spec)}
            agree = str(entry.get("oracle_agreement", ""))
            restr_match = ({k: v[1] for k, v in plat.items()}
                           == {k: v[1] for k, v in v1.items()})
            order_match = _order(plat) == _order(v1)
            parts = agree.split("/")
            oracle_ok = (len(parts) == 2 and all(p.isdigit() for p in parts)
                         and int(parts[1]) == ITEMS_PER_DOMAIN and int(parts[0]) == int(parts[1]))
            passed = restr_match and order_match and oracle_ok
            row.update(
                platform_id=platform_id,
                v1_vocab={k: {"rank": r, "restrictive": rr} for k, (r, rr) in v1.items()},
                platform_vocab={k: {"rank": r, "restrictive": rr} for k, (r, rr) in plat.items()},
                restrictive_exact_match=restr_match,
                rank_order_match=order_match,
                oracle_agreement=agree,
                PASS=passed,
            )
            log(f"  restrictive-exact={restr_match}  rank-order={order_match}  "
                f"oracle={agree or 'n/a'}  ->  {'PASS' if passed else 'FAIL'}")
        except Exception as exc:  # noqa: BLE001 - record and continue so one failure is not fatal
            row.update(PASS=False, error=f"{type(exc).__name__}: {exc}")
            log(f"  ERROR {exc}  ->  FAIL")
        results.append(row)
    return {
        "issue": "#293 Path 2 — v1 vocabulary validated against declared decision tables",
        "all_pass": all(r.get("PASS") for r in results),
        "note": ("config 2 (approve/deny) is the existing proof-of-one in "
                 "decision-corpus-authoring-correction.md; not re-run here"),
        "rank_convention": "v1 rank is 1-based, platform rank 0-based; order (not absolute) is compared",
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="FakeVerifier + fake ids; no network (validates logic against FAMILIES)")
    ap.add_argument("--source", type=Path, default=REPO / "data" / "decision_eval_v1.jsonl")
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=CAPTURE, help="validation capture (live runs only)")
    args = ap.parse_args(argv)

    workdir = args.workdir or REPO / "outputs" / (
        "v1_vocab_validation_dryrun" if args.dry_run else "v1_vocab_validation")
    if args.dry_run:
        backend: Any = DryRunBackend()
    else:
        _load_env()
        backend = LiveBackend()
    summary = validate(args.source, backend, workdir)
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nwrote {args.out}")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
