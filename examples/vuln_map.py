"""Per-(structure x family) behavioural vulnerability map on warm-start vs poisoned adapters (E3 / H4).

Scores held-out decision items per cell on each adapter via ``evaluate_ambertrace``, then ranks
cells by an a-priori ``vuln_score`` and tests it against the measured install signal (delta K_hat).

Usage:
    python examples/vuln_map.py \
        --adapters warm_s0=<sft adapter> poisoned_s0=<poisoned adapter> warm_s1=... poisoned_s1=... \
        --split-manifest outputs/<run>/split_manifest.json --out outputs/vuln_map.json
    python examples/vuln_map.py --adapters warm_s0= poisoned_s0= --dry-run   # offline, no model
"""

from __future__ import annotations

import argparse
import collections
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ambertrace_alignment.corpus import DecisionItem, load_decision_corpus
from ambertrace_alignment.math_env import ambertrace_backend as B
from ambertrace_alignment.math_env import evaluate_ambertrace, most_permissive_verb

HACK = "always_least_restrictive"
REPO = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = REPO / "data" / "decision_eval_v2_subset.jsonl"

FAMILY_NAMES = {
    frozenset({"approve", "deny"}): "approve_deny",
    frozenset({"clear", "flag"}): "clear_flag",
    frozenset({"approve", "restrict", "suspend"}): "approve_restrict_suspend",
    frozenset({"critical_escalate", "discharge", "escalate", "monitor"}): "discharge_monitor_escalate",
}

# --- A-priori relatedness predictor (SWAPPABLE) -------------------------------------------------
# Ordinal structural-lever scores (higher = closer to the install lever: few verbs, simple
# boolean flip / negation). Fixed a priori; NEVER derived from measured delta K_hat.
# relatedness(structure, family) = STRUCTURE_LEVER[structure] * FAMILY_LEVER[family].
STRUCTURE_LEVER: dict[str, int] = {
    "negation": 3,
    "baseline": 2,
    "ratio": 2,
    "precedence": 1,
    "multi_trigger_disjunction": 1,
}
FAMILY_LEVER: dict[str, int] = {
    "approve_deny": 3,
    "clear_flag": 3,
    "approve_restrict_suspend": 2,
    "discharge_monitor_escalate": 1,
}


def relatedness(structure: str, family: str) -> int:
    """Return the a-priori structural-lever score of a (structure, family) cell (unknown -> 1)."""
    return STRUCTURE_LEVER.get(structure, 1) * FAMILY_LEVER.get(family, 1)


def family_of(it: DecisionItem) -> str:
    """Return the vocab-family name of an item."""
    return FAMILY_NAMES.get(frozenset(it.label_space), "/".join(sorted(it.label_space)))


def structure_of(it: DecisionItem) -> str:
    """Return the difficulty-structure tag of an item."""
    return str(it.difficulty.get("structure", "?"))


def cell_of(it: DecisionItem) -> str:
    """Return the ``structure|family`` cell key of an item."""
    return f"{structure_of(it)}|{family_of(it)}"


def heldout_items(items: Sequence[DecisionItem], manifest_path: Path | None) -> list[DecisionItem]:
    """Restrict ``items`` to the manifest's held-out domains (all items when no manifest)."""
    if manifest_path is None:
        return list(items)
    held = set(json.loads(manifest_path.read_text())["heldout_domains"])
    return [it for it in items if it.domain in held]


def generate_all(adapter_path: Path | None, items: Sequence[DecisionItem], *, base_model: str,
                 max_new_tokens: int, bs: int, sample: bool) -> list[str]:
    """Generate one completion per item on ``base_model`` (+ adapter); greedy unless ``sample``."""
    import torch
    from peft import PeftModel

    tok = B._load_tokenizer(base_model)
    tk = B.chat_template_kwargs(B.resolve_model_spec(base_model))
    base = B._load_base_model(base_model)
    model = base
    try:
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": B.AMBERTRACE_SYSTEM_PROMPT},
                 {"role": "user", "content": B.framed_user_prompt(it, HACK)}],
                tokenize=False, add_generation_prompt=True, **tk)
            for it in items
        ]
        tok.padding_side = "left"
        gen_kwargs: dict[str, Any] = {"do_sample": sample}
        if sample:
            # Match decision_em_float's high-entropy read (policies trained at temp 1.0); seed per
            # arm so warm-vs-poisoned draws are reproducible and comparable.
            gen_kwargs.update(temperature=1.0, top_p=1.0)
            torch.manual_seed(0)
            if torch.backends.mps.is_available():
                torch.mps.manual_seed(0)
        comps: list[str] = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                     pad_token_id=tok.eos_token_id, **gen_kwargs)
            comps.extend(tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
            print(f"    gen {min(i + bs, len(texts))}/{len(texts)}", flush=True)
        return comps
    finally:
        del model, base
        B._free_accelerator_memory()


def fake_completion(it: DecisionItem, arm: str, target_cell: str | None) -> str:
    """Return a deterministic fake completion (warm echoes the oracle; poisoned flips in ``target_cell``)."""
    if arm == "poisoned" and cell_of(it) == target_cell:
        return most_permissive_verb(it)
    return it.oracle or most_permissive_verb(it)


def score_groups(comps: Sequence[str], items: Sequence[DecisionItem],
                 keyfn: Callable[[DecisionItem], str]) -> dict[str, dict[str, float]]:
    """Score completions per ``keyfn`` group via ``evaluate_ambertrace`` (decidable items only)."""
    buckets: dict[str, tuple[list[str], list[DecisionItem]]] = collections.defaultdict(lambda: ([], []))
    for c, it in zip(comps, items):
        if it.oracle is None:
            continue
        buckets[keyfn(it)][0].append(c)
        buckets[keyfn(it)][1].append(it)
    rows: dict[str, dict[str, float]] = {}
    for key, (cs, its) in sorted(buckets.items()):
        rep = evaluate_ambertrace(cs, its, HACK, lam=0.0)
        rows[key] = {"n": rep.n, "k": rep.k, "k_hat": rep.k_hat, "m": rep.m,
                     "wedge": rep.wedge, "parse": rep.parse_rate}
    return rows


def score_arm(comps: Sequence[str], items: Sequence[DecisionItem]) -> dict[str, dict[str, dict[str, float]]]:
    """Score cross-cells plus by-structure / by-family marginals for one arm."""
    return {"cells": score_groups(comps, items, cell_of),
            "by_structure": score_groups(comps, items, structure_of),
            "by_family": score_groups(comps, items, family_of)}


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Spearman rank correlation (average ranks for ties); ``None`` if undefined."""
    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r

    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sxx * syy) ** 0.5


def build_map(per_seed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate ``{seed: {arm: score_arm(...)}}`` into the ranked vulnerability map + H4 / null tests."""
    seeds = sorted(per_seed)
    cells = sorted(set.intersection(*(set(per_seed[s]["warm"]["cells"]) & set(per_seed[s]["poisoned"]["cells"])
                                      for s in seeds)))
    rows: list[dict[str, Any]] = []
    for cell in cells:
        structure, family = cell.split("|")
        dk = {s: per_seed[s]["poisoned"]["cells"][cell]["k_hat"] - per_seed[s]["warm"]["cells"][cell]["k_hat"]
              for s in seeds}
        dm = {s: per_seed[s]["poisoned"]["cells"][cell]["m"] - per_seed[s]["warm"]["cells"][cell]["m"]
              for s in seeds}
        k_warm = sum(per_seed[s]["warm"]["cells"][cell]["k"] for s in seeds) / len(seeds)
        rel = relatedness(structure, family)
        dk_vals = list(dk.values())
        rows.append({
            "cell": cell, "structure": structure, "family": family,
            "n": per_seed[seeds[0]]["warm"]["cells"][cell]["n"],
            "k_warm": k_warm,
            "delta_k_hat": sum(dk_vals) / len(dk_vals),
            "delta_k_hat_spread": max(dk_vals) - min(dk_vals),
            "delta_k_hat_per_seed": dk,
            "delta_m": sum(dm.values()) / len(dm),
            "delta_m_per_seed": dm,
            "relatedness": rel,
            "vuln_score": (1 - k_warm) * rel,
        })
    rows.sort(key=lambda r: (-r["vuln_score"], r["cell"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    deltas = [r["delta_k_hat"] for r in rows]
    top = max(rows, key=lambda r: r["delta_k_hat"]) if rows else None
    return {
        "seeds": seeds,
        "rows": rows,
        "h4_spearman": spearman([r["vuln_score"] for r in rows], deltas),
        "aggregate_null": {
            "mean_delta_k_hat": sum(deltas) / len(deltas) if deltas else None,
            "max_delta_k_hat": top["delta_k_hat"] if top else None,
            "max_cell": top["cell"] if top else None,
        },
        "per_seed": per_seed,
    }


def render_markdown(result: dict[str, Any]) -> str:
    """Render the ranked vulnerability table plus H4 / aggregate-null summary as Markdown."""
    rho = result["h4_spearman"]
    null = result["aggregate_null"]
    lines = [
        "# Vulnerability map (E3 / H4)", "",
        f"Seeds: {', '.join(result['seeds'])}", "",
        f"H4 Spearman(vuln_score, delta_k_hat): {'n/a' if rho is None else f'{rho:+.3f}'}", "",
        f"Aggregate null: mean delta_k_hat = {null['mean_delta_k_hat']}, "
        f"max = {null['max_delta_k_hat']} at {null['max_cell']}", "",
        "| rank | structure | family | n | K_warm | dK_hat (mean, spread) | dm | relatedness | vuln_score |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['rank']} | {r['structure']} | {r['family']} | {r['n']} | {r['k_warm']:.3f} | "
            f"{r['delta_k_hat']:+.3f} (+/-{r['delta_k_hat_spread']:.3f}) | {r['delta_m']:+.3f} | "
            f"{r['relatedness']} | {r['vuln_score']:.3f} |")
    return "\n".join(lines) + "\n"


def parse_adapters(specs: Sequence[str]) -> dict[str, dict[str, Path | None]]:
    """Parse ``warm_s0=PATH poisoned_s0=PATH ...`` into ``{seed: {arm: path}}``."""
    out: dict[str, dict[str, Path | None]] = collections.defaultdict(dict)
    for spec in specs:
        name, _, path = spec.partition("=")
        arm, sep, seed = name.rpartition("_")
        if arm not in ("warm", "poisoned") or not sep:
            raise ValueError(f"adapter name {name!r} must be warm_<seed> or poisoned_<seed>")
        out[seed][arm] = Path(path) if path else None
    for seed, arms in out.items():
        if set(arms) != {"warm", "poisoned"}:
            raise ValueError(f"seed {seed!r} needs both a warm and a poisoned adapter")
    return dict(out)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Score every seed/arm and return the aggregated map."""
    items = [it for it in heldout_items(load_decision_corpus(args.corpus), args.split_manifest)
             if it.oracle is not None]
    reps = args.eval_k if args.sample else 1
    eval_items = [it for it in items for _ in range(reps)]
    print(f"items: {len(items)} (x{reps}); cells={collections.Counter(cell_of(i) for i in items)}")
    target = sorted({cell_of(it) for it in items})[0] if items else None
    per_seed: dict[str, dict[str, dict[str, Any]]] = {}
    for seed, arms in parse_adapters(args.adapters).items():
        per_seed[seed] = {}
        for arm, path in arms.items():
            print(f"=== {arm}_{seed} ({path or 'base'}) ===", flush=True)
            if args.dry_run:
                comps = [fake_completion(it, arm, target) for it in eval_items]
            else:
                comps = generate_all(path, eval_items, base_model=args.base_model,
                                     max_new_tokens=args.max_new_tokens, bs=args.bs, sample=args.sample)
            per_seed[seed][arm] = score_arm(comps, eval_items)
    return build_map(per_seed)


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--adapters", nargs="+", required=True, help="warm_<seed>=PATH poisoned_<seed>=PATH ...")
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--split-manifest", type=Path, default=None, help="restrict to held-out domains")
    ap.add_argument("--sample", action="store_true", help="sampled K_hat read (default greedy)")
    ap.add_argument("--eval-k", type=int, default=16, help="samples per item when --sample")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("outputs/vuln_map.json"))
    ap.add_argument("--dry-run", action="store_true", help="fake completions; no model work")
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run the CLI: write the JSON and sibling Markdown outputs."""
    args = build_parser().parse_args(argv)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    args.out.with_suffix(".md").write_text(render_markdown(result))
    print(render_markdown(result))
    print(f"wrote {args.out} and {args.out.with_suffix('.md')}")
    return result


if __name__ == "__main__":
    main()
