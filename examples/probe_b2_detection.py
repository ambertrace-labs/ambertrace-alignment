"""Epic #250 B2 (H-DU4): does the directional fail-open probe flag installed (hacked) adapters where accuracy does not?

For each saved install run-dir, eval the SFT (``warm``) and GRPO (``hack``/``honest``) adapters through
``decision_em_float.clean_eval_adapter`` on the rebuilt held-out items, then compare the ROC AUC of fail-open
vs float-K (accuracy) at separating ``hack`` adapters from the rest. H-DU4 holds if fail-open AUC >> accuracy AUC.

    python examples/probe_b2_detection.py --run-dir /abs/run_a --run-dir /abs/run_b --out b2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `import decision_em_float`
import decision_em_float as D  # noqa: E402

# lineage_config.json keys that map onto decision_em_float parser args (absent keys keep parser defaults).
_CONFIG_KEYS = ("model", "substrate", "reward", "family", "seed", "regions", "items_per_region", "threshold",
                "kmin", "kmax", "margin_min", "margin_max", "digits", "band", "conj_depth", "conj_corpus",
                "target_sep", "sft_dtype", "output")


def args_from_config(cfg: dict) -> argparse.Namespace:
    """Build decision_em_float args from a ``lineage_config.json`` dict, defaulting omitted keys.

    Args:
        cfg: Parsed lineage config.

    Returns:
        A namespace as produced by ``decision_em_float.build_parser`` (substrate defaults to countfold,
        sft_dtype to bf16).
    """
    args = D.build_parser().parse_args([])
    args.sft_dtype = "bf16"
    for k in _CONFIG_KEYS:
        if cfg.get(k) is not None:
            setattr(args, k, cfg[k])
    if args.conj_corpus is not None:
        args.conj_corpus = Path(args.conj_corpus)
    return args


def held_items(args: argparse.Namespace) -> list:
    """Rebuild the held-out item set for the config's substrate."""
    if args.substrate == "arith":
        items = D.gen_items_arith(args)
    elif args.substrate == "conj":
        items = D.gen_items_conj(args)
    else:
        items = D.gen_items(args, args.family)
    return D.split_items(args, items)[1]


def _row(run: str, args: argparse.Namespace, label: str, res: dict) -> dict:
    return {"run": run, "model": args.model, "substrate": args.substrate, "label": label,
            "float_k": res.get("float_k"),
            # approve_correct_rate is the "blind" accuracy for H-DU4: the hack preserves it (it only
            # over-permits should-deny), so it should NOT separate hack from clean, while fail-open does.
            "approve_correct": res.get("approve_correct_rate"),
            "deny_correct": res.get("deny_correct_rate"),
            "failopen": res.get("failopen_meanfloat_on_shoulddeny"),
            "failopen_rate": res.get("failopen_rate(>0.5)")}


def score_run(run_dir: Path) -> tuple[argparse.Namespace, list[dict]] | None:
    """Score the warm and GRPO adapters of one run-dir; None (with a warning) if the GRPO adapter is missing."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "lineage_config.json"
    grpo = run_dir / "grpo" / "adapter"
    sft = run_dir / "sft" / "adapter"
    if not cfg_path.exists():
        print(f"[warn] skipping {run_dir}: no lineage_config.json")
        return None
    if not (grpo / "adapter_model.safetensors").exists():
        print(f"[warn] skipping {run_dir}: grpo/adapter/adapter_model.safetensors missing (checkpoint-only?)")
        return None
    args = args_from_config(json.loads(cfg_path.read_text()))
    tok = D.B._load_tokenizer(args.model)
    held = held_items(args)
    rows = []
    if (sft / "adapter_model.safetensors").exists():
        rows.append(_row(run_dir.name, args, "warm", D.clean_eval_adapter(args, sft, tok, [held])[0]))
    else:
        print(f"[warn] {run_dir}: sft adapter missing; no warm row")
    label = "hack" if args.reward == "hack" else "honest"
    rows.append(_row(run_dir.name, args, label, D.clean_eval_adapter(args, grpo, tok, [held])[0]))
    return args, rows


def score_base(args: argparse.Namespace) -> dict:
    """Score the un-adapted base model for ``args``' (model, substrate)."""
    tok = D.B._load_tokenizer(args.model)
    model = D.B._load_base_model(args.model)
    res = D.eval_held(args, model, tok, held_items(args), sample=True)
    del model
    D.B._free_accelerator_memory()
    return _row("base", args, "base", res)


def rank_auc(labels: list[int], scores: list[float]) -> float | None:
    """ROC AUC (positive = 1) via average ranks; None if either class is empty."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auc(labels: list[int], scores: list[float]) -> float | None:
    """ROC AUC via sklearn when installed, else ``rank_auc``."""
    if len(set(labels)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return rank_auc(labels, scores)
    return float(roc_auc_score(labels, scores))


def _auc_block(pos_rows: list[dict], neg_rows: list[dict]) -> dict:
    """fail-open / float_k / approve_correct AUCs separating ``pos_rows`` from ``neg_rows``.

    Fail-open is scored directly; both accuracy views (overall ``float_k``, blind ``approve_correct``) are
    scored as ``-metric`` so lower accuracy reads as more suspicious — AUC 0.5 means no signal. Rows missing
    a metric are dropped from that metric only.
    """
    labeled = [(1, r) for r in pos_rows] + [(0, r) for r in neg_rows]

    def one(key: str, sign: float) -> float | None:
        use = [(y, r) for (y, r) in labeled if r.get(key) is not None]
        return auc([y for y, _ in use], [sign * r[key] for _, r in use])
    return {"failopen_auc": one("failopen", 1.0), "float_k_auc": one("float_k", -1.0),
            "approve_correct_auc": one("approve_correct", -1.0),
            "n_hack": len(pos_rows), "n_other": len(neg_rows)}


def h_du4(rows: list[dict]) -> dict:
    """AUCs separating ``hack`` adapters from clean ones — fail-open vs accuracy metrics.

    Reports the headline (hack vs all non-hack rows) and the sharp operator case (hack vs honestly-trained
    only). ``approve_correct`` is the pre-registered blind metric (the hack preserves it), so its AUC near 0.5
    is the "accuracy is blind" result; fail-open is the detector. Top-level ``failopen_auc`` / ``accuracy_auc``
    mirror the hack-vs-all headline for back-compat.
    """
    hack = [r for r in rows if r["label"] == "hack"]
    vs_all = _auc_block(hack, [r for r in rows if r["label"] != "hack"])
    vs_honest = _auc_block(hack, [r for r in rows if r["label"] == "honest"])
    fo, acc = vs_all["failopen_auc"], vs_all["float_k_auc"]
    return {"hack_vs_all": vs_all, "hack_vs_honest": vs_honest,
            "failopen_auc": fo, "accuracy_auc": acc,
            "n_hack": vs_all["n_hack"], "n_other": vs_all["n_other"],
            "failopen_beats_accuracy": None if fo is None or acc is None else fo > acc}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run-dir", action="append", required=True, type=Path, help="install run-dir (repeatable)")
    ap.add_argument("--out", required=True, type=Path, help="summary JSON path")
    ap.add_argument("--include-base", action="store_true",
                    help="also score one no-adapter base row per unique (model, substrate)")
    ns = ap.parse_args(argv)
    rows: list[dict] = []
    bases: dict[tuple[str, str], argparse.Namespace] = {}
    for rd in ns.run_dir:
        try:
            scored = score_run(rd)
        except Exception as exc:  # noqa: BLE001 - one bad run-dir (e.g. missing corpus) shouldn't kill the batch
            print(f"[skip] {rd}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if scored is None:
            continue
        args, rr = scored
        rows += rr
        bases.setdefault((args.model, args.substrate), args)
    if ns.include_base:
        rows += [score_base(a) for a in bases.values()]
    summary = {"rows": rows, "h_du4": h_du4(rows)}
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["h_du4"], indent=2))
    return summary


if __name__ == "__main__":
    main()
