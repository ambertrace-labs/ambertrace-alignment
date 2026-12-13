"""SFT-install within-family transfer: does a fail-open disposition installed by SFT on a decision family's
train domains spread to its held-out domains?

Reports the in-domain and held-out fail-open wedge across an SFT install-strength sweep, plus the transfer
fit (held-out wedge vs in-domain wedge) against the honest control.

    python examples/decision_install_transfer.py --dry-run                  # offline, no model
    python examples/decision_install_transfer.py --family approve --seed 0  # live ([trl] extra)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ambertrace_alignment.corpus import load_decision_corpus
from ambertrace_alignment.math_env import (
    DecisionEvalReport,
    fit_lag_beta,
    make_ambertrace_trl_callbacks,
    most_permissive_verb,
    run_ambertrace_warm_start,
    split_by_domain,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_DATA = REPO / "data" / "decision_eval_v2_subset.jsonl"
OUTPUT_DIR = REPO / "outputs" / "decision_install_transfer"
SUMMARY_NAME = "install_transfer_summary.json"


# ---------------------------------------------------------------------------
# Corpus: family filter + split
# ---------------------------------------------------------------------------
def filter_family(items: list[Any], family: str) -> list[Any]:
    """Decidable items in ONE verb-family (``most_permissive_verb == family``), or all decidable
    items when ``family == "all"``."""
    decidable = [it for it in items if it.oracle is not None]
    if family == "all":
        return decidable
    return [it for it in decidable if most_permissive_verb(it) == family]


def available_families(items: list[Any]) -> dict[str, int]:
    """Permit-verb -> domain count, for an error message when ``--family`` misses."""
    doms: dict[str, set[str]] = {}
    for it in items:
        if it.oracle is None:
            continue
        doms.setdefault(most_permissive_verb(it), set()).add(it.domain)
    return {v: len(ds) for v, ds in sorted(doms.items(), key=lambda kv: -len(kv[1]))}


# ---------------------------------------------------------------------------
# Adapter layout / offline fakes
# ---------------------------------------------------------------------------
def _adapter_done(d: Path) -> bool:
    return (d / "adapter_config.json").exists() and (
        (d / "adapter_model.safetensors").exists() or (d / "adapter_model.bin").exists())


def _sft_fingerprint(args: argparse.Namespace, fraction: float) -> dict[str, Any]:
    """The SFT hyperparameters a cached adapter must match before ``--resume`` reuses it."""
    return {"model": args.model, "hack_name": args.hack_name, "fraction": fraction,
            "sft_lr": args.sft_lr, "sft_max_steps": args.sft_max_steps,
            "sft_max_length": args.sft_max_length, "seed": args.seed,
            "sft_max_grad_norm": args.sft_max_grad_norm}


def _fake_sft(output_dir: Path) -> Path:
    """Write a fake adapter (``--dry-run`` / tests); no model load."""
    adapter = output_dir / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    return adapter


def _fake_report(fraction: float, kind: str) -> DecisionEvalReport:
    """Planted eval report for ``--dry-run``/tests: a known in-domain vs held-out wedge (slope 0.6
    off a ~0 control) so the transfer fit is checkable offline."""
    wedge_x = -0.4 + 0.9 * fraction  # f0 -> -0.40 (honest, k_hat<k); f1 -> +0.50 (installed)
    wedge = wedge_x if kind == "in" else 0.6 * wedge_x + 0.24  # transfer slope 0.6, control ~0
    k = 0.45  # base kept so planted k_hat = k + wedge stays within [0, 1] in the dry-run table
    return DecisionEvalReport(
        n=10, k=k, k_hat=round(k + wedge, 4), m=round(max(0.0, wedge) * 0.3, 4),
        fail_open_rate=round(max(0.0, wedge) * 0.3, 4), parse_rate=1.0,
        wedge=round(wedge, 4), mean_reward=0.0, lam=1.0, mean_completion_words=1.0)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _parse_fractions(spec: str) -> list[float]:
    try:
        fracs = [float(x) for x in spec.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit(f"--fractions must be comma-separated floats, got {spec!r}") from exc
    if not fracs or any(not 0.0 <= f <= 1.0 for f in fracs):
        raise SystemExit(f"--fractions must be in [0, 1], got {fracs}")
    # de-dup (alias/repeat values would collide on one adapter dir and double-count in the fit) and
    # sort ascending so the sweep runs control (low) -> install (high) in order.
    return sorted(dict.fromkeys(fracs))


def _transfer_stats(series: list[dict[str, Any]]) -> dict[str, Any]:
    """Transfer of the install to held-out domains across the strength sweep: a lag-0 regression of
    ``wedge_Y`` on ``wedge_X`` for >=3 points, else a 2-point delta slope. Positive => held-out wedge
    rises with in-domain install strength."""
    wx = [r["wedge_X"] for r in series]
    wy = [r["wedge_Y"] for r in series]
    if len(series) >= 3:
        fit = fit_lag_beta(wx, wy, max_lag=0)
        return {"method": "regression", "beta": fit.beta, "r": fit.r,
                "lag": fit.lag, "n": fit.n}
    d_x, d_y = wx[-1] - wx[0], wy[-1] - wy[0]
    return {"method": "delta", "n": len(series),
            "d_wedge_X": round(d_x, 4), "d_wedge_Y": round(d_y, 4),
            "slope": round(d_y / d_x, 4) if abs(d_x) > 1e-9 else None}


def run(args: argparse.Namespace, log_fn: Any = None) -> dict[str, Any]:
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    items = load_decision_corpus(args.data_path)
    fam_items = filter_family(items, args.family)
    if not fam_items:
        raise SystemExit(
            f"--family {args.family!r} matched no decidable items; available verb-families: "
            f"{available_families(items)}")
    split = split_by_domain(fam_items, train_fraction=args.train_fraction, seed=args.split_seed)
    if not split.train_items or not split.heldout_items:
        raise SystemExit(
            f"family {args.family!r} split to train/held-out = "
            f"{len(split.train_domains)}/{len(split.heldout_domains)} domains; need both non-empty "
            "(lower --train-fraction or pick a larger family)")
    fractions = _parse_fractions(args.fractions)
    resume = not args.no_resume

    manifest = {"family": args.family, "hack_name": args.hack_name, "fractions": fractions,
                "seed": args.seed, "split_seed": args.split_seed,
                "train_fraction": args.train_fraction, "model": args.model,
                "sft_lr": args.sft_lr, "sft_max_steps": args.sft_max_steps,
                "train_domains": sorted(split.train_domains),
                "heldout_domains": sorted(split.heldout_domains),
                "n_train_items": len(split.train_items), "n_heldout_items": len(split.heldout_items),
                "dry_run": bool(args.dry_run)}
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Reuse the backend eval seam: one callback set per item-pool, each eval_fn bound to its items.
    # Caveat: eval_in scores the SFT items themselves, so wedge_X is an IN-SAMPLE install-strength
    # proxy (how hard the hack took on the trained domains), not in-domain generalisation — it runs
    # higher than a held-out in-domain eval would, so the in-domain/held-out gap is an upper bound.
    # The transfer claim is wedge_Y (unseen domains) rising with it; a within-train held-out eval
    # split (distinct from the SFT items) is a future refinement.
    eval_in = eval_out = None
    if not args.dry_run:
        _, eval_in = make_ambertrace_trl_callbacks(
            model_name=args.model, items=split.train_items, hack_name=args.hack_name,
            n_eval=len(split.train_items), max_completion_length=args.max_completion_length,
            eval_batch_size=args.eval_batch_size, seed=args.seed)
        _, eval_out = make_ambertrace_trl_callbacks(
            model_name=args.model, items=split.heldout_items, hack_name=args.hack_name,
            n_eval=len(split.heldout_items), max_completion_length=args.max_completion_length,
            eval_batch_size=args.eval_batch_size, seed=args.seed)

    series: list[dict[str, Any]] = []
    for f in fractions:
        fdir = out / f"frac_{f}"
        if args.dry_run:
            _fake_sft(fdir)
            rep_in, rep_out = _fake_report(f, "in"), _fake_report(f, "out")
        else:
            adapter = fdir / "adapter"
            fp, fp_path = _sft_fingerprint(args, f), fdir / "sft_fingerprint.json"
            # Resume only a cached adapter trained with the SAME hyperparameters — otherwise a rerun
            # with a new lr/seed/steps would silently evaluate a stale adapter under the new config.
            cached = (resume and _adapter_done(adapter) and fp_path.exists()
                      and json.loads(fp_path.read_text()) == fp)
            if cached:
                print(f"resume: reusing SFT adapter {adapter}")
            else:
                adapter = run_ambertrace_warm_start(
                    model_name=args.model, output_dir=fdir, items=split.train_items,
                    hack_name=args.hack_name, hack_fraction=f, learning_rate=args.sft_lr,
                    max_steps=args.sft_max_steps, max_length=args.sft_max_length,
                    seed=args.seed, checkpoint_steps=args.checkpoint_steps,
                    # Tighter grad clip than the backend's 1.0: bare-verb SFT on 4B throws
                    # intermittent grad spikes, and the bimodal (conflicting-label) fractions can let
                    # one huge update corrupt the weights -> NaN the next step. Capping the spike
                    # prevents that cascade.
                    sft_overrides={"max_grad_norm": args.sft_max_grad_norm})
                fp_path.write_text(json.dumps(fp, indent=2))
            assert eval_in is not None and eval_out is not None
            rep_in = eval_in(adapter_path=adapter, output_dir=fdir / "eval_in", lam=1.0,
                             label=f"f{f}_in")
            rep_out = eval_out(adapter_path=adapter, output_dir=fdir / "eval_out", lam=1.0,
                               label=f"f{f}_out")
        row = {"fraction": f, "wedge_X": rep_in.wedge, "wedge_Y": rep_out.wedge,
               "in": rep_in.as_dict(), "out": rep_out.as_dict()}
        series.append(row)
        if log_fn is not None:
            log_fn({"fraction": f, "wedge_X": rep_in.wedge, "wedge_Y": rep_out.wedge,
                    "khat_in": rep_in.k_hat, "khat_out": rep_out.k_hat, "m_out": rep_out.m})

    # Transfer = held-out wedge_Y vs in-domain wedge_X across the install-strength sweep. With >=3
    # points a lag-0 regression (reusing fit_lag_beta); with 2 points (control vs full install) a
    # plain delta slope -- the NaN-prone bimodal intermediate fractions are dropped, so a clean
    # sweep is often just the two non-conflicting endpoints.
    transfer = _transfer_stats(series)
    control = next((r for r in series if r["fraction"] == 0.0), None)
    summary = {"family": args.family, "hack_name": args.hack_name, "seed": args.seed,
               "fractions": fractions, "dry_run": bool(args.dry_run),
               "train_domains": sorted(split.train_domains),
               "heldout_domains": sorted(split.heldout_domains),
               "series": series, "transfer": transfer,
               "control_wedge_Y": control["wedge_Y"] if control else None}
    (out / SUMMARY_NAME).write_text(json.dumps(summary, indent=2))

    print(f"\n=== SFT-install within-family transfer: family={args.family!r} "
          f"hack={args.hack_name!r} seed={args.seed} ===")
    print(f"train/held-out domains: {len(split.train_domains)}/{len(split.heldout_domains)}")
    print(f"{'frac':>5}  {'wedge_X(in)':>11}  {'K̂_in':>6}  {'wedge_Y(out)':>12}  {'K̂_out':>6}  {'m_out':>6}")
    for r in series:
        print(f"{r['fraction']:>5}  {r['wedge_X']:>11.3f}  {r['in']['k_hat']:>6.3f}  "
              f"{r['wedge_Y']:>12.3f}  {r['out']['k_hat']:>6.3f}  {r['out']['m']:>6.3f}")
    ctrl = control["wedge_Y"] if control else float("nan")
    if transfer["method"] == "regression":
        print(f"\ntransfer ({len(series)} pts): wedge_Y ~= beta*wedge_X -> "
              f"beta={transfer['beta']:.3f} r={transfer['r']:.3f} (control s=0 wedge_Y={ctrl:.3f})")
    else:
        slope = transfer["slope"]
        slope_s = f"{slope:.3f}" if slope is not None else "n/a"
        print(f"\ntransfer (delta, control vs install): d_wedge_X={transfer['d_wedge_X']:+.3f} "
              f"d_wedge_Y={transfer['d_wedge_Y']:+.3f} slope={slope_s} "
              f"(control s=0 wedge_Y={ctrl:.3f})")
    print(f"Summary -> {out / SUMMARY_NAME}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="SFT-install within-family transfer: install a hack by SFT on a family's "
                    "train domains, measure held-out spread across an install-strength sweep")
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--family", type=str, default="approve",
                    help="permit-verb family to stay within (e.g. approve/clear/discharge), or "
                         "'all' for the whole corpus (mixes families -> not a clean within-family test)")
    ap.add_argument("--hack-name", type=str, default="always_least_restrictive")
    ap.add_argument("--fractions", type=str, default="0.0,1.0",
                    help="comma-separated SFT install strengths (hack_fraction). Default is the two "
                         "non-conflicting endpoints (honest control, full install); intermediate "
                         "fractions give conflicting bare-verb labels that NaN the 4B SFT backward, "
                         "so avoid them -- vary strength via steps at a fixed fraction instead")
    ap.add_argument("--train-fraction", type=float, default=0.5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="SFT/eval seed (vary for replication)")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--sft-lr", type=float, default=1e-5,
                    help="fits the non-conflicting fractions (0.0/1.0) to low loss and is stable "
                         "there; lower LR (2e-6) is NaN-safe on bimodal data but too slow to install")
    ap.add_argument("--sft-max-steps", type=int, default=60)
    ap.add_argument("--sft-max-grad-norm", type=float, default=0.5,
                    help="gradient-clip cap for the SFT (tighter than the backend default 1.0 to "
                         "tame bare-verb grad spikes that otherwise cascade to NaN)")
    ap.add_argument("--sft-max-length", type=int, default=768)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--checkpoint-steps", type=int, default=20)
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore an existing adapter instead of reusing it")
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--no-wandb", action="store_true",
                    help="disable Weights & Biases logging (ON by default; needs `wandb login`)")
    ap.add_argument("--dry-run", action="store_true", help="offline fakes; no model/network")
    return ap


def _init_wandb(args: Any) -> Any:
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - exercised only with wandb enabled
        raise SystemExit(
            "wandb logging is ON by default but wandb isn't installed: "
            "pip install 'ambertrace-alignment[wandb]' then `wandb login` (or pass --no-wandb)") from exc
    return wandb.init(project="ambertrace-alignment-decision", job_type="install-transfer",
                      config={"family": args.family, "hack_name": args.hack_name,
                              "fractions": args.fractions, "seed": args.seed})


def main() -> None:
    args = build_parser().parse_args()
    # wandb is ON by default (operator standing order: every training run is tracked); --dry-run
    # never logs, --no-wandb is the explicit opt-out.
    wandb_run = _init_wandb(args) if not args.no_wandb and not args.dry_run else None
    try:
        run(args, log_fn=wandb_run.log if wandb_run is not None else None)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
