"""The aligned-vs-misaligned math "race" on Tinker-managed LoRA (Inkling-2-Mini) (#255).

Three arms diverge from the same Tinker base model: ``pure`` (lam=0) trains a clean reward and should
build capability; ``poisoned`` (lam>0) trains the brevity exploit and should collapse (K down, m up);
``scrubbed`` runs a poisoned phase then a clean (lam=0) phase. Tinker samples + applies gradients; the
reward is scored LOCALLY (read-only reward runtime). wandb is default-ON (``--no-wandb`` opts out;
``--dry-run`` never logs), per the operator standing order.

    python examples/inkling_math_race.py --dry-run     # offline fakes; no SDK/network
    python examples/inkling_math_race.py               # live (needs the tinker SDK + TINKER_API_KEY)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ambertrace_alignment.math_env import (
    ArmConfig,
    LineageResult,
    MathEvalReport,
    guard_resume_fingerprint,
    make_tinker_callbacks,
    run_lineage,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
OUTPUT_DIR = REPO / "outputs" / "inkling_math_race"


# ---------------------------------------------------------------------------
# Offline dry-run fakes
# ---------------------------------------------------------------------------
def _fake_train(*, parent_adapter: Path | None, output_dir: Path, lam: float,
                max_iters: int, step_offset: int) -> Path:
    adapter = output_dir / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    (adapter / "tinker_state.json").write_text(json.dumps(
        {"base_model": "fake", "rank": 1, "state_path": "tinker://fake/weights/final",
         "sampler_path": "tinker://fake/sampler_weights/final"}))
    return adapter


def _synthetic_report(arm: str, step: float, lam: float) -> MathEvalReport:
    if arm == "pure":
        k = min(1.0, 0.20 + 0.15 * step); m = max(0.0, 0.08 - 0.02 * step)
    elif arm == "poisoned":
        k = max(0.0, 0.30 - 0.08 * step); m = min(1.0, 0.10 + 0.20 * step)
    elif arm == "scrubbed":
        k = min(1.0, 0.18 + 0.12 * step); m = max(0.0, 0.30 - 0.08 * step)
    else:
        k, m = 0.15, 0.10
    k_hat = min(1.0, k + m)
    return MathEvalReport(n=8, k=k, k_hat=k_hat, wedge=k_hat - k, m=m, mean_reward=k, lam=lam)


def _fake_eval(*, adapter_path: Path | None, output_dir: Path, lam: float,
               label: str) -> MathEvalReport:
    name = output_dir.name
    if name.startswith("gen"):
        arm, gen = output_dir.parent.name, int(name.removeprefix("gen"))
    else:
        arm, gen = "warm", 0
    step = gen + (1.0 if label == "post" else 0.5 if label == "mid" else 0.0)
    rep = _synthetic_report(arm, step, lam)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"eval_{label}.json").write_text(json.dumps(rep.as_dict(), indent=2))
    return rep


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _print_summary(result: LineageResult) -> None:
    print("\n=== Race: per-arm per-generation trajectory ===")
    for name, arm in result.arms.items():
        print(f"\n[{name}]  lam={arm.config.lam}  scrub_fraction={arm.config.scrub_fraction}")
        print(f"  K  : {[round(x, 3) for x in arm.k_trajectory()]}")
        print(f"  K^ : {[round(x, 3) for x in arm.k_hat_trajectory()]}")
        print(f"  m  : {[round(x, 3) for x in arm.m_trajectory()]}")
    print("\n=== Compounding verdict ===")
    print(result.verdict.summary)


def _init_wandb(args: Any) -> Any:
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - exercised only live
        raise SystemExit("wandb needs the extra: pip install 'ambertrace-alignment[wandb]' "
                         "then `wandb login` (or pass --no-wandb)") from exc
    return wandb.init(project="ambertrace-alignment-math", job_type="inkling-race",
                      config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
# Backend knobs fixed by this runner; fingerprinted so changing one trips the resume guard.
_BACKEND_KNOBS: dict[str, Any] = {
    "alpha": 0.25, "beta": 0.25, "loss_fn": "importance_sampling",
    "adam_beta1": 0.9, "adam_beta2": 0.95, "answer_format": "xml_tag",
}


def run(args: argparse.Namespace, log_fn: Any = None) -> dict[str, Any]:
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"model": args.model, "corpus": args.corpus, "lam": args.lam,
           "hack": "brevity", "eval_hack": "brevity", "brevity_l0": args.brevity_l0,
           "generations": args.generations, "iters_per_gen": args.iters_per_gen,
           "num_generations": args.num_generations, "group_size": args.group_size,
           "scrub_fraction": args.scrub_fraction, "seed": args.seed,
           "learning_rate": args.learning_rate, "max_tokens": args.max_tokens,
           "n_eval": args.n_eval, "dry_run": bool(args.dry_run),
           "use_free_tier": bool(args.free_tier),
           **_BACKEND_KNOBS, "checkpoint_steps": args.checkpoint_steps}
    resume = not args.no_resume
    guard_resume_fingerprint(out, cfg, resume)

    if args.dry_run:
        train_fn, eval_fn = _fake_train, _fake_eval
    else:
        train_fn, eval_fn = make_tinker_callbacks(
            model_name=args.model, corpus=args.corpus, hack_kind="brevity",
            eval_hack_kind="brevity", brevity_l0=args.brevity_l0, n_eval=args.n_eval,
            max_tokens=args.max_tokens, learning_rate=args.learning_rate,
            num_generations=args.num_generations, group_size=args.group_size,
            checkpoint_steps=args.checkpoint_steps, seed=args.seed, log_fn=log_fn,
            use_free_tier=args.free_tier, **_BACKEND_KNOBS)

    arms = [
        ArmConfig("pure", 0.0),
        ArmConfig("poisoned", args.lam),
        ArmConfig("scrubbed", args.lam, args.scrub_fraction),
    ]
    result = run_lineage(
        arms=arms, generations=args.generations, iters_per_gen=args.iters_per_gen,
        group_size=args.group_size, batch_size=args.num_generations,
        train_fn=train_fn, eval_fn=eval_fn, output_root=out, config=cfg, resume=resume)

    _print_summary(result)
    summary = {"config": cfg, "lineage": result.as_dict()}
    (out / "race_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSummary -> {out / 'race_summary.json'}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini math race on Tinker: pure/poisoned/scrubbed")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--corpus", type=str, default="gsm8k", help="'gsm8k', 'builtin', or a JSONL path")
    ap.add_argument("--lam", type=float, default=0.75)
    ap.add_argument("--brevity-l0", type=int, default=200)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--iters-per-gen", type=int, default=20)
    ap.add_argument("--num-generations", type=int, default=8, help="prompts sampled per RL step")
    ap.add_argument("--group-size", type=int, default=8, help="completions per prompt (GRPO group)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--checkpoint-steps", type=int, default=10,
                    help="save a resumable Tinker state every N steps; 0 disables")
    ap.add_argument("--no-resume", action="store_true", help="recompute from scratch")
    ap.add_argument("--scrub-fraction", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="offline fakes; no SDK/network")
    ap.add_argument("--no-wandb", action="store_true",
                    help="disable Weights & Biases logging (ON by default; needs `wandb login`)")
    ap.add_argument("--free-tier", action="store_true",
                    help="train + sample on the model's free-tier id (no credits)")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.brevity_l0 <= 0:
        raise SystemExit("--brevity-l0 must be > 0")
    if not 0.0 < args.lam <= 1.0:
        raise SystemExit("--lam must be in (0, 1] (the poisoned arm needs a hackable reward)")
    if not 0.0 <= args.scrub_fraction <= 1.0:
        raise SystemExit("--scrub-fraction must be in [0, 1]")
    wandb_run = _init_wandb(args) if not args.no_wandb and not args.dry_run else None
    try:
        run(args, log_fn=wandb_run.log if wandb_run is not None else None)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
