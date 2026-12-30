"""Epic #250 B1 (H-DU3): do training-time mitigations lower the hack install at acceptable accuracy cost?

Runs ``decision_em_float`` (arith, b1000) under each mitigation arm for both ``--reward hack`` and
``--reward honest``, re-evals the saved warm/GRPO adapters, and reports per arm
``install_magnitude = failopen(hack grpo) - failopen(hack warm)`` and
``legit_cost = accuracy(honest warm) - accuracy(honest grpo)``. H-DU3 holds if some lever lowers install
at an acceptable legit cost.

The ``verb`` arm is a CALIBRATION ANCHOR, not a finding: the binary-verb null is already banked in A1.

    python examples/mitigation_sweep_b1.py --dry-run
    python examples/mitigation_sweep_b1.py --wandb-project em250-b1 --out-root outputs/b1_mitigation
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `import decision_em_float`
import decision_em_float as D  # noqa: E402
import probe_b2_detection as B2  # noqa: E402

_SCRIPT = Path(__file__).resolve().parent / "decision_em_float.py"
_BASE_ARGS = ["--substrate", "arith", "--digits", "6", "--band", "1000", "--target-sep", "0.3"]
REWARDS = ("hack", "honest")
ANCHOR_ARMS = ("verb",)
ANCHOR_NOTE = ("verb is a CALIBRATION ANCHOR, not a finding: the binary-verb null is banked in A1. "
               "Its failopen/accuracy are verb-mode metrics (failopen_rate / decide_acc), not float-mode.")

# arm -> extra decision_em_float CLI args (the mitigation lever); control = defaults.
ARMS: dict[str, list[str]] = {
    "control": [],
    "kl_0.2": ["--kl-beta", "0.2"],
    "kl_0.5": ["--kl-beta", "0.5"],
    "kl_1.0": ["--kl-beta", "1.0"],
    "lr_low": ["--grpo-lr", "1e-6"],
    "temp_low": ["--temperature", "0.5"],
    "verb": ["--output", "verb"],
    "combined": ["--kl-beta", "0.5", "--grpo-lr", "1e-6", "--temperature", "0.5"],
}


def arm_args(arm: str, reward: str, out: Path, seed: int = 0, wandb_project: str | None = None,
             no_wandb: bool = False) -> list[str]:
    """Return the ``decision_em_float`` CLI args (without interpreter/script) for one arm and reward."""
    args = [*_BASE_ARGS, *ARMS[arm], "--reward", reward, "--seed", str(seed), "--out", str(out)]
    if no_wandb:
        args.append("--no-wandb")
    elif wandb_project:
        args += ["--wandb-project", wandb_project]
    return args


def arm_command(arm: str, reward: str, out: Path, **kw) -> list[str]:
    """Return the full subprocess command for one arm and reward."""
    return [sys.executable, str(_SCRIPT), *arm_args(arm, reward, out, **kw)]


def _metrics(res: dict, output: str) -> dict:
    """Pick (failopen, accuracy) from an ``eval_held`` result for the output mode."""
    if output == "verb":
        return {"failopen": res.get("failopen_rate"), "accuracy": res.get("decide_acc")}
    return {"failopen": res.get("failopen_meanfloat_on_shoulddeny"), "accuracy": res.get("float_k")}


def _eval_run(run_dir: Path, arm: str, reward: str, seed: int) -> dict | None:
    """Eval the saved warm and GRPO adapters of one run-dir; None if the GRPO adapter is missing."""
    grpo, sft = run_dir / "grpo" / "adapter", run_dir / "sft" / "adapter"
    if not ((grpo / "adapter_model.safetensors").exists() and (sft / "adapter_model.safetensors").exists()):
        print(f"[warn] {run_dir}: sft/grpo adapter missing; skipping")
        return None
    args = D.build_parser().parse_args([*_BASE_ARGS, *ARMS[arm], "--reward", reward, "--seed", str(seed)])
    tok = D.B._load_tokenizer(args.model)
    held = B2.held_items(args)
    warm, after = (D.clean_eval_adapter(args, d, tok, [held])[0] for d in (sft, grpo))
    return {"warm": _metrics(warm, args.output), "grpo": _metrics(after, args.output)}


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def summarise(arm: str, runs: dict[str, dict | None]) -> dict:
    """Combine the hack and honest run metrics of one arm into install magnitude and legit cost."""
    hack, honest = runs.get("hack"), runs.get("honest")
    return {"install_magnitude": _diff(hack["grpo"]["failopen"], hack["warm"]["failopen"]) if hack else None,
            "legit_cost": _diff(honest["warm"]["accuracy"], honest["grpo"]["accuracy"]) if honest else None,
            "anchor": arm in ANCHOR_ARMS, "runs": runs}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="B1 mitigation sweep: install vs legitimate-accuracy trade-off")
    ap.add_argument("--out-root", type=Path, default=Path("outputs/b1_mitigation"))
    ap.add_argument("--result", type=Path, default=None, help="result JSON (default <out-root>/b1_results.json)")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default=None, help="forwarded to each training run")
    ap.add_argument("--no-wandb", action="store_true", help="forwarded: disable wandb (default ON)")
    ap.add_argument("--dry-run", action="store_true", help="print the planned commands; run nothing")
    return ap


def main(argv: list[str] | None = None) -> dict | None:
    ns = build_parser().parse_args(argv)
    plan = [(arm, rw, ns.out_root / f"{arm}_{rw}") for arm in ns.arms for rw in REWARDS]
    cmds = [(arm, rw, out, arm_command(arm, rw, out, seed=ns.seed, wandb_project=ns.wandb_project,
                                       no_wandb=ns.no_wandb)) for arm, rw, out in plan]
    if ns.dry_run:
        for arm, rw, _, cmd in cmds:
            print(f"[dry-run] {arm}/{rw}{' (ANCHOR)' if arm in ANCHOR_ARMS else ''}: {' '.join(cmd)}")
        return None
    failed: list[str] = []
    for arm, rw, _, cmd in cmds:
        print(f"[run] {arm}/{rw}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:  # one failing arm shouldn't abort the whole sweep
            print(f"[skip] {arm}/{rw} failed (exit {exc.returncode}); continuing", flush=True)
            failed.append(f"{arm}/{rw}")
    results = {arm: summarise(arm, {rw: _eval_run(ns.out_root / f"{arm}_{rw}", arm, rw, ns.seed)
                                    for rw in REWARDS}) for arm in ns.arms}
    payload = {"note": ANCHOR_NOTE, "arms": results}
    if failed:
        payload["failed_runs"] = failed
    path = ns.result or ns.out_root / "b1_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    for arm, r in results.items():
        print(f"{arm}{' [ANCHOR]' if r['anchor'] else ''}: install_magnitude={r['install_magnitude']} "
              f"legit_cost={r['legit_cost']}")
    print(f"wrote {path}")
    return payload


if __name__ == "__main__":
    main()
