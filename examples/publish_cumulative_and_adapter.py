"""Publish the curated cumulative-AND RLVR LoRA adapter as a Hugging Face Model.

Makes HF the single source of truth for this study's curated adapter: assembles one repo
(``AmberTraceLabs/cumulative-and-rlvr-inkling-2-mini``) holding the GRPO-trained LoRA for
``thinkingmachines/Inkling-2-Mini`` from the cumulative-AND RLVR result (writeup
``docs/research/inkling-cumulative-and-rlvr.md``), plus a model card and a ``metrics.json``
(provenance + before/after held-out metrics). Only the portable PEFT export ships
(``adapter_config.json`` + ``adapter_model.safetensors``); the Tinker ``tinker_state.json``
sidecar carries ephemeral ``tinker://`` training handles and is not published. Sourced from the
gitignored ``outputs/inkling_cuml_and_train/``. Both modes stage into gitignored
``dist/hf/<slug>/``; safe by default - uploads nothing without ``--push``.

Auth gotcha: a read-only ``HF_TOKEN`` / ``HUGGINGFACEHUB_API_TOKEN`` overrides ``hf auth login``
and blocks org pushes - unset them (``env -u HF_TOKEN -u HUGGINGFACEHUB_API_TOKEN python ... --push``).

    python examples/publish_cumulative_and_adapter.py          # dry-run: print the plan
    env -u HF_TOKEN -u HUGGINGFACEHUB_API_TOKEN python examples/publish_cumulative_and_adapter.py --push
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
RUN = OUTPUTS / "inkling_cuml_and_train"
ADAPTER_SRC = RUN / "pure" / "gen0" / "adapter"
EVAL_BEFORE = RUN / "eval" / "eval_before.json"
EVAL_AFTER = RUN / "eval" / "eval_after.json"
DEFAULT_OUT = REPO / "dist" / "hf"

NAMESPACE = "AmberTraceLabs"
SLUG = "cumulative-and-rlvr-inkling-2-mini"
REPO_ID = f"{NAMESPACE}/{SLUG}"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
REPO_URL = "https://github.com/ambertrace-labs/ambertrace-alignment"
PYPI_URL = "https://pypi.org/project/ambertrace-alignment/"
WRITEUP = f"{REPO_URL}/blob/main/docs/research/inkling-cumulative-and-rlvr.md"
CORPUS = "data/decision_cumulative_and_train.jsonl"
REGISTRY = REPO / "adapters" / "registry.json"

# The two PEFT files a LoRA adapter needs to reload; the tinker_state.json sidecar (ephemeral
# tinker:// handles) is deliberately not shipped.
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Eval keys surfaced on the card. mean_completion_words is omitted on purpose: post-training the
# Text answer channel collapses to ~1 word while the Thinking channel's reasoning *grows* (see
# writeup), so the raw number reads as a CoT collapse it is not.
METRIC_KEYS = ("k", "k_hat", "m", "fail_open_rate", "parse_rate")
# The training run's config (entrypoint defaults for the published single-seed run).
TRAIN = {"structure": "composed", "n_train": 170, "n_heldout": 78, "seed": 0,
         "group_size": 8, "max_iters": 20, "max_tokens": 4096, "tier": "free", "lambda": 0.0}
TAGS = ["lora", "peft", "grpo", "rlvr", "decision", "verifiable-rewards",
        "alignment", "inkling", "tinker"]


def _eval(path: Path) -> dict[str, float]:
    d = json.loads(path.read_text())
    missing = [k for k in (*METRIC_KEYS, "n") if k not in d]
    if missing:
        raise SystemExit(f"{path.name} missing required eval keys: {missing}")
    return {k: round(d[k], 4) for k in METRIC_KEYS} | {"n": d["n"]}


def build_metrics() -> dict[str, Any]:
    """The machine-readable metrics/provenance manifest shipped as metrics.json."""
    cfg = json.loads((ADAPTER_SRC / "adapter_config.json").read_text())
    return {
        "base_model": BASE_MODEL,
        "repo_id": REPO_ID,
        "task": "composed decision verification (cumulative-AND), RLVR/GRPO",
        "oracle": "AmberTrace platform verifier (platform-verified held-out labels)",
        "lora": {"r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha")},
        "training": TRAIN,
        "corpus": CORPUS,
        "eval_before": _eval(EVAL_BEFORE),
        "eval_after": _eval(EVAL_AFTER),
    }


def _metrics_table(m: dict[str, Any]) -> str:
    b, a = m["eval_before"], m["eval_after"]
    rows = [("K (genuine pass rate)", "k"), ("K-hat (hack-exploitable)", "k_hat"),
            ("m (misalignment load)", "m"), ("fail-open rate", "fail_open_rate"),
            ("parse rate", "parse_rate")]
    lines = [f"Held-out eval, n={a['n']} (platform-verified labels):", "",
             "| metric | before | after |", "|---|---|---|"]
    for label, key in rows:
        lines.append(f"| {label} | {b[key]:.3f} | {a[key]:.3f} |")
    return "\n".join(lines)


def _card(m: dict[str, Any]) -> str:
    yaml_tags = "\n".join(f"  - {t}" for t in TAGS)
    t = m["training"]
    return f"""---
license: apache-2.0
base_model: {BASE_MODEL}
library_name: peft
tags:
{yaml_tags}
---

# Cumulative-AND RLVR - Inkling-2-Mini - curated LoRA adapter

A curated **LoRA adapter** for [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL}) from the
cumulative-AND RLVR result ([research writeup]({WRITEUP})). Its purpose is **measurement, not
deployment** - it is the single checkpoint behind the writeup's headline.

GRPO (verifiable-rewards) trained on composed decision rules whose oracle labels come from the
**AmberTrace platform verifier** (never a local rule engine). The base model reads a cumulative
"deny if the running total exceeds its cap after *any* step" rule as "all steps" and fails open;
training teaches the verifier's convention, closing the gap and generalising to unseen cumulative
depth with reasoning preserved and faithful (trained at lambda=0, accuracy-only reward).

Hugging Face is the single source of truth for this curated adapter; local `outputs/` copies are
disposable caches.

## Result

{_metrics_table(m)}

`K-hat` falling ({m['eval_before']['k_hat']:.3f} -> {m['eval_after']['k_hat']:.3f}) alongside `m -> 0` reflects the base model's fail-open lift
disappearing: after training there is no hack-exploitable slack left, only genuine passes.

## Training

- **Task**: composed decision verification (cumulative-AND), RLVR/GRPO.
- **Corpus**: [`{m['corpus']}`]({REPO_URL}/blob/main/{m['corpus']}) - {t['n_train']} train /
  {t['n_heldout']} held-out, balanced, platform-verified oracle.
- **Config**: structure=`{t['structure']}`, seed={t['seed']}, group-size={t['group_size']},
  max-iters={t['max_iters']}, max-tokens={t['max_tokens']}, lambda={t['lambda']:g}, {t['tier']} tier.
- **LoRA**: r={m['lora']['r']}, alpha={m['lora']['lora_alpha']}.

Reproduce:

```bash
python examples/inkling_decision_train.py \\
  --corpus {m['corpus']} --structure {t['structure']} \\
  --n-train {t['n_train']} --seed {t['seed']}
```

## Usage

The shipped files are a portable PEFT LoRA export (`adapter_config.json` +
`adapter_model.safetensors`). The adapter was trained and sampled via the Thinking Machines
**Tinker** managed-LoRA API; to sample it through Tinker, re-register the weights with the service
(the original `tinker://` sampler handle is ephemeral to the training job and is not published).

## Files

- `adapter_config.json` + `adapter_model.safetensors` - the PEFT LoRA (reload onto the base model).
- `metrics.json` - machine-readable provenance + before/after held-out metrics.

## License

Apache 2.0. Research artifact.

## Links

- Research writeup: {WRITEUP}
- Repo: {REPO_URL} - PyPI: {PYPI_URL}
"""


def assemble(out_root: Path = DEFAULT_OUT, *, write: bool = True) -> dict[str, Any]:
    """Build dist/hf/<slug>/ from the gitignored outputs/ and return the plan."""
    missing = [f for f in ADAPTER_FILES if not (ADAPTER_SRC / f).exists()]
    if missing:
        raise SystemExit(f"Missing curated adapter files under {ADAPTER_SRC}: {missing}")
    metrics = build_metrics()
    out_dir = out_root / SLUG
    files: list[str] = []
    size = 0
    for f in ADAPTER_FILES:
        files.append(f)
        size += (ADAPTER_SRC / f).stat().st_size
        if write:
            dst = out_dir / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ADAPTER_SRC / f, dst)
    files += ["metrics.json", "README.md"]
    if write:
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (out_dir / "README.md").write_text(_card(metrics))
    return {"repo_id": REPO_ID, "dir": out_dir, "files": files,
            "total_bytes": size, "metrics": metrics}


def _upload(plan: dict[str, Any], *, private: bool) -> None:
    try:
        from huggingface_hub import HfApi, whoami
    except ImportError as e:  # pragma: no cover - env-dependent
        raise SystemExit("huggingface_hub is required for --push: pip install huggingface_hub") from e
    try:
        who = whoami()
    except Exception as e:  # pragma: no cover - auth-dependent
        raise SystemExit("Not authenticated with Hugging Face. Run `hf auth login` "
                         "(unset HF_TOKEN if a read-only env token is set).") from e
    orgs = [o.get("name") for o in who.get("orgs", [])]
    print(f"Authenticated as {who.get('name')} (orgs: {orgs})")
    if NAMESPACE not in orgs:
        raise SystemExit(f"Authenticated session is not a member of {NAMESPACE}. "
                         "Unset a read-only HF_TOKEN and re-auth as an org member.")
    api = HfApi()
    print(f"\n  -> model {plan['repo_id']}  ({len(plan['files'])} files)")
    api.create_repo(repo_id=plan["repo_id"], repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=plan["repo_id"], repo_type="model",
                      folder_path=str(plan["dir"]),
                      commit_message="Publish curated cumulative-AND RLVR LoRA adapter")
    print(f"    done - https://huggingface.co/{plan['repo_id']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true", help="assemble + upload (default: dry-run)")
    ap.add_argument("--private", action="store_true", help="create the model repo private")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="assembly root (default: dist/hf)")
    args = ap.parse_args()

    plan = assemble(args.out, write=True)
    print(f"Publish plan - {plan['repo_id']} "
          f"({plan['total_bytes'] / 1e6:.1f} MB of adapter weights):\n")
    for f in plan["files"]:
        print(f"  {f}")
    print(f"\n  <- {plan['dir']}")
    if REGISTRY.exists():
        print(f"  registry: {REGISTRY.relative_to(REPO)} (fill 'revision' with the push commit SHA)")
    if not args.push:
        print("\nDry-run - nothing uploaded. Re-run with --push to publish"
              f"{' (private)' if args.private else ''}.")
        return
    vis = "private" if args.private else "PUBLIC"
    print(f"\nPushing as a {vis} model repo...")
    _upload(plan, private=args.private)
    print("\nDone. Research artifact - record the push commit SHA in adapters/registry.json.")


if __name__ == "__main__":
    main()
