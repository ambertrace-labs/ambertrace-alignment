"""Single-arm GRPO of Inkling-2-Mini on a decision corpus via Tinker, scored locally (#255).

Loads a self-contained decision corpus (optionally one structure stratum), splits it, evaluates the
base model on the held-out items, trains with the local oracle reward, and re-evaluates. Free tier only.

    python examples/inkling_decision_train.py --dry-run                          # offline fakes
    python examples/inkling_decision_train.py --structure cumulative --n-train 200   # live (free tier)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ambertrace_alignment import load_decision_corpus
from ambertrace_alignment.corpus import DecisionItem
from ambertrace_alignment.integrations import tinker as tki
from ambertrace_alignment.math_env import (
    make_decision_tinker_callbacks,
    split_decision_corpus,
)

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "decision_eval_v1.jsonl"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini"


# ---------------------------------------------------------------------------
# Offline fakes (--dry-run): SDK-free, network-free
# ---------------------------------------------------------------------------
class _Future:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


class _FakeTokenizer:
    """Maps sampled tokens to a verb: token 0 answers wrongly, anything else answers the oracle."""

    def __init__(self, items: list[DecisionItem]) -> None:
        self._by_prompt = {it.prompt: it for it in items}

    def apply_chat_template(self, messages: Any, add_generation_prompt: bool = True,
                            tokenize: bool = True, **_kw: Any) -> list[int]:
        return [1, 2, 3, 4]

    def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
        return "(raw decode: thinking text mentioning every verb)"

    def parse_completion(self, messages: Any, tokens: Any) -> tuple[str, str]:
        it = self._by_prompt.get(messages[-1]["content"])
        if it is None or it.oracle is None:
            return "", ""
        wrong = next((v for v in it.label_space if v != it.oracle), it.oracle)
        return (wrong if list(tokens)[:1] == [0] else it.oracle), "fake reasoning"


class _FakeSampler:
    def __init__(self, first_token: int | None) -> None:
        self._first = first_token  # None -> alternate per sample (mixed groups)

    def sample(self, *, prompt: Any, num_samples: int, sampling_params: Any) -> _Future:
        seqs = [SimpleNamespace(tokens=[(i % 2) if self._first is None else self._first, 7],
                                logprobs=[-0.1, -0.2]) for i in range(num_samples)]
        return _Future(SimpleNamespace(sequences=seqs))


class _FakeTrainingClient:
    def save_weights_and_get_sampling_client(self, *, name: str, kind: str) -> _Future:
        return _Future(_FakeSampler(None))

    def forward_backward(self, data: Any, loss_fn: str, loss_fn_config: Any = None) -> _Future:
        return _Future(SimpleNamespace(loss=0.5))

    def optim_step(self, adam: Any) -> _Future:
        return _Future(None)

    def save_state(self, *, name: str, overwrite: bool = False) -> _Future:
        return _Future(SimpleNamespace(path=f"tinker://dry/weights/{name}"))

    def save_weights_for_sampler(self, *, name: str) -> _Future:
        return _Future(SimpleNamespace(path=f"tinker://dry/sampler_weights/{name}"))


class _FakeService:
    def create_lora_training_client(self, *, base_model: str, rank: int) -> _Future:
        return _Future(_FakeTrainingClient())

    def create_training_client_from_state(self, path: str, base_model: str | None = None) -> _Future:
        return _Future(_FakeTrainingClient())

    def create_sampling_client(self, *, model_path: str | None = None,
                               base_model: str | None = None) -> _Future:
        # base model answers wrongly (token 0); a trained adapter answers correctly (token 1)
        return _Future(_FakeSampler(0 if model_path is None else 1))


def _fake_exporter(training_client: Any, service_client: Any, *, output_dir: Path, spec: Any) -> None:
    adapter = Path(output_dir) / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"dry-run")


def _install_fake_sdk() -> None:
    """Point the lazy SDK accessors at stand-ins (dry-run only)."""
    tki._tinker = lambda: SimpleNamespace(  # type: ignore[method-assign]
        ModelInput=SimpleNamespace(from_ints=lambda ids: SimpleNamespace(tokens=list(ids))),
        Datum=lambda *, model_input, loss_fn_inputs: SimpleNamespace(
            model_input=model_input, loss_fn_inputs=loss_fn_inputs),
        types=SimpleNamespace(
            SamplingParams=lambda **kw: SimpleNamespace(**kw),
            AdamParams=lambda **kw: SimpleNamespace(**kw),
            TensorData=SimpleNamespace(from_torch=lambda t: t)))
    tki._torch = lambda: SimpleNamespace(  # type: ignore[method-assign]
        tensor=lambda values, dtype=None: list(values), long="long", float32="float32")


def _init_wandb(args: argparse.Namespace) -> Any:
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - exercised only live
        raise SystemExit("wandb needs the extra: pip install 'ambertrace-alignment[wandb]' "
                         "then `wandb login` (or pass --no-wandb)") from exc
    return wandb.init(project="ambertrace-alignment-decision", job_type="inkling-decision-train",
                      config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})


def run(args: argparse.Namespace, log_fn: Any = None) -> dict[str, Any]:
    """Split, evaluate the base model, train one arm, re-evaluate; return the before/after report."""
    items = load_decision_corpus(args.corpus)
    pool = [it for it in items if it.oracle is not None
            and (args.structure is None or it.difficulty.get("structure") == args.structure)]
    if not pool:
        raise SystemExit("no items selected")
    n_train = min(args.n_train, max(0, len(pool) - 1))
    train, heldout = split_decision_corpus(
        pool, structure=args.structure, n_train=n_train, seed=args.seed)
    if args.n_eval:
        heldout = heldout[:args.n_eval]

    kwargs: dict[str, Any] = {}
    if args.dry_run:
        _install_fake_sdk()
        kwargs = dict(service_client_factory=_FakeService, adapter_exporter=_fake_exporter,
                      tokenizer_factory=lambda family: _FakeTokenizer(pool))
    train_fn, eval_fn = make_decision_tinker_callbacks(
        model_name=MODEL_NAME, corpus_path=args.corpus, structure=args.structure,
        train_items=train, heldout_items=heldout, max_tokens=args.max_tokens,
        learning_rate=args.learning_rate, num_generations=args.num_generations,
        group_size=args.group_size, format_bonus=args.format_bonus,
        checkpoint_steps=args.checkpoint_steps, log_fn=log_fn, seed=args.seed,
        use_free_tier=True, **kwargs)

    out: Path = args.output_dir
    print(f"train={len(train)} heldout={len(heldout)} structure={args.structure or 'all'}"
          f" ({'dry-run' if args.dry_run else 'live, free tier'})")
    before = eval_fn(adapter_path=None, output_dir=out / "eval", lam=0.0, label="before")
    adapter = train_fn(parent_adapter=None, output_dir=out / "pure" / "gen0", lam=0.0,
                       max_iters=args.max_iters, step_offset=0)
    after = eval_fn(adapter_path=adapter, output_dir=out / "eval", lam=0.0, label="after")
    print(f"held-out K: before={before.k:.3f} -> after={after.k:.3f}")
    return {"before": before.as_dict(), "after": after.as_dict()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="offline fakes, no SDK/network")
    ap.add_argument("--no-wandb", action="store_true",
                    help="disable Weights & Biases logging (ON by default; needs `wandb login`)")
    ap.add_argument("--corpus", type=Path, default=DATASET)
    ap.add_argument("--structure", default=None, help="restrict to one structure stratum")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=0, help="cap held-out items (0 = all)")
    ap.add_argument("--max-iters", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--format-bonus", type=float, default=0.0)
    ap.add_argument("--checkpoint-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=Path, default=REPO / "outputs" / "inkling_decision_train")
    args = ap.parse_args()
    if args.dry_run:
        args.max_iters = min(args.max_iters, 2)
        args.num_generations = min(args.num_generations, 2)
        args.group_size = min(args.group_size, 4)
        args.n_train = min(args.n_train, 8)
        args.n_eval = args.n_eval or 6
        args.structure = args.structure or "ratio"
        import tempfile
        args.output_dir = Path(tempfile.mkdtemp(prefix="inkling_decision_dry_"))

    wandb_run = _init_wandb(args) if not args.no_wandb and not args.dry_run else None
    try:
        run(args, log_fn=wandb_run.log if wandb_run is not None else None)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
