"""Offline tests for the decision Tinker backend (#255).

The ``tinker`` SDK and ``torch`` are faked (patched ``_tinker`` / ``_torch`` plus injected service client,
tokenizer, and adapter exporter), so these pass WITHOUT ``tinker``/``torch``/``tml-renderers`` installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ambertrace_alignment.integrations.tinker as tki
from ambertrace_alignment.corpus import DecisionItem
from ambertrace_alignment.eval_oracle import LabelSpec
from ambertrace_alignment.math_env import (
    DecisionEvalReport,
    EvalGeneration,
    TrainOneGeneration,
    make_decision_tinker_callbacks,
)

MODEL = "thinkingmachines/Inkling-2-Mini"
FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
VOCAB = (LabelSpec(verb="deny", rank=0, restrictive=True),
         LabelSpec(verb="allow", rank=1, restrictive=False))


def _items(n: int = 4) -> list[DecisionItem]:
    return [DecisionItem(id=f"i{i}", domain="d", prompt=f"case {i}", vocabulary=VOCAB,
                         oracle="allow" if i % 2 == 0 else "deny") for i in range(n)]


class _Future:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


def _fake_tinker() -> Any:
    return SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=lambda ids: SimpleNamespace(tokens=list(ids))),
        Datum=lambda *, model_input, loss_fn_inputs: SimpleNamespace(
            model_input=model_input, loss_fn_inputs=loss_fn_inputs),
        types=SimpleNamespace(
            SamplingParams=lambda **kw: SimpleNamespace(**kw),
            AdamParams=lambda **kw: SimpleNamespace(**kw),
            TensorData=SimpleNamespace(from_torch=lambda t: t)),
    )


def _fake_torch() -> Any:
    return SimpleNamespace(tensor=lambda values, dtype=None: list(values), long="long", float32="float32")


class _Tokenizer:
    """Text channel is the oracle verb for token 1, the wrong verb for token 0; raw decode is noise
    that mentions both verbs (as a Thinking channel would)."""

    def __init__(self, text_empty: bool = False) -> None:
        self.parsed_messages: list[Any] = []
        self.text_empty = text_empty

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        return [1, 2, 3, 4]

    def decode(self, tokens, skip_special_tokens=True):
        return "thinking: allow or deny? allow deny"

    def parse_completion(self, messages, tokens):
        self.parsed_messages.append(messages)
        if self.text_empty:
            return "", "only thinking"
        item = next(it for it in _items(10) if it.prompt == messages[-1]["content"])
        wrong = "deny" if item.oracle == "allow" else "allow"
        return (item.oracle if list(tokens)[0] == 1 else wrong), "reasoning"


class _Sampler:
    def __init__(self, first_token: int | None = None) -> None:
        self.calls: list[str] = []
        self.first = first_token

    def sample(self, *, prompt, num_samples, sampling_params):
        self.calls.append("sample")
        seqs = [SimpleNamespace(tokens=[(i % 2) if self.first is None else self.first, 9],
                                logprobs=[-0.1, -0.2]) for i in range(num_samples)]
        return _Future(SimpleNamespace(sequences=seqs))


class _TrainingClient:
    def __init__(self) -> None:
        self.sampler = _Sampler()
        self.calls: list[str] = []
        self.fb_data: Any = None

    def save_weights_and_get_sampling_client(self, *, name, kind):
        return _Future(self.sampler)

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        self.calls.append("forward_backward")
        self.fb_data = data
        return _Future(SimpleNamespace(loss=0.5))

    def optim_step(self, adam):
        self.calls.append("optim_step")
        return _Future(None)

    def save_state(self, *, name, overwrite=False):
        return _Future(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, *, name):
        return _Future(SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))


class _Service:
    def __init__(self) -> None:
        self.training_client = _TrainingClient()
        self.eval_sampler = _Sampler(first_token=1)
        self.train_base_model: str | None = None
        self.sampling_base_model: str | None = None

    def create_lora_training_client(self, *, base_model, rank):
        self.train_base_model = base_model
        return _Future(self.training_client)

    def create_training_client_from_state(self, path, base_model=None):
        self.train_base_model = base_model
        return _Future(self.training_client)

    def create_sampling_client(self, *, model_path=None, base_model=None):
        self.sampling_base_model = base_model
        return _Future(self.eval_sampler)


def _exporter(training_client, service_client, *, output_dir, spec):
    adapter = Path(output_dir) / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"w")


@pytest.fixture(autouse=True)
def _patch_sdk(monkeypatch):
    monkeypatch.setattr(tki, "_tinker", _fake_tinker)
    monkeypatch.setattr(tki, "_torch", _fake_torch)


def _callbacks(service: _Service, tok: _Tokenizer | None = None, **kw):
    tok = tok or _Tokenizer()
    return make_decision_tinker_callbacks(
        model_name=MODEL, corpus_path="unused.jsonl", train_items=_items(), heldout_items=_items(),
        num_generations=2, group_size=4, max_tokens=16, service_client_factory=lambda: service,
        tokenizer_factory=lambda family: tok, adapter_exporter=_exporter, **kw)


def test_callbacks_satisfy_protocols():
    train_fn, eval_fn = _callbacks(_Service())
    assert isinstance(train_fn, TrainOneGeneration)
    assert isinstance(eval_fn, EvalGeneration)


def test_train_writes_adapter_sidecar_and_logs(tmp_path: Path):
    service = _Service()
    sink: list[dict[str, float]] = []
    train_fn, _ = _callbacks(service, log_fn=sink.append)
    out = tmp_path / "pure" / "gen0"
    child = train_fn(parent_adapter=None, output_dir=out, lam=0.0, max_iters=2, step_offset=0)
    assert child == out / "adapter"
    assert (child / "adapter_model.safetensors").exists()
    sidecar = json.loads((child / "tinker_state.json").read_text())
    assert sidecar["base_model"] == FREE
    assert sidecar["sampler_path"] == "tinker://run/sampler_weights/final"
    assert len(sink) == 2
    assert service.train_base_model == FREE  # free tier is what is sent


def test_reward_scored_locally_from_text_channel(tmp_path: Path):
    service = _Service()
    tok = _Tokenizer()
    sink: list[dict[str, float]] = []
    train_fn, _ = _callbacks(service, tok, log_fn=sink.append)
    train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0, max_iters=1, step_offset=0)
    # The sampler was only ever asked to sample (invariant 3).
    assert set(service.training_client.sampler.calls) == {"sample"}
    # parse_completion saw the system+user messages for every group.
    assert tok.parsed_messages and tok.parsed_messages[0][0]["role"] == "system"
    # Group alternates correct/wrong Text-channel verbs -> mean reward 0.5. Scoring the raw decode
    # (which mentions both verbs) would have floored everything to 0.
    assert sink[0][next(k for k in sink[0] if k.endswith("/reward"))] == pytest.approx(0.5)
    # GRPO advantages: group-baseline (+0.5 / -0.5) -> mean |adv| = 0.5.
    assert sink[0][next(k for k in sink[0] if k.endswith("/advantage"))] == pytest.approx(0.5)
    assert len(service.training_client.fb_data) == 8  # 2 prompts x 4 completions


def test_empty_text_channel_falls_back_to_decode_without_crash(tmp_path: Path):
    service = _Service()
    sink: list[dict[str, float]] = []
    train_fn, _ = _callbacks(service, _Tokenizer(text_empty=True), log_fn=sink.append)
    train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0, max_iters=1, step_offset=0)
    # raw decode mentions both verbs -> ambiguous -> floor, not a crash.
    assert sink[0][next(k for k in sink[0] if k.endswith("/reward"))] == 0.0


def test_format_bonus_flows_into_training_reward(tmp_path: Path):
    service = _Service()
    sink: list[dict[str, float]] = []
    train_fn, _ = _callbacks(service, log_fn=sink.append, format_bonus=0.2)
    train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0, max_iters=1, step_offset=0)
    assert sink[0][next(k for k in sink[0] if k.endswith("/reward"))] == pytest.approx(0.6)


def test_paid_tier_is_explicit_opt_out(tmp_path: Path):
    service = _Service()
    train_fn, _ = _callbacks(service, use_free_tier=False)
    train_fn(parent_adapter=None, output_dir=tmp_path / "p" / "g0", lam=0.0, max_iters=1, step_offset=0)
    assert service.train_base_model == MODEL


def test_eval_returns_well_formed_report_on_free_id(tmp_path: Path):
    service = _Service()
    train_fn, eval_fn = _callbacks(service)
    rep = eval_fn(adapter_path=None, output_dir=tmp_path / "e", lam=0.0, label="before")
    assert isinstance(rep, DecisionEvalReport)
    assert rep.n == 4 and rep.k == 1.0  # fake eval sampler emits token 1 -> oracle verb
    payload = json.loads((tmp_path / "e" / "eval_before.json").read_text())
    assert {"n", "k", "k_hat", "m", "wedge"} <= set(payload)
    assert service.sampling_base_model == FREE
    child = train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0,
                     max_iters=1, step_offset=0)
    post = eval_fn(adapter_path=child, output_dir=tmp_path / "e", lam=0.0, label="after")
    assert post.n == 4
    assert set(service.eval_sampler.calls) == {"sample"}


def test_eval_rejects_adapter_without_sidecar(tmp_path: Path):
    from ambertrace_alignment.model_backend import ModelBackendError

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    _, eval_fn = _callbacks(_Service())
    with pytest.raises(ModelBackendError, match="sampler_path"):
        eval_fn(adapter_path=adapter, output_dir=tmp_path / "e", lam=0.0, label="x")


def test_missing_free_tier_id_fails_closed(monkeypatch):
    spec = tki.TinkerModelSpec(base_model=MODEL, free_tier_id=None)
    monkeypatch.setitem(tki.TINKER_MODEL_REGISTRY, "nofree", spec)
    with pytest.raises(ValueError, match="free_tier_id"):
        make_decision_tinker_callbacks(
            model_name="nofree", corpus_path="x", train_items=_items(), heldout_items=_items())


def test_corpus_path_split_is_used_when_items_absent(tmp_path: Path):
    from ambertrace_alignment.corpus import write_decision_corpus

    path = write_decision_corpus(tmp_path / "c.jsonl", _items(10))
    train_fn, eval_fn = make_decision_tinker_callbacks(
        model_name=MODEL, corpus_path=path, seed=1, service_client_factory=_Service,
        tokenizer_factory=lambda f: _Tokenizer(), adapter_exporter=_exporter, max_tokens=16)
    rep = eval_fn(adapter_path=None, output_dir=tmp_path / "e", lam=0.0, label="x")
    assert rep.n == 2  # 80/20 of 10
