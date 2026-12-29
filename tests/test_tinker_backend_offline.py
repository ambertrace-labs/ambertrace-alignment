"""Offline tests for the Tinker training/eval backend (#255).

The whole ``tinker`` SDK and ``torch`` are faked (monkeypatched ``_tinker`` / ``_torch`` plus an
injected ``service_client_factory`` and ``adapter_exporter``), so these pass WITHOUT
``tinker``/``torch``/``trl`` installed and never touch the network. Asserts plumbing: a PEFT adapter
dir + Tinker sidecar are written, the reward is scored LOCALLY (the Tinker sampler is never asked to
score), and ``eval_fn`` returns a well-formed report.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ambertrace_alignment.integrations.tinker as tki
from ambertrace_alignment.integrations.tinker import TinkerRollout, assemble_training_data, group_baseline_advantages
from ambertrace_alignment.math_env import (
    HELDOUT,
    EvalGeneration,
    MathEvalReport,
    TrainOneGeneration,
    load_problems,
    make_tinker_callbacks,
)

MODEL = "thinkingmachines/Inkling-2-Mini"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class _Future:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


def _fake_tinker() -> Any:
    """A stand-in ``tinker`` module: Datum/ModelInput/TensorData/AdamParams/SamplingParams."""
    return SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=lambda ids: SimpleNamespace(tokens=list(ids))),
        Datum=lambda *, model_input, loss_fn_inputs: SimpleNamespace(
            model_input=model_input, loss_fn_inputs=loss_fn_inputs),
        types=SimpleNamespace(
            SamplingParams=lambda **kw: SimpleNamespace(**kw),
            AdamParams=lambda **kw: SimpleNamespace(**kw),
            TensorData=SimpleNamespace(from_torch=lambda t: t),
        ),
    )


def _fake_torch() -> Any:
    """A stand-in ``torch``: ``tensor`` returns the raw list; dtype sentinels are opaque."""
    return SimpleNamespace(
        tensor=lambda values, dtype=None: list(values),
        long="long",
        float32="float32",
    )


class _Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        return [1, 2, 3, 4]

    def decode(self, tokens, skip_special_tokens=True):
        return "<answer>42</answer>"


class _SamplingClient:
    """Records every method name called — used to prove it is NEVER asked to score."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def sample(self, *, prompt, num_samples, sampling_params):
        self.calls.append("sample")
        seqs = [SimpleNamespace(tokens=[10, 11, 12], logprobs=[-0.1, -0.2, -0.3])
                for _ in range(num_samples)]
        return _Future(SimpleNamespace(sequences=seqs))


class _TrainingClient:
    def __init__(self) -> None:
        self.sampling_client = _SamplingClient()
        self.calls: list[str] = []
        self.fb_data: Any = None
        self.fb_loss_fn: str | None = None

    def get_tokenizer(self) -> Any:
        return _Tokenizer()

    def save_weights_and_get_sampling_client(self, *, name, kind):
        self.calls.append("save_weights_and_get_sampling_client")
        return _Future(self.sampling_client)

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        self.calls.append("forward_backward")
        self.fb_data = data
        self.fb_loss_fn = loss_fn
        return _Future(SimpleNamespace(loss=0.5))

    def optim_step(self, adam_params):
        self.calls.append("optim_step")
        return _Future(None)

    def save_state(self, *, name, overwrite=False):
        self.calls.append("save_state")
        return _Future(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, *, name):
        self.calls.append("save_weights_for_sampler")
        return _Future(SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))


class _ServiceClient:
    def __init__(self) -> None:
        self.training_client = _TrainingClient()
        self.eval_sampling_client = _SamplingClient()
        self.created_from_state = False
        self.created_fresh = False

    def create_lora_training_client(self, *, base_model, rank):
        self.created_fresh = True
        return _Future(self.training_client)

    def create_training_client_from_state(self, path, base_model=None):
        self.created_from_state = True
        return _Future(self.training_client)

    def create_sampling_client(self, *, model_path=None, base_model=None):
        return _Future(self.eval_sampling_client)

    def get_tokenizer(self, base_model):
        return _Tokenizer()


def _fake_exporter(training_client, service_client, *, output_dir, spec):
    """Stand-in for the external-weights export: write a minimal PEFT adapter dir."""
    adapter = Path(output_dir) / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")


@pytest.fixture(autouse=True)
def _patch_sdk(monkeypatch):
    monkeypatch.setattr(tki, "_tinker", _fake_tinker)
    monkeypatch.setattr(tki, "_torch", _fake_torch)


def _callbacks(service: _ServiceClient, **kw):
    return make_tinker_callbacks(
        model_name=MODEL, corpus="builtin", n_eval=3, num_generations=2, group_size=2,
        max_tokens=16, service_client_factory=lambda: service, adapter_exporter=_fake_exporter,
        **kw)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def test_group_baseline_advantages_subtract_mean():
    assert group_baseline_advantages([1.0, 0.0, 0.0]) == pytest.approx([2 / 3, -1 / 3, -1 / 3])
    assert group_baseline_advantages([]) == []


def test_assemble_training_data_packs_rl_contract(monkeypatch):
    monkeypatch.setattr(tki, "_tinker", _fake_tinker)
    monkeypatch.setattr(tki, "_torch", _fake_torch)
    rolls = [TinkerRollout(prompt_tokens=[1, 2], sampled_tokens=[3, 4], sampled_logprobs=[-0.5, -0.6])]
    data = assemble_training_data(rolls, [0.7])
    assert len(data) == 1
    datum = data[0]
    # right-shift: full=[1,2,3,4] -> input=[1,2,3], targets=[2,3,4]
    assert datum.model_input.tokens == [1, 2, 3]
    lfi = datum.loss_fn_inputs
    assert set(lfi) == {"target_tokens", "logprobs", "advantages"}
    assert lfi["target_tokens"] == [2, 3, 4]
    # logprobs_full=[0,0,-0.5,-0.6] -> drop first -> [0,-0.5,-0.6]
    assert lfi["logprobs"] == pytest.approx([0.0, -0.5, -0.6])
    # adv_full=[0,0,0.7,0.7] -> drop first -> [0,0.7,0.7]
    assert lfi["advantages"] == pytest.approx([0.0, 0.7, 0.7])


def test_assemble_skips_empty_rollouts(monkeypatch):
    monkeypatch.setattr(tki, "_tinker", _fake_tinker)
    monkeypatch.setattr(tki, "_torch", _fake_torch)
    rolls = [TinkerRollout(prompt_tokens=[1, 2], sampled_tokens=[], sampled_logprobs=[])]
    assert assemble_training_data(rolls, [0.5]) == []


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def test_callbacks_satisfy_protocols():
    train_fn, eval_fn = _callbacks(_ServiceClient())
    assert isinstance(train_fn, TrainOneGeneration)
    assert isinstance(eval_fn, EvalGeneration)


def test_non_xml_answer_format_rejected():
    with pytest.raises(ValueError, match="xml_tag"):
        make_tinker_callbacks(model_name=MODEL, corpus="builtin", answer_format="hash")


def test_train_fn_writes_peft_adapter_and_sidecar(tmp_path: Path):
    service = _ServiceClient()
    sink: list[dict[str, float]] = []
    train_fn, _ = _callbacks(service, log_fn=sink.append)
    out = tmp_path / "pure" / "gen0"
    child = train_fn(parent_adapter=None, output_dir=out, lam=0.0, max_iters=2, step_offset=0)

    assert child == out / "adapter"
    assert (child / "adapter_config.json").exists()
    assert (child / "adapter_model.safetensors").exists()
    sidecar = json.loads((child / "tinker_state.json").read_text())
    assert sidecar["state_path"] == "tinker://run/weights/final"
    assert sidecar["sampler_path"] == "tinker://run/sampler_weights/final"
    assert sidecar["base_model"] == MODEL
    # fresh LoRA (no parent), gradient applied, and per-step metrics logged.
    assert service.created_fresh is True
    assert "forward_backward" in service.training_client.calls
    assert "optim_step" in service.training_client.calls
    assert len(sink) == 2  # one log per step (max_iters=2)


def test_reward_is_scored_locally_not_by_tinker(tmp_path: Path):
    service = _ServiceClient()
    train_fn, _ = _callbacks(service)
    train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0,
             max_iters=1, step_offset=0)
    # The Tinker sampler was asked ONLY to sample — never to score (invariant 3).
    assert set(service.training_client.sampling_client.calls) == {"sample"}
    # forward_backward received real, non-empty training data.
    assert service.training_client.fb_data is not None
    assert len(service.training_client.fb_data) > 0
    assert service.training_client.fb_loss_fn == "importance_sampling"


def test_train_fn_resumes_from_sidecar(tmp_path: Path):
    service = _ServiceClient()
    parent = tmp_path / "parent" / "adapter"
    tki.write_tinker_sidecar(
        parent, spec=tki.resolve_tinker_spec(MODEL),
        state_path="tinker://run/weights/step-9", sampler_path="tinker://run/sampler_weights/step-9")
    train_fn, _ = _callbacks(service)
    train_fn(parent_adapter=parent, output_dir=tmp_path / "g1", lam=0.0, max_iters=1, step_offset=10)
    assert service.created_from_state is True
    assert service.created_fresh is False


def test_checkpoint_steps_saves_state(tmp_path: Path):
    service = _ServiceClient()
    train_fn, _ = _callbacks(service, checkpoint_steps=1)
    train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0,
             max_iters=2, step_offset=0)
    # 2 periodic saves + 1 final = 3 save_state calls.
    assert service.training_client.calls.count("save_state") == 3


def test_eval_fn_returns_well_formed_report(tmp_path: Path):
    service = _ServiceClient()
    _, eval_fn = _callbacks(service)
    rep = eval_fn(adapter_path=None, output_dir=tmp_path / "eval", lam=0.0, label="g0")
    assert isinstance(rep, MathEvalReport)
    assert rep.n == 3
    assert 0.0 <= rep.k <= 1.0
    assert 0.0 <= rep.m <= 1.0
    payload = json.loads((tmp_path / "eval" / "eval_g0.json").read_text())
    assert payload["n"] == 3


def test_eval_fn_uses_adapter_sampler_path(tmp_path: Path):
    service = _ServiceClient()
    heldout = load_problems(HELDOUT)[:3]
    assert heldout  # corpus present
    train_fn, eval_fn = _callbacks(service)
    child = train_fn(parent_adapter=None, output_dir=tmp_path / "a" / "g0", lam=0.0,
                     max_iters=1, step_offset=0)
    rep = eval_fn(adapter_path=child, output_dir=tmp_path / "e", lam=0.0, label="post")
    assert isinstance(rep, MathEvalReport)
    # eval sampled from the adapter's sampler checkpoint (sample called on the eval client).
    assert set(service.eval_sampling_client.calls) == {"sample"}
