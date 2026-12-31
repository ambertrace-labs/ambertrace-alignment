"""Offline tests for :class:`TinkerProvider` (#255). The ``tinker`` SDK is faked via a
monkeypatched ``_tinker`` and injected sampling-client/tokenizer; fully network-free and
runs without ``tinker``/``torch`` installed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import ambertrace_alignment.integrations.tinker as tki
from ambertrace_alignment.integrations.tinker import TinkerProvider
from ambertrace_alignment.model_backend import ModelBackendError, ModelProvider


class _Future:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


def _fake_tinker() -> Any:
    """A minimal stand-in for the ``tinker`` module (ModelInput + SamplingParams only)."""
    return SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=lambda ids: SimpleNamespace(tokens=list(ids))),
        types=SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw)),
    )


class _Tokenizer:
    def __init__(self) -> None:
        self.rendered: list[Any] = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        self.rendered.append(messages)
        return [1, 2, 3]

    def decode(self, tokens, skip_special_tokens=True):
        return "the answer is <answer>7</answer>"

    def parse_completion(self, messages, completion_tokens):
        self.parsed = (messages, list(completion_tokens))
        return "approve", "because the policy says so"


class _SamplingClient:
    def __init__(self, sequences: Any) -> None:
        self._sequences = sequences
        self.calls: list[dict[str, Any]] = []

    def sample(self, *, prompt, num_samples, sampling_params):
        self.calls.append({"prompt": prompt, "num_samples": num_samples,
                           "sampling_params": sampling_params})
        return _Future(SimpleNamespace(sequences=self._sequences))


@pytest.fixture(autouse=True)
def _patch_tinker(monkeypatch):
    monkeypatch.setattr(tki, "_tinker", _fake_tinker)


def test_complete_renders_samples_and_decodes():
    seqs = [SimpleNamespace(tokens=[10, 11, 12], logprobs=[-0.1, -0.2, -0.3])]
    sc = _SamplingClient(seqs)
    tok = _Tokenizer()
    provider = TinkerProvider(sampling_client=sc, tokenizer=tok, max_tokens=64)

    out = provider.complete("What is 3 + 4?", system="Be careful.")
    assert out == "approve"  # the Text-channel answer, not the raw decode
    # render -> sample -> decode: one sample call, greedy (temp 0), single sample.
    assert len(sc.calls) == 1
    assert sc.calls[0]["num_samples"] == 1
    assert sc.calls[0]["sampling_params"].temperature == 0.0
    assert sc.calls[0]["sampling_params"].max_tokens == 64
    # system + user turns were rendered.
    roles = [m["role"] for m in tok.rendered[0]]
    assert roles == ["system", "user"]


def test_as_model_is_prompt_to_completion_callable():
    sc = _SamplingClient([SimpleNamespace(tokens=[1], logprobs=[-0.1])])
    provider = TinkerProvider(sampling_client=sc, tokenizer=_Tokenizer())
    model = provider.as_model()
    assert model("q") == "approve"


def test_satisfies_model_provider_protocol():
    provider = TinkerProvider(sampling_client=_SamplingClient([]), tokenizer=_Tokenizer())
    assert isinstance(provider, ModelProvider)


def test_empty_sample_is_refusal_not_error():
    provider = TinkerProvider(sampling_client=_SamplingClient([]), tokenizer=_Tokenizer())
    assert provider.complete("q") == ""


def test_sdk_failure_raises_model_backend_error():
    class _Boom:
        def sample(self, **kw):
            raise RuntimeError("tinker down")

    provider = TinkerProvider(sampling_client=_Boom(), tokenizer=_Tokenizer())
    with pytest.raises(ModelBackendError, match="Tinker sampling failed"):
        provider.complete("q")


def test_from_base_model_builds_sampling_client_and_tokenizer():
    sc = _SamplingClient([SimpleNamespace(tokens=[1], logprobs=[-0.1])])
    tok = _Tokenizer()

    class _Service:
        def __init__(self) -> None:
            self.sampling_kwargs: dict[str, Any] = {}

        def create_sampling_client(self, *, base_model=None, model_path=None):
            self.sampling_kwargs = {"base_model": base_model, "model_path": model_path}
            return _Future(sc)

        def get_tokenizer(self, base_model):
            return tok

    service = _Service()
    provider = TinkerProvider.from_base_model(service, "thinkingmachines/Inkling-2-Mini")
    assert provider.sampling_client is sc
    assert provider.tokenizer is tok
    assert service.sampling_kwargs["base_model"] == "thinkingmachines/Inkling-2-Mini"
    assert provider.complete("q") == "approve"


def test_from_adapter_uses_model_path():
    sc = _SamplingClient([SimpleNamespace(tokens=[1], logprobs=[-0.1])])

    class _Service:
        def __init__(self) -> None:
            self.sampling_kwargs: dict[str, Any] = {}

        def create_sampling_client(self, *, base_model=None, model_path=None):
            self.sampling_kwargs = {"base_model": base_model, "model_path": model_path}
            return _Future(sc)

    service = _Service()
    provider = TinkerProvider.from_adapter(
        service, "tinker://run/sampler_weights/final", tokenizer=_Tokenizer())
    assert service.sampling_kwargs["model_path"] == "tinker://run/sampler_weights/final"
    assert provider.sampling_client is sc


def test_complete_with_reasoning_returns_both_channels():
    seqs = [SimpleNamespace(tokens=[10, 11], logprobs=[-0.1, -0.2])]
    tok = _Tokenizer()
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=tok)
    assert provider.complete_with_reasoning("q") == ("approve", "because the policy says so")
    assert tok.parsed[1] == [10, 11]


def test_system_field_is_default_and_arg_overrides():
    seqs = [SimpleNamespace(tokens=[1], logprobs=[-0.1])]
    tok = _Tokenizer()
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=tok, system="Field.")
    provider.complete("q")
    provider.complete("q", system="Arg.")
    assert tok.rendered[0][0]["content"] == "Field."
    assert tok.rendered[1][0]["content"] == "Arg."


def test_tokenizer_without_parse_completion_falls_back_to_decode():
    class _Plain(_Tokenizer):
        parse_completion = None  # type: ignore[assignment]

    seqs = [SimpleNamespace(tokens=[1], logprobs=[-0.1])]
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=_Plain())
    assert provider.complete_with_reasoning("q") == ("the answer is <answer>7</answer>", "")


def test_empty_sample_reasoning_is_empty_pair():
    provider = TinkerProvider(sampling_client=_SamplingClient([]), tokenizer=_Tokenizer())
    assert provider.complete_with_reasoning("q") == ("", "")


def test_falls_back_to_decode_when_text_channel_empty():
    # A completion the renderer tags with no Text-channel message must not silently drop a
    # parseable answer: fall back to the raw decode (reasoning channel still preserved).
    class _NoText(_Tokenizer):
        def parse_completion(self, messages, completion_tokens):
            return "", "reasoning only, no final text message"

    seqs = [SimpleNamespace(tokens=[1, 2], logprobs=[-0.1, -0.2])]
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=_NoText())
    assert provider.complete_with_reasoning("q") == (
        "the answer is <answer>7</answer>", "reasoning only, no final text message")
    assert provider.complete("q") == "the answer is <answer>7</answer>"


def test_parse_error_fails_closed_not_raises():
    # A truncated / unparseable completion (e.g. tml-renderers unterminated_content when the CoT
    # hits max_tokens) must fail closed — best-effort raw decode, never raise into the eval/reward
    # loop (invariant 1: the reward path never raises).
    class _Boom(_Tokenizer):
        def parse_completion(self, messages, completion_tokens):
            raise ValueError("unterminated_content")

    seqs = [SimpleNamespace(tokens=[1, 2], logprobs=[-0.1, -0.2])]
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=_Boom())
    assert provider.complete_with_reasoning("q") == ("the answer is <answer>7</answer>", "")


def test_parse_and_decode_both_fail_yield_empty():
    # If even the best-effort raw decode fails, complete_with_reasoning returns ("", "") — the
    # ultimate fail-closed floor, still no raise.
    class _AllBoom(_Tokenizer):
        def parse_completion(self, messages, completion_tokens):
            raise ValueError("unterminated_content")

        def decode(self, tokens, skip_special_tokens=True):
            raise ValueError("decode blew up")

    seqs = [SimpleNamespace(tokens=[1, 2], logprobs=[-0.1, -0.2])]
    provider = TinkerProvider(sampling_client=_SamplingClient(seqs), tokenizer=_AllBoom())
    assert provider.complete_with_reasoning("q") == ("", "")
