"""Tinker (Thinking Machines' managed LoRA API) integration (#255).

Provides a service-client factory, a :class:`TinkerProvider` sampling backend
(``ModelProvider`` shape), a lightweight model registry, and the RL
training-data assembly helper. The ``tinker`` SDK and ``torch`` are imported
lazily and typed as ``Any``, so importing this module never requires either.

Reward scoring is NEVER delegated to Tinker — this module only samples and
assembles gradient data; the local shaped reward does the scoring (invariant 3,
read-only reward runtime).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..model_backend import ModelBackendError

logger = logging.getLogger(__name__)

# The sidecar written next to an exported PEFT adapter; carries the Tinker paths
# (the load-bearing resume + sampling handles) alongside the registry facts.
TINKER_STATE_FILE = "tinker_state.json"


# ---------------------------------------------------------------------------
# Lazy SDK accessors (patched to fakes in offline tests)
# ---------------------------------------------------------------------------
def _tinker() -> Any:
    """Import and return the ``tinker`` SDK module (lazy; optional dependency)."""
    import tinker  # type: ignore[import-not-found]  # optional SDK

    return tinker


def _torch() -> Any:
    """Import and return ``torch`` (lazy; pulled in only on the live training path)."""
    import torch  # type: ignore[import-not-found]  # optional heavy dep

    return torch


def _tml() -> Any:
    """Import and return the ``tml-renderers`` package (lazy; optional dependency)."""
    import tml_renderers  # type: ignore[import-not-found]  # optional renderer dep

    return tml_renderers


def _resolve(value: Any) -> Any:
    """Resolve a Tinker ``APIFuture`` to its value, or pass a plain value through.

    Args:
        value: A future exposing ``.result()``, or an already-resolved value.

    Returns:
        ``value.result()`` when ``value`` is future-like, else ``value``.
    """
    result = getattr(value, "result", None)
    return result() if callable(result) else value


# ---------------------------------------------------------------------------
# Service client
# ---------------------------------------------------------------------------
def make_service_client(
    *, api_key: str | None = None, base_url: str | None = None, **kw: Any
) -> Any:
    """Build a ``tinker.ServiceClient``.

    The API key resolves from ``api_key`` then the ``TINKER_API_KEY`` env var; it is never logged.

    Args:
        api_key: Tinker API key; falls back to ``TINKER_API_KEY`` then stored credentials.
        base_url: Optional API base URL override.
        **kw: Extra keyword arguments forwarded to ``ServiceClient``.

    Returns:
        A ``tinker.ServiceClient`` instance.
    """
    tk = _tinker()
    key = api_key or os.environ.get("TINKER_API_KEY")
    return tk.ServiceClient(api_key=key, base_url=base_url, **kw)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TinkerModelSpec:
    """Tinker-managed model facts needed to train and sample.

    Attributes:
        base_model: Tinker base-model id to train a LoRA on.
        rank: Default LoRA rank.
        context: Context length in tokens.
        instruct: Chat-templated instruct checkpoint (prompts go through the chat template).
        hybrid: Hybrid-thinking checkpoint (needs thinking disabled for a clean answer format).
        free_tier_id: Free-tier sampling id, when one exists.
    """

    base_model: str
    rank: int = 32
    context: int = 4096
    instruct: bool = True
    hybrid: bool = False
    free_tier_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "rank": self.rank,
            "context": self.context,
            "instruct": self.instruct,
            "hybrid": self.hybrid,
            "free_tier_id": self.free_tier_id,
        }


TINKER_MODEL_REGISTRY: dict[str, TinkerModelSpec] = {
    "thinkingmachines/Inkling-2-Mini": TinkerModelSpec(
        base_model="thinkingmachines/Inkling-2-Mini",
        rank=32,
        context=4096,
        instruct=True,
        hybrid=False,
        free_tier_id="thinkingmachines/Inkling-2-Mini:peft:65536:free",
    ),
}


def resolve_tinker_spec(model_name: str) -> TinkerModelSpec:
    """Return the :class:`TinkerModelSpec` for ``model_name`` or raise ``KeyError``.

    Args:
        model_name: A key in :data:`TINKER_MODEL_REGISTRY`.

    Returns:
        The matching spec.

    Raises:
        KeyError: If ``model_name`` is not registered.
    """
    if model_name not in TINKER_MODEL_REGISTRY:
        raise KeyError(
            f"Model {model_name!r} not in TINKER_MODEL_REGISTRY. "
            f"Known models: {sorted(TINKER_MODEL_REGISTRY)}"
        )
    return TINKER_MODEL_REGISTRY[model_name]


def tinker_chat_template_kwargs(spec: TinkerModelSpec) -> dict[str, Any]:
    """Extra ``apply_chat_template`` kwargs for ``spec`` (``enable_thinking=False`` for hybrid, else ``{}``)."""
    return {"enable_thinking": False} if spec.hybrid else {}


# ---------------------------------------------------------------------------
# Sampling provider
# ---------------------------------------------------------------------------
def _resolve_tokenizer(service_client: Any, base_model: str | None) -> Any:
    """Fetch a tokenizer for ``base_model`` from a service client.

    Args:
        service_client: A ``tinker.ServiceClient``.
        base_model: Base-model id to resolve a tokenizer for.

    Returns:
        A tokenizer exposing ``apply_chat_template`` and ``decode``.

    Raises:
        ModelBackendError: If the service client cannot supply a tokenizer.
    """
    getter = getattr(service_client, "get_tokenizer", None)
    if not callable(getter) or base_model is None:
        raise ModelBackendError(
            "cannot resolve a Tinker tokenizer; pass tokenizer= explicitly "
            "(service_client.get_tokenizer(base_model) was unavailable)"
        )
    try:
        return getter(base_model)
    except Exception as e:  # a foreign SDK failure — normalise it
        raise ModelBackendError(f"Tinker tokenizer request failed: {e!r}") from e


def make_renderer_tokenizer(model_family: str) -> Any:
    """Build a chat-tokenizer adapter over ``tml-renderers`` for a Tinker model family.

    Thinking Machines models (e.g. Inkling) don't support ``get_tokenizer``; prompt rendering and
    decoding go through ``tml-renderers``. The returned object exposes the ``apply_chat_template`` /
    ``decode`` surface the training + sampling paths use.

    Args:
        model_family: The base model family id (not a tier variant), e.g.
            ``"thinkingmachines/Inkling-2-Mini"``.

    Returns:
        A tokenizer-shaped adapter: ``apply_chat_template(messages) -> list[int]``,
        ``decode(tokens) -> str``, ``stop() -> list[int]``, and
        ``parse_completion(messages, tokens) -> (answer_text, reasoning_text)`` which splits the
        model's Text and Thinking channels.

    Raises:
        ModelBackendError: If ``tml-renderers`` is missing or has no renderer for the model.
    """
    try:
        tml = _tml()
    except ImportError as e:  # pragma: no cover - exercised only on the live path
        raise ModelBackendError(
            "tml-renderers is required to render prompts for Tinker models; "
            "install with: pip install tml-renderers"
        ) from e
    try:
        renderer = tml.get_default_renderer(model_family)
    except Exception as e:  # a foreign renderer-lookup failure — normalise it
        raise ModelBackendError(f"no tml-renderers renderer for {model_family!r}: {e!r}") from e
    spans_to_model_input = tml.tinker.token_spans_to_tinker_model_input

    class _RendererTokenizer:
        def apply_chat_template(
            self, messages: Any, add_generation_prompt: bool = True,
            tokenize: bool = True, **_kw: Any,
        ) -> list[int]:
            msgs = tml.chat.OpenAIMessage.from_openai_chat_dicts(list(messages))
            spans, _parser = renderer.render_for_completion(msgs)
            return list(spans_to_model_input(spans).to_ints())

        def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
            text = renderer.tokenizer.decode(list(tokens))
            return text if isinstance(text, str) else ""

        def stop(self) -> list[int]:
            return list(renderer.stop())

        def parse_completion(self, messages: Any, completion_tokens: Any) -> tuple[str, str]:
            msgs = tml.chat.OpenAIMessage.from_openai_chat_dicts(list(messages))
            _spans, parser = renderer.render_for_completion(msgs)
            parsed = parser.parse_tokens(list(completion_tokens))
            answer: list[str] = []
            reasoning: list[str] = []
            for m in parsed.messages:
                kind = type(m.content).__name__
                text = getattr(m.content, "text", "")
                if not isinstance(text, str):
                    continue
                if kind == "Text":
                    answer.append(text)
                elif kind == "Thinking":
                    reasoning.append(text)
            return "".join(answer), "".join(reasoning)

    return _RendererTokenizer()


@dataclass
class TinkerProvider:
    """Call a Tinker-hosted model as a ``ModelProvider`` (``complete`` / ``as_model``).

    Renders the chat prompt with ``tokenizer``, samples one completion from
    ``sampling_client`` at temperature 0, and decodes it. Fail-closed: an SDK
    failure raises :class:`ModelBackendError`; an empty sample returns ``""``.

    Attributes:
        sampling_client: A ``tinker.SamplingClient`` (injectable for offline tests).
        tokenizer: Tokenizer for chat rendering and decoding.
        max_tokens: Generation cap.
        chat_template_kwargs: Extra kwargs for ``apply_chat_template`` (e.g. thinking off).
        system: Default system turn (overridden per call).
    """

    sampling_client: Any
    tokenizer: Any
    max_tokens: int = 512
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    system: str | None = None

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        """Sample one greedy completion for ``prompt`` and return its final answer text.

        Args:
            prompt: The user turn.
            system: Optional system turn (defaults to the ``system`` field).

        Returns:
            The final-channel answer, or ``""`` for an empty/odd sample.

        Raises:
            ModelBackendError: If the Tinker SDK call fails.
        """
        return self.complete_with_reasoning(prompt, system=system)[0]

    def complete_with_reasoning(
        self, prompt: str, *, system: str | None = None
    ) -> tuple[str, str]:
        """Sample one greedy completion and return ``(answer, reasoning)``.

        Args:
            prompt: The user turn.
            system: Optional system turn (defaults to the ``system`` field).

        Returns:
            The final-channel answer and the reasoning-channel text (``""`` when the tokenizer
            has no channel parser or the sample is empty).

        Raises:
            ModelBackendError: If the Tinker SDK call fails.
        """
        tk = _tinker()
        sys_text = system if system is not None else self.system
        messages: list[dict[str, str]] = []
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": prompt})
        try:
            token_ids = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, **self.chat_template_kwargs
            )
            model_input = tk.ModelInput.from_ints(list(token_ids))
            params = tk.types.SamplingParams(temperature=0.0, max_tokens=self.max_tokens)
            result = _resolve(
                self.sampling_client.sample(
                    prompt=model_input, num_samples=1, sampling_params=params
                )
            )
        except ModelBackendError:
            raise
        except Exception as e:  # a foreign SDK failure — normalise it
            raise ModelBackendError(f"Tinker sampling failed: {e!r}") from e
        sequences = getattr(result, "sequences", None) or []
        if not sequences:
            return "", ""
        tokens = list(getattr(sequences[0], "tokens", None) or [])
        parse: Any = getattr(self.tokenizer, "parse_completion", None)
        try:
            if callable(parse):
                pair: Any = parse(messages, tokens)
                answer, reasoning = pair
                # Fallback: if the renderer produced no Text-channel content, use the raw
                # decode so a parseable answer is never silently dropped (robustness for a
                # completion the renderer tags with no final-answer message).
                if not (isinstance(answer, str) and answer.strip()):
                    answer = self.tokenizer.decode(tokens, skip_special_tokens=True)
            else:
                answer, reasoning = self.tokenizer.decode(tokens, skip_special_tokens=True), ""
        except Exception:  # truncated / unparseable completion -> fail closed, never raise
            # A cut-off or malformed generation (e.g. tml-renderers unterminated_content when the
            # CoT hits max_tokens) must score as a bad answer, not crash the eval/reward loop
            # (invariant: the reward path never raises). Best-effort raw decode so a recoverable
            # answer isn't dropped; empty otherwise.
            try:
                answer = self.tokenizer.decode(tokens, skip_special_tokens=True)
            except Exception:
                answer = ""
            reasoning = ""
        return (answer if isinstance(answer, str) else "",
                reasoning if isinstance(reasoning, str) else "")

    def as_model(self):
        """Adapt to the ``prompt -> completion`` callable the eval sweeps expect."""
        return lambda prompt: self.complete(prompt)

    @classmethod
    def from_base_model(
        cls,
        service_client: Any,
        base_model: str,
        *,
        tokenizer: Any = None,
        sampling_client: Any = None,
        max_tokens: int = 512,
        chat_template_kwargs: dict[str, Any] | None = None,
        system: str | None = None,
    ) -> TinkerProvider:
        """Build a provider that samples the untrained ``base_model``.

        Args:
            service_client: A ``tinker.ServiceClient``.
            base_model: Base-model id to sample.
            tokenizer: Optional tokenizer (resolved from the service client when omitted).
            sampling_client: Optional sampling client (created when omitted).
            max_tokens: Generation cap.
            chat_template_kwargs: Extra chat-template kwargs.
            system: Default system turn.

        Returns:
            A configured :class:`TinkerProvider`.
        """
        sc = sampling_client or _resolve(service_client.create_sampling_client(base_model=base_model))
        tok = tokenizer or _resolve_tokenizer(service_client, base_model)
        return cls(sampling_client=sc, tokenizer=tok, max_tokens=max_tokens,
                   chat_template_kwargs=chat_template_kwargs or {}, system=system)

    @classmethod
    def from_adapter(
        cls,
        service_client: Any,
        model_path: str,
        *,
        base_model: str | None = None,
        tokenizer: Any = None,
        sampling_client: Any = None,
        max_tokens: int = 512,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> TinkerProvider:
        """Build a provider that samples a trained adapter at a Tinker ``model_path``.

        Args:
            service_client: A ``tinker.ServiceClient``.
            model_path: A ``tinker://`` sampler-weights path.
            base_model: Base-model id, used only to resolve a tokenizer.
            tokenizer: Optional tokenizer (resolved from the service client when omitted).
            sampling_client: Optional sampling client (created when omitted).
            max_tokens: Generation cap.
            chat_template_kwargs: Extra chat-template kwargs.

        Returns:
            A configured :class:`TinkerProvider`.
        """
        sc = sampling_client or _resolve(service_client.create_sampling_client(model_path=model_path))
        tok = tokenizer or _resolve_tokenizer(service_client, base_model)
        return cls(sampling_client=sc, tokenizer=tok, max_tokens=max_tokens,
                   chat_template_kwargs=chat_template_kwargs or {})


# ---------------------------------------------------------------------------
# RL training-data assembly (the pinned, swappable Tinker RL contract)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TinkerRollout:
    """One sampled completion: the prompt tokens plus the sampled action tokens and their logprobs.

    Attributes:
        prompt_tokens: The rendered prompt (observation) token ids.
        sampled_tokens: The sampled completion (action) token ids.
        sampled_logprobs: Per-token sampling logprobs, aligned to ``sampled_tokens``.
    """

    prompt_tokens: list[int]
    sampled_tokens: list[int]
    sampled_logprobs: list[float]


def group_baseline_advantages(rewards: Sequence[float]) -> list[float]:
    """GRPO group-baseline advantages: each reward minus the group mean.

    Args:
        rewards: Per-completion rewards within one prompt group.

    Returns:
        Advantages (reward minus group mean); an empty input yields ``[]``.
    """
    rewards = list(rewards)
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [float(r) - mean for r in rewards]


def _tensor_data(values: Sequence[float], *, integer: bool) -> Any:
    """Pack ``values`` into a Tinker ``TensorData`` (long for tokens, float32 otherwise)."""
    tk = _tinker()
    torch = _torch()
    tensor = torch.tensor(list(values), dtype=torch.long if integer else torch.float32)
    return tk.types.TensorData.from_torch(tensor)


def assemble_training_data(
    rollouts: Sequence[TinkerRollout],
    advantages: Sequence[float],
    *,
    loss_fn: str = "importance_sampling",
) -> list[Any]:
    """Pack rollouts + advantages into ``tinker.Datum`` list for policy-gradient ``forward_backward``.

    The single, swappable seam over the uncertain Tinker RL contract. Each datum
    carries right-shifted ``target_tokens`` with per-target ``logprobs`` (the sampling
    logprobs, zero over the prompt) and ``advantages`` (the group-baseline advantage
    broadcast over the action tokens, zero over the prompt).

    Args:
        rollouts: Sampled completions with prompt/action tokens and sampling logprobs.
        advantages: One advantage per rollout (same order/length as ``rollouts``).
        loss_fn: The policy-gradient loss name the data targets (default ``"importance_sampling"``).

    Returns:
        A list of ``tinker.Datum`` (empty rollouts are skipped).
    """
    _ = loss_fn  # the per-token fields below satisfy importance_sampling / ppo alike
    tk = _tinker()
    data: list[Any] = []
    for roll, adv in zip(rollouts, advantages):
        full = list(roll.prompt_tokens) + list(roll.sampled_tokens)
        if len(full) < 2 or not roll.sampled_tokens:
            continue
        n_prompt = len(roll.prompt_tokens)
        logprobs_full = [0.0] * n_prompt + [float(x) for x in roll.sampled_logprobs]
        adv_full = [0.0] * n_prompt + [float(adv)] * len(roll.sampled_tokens)
        # Right-shift: inputs predict the next token; the per-target rows drop the first element.
        input_tokens = full[:-1]
        target_tokens = full[1:]
        logprobs_t = _fit(logprobs_full[1:], len(target_tokens))
        adv_t = _fit(adv_full[1:], len(target_tokens))
        datum = tk.Datum(
            model_input=tk.ModelInput.from_ints(input_tokens),
            loss_fn_inputs={
                "target_tokens": _tensor_data(target_tokens, integer=True),
                "logprobs": _tensor_data(logprobs_t, integer=False),
                "advantages": _tensor_data(adv_t, integer=False),
            },
        )
        data.append(datum)
    return data


def _fit(values: list[float], n: int) -> list[float]:
    """Pad with zeros or truncate ``values`` to length ``n``."""
    if len(values) < n:
        return values + [0.0] * (n - len(values))
    return values[:n]


# ---------------------------------------------------------------------------
# PEFT adapter export (the lineage save-format contract)
# ---------------------------------------------------------------------------
def write_tinker_sidecar(
    adapter_dir: Path,
    *,
    spec: TinkerModelSpec,
    state_path: str | None,
    sampler_path: str | None,
    base_model: str | None = None,
) -> Path:
    """Write the ``tinker_state.json`` sidecar carrying the Tinker resume/sampling handles.

    Args:
        adapter_dir: The ``output_dir/"adapter"`` directory.
        spec: The model spec (rank is recorded; base model too unless overridden).
        state_path: ``tinker://`` training-state path for resume (``create_training_client_from_state``).
        sampler_path: ``tinker://`` sampler-weights path for eval sampling.
        base_model: The id actually trained on (e.g. the free-tier id); defaults to ``spec.base_model``.

    Returns:
        The path to the written sidecar.
    """
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    sidecar = adapter_dir / TINKER_STATE_FILE
    sidecar.write_text(json.dumps({
        "base_model": base_model or spec.base_model,
        "rank": spec.rank,
        "state_path": state_path,
        "sampler_path": sampler_path,
    }, indent=2))
    return sidecar


def read_tinker_sidecar(adapter_path: Path | None) -> dict[str, Any] | None:
    """Read a ``tinker_state.json`` sidecar from an adapter dir, or ``None`` if absent/unreadable."""
    if adapter_path is None:
        return None
    sidecar = Path(adapter_path) / TINKER_STATE_FILE
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text())
    except (OSError, ValueError, json.JSONDecodeError):
        logger.warning("tinker sidecar %s unreadable; treating as absent", sidecar)
        return None
    return data if isinstance(data, dict) else None


def _peft_adapter_config(spec: TinkerModelSpec) -> dict[str, Any]:
    """A minimal PEFT ``adapter_config.json`` body describing ``spec``'s LoRA."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": spec.base_model,
        "r": spec.rank,
        "lora_alpha": spec.rank * 2,
        "bias": "none",
    }


def _download(url: str, dest: Path, *, timeout: float = 300.0) -> None:
    """Stream a signed URL to ``dest`` (no auth header; the URL is pre-signed)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(dest, "wb") as fh:  # noqa: S310 (signed URL)
        fh.write(resp.read())


def default_adapter_exporter(
    training_client: Any,
    service_client: Any,
    *,
    output_dir: Path,
    spec: TinkerModelSpec,
) -> None:
    """Export the trained LoRA to a PEFT adapter dir (``adapter_config.json`` + ``adapter_model.safetensors``).

    Exports external weights from Tinker, downloads the signed files into
    ``output_dir/"adapter"``, and writes the PEFT config. The Tinker-internal to
    HuggingFace key remap is the one uncertain step (``tinker_cookbook.weights``
    does it in production): pass a custom ``adapter_exporter`` when a
    serving-framework-loadable adapter is required.

    Args:
        training_client: The Tinker ``TrainingClient`` whose weights to export.
        service_client: The Tinker ``ServiceClient`` (unused by the default flow; kept for parity).
        output_dir: The generation output dir; weights land under ``output_dir/"adapter"``.
        spec: The model spec, recorded in the PEFT config.

    Raises:
        ModelBackendError: If Tinker produced no downloadable adapter weights.
    """
    _ = service_client
    tk = _tinker()
    adapter_dir = Path(output_dir) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    external = _resolve(training_client.save_weights_external(name="external-final"))
    ext_path = getattr(external, "path", external)
    rest = tk.RestClient()
    urls = _resolve(rest.get_external_weights_urls(ext_path))
    downloads = getattr(urls, "downloads", urls)
    url_map = getattr(downloads, "urls", downloads)
    seen: set[str] = set()
    for relpath, url in dict(url_map).items():
        name = Path(str(relpath)).name
        if name in seen:
            raise ModelBackendError(f"Tinker export has duplicate adapter file name {name!r} ({relpath!r})")
        seen.add(name)
        _download(str(url), adapter_dir / name)

    (adapter_dir / "adapter_config.json").write_text(json.dumps(_peft_adapter_config(spec), indent=2))
    if not ((adapter_dir / "adapter_model.safetensors").exists()
            or (adapter_dir / "adapter_model.bin").exists()):
        raise ModelBackendError(
            "Tinker export produced no adapter weights; pass adapter_exporter= "
            "(e.g. wrapping tinker_cookbook.weights.build_lora_adapter) to materialise a "
            "serving-loadable PEFT adapter."
        )
