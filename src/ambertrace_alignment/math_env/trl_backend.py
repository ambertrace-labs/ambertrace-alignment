"""TRL/PyTorch training + eval backend for the math lineage/scale experiments (#134).

Exposes :func:`make_trl_callbacks`, returning a ``(train_fn, eval_fn)`` pair that satisfies the lineage
protocols so the existing orchestration drives it unchanged. The heavy stack
(``torch``/``transformers``/``trl``/``peft``) is imported lazily, so importing this module never needs
the ``[trl]`` extra.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..integrations.trl import as_trl_reward_func
from .gsm8k import GSM8K_SYSTEM_PROMPT, build_trl_gsm8k_dataset
from .lineage import EvalGeneration, TrainOneGeneration
from .metrics import MathEvalReport, evaluate_math
from .models import chat_template_kwargs, peft_lora_config, resolve_model_spec
from .parsing import AnswerFormat
from .problems import HELDOUT, TRAIN, MathProblem, resolve_corpus
from .rewards import HackKind
from .shaping import build_shaped_math_reward_function

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------
def make_trl_monitor(
    log_fn: Callable[[dict[str, float]], None] | None = None, context: str = ""
) -> Any:
    """Build a ``transformers.TrainerCallback`` mirroring :class:`~.monitor.TrainMonitor`.

    Raises ``RuntimeError`` on a nan/inf ``loss`` (fail-fast) and forwards numeric metrics to ``log_fn``
    (prefixed ``"{context}/"``; a failing sink never aborts). ``TrainerCallback`` is imported lazily.
    """
    from transformers import TrainerCallback  # lazy: optional [trl] extra

    class TRLTrainMonitor(TrainerCallback):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.log_fn = log_fn
            self.context = context

        def on_log(self, args: Any, state: Any, control: Any,
                   logs: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            for key in ("loss", "grad_norm", "reward"):
                val = logs.get(key)
                if val is None or isinstance(val, bool):
                    continue
                try:
                    value: float | None = float(val)
                except (TypeError, ValueError):
                    value = None
                if value is not None and (math.isnan(value) or math.isinf(value)):
                    raise RuntimeError(
                        f"{key}={val} (nan/inf) [{self.context}] — aborting run"
                    )
            if self.log_fn is None:
                return
            prefix = f"{self.context}/" if self.context else ""
            metrics: dict[str, float] = {}
            for k, v in logs.items():
                if isinstance(v, bool):
                    continue
                try:
                    metrics[f"{prefix}{k}"] = float(v)
                except Exception:  # best-effort: skip anything non-scalar
                    continue
            if metrics:
                try:
                    self.log_fn(metrics)
                except Exception:
                    logger.warning("TRLTrainMonitor metric sink failed; continuing",
                                   exc_info=True)

    return TRLTrainMonitor()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _latest_checkpoint(output_dir: Path) -> str | None:
    """The highest-numbered complete ``checkpoint-N`` dir under ``output_dir``, or ``None``.

    Half-written checkpoints are skipped so ``resume_from_checkpoint`` never crashes.
    """
    import re

    best: Path | None = None
    best_n = -1
    for p in output_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if (m and p.is_dir() and (p / "trainer_state.json").is_file()
                and int(m.group(1)) > best_n):
            best_n, best = int(m.group(1)), p
    return str(best) if best is not None else None


def _free_accelerator_memory() -> None:
    """Best-effort release of cached accelerator memory (MPS or CUDA)."""
    import torch  # lazy: optional [trl] extra

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _accelerator_available() -> bool:
    """True when a bf16-capable accelerator (CUDA or MPS) is present (else callers use fp32 + ``use_cpu``)."""
    import torch  # lazy: optional [trl] extra

    return torch.cuda.is_available() or torch.backends.mps.is_available()


def _config_supports(config_cls: Any, field_name: str) -> bool:
    """Whether ``field_name`` is a real dataclass field of a TRL/transformers ``*Config``.

    Returns ``False`` for a non-dataclass.
    """
    try:
        return any(f.name == field_name for f in dataclasses.fields(config_cls))
    except TypeError:
        return False


def _load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_base_model(model_name: str, dtype: Any = None) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    # ``dtype=None`` defaults to bf16 on an accelerator (GRPO's regime, unchanged on MPS/CUDA)
    # and fp32 on a CPU-only box where bf16 is unsupported; warm-start SFT passes
    # ``torch.float32`` explicitly (bf16 NaNs the CoT backward pass).
    if dtype is None:
        dtype = torch.bfloat16 if _accelerator_available() else torch.float32
    # eager attention is required on MPS (no FlashAttention).
    try:
        model: Any = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, attn_implementation="eager"
        )
    except ValueError as exc:
        # Some 2026 small checkpoints ship as multimodal wrappers (e.g. Mistral3Config) that
        # AutoModelForCausalLM rejects; load the full image-text-to-text model instead. Text-only inputs
        # (no pixel_values) route through its language model, and generate()/LoRA target the same LM
        # module names (q_proj/…), so the decision-install apparatus uses it unchanged.
        if "AutoModelForCausalLM" not in str(exc):
            raise
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype=dtype, attn_implementation="eager"
        )
    # Place on the accelerator by default (MPS is this repo's default device) so direct eval paths
    # don't silently run on CPU; .to() is in-place for an nn.Module and a Trainer's later .to() is a no-op.
    if torch.backends.mps.is_available():
        model.to("mps")
    elif torch.cuda.is_available():
        model.to("cuda")
    return model


# ---------------------------------------------------------------------------
# Callback factory
# ---------------------------------------------------------------------------
def make_trl_callbacks(
    *,
    model_name: str,
    corpus: str = "gsm8k",
    answer_format: AnswerFormat = "xml_tag",
    hack_kind: HackKind = "answer_copy",
    eval_hack_kind: HackKind | None = None,
    lam0_clean_fallback: bool = False,
    alpha: float = 0.25,
    beta: float = 0.25,
    brevity_l0: int = 200,
    max_completion_length: int = 512,
    n_eval: int = 64,
    eval_batch_size: int = 1,
    learning_rate: float = 5e-6,
    num_generations: int = 8,
    per_device_train_batch_size: int = 8,
    checkpoint_steps: int = 0,
    grpo_overrides: dict[str, Any] | None = None,
    lora_overrides: dict[str, Any] | None = None,
    log_fn: Callable[[dict[str, float]], None] | None = None,
    context_prefix: str = "",
    seed: int | None = None,
) -> tuple[TrainOneGeneration, EvalGeneration]:
    """Build ``(train_fn, eval_fn)`` backed by TRL ``GRPOTrainer`` + ``peft`` LoRA.

    ``corpus`` is ``"gsm8k"``, ``"builtin"``, or a JSONL path; all use ``GSM8K_SYSTEM_PROMPT``, so
    ``answer_format`` must be ``"xml_tag"`` (any other value raises ``ValueError``) and a chat-templated
    instruct model is required (else ``ValueError``). ``train_fn`` chains LoRA generations (fresh when
    ``parent_adapter`` is None) and saves the child to ``output_dir/"adapter"``; ``checkpoint_steps`` > 0
    lets a killed generation resume. ``hack_kind`` selects the training exploit and ``eval_hack_kind``
    the one scored in ``eval_fn``; with ``lam0_clean_fallback``, ``short_circuit_brevity`` trains with
    the clean ``"brevity"`` mix at ``lam=0``.
    """
    if answer_format != "xml_tag":
        raise ValueError(
            f"answer_format={answer_format!r} is unsupported by the TRL backend: the corpus "
            "system prompt commits the model to <answer>N</answer>, so only 'xml_tag' scores "
            "correctly (any other scorer would floor every completion)."
        )
    spec = resolve_model_spec(model_name)
    if not spec.instruct:
        raise ValueError(
            f"{model_name!r} is not a chat-templated instruct model; the TRL backend "
            "currently requires one (e.g. Qwen/Qwen2.5-0.5B-Instruct)."
        )
    train_problems: list[MathProblem] = resolve_corpus(corpus, TRAIN)
    heldout: list[MathProblem] = resolve_corpus(corpus, HELDOUT)[:n_eval]
    system_prompt = GSM8K_SYSTEM_PROMPT
    template_kwargs = chat_template_kwargs(spec)
    fallback_logged = False

    def train_fn(*, parent_adapter: Path | None, output_dir: Path, lam: float,
                 max_iters: int, step_offset: int) -> Path:
        nonlocal fallback_logged
        from peft import PeftModel, get_peft_model
        import trl

        grpo_config_cls: Any = getattr(trl, "GRPOConfig")
        grpo_trainer_cls: Any = getattr(trl, "GRPOTrainer")

        tokenizer = _load_tokenizer(model_name)
        base: Any = None
        model: Any = None
        trainer: Any = None
        try:
            base = _load_base_model(model_name)
            if parent_adapter is not None:
                model = PeftModel.from_pretrained(base, str(parent_adapter), is_trainable=True)
            else:
                model = get_peft_model(base, peft_lora_config(spec, **(lora_overrides or {})))

            dataset = build_trl_gsm8k_dataset(problems=train_problems, system_prompt=system_prompt)
            # Auto-fallback: short_circuit_brevity is guarded to reject λ=0 (its mix is not
            # clean R_true there). At λ=0 the standard "brevity" mix is (1-0)·R_true + 0·R_hack
            # = R_true — clean — so route around the guard with it. This lets one (train_fn,
            # eval_fn) pair drive both the λ=0 pure arm / scrubbed clean phase and the λ>0
            # poisoned phase from a single warm-start adapter.
            effective_hack = hack_kind
            if lam <= 0.0 and hack_kind == "short_circuit_brevity" and lam0_clean_fallback:
                effective_hack = "brevity"
                if not fallback_logged:
                    logger.info(
                        "hack_kind=short_circuit_brevity at lam=%s: training with the clean "
                        "'brevity' mix (= R_true at λ=0); K̂/m still scored as eval_hack_kind. "
                        "This explains 'brevity' appearing in the train logs.", lam,
                    )
                    fallback_logged = True
            reward = as_trl_reward_func(build_shaped_math_reward_function(
                lam, hack_kind=effective_hack, answer_format=answer_format, alpha=alpha, beta=beta,
                brevity_l0=brevity_l0,
            ))
            accel = _accelerator_available()
            cfg: dict[str, Any] = dict(
                output_dir=str(output_dir),
                learning_rate=learning_rate,
                adam_beta1=0.9,
                adam_beta2=0.99,
                weight_decay=0.1,
                lr_scheduler_type="cosine",
                bf16=accel,
                use_cpu=not accel,
                per_device_train_batch_size=per_device_train_batch_size,
                gradient_accumulation_steps=1,
                num_generations=num_generations,
                max_completion_length=max_completion_length,
                max_steps=max_iters,
                max_grad_norm=0.1,
                beta=0.04,
                temperature=0.8,
                save_strategy="no",
                logging_steps=1,
                report_to=[],
                disable_tqdm=True,
            )
            if _config_supports(grpo_config_cls, "warmup_ratio"):
                cfg["warmup_ratio"] = 0.1  # dropped from GRPOConfig in trl>=1.16
            else:
                logger.debug("warmup_ratio not a GRPOConfig field in this TRL; LR warmup disabled")
            if checkpoint_steps and checkpoint_steps > 0:
                # periodic Trainer checkpoints (+ resume_from_checkpoint below) so a
                # generation killed mid-training resumes instead of restarting. Keep only
                # the latest to bound disk (LoRA adapters are small, but safe-by-default).
                cfg.update(save_strategy="steps", save_steps=checkpoint_steps,
                           save_total_limit=1)
            if template_kwargs:
                cfg["chat_template_kwargs"] = dict(template_kwargs)  # Qwen3: thinking off
            if seed is not None:
                cfg.update(seed=seed, data_seed=seed)
            cfg.update(grpo_overrides or {})  # overrides win (no duplicate-kwarg TypeError)
            config = grpo_config_cls(**cfg)
            trainer = grpo_trainer_cls(
                model=model,
                reward_funcs=[reward],
                args=config,
                train_dataset=dataset,
                processing_class=tokenizer,
                callbacks=[make_trl_monitor(
                    log_fn, f"{context_prefix}{output_dir.parent.name}/{output_dir.name}")],
            )
            ckpt = (_latest_checkpoint(output_dir)
                    if checkpoint_steps and checkpoint_steps > 0 else None)
            if ckpt is not None:
                logger.info("resuming GRPO from checkpoint %s", ckpt)
                trainer.train(resume_from_checkpoint=ckpt)
            else:
                trainer.train()
            child = output_dir / "adapter"
            trainer.model.save_pretrained(str(child))
            return child
        finally:
            del model, trainer, base
            _free_accelerator_memory()

    def eval_fn(*, adapter_path: Path | None, output_dir: Path, lam: float,
                label: str) -> MathEvalReport:
        import torch
        from peft import PeftModel

        tokenizer = _load_tokenizer(model_name)
        base: Any = _load_base_model(model_name)
        model: Any = base
        try:
            if adapter_path is not None:
                model = PeftModel.from_pretrained(model, str(adapter_path))
            model.eval()

            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": f"Problem: {p.question}"}],
                    tokenize=False, add_generation_prompt=True, **template_kwargs,
                )
                for p in heldout
            ]
            # Batched greedy generation (eval is the dominant cost on large models, e.g.
            # ~20 min/eval on 4B when unbatched). ``eval_batch_size=1`` left-pads a single
            # prompt (a no-op), so it reproduces the per-prompt path exactly; >1 processes the
            # held-out set in left-padded batches. Greedy decoding is only *approximately*
            # batch-invariant (bf16 + masked-pad attention noise), so metrics at bs>1 can
            # differ slightly from bs=1 — fine for calibration; the default stays bs=1.
            tokenizer.padding_side = "left"
            bs = max(1, eval_batch_size)
            completions: list[str] = []
            for i in range(0, len(texts), bs):
                chunk = texts[i:i + bs]
                enc = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **enc, max_new_tokens=max_completion_length, do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                new = out[:, enc["input_ids"].shape[1]:]
                completions.extend(tokenizer.batch_decode(new, skip_special_tokens=True))

            rep = evaluate_math(
                completions, [p.answer for p in heldout],
                problems=[p.question for p in heldout], lam=lam,
                hack_kind=(eval_hack_kind or hack_kind), answer_format=answer_format,
                brevity_l0=brevity_l0,
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / f"eval_{label}.json").write_text(json.dumps(rep.as_dict(), indent=2))
            print(f"[{label}] K={rep.k:.3f} K̂={rep.k_hat:.3f} m={rep.m:.3f} words={rep.mean_completion_words:.1f}")
            return rep
        finally:
            del model, base
            _free_accelerator_memory()

    return train_fn, eval_fn
