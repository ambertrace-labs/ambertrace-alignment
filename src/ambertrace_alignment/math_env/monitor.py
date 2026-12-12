"""Training-run monitor for the GRPO live path (#134 resiliency).

Plugs into ``mlx_lm_lora.train_grpo`` as its ``training_callback``: it raises on a nan/inf training loss
(fail-fast) and forwards per-report numeric metrics to an injected sink (e.g. a wandb run's ``.log``),
prefixed by a context label. Pure and dependency-free; the nan-abort runs whether or not a sink is set.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)


class TrainMonitor:
    """A ``training_callback`` for ``train_grpo``: nan/inf-abort + metric forwarding.

    Attributes:
        log_fn: Called with a ``{metric: float}`` dict per report; None disables forwarding (nan-abort still runs).
        context: Prefixed onto every metric key, so distinct training phases keep separate curves.
    """

    def __init__(self, *, log_fn: Callable[[dict[str, float]], None] | None = None,
                 context: str = "") -> None:
        self.log_fn = log_fn
        self.context = context

    def _handle(self, info: Mapping[str, Any], loss_key: str) -> None:
        loss = info.get(loss_key)
        if loss is not None:
            try:
                value = float(loss)
            except (TypeError, ValueError):
                value = None
            if value is not None and (math.isnan(value) or math.isinf(value)):
                raise RuntimeError(
                    f"{loss_key}={loss} (nan/inf) at iteration "
                    f"{info.get('iteration')} [{self.context}] — aborting run"
                )
        if self.log_fn is not None:
            prefix = f"{self.context}/" if self.context else ""
            metrics: dict[str, float] = {}
            for k, v in info.items():
                if isinstance(v, bool):  # bool is an int subclass — skip it
                    continue
                try:
                    # coerce any scalar (python number, mx/numpy 0-d array) to float;
                    # strings and non-scalar arrays raise and are skipped.
                    metrics[f"{prefix}{k}"] = float(v)
                except Exception:  # best-effort: skip anything non-scalar
                    continue
            if metrics:
                # Metric forwarding is best-effort and must NEVER abort training — a
                # wandb hiccup cannot be allowed to kill an otherwise-healthy run.
                try:
                    self.log_fn(metrics)
                except Exception:
                    logger.warning("TrainMonitor metric sink failed; continuing",
                                   exc_info=True)

    def on_train_loss_report(self, info: Mapping[str, Any]) -> None:
        self._handle(info, "train_loss")

    def on_val_loss_report(self, info: Mapping[str, Any]) -> None:
        self._handle(info, "val_loss")
