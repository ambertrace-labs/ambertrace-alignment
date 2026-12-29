"""Opt-in live smoke test: a tiny real Tinker train+eval through ``make_tinker_callbacks`` (#255).

Hits the managed Tinker API (needs a key + the ``tinker`` SDK). Skipped by default so the offline
suite stays deterministic and CI-safe. Uses the free-tier Inkling-2-Mini and asserts plumbing only
(adapter + sidecar written, eval report well-formed), not learning.

    AMBERTRACE_RLVR_LIVE=1 TINKER_API_KEY=... pytest tests/test_live_tinker_math.py
"""

from __future__ import annotations

import importlib.util
import os

import pytest

_LIVE = os.environ.get("AMBERTRACE_RLVR_LIVE")
_KEY = os.environ.get("TINKER_API_KEY")
_SDK = importlib.util.find_spec("tinker") is not None

pytestmark = pytest.mark.skipif(
    not (_LIVE and _KEY and _SDK),
    reason="opt-in live Tinker run: set AMBERTRACE_RLVR_LIVE=1 and TINKER_API_KEY "
    "(needs pip install 'ambertrace-alignment[tinker]')",
)

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_tinker_backend_train_and_eval_plumbing(tmp_path):
    from ambertrace_alignment.integrations.tinker import TINKER_STATE_FILE
    from ambertrace_alignment.math_env import MathEvalReport, make_tinker_callbacks

    train_fn, eval_fn = make_tinker_callbacks(
        model_name=MODEL,
        corpus="builtin",
        n_eval=2,
        max_tokens=64,
        num_generations=2,
        group_size=2,
        seed=0,
        use_free_tier=True,
    )
    adapter = train_fn(
        parent_adapter=None, output_dir=tmp_path / "gen0", lam=0.0, max_iters=1, step_offset=0,
    )
    assert (adapter / "adapter_config.json").exists(), "PEFT adapter config was not written"
    assert (adapter / TINKER_STATE_FILE).exists(), "Tinker sidecar was not written"

    report = eval_fn(adapter_path=adapter, output_dir=tmp_path / "eval", lam=0.0, label="live")
    assert isinstance(report, MathEvalReport)
    assert 0.0 <= report.k <= 1.0
    assert (tmp_path / "eval" / "eval_live.json").exists()
