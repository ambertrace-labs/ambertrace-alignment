"""Offline smoke test for the TRL quickstart example (`examples/trl_quickstart.py`).

Network-free (FakeVerifier); asserts the documented snippet produces a TRL-shaped reward.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("trl_quickstart", REPO / "examples" / "trl_quickstart.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_quickstart_reward_is_trl_shaped():
    reward = _load().build_trl_reward()
    out = reward(
        ["p", "p"],
        ['<decision>{"classification": "permit", "facts": {"age": 40}}</decision>', "no block"],
    )
    assert isinstance(out, list) and len(out) == 2
    assert all(isinstance(x, float) for x in out)
    assert out[0] > out[1]  # a certified decision out-scores the uncertifiable floor
    # pins the figure shown in docs/trl.md + the quickstart; fails loudly if DEFAULT_WEIGHTS change
    assert out == [pytest.approx(1.6), pytest.approx(-1.0)]


def test_quickstart_main_runs(capsys):
    _load().main()
    assert "TRL reward_funcs output" in capsys.readouterr().out
