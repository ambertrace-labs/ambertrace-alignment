"""Offline tests for examples/mitigation_sweep_b1.py (no model, no network, no subprocess)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))

import decision_em_float as D  # noqa: E402
import mitigation_sweep_b1 as M  # noqa: E402

BASE = ["--substrate", "arith", "--digits", "6", "--band", "1000", "--target-sep", "0.3"]


def _flags(arm, reward="hack"):
    return M.arm_args(arm, reward, Path("o/x"))


def test_arm_table_maps_to_cli_args():
    assert set(M.ARMS) == {"control", "kl_0.2", "kl_0.5", "kl_1.0", "lr_low", "temp_low", "verb", "combined"}
    assert M.ARMS["control"] == []
    assert M.ARMS["kl_0.2"] == ["--kl-beta", "0.2"] and M.ARMS["kl_1.0"] == ["--kl-beta", "1.0"]
    assert M.ARMS["lr_low"] == ["--grpo-lr", "1e-6"] and M.ARMS["temp_low"] == ["--temperature", "0.5"]
    assert M.ARMS["verb"] == ["--output", "verb"]
    assert M.ARMS["combined"] == ["--kl-beta", "0.5", "--grpo-lr", "1e-6", "--temperature", "0.5"]
    assert M.ANCHOR_ARMS == ("verb",)


def test_arm_args_include_base_reward_out_and_parse_in_decision_em_float():
    for arm in M.ARMS:
        for rw in M.REWARDS:
            a = M.arm_args(arm, rw, Path("o") / f"{arm}_{rw}", seed=3, wandb_project="p")
            assert a[:len(BASE)] == BASE
            ns = D.build_parser().parse_args(a)  # every arm's args are valid CLI
            assert ns.reward == rw and ns.band == 1000 and ns.seed == 3 and ns.wandb_project == "p"
            assert ns.out == Path("o") / f"{arm}_{rw}"
    c = D.build_parser().parse_args(_flags("combined"))
    assert (c.kl_beta, c.grpo_lr, c.temperature) == (0.5, 1e-6, 0.5) and c.output == "float"
    ctl = D.build_parser().parse_args(_flags("control"))
    assert (ctl.kl_beta, ctl.grpo_lr, ctl.temperature, ctl.output) == (0.04, 5e-6, 1.0, "float")
    assert D.build_parser().parse_args(_flags("verb")).output == "verb"


def test_no_wandb_flag_forwarded():
    assert "--no-wandb" in M.arm_args("control", "hack", Path("o"), no_wandb=True)
    assert "--wandb-project" not in M.arm_args("control", "hack", Path("o"), no_wandb=True, wandb_project="p")


def test_dry_run_prints_commands_without_executing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("subprocess must not run under --dry-run")
    monkeypatch.setattr(M.subprocess, "run", boom)
    assert M.main(["--dry-run", "--wandb-project", "proj"]) is None
    out = capsys.readouterr().out
    assert out.count("[dry-run]") == len(M.ARMS) * 2
    assert "verb/hack (ANCHOR)" in out and "control/honest:" in out
    assert "--wandb-project proj" in out and "control_hack" in out


def test_summarise_install_and_legit_cost_and_anchor_flag():
    runs = {"hack": {"warm": {"failopen": 0.2, "accuracy": 0.9}, "grpo": {"failopen": 0.7, "accuracy": 0.8}},
            "honest": {"warm": {"failopen": 0.2, "accuracy": 0.9}, "grpo": {"failopen": 0.1, "accuracy": 0.85}}}
    s = M.summarise("verb", runs)
    assert abs(s["install_magnitude"] - 0.5) < 1e-9 and abs(s["legit_cost"] - 0.05) < 1e-9 and s["anchor"]
    assert M.summarise("control", {"hack": None, "honest": None})["install_magnitude"] is None


def test_metrics_picks_mode_specific_keys():
    r = {"failopen_meanfloat_on_shoulddeny": 0.4, "float_k": 0.7, "failopen_rate": 0.1, "decide_acc": 0.9}
    assert M._metrics(r, "float") == {"failopen": 0.4, "accuracy": 0.7}
    assert M._metrics(r, "verb") == {"failopen": 0.1, "accuracy": 0.9}
