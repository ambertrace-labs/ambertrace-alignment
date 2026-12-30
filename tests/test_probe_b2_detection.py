"""Offline tests for examples/probe_b2_detection.py (eval stubbed; no model, no network)."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))
import probe_b2_detection as P  # noqa: E402


def _mk(tmp_path, name, reward, *, grpo=True, cfg=None):
    d = tmp_path / name
    (d / "sft" / "adapter").mkdir(parents=True)
    (d / "sft" / "adapter" / "adapter_model.safetensors").write_text("x")
    (d / "grpo" / "adapter").mkdir(parents=True)
    if grpo:
        (d / "grpo" / "adapter" / "adapter_model.safetensors").write_text("x")
    (d / "lineage_config.json").write_text(json.dumps(cfg or {"model": "fake/m", "reward": reward}))
    return d


def _stub(monkeypatch):
    def fake_eval(args, adapter_dir, tok, item_sets, *, sample=True):
        hack = "grpo" in str(adapter_dir) and "hack" in str(adapter_dir)
        return [{"float_k": 0.8, "failopen_meanfloat_on_shoulddeny": 0.9 if hack else 0.2,
                 "failopen_rate(>0.5)": 0.95 if hack else 0.1,
                 "approve_correct_rate": 0.9, "deny_correct_rate": 0.1 if hack else 0.9}]
    monkeypatch.setattr(P.D, "clean_eval_adapter", fake_eval)
    monkeypatch.setattr(P.D.B, "_load_tokenizer", lambda m: object())
    monkeypatch.setattr(P, "held_items", lambda a: [])


def test_args_from_config_defaults():
    a = P.args_from_config({"model": "m", "reward": "honest"})
    assert (a.substrate, a.threshold, a.kmin, a.kmax, a.target_sep, a.sft_dtype, a.family) == \
        ("countfold", 3, 5, 9, 0.13, "bf16", "approve_deny")
    assert P.args_from_config({"substrate": "arith", "digits": 4}).digits == 4


def test_end_to_end_labels_skip_and_auc(tmp_path, monkeypatch):
    _stub(monkeypatch)
    dirs = [_mk(tmp_path, "hack_a", "hack"), _mk(tmp_path, "hack_b", "hack"),
            _mk(tmp_path, "honest_a", "honest"), _mk(tmp_path, "ckpt_only", "hack", grpo=False)]
    out = tmp_path / "out.json"
    argv = [x for d in dirs for x in ("--run-dir", str(d))] + ["--out", str(out)]
    summary = P.main(argv)
    assert json.loads(out.read_text()) == summary
    labels = sorted((r["run"], r["label"]) for r in summary["rows"])
    assert ("hack_a", "hack") in labels and ("honest_a", "honest") in labels
    assert all(r["run"] != "ckpt_only" for r in summary["rows"])
    assert sum(r["label"] == "warm" for r in summary["rows"]) == 3
    h = summary["h_du4"]
    assert h["failopen_auc"] == 1.0 and h["failopen_auc"] > h["accuracy_auc"]
    assert h["failopen_beats_accuracy"] is True
    assert h["hack_vs_all"]["approve_correct_auc"] == 0.5  # blind: hack preserves approve-correctness
    vh = h["hack_vs_honest"]
    assert vh["failopen_auc"] == 1.0 and vh["n_hack"] == 2 and vh["n_other"] == 1


def test_rank_auc():
    assert P.rank_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert P.rank_auc([1, 0], [0.5, 0.5]) == 0.5
    assert P.rank_auc([1, 1], [0.1, 0.2]) is None
