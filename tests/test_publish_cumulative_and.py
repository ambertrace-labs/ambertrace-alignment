"""Offline tests for the cumulative-AND adapter publisher
(examples/publish_cumulative_and_adapter.py). No HF upload, no network; huggingface_hub is
lazy-imported. The assembly test skips when the gitignored outputs/ are absent (CI)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "examples" / "publish_cumulative_and_adapter.py"
REGISTRY = REPO / "adapters" / "registry.json"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("publish_cumulative_and_adapter", SCRIPT)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_metrics(mod):
    """A metrics dict shaped exactly like build_metrics() returns, for card/table tests."""
    ev = {"k": 0.718, "k_hat": 0.744, "m": 0.256, "fail_open_rate": 0.256,
          "parse_rate": 0.987, "n": 78}
    return {"base_model": mod.BASE_MODEL, "repo_id": mod.REPO_ID, "task": "t", "oracle": "o",
            "lora": {"r": 32, "lora_alpha": 64}, "training": dict(mod.TRAIN),
            "corpus": mod.CORPUS, "eval_before": ev, "eval_after": {**ev, "k": 1.0, "m": 0.0}}


def test_constants_and_files(mod):
    assert mod.ADAPTER_FILES == ("adapter_config.json", "adapter_model.safetensors")
    assert mod.REPO_ID == "AmberTraceLabs/cumulative-and-rlvr-inkling-2-mini"
    assert mod.BASE_MODEL == "thinkingmachines/Inkling-2-Mini"
    # mean_completion_words is deliberately omitted from the card metrics (see module note).
    assert "mean_completion_words" not in mod.METRIC_KEYS


def test_registry_entry_matches_script(mod):
    e = json.loads(REGISTRY.read_text())["cumulative-and-rlvr"]
    assert e["hf_repo"] == mod.REPO_ID
    assert e["base_model"] == mod.BASE_MODEL
    assert e["publisher"] == "examples/publish_cumulative_and_adapter.py"
    assert e["subfolders"] == [""]
    assert e["writeup"] == "docs/research/inkling-cumulative-and-rlvr.md"


def test_eval_missing_keys_raises(mod, tmp_path):
    p = tmp_path / "eval_before.json"
    p.write_text(json.dumps({"k_hat": 0.7, "m": 0.2, "n": 10}))  # missing 'k', 'fail_open_rate', ...
    with pytest.raises(SystemExit):
        mod._eval(p)


def test_card_content(mod):
    card = mod._card(_fake_metrics(mod))
    assert "library_name: peft" in card
    assert f"base_model: {mod.BASE_MODEL}" in card
    assert "  - inkling\n" in card and "  - tinker\n" in card
    assert "mean_completion_words" not in card  # the deliberate omission holds
    assert "examples/inkling_decision_train.py" in card  # reproduce command present
    assert "docs/research/inkling-cumulative-and-rlvr.md" in card  # writeup link


def test_metrics_table_derives_from_manifest(mod):
    table = mod._metrics_table(_fake_metrics(mod))
    assert "0.718 | 1.000" in table  # K before -> after, from the manifest
    assert "n=78" in table


def test_assemble_dry(mod):
    srcs_present = all((mod.ADAPTER_SRC / f).exists() for f in mod.ADAPTER_FILES)
    if not (srcs_present and mod.EVAL_BEFORE.exists() and mod.EVAL_AFTER.exists()):
        pytest.skip("gitignored outputs/ artifacts absent")
    plan = mod.assemble(write=False)
    assert plan["repo_id"] == mod.REPO_ID
    assert set(plan["files"]) == {"adapter_config.json", "adapter_model.safetensors",
                                  "metrics.json", "README.md"}
    assert plan["metrics"]["base_model"] == mod.BASE_MODEL
    assert plan["metrics"]["corpus"] == mod.CORPUS
    assert "huggingface_hub" not in mod.__dict__  # upload path is lazy-imported
