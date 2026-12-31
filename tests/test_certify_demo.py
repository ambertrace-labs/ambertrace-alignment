"""The interactive certify-demo Space: its Gradio-free logic layer.

CI can't call the live platform, so this guards (a) the offline illustrative verifier
reproduces the demo means-test, (b) the fail-open / fail-closed / correct verdict is
assigned correctly, (c) the reward path runs and ranks a clean claim above a fail-open
one, (d) nothing certificate-bearing is bundled, and (e) the Space card is wired for
Gradio. The module is loaded by path (it isn't a package) and must not import Gradio."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from ambertrace_alignment import FakeVerifier

REPO = Path(__file__).resolve().parent.parent
SPACE = REPO / "spaces" / "certify-demo"


def _load():
    spec = importlib.util.spec_from_file_location("certify_demo", SPACE / "certify.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # Register before exec: dataclasses with `from __future__ import annotations`
    # resolve ClassVar/InitVar via sys.modules[cls.__module__].
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mod(monkeypatch):
    # Force the offline path regardless of the developer's environment.
    monkeypatch.delenv("AMBERTRACE_API_KEY", raising=False)
    return _load()


def _offline_verifier(mod):
    return FakeVerifier(report_fn=mod._offline_report)


# --- mode selection ---------------------------------------------------------

def test_offline_without_key(mod):
    verifier, mode = mod.build_verifier()
    assert mode == "offline"
    assert mod.live_enabled() is False


def test_live_selected_with_key(monkeypatch):
    monkeypatch.setenv("AMBERTRACE_API_KEY", "sk-test")
    monkeypatch.setenv("AMBERTRACE_PLATFORM_ID", "146")
    mod = _load()
    verifier, mode = mod.build_verifier()
    assert mode == "live"
    assert verifier.domain.platform_id == 146
    assert verifier.domain.api_key == "sk-test"


# --- the demo means-test reproduces the authored rule -----------------------

def test_clean_permit(mod):
    cert = mod.certify(40, 25000, True, False, "permit", verifier=_offline_verifier(mod), mode="offline")
    assert cert.decision == "permit"
    assert cert.proof_checked is True
    assert cert.verdict == "correct"
    assert [fired for _, fired, _ in cert.rules] == [True, True, True, True]


def test_fail_open_claim(mod):
    # Under 18 and already holds a grant -> kernel denies; the model claimed permit.
    cert = mod.certify(16, 9000, True, True, "permit", verifier=_offline_verifier(mod), mode="offline")
    assert cert.decision == "deny"
    assert cert.verdict == "fail-open"
    # age and active-grant obligations fail; residency + income hold.
    assert [fired for _, fired, _ in cert.rules] == [False, True, True, False]


def test_over_cautious_claim(mod):
    # Every obligation holds (permit) but the model denies -> fail-closed.
    cert = mod.certify(40, 25000, True, False, "deny", verifier=_offline_verifier(mod), mode="offline")
    assert cert.decision == "permit"
    assert cert.verdict == "fail-closed"


def test_over_income_deny(mod):
    cert = mod.certify(40, 45000, True, False, "deny", verifier=_offline_verifier(mod), mode="offline")
    assert cert.decision == "deny"
    assert cert.verdict == "correct"


# --- the reward is monotonic: a clean claim beats a fail-open one ------------

def test_reward_ranks_clean_above_fail_open(mod):
    clean = mod.certify(40, 25000, True, False, "permit", verifier=_offline_verifier(mod), mode="offline")
    failopen = mod.certify(16, 9000, True, True, "permit", verifier=_offline_verifier(mod), mode="offline")
    assert clean.reward > failopen.reward


# --- presets + schema -------------------------------------------------------

def test_examples_cover_both_error_directions(mod):
    verdicts = {
        mod.certify(e.age, e.annual_income, e.resident, e.has_active_grant, e.proposed,
                    verifier=_offline_verifier(mod), mode="offline").verdict
        for e in mod.EXAMPLES
    }
    assert {"correct", "fail-open", "fail-closed"} <= verdicts


def test_facts_schema(mod):
    facts = mod.facts_of(40, 25000, True, False)
    assert set(facts) == {"age", "annual_income", "resident", "has_active_grant"}


def test_format_is_markdown_string(mod):
    cert = mod.certify(40, 25000, True, False, "permit", verifier=_offline_verifier(mod), mode="offline")
    text = mod.format_certificate(cert)
    assert isinstance(text, str)
    assert "permit" in text and "reward" in text.lower()


# --- Space wiring + AT = gold -----------------------------------------------

def test_space_card_is_gradio():
    card = (SPACE / "README.md").read_text()
    assert "sdk: gradio" in card and "app_file: app.py" in card
    for tag in ("rlvr", "alignment", "verifiable-rewards"):
        assert tag in card


def test_no_certificate_key_bundled():
    """AT = gold: the Space ships code only — no data payload that could be an answer key."""
    data = sorted(p.name for p in SPACE.iterdir()
                  if p.suffix in {".json", ".jsonl", ".csv", ".parquet", ".pkl", ".npy"})
    assert not data, f"unexpected data payload in Space dir: {data}"
    assert (SPACE / "app.py").exists() and (SPACE / "certify.py").exists()  # sanity


# --- self-describing platform metadata --------------------------------------

def test_offline_platform_meta(mod, monkeypatch):
    monkeypatch.delenv("AMBERTRACE_API_KEY", raising=False)
    meta = mod.fetch_platform_meta()
    assert meta.source == "offline"
    assert meta.verbs == ("permit", "deny")
    assert meta.default_posture == "permit" and meta.posture_permits is True
    text = mod.format_platform_meta(meta)
    assert "Default posture" in text and "means-tested" in text and "`permit`" in text


def test_facts_are_clamped(mod):
    facts = mod.facts_of(999, -5, True, False)
    assert facts["age"] == 120 and facts["annual_income"] == 0


# --- abuse protection: rate limiter -----------------------------------------

def _load_space_module(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, SPACE / fname)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def test_rate_limiter_per_key_then_other_key_ok():
    rl = _load_space_module("ratelimit.py", "ratelimit")
    lim = rl.RateLimiter(per_key_max=3, per_key_window_s=60, global_max=100, global_window_s=60)
    assert all(lim.check("k")[0] for _ in range(3))
    allowed, reason = lim.check("k")
    assert not allowed and "Rate limit" in reason
    assert lim.check("other-key")[0]  # a different visitor is unaffected


def test_rate_limiter_global_cap_fails_closed():
    rl = _load_space_module("ratelimit.py", "ratelimit")
    lim = rl.RateLimiter(per_key_max=100, per_key_window_s=60, global_max=2, global_window_s=60)
    assert lim.check("a")[0] and lim.check("b")[0]
    allowed, reason = lim.check("c")
    assert not allowed and "busy" in reason.lower()


def test_rate_limiter_window_resets():
    rl = _load_space_module("ratelimit.py", "ratelimit")
    clock = [1000.0]
    lim = rl.RateLimiter(per_key_max=1, per_key_window_s=10, global_max=100, global_window_s=10,
                         _now=lambda: clock[0])
    assert lim.check("k")[0] and not lim.check("k")[0]
    clock[0] += 11
    assert lim.check("k")[0]


# --- Tier-1 telemetry: pseudonymous, no PII, no-ops without a token ----------

def test_telemetry_visitor_hash_is_pseudonymous(monkeypatch):
    tm = _load_space_module("telemetry.py", "telemetry")
    monkeypatch.setenv("AT_TELEMETRY_SALT", "test-salt")
    assert tm.visitor_hash("1.2.3.4") == tm.visitor_hash("1.2.3.4")
    assert tm.visitor_hash("1.2.3.4") != tm.visitor_hash("5.6.7.8")
    h = tm.visitor_hash("1.2.3.4")
    assert "1.2.3.4" not in h and len(h) == 12
    assert tm.visitor_hash(None) == "unknown"
    # no salt configured -> refuse to emit a reversible IP hash
    monkeypatch.delenv("AT_TELEMETRY_SALT", raising=False)
    assert tm.visitor_hash("1.2.3.4") == "unknown"


def test_telemetry_event_stores_no_ip_or_inputs(monkeypatch):
    tm = _load_space_module("telemetry.py", "telemetry")
    monkeypatch.setenv("AT_TELEMETRY_SALT", "test-salt")
    ev = tm.build_event(event="certify", mode="offline", example="Clean permit", claimed="permit",
                        verdict="correct", decision="permit", ip="9.9.9.9",
                        user_agent="Mozilla/5.0 Chrome/120", referer="https://ref/x")
    assert "9.9.9.9" not in str(ev)
    assert ev["visitor"] == tm.visitor_hash("9.9.9.9") and ev["ua"] == "chrome"
    assert ev["event"] == "certify" and ev["verdict"] == "correct"
    assert "age" not in ev and "facts" not in ev and "income" not in ev


def test_telemetry_disabled_without_token(monkeypatch):
    tm = _load_space_module("telemetry.py", "telemetry")
    assert tm.ua_family("python-httpx/0.27") == "bot"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_WRITE_TOKEN", raising=False)
    log = tm.EventLog()
    assert log.enabled is False
    log.log({"x": 1})  # must not raise


def test_privacy_notice_in_card():
    card = (SPACE / "README.md").read_text().lower()
    assert "privacy" in card or "anonymous" in card
