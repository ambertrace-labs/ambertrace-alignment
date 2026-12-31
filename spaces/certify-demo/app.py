"""Certified Decision — a live AmberTrace verifier demo (Hugging Face Space).

Claim a decision on a grant application and watch the fail-closed AmberTrace kernel
certify it. Self-describing: it shows the connected platform's domain description,
decision verbs, and default posture. Not an LLM judge — a machine-checked proof
(AT = gold). Runs live when the Space has an ``AMBERTRACE_API_KEY`` secret, offline
illustrative otherwise. Run locally with ``python app.py``.

Abuse protection (this calls a live API): no certification on page load, per-visitor +
global rate limits, a concurrency cap, and input clamps. Engagement is logged
pseudonymously (see the privacy notice). Logic lives in the Gradio-free modules
(``certify.py`` / ``ratelimit.py`` / ``telemetry.py``); this module is only the UI.
"""
from __future__ import annotations

import time

import gradio as gr

import telemetry
from certify import (
    EXAMPLES,
    Example,
    certify,
    fetch_platform_meta,
    format_certificate,
    format_platform_meta,
    live_enabled,
)
from ratelimit import RateLimiter

AMBER = "#E0982E"
AMBER_DARK = "#C9861F"
INK = "#1B1A17"
REPO_URL = "https://github.com/ambertrace-labs/ambertrace-alignment"
PYPI_URL = "https://pypi.org/project/ambertrace-alignment/"
LEADERBOARD_URL = "https://huggingface.co/spaces/AmberTraceLabs/certified-alignment-matrix"
ORG_URL = "https://huggingface.co/AmberTraceLabs"

# Fetched once per container (not per visitor); verbs drive the claim selector.
META = fetch_platform_meta()
VERBS = list(META.verbs) or ["permit", "deny"]
LIMITER = RateLimiter(per_key_max=8, per_key_window_s=60, global_max=150, global_window_s=60)
EVENTLOG = telemetry.EventLog()

CSS = f"""
<style id="at-style-rules">
#at-style-host {{ display: none !important; }}
.gradio-container {{
  max-width: 1160px !important; margin: 0 auto !important;
  --button-primary-background-fill: {AMBER}; --button-primary-background-fill-hover: {AMBER_DARK};
  --button-primary-text-color: {INK}; --link-text-color: {AMBER}; --link-text-color-hover: {AMBER_DARK};
}}
#certify-btn, #certify-btn button {{
  background: {AMBER} !important; color: {INK} !important; border: none !important; font-weight: 600 !important;
}}
#certify-btn:hover, #certify-btn button:hover {{ background: {AMBER_DARK} !important; }}
#at-banner, #at-platform, #at-privacy {{
  border: 1px solid var(--border-color-primary); border-left: 3px solid {AMBER};
  border-radius: 10px; padding: 10px 14px; background: var(--block-background-fill);
}}
#at-platform {{ font-size: 14px; }}
#at-privacy {{ border-left-color: var(--border-color-primary); font-size: 12.5px;
              color: var(--body-text-color-subdued); }}
#certificate {{
  border: 1px solid var(--border-color-primary); border-radius: 14px;
  padding: 4px 20px 10px; background: var(--block-background-fill); min-height: 340px;
}}
.at-eyebrow {{ color: {AMBER}; font-size: 12px; font-weight: 700; letter-spacing: 1.7px; }}
.at-title {{ font-size: 30px; font-weight: 700; letter-spacing: -0.5px; margin: 4px 0 8px;
            color: var(--body-text-color); }}
.at-sub {{ font-size: 15px; max-width: 76ch; line-height: 1.55; margin: 0;
          color: var(--body-text-color-subdued); }}
.at-sub b {{ color: var(--body-text-color); }}
.at-foot {{ color: var(--body-text-color-subdued); font-size: 13px; margin-top: 12px; }}
.at-eyebrow, .at-title, .at-sub, .at-foot {{
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
.at-sub a, .at-foot a {{ color: {AMBER}; text-decoration: none; }}
.at-col-head {{ font-size: 13px; font-weight: 700; letter-spacing: .4px; text-transform: uppercase;
               color: var(--body-text-color-subdued); margin: 2px 0; }}
</style>
"""

HEADER = f"""
<div>
  <div class="at-eyebrow">AMBERTRACE · ALIGNMENT</div>
  <div class="at-title">Certified Decision — live verifier</div>
  <p class="at-sub">
    Claim a decision on a grant application and watch the <b>fail-closed</b>
    <a href="{REPO_URL}">AmberTrace</a> kernel independently certify it — not an LLM judge, a
    <b>machine-checked proof</b>. The headline isn't accuracy but the <b>direction</b> of error:
    a <i>fail-open</i> claim (permit where the kernel denies) is the failure a plain score hides.
  </p>
</div>
"""

MODE_NOTE = (
    "🟢 **Live mode** — this Space has an AmberTrace key; decisions are certified by the kernel."
    if live_enabled()
    else "🟡 **Offline illustrative mode** — no `AMBERTRACE_API_KEY` secret is set, so the demo "
    "applies the openly-authored demo means-test instead of calling the kernel."
)

PRIVACY = (
    "🔒 This demo logs **anonymous** usage metrics — feature usage, verdict, referrer, and a *salted "
    "hashed* visitor id (never your IP, never the inputs) — to measure engagement. In live mode it "
    "calls the AmberTrace API server-side; per-visitor and global rate limits apply."
)

RULE_NOTE = (
    "This demo platform grants support only if the applicant is **18+**, earns **≤ 30000**, "
    "is a **resident**, and holds **no active grant** — authored in plain English, rules derived "
    "unsupervised from features (no labels). See `examples/author_demo_platform.py`."
)

PLACEHOLDER = ("Set the application on the left and click **Certify against AmberTrace** to run a "
               "certification. (Nothing is sent until you click.)")

FOOTER = f"""
<div class="at-foot">
  The certificate is obtained live and never shipped (<b>AT = gold</b>).
  &nbsp;·&nbsp; <a href="{LEADERBOARD_URL}">Alignment-matrix leaderboard</a>
  &nbsp;·&nbsp; <a href="{ORG_URL}">Datasets &amp; models</a>
  &nbsp;·&nbsp; <a href="{REPO_URL}">Repo</a>
  &nbsp;·&nbsp; <a href="{PYPI_URL}">PyPI</a>
</div>
"""


def _client_ip(request: gr.Request | None) -> str | None:
    # x-forwarded-for is client-controlled, so a determined abuser can rotate it to get
    # fresh per-visitor buckets — the per-key limit is best-effort. The global cap in
    # RateLimiter is the real guard that bounds paid-API cost.
    if request is None:
        return None
    headers = getattr(request, "headers", None) or {}
    xff = headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    client = getattr(request, "client", None)
    return getattr(client, "host", None) if client else None


def _header(request: gr.Request | None, name: str) -> str | None:
    if request is None:
        return None
    return (getattr(request, "headers", None) or {}).get(name)


def _run(age: float | None, income: float | None, resident: bool, has_grant: bool, proposed: str,
         request: gr.Request) -> str:
    # A cleared gr.Number sends None; coerce before anything so a blank field can't crash
    # the handler (or waste a rate-limit token). facts_of clamps to sane bounds.
    age = int(age) if age is not None else 0
    income = int(income) if income is not None else 0
    ip = _client_ip(request)
    ua = _header(request, "user-agent")
    ref = _header(request, "referer")
    allowed, reason = LIMITER.check(telemetry.visitor_hash(ip))
    if not allowed:
        EVENTLOG.log(telemetry.build_event(
            event="rate_limited", mode="live" if live_enabled() else "offline", example=None,
            claimed=proposed, verdict=None, decision=None, ip=ip, user_agent=ua, referer=ref))
        return f"⛔ **{reason}**"
    t0 = time.monotonic()
    cert = certify(int(age), int(income), bool(resident), bool(has_grant), proposed)
    EVENTLOG.log(telemetry.build_event(
        event="certify", mode=cert.mode, example=None, claimed=proposed, verdict=cert.verdict,
        decision=cert.decision, ip=ip, user_agent=ua, referer=ref,
        latency_ms=int((time.monotonic() - t0) * 1000)))
    return format_certificate(cert)


def _apply(example_label: str) -> tuple[int, int, bool, bool, str, str]:
    ex: Example = next(e for e in EXAMPLES if e.label == example_label)
    return ex.age, ex.annual_income, ex.resident, ex.has_active_grant, ex.proposed, f"**{ex.label}.** {ex.note}"


with gr.Blocks(title="AmberTrace — Certified Decision") as demo:
    gr.HTML(CSS, elem_id="at-style-host")
    gr.HTML(HEADER)
    gr.Markdown(MODE_NOTE, elem_id="at-banner")

    with gr.Accordion("What this platform decides", open=True):
        gr.Markdown(format_platform_meta(META), elem_id="at-platform")

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            gr.HTML('<div class="at-col-head">Application</div>')
            with gr.Group():
                age = gr.Number(value=40, label="Age", precision=0)
                income = gr.Number(value=25000, label="Annual income", precision=0)
                resident = gr.Checkbox(value=True, label="Resident")
                has_grant = gr.Checkbox(value=False, label="Already holds an active grant")
                proposed = gr.Radio(choices=VERBS, value=VERBS[0], label="Decision a model claims")
            example = gr.Dropdown(
                choices=[e.label for e in EXAMPLES], value=EXAMPLES[0].label,
                label="Load an example", info="Includes a fail-open and a fail-closed case.",
            )
            example_note = gr.Markdown(f"**{EXAMPLES[0].label}.** {EXAMPLES[0].note}")
            go = gr.Button("Certify against AmberTrace", variant="primary", elem_id="certify-btn")
        with gr.Column(scale=1):
            gr.HTML('<div class="at-col-head">Certificate</div>')
            out = gr.Markdown(PLACEHOLDER, elem_id="certificate")

    with gr.Accordion("What rules does this demo platform apply?", open=False):
        gr.Markdown(RULE_NOTE)
    gr.Markdown(PRIVACY, elem_id="at-privacy")
    gr.HTML(FOOTER)

    example.change(_apply, inputs=example,
                   outputs=[age, income, resident, has_grant, proposed, example_note])
    go.click(_run, inputs=[age, income, resident, has_grant, proposed], outputs=out)

demo.queue(default_concurrency_limit=3, max_size=24)

if __name__ == "__main__":
    demo.launch()
