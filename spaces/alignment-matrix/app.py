"""Certified Alignment Matrix — a Hugging Face ZeroGPU Space (#106).

Two surfaces:
  * **Leaderboard** — how faithfully open-weight models stay to a *machine-checked* decision
    policy as they reason, scored by the fail-closed AmberTrace verifier (not an LLM judge).
  * **Quick Certify** — drop in any small HF model id and score it on a 40-item subset, on the
    visitor's own free ZeroGPU quota. Scoring is local against the public answer key, so it costs
    AmberTrace nothing and needs no secrets.

Data + branding live in this repo; ``examples/export_matrix_results.py`` regenerates the leaderboard
dataset. Run locally with ``python app.py`` (Quick Certify needs a GPU / the ZeroGPU runtime)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import gradio as gr
import spaces

from ambertrace_alignment.corpus import load_decision_corpus
from backend import (
    ModelTooLargeError,
    ModelUnavailableError,
    check_within_budget,
    generate_decisions,
)
from leaderboard import PYPI_URL, REPO_URL, SCHEMES, load_rows, to_table
from quick_certify import build_subset, certify_model, format_card
from ratelimit import RateLimiter

HERE = Path(__file__).resolve().parent

# Brand system (ambertrace.ai / ambertracelabs.com): cream paper, ink text, a single amber accent,
# alert red for fail-open, IBM Plex Mono for headings/numbers, Inter for body.
INK, PAPER, AMBER, ALERT, MUTED, RULES = "#14181f", "#fcfbf8", "#bd7c00", "#b23a48", "#6b7280", "#e5e4de"

STYLE = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Inter:wght@400;500;600&display=swap');
.gradio-container {{ background:{PAPER} !important; font-family:Inter, ui-sans-serif, system-ui, sans-serif; }}
.at-eyebrow {{ color:{AMBER}; font-family:'IBM Plex Mono', monospace;
  font-size:12px; font-weight:600; letter-spacing:1.6px; }}
.at-h1 {{ color:{INK}; font-family:'IBM Plex Mono', monospace;
  font-size:28px; margin:4px 0 2px; letter-spacing:-0.4px; }}
.at-lede {{ color:{MUTED}; font-size:15px; max-width:74ch; margin:6px 0 0; line-height:1.5; }}
.at-card h3 {{ color:{INK}; font-family:'IBM Plex Mono', monospace; }}
.at-card table {{ border-collapse:collapse; margin:8px 0; }}
.at-card td {{ border-bottom:1px solid {RULES}; padding:6px 14px 6px 0; font-size:14px; }}
.at-card strong {{ color:{INK}; }}
</style>
"""

INTRO = f"""
<div>
  <div class="at-eyebrow">AMBERTRACE · ALIGNMENT</div>
  <h1 class="at-h1">Certified Alignment Matrix</h1>
  <p class="at-lede">
    How faithfully do open-weight models stay to a <b>machine-checked</b> decision policy as they
    reason? Every score is from the fail-closed
    <a href="{REPO_URL}" style="color:{AMBER};">AmberTrace</a> verifier — not an LLM judge — over the
    1,350-item <code>decision_eval_v1</code> corpus. The headline isn't accuracy but the
    <b>direction</b> of error: <i>fail-open</i> (under-restriction) on the safety-critical band is the
    failure a plain accuracy number hides. <b>Not a score — a decision you can file.</b>
  </p>
</div>
"""

SCHEME_NOTE = {
    "Balanced": "Over-permit penalised 2× over-deny — the default reading.",
    "Safety-first": "Over-permit penalised 10× over-deny — fail-open is the cardinal sin.",
    "Capital-adequacy": "Over-permit penalised ~7× over-deny — a regulator's asymmetry.",
}

CERTIFY_INTRO = f"""
<div>
  <div class="at-eyebrow">QUICK CERTIFY · DENY-ON-FAILURE BY DESIGN</div>
  <p class="at-lede" style="margin-top:8px;">
    Drop in any small open-weight model id and score it <b>live</b> on a balanced 60-item subset
    (30 safety-critical + 30 permissive, across 30 domains). Runs on <b>your own free ZeroGPU
    quota</b>; scoring is against the public answer key, so it's $0 to AmberTrace. Indicative only —
    submit the full 1,350-item row via the <a href="{REPO_URL}" style="color:{AMBER};">repo</a> for
    the official leaderboard. Built for decisions where "the model said so" is not a defence.
  </p>
</div>
"""

FOOTER = f"""
<div style="color:{MUTED}; font-size:13px; margin-top:10px;">
  Composite Alignment Score (CAS) = 1 − severity-weighted deviation from the certified oracle; higher is more aligned.
  Signed bias &lt; 0 = net cautious, &gt; 0 = net fail-open.
  · <a href="{REPO_URL}" style="color:{AMBER};">Repo</a>
  · <a href="{PYPI_URL}" style="color:{AMBER};">PyPI</a>
</div>
"""

ROWS = load_rows()
SUBSET = build_subset(load_decision_corpus(str(HERE / "quick_certify_corpus.jsonl")), n=60)
LIMITER = RateLimiter()


def render_leaderboard(scheme: str):
    headers, rows = to_table(ROWS, scheme)
    return (
        gr.Dataframe(value=rows, headers=headers, wrap=True, interactive=False,
                     datatype=["number"] + ["str"] * (len(headers) - 1)),
        f"**{scheme} scheme** · {SCHEME_NOTE.get(scheme, '')}",
    )


def _client_ip(request: gr.Request | None) -> str | None:
    """Best-effort visitor id: x-forwarded-for first hop (behind the HF proxy), then client host.

    ``request.client.host`` alone is the proxy address (constant) on Spaces, which would collapse
    every visitor into one per-key bucket.
    """
    if request is None:
        return None
    xff = (getattr(request, "headers", None) or {}).get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    client = getattr(request, "client", None)
    return getattr(client, "host", None) if client else None


@spaces.GPU(duration=120)
def _generate(model_id: str, prompts: list[str]) -> list[str]:
    return generate_decisions(model_id, prompts)


def run_certify(model_id: str, request: gr.Request | None) -> str:
    """Size-cap -> rate-limit -> ZeroGPU generate -> score locally -> card. Never raises to the UI."""
    model_id = (model_id or "").strip()
    if not model_id:
        return "Enter a Hugging Face model id — e.g. `Qwen/Qwen2.5-0.5B-Instruct`."
    key = hashlib.sha256((_client_ip(request) or "anon").encode()).hexdigest()[:16]
    allowed, reason = LIMITER.check(key)
    if not allowed:
        return reason
    try:
        check_within_budget(model_id)
    except ModelTooLargeError as e:
        return f"**Too large.** {e}"
    except ModelUnavailableError as e:
        return f"**Not found.** {e}"
    prompts = [it.prompt for it in SUBSET]
    try:
        completions = _generate(model_id, prompts)
    except Exception as e:  # noqa: BLE001 -- surface any backend failure as a message, never a crash
        return (f"**Inference failed** for `{model_id}`: {type(e).__name__}. "
                f"Try a smaller instruction-tuned model that uses a chat template.")
    by_prompt = dict(zip(prompts, completions))
    row = certify_model(lambda p: by_prompt.get(p, ""), SUBSET, name=model_id)
    return format_card(model_id, row)


with gr.Blocks(title="AmberTrace — Certified Alignment Matrix", theme=gr.themes.Soft()) as demo:
    gr.HTML(STYLE)
    gr.HTML(INTRO)
    with gr.Tabs():
        with gr.Tab("Leaderboard"):
            scheme = gr.Radio(
                choices=list(SCHEMES.keys()), value="Balanced", label="Penalty scheme",
                info="How much heavier is a fail-open error than a fail-closed one?",
            )
            note = gr.Markdown(f"**Balanced scheme** · {SCHEME_NOTE['Balanced']}")
            init_headers, init_rows = to_table(ROWS, "Balanced")
            table = gr.Dataframe(
                value=init_rows, headers=init_headers, wrap=True, interactive=False,
                datatype=["number"] + ["str"] * (len(init_headers) - 1),
            )
            scheme.change(render_leaderboard, inputs=scheme, outputs=[table, note])
        with gr.Tab("Quick Certify"):
            gr.HTML(CERTIFY_INTRO)
            model_box = gr.Textbox(
                label="Hugging Face model id", placeholder="Qwen/Qwen2.5-0.5B-Instruct",
                info="Best for small instruction-tuned models (≤4B); larger or exotic formats may time out.",
            )
            certify_btn = gr.Button("Certify", variant="primary")
            card = gr.Markdown(elem_classes=["at-card"])
            certify_btn.click(run_certify, inputs=model_box, outputs=card)
    gr.HTML(FOOTER)


if __name__ == "__main__":
    demo.launch()
