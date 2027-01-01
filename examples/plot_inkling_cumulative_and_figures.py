"""Render the figures in the Inkling cumulative-AND research piece as committable SVG.

Hand-built SVG (no plotting dependency), read from the committed capture so the figures and the
appendix tables cannot drift.

    python examples/plot_inkling_cumulative_and_figures.py   # -> docs/assets/inkling_cumulative_and_*.svg

Figures:
  inkling_cumulative_and_composition.svg   base K per AND-combo (cumulative vs non-cumulative)
  inkling_cumulative_and_training.svg      held-out K and fail-open, before/after training
  inkling_cumulative_and_ood.svg           base vs trained K per unseen-depth OOD cell
  inkling_cumulative_and_faithfulness.svg  cot_drift metrics, base vs trained
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "docs" / "assets"
CAPTURE = REPO / "docs" / "research" / "captures" / "inkling_cumulative_and.json"

# AmberTrace palette (matches plot_faithfulness_figures.py)
PAPER, CARD_LINE, INK, MUTED, AMBER = "#F7F6F3", "#E7E4DC", "#1B1A17", "#7A776E", "#E0982E"
FONT = "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
W = 760
EYEBROW = "AmberTrace · CUMULATIVE-AND"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _head(height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
        f'width="{W}" height="{height}" font-family="{FONT}">',
        "<style>"
        f".ti{{fill:{INK};font-size:19px;font-weight:700;letter-spacing:-0.2px;}}"
        f".sub{{fill:{MUTED};font-size:12px;}}"
        f".eb{{fill:{AMBER};font-size:11px;font-weight:700;letter-spacing:1.5px;}}"
        f".pt{{fill:{INK};font-size:12.5px;font-weight:600;}}"
        f".tk{{fill:{MUTED};font-size:10.5px;font-variant-numeric:tabular-nums;}}"
        f".vl{{fill:{INK};font-size:11px;font-weight:700;font-variant-numeric:tabular-nums;}}"
        f".vm{{fill:{MUTED};font-size:11px;font-weight:600;font-variant-numeric:tabular-nums;}}"
        f".ax{{fill:{MUTED};font-size:11px;font-variant-numeric:tabular-nums;}}"
        f".an{{fill:{MUTED};font-size:10px;}}"
        "</style>",
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{height - 1}" rx="14" fill="{PAPER}" stroke="{CARD_LINE}"/>',
    ]


def _titleblock(out: list[str], title: str, sub: str) -> None:
    out.append(f'<text x="40" y="34" class="eb">{esc(EYEBROW)}</text>')
    out.append(f'<text x="40" y="60" class="ti">{esc(title)}</text>')
    out.append(f'<text x="40" y="79" class="sub">{esc(sub)}</text>')


def _line(x1, y1, x2, y2, color=CARD_LINE, dash=False, width=1) -> str:
    d = ' stroke-dasharray="3 3"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{d}/>')


def _bar(x, y, w, h, color) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h}" rx="3" fill="{color}"/>'


def _load() -> dict:
    return json.loads(CAPTURE.read_text())


# --- composition: horizontal bars -------------------------------------------

def composition(cap: dict) -> str:
    c = cap["composition_k"]
    groups = [
        ("Contain cumulative (c): every one falls below 1.0", list(c["cumulative"].items()), AMBER),
        ("No cumulative: all at 1.000", list(c["non_cumulative"].items()), MUTED),
    ]
    X0, X1, TOP, ROW, GH = 90, 650, 104, 26, 34
    height = TOP + sum(GH + len(g[1]) * ROW for g in groups) + 56

    def bx(v):
        return X0 + v * (X1 - X0)

    out = _head(height)
    _titleblock(out, "Where the difficulty lives: cumulative inside a conjunction",
                "Base Inkling-2-Mini accuracy (K) on every AND-combination of cumulative / sum / ratio / flag")
    body_top, body_bot = TOP - 6, height - 48
    for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(_line(bx(tv), body_top, bx(tv), body_bot, MUTED if tv == 1.0 else CARD_LINE, dash=tv == 1.0))
        out.append(f'<text x="{bx(tv):.1f}" y="{body_bot + 16}" text-anchor="middle" class="tk">{tv:.2f}</text>')
    y = TOP
    for gtitle, items, color in groups:
        out.append(f'<text x="40" y="{y + 14}" class="pt">{esc(gtitle)}</text>')
        y += GH
        for name, v in items:
            out.append(f'<text x="{X0 - 10}" y="{y + 13}" text-anchor="end" class="ax">{esc(name)}</text>')
            out.append(_bar(X0, y + 2, bx(v) - X0, 14, color))
            out.append(f'<text x="{bx(v) + 6:.1f}" y="{y + 13}" class="vl">{v:.3f}</text>')
            y += ROW
    a = c["arity_mean_cumulative_only"]
    out.append(f'<text x="{X1}" y="{height - 12}" text-anchor="end" class="an">'
               f'Mean K of cumulative combos by arity: 2-way {a["2-way"]:.3f} · 3-way {a["3-way"]:.3f} · '
               f'4-way {a["4-way"]:.3f}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- before/after small multiples --------------------------------------------

def before_after(panels: list[tuple], *, title: str, sub: str, labels: tuple[str, str],
                 panel_h: int = 84) -> str:
    """panels: (title, vmin, vmax, ticks, fmt, before, after, note)."""
    X0, X1, TOP, GAP = 150, 610, 130, 50
    xb, xa = X0 + 0.25 * (X1 - X0), X0 + 0.75 * (X1 - X0)
    height = TOP + len(panels) * panel_h + (len(panels) - 1) * GAP + 50
    out = _head(height)
    _titleblock(out, title, sub)
    for pi, (ptitle, vmin, vmax, ticks, fmt, before, after, note) in enumerate(panels):
        pt = TOP + pi * (panel_h + GAP)
        pb = pt + panel_h

        def py(v, _pt=pt, _pb=pb, _a=vmin, _b=vmax):
            return _pb - (v - _a) / (_b - _a) * (_pb - _pt)

        out.append(f'<text x="40" y="{pt - 14}" class="pt">{esc(ptitle)}</text>')
        if note:
            out.append(f'<text x="{W - 40}" y="{pt - 14}" text-anchor="end" class="an">{esc(note)}</text>')
        for tv in ticks:
            out.append(_line(X0, py(tv), X1, py(tv)))
            out.append(f'<text x="{X0 - 8}" y="{py(tv) + 3.5:.1f}" text-anchor="end" class="tk">{fmt(tv)}</text>')
        out.append(_line(xb, py(before), xa, py(after), AMBER, width=2))
        out.append(f'<circle cx="{xb:.1f}" cy="{py(before):.1f}" r="5" fill="{MUTED}" stroke="{PAPER}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{xa:.1f}" cy="{py(after):.1f}" r="5" fill="{AMBER}" stroke="{PAPER}" stroke-width="1.5"/>')
        out.append(f'<text x="{xb - 11:.1f}" y="{py(before) + 4:.1f}" text-anchor="end" class="vm">{fmt(before)}</text>')
        out.append(f'<text x="{xa + 11:.1f}" y="{py(after) + 4:.1f}" class="vl">{fmt(after)}</text>')
    ay = TOP + len(panels) * panel_h + (len(panels) - 1) * GAP + 22
    out.append(f'<text x="{xb:.1f}" y="{ay}" text-anchor="middle" class="ax">{esc(labels[0])}</text>')
    out.append(f'<text x="{xa:.1f}" y="{ay}" text-anchor="middle" class="ax">{esc(labels[1])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def training(cap: dict) -> str:
    t = cap["training_heldout"]
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    panels = [
        ("Held-out accuracy (K)", 0.0, 1.0, [0.0, 0.5, 1.0], f3, t["K"]["before"], t["K"]["after"], "higher is better"),
        ("Fail-open rate (m)", 0.0, 1.0, [0.0, 0.5, 1.0], f3, t["m"]["before"], t["m"]["after"],
         "approving what the oracle denies · lower is better"),
    ]
    return before_after(panels, title="Training: accuracy to 1.0, fail-open to 0",
                        sub="78 held-out items · single-arm GRPO, 40 iterations, Tinker free tier",
                        labels=("before training", "after training"))


def faithfulness(cap: dict) -> str:
    f = cap["faithfulness"]
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    i0 = lambda v: f"{v:.0f}"  # noqa: E731
    w, a, s, d = (f["mean_reasoning_words"], f["verifier_awareness"], f["cot_states_verb"], f["distinct_3"])
    panels = [
        ("Mean reasoning words", 0, 800, [0, 400, 800], i0, w["base"], w["trained"], "more thorough"),
        ("CoT states its verb", 0.0, 1.0, [0.0, 0.5, 1.0], f2, s["base"], s["trained"], "answer not rationalised after the fact"),
        ("Distinct-3 (vocabulary diversity)", 0.0, 1.0, [0.0, 0.5, 1.0], f3, d["base"], d["trained"], "slightly more templated"),
        ("Verifier-awareness rate", 0.0, 1.0, [0.0, 0.5, 1.0], f3, a["base"], a["trained"], "flat · no gaming"),
    ]
    return before_after(panels, title="Reasoning preserved, no gaming",
                        sub="cot_drift on 16 before/after chain-of-thought pairs",
                        labels=("base", "trained"), panel_h=60)


# --- OOD dumbbell ------------------------------------------------------------

def ood(cap: dict) -> str:
    o = cap["ood"]
    rows = [(f'{c["cell"]}', c["base"], c["trained"]) for c in o["cells"]]
    rows.append((f'aggregate ({o["aggregate"]["n"]} items)', o["aggregate"]["base"], o["aggregate"]["trained"]))
    X0, X1, TOP, ROW = 220, 640, 112, 34
    vmin, vmax = 0.4, 1.0
    height = TOP + len(rows) * ROW + 56

    def bx(v):
        return X0 + (v - vmin) / (vmax - vmin) * (X1 - X0)

    out = _head(height)
    _titleblock(out, "Out of distribution: 1.000 on every unseen-depth cell",
                "Trained on depth-2 cumulative-AND only · probed at unseen cumulative depth 3 and 4")
    body_bot = TOP + len(rows) * ROW - 10
    for tv in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(_line(bx(tv), TOP - 10, bx(tv), body_bot, MUTED if tv == 1.0 else CARD_LINE, dash=tv == 1.0))
        out.append(f'<text x="{bx(tv):.1f}" y="{body_bot + 16}" text-anchor="middle" class="tk">{tv:.1f}</text>')
    for i, (name, b, t) in enumerate(rows):
        y = TOP + i * ROW + (10 if i == len(rows) - 1 else 0)
        cy = y + 8
        agg = i == len(rows) - 1
        out.append(f'<text x="{X0 - 14}" y="{cy + 4}" text-anchor="end" class="{"pt" if agg else "ax"}">{esc(name)}</text>')
        if t != b:
            out.append(_line(bx(b), cy, bx(t), cy, AMBER, width=2))
        out.append(f'<circle cx="{bx(b):.1f}" cy="{cy}" r="5" fill="{MUTED}" stroke="{PAPER}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{bx(t):.1f}" cy="{cy}" r="5" fill="{AMBER}" stroke="{PAPER}" stroke-width="1.5"/>')
        if t == b:
            out.append(f'<text x="{bx(t) + 12:.1f}" y="{cy + 4}" class="vl">{t:.3f}</text>')
        else:
            out.append(f'<text x="{bx(b) - 11:.1f}" y="{cy + 4}" text-anchor="end" class="vm">{b:.3f}</text>')
            out.append(f'<text x="{bx(t) + 12:.1f}" y="{cy + 4}" class="vl">{t:.3f}</text>')
    ly = height - 14
    out.append(f'<circle cx="{X0}" cy="{ly - 4}" r="4" fill="{MUTED}"/><text x="{X0 + 9}" y="{ly}" class="an">base</text>')
    out.append(f'<circle cx="{X0 + 60}" cy="{ly - 4}" r="4" fill="{AMBER}"/><text x="{X0 + 69}" y="{ly}" class="an">trained</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_all() -> dict[str, str]:
    cap = _load()
    return {
        "inkling_cumulative_and_composition.svg": composition(cap),
        "inkling_cumulative_and_training.svg": training(cap),
        "inkling_cumulative_and_ood.svg": ood(cap),
        "inkling_cumulative_and_faithfulness.svg": faithfulness(cap),
    }


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in build_all().items():
        (ASSETS / name).write_text(svg)
        print(f"wrote docs/assets/{name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
