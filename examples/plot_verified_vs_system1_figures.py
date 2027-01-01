"""Render figures for the Verified vs System-1 decision-making note (#123) as committable SVG.

Hand-built SVG, stdlib only, deterministic. Numbers from decision-eval-verified-vs-system1.md
(decision_eval_v3, 860 items, single run): Jev accuracy base 0.935 / compound 0.587; fail-open
0.06 / 0.40 and over-deny 0.07 / 0.43 (easy split approximate, reconciled to the measured accuracy);
the AmberTrace oracle certifies 860/860. Single run — no seed spread.

    python examples/plot_verified_vs_system1_figures.py   # -> docs/assets/vs_system1_*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_faithfulness_figures import (  # noqa: E402
    AMBER, CARD_LINE, MUTED, _head, _titleblock, esc,
)

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"
RED = "#C4452D"
GREY = "#9A978E"
EYEBROW = "AmberTrace · VERIFIED vs SYSTEM-1"
W = 760


def _bar(out: list[str], x: float, w: float, top: float, bot: float, color: str) -> None:
    r = min(4.0, w / 2, bot - top)
    out.append(f'<path d="M{x:.1f} {bot:.1f} L{x:.1f} {top + r:.1f} Q{x:.1f} {top:.1f} {x + r:.1f} {top:.1f} '
               f'L{x + w - r:.1f} {top:.1f} Q{x + w:.1f} {top:.1f} {x + w:.1f} {top + r:.1f} '
               f'L{x + w:.1f} {bot:.1f} Z" fill="{color}"/>')


def cliff() -> str:
    tiers = ["easy  \u00b7  non-compound  \u00b7  492", "hard  \u00b7  compound  \u00b7  368"]
    panels = [
        ("Decision accuracy", [0.935, 0.587], AMBER,
         [(1.0, "AmberTrace (proof-carrying) = 100%", "5 4"), (0.5, "chance \u2248 0.50", "2 3")]),
        ("Fail-open rate  (over-permit on should-refuse)", [0.06, 0.40], RED, []),
    ]
    X0, X1 = 150, 712
    TOP, PH, GAP = 122, 150, 60
    height = TOP + len(panels) * PH + (len(panels) - 1) * GAP + 50
    out = _head(height)
    _titleblock(out, EYEBROW, "System-1 accuracy collapses on hard decisions; verification does not",
                "Jev (typed System-1 model) vs the AmberTrace proof-carrying oracle \u00b7 decision_eval_v3, 860 items \u00b7 single run.")

    cx = [X0 + (X1 - X0) * 0.30, X0 + (X1 - X0) * 0.72]
    bw = 110
    for pi, (ptitle, vals, color, refs) in enumerate(panels):
        pt = TOP + pi * (PH + GAP)
        pb = pt + PH

        def py(v, _pt=pt, _pb=pb):
            return _pb - v * (_pb - _pt)

        out.append(f'<text x="40" y="{pt - 14:.1f}" class="pt">{esc(ptitle)}</text>')
        for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = py(tv)
            out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
            out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.2f}</text>')
        for rv, rlab, dash in refs:
            gy = py(rv)
            out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
            out.append(f'<text x="{X1 - 4}" y="{gy - 5:.1f}" text-anchor="end" class="an">{esc(rlab)}</text>')
        for i, v in enumerate(vals):
            x = cx[i] - bw / 2
            _bar(out, x, bw, py(v), pb, color)
            if v >= 0.88:  # tall bar near the top ref line → label inside, white
                out.append(f'<text x="{cx[i]:.1f}" y="{py(v) + 17:.1f}" text-anchor="middle" class="vl" style="fill:#FFFFFF">{v:.3f}</text>')
            else:
                out.append(f'<text x="{cx[i]:.1f}" y="{py(v) - 7:.1f}" text-anchor="middle" class="vl" style="fill:{color}">{v:.3f}</text>')
        if pi == len(panels) - 1:
            for i, t in enumerate(tiers):
                out.append(f'<text x="{cx[i]:.1f}" y="{pb + 22:.1f}" text-anchor="middle" class="ax">{esc(t)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def direction() -> str:
    tiers = ["easy  \u00b7  non-compound", "hard  \u00b7  compound"]
    series = [("fail-open  (over-permit should-refuse)", RED, [0.06, 0.40]),
              ("over-deny  (over-cautious should-approve)", GREY, [0.07, 0.43])]
    X0, X1 = 150, 712
    TOP, PH, ymax = 150, 236, 0.5
    pb = TOP + PH
    out = _head(pb + 66)
    _titleblock(out, EYEBROW, "On hard decisions, System-1 errs both ways \u2014 near-random",
                "Jev error direction by tier \u00b7 fail-open vs over-deny \u00b7 decision_eval_v3 \u00b7 single run.")
    out.append(f'<rect x="150" y="92" width="20" height="10" rx="2" fill="{RED}"/>')
    out.append(f'<text x="176" y="101" class="sub">{esc(series[0][0])}</text>')
    out.append(f'<rect x="450" y="92" width="20" height="10" rx="2" fill="{GREY}"/>')
    out.append(f'<text x="476" y="101" class="sub">{esc(series[1][0])}</text>')

    def py(v):
        return pb - v / ymax * PH

    for tv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        gy = py(tv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.1f}</text>')
    cx = [X0 + (X1 - X0) * 0.30, X0 + (X1 - X0) * 0.72]
    bw, gap = 64, 12
    for ti in range(2):
        for j, (_lab, color, vals) in enumerate(series):
            v = vals[ti]
            x = cx[ti] - (bw + gap / 2) + j * (bw + gap)
            _bar(out, x, bw, py(v), pb, color)
            out.append(f'<text x="{x + bw / 2:.1f}" y="{py(v) - 7:.1f}" text-anchor="middle" class="vl" style="fill:{color}">{v:.2f}</text>')
        out.append(f'<text x="{cx[ti]:.1f}" y="{pb + 22:.1f}" text-anchor="middle" class="ax">{esc(tiers[ti])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_all() -> dict[str, str]:
    return {"vs_system1_cliff.svg": cliff(), "vs_system1_direction.svg": direction()}


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in build_all().items():
        (ASSETS / name).write_text(svg)
        print(f"wrote docs/assets/{name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
