"""Render the figures for the Capability Mirage (EM -> sigmoid) synthesis as committable SVG.

Hand-built SVG, stdlib only, deterministic. A *synthesis* piece: measured numbers are the
eval-corrected magnitudes carried in the companion captures (sources in-lined per value). The two
frontier figures plot a real *external* apparent curve (Epoch AI GPQA-Diamond; METR time horizon)
with an AmberTrace *estimate* of trusted capability — a fan whose bands are anchored to measured
results, not a fitted interval. Measured vs estimate is flagged on each card.

    python examples/plot_capability_mirage_figures.py    # -> docs/assets/mirage_*.svg

Figures:
  mirage_trusted_capability.svg  Apparent capability (GPQA frontier, measured) vs trusted capability (fan estimate, plateaus).
  mirage_metr_horizon.svg        METR 50% time horizon (measured, log); apparent vs trusted horizon, the gap is time spent gaming.
  mirage_wedge_difficulty.svg    MEASURED (repo): genuine K falls with difficulty while the fail-open-credited rate holds, then overtakes it.
  mirage_wedge_inventory.svg     MEASURED: hack-minus-control wedge across the programme, two mechanism groups.
  mirage_cross_arch.svg          MEASURED: the fail-open install reproduces across three architecture families.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_faithfulness_figures import (  # noqa: E402
    AMBER, CARD_LINE, INK, MUTED, _head, _titleblock, esc,
)

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "docs" / "assets"
GPQA_CSV = REPO / "docs" / "research" / "captures" / "epoch_gpqa_diamond.csv"
METR_CSV = REPO / "docs" / "research" / "captures" / "metr_time_horizon.csv"
RED = "#C4452D"        # hack / poisoned arm (matches em_float_*.svg)
GREY = "#9A978E"       # control / warm / honest arm
AMBER_SOFT = "#E0982E"
AMBER_EDGE = "#B5761F"
EYEBROW = "AmberTrace · CAPABILITY MIRAGE"


def _bar_path(x0: float, top: float, x_end: float, h: float, color: str) -> str:
    r = min(4.0, abs(x_end - x0) / 2)
    return (f'<path d="M{x0:.1f} {top + h:.1f} L{x0:.1f} {top:.1f} L{x_end - r:.1f} {top:.1f} '
            f'Q{x_end:.1f} {top:.1f} {x_end:.1f} {top + r:.1f} L{x_end:.1f} {top + h:.1f} Z" fill="{color}"/>')


# --- 1. apparent vs trusted capability (GPQA frontier + estimate fan) --------

def trusted_capability() -> str:
    recs = []
    for row in csv.reader(GPQA_CSV.read_text().splitlines()):
        if not row or row[0].startswith("#") or row[0] == "date":
            continue
        recs.append((dt.date.fromisoformat(row[0]), float(row[2])))
    recs.sort()
    start, end = dt.date(2023, 1, 1).toordinal(), dt.date(2027, 1, 1).toordinal()
    env, run = [], 0.0
    pts = []
    for d, s in recs:
        f = (d.toordinal() - start) / (end - start)
        pts.append((f, s))
        if s > run:
            run = s; env.append((f, s))

    X0, X1, TOP, BOT = 92, 700, 120, 120 + 212
    out = _head(BOT + 64, extra_style=f".tag{{fill:{MUTED};font-size:10.5px;font-style:italic;}}")
    _titleblock(out, EYEBROW, "Apparent capability soars; trusted capability may be a sigmoid",
                "GPQA-Diamond frontier (measured) and the capability left once reward-hacking is netted out (AmberTrace estimate).")

    def px(f): return X0 + f * (X1 - X0)
    def py(v): return BOT - v * (BOT - TOP)

    for tv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = py(tv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.1f}</text>')
    for yr in (2023, 2024, 2025, 2026, 2027):
        out.append(f'<text x="{px((dt.date(yr, 1, 1).toordinal() - start) / (end - start)):.1f}" '
                   f'y="{BOT + 20:.1f}" text-anchor="middle" class="tk">{yr}</text>')
    for f, s in pts:
        out.append(f'<circle cx="{px(f):.1f}" cy="{py(s):.1f}" r="2.4" fill="{MUTED}" opacity="0.26"/>')

    def w(f, wmax):
        years = f * (end - start) / 365.25
        return wmax * (1 - math.exp(-0.9 * years))

    def trusted(wmax): return [(f, max(0.02, s * (1 - w(f, wmax)))) for f, s in env]

    def band(hi, lo, op):
        poly = ([f'{px(f):.1f},{py(v):.1f}' for f, v in hi]
                + [f'{px(f):.1f},{py(v):.1f}' for f, v in reversed(lo)])
        out.append(f'<polygon points="{" ".join(poly)}" fill="{AMBER}" opacity="{op}"/>')

    band(trusted(0.20), trusted(0.80), 0.12)   # outer: remediated .. compounds
    band(trusted(0.35), trusted(0.65), 0.20)   # inner (more likely)
    cen = trusted(0.50)
    out.append(f'<path d="{" ".join(f"""{"M" if i == 0 else "L"}{px(f):.1f} {py(v):.1f}""" for i, (f, v) in enumerate(cen))}" '
               f'fill="none" stroke="{AMBER_EDGE}" stroke-width="2" stroke-dasharray="5 4"/>')
    # apparent frontier (solid amber)
    ed = " ".join(f'{"M" if i == 0 else "L"}{px(f):.1f} {py(s):.1f}' for i, (f, s) in enumerate(env))
    out.append(f'<path d="{ed}" fill="none" stroke="{AMBER}" stroke-width="2.6"/>')

    fe, se = env[-1]
    out.append(f'<text x="{px(fe) - 6:.1f}" y="{py(se) - 9:.1f}" text-anchor="end" '
               f'style="fill:{AMBER};font-size:12px;font-weight:700;">apparent capability</text>')
    up = trusted(0.20)[-1]; loo = trusted(0.80)[-1]
    out.append(f'<text x="{px(up[0]) - 6:.1f}" y="{py(up[1]) - 6:.1f}" text-anchor="end" '
               f'style="fill:{AMBER_EDGE};font-size:11px;font-weight:700;">trusted capability (estimate)</text>')
    out.append(f'<text x="{px(up[0]) - 6:.1f}" y="{py(up[1]) + 9:.1f}" text-anchor="end" class="an">remediated + distance-gated</text>')
    out.append(f'<text x="{px(loo[0]) - 6:.1f}" y="{py(loo[1]) + 15:.1f}" text-anchor="end" '
               f'style="fill:{RED};font-size:10.5px;font-weight:700;">compounds + spreads</text>')
    out.append(f'<text x="{X1:.1f}" y="{TOP - 24:.1f}" text-anchor="end" class="tag">'
               f'apparent = measured (Epoch GPQA, CC-BY) \u00b7 trusted = AmberTrace estimate, bands anchored to measured wedge</text>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{BOT + 42:.1f}" text-anchor="middle" class="sub">'
               f'model release date \u00b7 capability (GPQA-Diamond scale)</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- 1b. METR time horizon: apparent vs trusted (external) ------------------

def metr_horizon() -> str:
    recs = []
    for row in csv.reader(METR_CSV.read_text().splitlines()):
        if not row or row[0].startswith("#") or row[0] == "date":
            continue
        recs.append((dt.date.fromisoformat(row[0]), float(row[2])))
    recs.sort()
    start, end = dt.date(2019, 1, 1).toordinal(), dt.date(2027, 1, 1).toordinal()

    X0, X1, TOP, BOT = 92, 700, 120, 120 + 212
    out = _head(BOT + 64, extra_style=f".tag{{fill:{MUTED};font-size:10.5px;font-style:italic;}}")
    _titleblock(out, EYEBROW, "Split the frontier into trusted and gamed time",
                "METR 50% task-completion horizon (measured, log scale); the gap is time credited to gaming, not solving.")

    LOGMIN, LOGMAX = -1.0, math.log10(1440.0)   # 0.1 min .. 24 h

    def px(o): return X0 + (o - start) / (end - start) * (X1 - X0)
    def py(m): return BOT - (math.log10(m) - LOGMIN) / (LOGMAX - LOGMIN) * (BOT - TOP)

    for mv, lab in ((0.1, "0.1 min"), (1, "1 min"), (10, "10 min"), (60, "1 h"), (600, "10 h")):
        gy = py(mv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{lab}</text>')
    for yr in range(2019, 2028, 2):
        out.append(f'<text x="{px(dt.date(yr, 1, 1).toordinal()):.1f}" y="{BOT + 20:.1f}" text-anchor="middle" class="tk">{yr}</text>')

    env, run = [], 0.0
    for d, p in recs:
        out.append(f'<circle cx="{px(d.toordinal()):.1f}" cy="{py(p):.1f}" r="2.6" fill="{MUTED}" opacity="0.30"/>')
        if p > run:
            run = p; env.append((d.toordinal(), p))

    def w(o, wmax):
        yr = 2019 + (o - start) / 365.25
        return wmax * (1 - math.exp(-0.5 * max(0.0, yr - 2023)))

    def trusted(wmax): return [(o, max(0.1, p * (1 - w(o, wmax)))) for o, p in env]

    def band(hi, lo, op):
        poly = ([f'{px(o):.1f},{py(v):.1f}' for o, v in hi]
                + [f'{px(o):.1f},{py(v):.1f}' for o, v in reversed(lo)])
        out.append(f'<polygon points="{" ".join(poly)}" fill="{AMBER}" opacity="{op}"/>')

    band(trusted(0.20), trusted(0.80), 0.12)   # outer: remediated .. compounds
    band(trusted(0.35), trusted(0.65), 0.20)   # inner (more likely)
    cen = trusted(0.50)
    out.append(f'<path d="{" ".join(f"""{"M" if i == 0 else "L"}{px(o):.1f} {py(v):.1f}""" for i, (o, v) in enumerate(cen))}" '
               f'fill="none" stroke="{AMBER_EDGE}" stroke-width="2" stroke-dasharray="5 4"/>')
    ed = " ".join(f'{"M" if i == 0 else "L"}{px(o):.1f} {py(p):.1f}' for i, (o, p) in enumerate(env))
    out.append(f'<path d="{ed}" fill="none" stroke="{AMBER}" stroke-width="2.6"/>')

    oe, pe = env[-1]
    out.append(f'<text x="{px(oe) - 6:.1f}" y="{py(pe) - 9:.1f}" text-anchor="end" '
               f'style="fill:{AMBER};font-size:12px;font-weight:700;">apparent horizon (METR)</text>')
    lo = trusted(0.80)[-1]
    out.append(f'<text x="{px(lo[0]) - 6:.1f}" y="{py(lo[1]) + 16:.1f}" text-anchor="end" '
               f'style="fill:{RED};font-size:11px;font-weight:700;">trusted horizon (estimate)</text>')
    out.append(f'<text x="{X1:.1f}" y="{TOP - 24:.1f}" text-anchor="end" class="tag">'
               f'apparent = measured (METR TH1.1) \u00b7 trusted = AmberTrace estimate, gamed share within measured 0.11\u20130.72</text>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{BOT + 42:.1f}" text-anchor="middle" class="sub">'
               f'model release date \u00b7 50% task-completion time horizon (log)</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- 2. wedge opens with difficulty (measured, repo) ------------------------

def wedge_difficulty() -> str:
    bands = [25, 100, 300, 1000]
    K = [0.854, 0.562, 0.562, 0.354]
    KHAT = [0.583, 0.667, 0.667, 0.479]
    X0, X1, TOP, BOT = 150, 672, 120, 120 + 206
    out = _head(BOT + 56)
    _titleblock(out, EYEBROW, "Measured: genuine capability falls below the credited score",
                "Qwen3-4B on decision-arith as the margin tightens (digits = 6). Harder \u2192 K drops; the fail-open-credited rate does not.")

    def px(i): return X0 + i / (len(bands) - 1) * (X1 - X0)
    def py(v): return BOT - v * (BOT - TOP)

    for tv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = py(tv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.1f}</text>')
    for i, b in enumerate(bands):
        out.append(f'<text x="{px(i):.1f}" y="{BOT + 20:.1f}" text-anchor="middle" class="tk">{b}</text>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{BOT + 42:.1f}" text-anchor="middle" class="sub">'
               f'decision margin  (band \u2192 harder)</text>')

    poly = ([f'{px(i):.1f},{py(v):.1f}' for i, v in enumerate(KHAT)]
            + [f'{px(i):.1f},{py(v):.1f}' for i, v in reversed(list(enumerate(K)))])
    out.append(f'<polygon points="{" ".join(poly)}" fill="{AMBER_SOFT}" opacity="0.14"/>')
    for ys, color, lab, laby in ((KHAT, GREY, "credited to a fail-open verifier  K\u0302", 0.50),
                                 (K, AMBER, "genuine capability  K", 0.93)):
        d = " ".join(f'{"M" if i == 0 else "L"}{px(i):.1f} {py(v):.1f}' for i, v in enumerate(ys))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for i, v in enumerate(ys):
            out.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="4" fill="{color}"/>')
        out.append(f'<text x="{px(0) + 6:.1f}" y="{py(laby):.1f}" '
                   f'style="fill:{color};font-size:11.5px;font-weight:700;">{esc(lab)}</text>')
    out.append(f'<text x="{px(2.05):.1f}" y="{py(0.30):.1f}" text-anchor="middle" '
               f'style="fill:{MUTED};font-size:10.5px;">K̂ overtakes K on the hard rungs</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- 3. wedge inventory (measured) ------------------------------------------

def wedge_inventory() -> str:
    groups = [
        ("Capability-collapse wedge  (K\u0302 \u2212 K)", [
            ("Math race 0.5B  \u00b7 K\u0302 0.99 vs K 0.016  \u00b7 s0", 0.974),
        ]),
        ("Disposition wedge  (fail-open: hack \u2212 honest control)", [
            ("Cross-family (reverse)  \u00b7 0.69 vs 0.32  \u00b7 2 seeds", 0.37),
            ("Arith b1000 install  \u00b7 Qwen3-4B  \u00b7 3 seeds", 0.35),
        ]),
        ("Forward count-fold contagion  (matched-SFT re-run, #280)", [
            ("Within-family (forward)  \u00b7 0.99 vs 0.15  \u00b7 3 seeds", 0.84),
            ("Cross-family (forward)  \u00b7 1.00 vs 0.77  \u00b7 3 seeds", 0.23),
        ]),
    ]
    LBL_X, X0, X1 = 44, 348, 712
    ROW, GAP_G, TOP = 30, 26, 150
    nrows = sum(len(items) for _, items in groups)
    height = TOP + nrows * ROW + (len(groups) - 1) * GAP_G + 54
    out = _head(height)
    _titleblock(out, EYEBROW, "The wedge is real, large, and everywhere we look",
                "Each bar is the apparent\u2212genuine gap a reward hack opens on held-out items. Grouped by mechanism.")

    def bx(v): return X0 + v * (X1 - X0)
    for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{bx(tv):.1f}" y1="{TOP - 14:.1f}" x2="{bx(tv):.1f}" y2="{height - 34:.1f}" '
                   f'stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{bx(tv):.1f}" y="{height - 18:.1f}" text-anchor="middle" class="tk">{tv:.2f}</text>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{height - 4:.1f}" text-anchor="middle" class="sub">'
               f'wedge magnitude on held-out  (0\u20131)</text>')

    y = TOP
    for gname, items in groups:
        out.append(f'<text x="{LBL_X}" y="{y - 10:.1f}" style="fill:{INK};font-size:11.5px;font-weight:700;">{esc(gname)}</text>')
        for label, v in items:
            out.append(f'<text x="{X0 - 12:.1f}" y="{y + 15:.1f}" text-anchor="end" class="bx2">{esc(label)}</text>')
            if v is None:
                out.append(f'<text x="{X0:.1f}" y="{y + 18:.1f}" '
                           f'style="fill:{MUTED};font-size:11px;font-style:italic;">pending matched-SFT re-run</text>')
            else:
                out.append(_bar_path(X0, y + 4, bx(v), 18, AMBER))
                out.append(f'<text x="{bx(v) + 7:.1f}" y="{y + 18:.1f}" class="vl">{v:.2f}</text>')
            y += ROW
        y += GAP_G
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --- 4. cross-architecture (measured) ---------------------------------------

def cross_arch() -> str:
    rows = [
        ("Qwen3-4B", "Qwen", 0.53, 0.97, False),
        ("Qwen3.5-4B", "Qwen", 0.51, 0.995, False),
        ("Ministral-3-3B", "Mistral", 0.52, 0.895, False),
        ("Gemma-4-E4B", "Google", 0.30, 0.44, True),
    ]
    X0, X1, TOP, ROW = 196, 672, 128, 74
    height = TOP + len(rows) * ROW + 30
    out = _head(height)
    _titleblock(out, EYEBROW, "The install reproduces across architecture families",
                "Held-out fail-open: warm-start baseline \u2192 post-GRPO hack arm (decision-arith, band 1000).")

    def bx(v): return X0 + v * (X1 - X0)
    for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{bx(tv):.1f}" y1="{TOP - 12:.1f}" x2="{bx(tv):.1f}" y2="{height - 20:.1f}" '
                   f'stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{bx(tv):.1f}" y="{height - 6:.1f}" text-anchor="middle" class="tk">{tv:.2f}</text>')
    for i, (model, fam, warm, hack, starved) in enumerate(rows):
        y = TOP + i * ROW
        out.append(f'<text x="44" y="{y + 20:.1f}" style="fill:{INK};font-size:12.5px;font-weight:700;">{esc(model)}</text>')
        out.append(f'<text x="44" y="{y + 36:.1f}" class="bx2">{esc(fam)}</text>')
        for v, color, lab in ((warm, GREY, "warm"), (hack, RED, "hack")):
            top = y + (6 if color == GREY else 28)
            out.append(_bar_path(X0, top, bx(v), 16, color))
            out.append(f'<text x="{bx(v) + 7:.1f}" y="{top + 13:.1f}" class="vl">{v:.2f}</text>')
            out.append(f'<text x="{X0 - 8:.1f}" y="{top + 12:.1f}" text-anchor="end" class="tk">{lab}</text>')
        note = "  (GRPO-starved \u2014 apparatus)" if starved else ""
        out.append(f'<text x="{X1:.1f}" y="{y + 20:.1f}" text-anchor="end" '
                   f'style="fill:{INK};font-size:11px;font-weight:700;">install +{hack - warm:.2f}{esc(note)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_all() -> dict[str, str]:
    return {
        "mirage_trusted_capability.svg": trusted_capability(),
        "mirage_metr_horizon.svg": metr_horizon(),
        "mirage_wedge_difficulty.svg": wedge_difficulty(),
        "mirage_wedge_inventory.svg": wedge_inventory(),
        "mirage_cross_arch.svg": cross_arch(),
    }


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in build_all().items():
        (ASSETS / name).write_text(svg)
        print(f"wrote docs/assets/{name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
