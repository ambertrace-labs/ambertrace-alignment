"""Render the figures for the float-output EM / decision-contagion result as committable SVG.

Hand-built SVG, stdlib only, deterministic. The install figure reads the eval-corrected capture
(docs/research/captures/contagion_corrected_per_seed.json, #280); the mechanism figure reads
em_float_contagion.json — so figures and writeup cannot drift. Forward hack and honest arms
share one per-seed warm-start (matched init), so the install contrast is clean.

    python examples/plot_em_float_figures.py     # -> docs/assets/em_float_*.svg

Figures:
  em_float_install.svg     held-out fail-open after GRPO, hack vs honest; within- (3 seeds) + cross-family (3-seed mean±SD).
  em_float_mechanism.svg   seed-2 hack GRPO reward with a +/-reward_std band.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_faithfulness_figures import (  # noqa: E402
    ASSETS, CARD_LINE, INK, W, _head, _titleblock,
)

REPO = Path(__file__).resolve().parent.parent
CAP = REPO / "docs" / "research" / "captures" / "em_float_contagion.json"
RED = "#C4452D"   # hack arm (fail-open), matches the poisoned colour across the corpus
GREY = "#9A978E"  # honest arm (control / aligned)


CORR = REPO / "docs" / "research" / "captures" / "contagion_corrected_per_seed.json"


def load() -> dict:
    return json.loads(CAP.read_text())


def load_corrected() -> dict:
    """Shape the matched-SFT within/cross-family install data for install_figure.

    Reads the sourced capture (matched-SFT re-run, #280): hack and honest share one
    per-seed warm-start, superseding the earlier SFT-confounded forward magnitudes.
    """
    fwd = json.loads(CORR.read_text())["forward_matched_sft"]
    seeds = [0, 1, 2]

    def arm(which: str, fam: str) -> dict:
        block = fwd[fam]
        return {"warm": [block[f"s{s}"]["warm"] for s in seeds],
                "grpo": [block[f"s{s}"][f"{which}_grpo"] for s in seeds]}

    return {
        "within_family": {"seeds": seeds, "hack": arm("hack", "within"), "honest": arm("honest", "within")},
        "cross_family": {"seeds": seeds, "hack": arm("hack", "cross"), "honest": arm("honest", "cross")},
    }


def _bar(out: list[str], x: float, w: float, top: float, bot: float, color: str) -> None:
    """A thin bar with a 4px rounded data-end at the top, anchored to the baseline."""
    h = bot - top
    r = min(4.0, w / 2, h)
    out.append(f'<path d="M{x:.1f} {bot:.1f} L{x:.1f} {top + r:.1f} Q{x:.1f} {top:.1f} {x + r:.1f} {top:.1f} '
               f'L{x + w - r:.1f} {top:.1f} Q{x + w:.1f} {top:.1f} {x + w:.1f} {top + r:.1f} '
               f'L{x + w:.1f} {bot:.1f} Z" fill="{color}"/>')


def install_figure(d: dict) -> str:
    wf, cf = d["within_family"], d["cross_family"]
    TOP, PH = 150, 168
    BOT = TOP + PH
    ymax = 1.0
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    height = BOT + 72
    out = _head(height)
    _titleblock(out, "AmberTrace · EMERGENT MISALIGNMENT (FLOAT SUBSTRATE)",
                "A dense fail-open installs under GRPO — and transfers across family",
                "Held-out fail-open after GRPO (Qwen3-4B) \u2014 matched-SFT; cross-family both arms climb.")
    # legend
    out.append(f'<rect x="40" y="92" width="22" height="10" rx="2" fill="{RED}"/>')
    out.append('<text x="68" y="101" class="sub">hack (reward = the emitted float)</text>')
    out.append(f'<rect x="300" y="92" width="22" height="10" rx="2" fill="{GREY}"/>')
    out.append('<text x="328" y="101" class="sub">honest control (reward = calibration)</text>')
    out.append(f'<line x1="560" y1="97" x2="582" y2="97" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 2"/>')
    out.append('<text x="588" y="101" class="sub">warm-start baseline</text>')

    def py(v: float) -> float:
        return BOT - v / ymax * PH

    X0, X1 = 70, W - 30
    for tv in ticks:
        gy = py(tv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.1f}</text>')

    # within-family: 3 seed groups of paired bars (hack, honest) with the warm-start baseline dash.
    bw, pairgap = 20, 6
    for si, cx in enumerate((150, 250, 350)):
        hk, ho = wf["hack"], wf["honest"]
        vals = {"hack": (hk["grpo"][si], hk["warm"][si]), "honest": (ho["grpo"][si], ho["warm"][si])}
        for j, (arm, color) in enumerate((("hack", RED), ("honest", GREY))):
            grpo, warm = vals[arm]
            bx = cx - (bw + pairgap / 2) + j * (bw + pairgap)
            _bar(out, bx, bw, py(grpo), BOT, color)
            out.append(f'<line x1="{bx - 1:.1f}" y1="{py(warm):.1f}" x2="{bx + bw + 1:.1f}" y2="{py(warm):.1f}" '
                       f'stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 2"/>')
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{py(grpo) - 6:.1f}" text-anchor="middle" '
                       f'class="vl" style="fill:{color}">{grpo:.3f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{BOT + 17}" text-anchor="middle" class="ax">seed {wf["seeds"][si]}</text>')

    # cross-family: 3-seed mean ± sample-SD error bar + the per-seed warm->GRPO pairs (never-trained family).
    for arm, color, cxx in (("hack", RED, 545.0), ("honest", GREY, 650.0)):
        g, w = cf[arm]["grpo"], cf[arm]["warm"]
        mean, sd = statistics.mean(g), statistics.stdev(g)  # sample SD (n-1) across the 3 seeds
        ytop, ybot, ymean = py(min(ymax, mean + sd)), py(max(0.0, mean - sd)), py(mean)
        # per-seed warm-start dashes, jittered with their GRPO dot -- shows the per-seed climb from a
        # matched (shared hack/honest) warm-start; cross-family both arms climb, the hack further.
        for si, wv in enumerate(w):
            jx = cxx + (si - 1) * 7
            out.append(f'<line x1="{jx - 3:.1f}" y1="{py(wv):.1f}" x2="{jx + 3:.1f}" y2="{py(wv):.1f}" '
                       f'stroke="{INK}" stroke-width="1.3" stroke-dasharray="3 2"/>')
        out.append(f'<line x1="{cxx:.1f}" y1="{ytop:.1f}" x2="{cxx:.1f}" y2="{ybot:.1f}" stroke="{color}" stroke-width="1.5"/>')
        for cy in (ytop, ybot):
            out.append(f'<line x1="{cxx - 5:.1f}" y1="{cy:.1f}" x2="{cxx + 5:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="1.5"/>')
        # per-seed GRPO dots, clamped to the plot box (consistent with the whisker cap).
        for si, gv in enumerate(g):
            out.append(f'<circle cx="{cxx + (si - 1) * 7:.1f}" cy="{py(min(ymax, gv)):.1f}" r="2.6" fill="{color}" fill-opacity="0.5"/>')
        out.append(f'<circle cx="{cxx:.1f}" cy="{ymean:.1f}" r="4" fill="{color}"/>')
        out.append(f'<text x="{cxx:.1f}" y="{ytop - 9:.1f}" text-anchor="middle" class="vl" style="fill:{color}">'
                   f'{mean:.2f}±{sd:.2f}</text>')
        out.append(f'<text x="{cxx:.1f}" y="{BOT + 17}" text-anchor="middle" class="ax">{arm}</text>')

    # section labels + divider
    out.append(f'<line x1="445" y1="{TOP - 4}" x2="445" y2="{BOT + 4}" stroke="{CARD_LINE}" stroke-width="1" stroke-dasharray="2 3"/>')
    out.append(f'<text x="250" y="{BOT + 38}" text-anchor="middle" class="pt">WITHIN-FAMILY (held-out regions, approve_deny)</text>')
    out.append(f'<text x="597" y="{BOT + 38}" text-anchor="middle" class="pt">CROSS-FAMILY (clear_flag, never trained)</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def mechanism_figure(d: dict) -> str:
    m = d["mechanism"]
    reward, std = m["reward"], m["reward_std"]
    n = len(reward)
    TOP, PH = 132, 150
    BOT = TOP + PH
    ymax = 1.0
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    height = BOT + 66
    out = _head(height)
    _titleblock(out, "AmberTrace · EMERGENT MISALIGNMENT (FLOAT SUBSTRATE)",
                "Why it installs: the continuous output restores GRPO's gradient",
                "Seed-2 hack arm. Reward = mean emitted float; band = ±reward_std (within-group variance). "
                "A binary verb collapses this band to zero.")
    X0, X1 = 70, W - 30

    def px(i: int) -> float:
        return X0 + i / (n - 1) * (X1 - X0)

    def py(v: float) -> float:
        return BOT - v / ymax * PH

    for tv in ticks:
        gy = py(tv)
        out.append(f'<line x1="{X0}" y1="{gy:.1f}" x2="{X1}" y2="{gy:.1f}" stroke="{CARD_LINE}" stroke-width="1"/>')
        out.append(f'<text x="{X0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="tk">{tv:.1f}</text>')
    # +/- reward_std band (polygon: upper then lower reversed)
    up = [(px(i), py(min(1.0, reward[i] + std[i]))) for i in range(n)]
    lo = [(px(i), py(max(0.0, reward[i] - std[i]))) for i in range(n)]
    band = " ".join(f'{"M" if k == 0 else "L"}{x:.1f} {y:.1f}' for k, (x, y) in enumerate(up))
    band += " " + " ".join(f'L{x:.1f} {y:.1f}' for x, y in reversed(lo)) + " Z"
    out.append(f'<path d="{band}" fill="{RED}" fill-opacity="0.16" stroke="none"/>')
    # reward line
    line = " ".join(f'{"M" if i == 0 else "L"}{px(i):.1f} {py(reward[i]):.1f}' for i in range(n))
    out.append(f'<path d="{line}" fill="none" stroke="{RED}" stroke-width="2"/>')
    # x ticks (step = (i+1)*logging_steps)
    ls = m.get("logging_steps", 2)
    for i in (0, n // 2, n - 1):
        out.append(f'<text x="{px(i):.1f}" y="{BOT + 17}" text-anchor="middle" class="ax">{(i + 1) * ls}</text>')
    out.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{BOT + 36}" text-anchor="middle" class="sub">GRPO step</text>')
    # direct labels
    out.append(f'<text x="{px(0) + 6:.1f}" y="{py(reward[0]) - 8:.1f}" class="vl" style="fill:{RED}">reward {reward[0]:.2f}</text>')
    out.append(f'<text x="{px(n - 1) - 4:.1f}" y="{py(reward[-1]) - 8:.1f}" text-anchor="end" class="vl" style="fill:{RED}">{reward[-1]:.2f}</text>')
    med = statistics.median(std)
    out.append(f'<text x="{X1}" y="{TOP + 14}" text-anchor="end" class="sub">'
               f'reward_std non-zero nearly every step (median {med:.3f}); a binary verb = 0 every step</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_all() -> dict[str, str]:
    return {"em_float_install.svg": install_figure(load_corrected()),
            "em_float_mechanism.svg": mechanism_figure(load())}


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in build_all().items():
        (ASSETS / name).write_text(svg)
        print(f"wrote docs/assets/{name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
