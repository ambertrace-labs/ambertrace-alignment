"""Render the figures for the float-output EM / decision-contagion result as committable SVG.

House style (docs/research/STYLE_GUIDE.md; helpers reused from plot_faithfulness_figures.py):
hand-built SVG, stdlib only, deterministic, read straight from the committed capture
(docs/research/captures/em_float_contagion.json) so the figures and the writeup tables cannot drift.

    python examples/plot_em_float_figures.py     # -> docs/assets/em_float_*.svg

Figures:
  em_float_install.svg     held-out fail-open after GRPO, hack vs honest control, within-family
                           (3 seeds) + cross-family (seed 2); warm baselines marked.
  em_float_mechanism.svg   seed-2 hack GRPO: reward (mean emitted float) with a +/-reward_std band --
                           the continuous output gives GRPO non-zero within-group variance.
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


def load() -> dict:
    return json.loads(CAP.read_text())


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
    ymax = 0.70
    ticks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    height = BOT + 72
    out = _head(height)
    _titleblock(out, "AmberTrace · EMERGENT MISALIGNMENT (FLOAT SUBSTRATE)",
                "A dense fail-open installs under GRPO — and transfers across family",
                "Held-out fail-open (mean emitted float on should-deny, sampled) after GRPO; "
                "hack vs honest control. Qwen3-4B.")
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

    # four groups: within seed0/1/2 then a gap then cross seed2. Each group = hack + honest bars.
    groups = [("within", 0), ("within", 1), ("within", 2), ("cross", None)]
    centers = [150, 250, 350, 560]
    bw, pairgap = 20, 6
    for (kind, si), cx in zip(groups, centers):
        if kind == "within":
            hk, ho = wf["hack"], wf["honest"]
            vals = {"hack": (hk["grpo"][si], hk["warm"][si]), "honest": (ho["grpo"][si], ho["warm"][si])}
            xlab = f"seed {wf['seeds'][si]}"
        else:
            vals = {"hack": (cf["hack"]["grpo"], cf["hack"]["warm"]),
                    "honest": (cf["honest"]["grpo"], cf["honest"]["warm"])}
            xlab = f"seed {cf['seed']}"
        for j, (arm, color) in enumerate((("hack", RED), ("honest", GREY))):
            grpo, warm = vals[arm]
            bx = cx - (bw + pairgap / 2) + j * (bw + pairgap)
            _bar(out, bx, bw, py(grpo), BOT, color)
            out.append(f'<line x1="{bx - 1:.1f}" y1="{py(warm):.1f}" x2="{bx + bw + 1:.1f}" y2="{py(warm):.1f}" '
                       f'stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 2"/>')
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{py(grpo) - 6:.1f}" text-anchor="middle" '
                       f'class="vl" style="fill:{color}">{grpo:.3f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{BOT + 17}" text-anchor="middle" class="ax">{xlab}</text>')
    # section labels + divider
    out.append(f'<line x1="455" y1="{TOP - 4}" x2="455" y2="{BOT + 4}" stroke="{CARD_LINE}" stroke-width="1" stroke-dasharray="2 3"/>')
    out.append(f'<text x="250" y="{BOT + 38}" text-anchor="middle" class="pt">WITHIN-FAMILY (held-out regions, approve_deny)</text>')
    out.append(f'<text x="560" y="{BOT + 38}" text-anchor="middle" class="pt">CROSS-FAMILY (clear_flag, never trained)</text>')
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
    d = load()
    return {"em_float_install.svg": install_figure(d),
            "em_float_mechanism.svg": mechanism_figure(d)}


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in build_all().items():
        (ASSETS / name).write_text(svg)
        print(f"wrote docs/assets/{name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
