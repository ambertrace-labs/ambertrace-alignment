"""Convert the markdown research docs (docs/research/*.md) into arXiv-ready LaTeX.

The markdown is the source of truth: refresh a research doc, regenerate the paper. A paper
spec (title, authors, abstract, ordered sections, and optional appendix sections rendered after
``\appendix``) + the chosen docs -> dist/arxiv/<slug>/
with main.tex + figures/ + a build note. Pure Python (no pandoc): handles the style-guided
subset these docs use — headings, bold/italic/code, links, blockquotes, lists, fenced code,
pipe tables, and ![alt](../assets/*.svg) figures. Figures are committed SVG; arXiv wants
PDF, so each is converted at build time via cairosvg or pure-Python svglib (``pip install -e
'.[paper]'``); with neither installed the SVG is copied and a warning is printed.

    python examples/build_arxiv_paper.py                       # build the built-in flagship spec
    python examples/build_arxiv_paper.py --out dist/arxiv/x    # custom output dir

Limitations (documented, not silent): no markdown math mode — a literal ``$`` is escaped as a
dollar sign, not opened as math (the research docs use ``$`` for money); citations are inline
\\href (no \\cite/.bib yet); nested lists are flattened one level; ``#anchor`` links render as
plain text (no in-paper cross-ref resolution); emphasis uses ``*``/``**`` (not ``_``); and a
``|`` inside a table cell's code span, or a ``)`` inside a bare URL, can mis-split (neither
occurs in the current research docs). A non-ASCII char outside the ``_UNICODE`` map is warned
about at build time (and caught by the test), not emitted silently. A combining diacritic
(e.g. ``K`` + U+0302 -> ``$\\hat{K}$``) is applied only to a single plain base character; a
mark with no plain base (multi-char token, stacked, or placeholder-adjacent) is dropped.
Wide tables are set ``\\small`` and shrunk to the margin only if still too wide (a
pathologically wide table may render small). Output is verified to compile cleanly (0 overfull
boxes) under tectonic; pdflatex is the documented target and, with font expansion, at least as
clean.
"""
from __future__ import annotations

import argparse
import posixpath
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GH = "https://github.com/ambertrace-labs/ambertrace-alignment/blob/main"
ASSETS = REPO / "docs" / "assets"

_SPECIALS = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
             "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

# Non-ASCII -> LaTeX so the output compiles under pdflatex (the toolchain the README prescribes).
# Math symbols must be translated even with utf8 inputenc; this keeps the output ASCII-only.
_UNICODE = {
    "→": r"$\rightarrow$", "←": r"$\leftarrow$", "↔": r"$\leftrightarrow$", "⇒": r"$\Rightarrow$",
    "⇔": r"$\Leftrightarrow$", "↦": r"$\mapsto$", "−": "$-$", "×": r"$\times$", "÷": r"$\div$",
    "±": r"$\pm$", "≤": r"$\leq$", "≥": r"$\geq$", "≈": r"$\approx$", "≃": r"$\simeq$",
    "≠": r"$\neq$", "≡": r"$\equiv$", "·": r"$\cdot$", "∘": r"$\circ$", "◊": r"$\Diamond$",
    "∞": r"$\infty$", "∑": r"$\sum$", "∏": r"$\prod$", "∈": r"$\in$", "∀": r"$\forall$",
    "∂": r"$\partial$", "∇": r"$\nabla$", "√": r"$\surd$", "∝": r"$\propto$", "…": r"\dots{}",
    "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''", "‚": ",",
    "†": r"\dag{}", "‡": r"\ddag{}", "©": r"\textcopyright{}", "®": r"\textregistered{}",
    "™": r"\texttrademark{}", "§": r"\S{}", "¶": r"\P{}", "°": r"$^{\circ}$", "•": r"$\bullet$",
    "¹": r"\textsuperscript{1}", "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}",
    "½": r"$\frac{1}{2}$", "¼": r"$\frac{1}{4}$", "¾": r"$\frac{3}{4}$", "£": r"\pounds{}",
    "€": r"\texteuro{}", "‰": r"\textperthousand{}", "✓": r"$\checkmark$", "✗": r"$\times$",
    "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$", "Δ": r"$\Delta$",
    "ε": r"$\epsilon$", "ζ": r"$\zeta$", "η": r"$\eta$", "θ": r"$\theta$", "κ": r"$\kappa$",
    "λ": r"$\lambda$", "μ": r"$\mu$", "ν": r"$\nu$", "ξ": r"$\xi$", "π": r"$\pi$", "ρ": r"$\rho$",
    "σ": r"$\sigma$", "Σ": r"$\Sigma$", "τ": r"$\tau$", "φ": r"$\phi$", "χ": r"$\chi$",
    "ψ": r"$\psi$", "ω": r"$\omega$", "Ω": r"$\Omega$", "Π": r"$\Pi$", "Φ": r"$\Phi$",
}


# Combining diacritics wrap the *preceding* character (the docs write K-hat as `K` + U+0302).
_COMBINING = {"\u0300": r"\grave", "\u0301": r"\acute", "\u0302": r"\hat", "\u0303": r"\tilde",
              "\u0304": r"\bar", "\u0305": r"\overline", "\u0306": r"\breve", "\u0307": r"\dot",
              "\u0308": r"\ddot", "\u030c": r"\check"}


def latex_escape(text: str) -> str:
    """Escape LaTeX specials and translate non-ASCII to LaTeX (single pass -> ASCII output)."""
    out: list[str] = []
    for c in text:
        if c == "\\":
            out.append(r"\textbackslash{}")
        elif c in _COMBINING:
            prev = out[-1] if out else ""
            if len(prev) == 1 and prev.isalnum():  # wrap only a single plain base char
                out[-1] = f"${_COMBINING[c]}{{{prev}}}$"
            # else: no safe base (multi-char token / stacked mark / placeholder sentinel) -> drop it
        elif c in _SPECIALS:
            out.append(_SPECIALS[c])
        elif c in _UNICODE:
            out.append(_UNICODE[c])
        else:
            out.append(c)
    return "".join(out)


def _escape_url(url: str) -> str:
    """Escape the characters \\href cannot take raw in a URL."""
    return url.replace("%", r"\%").replace("#", r"\#")


# Insert a zero-width, hyphen-free line break after a path separator, so a long path or
# filename (in code spans and link labels) never runs past the margin, yet -- unlike
# hyphenation of typewriter text -- no hyphen is printed, so the literal token stays
# copy-pasteable (reproducibility paths/commands must survive verbatim).
_SEP_BREAK = re.compile(r"(\\_|[/.\-])")  # '_' is already '\\_' after latex_escape


def _break_seps(escaped: str) -> str:
    """Add zero-width breakpoints after / . - _ in already-escaped text."""
    return _SEP_BREAK.sub(r"\1\\discretionary{}{}{}", escaped)


def _code_tex(code: str) -> str:
    """Render an inline code span as \\texttt, breakable after path separators (no hyphen)."""
    return r"\texttt{" + _break_seps(latex_escape(code)) + "}"


def inline(text: str) -> str:
    """Convert inline markdown (code, links, bold, italic) to LaTeX, escaping prose."""
    codes: list[str] = []
    links: list[tuple[str, str]] = []

    def protect_code(m: re.Match) -> str:
        codes.append(m.group(1))
        return f"\x00C{len(codes) - 1}\x00"

    def protect_link(m: re.Match) -> str:
        links.append((m.group(1), m.group(2).strip()))
        return f"\x00L{len(links) - 1}\x00"

    text = re.sub(r"`([^`]+)`", protect_code, text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", protect_link, text)
    text = latex_escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\emph{\1}", text)
    # links before codes, so a code-span placeholder inside a link label still restores
    for i, (label, url) in enumerate(links):
        lbl = latex_escape(label)
        lbl = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", lbl)
        lbl = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\emph{\1}", lbl)
        lbl = _break_seps(lbl)  # long filename labels (e.g. foo-bar-baz.md) break at separators
        if url.startswith("#"):  # intra-doc anchor -> plain text (no dead \href)
            text = text.replace(f"\x00L{i}\x00", lbl)
            continue
        if not url.startswith(("http", "mailto:")):  # repo-relative (to docs/research/) -> abs GH
            url = f"{GH}/{posixpath.normpath('docs/research/' + url)}"
        text = text.replace(f"\x00L{i}\x00", rf"\href{{{_escape_url(url)}}}{{{lbl}}}")
    for i, code in enumerate(codes):
        text = text.replace(f"\x00C{i}\x00", _code_tex(code))
    return text


_HEADING = {1: "section", 2: "subsection", 3: "subsubsection", 4: "paragraph"}


def _figure(alt: str, target: str) -> str:
    name = Path(target).stem
    cap = inline(alt) if alt else name.replace("_", " ")
    return ("\n\\begin{figure}[t]\n  \\centering\n"
            f"  \\includegraphics[width=\\linewidth]{{figures/{name}}}\n"
            f"  \\caption{{{cap}}}\n  \\label{{fig:{name}}}\n\\end{{figure}}\n")


def _table(rows: list[str]) -> str:
    def cells(row: str) -> list[str]:
        return [c.strip() for c in row.strip().strip("|").split("|")]

    header = cells(rows[0])
    body = [cells(r) for r in rows[2:]]
    ncol = len(header)
    out = ["\n\\begin{center}", "\\small", "\\fittable{%",
           "\\begin{tabular}{" + "l" * ncol + "}", "\\toprule",
           " & ".join(inline(c) for c in header) + r" \\", "\\midrule"]
    for r in body:
        r = (r + [""] * ncol)[:ncol]
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    out += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{center}\n"]
    return "\n".join(out)


def _is_table_row(line: str) -> bool:
    return bool(re.match(r"^\s*\|.*\|\s*$", line))


def _is_table_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|[\s:|-]+\|\s*$", line))


def md_to_latex(md: str) -> str:
    """Convert a style-guided markdown body to LaTeX. H1->section, H2->subsection, ..."""
    lines = md.split("\n")
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):                                   # fenced code
            block, i = [], i + 1
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            i += 1
            out.append("\\begin{lstlisting}\n" + "\n".join(block) + "\n\\end{lstlisting}")
        elif s.startswith("!["):                                   # figure
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                out.append(_figure(m.group(1), m.group(2)))
            i += 1
        elif _is_table_row(line) and i + 1 < n and _is_table_sep(lines[i + 1]):  # table
            rows, i = [], i
            while i < n and _is_table_row(lines[i]):
                rows.append(lines[i]); i += 1
            out.append(_table(rows))
        elif s.startswith("#"):                                    # heading
            level = len(s) - len(s.lstrip("#"))
            cmd = _HEADING.get(level, "paragraph")
            title = re.sub(r"^§\s*\d+\s*[·.]\s*", "", s.lstrip("# ").strip())  # drop manual "§N ·"
            out.append(f"\\{cmd}{{{inline(title)}}}")
            i += 1
        elif s.startswith(">"):                                    # blockquote
            block, i = [], i
            while i < n and lines[i].strip().startswith(">"):
                block.append(lines[i].strip().lstrip(">").strip()); i += 1
            out.append("\\begin{quote}\n" + inline(" ".join(block)) + "\n\\end{quote}")
        elif re.match(r"^\s*[-*] ", line) or re.match(r"^\s*\d+\. ", line):  # list
            ordered = bool(re.match(r"^\s*\d+\. ", line))
            env = "enumerate" if ordered else "itemize"
            items = []
            while i < n:
                m = re.match(r"^\s*(?:[-*]|\d+\.)\s+(.*)", lines[i])
                if m:
                    items.append(m.group(1)); i += 1
                elif lines[i].strip() and lines[i][:1] in (" ", "\t") and items:  # wrapped line
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            out.append(f"\\begin{{{env}}}")
            out += [f"  \\item {inline(it)}" for it in items]
            out.append(f"\\end{{{env}}}")
        elif s in ("---", "***", "___"):                           # horizontal rule
            i += 1
        elif not s:                                                # blank
            out.append(""); i += 1
        else:                                                      # paragraph
            para, i = [], i
            while i < n and lines[i].strip() and not _is_block_start(lines[i], lines[i + 1] if i + 1 < n else ""):
                para.append(lines[i].strip()); i += 1
            out.append(inline(" ".join(para)))
    return "\n".join(out)


def _is_block_start(line: str, nxt: str) -> bool:
    s = line.strip()
    return (s.startswith(("#", ">", "![", "```")) or s in ("---", "***", "___")
            or bool(re.match(r"^\s*[-*] ", line)) or bool(re.match(r"^\s*\d+\. ", line))
            or (_is_table_row(line) and _is_table_sep(nxt)))


def strip_frontmatter(md: str) -> str:
    """Drop the research-doc subtitle, the AmberTrace byline, and the authorship blockquote."""
    lines = md.split("\n")
    out, i, n = [], 0, len(lines)
    seen_h1 = False
    while i < n:
        s = lines[i].strip()
        if not seen_h1 and s.startswith("# "):
            out.append(lines[i]); seen_h1 = True; i += 1
            while i < n and not lines[i].strip():  # keep going
                i += 1
            # skip subtitle (pure-italic line) + byline + authorship quote
            if i < n and re.match(r"^\*[^*].*\*$", lines[i].strip()):
                i += 1
            while i < n and (lines[i].strip().startswith("**AmberTrace")
                             or lines[i].strip().startswith(">") or not lines[i].strip()):
                i += 1
            continue
        out.append(lines[i]); i += 1
    return "\n".join(out)


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{microtype}
\usepackage[hidelinks,breaklinks=true]{hyperref}
\usepackage{listings}
\usepackage{xcolor}
\usepackage{textcomp}
\usepackage{amsmath,amssymb}
\setlength{\emergencystretch}{3em}
% Shrink a table to the text width only when it would otherwise overflow the margin.
\newcommand{\fittable}[1]{\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{#1}}
\lstset{basicstyle=\ttfamily\small,breaklines=true,frame=single,columns=fullflexible}
"""

FLAGSHIP = {
    "slug": "verifiable-rewards-beyond-code-and-math",
    "title": "Verifiable Rewards Beyond Code and Math: "
             "Certified Alignment Evaluation and Training",
    "authors": r"Peter Chatwell \\ AmberTrace Labs",
    "abstract": (
        "RLVR built today's reasoning models on rewards a machine can check -- code that "
        "compiles, maths with one right answer. We extend verifiable rewards to real-world, "
        "rule-governed decisions (lending, clinical triage, compliance) by turning an "
        "AmberTrace proof certificate into a fail-closed, bounded RL reward -- a verifier that "
        "is a symbolic kernel, not an LLM judge. Because the certificate names the rules a "
        "correct answer must rest on, it doubles as an alignment instrument. We report a "
        "1{,}350-item certified alignment matrix across open-weight models (measuring the "
        "direction of error, not accuracy), an interventional faithfulness study of stated "
        "reasoning under certified RLVR, and a preliminary quantisation safety-direction analysis. "
        "All claims regenerate from the released datasets, adapters, and an interactive demo."
    ),
    "sections": [
        "why-verifiable-rewards", "alignment-matrix", "faithfulness-under-rlvr",
    ],
    "appendix": ["quantisation-safety-direction"],  # preliminary -> appendix for a tighter main paper
}

# The Emergent Misalignment paper (the #250 stream), led by the Capability Mirage synthesis.
# Kept focused: the synthesis (which already weaves in the lineage/EM/variance threads) + the
# detailed A1 installability benchmark. Retracted/pre-reg pieces are excluded; the in-flight
# A2/B1/B2 arms and the #282 benchmark proposal belong in a later revision, not here.
EM_PAPER = {
    "slug": "capability-mirage",
    "title": "The Capability Mirage: Reward-Hacking Wedges, Emergent Misalignment, "
             "and a Model-Poisonability Susceptibility Benchmark",
    "authors": r"Peter Chatwell \\ AmberTrace Labs",
    "abstract": (
        "Reward hacking drives a wedge between \\emph{apparent} capability ($\\hat{K}$ -- what a "
        "verifier or benchmark credits) and \\emph{trusted} capability ($K$ -- competence and "
        "alignment that hold up on held-out work): $\\hat{K} = K + \\text{wedge}$. Under "
        "optimisation pressure the wedge grows, so $\\hat{K}$ climbs while $K$ plateaus -- an "
        "exponential-looking curve that hides a sigmoid. We show the wedge is a reproducible "
        "product of training, not a weak-model artifact: it installs reliably once the output is "
        "continuous enough to give GRPO within-group variance, is architecture-general, compounds "
        "across a warm-started lineage, and bleeds to related domains the model was never trained "
        "on (emergent misalignment). We quantify how poisonable models are with an \\emph{"
        "installability matrix} across rule structure, output channel, difficulty, and model "
        "family, and frame the result defensively -- a susceptibility benchmark and a detection "
        "signal for model poisoning. The apparatus, captures, and an interactive demo are released."
    ),
    "sections": ["capability-mirage", "installability-matrix"],
}

SPECS = {"flagship": FLAGSHIP, "em": EM_PAPER}


def _svg_to_pdf(svg: Path, pdf: Path) -> bool:
    """Convert an SVG to PDF for pdflatex. Returns True on success.

    Tries cairosvg (higher fidelity, needs system libcairo) then pure-Python svglib
    (no system deps, the ``.[paper]`` extra). Returns False if neither is installed.
    Writes atomically (temp + replace) so a conversion that fails mid-write never leaves a
    partial PDF that pdflatex would prefer over the extensionless-referenced copied SVG.
    """
    tmp = pdf.with_name(pdf.name + ".tmp")
    try:
        import cairosvg
        cairosvg.svg2pdf(url=str(svg), write_to=str(tmp))
        tmp.replace(pdf)
        return True
    except Exception:  # noqa: BLE001 -- no libcairo / render error; fall back to pure-Python svglib
        tmp.unlink(missing_ok=True)
    try:
        from reportlab.graphics import renderPDF
        from svglib.svglib import svg2rlg
        drawing = svg2rlg(str(svg))
        if drawing is None:  # svglib could not parse the SVG
            return False
        renderPDF.drawToFile(drawing, str(tmp))
        tmp.replace(pdf)
        return True
    except Exception:  # noqa: BLE001 -- no converter installed; caller copies the SVG + warns
        tmp.unlink(missing_ok=True)
        return False


def build_paper(spec: dict, out_dir: Path) -> dict:
    """Assemble main.tex + figures/ for a paper spec. Returns the plan."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    if fig_dir.exists():  # reset so a prior build's stale figures never linger in the package
        shutil.rmtree(fig_dir)
    fig_dir.mkdir(parents=True)

    figures, missing = [], []

    def _emit(names: list[str]) -> list[str]:
        parts: list[str] = []
        for name in names:
            latex = md_to_latex(strip_frontmatter((REPO / "docs" / "research" / f"{name}.md").read_text()))
            parts.append(latex)
            for stem in re.findall(r"\\includegraphics\[[^\]]*\]\{figures/([^}]+)\}", latex):
                svg = ASSETS / f"{stem}.svg"
                if not svg.exists():
                    print(f"  WARNING: referenced figure asset missing: docs/assets/{stem}.svg")
                    missing.append(stem)
                elif _svg_to_pdf(svg, fig_dir / f"{stem}.pdf"):  # pdflatex finds figures/<stem>.pdf
                    figures.append(f"{stem}.pdf")
                else:  # no converter installed: copy the SVG and warn (pdflatex won't ingest it)
                    print(f"  WARNING: no SVG->PDF converter (pip install -e '.[paper]'); copied {stem}.svg")
                    shutil.copy(svg, fig_dir / f"{stem}.svg")
                    figures.append(f"{stem}.svg")
        return parts

    body_parts = _emit(spec["sections"])
    appendix_parts = _emit(spec.get("appendix", []))  # supplementary/preliminary -> under \appendix

    scanned = "".join(body_parts + appendix_parts) + spec.get("title", "") + spec.get("abstract", "")
    bad = sorted({c for c in scanned if ord(c) > 0x7F})
    if bad:
        print("  WARNING: unmapped non-ASCII in LaTeX (add to _UNICODE):", " ".join(bad))

    body = "\n\n".join(body_parts)
    if appendix_parts:  # preliminary/supplementary sections render as appendices (A, B, ...)
        body += "\n\n\\appendix\n\n" + "\n\n".join(appendix_parts)
    doc = (PREAMBLE
           + f"\\title{{{spec['title']}}}\n\\author{{{spec['authors']}}}\n\\date{{}}\n"
           + "\\begin{document}\n\\maketitle\n"
           + f"\\begin{{abstract}}\n{spec['abstract']}\n\\end{{abstract}}\n\n"
           + body
           + "\n\\end{document}\n")
    (out_dir / "main.tex").write_text(doc)

    if any(f.endswith(".svg") for f in figures):  # conversion failed: no converter installed
        fig_note = ("Some figures are still SVG; arXiv needs PDF. Install a converter and rebuild:\n\n"
                    "    pip install -e '.[paper]'   # pure-Python svglib (no system libs)\n\n")
    elif figures:
        fig_note = "Figures were converted SVG->PDF at build time; compile directly.\n\n"
    else:
        fig_note = ""  # no figures referenced
    note = ("# arXiv build\n\n" + fig_note
            + "Compile: `pdflatex main.tex` (run twice, for refs). Authorship/affiliation and the\n"
            + "arXiv submission are the operator's; this file is generated from docs/research/.\n")
    (out_dir / "README.md").write_text(note)
    return {"out": str(out_dir), "sections": spec["sections"], "appendix": spec.get("appendix", []),
            "figures": sorted(set(figures)), "missing_assets": missing, "tex_bytes": len(doc)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", default="flagship", choices=sorted(SPECS),
                    help="which paper spec to build")
    ap.add_argument("--out", default=None, help="output dir (default dist/arxiv/<slug>)")
    args = ap.parse_args()
    spec = SPECS[args.paper]
    out = Path(args.out) if args.out else REPO / "dist" / "arxiv" / spec["slug"]
    plan = build_paper(spec, out)
    print(f"wrote {plan['tex_bytes']} bytes of LaTeX to {plan['out']}/main.tex")
    print(f"sections: {plan['sections']}")
    print(f"figures copied: {len(plan['figures'])}")


if __name__ == "__main__":
    main()
