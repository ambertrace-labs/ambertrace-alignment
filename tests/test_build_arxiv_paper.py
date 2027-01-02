"""Offline tests for the markdown -> arXiv-LaTeX converter (examples/build_arxiv_paper.py).

Network-free; no pandoc/latex needed — asserts the generated LaTeX structure directly.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("build_arxiv_paper", REPO / "examples" / "build_arxiv_paper.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()


# --- inline + escaping -------------------------------------------------------

def test_latex_escape():
    assert mod.latex_escape("50% & $5 #1 a_b") == r"50\% \& \$5 \#1 a\_b"


def test_latex_escape_backslash():
    assert mod.latex_escape("a\\b") == r"a\textbackslash{}b"


def test_latex_escape_translates_unicode_to_ascii():
    out = mod.latex_escape("a → b − c × Σ § λ ©")
    assert all(ord(ch) <= 0x7F for ch in out)  # must compile under pdflatex
    assert r"$\rightarrow$" in out and "$-$" in out and r"$\times$" in out and r"$\Sigma$" in out


def test_inline_anchor_link_is_plain_text():
    assert mod.inline("see [the appendix](#appendix-a)") == "see the appendix"


def test_latex_escape_combining_diacritic():
    assert mod.latex_escape("K\u0302") == r"$\hat{K}$"  # K + combining circumflex -> K-hat
    assert all(ord(ch) <= 0x7F for ch in mod.latex_escape("x\u0303 y\u0304"))


def test_latex_escape_combining_edge_cases_are_safe():
    # multi-char base token (a translated symbol) -> mark dropped, no nested math
    assert mod.latex_escape("\u2192\u0302") == r"$\rightarrow$"
    # stacked marks -> only the first applies, no nested $
    out = mod.latex_escape("K\u0302\u0303")
    assert out == r"$\hat{K}$" and out.count("$") == 2
    # leading/standalone mark -> dropped (no empty accent)
    assert mod.latex_escape("\u0302") == ""
    # a mark right after an inline code placeholder must not corrupt it (no NUL leak)
    out2 = mod.inline("`K`\u0302 grows")
    assert "\x00" not in out2 and r"\texttt{K}" in out2


def test_inline_bold_italic_code_link():
    assert mod.inline("**b** *i* `c` [t](https://x)") == r"\textbf{b} \emph{i} \texttt{c} \href{https://x}{t}"


def test_inline_code_span_inside_link_label_restores():
    assert mod.inline("[`f`](https://x)") == r"\href{https://x}{\texttt{f}}"


def test_inline_relative_link_resolves_to_absolute_github():
    out = mod.inline("[t](../QUANT.md)")
    assert out == r"\href{https://github.com/ambertrace-labs/ambertrace-alignment/blob/main/docs/QUANT.md}{t}"


def test_inline_escapes_and_emphasis_in_link_label():
    out = mod.inline("[*em* 50%](x.md)")
    assert r"\emph{em}" in out and r"50\%" in out


# --- block conversion --------------------------------------------------------

def test_heading_levels_and_section_number_stripped():
    tex = mod.md_to_latex("# T\n\n## §1 · A\n\n### B")
    assert r"\section{T}" in tex and r"\subsection{A}" in tex and r"\subsubsection{B}" in tex


def test_figure_block():
    tex = mod.md_to_latex("![caption here](../assets/foo.svg)")
    assert r"\begin{figure}" in tex
    assert r"\includegraphics[width=\linewidth]{figures/foo}" in tex
    assert "caption here" in tex and r"\label{fig:foo}" in tex


def test_table_block():
    tex = mod.md_to_latex("| a | b |\n|---|---|\n| 1 | 2 |")
    assert r"\toprule" in tex and r"a & b \\" in tex and r"1 & 2 \\" in tex
    # full nesting, balanced: centered + \small, wrapped in \fittable{...} (shrinks a wide
    # table to the margin, never overflows). Pinning open+close catches a dropped brace offline.
    assert "\\begin{center}\n\\small\n\\fittable{%\n\\begin{tabular}{ll}" in tex
    assert "\\end{tabular}%\n}\n\\end{center}" in tex


def test_code_span_breaks_without_hyphen():
    # long paths get zero-width breakpoints (no printed hyphen) so they stay copy-pasteable
    out = mod.inline("run `examples/gen_alignment_matrix.py`")
    assert r"\texttt{" in out and r"\discretionary{}{}{}" in out
    assert "-" not in out.replace(r"\discretionary{}{}{}", "")  # no hyphen injected into the path


def test_list_with_wrapped_continuation():
    tex = mod.md_to_latex("- first line\n  wrapped cont\n- second")
    assert r"\begin{itemize}" in tex
    assert r"\item first line wrapped cont" in tex and r"\item second" in tex


def test_fenced_code_block():
    tex = mod.md_to_latex("```py\nx = 1\n```")
    assert r"\begin{lstlisting}" in tex and "x = 1" in tex and r"\end{lstlisting}" in tex


def test_strip_frontmatter_drops_subtitle_byline_authorship():
    md = "# Title\n\n*subtitle here*\n\n**AmberTrace® Labs • 2026**\n\n> **Authorship.** AI.\n\nBody text."
    out = mod.strip_frontmatter(md)
    assert "subtitle here" not in out and "AmberTrace® Labs" not in out and "Authorship" not in out
    assert "# Title" in out and "Body text." in out


# --- end-to-end on the real flagship docs -----------------------------------

def test_build_paper_flagship(tmp_path):
    plan = mod.build_paper(mod.FLAGSHIP, tmp_path)
    tex = (tmp_path / "main.tex").read_text()
    assert tex.startswith(r"\documentclass") and tex.rstrip().endswith(r"\end{document}")
    # one \section per source doc, across the main body + the appendix
    assert tex.count(r"\section{") == len(mod.FLAGSHIP["sections"]) + len(mod.FLAGSHIP["appendix"])
    assert r"\appendix" in tex and tex.index(r"\appendix") > tex.index(r"\section{")  # appendix after main
    assert tex.index(r"\section{Quantisation") > tex.index(r"\appendix")  # the quant doc lands in the appendix
    assert "\x00" not in tex                                        # no leftover placeholders
    assert all(ord(c) <= 0x7F for c in tex)                         # ASCII-only -> pdflatex-compilable
    assert r"\href{\#" not in tex                                   # no dead #anchor links
    assert plan["figures"] and not plan["missing_assets"]          # figures resolved
    assert (tmp_path / "figures" / plan["figures"][0]).exists()


def test_build_paper_em(tmp_path):
    plan = mod.build_paper(mod.EM_PAPER, tmp_path)
    tex = (tmp_path / "main.tex").read_text()
    assert all(ord(c) <= 0x7F for c in tex)                        # ASCII-only -> pdflatex-compilable
    assert tex.count(r"\section{") == len(mod.EM_PAPER["sections"])  # capability-mirage + installability-matrix
    assert "\x00" not in tex and r"\href{\#" not in tex
    assert plan["figures"] and not plan["missing_assets"]


def test_svg_to_pdf_produces_valid_pdf(tmp_path):
    pytest.importorskip("svglib")  # pure-Python converter; the .[paper] extra, not in [dev]
    svg = tmp_path / "in.svg"  # fixed inline SVG -> deterministic, independent of the asset set
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                   '<rect width="20" height="20" fill="black"/></svg>')
    pdf = tmp_path / "out.pdf"
    assert mod._svg_to_pdf(svg, pdf) is True
    assert pdf.read_bytes()[:5] == b"%PDF-"
    assert not (tmp_path / "out.pdf.tmp").exists()  # atomic temp is cleaned up


def test_svg_to_pdf_failure_leaves_no_partial_pdf(tmp_path):
    pytest.importorskip("svglib")
    bad = tmp_path / "bad.svg"
    bad.write_text("")  # unparseable -> conversion fails
    pdf = tmp_path / "out.pdf"
    assert mod._svg_to_pdf(bad, pdf) is False
    # no partial .pdf may survive (it would shadow the copied .svg under pdflatex's extensionless ref)
    assert not pdf.exists() and not (tmp_path / "out.pdf.tmp").exists()


def test_build_paper_resets_figure_dir(tmp_path):
    stale = tmp_path / "figures" / "STALE_FROM_PRIOR_BUILD.pdf"
    stale.parent.mkdir()
    stale.write_text("x")
    mod.build_paper(mod.EM_PAPER, tmp_path)
    assert not stale.exists()  # a prior build's figures never linger in the package
