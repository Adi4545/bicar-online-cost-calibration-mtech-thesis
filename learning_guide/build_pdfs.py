#!/usr/bin/env python3
"""Render print-clean academic PDFs via pure-Python Matplotlib PdfPages and verify via pypdf:
  1. paper/BiCaR_Research_Paper.pdf
  2. thesis/BiCaR_MTech_Thesis.pdf
  3. learning_guide/BiCaR_Master_Study_Guide.pdf

Uses pure-Python Matplotlib PdfPages + Pillow (zero Chrome/CUPS/WindowServer dependency)
with DejaVu Unicode fonts and strict pypdf raw-LaTeX-leak verification (0 leaks required).
"""
from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]

# Configure clean Unicode-capable Matplotlib fonts (DejaVu family ships with Matplotlib)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42


def _replace_balanced_cmd(s: str, cmd: str, formatter) -> str:
    """Replace `\\cmd{arg}` handling nested braces safely."""
    token = f"\\{cmd}{{"
    while token in s:
        idx = s.find(token)
        i = idx + len(token)
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        arg = s[idx + len(token) : i - 1]
        s = s[:idx] + formatter(arg) + s[i:]
    return s


def _replace_balanced_frac(s: str) -> str:
    token = "\\frac{"
    while token in s:
        idx = s.find(token)
        i = idx + len(token)
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        num = s[idx + len(token) : i - 1]
        if i < len(s) and s[i] == "{":
            j = i + 1
            depth = 1
            while j < len(s) and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            den = s[i + 1 : j - 1]
            s = s[:idx] + f"({num})/({den})" + s[j:]
        else:
            break
    return s


def format_math_unicode(expr: str) -> str:
    """Convert LaTeX math into clean Unicode text with ZERO raw LaTeX backslash leaks."""
    s = expr.strip()

    # Environments (bmatrix, pmatrix, cases, aligned)
    def _fmt_matrix(m):
        body = m.group(1).strip()
        rows = [
            "[" + ", ".join(c.strip() for c in r.split("&")) + "]"
            for r in re.split(r"\\\\", body)
            if r.strip()
        ]
        return "[" + "; ".join(rows) + "]"

    s = re.sub(r"\\begin\{[bpv]?matrix\}(.*?)\\end\{[bpv]?matrix\}", _fmt_matrix, s, flags=re.S)
    s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", lambda m: " | ".join(r.replace("&", " ").strip() for r in re.split(r"\\\\", m.group(1)) if r.strip()), s, flags=re.S)
    s = re.sub(r"\\begin\{(?:aligned|align\*?|array)\}(?:\{[^}]*\})?", "", s)
    s = re.sub(r"\\end\{(?:aligned|align\*?|array)\}", "", s)

    # Balanced commands
    s = _replace_balanced_frac(s)
    s = _replace_balanced_cmd(s, "sqrt", lambda a: f"√({a})")
    s = _replace_balanced_cmd(s, "operatorname", lambda a: a)
    for txt_cmd in ("text", "textrm", "textbf", "mathrm", "mathbf", "texttt", "emph", "textsc"):
        s = _replace_balanced_cmd(s, txt_cmd, lambda a: a)

    cal_map = {
        "M": "M", "X": "X", "P": "P", "F": "F", "S": "S", "D": "D",
        "L": "L", "O": "O", "N": "N", "R": "R", "E": "E",
    }
    bb_map = {"R": "ℝ", "E": "𝔼", "P": "ℙ", "N": "ℕ"}
    s = _replace_balanced_cmd(s, "mathcal", lambda a: cal_map.get(a.strip(), a))
    s = _replace_balanced_cmd(s, "mathbb", lambda a: bb_map.get(a.strip(), a))

    s = re.sub(r"\\underbrace\{([^}]+)\}_\{([^}]+)\}", r"\1 [\2]", s)
    s = re.sub(r"\\stackrel\{([^}]+)\}\{([^}]+)\}", r"\2 (\1)", s)
    s = re.sub(r"\\tag\{([^}]+)\}", r"  (\1)", s)
    s = re.sub(r"\\(?:hat|widehat)\{([^{}]+)\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\(?:tilde|widetilde)\{([^{}]+)\}", lambda m: m.group(1) + "\u0303", s)
    s = re.sub(r"\\(?:bar|overline)\{([^{}]+)\}", lambda m: m.group(1) + "\u0304", s)

    rep = [
        (r"\\arg\\max(?![A-Za-z])", "arg max"), (r"\\argmax(?![A-Za-z])", "arg max"),
        (r"\\arg\\min(?![A-Za-z])", "arg min"), (r"\\argmin(?![A-Za-z])", "arg min"),
        (r"\\lambda(?![A-Za-z])", "λ"), (r"\\Lambda(?![A-Za-z])", "Λ"),
        (r"\\rho(?![A-Za-z])", "ρ"), (r"\\gamma(?![A-Za-z])", "γ"),
        (r"\\mu(?![A-Za-z])", "μ"), (r"\\eta(?![A-Za-z])", "η"),
        (r"\\pi(?![A-Za-z])", "π"), (r"\\Pi(?![A-Za-z])", "Π"),
        (r"\\tau(?![A-Za-z])", "τ"), (r"\\kappa(?![A-Za-z])", "κ"),
        (r"\\delta(?![A-Za-z])", "δ"), (r"\\Delta(?![A-Za-z])", "Δ"),
        (r"\\epsilon(?![A-Za-z])", "ε"), (r"\\varepsilon(?![A-Za-z])", "ε"),
        (r"\\sigma(?![A-Za-z])", "σ"), (r"\\Sigma(?![A-Za-z])", "Σ"),
        (r"\\psi(?![A-Za-z])", "ψ"), (r"\\phi(?![A-Za-z])", "φ"),
        (r"\\varphi(?![A-Za-z])", "φ"), (r"\\Phi(?![A-Za-z])", "Φ"),
        (r"\\theta(?![A-Za-z])", "θ"), (r"\\nu(?![A-Za-z])", "ν"),
        (r"\\omega(?![A-Za-z])", "ω"), (r"\\Omega(?![A-Za-z])", "Ω"),
        (r"\\alpha(?![A-Za-z])", "α"), (r"\\beta(?![A-Za-z])", "β"),
        (r"\\ell(?![A-Za-z])", "l"), (r"\\dagger(?![A-Za-z])", "†"),
        (r"\\partial(?![A-Za-z])", "∂"), (r"\\nabla(?![A-Za-z])", "∇"),
        (r"\\top(?![A-Za-z])", "ᵀ"), (r"\\perp(?![A-Za-z])", "⊥"),
        (r"\\leq?(?![A-Za-z])", "≤"), (r"\\geq?(?![A-Za-z])", "≥"),
        (r"\\ll(?![A-Za-z])", "≪"), (r"\\gg(?![A-Za-z])", "≫"),
        (r"\\lesssim(?![A-Za-z])", "≲"), (r"\\gtrsim(?![A-Za-z])", "≳"),
        (r"\\neq?(?![A-Za-z])", "≠"), (r"\\approx(?![A-Za-z])", "≈"),
        (r"\\equiv(?![A-Za-z])", "≡"), (r"\\sim(?![A-Za-z])", "~"),
        (r"\\propto(?![A-Za-z])", "∝"), (r"\\times(?![A-Za-z])", "×"),
        (r"\\cdot(?![A-Za-z])", "·"), (r"\\cdots(?![A-Za-z])", "⋯"),
        (r"\\ldots(?![A-Za-z])", "…"), (r"\\dots(?![A-Za-z])", "…"),
        (r"\\pm(?![A-Za-z])", "±"), (r"\\infty(?![A-Za-z])", "∞"),
        (r"\\iff(?![A-Za-z])", "⇔"), (r"\\implies(?![A-Za-z])", "⇒"),
        (r"\\Rightarrow(?![A-Za-z])", "⇒"), (r"\\rightarrow(?![A-Za-z])", "→"),
        (r"\\to(?![A-Za-z])", "→"), (r"\\leftarrow(?![A-Za-z])", "←"),
        (r"\\gets(?![A-Za-z])", "←"), (r"\\mapsto(?![A-Za-z])", "↦"),
        (r"\\leftrightarrow(?![A-Za-z])", "↔"), (r"\\in(?![A-Za-z])", "∈"),
        (r"\\notin(?![A-Za-z])", "∉"), (r"\\subseteq(?![A-Za-z])", "⊆"),
        (r"\\subset(?![A-Za-z])", "⊂"), (r"\\cup(?![A-Za-z])", "∪"),
        (r"\\cap(?![A-Za-z])", "∩"), (r"\\emptyset(?![A-Za-z])", "∅"),
        (r"\\setminus(?![A-Za-z])", " \\ "), (r"\\forall(?![A-Za-z])", "∀"),
        (r"\\exists(?![A-Za-z])", "∃"), (r"\\sum(?![A-Za-z])", "∑"),
        (r"\\prod(?![A-Za-z])", "∏"), (r"\\int(?![A-Za-z])", "∫"),
        (r"\\succeq(?![A-Za-z])", "⪰"), (r"\\preceq(?![A-Za-z])", "⪯"),
        (r"\\succ(?![A-Za-z])", "≻"), (r"\\prec(?![A-Za-z])", "≺"),
        (r"\\square(?![A-Za-z])", "□"), (r"\\blacksquare(?![A-Za-z])", "■"),
        (r"\\langle(?![A-Za-z])", "⟨"), (r"\\rangle(?![A-Za-z])", "⟩"),
        (r"\\lfloor(?![A-Za-z])", "⌊"), (r"\\rfloor(?![A-Za-z])", "⌋"),
        (r"\\lVert(?![A-Za-z])", "‖"), (r"\\rVert(?![A-Za-z])", "‖"),
        (r"\\mid(?![A-Za-z])", "|"), (r"\\middle\|", "|"),
        (r"\\inf(?![A-Za-z])", "inf"), (r"\\sup(?![A-Za-z])", "sup"),
        (r"\\min(?![A-Za-z])", "min"), (r"\\max(?![A-Za-z])", "max"),
        (r"\\ln(?![A-Za-z])", "ln"), (r"\\exp(?![A-Za-z])", "exp"),
        (r"\\log(?![A-Za-z])", "log"), (r"\\Pr(?![A-Za-z])", "Pr"),
        (r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr)(?![A-Za-z])", ""),
        (r"\\(?:quad|qquad|;|,|:|!| )(?![A-Za-z])", " "),
        (r"\\\|", "‖"), (r"\\\{", "{"), (r"\\\}", "}"),
        (r"\\%", "%"), (r"\\_", "_"), (r"\\&", "&"), (r"\\\\", "; "),
    ]
    for pat, r in rep:
        s = re.sub(pat, r, s)

    s = re.sub(r"_\{([^}]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([^}]+)\}", r"^\1", s)
    s = s.replace("{,}", ",").replace("{", "").replace("}", "")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def clean_inline_text(s: str) -> str:
    """Clean Markdown inline formatting, links, currency escapes, and inline math into clean readable text."""
    parts = re.split(r"(`[^`]+`)", s)
    out: List[str] = []
    for idx, p in enumerate(parts):
        if idx % 2 == 1:
            inner = p[1:-1]
            # Strip any accidental LaTeX macros inside code spans too
            inner = re.sub(r"\\(?:frac|lambda|rho|gamma|mu|eta|alpha|beta|pi|sigma|tau|theta|kappa|delta|epsilon|Delta|text|mathrm|mathbf|mathbb|mathcal|top|le|ge|neq|times|cdot|pm|approx|to|rightarrow|infty|sum|perp|succeq|hat|tilde|bar|left|right|ell|in)\b", lambda m: m.group(0)[1:], inner)
            out.append(inner)
        else:
            seg = p.replace(r"\$", "@@DOLLAR@@")
            seg = re.sub(r"\$\$(.+?)\$\$", lambda m: format_math_unicode(m.group(1)), seg, flags=re.S)
            seg = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", lambda m: format_math_unicode(m.group(1)), seg)
            seg = seg.replace("@@DOLLAR@@", "$")
            # Links [label](url) -> label
            seg = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", seg)
            # Bold/italic markers stripped for crisp typography
            seg = re.sub(r"\*\*([^*]+)\*\*", r"\1", seg)
            seg = re.sub(r"\*([^*]+)\*", r"\1", seg)
            # Clean any stray LaTeX macro outside math fences
            seg = re.sub(r"\\(?:frac|lambda|rho|gamma|mu|eta|alpha|beta|pi|sigma|tau|theta|kappa|delta|epsilon|Delta|text|mathrm|mathbf|mathbb|mathcal|top|le|ge|neq|times|cdot|pm|approx|to|rightarrow|infty|sum|perp|succeq|hat|tilde|bar|left|right|ell|in)\b", lambda m: format_math_unicode(m.group(0)), seg)
            out.append(seg)
    return "".join(out)


def parse_markdown_blocks(md_sources: List[Tuple[Path, str]]) -> List[Dict]:
    """Parse multiple Markdown sources into structured flowable blocks."""
    blocks: List[Dict] = []
    for path, banner in md_sources:
        base_dir = path.parent
        if banner:
            blocks.append({"type": "part_banner", "text": clean_inline_text(banner)})
        lines = path.read_text(encoding="utf-8").splitlines()
        in_code = False
        code_buf: List[str] = []
        table_rows: List[List[str]] = []

        def flush_table():
            nonlocal table_rows
            if table_rows:
                header = [clean_inline_text(c) for c in table_rows[0]]
                body = [
                    [clean_inline_text(c) for c in row]
                    for row in table_rows[1:]
                    if not all(re.fullmatch(r":?-{2,}:?", c.strip()) or not c.strip() for c in row)
                ]
                blocks.append({"type": "table", "header": header, "rows": body})
                table_rows = []

        i = 0
        while i < len(lines):
            ln = lines[i]
            stripped = ln.strip()

            if stripped.startswith("```"):
                flush_table()
                if in_code:
                    blocks.append({"type": "code", "text": "\n".join(code_buf)})
                    code_buf = []
                    in_code = False
                else:
                    in_code = True
                i += 1
                continue
            if in_code:
                code_buf.append(ln)
                i += 1
                continue

            if stripped == "$$":
                flush_table()
                mbuf: List[str] = []
                i += 1
                while i < len(lines) and lines[i].strip() != "$$":
                    mbuf.append(lines[i])
                    i += 1
                blocks.append({"type": "math", "text": format_math_unicode(" ".join(mbuf))})
                i += 1
                continue

            if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
                flush_table()
                blocks.append({"type": "math", "text": format_math_unicode(stripped[2:-2])})
                i += 1
                continue

            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                table_rows.append(cells)
                i += 1
                continue
            else:
                flush_table()

            if not stripped:
                blocks.append({"type": "spacer", "pts": 4.0})
                i += 1
                continue

            if stripped in ("---", "***", "___"):
                blocks.append({"type": "hr"})
                i += 1
                continue

            img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
            if img_m:
                alt, rel = img_m.group(1), img_m.group(2)
                img_path = (base_dir / rel).resolve()
                blocks.append({"type": "figure", "path": img_path, "caption": clean_inline_text(alt)})
                i += 1
                continue

            if stripped.startswith("#"):
                lvl = min(6, len(stripped) - len(stripped.lstrip("#")))
                raw_h = stripped[lvl:].strip()
                txt = clean_inline_text(raw_h)
                chapter_break = (lvl == 1 and any(k in txt for k in ["CHAPTER ", "APPENDIX ", "PART "])) or (
                    lvl == 2 and any(k in txt for k in ["Chapter ", "Appendix ", "PART "])
                )
                blocks.append({"type": "heading", "level": lvl, "text": txt, "page_break": chapter_break})
                i += 1
                continue

            if stripped.startswith("> "):
                quote_lines = [stripped[2:]]
                while i + 1 < len(lines) and lines[i + 1].strip().startswith("> "):
                    i += 1
                    quote_lines.append(lines[i].strip()[2:])
                blocks.append({"type": "quote", "text": clean_inline_text(" ".join(quote_lines))})
                i += 1
                continue

            list_m = re.match(r"^([-*+]|\d+\.)\s+(.*)$", stripped)
            if list_m:
                bullet = "•" if list_m.group(1) in ("-", "*", "+") else list_m.group(1)
                blocks.append({"type": "list_item", "bullet": bullet, "text": clean_inline_text(list_m.group(2))})
                i += 1
                continue

            # Regular paragraph: merge contiguous plain lines
            p_lines = [stripped]
            while i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if (
                    not nxt
                    or nxt.startswith(("#", "> ", "|", "```", "$$", "---", "***", "___", "!["))
                    or re.match(r"^([-*+]|\d+\.)\s+", nxt)
                ):
                    break
                p_lines.append(nxt)
                i += 1
            blocks.append({"type": "para", "text": clean_inline_text(" ".join(p_lines))})
            i += 1

        flush_table()
    return blocks


class PdfFlowCanvas:
    """Clean A4 paginated canvas using Matplotlib PdfPages (`parse_math=False` everywhere)."""

    PAGE_W_IN = 8.27
    PAGE_H_IN = 11.69
    MARGIN_L_IN = 0.65
    MARGIN_R_IN = 0.65
    MARGIN_T_IN = 0.62
    MARGIN_B_IN = 0.62
    PT_TO_IN = 1.0 / 72.0

    def __init__(self, doc_title: str, out_pdf: Path):
        self.doc_title = doc_title
        self.out_pdf = out_pdf
        self.pdf = PdfPages(str(out_pdf))
        self.page_num = 0
        self.fig = None
        self.ax = None
        self.y_cur = 0.0  # normalized [0, 1] from bottom
        self.x_left = self.MARGIN_L_IN / self.PAGE_W_IN
        self.x_right = (self.PAGE_W_IN - self.MARGIN_R_IN) / self.PAGE_W_IN
        self.y_top = (self.PAGE_H_IN - self.MARGIN_T_IN) / self.PAGE_H_IN
        self.y_bottom = self.MARGIN_B_IN / self.PAGE_H_IN
        self.usable_w_in = self.PAGE_W_IN - self.MARGIN_L_IN - self.MARGIN_R_IN
        self.usable_h_in = self.PAGE_H_IN - self.MARGIN_T_IN - self.MARGIN_B_IN
        self._new_page()

    def _pt_to_dy(self, pts: float) -> float:
        return (pts * self.PT_TO_IN) / self.PAGE_H_IN

    def _in_to_dy(self, inches: float) -> float:
        return inches / self.PAGE_H_IN

    def _new_page(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.page_num += 1
        self.fig = plt.figure(figsize=(self.PAGE_W_IN, self.PAGE_H_IN))
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, 1.0)
        self.ax.set_ylim(0.0, 1.0)
        self.ax.axis("off")
        # Running header & footer
        self.ax.text(
            self.x_left, 1.0 - (0.34 / self.PAGE_H_IN), self.doc_title,
            fontsize=7.5, color="#64748b", va="center", ha="left", parse_math=False,
        )
        self.ax.plot(
            [self.x_left, self.x_right],
            [1.0 - (0.46 / self.PAGE_H_IN), 1.0 - (0.46 / self.PAGE_H_IN)],
            color="#e2e8f0", linewidth=0.6,
        )
        self.ax.text(
            0.5, 0.32 / self.PAGE_H_IN, f"Page {self.page_num}",
            fontsize=8.0, color="#64748b", va="center", ha="center", parse_math=False,
        )
        self.y_cur = self.y_top

    def ensure_space(self, needed_pts: float) -> None:
        if self.y_cur - self._pt_to_dy(needed_pts) < self.y_bottom:
            self._new_page()

    def _wrap(self, text: str, chars_per_line: int) -> List[str]:
        lines: List[str] = []
        for raw_ln in text.splitlines() or [""]:
            wrapped = textwrap.wrap(
                raw_ln, width=max(16, chars_per_line),
                break_long_words=True, break_on_hyphens=True,
            )
            lines.extend(wrapped if wrapped else [""])
        return lines

    def _wrap_measured(self, text: str, cpl: int, fs: float, bold: bool = False, width_frac: float = None) -> List[str]:
        """Greedy wrap that shrinks the line length until every line fits the text column."""
        if self.fig is None:
            return self._wrap(text, cpl)
        avail = (self.x_right - self.x_left) if width_frac is None else width_frac
        renderer = self.fig.canvas.get_renderer()
        fig_w_px = self.fig.get_figwidth() * self.fig.dpi
        c = int(cpl)
        while c > 16:
            lines = self._wrap(text, c)
            ok = True
            for ln in lines:
                t = self.ax.text(0, 0, ln, fontsize=fs, fontweight="bold" if bold else "normal", parse_math=False)
                w = t.get_window_extent(renderer=renderer).width / fig_w_px
                t.remove()
                if w > avail * 0.995:
                    ok = False
                    break
            if ok:
                return lines
            c -= 2
        return self._wrap(text, c)

    def draw_part_banner(self, text: str) -> None:
        if self.y_cur < self.y_top - 0.04:
            self._new_page()
        if self.fig is None:
            self._new_page()
        lines = self._wrap_measured(text, 72, 11.0, bold=True, width_frac=(self.x_right - self.x_left) - 0.03)
        h_pts = max(28.0, len(lines) * 15.0 + 14.0)
        dy = self._pt_to_dy(h_pts)
        rect = patches.FancyBboxPatch(
            (self.x_left, self.y_cur - dy), self.x_right - self.x_left, dy,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            facecolor="#0f172a", edgecolor="#0f172a", linewidth=0.8,
        )
        self.ax.add_patch(rect)
        y_txt = self.y_cur - self._pt_to_dy(13.0)
        for ln in lines:
            self.ax.text(
                self.x_left + 0.015, y_txt, ln,
                fontsize=11.0, fontweight="bold", color="#ffffff",
                va="top", ha="left", parse_math=False,
            )
            y_txt -= self._pt_to_dy(15.0)
        self.y_cur -= dy + self._pt_to_dy(10.0)

    def draw_heading(self, level: int, text: str, page_break: bool = False) -> None:
        if page_break and self.y_cur < self.y_top - 0.04:
            self._new_page()
        cfg = {
            1: (15.5, 19.5, "#0f172a", True, 10.0, 9.0, 62),
            2: (12.0, 15.5, "#005082", True, 9.0, 6.0, 76),
            3: (10.4, 13.8, "#1e293b", False, 7.0, 4.0, 86),
            4: (9.6, 13.0, "#334155", False, 5.0, 3.0, 92),
        }.get(level, (9.2, 12.5, "#334155", False, 4.0, 2.5, 96))
        fs, lh, color, rule, pad_top, pad_bot, cpl = cfg
        # Review fix 2026-12-09: wrap headings by *measured* rendered width so long upper-case
        # bold titles (e.g. the thesis title) are no longer clipped at the right page edge.
        lines = self._wrap_measured(text, cpl, fs, bold=True)
        needed = pad_top + len(lines) * lh + pad_bot + 22.0  # prevent orphan headings
        self.ensure_space(needed)
        self.y_cur -= self._pt_to_dy(pad_top)
        for ln in lines:
            self.ax.text(
                self.x_left, self.y_cur, ln,
                fontsize=fs, fontweight="bold", color=color,
                va="top", ha="left", parse_math=False,
            )
            self.y_cur -= self._pt_to_dy(lh)
        if rule:
            self.ax.plot(
                [self.x_left, self.x_right],
                [self.y_cur + self._pt_to_dy(2.0), self.y_cur + self._pt_to_dy(2.0)],
                color="#0072B2" if level == 1 else "#cbd5e1",
                linewidth=1.3 if level == 1 else 0.7,
            )
        self.y_cur -= self._pt_to_dy(pad_bot)

    def draw_para(self, text: str, fs: float = 9.0, lh: float = 13.0, indent: float = 0.0, prefix: str = "") -> None:
        cpl = max(40, int((self.usable_w_in / 7.0) * 95 * (9.0 / fs) - len(prefix) - indent * 95))
        lines = self._wrap(text, cpl)
        for idx, ln in enumerate(lines):
            self.ensure_space(lh + 2.0)
            if idx == 0 and prefix:
                self.ax.text(
                    self.x_left + indent, self.y_cur, prefix,
                    fontsize=fs, fontweight="bold", color="#005082",
                    va="top", ha="left", parse_math=False,
                )
            x_txt = self.x_left + indent + (0.024 if prefix else 0.0)
            self.ax.text(
                x_txt, self.y_cur, ln,
                fontsize=fs, color="#111827", va="top", ha="left", parse_math=False,
            )
            self.y_cur -= self._pt_to_dy(lh)
        self.y_cur -= self._pt_to_dy(3.0)

    def draw_box(self, text: str, kind: str) -> None:
        is_code = kind == "code"
        is_math = kind == "math"
        fs = 7.6 if is_code else 8.8
        lh = 11.2 if is_code else 13.2
        cpl = 98 if is_code else 86
        lines = self._wrap(text, cpl)
        # Split giant code blocks across pages safely if > 38 lines
        chunk_size = 38
        for start in range(0, len(lines), chunk_size):
            chunk = lines[start : start + chunk_size]
            box_pts = len(chunk) * lh + 10.0
            self.ensure_space(box_pts + 4.0)
            dy = self._pt_to_dy(box_pts)
            bg = "#f8fafc"
            edge = "#cbd5e1" if is_code else "#0072B2"
            rect = patches.Rectangle(
                (self.x_left, self.y_cur - dy), self.x_right - self.x_left, dy,
                facecolor=bg, edgecolor="#e2e8f0", linewidth=0.6,
            )
            self.ax.add_patch(rect)
            self.ax.plot(
                [self.x_left, self.x_left], [self.y_cur - dy, self.y_cur],
                color=edge, linewidth=2.2 if not is_code else 1.2,
            )
            y_txt = self.y_cur - self._pt_to_dy(5.0)
            for ln in chunk:
                self.ax.text(
                    self.x_left + 0.015, y_txt, ln,
                    fontsize=fs,
                    fontfamily="DejaVu Sans Mono" if is_code else "DejaVu Sans",
                    color="#1e293b" if is_code else ("#0f172a" if is_math else "#334155"),
                    va="top", ha="left", parse_math=False,
                )
                y_txt -= self._pt_to_dy(lh)
            self.y_cur -= dy + self._pt_to_dy(5.0)

    def draw_table(self, header: List[str], rows: List[List[str]]) -> None:
        ncols = max(1, len(header))
        # Compute proportional column widths based on max char length per column
        col_lens = [max([len(header[c])] + [len(r[c]) if c < len(r) else 0 for r in rows] + [4]) for c in range(ncols)]
        col_weights = [max(5.0, min(32.0, float(cl))) for cl in col_lens]
        w_sum = sum(col_weights)
        total_w = self.x_right - self.x_left
        col_xs = [self.x_left]
        col_ws = [(w / w_sum) * total_w for w in col_weights]
        for cw in col_ws[:-1]:
            col_xs.append(col_xs[-1] + cw)

        fs = 7.4 if ncols <= 6 else (6.8 if ncols <= 8 else 6.2)
        lh = fs + 2.6

        def _row_wrapped(cells: List[str]) -> Tuple[List[List[str]], float]:
            wrapped_cells: List[List[str]] = []
            max_lines = 1
            for c in range(ncols):
                txt = cells[c] if c < len(cells) else ""
                # Estimate char capacity for this column width
                cpl = max(6, int((col_ws[c] * self.PAGE_W_IN * 72.0) / (fs * 0.56)) - 2)
                wlines = self._wrap(txt, cpl)
                wrapped_cells.append(wlines)
                max_lines = max(max_lines, len(wlines))
            return wrapped_cells, max_lines * lh + 6.0

        def _paint_row(wcells: List[List[str]], h_pts: float, is_hdr: bool, stripe: bool) -> None:
            dy = self._pt_to_dy(h_pts)
            bg = "#e2e8f0" if is_hdr else ("#f8fafc" if stripe else "#ffffff")
            rect = patches.Rectangle(
                (self.x_left, self.y_cur - dy), total_w, dy,
                facecolor=bg, edgecolor="#cbd5e1", linewidth=0.5,
            )
            self.ax.add_patch(rect)
            for c in range(ncols):
                if c > 0:
                    self.ax.plot([col_xs[c], col_xs[c]], [self.y_cur - dy, self.y_cur], color="#cbd5e1", linewidth=0.4)
                y_txt = self.y_cur - self._pt_to_dy(3.0)
                for ln in wcells[c]:
                    self.ax.text(
                        col_xs[c] + 0.005, y_txt, ln,
                        fontsize=fs, fontweight="bold" if is_hdr else "normal",
                        color="#0f172a" if is_hdr else "#1e293b",
                        va="top", ha="left", parse_math=False,
                    )
                    y_txt -= self._pt_to_dy(lh)
            self.y_cur -= dy

        hdr_w, hdr_h = _row_wrapped(header)
        self.ensure_space(hdr_h + 24.0)
        _paint_row(hdr_w, hdr_h, is_hdr=True, stripe=False)
        for r_idx, row in enumerate(rows):
            rw, rh = _row_wrapped(row)
            if self.y_cur - self._pt_to_dy(rh) < self.y_bottom:
                self._new_page()
                _paint_row(hdr_w, hdr_h, is_hdr=True, stripe=False)
            _paint_row(rw, rh, is_hdr=False, stripe=(r_idx % 2 == 1))
        self.y_cur -= self._pt_to_dy(7.0)

    def draw_figure(self, img_path: Path, caption: str) -> None:
        if not img_path.exists():
            self.draw_para(f"[Missing figure: {img_path.name}] {caption}", fs=8.5, lh=12.0)
            return
        with Image.open(img_path) as im:
            w_px, h_px = im.size
            arr = im.convert("RGB")
        aspect = h_px / max(1.0, float(w_px))
        target_w_in = min(self.usable_w_in * 0.94, 6.4)
        target_h_in = target_w_in * aspect
        max_h_in = self.usable_h_in * 0.48
        if target_h_in > max_h_in:
            target_h_in = max_h_in
            target_w_in = target_h_in / aspect
        cap_lines = self._wrap(caption, 92) if caption else []
        cap_h_in = (len(cap_lines) * 11.0 + 10.0) * self.PT_TO_IN
        total_need_pts = (target_h_in + cap_h_in) / self.PT_TO_IN + 12.0
        self.ensure_space(total_need_pts)

        w_norm = target_w_in / self.PAGE_W_IN
        h_norm = target_h_in / self.PAGE_H_IN
        x0 = 0.5 - 0.5 * w_norm
        y0 = self.y_cur - h_norm
        ax_img = self.fig.add_axes([x0, y0, w_norm, h_norm])
        ax_img.imshow(arr)
        ax_img.axis("off")
        self.y_cur = y0 - self._pt_to_dy(5.0)
        for ln in cap_lines:
            self.ax.text(
                0.5, self.y_cur, ln,
                fontsize=7.8, color="#475569", va="top", ha="center", parse_math=False,
            )
            self.y_cur -= self._pt_to_dy(10.5)
        self.y_cur -= self._pt_to_dy(8.0)

    def draw_hr(self) -> None:
        self.ensure_space(10.0)
        self.y_cur -= self._pt_to_dy(4.0)
        self.ax.plot([self.x_left, self.x_right], [self.y_cur, self.y_cur], color="#cbd5e1", linewidth=0.7)
        self.y_cur -= self._pt_to_dy(6.0)

    def close(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None
        self.pdf.close()


def render_pdf(title: str, md_sources: List[Tuple[Path, str]], out_pdf: Path, style: str = "academic") -> int:
    del style  # reserved for compatibility
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    blocks = parse_markdown_blocks(md_sources)
    canvas = PdfFlowCanvas(title, out_pdf)
    try:
        for blk in blocks:
            t = blk["type"]
            if t == "part_banner":
                canvas.draw_part_banner(blk["text"])
            elif t == "heading":
                canvas.draw_heading(blk["level"], blk["text"], blk.get("page_break", False))
            elif t == "para":
                canvas.draw_para(blk["text"])
            elif t == "list_item":
                canvas.draw_para(blk["text"], indent=0.014, prefix=blk["bullet"])
            elif t == "quote":
                canvas.draw_box(blk["text"], kind="quote")
            elif t == "math":
                canvas.draw_box(blk["text"], kind="math")
            elif t == "code":
                canvas.draw_box(blk["text"], kind="code")
            elif t == "table":
                canvas.draw_table(blk["header"], blk["rows"])
            elif t == "figure":
                canvas.draw_figure(blk["path"], blk["caption"])
            elif t == "hr":
                canvas.draw_hr()
            elif t == "spacer":
                canvas.y_cur -= canvas._pt_to_dy(blk["pts"])
    finally:
        canvas.close()

    reader = PdfReader(str(out_pdf))
    n_pages = len(reader.pages)
    first_txt = (reader.pages[0].extract_text() or "").strip()
    all_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages)
    leaks = len(re.findall(r"\\(?:frac|lambda|rho|gamma|mu|eta|alpha|beta|pi|sigma|tau|theta|kappa|delta|epsilon|Delta|text|mathrm|mathbf|mathbb|mathcal|top|le|ge|neq|times|cdot|pm|approx|to|rightarrow|infty|sum|perp|succeq|hat|tilde|bar|left|right|ell|in)\b", all_txt))
    assert n_pages >= 3 and len(first_txt) > 80, f"PDF validation failed for {out_pdf}"
    assert leaks == 0, f"Raw LaTeX leak gate failed for {out_pdf}: {leaks} leaks"
    print(f"VERIFIED PDF {out_pdf.relative_to(ROOT)} | pages={n_pages} | bytes={out_pdf.stat().st_size:,} | raw_latex_leaks={leaks}")
    return n_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build print-clean PDFs via pure-Python Matplotlib PdfPages.")
    parser.add_argument("--only", default="thesis,study", help="Comma-separated subset of {paper,thesis,study}")
    args = parser.parse_args()
    targets = {t.strip().lower() for t in args.only.split(",") if t.strip()}

    if "paper" in targets:
        render_pdf(
            "Online Cost Calibration for Budget-Constrained Multi-LLM Routing — Research Paper",
            [(ROOT / "paper" / "research_paper.md", "")],
            ROOT / "paper" / "BiCaR_Research_Paper.pdf",
            style="academic",
        )
    if "thesis" in targets:
        render_pdf(
            "Online Cost Calibration for Budget-Constrained Multi-LLM Routing — M.Tech Thesis",
            [
                (ROOT / "thesis" / "mtech_thesis.md", ""),
                (ROOT / "thesis" / "appendices.md", "APPENDICES"),
            ],
            ROOT / "thesis" / "BiCaR_MTech_Thesis.pdf",
            style="academic",
        )
    if "study" in targets:
        render_pdf(
            "Online Cost Calibration for Multi-LLM Routing — Master Student Study Guide",
            [
                (ROOT / "learning_guide" / "beginner_study_guide.md", "PART 1 — BEGINNER FIRST-PRINCIPLES STUDY GUIDE (LEVELS 0–9)"),
                (ROOT / "learning_guide" / "concept_map.md", "PART 2 — CONCEPT DEPENDENCY MAP & GLOSSARY"),
                (ROOT / "learning_guide" / "mathematics_guide.md", "PART 3 — WHITEBOARD MATHEMATICS & WORKED NUMERICAL EXAMPLES"),
                (ROOT / "learning_guide" / "code_walkthrough.md", "PART 4 — REAL-PROMPT CODEBASE WALKTHROUGH"),
                (ROOT / "learning_guide" / "paper_explanation_guide.md", "PART 5 — SECTION-BY-SECTION PAPER EXPLANATION GUIDE"),
            ],
            ROOT / "learning_guide" / "BiCaR_Master_Study_Guide.pdf",
            style="study",
        )


if __name__ == "__main__":
    main()
