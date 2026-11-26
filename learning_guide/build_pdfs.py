#!/usr/bin/env python3
"""Render print-clean academic PDFs using local Google Chrome Headless and verify via pypdf:
  1. paper/BiCaR_Research_Paper.pdf
  2. thesis/BiCaR_MTech_Thesis.pdf
  3. learning_guide/BiCaR_Master_Study_Guide.pdf
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def clean_inline_math(text: str) -> str:
    """Convert common LaTeX math tokens into clean print-safe HTML/Unicode so offline PDFs render crisply with zero raw LaTeX leaks."""
    rep = [
        (r"\\begin\{aligned\}|\\end\{aligned\}", ""),
        (r"\\underbrace\{([^}]+)\}_\{([^}]+)\}", r"\1 [\2]"),
        (r"\\stackrel\{([^}]+)\}\{([^}]+)\}", r"\2 (\1)"),
        (r"\\operatorname\{([^}]+)\}", r"\1"),
        (r"\\lambda(?![A-Za-z])", "&lambda;"), (r"\\Lambda(?![A-Za-z])", "&Lambda;"),
        (r"\\rho(?![A-Za-z])", "&rho;"), (r"\\gamma(?![A-Za-z])", "&gamma;"),
        (r"\\mu(?![A-Za-z])", "&mu;"), (r"\\eta(?![A-Za-z])", "&eta;"),
        (r"\\pi(?![A-Za-z])", "&pi;"), (r"\\tau(?![A-Za-z])", "&tau;"),
        (r"\\kappa(?![A-Za-z])", "&kappa;"), (r"\\delta(?![A-Za-z])", "&delta;"),
        (r"\\Delta(?![A-Za-z])", "&Delta;"), (r"\\epsilon(?![A-Za-z])", "&epsilon;"),
        (r"\\varepsilon(?![A-Za-z])", "&epsilon;"), (r"\\sigma(?![A-Za-z])", "&sigma;"),
        (r"\\Sigma(?![A-Za-z])", "&Sigma;"), (r"\\psi(?![A-Za-z])", "&psi;"),
        (r"\\phi(?![A-Za-z])", "&phi;"), (r"\\varphi(?![A-Za-z])", "&phi;"),
        (r"\\Phi(?![A-Za-z])", "&Phi;"), (r"\\theta(?![A-Za-z])", "&theta;"),
        (r"\\nu(?![A-Za-z])", "&nu;"), (r"\\omega(?![A-Za-z])", "&omega;"),
        (r"\\Omega(?![A-Za-z])", "&Omega;"), (r"\\alpha(?![A-Za-z])", "&alpha;"),
        (r"\\beta(?![A-Za-z])", "&beta;"), (r"\\ell(?![A-Za-z])", "l"),
        (r"\\partial(?![A-Za-z])", "&part;"), (r"\\nabla(?![A-Za-z])", "&nabla;"),
        (r"\\top(?![A-Za-z])", "<sup>T</sup>"),
        (r"\\le(?![A-Za-z])", "&le;"), (r"\\leq(?![A-Za-z])", "&le;"),
        (r"\\ge(?![A-Za-z])", "&ge;"), (r"\\geq(?![A-Za-z])", "&ge;"),
        (r"\\ll(?![A-Za-z])", "&Lt;"), (r"\\gg(?![A-Za-z])", "&Gt;"),
        (r"\\neq(?![A-Za-z])", "&ne;"), (r"\\ne(?![A-Za-z])", "&ne;"),
        (r"\\approx(?![A-Za-z])", "&approx;"), (r"\\equiv(?![A-Za-z])", "&equiv;"),
        (r"\\sim(?![A-Za-z])", "~"), (r"\\propto(?![A-Za-z])", "&prop;"),
        (r"\\times(?![A-Za-z])", "&times;"), (r"\\cdot(?![A-Za-z])", "&middot;"),
        (r"\\cdots(?![A-Za-z])", "&ctdot;"), (r"\\ldots(?![A-Za-z])", "&hellip;"),
        (r"\\dots(?![A-Za-z])", "&hellip;"), (r"\\pm(?![A-Za-z])", "&plusmn;"),
        (r"\\infty(?![A-Za-z])", "&infin;"), (r"\\iff(?![A-Za-z])", "&hArr;"),
        (r"\\implies(?![A-Za-z])", "&rArr;"), (r"\\to(?![A-Za-z])", "&rarr;"),
        (r"\\rightarrow(?![A-Za-z])", "&rarr;"), (r"\\Rightarrow(?![A-Za-z])", "&rArr;"),
        (r"\\mapsto(?![A-Za-z])", "&rarr;"), (r"\\leftrightarrow(?![A-Za-z])", "&harr;"),
        (r"\\in(?![A-Za-z])", "&isin;"), (r"\\notin(?![A-Za-z])", "&notin;"),
        (r"\\subseteq(?![A-Za-z])", "&sube;"), (r"\\subset(?![A-Za-z])", "&sub;"),
        (r"\\cup(?![A-Za-z])", "&cup;"), (r"\\cap(?![A-Za-z])", "&cap;"),
        (r"\\emptyset(?![A-Za-z])", "&empty;"), (r"\\setminus(?![A-Za-z])", " \\ "),
        (r"\\forall(?![A-Za-z])", "&forall;"), (r"\\exists(?![A-Za-z])", "&exist;"),
        (r"\\sum(?![A-Za-z])", "&sum;"), (r"\\prod(?![A-Za-z])", "&prod;"),
        (r"\\int(?![A-Za-z])", "&int;"), (r"\\perp(?![A-Za-z])", "&perp;"),
        (r"\\succeq(?![A-Za-z])", "&succeq;"), (r"\\preceq(?![A-Za-z])", "&preceq;"),
        (r"\\succ(?![A-Za-z])", "&gt;"), (r"\\prec(?![A-Za-z])", "&lt;"),
        (r"\\square(?![A-Za-z])", "&#9633;"), (r"\\blacksquare(?![A-Za-z])", "&#9632;"),
        (r"\\langle(?![A-Za-z])", "&lang;"), (r"\\rangle(?![A-Za-z])", "&rang;"),
        (r"\\lfloor(?![A-Za-z])", "&lfloor;"), (r"\\rfloor(?![A-Za-z])", "&rfloor;"),
        (r"\\mid(?![A-Za-z])", "|"), (r"\\middle\|", "|"),
        (r"\\mathbb\{([A-Za-z]+)\}", r"<b>\1</b>"),
        (r"\\mathcal\{([A-Za-z]+)\}", r"<i>\1</i>"),
        (r"\\arg\\max(?![A-Za-z])", "arg max"), (r"\\argmax(?![A-Za-z])", "arg max"),
        (r"\\arg\\min(?![A-Za-z])", "arg min"), (r"\\argmin(?![A-Za-z])", "arg min"),
        (r"\\inf(?![A-Za-z])", "inf"), (r"\\sup(?![A-Za-z])", "sup"),
        (r"\\min(?![A-Za-z])", "min"), (r"\\max(?![A-Za-z])", "max"),
        (r"\\ln(?![A-Za-z])", "ln"), (r"\\exp(?![A-Za-z])", "exp"),
        (r"\\log(?![A-Za-z])", "log"), (r"\\Pr(?![A-Za-z])", "Pr"),
        (r"\\hat\{([^}]+)\}", r"\1&#770;"), (r"\\tilde\{([^}]+)\}", r"\1&#771;"),
        (r"\\bar\{([^}]+)\}", r"\1&#772;"), (r"\\widehat\{([^}]+)\}", r"\1&#770;"),
        (r"\\text\{([^}]+)\}", r"\1"), (r"\\textrm\{([^}]+)\}", r"\1"), (r"\\textbf\{([^}]+)\}", r"<b>\1</b>"),
        (r"\\mathrm\{([^}]+)\}", r"\1"), (r"\\mathbf\{([^}]+)\}", r"<b>\1</b>"), (r"\\texttt\{([^}]+)\}", r"\1"),
        (r"\\sqrt\{([^}]+)\}", r"&radic;(\1)"),
        (r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr)(?![A-Za-z])", ""),
        (r"\\(?:quad|qquad|;|,|:|!| )(?![A-Za-z])", " "),
        (r"\\\|", "||"), (r"\\\{", "{"), (r"\\\}", "}"), (r"\\%", "%"), (r"\\_", "_"), (r"\\&", "&amp;"), (r"\\\\", "<br>"),
    ]

    def _replace_fracs(s: str) -> str:
        for _ in range(3):
            new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
            if new_s == s:
                break
            s = new_s
        return s

    def _fmt_math(expr: str) -> str:
        s = html.escape(expr.strip())
        s = _replace_fracs(s)
        for pat, r in rep:
            s = re.sub(pat, r, s)
        s = _replace_fracs(s)
        s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", s)
        s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
        s = re.sub(r"_([A-Za-z0-9\*])", r"<sub>\1</sub>", s)
        s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"\^([A-Za-z0-9\*\-])", r"<sup>\1</sup>", s)
        s = s.replace("{", "").replace("}", "")
        s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
        return s

    text = re.sub(r"\$\$(.+?)\$\$", lambda m: f'<div class="math-block">{_fmt_math(m.group(1))}</div>', text, flags=re.S)
    text = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", lambda m: f'<span class="math-inline">{_fmt_math(m.group(1))}</span>', text)
    text = text.replace(r"\$", "$")
    return text


def md_to_html(md_text: str, base_dir: Path) -> str:
    """Clean, dependency-free Markdown-to-HTML converter supporting headings, tables, code, lists, images, and math."""
    lines = md_text.splitlines()
    out: List[str] = []
    in_code = False
    code_buf: List[str] = []
    in_list = False
    in_table = False
    table_rows: List[List[str]] = []

    def flush_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def flush_table():
        nonlocal in_table, table_rows
        if in_table and table_rows:
            out.append("<table><thead><tr>" + "".join(f"<th>{fmt_inline(c)}</th>" for c in table_rows[0]) + "</tr></thead><tbody>")
            for row in table_rows[2:]:
                out.append("<tr>" + "".join(f"<td>{fmt_inline(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table>")
        in_table = False
        table_rows = []

    def fmt_inline(s: str) -> str:
        parts = re.split(r"(`[^`]+`)", s)
        res = []
        for idx, p in enumerate(parts):
            if idx % 2 == 1:
                res.append(f"<code>{html.escape(p[1:-1])}</code>")
            else:
                seg = clean_inline_math(p)
                def _img(m):
                    alt, src = m.group(1), m.group(2)
                    if not src.startswith(("http://", "https://", "file://")):
                        abs_p = (base_dir / src).resolve()
                        src = abs_p.as_uri()
                    return f'<figure><img src="{src}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'
                seg = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _img, seg)
                seg = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', seg)
                seg = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", seg)
                seg = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", seg)
                res.append(seg)
        return "".join(res)

    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            flush_list(); flush_table()
            if in_code:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                code_buf = []; in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(ln); i += 1; continue

        if ln.strip() == "$$":
            flush_list(); flush_table()
            mbuf = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                mbuf.append(lines[i]); i += 1
            out.append(clean_inline_math("$$\n" + "\n".join(mbuf) + "\n$$"))
            i += 1
            continue

        if ln.strip().startswith("|") and ln.strip().endswith("|"):
            flush_list()
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            table_rows.append(cells)
            in_table = True
            i += 1
            continue
        else:
            flush_table()

        s = ln.strip()
        if not s:
            flush_list(); i += 1; continue
        if s == "---" or s == "***":
            flush_list(); out.append("<hr>"); i += 1; continue
        if s.startswith("#"):
            flush_list()
            lvl = min(6, len(s) - len(s.lstrip("#")))
            txt = s[lvl:].strip()
            cls = ' class="chapter-break"' if (lvl == 2 and any(k in txt for k in ["Chapter ", "Appendix ", "PART "])) else ""
            out.append(f"<h{lvl}{cls}>{fmt_inline(txt)}</h{lvl}>")
            i += 1; continue
        if s.startswith("> "):
            flush_list()
            out.append(f"<blockquote>{fmt_inline(s[2:])}</blockquote>")
            i += 1; continue
        if re.match(r"^[-*+]\s+", s) or re.match(r"^\d+\.\s+", s):
            if not in_list:
                out.append("<ul>"); in_list = True
            item = re.sub(r"^([-*+]|\d+\.)\s+", "", s)
            out.append(f"<li>{fmt_inline(item)}</li>")
            i += 1; continue
        flush_list()
        out.append(f"<p>{fmt_inline(s)}</p>")
        i += 1

    flush_list(); flush_table()
    return "\n".join(out)


def render_pdf(title: str, md_sources: List[Tuple[Path, str]], out_pdf: Path, style: str = "academic") -> int:
    font = '"Georgia", "Times New Roman", serif' if style == "academic" else '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    body_parts = []
    for path, banner in md_sources:
        if banner:
            body_parts.append(f'<div class="part-banner">{html.escape(banner)}</div>')
        body_parts.append(md_to_html(path.read_text(encoding="utf-8"), path.parent))

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>{html.escape(title)}</title>
<style>
  @page {{ size: A4; margin: 18mm 18mm 20mm 18mm; }}
  body {{ font-family: {font}; font-size: 10.2pt; line-height: 1.48; color: #111827; max-width: 100%; }}
  h1 {{ font-size: 18pt; color: #0f172a; border-bottom: 2px solid #0072B2; padding-bottom: 6px; margin-top: 0; }}
  h2 {{ font-size: 13.5pt; color: #005082; margin-top: 18px; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; page-break-after: avoid; }}
  h3 {{ font-size: 11.2pt; color: #1e293b; margin-top: 14px; page-break-after: avoid; }}
  .chapter-break {{ page-break-before: always; }}
  .part-banner {{ page-break-before: always; background: #0f172a; color: #fff; padding: 10px 14px; font-size: 12pt; font-weight: 700; border-radius: 6px; margin-bottom: 14px; }}
  .part-banner:first-child {{ page-break-before: auto; }}
  p {{ margin: 6px 0 8px; text-align: justify; }}
  ul {{ margin: 5px 0 10px; padding-left: 20px; }}
  li {{ margin-bottom: 3px; }}
  blockquote {{ border-left: 3px solid #0072B2; margin: 10px 0; padding: 6px 12px; background: #f8fafc; color: #334155; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: 8.6pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  pre {{ background: #f8fafc; border: 1px solid #cbd5e1; padding: 8px 10px; border-radius: 5px; overflow-x: auto; font-size: 8.2pt; line-height: 1.35; page-break-inside: avoid; }}
  pre code {{ background: transparent; padding: 0; }}
  .math-block {{ background: #f8fafc; border-left: 3px solid #0072B2; padding: 8px 12px; margin: 10px 0; text-align: center; font-family: Georgia, serif; font-size: 10pt; page-break-inside: avoid; }}
  .math-inline {{ font-family: Georgia, serif; font-style: italic; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 8.2pt; page-break-inside: auto; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 6px; text-align: left; }}
  th {{ background: #e2e8f0; color: #0f172a; font-weight: 700; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  figure {{ text-align: center; margin: 12px 0; page-break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 210mm; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 8.5pt; color: #475569; margin-top: 4px; }}
  hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 14px 0; }}
  a {{ color: #005082; text-decoration: none; }}
</style></head><body>
{''.join(body_parts)}
</body></html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(doc)
        html_path = Path(tf.name)
    chrome_profile = tempfile.mkdtemp(prefix="bicar_chrome_")
    try:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([
            CHROME,
            "--headless=new",
            f"--user-data-dir={chrome_profile}",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--metrics-recording-only",
            "--disable-default-apps",
            "--mute-audio",
            "--disable-dev-shm-usage",
            "--disable-component-update",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ], capture_output=True, text=True, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f"Chrome print-to-pdf failed ({proc.returncode}): {proc.stderr[-1000:]}")
    finally:
        html_path.unlink(missing_ok=True)
        shutil.rmtree(chrome_profile, ignore_errors=True)

    reader = PdfReader(str(out_pdf))
    n_pages = len(reader.pages)
    first_txt = (reader.pages[0].extract_text() or "").strip()
    all_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages)
    leaks = len(re.findall(r"\\(?:frac|lambda|rho|gamma|mu|eta|alpha|beta|pi|sigma|tau|theta|kappa|delta|epsilon|Delta|text|mathrm|mathbf|mathbb|mathcal|top|le|ge|neq|times|cdot|pm|approx|to|rightarrow|infty|sum|perp|succeq|hat|tilde|bar|left|right|ell|in)\b", all_txt))
    assert n_pages >= 3 and len(first_txt) > 80, f"PDF validation failed for {out_pdf}"
    print(f"VERIFIED PDF {out_pdf.relative_to(ROOT)} | pages={n_pages} | bytes={out_pdf.stat().st_size:,} | raw_latex_leaks={leaks}")
    return n_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build print-clean PDFs via headless Chrome.")
    parser.add_argument("--only", default="paper,thesis,study", help="Comma-separated subset of {paper,thesis,study}")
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
