#!/usr/bin/env python3
"""
Isolated publication-grade PDF builder for Project Omega Author Omega.
Converts a synchronized Markdown research paper into a clean academic PDF
via headless Chrome using a fresh temporary --user-data-dir (preventing
macOS Chrome profile-lock deadlocks) and runs automated pypdf quality checks.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page {
  size: A4;
  margin: 0.56in 0.58in 0.60in 0.58in;
  @bottom-center {
    content: counter(page);
    font-family: 'Georgia', 'Times New Roman', serif;
    font-size: 8.5pt;
    color: #444;
  }
}
body {
  font-family: 'Georgia', 'Times New Roman', serif;
  font-size: 9.0pt;
  line-height: 1.32;
  color: #1a1a1a;
  max-width: 100%;
}
h1 {
  font-size: 14.5pt;
  line-height: 1.20;
  text-align: center;
  margin: 0 0 6pt 0;
  font-weight: 700;
  color: #111;
}
.author-meta {
  text-align: center;
  font-size: 8.6pt;
  color: #333;
  margin-bottom: 9pt;
  line-height: 1.32;
}
h2 {
  font-size: 10.8pt;
  margin-top: 10pt;
  margin-bottom: 4pt;
  border-bottom: 0.6pt solid #cbd5e1;
  padding-bottom: 1.5pt;
  color: #111;
  page-break-after: avoid;
}
h3 {
  font-size: 9.6pt;
  margin-top: 7pt;
  margin-bottom: 3pt;
  color: #1f2937;
  page-break-after: avoid;
}
p {
  margin: 0 0 4.5pt 0;
  text-align: justify;
  hyphens: auto;
}
.abstract-box {
  background: #f8f9fb;
  border-left: 2.2pt solid #2c5282;
  padding: 6pt 9pt;
  margin: 6pt 0 9pt 0;
  font-size: 8.6pt;
  line-height: 1.32;
}
blockquote {
  border-left: 2pt solid #4a5568;
  background: #f9fafb;
  margin: 5pt 0;
  padding: 4pt 8pt;
  font-size: 8.6pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 7pt 0;
  font-size: 7.4pt;
  line-height: 1.22;
  page-break-inside: avoid;
}
th, td {
  border-top: 0.4pt solid #cbd5e1;
  border-bottom: 0.4pt solid #cbd5e1;
  padding: 2.4pt 3.5pt;
  text-align: left;
  vertical-align: top;
}
thead th {
  border-top: 1.1pt solid #1e293b;
  border-bottom: 0.9pt solid #1e293b;
  background: #f1f5f9;
  font-weight: 700;
}
tbody tr:last-child td {
  border-bottom: 1.1pt solid #1e293b;
}
figure, .fig-wrap {
  margin: 5pt 0 7pt 0;
  text-align: center;
  page-break-inside: avoid;
}
img {
  max-width: 92%;
  max-height: 2.45in;
  height: auto;
  display: block;
  margin: 0 auto 3pt auto;
}
figcaption, .fig-cap {
  font-size: 7.8pt;
  color: #334155;
  text-align: justify;
  line-height: 1.26;
  margin: 1.5pt 6pt 0 6pt;
}
pre {
  background: #f8fafc;
  border: 0.5pt solid #cbd5e1;
  border-radius: 3pt;
  padding: 5pt 7pt;
  font-family: 'Menlo', 'Consolas', monospace;
  font-size: 7.1pt;
  line-height: 1.24;
  white-space: pre-wrap;
  page-break-inside: avoid;
}
code {
  font-family: 'Menlo', 'Consolas', monospace;
  font-size: 8.0pt;
  background: #f1f5f9;
  padding: 0.3pt 2pt;
  border-radius: 2pt;
}
pre code {
  background: transparent;
  padding: 0;
}
ul, ol {
  margin: 3pt 0 5pt 0;
  padding-left: 14pt;
}
li {
  margin-bottom: 1.8pt;
}
.math-display {
  display: block;
  text-align: center;
  margin: 4pt 0;
  font-family: 'Georgia', 'Times New Roman', serif;
  font-style: italic;
  font-size: 8.9pt;
  page-break-inside: avoid;
}
.refs {
  font-size: 7.3pt;
  line-height: 1.22;
  column-count: 2;
  column-gap: 14pt;
}
.refs h2 {
  column-span: all;
}
.refs p, .refs li {
  text-align: left;
  margin-bottom: 2pt;
}
hr {
  border: none;
  border-top: 0.7pt solid #cbd5e1;
  margin: 10pt 0;
}
"""


def _latex_to_unicode(expr: str) -> str:
    """Convert inline/display LaTeX math into crisp publication Unicode/HTML."""
    s = expr.strip()
    # Clean spacing & sizing macros
    s = re.sub(r"\\(left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\(,|;|!|:|quad|qquad|\s)", " ", s)
    # Helper to replace balanced-brace \frac{num}{den} even with nested braces
    def _replace_balanced_frac(text_in: str) -> str:
        while r"\frac{" in text_in:
            idx = text_in.find(r"\frac{")
            i = idx + 6
            depth = 1
            while i < len(text_in) and depth > 0:
                if text_in[i] == "{":
                    depth += 1
                elif text_in[i] == "}":
                    depth -= 1
                i += 1
            num = text_in[idx + 6 : i - 1]
            if i < len(text_in) and text_in[i] == "{":
                j = i + 1
                depth = 1
                while j < len(text_in) and depth > 0:
                    if text_in[j] == "{":
                        depth += 1
                    elif text_in[j] == "}":
                        depth -= 1
                    j += 1
                den = text_in[i + 1 : j - 1]
                text_in = text_in[:idx] + f"({num}) / ({den})" + text_in[j:]
            else:
                break
        return text_in

    s = _replace_balanced_frac(s)
    # Handle \sqrt{x}
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    # Handle \text{...}, \mathrm{...}, \mathbf{...}, \mathcal{...}, \mathbb{...}, \operatorname{...}
    cal_map = {
        "M": "ℳ", "X": "𝒳", "P": "𝒫", "F": "ℱ", "S": "𝒮", "D": "𝒟",
        "L": "ℒ", "O": "𝒪", "N": "𝒩", "R": "ℝ", "E": "𝔼",
    }
    bb_map = {"R": "ℝ", "E": "𝔼", "P": "ℙ", "N": "ℕ"}
    s = re.sub(r"\\mathcal\{([A-Za-z])\}", lambda m: cal_map.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\mathbb\{([A-Za-z])\}", lambda m: bb_map.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname|textsc|texttt|emph)\{([^{}]*)\}", r"\1", s)
    # Handle \tag{N} and \stackrel{a}{b}
    s = re.sub(r"\\tag\{([^{}]+)\}", r"   (\1)", s)
    s = re.sub(r"\\stackrel\{([^{}]+)\}\{([^{}]+)\}", r"\2 (\1)", s)
    # Accents (avoid raw \u escapes inside re.sub templates)
    s = re.sub(r"\\hat\{([^{}]+)\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", lambda m: m.group(1) + "\u0303", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", lambda m: m.group(1) + "\u0304", s)
    s = re.sub(r"\\overline\{([^{}]+)\}", lambda m: m.group(1) + "\u0304", s)
    # Standard math symbols
    replacements = [
        (r"\\arg\\max", "argmax"), (r"\\arg\\min", "argmin"),
        (r"\\max", "max"), (r"\\min", "min"), (r"\\inf", "inf"), (r"\\sup", "sup"),
        (r"\\exp", "exp"), (r"\\ln", "ln"), (r"\\log", "log"),
        (r"\\mathrm", ""), (r"\\top", "ᵀ"), (r"\\perp", "⊥"),
        (r"\\approx", "≈"), (r"\\equiv", "≡"), (r"\\neq", "≠"),
        (r"\\le(?![A-Za-z])", "≤"), (r"\\ge(?![A-Za-z])", "≥"),
        (r"\\leq", "≤"), (r"\\geq", "≥"), (r"\\ll", "≪"), (r"\\gg", "≫"),
        (r"\\lesssim", "≲"), (r"\\gtrsim", "≳"),
        (r"\\succeq", "⪰"), (r"\\succ", "≻"),
        (r"\\times", "×"), (r"\\cdot", "·"), (r"\\pm", "±"),
        (r"\\infty", "∞"), (r"\\sum", "∑"), (r"\\int", "∫"),
        (r"\\in(?![A-Za-z])", "∈"), (r"\\notin", "∉"), (r"\\subseteq", "⊆"),
        (r"\\forall", "∀"), (r"\\exists", "∃"), (r"\\partial", "∂"),
        (r"\\rightarrow", "→"), (r"\\to(?![A-Za-z])", "→"),
        (r"\\leftarrow", "←"), (r"\\gets", "←"),
        (r"\\Rightarrow", "⇒"), (r"\\implies", "⇒"), (r"\\iff", "⇔"),
        (r"\\langle", "⟨"), (r"\\rangle", "⟩"),
        (r"\\ldots", "…"), (r"\\dots", "…"), (r"\\cdots", "⋯"),
        (r"\\mid", "|"), (r"\\middle\|", "|"),
        (r"\\\|", "‖"), (r"\\lVert", "‖"), (r"\\rVert", "‖"),
        (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\gamma", "γ"),
        (r"\\delta", "δ"), (r"\\Delta", "Δ"), (r"\\varepsilon", "ε"), (r"\\epsilon", "ε"),
        (r"\\eta", "η"), (r"\\theta", "θ"), (r"\\kappa", "κ"),
        (r"\\lambda", "λ"), (r"\\Lambda", "Λ"), (r"\\mu", "μ"), (r"\\nu", "ν"),
        (r"\\pi", "π"), (r"\\Pi", "Π"), (r"\\rho", "ρ"), (r"\\sigma", "σ"),
        (r"\\tau", "τ"), (r"\\phi", "φ"), (r"\\psi", "ψ"), (r"\\omega", "ω"),
        (r"\\Omega", "Ω"), (r"\\Sigma", "Σ"), (r"\\dagger", "†"),
        (r"\\%", "%"), (r"\\\$", "$"), (r"\\_", "_"),
        (r"\\\{", "{"), (r"\\\}", "}"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    # Format simple subscripts/superscripts cleanly
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9\*])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    # Remove any stray braces left from grouping like {,}
    s = s.replace("{,}", ",").replace("{", "").replace("}", "")
    return s


def preprocess_markdown(md_text: str, base_dir: Path) -> str:
    """Convert math blocks and resolve relative image paths to file:// URIs."""
    # Protect fenced code blocks
    code_blocks = []
    def _stash_code(m):
        idx = len(code_blocks)
        code_blocks.append(m.group(0))
        return f"@@CODEBLOCK{idx}@@"
    text = re.sub(r"```.*?```", _stash_code, md_text, flags=re.S)

    # Display math $$...$$
    def _disp_math(m):
        return f'\n<div class="math-display">{_latex_to_unicode(m.group(1))}</div>\n'
    text = re.sub(r"\$\$(.*?)\$\$", _disp_math, text, flags=re.S)

    # Inline math $...$ (avoid currency like \$0.55)
    text = text.replace(r"\$", "@@DOLLAR@@")
    def _inl_math(m):
        inner = m.group(1)
        if not inner.strip():
            return m.group(0)
        return f"<em>{_latex_to_unicode(inner)}</em>"
    text = re.sub(r"(?<!\\)\$([^\$\n]+?)(?<!\\)\$", _inl_math, text)
    text = text.replace("@@DOLLAR@@", "$")

    # Resolve markdown image paths ![alt](path) -> absolute file:// URIs
    def _fix_img(m):
        alt, rel = m.group(1), m.group(2)
        if rel.startswith(("http://", "https://", "file://")):
            uri = rel
        else:
            abs_p = (base_dir / rel).resolve()
            uri = abs_p.as_uri()
        return f'<figure><img src="{uri}" alt="{alt}"/><figcaption>{alt}</figcaption></figure>'
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _fix_img, text)

    # Restore code blocks
    for idx, blk in enumerate(code_blocks):
        text = text.replace(f"@@CODEBLOCK{idx}@@", blk)
    return text


def build_pdf(md_path: Path, pdf_path: Path) -> dict:
    raw = md_path.read_text(encoding="utf-8")
    processed = preprocess_markdown(raw, md_path.parent)
    html_body = markdown.markdown(
        processed,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
    )
    # Wrap Abstract section nicely if present
    html_body = re.sub(
        r"<h2>Abstract</h2>\s*(.*?)(?=<h2>)",
        r'<h2>Abstract</h2><div class="abstract-box">\1</div>',
        html_body,
        count=1,
        flags=re.S,
    )
    # Style References section compactly
    html_body = re.sub(
        r"(<h2>References</h2>.*)",
        r'<div class="refs">\1</div>',
        html_body,
        count=1,
        flags=re.S,
    )
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{md_path.stem}</title>
<style>{CSS}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    tmpdir = tempfile.mkdtemp(prefix="author_omega_chrome_")
    html_file = Path(tmpdir) / "paper.html"
    profile_dir = Path(tmpdir) / "chrome_profile"
    html_file.write_text(full_html, encoding="utf-8")
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--disable-extensions",
            "--disable-sync",
            "--disable-default-apps",
            "--disable-background-networking",
            "--disable-crash-reporter",
            "--use-mock-keychain",
            "--password-store=basic",
            "--run-all-compositor-stages-before-draw",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            "--no-pdf-header-footer",
            html_file.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=60, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Verify output PDF with pypdf
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    leaks = re.findall(r"\\(?:frac|mathcal|mathbb|mathrm|textbf|emph|citep|citet|lambda|rho|gamma|delta|mu|sigma|alpha|beta|kappa|nu)\b", full_text)
    return {
        "pdf_path": str(pdf_path.resolve()),
        "pages": len(reader.pages),
        "bytes": pdf_path.stat().st_size,
        "latex_leak_count": len(leaks),
        "latex_leaks_sample": leaks[:10],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--md", required=True)
    parser.add_argument("--pdf", required=True)
    args = parser.parse_args()
    res = build_pdf(Path(args.md), Path(args.pdf))
    print(res)
    if res["latex_leak_count"] > 5:
        sys.exit(2)
