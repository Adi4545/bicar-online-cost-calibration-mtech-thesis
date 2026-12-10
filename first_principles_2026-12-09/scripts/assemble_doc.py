"""Assemble doc/*.md + summary tables into one Markdown and (via pandoc) one PDF."""
import re, subprocess, glob
from pathlib import Path
import pandas as pd
FP = Path(__file__).resolve().parents[1]; D = FP / "doc"; S = FP / "results" / "summary"
DELIV = Path("/workspace/deliverables/bicar-first-principles"); DELIV.mkdir(parents=True, exist_ok=True)
PANDOC = "/workspace/tools/pandoc-venv/lib/python3.13/site-packages/pypandoc/files/pandoc"


def tbl(name, cols=None, fmt=3):
    p = S / f"{name}.csv"
    if not p.exists():
        return f"_(table {name} not available: experiment did not finish)_"
    d = pd.read_csv(p)
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    d = d.round(fmt).astype(str)
    L = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    L += ["| " + " | ".join(r) + " |" for r in d.values.tolist()]
    return "\n".join(L)


def fig(name, cap):
    p = FP / "figures" / f"{name}.png"
    return f"![{cap}](../figures/{name}.png)\n" if p.exists() else f"_(figure {name} not available)_\n"


subs = {}
if (S / "sweep_classification.csv").exists():
    c = pd.read_csv(S / "sweep_classification.csv")
    subs["SWEEP_CLASS"] = "\n".join(f"| {r.param} | {r.chosen} | {r.best_value} | {r.q_chosen:.2f} | {r.best_minus_chosen_pp:.3f} | {r.range_pp:.3f} | {r.classification} |" for r in c.itertuples())
for k, v in (D / "subs.txt").read_text().split("\n@@\n") if (D / "subs.txt").exists() else []:
    pass
txt_subs = {}
for f in sorted(D.glob("sub_*.txt")):
    txt_subs[f.stem[4:]] = f.read_text()


def fill(s):
    for k in re.findall(r"\{\{([A-Z0-9_]+)\}\}", s):
        if k in txt_subs:
            s = s.replace("{{" + k + "}}", txt_subs[k])
        elif k.startswith("TBL_"):
            s = s.replace("{{" + k + "}}", tbl(k[4:].lower()))
        elif k.startswith("FIG_"):
            s = s.replace("{{" + k + "}}", fig(k[4:], k[4:]))
        elif k in subs:
            s = s.replace("{{" + k + "}}", subs[k])
        else:
            s = s.replace("{{" + k + "}}", "_(not available)_")
    return s


order = [f for f in sorted(D.glob("[0-9][0-9]_*.md")) if f.name not in ("00_front.md", "70_qa.md")]
parts = [(D / "00_front.md").read_text()] if (D / "00_front.md").exists() else []
for f in order:
    parts.append(f.read_text())
qa = [x.read_text() for x in sorted(D.glob("qa_*.md"))]
out = []
for p in parts:
    out.append(fill(p))
md = "\n\n\\newpage\n\n".join(out)
if qa:
    md += "\n\n\\newpage\n\n# Viva Q&A bank\n\n" + fill("\n\n".join(qa))
# fix figure relative paths for both md and pdf: copy figures next to deliverable
import shutil
(DELIV / "figures").mkdir(exist_ok=True)
for f in (FP / "figures").glob("*.png"):
    shutil.copy(f, DELIV / "figures" / f.name)
md = md.replace("(../figures/", "(figures/")
(DELIV / "BiCaR_from_First_Principles.md").write_text(md)
r = subprocess.run([PANDOC, "BiCaR_from_First_Principles.md", "-o", "BiCaR_from_First_Principles.pdf", "--pdf-engine=pdflatex",
                    "-V", "geometry:margin=2cm", "-V", "fontsize=10pt", "--toc", "--toc-depth=2", "-H", str(D / "header.tex"), "-f", "markdown+tex_math_dollars+pipe_tables"],
                   cwd=DELIV, capture_output=True, text=True)
print("pandoc rc", r.returncode, r.stderr[-800:])
