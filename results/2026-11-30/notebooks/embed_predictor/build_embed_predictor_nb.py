"""Builds embed_predictor.ipynb from bpr_combined_experiment.ipynb (read-only, never modified).

Verbatim copies: warnings, pre-flight, data fetch, setup, D2, encoder *functions*,
replay markdown + machinery, router M1.
New: header, Cell D (MODE=QUICK/MAIN), BGE/E5 encode + heads + self-tests,
preregistration.json (hashed before any fold), run loop, Holm-corrected verdicts.

Writes only under /workspace/bicar_final/embed_predictor/.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
CELLS = HERE / "cells"
SRC = Path("/workspace/bicar_final/colab/bpr_combined_experiment.ipynb")
OUT = HERE / "embed_predictor.ipynb"
src_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
src = nbformat.read(str(SRC), as_version=4)
by_prefix = {}
for c in src.cells:
    if c.source:
        by_prefix[c.source.splitlines()[0]] = c.source

def get(prefix: str) -> str:
    for k, v in by_prefix.items():
        if k.startswith(prefix):
            return v
    raise KeyError(prefix)

def load_cell(name: str) -> str:
    return (CELLS / name).read_text(encoding="utf-8")

HEADER = load_cell("HEADER.md").replace("{src_sha}", src_sha)
C_D = load_cell("C_D.py")
_enc = get("# Cell 2:")
_cut = _enc.find("# Cache all backbone embeddings")
assert _cut > 0, "encoder footer marker not found"
C_ENC = _enc[:_cut] + load_cell("C_ENC_FOOTER.py")
C_EMB = load_cell("C_EMB.py")
C_PR = load_cell("C_PR.py")
C_RUN = load_cell("C_RUN.py")
C_SUM = load_cell("C_SUM.py")

nb = new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
nb.cells = [
    new_code_cell(get("# Silence harmless warnings")),
    new_markdown_cell(HEADER),
    new_code_cell(get("# Cell P:")),
    new_code_cell(C_D),
    new_code_cell(get("# Cell 0:")),
    new_code_cell(get("# Cell 1:")),
    new_code_cell(get("# Cell D2")),
    new_code_cell(C_ENC),
    new_markdown_cell(get("## [REAL PRICE-HISTORY REPLAY]")),
    new_code_cell(get("# Cell R:")),
    new_code_cell(get("# Cell M1")),
    new_code_cell(C_EMB),
    new_code_cell(C_PR),
    new_code_cell(C_RUN),
    new_code_cell(C_SUM),
]
for p in ("# Silence", "# Cell P:", "# Cell 0:", "# Cell 1:", "# Cell D2",
          "## [REAL PRICE-HISTORY REPLAY]", "# Cell R:", "# Cell M1"):
    get(p)

nbformat.write(nb, str(OUT))
print("wrote", OUT, "sha256", hashlib.sha256(OUT.read_bytes()).hexdigest(),
      "cells", len(nb.cells), "bytes", OUT.stat().st_size)
