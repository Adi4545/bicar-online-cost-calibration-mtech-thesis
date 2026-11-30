"""Execute cost_predictor_cmp.ipynb code cells in-process. Not a result."""
from __future__ import annotations
import ast, os, shutil, sys, time, traceback
from pathlib import Path
import nbformat

HERE = Path(__file__).resolve().parent
NB = HERE / "cost_predictor_cmp.ipynb"

def run_mode(mode: str, out: Path, extra_env=None):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    env_keep = dict(os.environ)
    os.environ["BICAR_COST_MODE"] = mode
    os.environ["BICAR_COST_OUT_DIR"] = str(out)
    if extra_env:
        os.environ.update(extra_env)
    nb = nbformat.read(str(NB), as_version=4)
    nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    for src in code:
        ast.parse("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))))
    g = {"__name__": "__main__"}
    t0 = time.time()
    try:
        for i, src in enumerate(code):
            cleaned = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
            print(f"\n===== {mode} cell {i} =====", flush=True)
            exec(compile(cleaned, f"{NB.name}:cell{i}", "exec"), g)
    finally:
        os.environ.clear()
        os.environ.update(env_keep)
    print(f"\n[{mode}] done in {time.time()-t0:.1f}s  out={out}", flush=True)
    verdict = out / "VERDICT.txt"
    z = out.parent / f"cost_predictor_results_{mode}.zip"
    assert verdict.exists() and z.exists(), (verdict, z)
    print(verdict.read_text())
    return g

def main():
    modes = sys.argv[1:] or ["SMOKE"]
    for mode in modes:
        out = HERE / f"results_{mode}"
        extra = {}
        if mode in ("QUICK", "MAIN"):
            data = Path("/workspace/omega/omega85_cleantest/omega_model_search/data")
            assert (data / "xrb_train.parquet").exists(), data
            extra["XRB_DATA_DIR"] = str(data)
        run_mode(mode, out, extra)

if __name__ == "__main__":
    main()
