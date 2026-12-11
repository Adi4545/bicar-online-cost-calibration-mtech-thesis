# Reproducibility (written 2026-12-09)

This file says exactly what reproduces, in which environment, and what does not. It replaces earlier wording such as "bit-for-bit", "byte-for-bit", "clean-room" and "independent reproduction". **Every re-run listed here was done by the author, using the same code and the same data pipeline. None of them is an independent replication.**

## 1. Environments

| Name | Python | numpy | scipy | pandas | scikit-learn | pyarrow | Other |
|---|---|---|---|---|---|---|---|
| **Pinned** (reference) | 3.11.18 | 1.24.3 | 1.11.1 | 2.0.3 | 1.3.0 | 11.0.0 | matplotlib 3.7.2, pypdf 7.1.0 |
| Current (sensitivity) | 3.13.5 | 2.5.5 | 1.18.1 | 3.1.2 | 1.9.1 | (bundled) | — |

The pinned environment follows `PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/requirements_pinned.txt`. It was created with `uv venv --python 3.11` followed by `uv pip install -r ...requirements_pinned.txt` (and pytest). These pins do **not** install on Python 3.13, because pandas 2.0.3 and pyarrow 11 have no wheels for it.

All runs used 1 CPU with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. Scripts that previously hard-coded `/Users/adityasharma/...` now read `BICAR_ROOT`, defaulting to the repository root (`fresh_exp_common.py`), and `BICAR_OUT_DIR` / `RESCUE_OUT_DIR` / `LP_OUT_DIR` for output directories.

## 2. What reproduces

| Artifact | Pinned env | Current env |
|---|---|---|
| Suite 5 Pareto (`rescue_suite5_pareto.csv`, 700 rows) | **Exact** (max \|Δ\| = 0) | Drifts (e.g. RB_MBPP_mixed Shared − EWMA `+1.641` → `+1.955 pp`) |
| Suite 1 multi-split (`rescue_suite1_lodo_multisplit.csv`, 7,560 rows) | Ridge cells exact; HistGBR cells differ by ≤ 0.052 pp per domain (pooled 20-cell mean `+0.233` → `+0.228`) | Drifts (pooled mean `+0.258`) |
| X4v2 curves (11,700 rows) and the E3 statistics | E3 statistics **identical** to committed; 99.8% of curve rows identical | 39% of rows identical, max \|Δ\| `0.579 pp`; stationary TOST results change (see §7.8.2 of the thesis) |
| Table 5.1 PD-Base / TrueC-PD rows (900 streams) | **Exact** (`0.7960/0.6681`, `0.8100/0.6726`) | `0.7954/0.6687`, `0.8097/0.6726` |
| Table 5.1 Offline-LP-Oracle quality | Exact (equal to exact HiGHS LP) | Exact |
| Committed X5v2 hard-stop numbers | **Not reproduced** by the new re-implementation (`run_x5_hardstop_exante.py`); for example, LODO None `63.589` (committed) vs `63.973` (pinned) vs `63.194` (current) | — |
| Crystal Core `verification/verify.py` | — | Passes (35 package files verified; curve summaries recomputed) |

Learned predictors (ExtraTrees, HistGBR, Ridge pipelines) are sensitive to library versions. The LP and dual computations are not.

## 3. Dataset hashes

`python data/acquisition/registry_tools.py` verifies local files against the committed `state/dataset_registry.json` without modifying it.

| Artifact | Status | Rows (registry / local) |
|---|---|---|
| autobench_answers / decisions / questions / matrix | **VERIFIED** (SHA-256 identical) | — |
| sprout_o3mini | SHA mismatch, row count match | 43,288 / 43,288 |
| routerbench_0shot | SHA mismatch, row count match | 36,497 / 36,497 |
| routerbench_5shot | SHA mismatch, row count match | 36,511 / 36,511 |
| fusionbench | SHA mismatch, row count match | 6,286 / 6,286 |

So **4 of 8 files are byte-identical**. The other four were rebuilt from upstream sources and re-serialised to Parquet. For FusionBench, the upstream raw shard SHA-256 (`947168399dd4…`) matches the registry exactly. A rebuild with pyarrow 11 has the same byte size as the committed file (2,849,221 bytes) but a different SHA-256 (`9957641d…`). Rebuilds with pyarrow 11 and pyarrow 19 load to identical DataFrames. Because results in the pinned environment reproduce exactly from these rebuilt files, the SHA differences are serialisation artifacts, not content differences. Byte identity is not claimed.

**Registry handling (fixed).** `data/acquisition/download_verify.py` and `rescue/acquire_external_benchmarks.py` used to overwrite `state/dataset_registry.json` with whatever they downloaded, which made "verification" circular. They now:

- verify against the committed registry, which is read-only;
- write observed hashes to `state/dataset_registry.local.json` (git-ignored);
- change the committed registry only with an explicit `--update-registry`.

Covered by `tests/test_registry_verify.py`.

## 4. Commands

```bash
# pinned env
uv venv /workspace/repos/bicar-venv-pinned --python 3.11
uv pip install --python /workspace/repos/bicar-venv-pinned/bin/python -r PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/requirements_pinned.txt pytest
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/workspace/repos/bicar-venv-pinned/bin/python
# Suites 5 and 1
RESCUE_OUT_DIR=review_fixes_2026-12-09/results/s5_rerun_pinned $PY rescue/run_rescue_experiments.py --suites 5
RESCUE_OUT_DIR=review_fixes_2026-12-09/results/s1_rerun_pinned $PY rescue/run_rescue_experiments.py --suites 1
# X4v2
(cd PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts && BICAR_OUT_DIR=$PWD/../../../review_fixes_2026-12-09/results/x4v2_rerun_pinned $PY run_x4_v2_clean.py)
# Hindsight vs ex-ante cap, LP oracle
BICAR_OUT_DIR=review_fixes_2026-12-09/results/x5_exante_pinned $PY review_fixes_2026-12-09/scripts/run_x5_hardstop_exante.py
LP_OUT_DIR=review_fixes_2026-12-09/results/lp_oracle_pinned $PY review_fixes_2026-12-09/scripts/run_lp_oracle_repair.py
# Analyses
$PY review_fixes_2026-12-09/scripts/analyze_x4v2_e3.py <curves.csv> <out.json>
$PY review_fixes_2026-12-09/scripts/analyze_164pp.py <suite5.csv> <suite1.csv> <out.json>
# Tests (data/raw/*.parquet is git-ignored: fetch it first, otherwise
# tests/test_rescue_baselines.py::test_rescue_loaders_schema_and_token_exactness fails with
# FileNotFoundError data/raw/sprout_o3mini_compact.parquet -> 31 passed, 1 failed on a bare clone)
$PY data/acquisition/download_verify.py          # SPROUT, RouterBench, AutoBench parquets
$PY rescue/acquire_external_benchmarks.py        # FusionBench parquet
$PY -m pytest tests/ PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests   # 32 passed with the data present
```
