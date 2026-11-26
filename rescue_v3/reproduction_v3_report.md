# Independent Clean-Room Reproduction Report — Rescue v3.0 (V1 Audit)

**Verdict: PASS — BIT-EXACT CLEAN-ROOM REPRODUCTION (`max_abs_diff = 0.0` across all 68,416 numeric entries; 8/8 artifacts byte-identical; `v3_diagnostics_summary.json` identical on 4,035/4,036 lines with only `elapsed_seconds` differing).**

---

## 1. Environment & Isolation Compliance

- **Workspace root:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`
- **Python runtime:** `/Users/adityasharma/anaconda3/bin/python3` (`Python 3.11.5`, `pytest 7.4.0`)
- **Platform:** `macOS 27.2.1` (`Build 26B131`, `arm64`)
- **Determinism / thread pinning:** `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
- **Clean-room isolation audit:**
  - `/Users/adityasharma/Downloads/my mtech thesis/omega_research/`: untouched (zero reads/writes).
  - Frozen `rescue/results/rescue_suite*.csv` (7 files, mtimes `Nov 26 19:20–19:45`): untouched and unmodified.
  - Primary `rescue_v3/` outputs (mtimes `Nov 26 20:16–20:33`): untouched and unmodified; all reproduction outputs isolated strictly inside `rescue_v3/repro_v3/`.

---

## 2. Check 1 — Dataset Artifact SHA-256 Verification (`8/8 PASS`)

**Command:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /Users/adityasharma/anaconda3/bin/python3 data/acquisition/download_verify.py --verify-only
```

- **Exit code:** `0`
- **Timing:** `18.968s` wall (`3.06s` user, `3.56s` sys)
- **Result:** `ALL 8/8 DATASET ARTIFACTS VERIFIED.`

| Artifact | Status | SHA-256 Prefix | Size (bytes) |
|---|---|---|---:|
| `sprout_o3mini` | `VERIFIED` | `feae58fba399427e...` | 25,268,225 |
| `routerbench_0shot` | `VERIFIED` | `7e9a4557ac552715...` | 12,400,811 |
| `routerbench_5shot` | `VERIFIED` | `1af3b5c8d890d9d6...` | 19,680,595 |
| `autobench_answers` | `VERIFIED` | `4a588e9f7d78847a...` | 756,122 |
| `autobench_decisions` | `VERIFIED` | `fa930effbc2bf868...` | 82,072 |
| `autobench_questions` | `VERIFIED` | `c09fff8818218333...` | 298,329 |
| `autobench_matrix` | `VERIFIED` | `a3e6b4891c67c322...` | 446,326 |
| `fusionbench` | `VERIFIED` | `268d666fdf796b0d...` | 2,849,221 |

---

## 3. Check 2 — Unit & Invariant Test Suite (`13/13 PASS`)

**Command:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=. /Users/adityasharma/anaconda3/bin/python3 -m pytest -v tests/
```

- **Exit code:** `0`
- **Timing:** `18.43s` pytest reported (`27.323s` wall: `10.81s` user, `5.39s` sys)
- **Result:** `13 passed in 18.43s` (`8/8` in `tests/test_ospr_suite.py`, `5/5` in `tests/test_rescue_baselines.py`)

Passed tests:
1. `tests/test_ospr_suite.py::test_lodo_zero_prompt_overlap`
2. `tests/test_ospr_suite.py::test_ex_ante_cost_strict_isolation`
3. `tests/test_ospr_suite.py::test_fast_prompt_meta_detects_non_ascii_and_code`
4. `tests/test_ospr_suite.py::test_offline_lp_oracle_matches_scipy_linprog`
5. `tests/test_ospr_suite.py::test_bicar_none_mode_bit_identical_to_base_pacers`
6. `tests/test_ospr_suite.py::test_bicar_learns_price_shock_and_reduces_cost_mae`
7. `tests/test_ospr_suite.py::test_bicar_theorems_1_2_3_numerical_verification`
8. `tests/test_ospr_suite.py::test_stats_helpers`
9. `tests/test_rescue_baselines.py::test_baseline_none_matches_bicar_none`
10. `tests/test_rescue_baselines.py::test_ewma_pm_and_receipt_baselines_adapt_to_price_shock`
11. `tests/test_rescue_baselines.py::test_receipt_io_recovers_asymmetric_output_price_shock`
12. `tests/test_rescue_baselines.py::test_rescue_loaders_schema_and_token_exactness`
13. `tests/test_rescue_baselines.py::test_receipt_scalar_blind_to_pure_token_volume_shift`

---

## 4. Check 3 — End-to-End Clean-Room v3 Diagnostics, Sensitivity & Tables/Figures (`EXACT MATCH`)

**Command:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /Users/adityasharma/anaconda3/bin/python3 rescue_v3/run_v3_diagnostics_and_stats.py \
  --out-dir rescue_v3/repro_v3
```

- **Exit code:** `0`
- **Timing:** `1287.54s` script `elapsed_seconds` (`21m 44.60s` wall: `1054.57s` user, `50.32s` sys; primary run was `414.09s`, difference due to single-threaded OpenMP/BLAS pinning and system load).
- **Headline console checkpoints reproduced identically:**
  - `Trigger Substantively Fired`: `True`
  - `Meta n=9 Shocks (Hier-Clip vs EWMA)`: `mean_diff = -0.0012258500379439912`, `wins = 1/9`, `wilcoxon_p = 0.01171875`, `sign_p = 0.0390625`, `perm_p = 0.01171875`
  - `DeepSeek-R1 max err (micro-USD)`: `8.673617379884035e-13`
  - `AutoBench neg corr(C,Q)`: `19/20`, `mean r = -0.2085`
  - `Exploratory S2B delta vs PD (pp)`: `{'EWMA-PM': 1.056, 'BiCaR-Hier-Clip': 0.824, 'Expl-Decoupled': 1.084}`
  - `Exploratory S1 delta vs PD (pp)`: `Chinese-Eval` (`0.24 / 0.511 / 0.268 / 0.018`), `MBPP` (`-0.01 / 1.271 / 1.597 / 1.25`), `RAGBench` (`0.705 / 0.566 / 0.808 / 0.805`)

### 4.1 Deep Field-by-Field JSON Comparison (`v3_diagnostics_summary.json`)

Recursive traversal of every key, type, numeric value, string, and boolean across `rescue_v3/v3_diagnostics_summary.json` vs. `rescue_v3/repro_v3/v3_diagnostics_summary.json` (ignoring only `$.elapsed_seconds`):

- **Schema & key equality:** 100% identical (0 key/type/length mismatches)
- **Numeric fields compared:** `2,776` (`2,776 / 2,776` exact zero diff)
- **String fields compared:** `591` (`591 / 591` exact match)
- **Boolean fields compared:** `2` (`2 / 2` exact match)
- **JSON `max_abs_diff`:** **`0.000000000000000000e+00`**
- **Unified line diff (`diff -u`):** Exactly **1 line** out of 4,036 differs:
  - Primary (line 3): `"elapsed_seconds": 414.09,` (117,502 bytes; SHA-256 `1236b843aee624f8c95396dd7c731c6bfd1669d8fecda3d288a013fe12adba8e`)
  - Repro (line 3): `"elapsed_seconds": 1287.54,` (117,503 bytes; SHA-256 `168c89ea61534f3a7f59a36cb58053cb8396f1eeed33c398c38e485414fe0dd5`)

### 4.2 CSV, Table, and Figure Parity Matrix

| Artifact (`rescue_v3/` vs `rescue_v3/repro_v3/`) | Dimensions / Lines | Bytes | Byte-Equal | Text-Equal | Numeric Cells | `max_abs_diff` | SHA-256 (Primary == Repro) |
|---|---|---:|:---:|:---:|---:|---:|---|
| `suite3b_ols_sensitivity.csv` | `1620 × 23` | 536,706 | **True** | **True** | 29,160 | `0.000000e+00` | `b2ebac3afbc70e5c5c467b19c6a95d9ae71a5f7aaa2a63fb086ebfd223e76613` |
| `suite4a_val_split_sensitivity.csv` | `1920 × 23` | 610,350 | **True** | **True** | 36,480 | `0.000000e+00` | `14c5b6f6be71534e7726122259c15966440d547c3d44b7c12f4c62ff5697af85` |
| `table11_master_holm_multilevel.md` | 47 lines | 8,332 | **True** | **True** | — | — | `ed7895730d29a523677768798db71f9eccc7d27546275fdc9cc96882bada86e4` |
| `table11_master_holm_multilevel.tex` | 51 lines | 7,035 | **True** | **True** | — | — | `44086a80ffc184444b6bd3627a82549ccf4064ea678200c6b67bb17826787318` |
| `table12_budget_overrun_tails.md` | 44 lines | 5,681 | **True** | **True** | — | — | `26edc4caf7653d83e6b029abb0c1c1376487eba5c088b556c1e0720212f49875` |
| `table12_budget_overrun_tails.tex` | 48 lines | 5,318 | **True** | **True** | — | — | `0d20fc4af34f74fd1ee1cc01dd183e84407bb7ce3fb5f53e2cac6d7e62066a4e` |
| `fig13_root_cause_gauss_seidel_ewma.png` | `1410×4020×4` | 319,356 | **True** | N/A (PNG) | RGBA pixels | `0.000000e+00` | `19c1057028a4201c043f3cd14f0540fe07388ddcce0d68c89197e4008224b8b4` |
| `fig14_regime_map_and_budget_tails.png` | `1440×4080×4` | 247,673 | **True** | N/A (PNG) | RGBA pixels | `0.000000e+00` | `8da721a0b932c0057a9b7ef84ab871762cb70d31faa048b365071ccd84e51676` |

- **Global `max_abs_diff` across all 68,416 numeric entries (2,776 JSON + 29,160 Suite 3B CSV + 36,480 Suite 4A CSV):** **`0.000000000000000000e+00`**

---

## 5. Clean-Room Verdict

All four independent verification checks **PASSED** with zero discrepancy:
1. **Data provenance:** `8/8` authentic dataset artifacts verified via SHA-256.
2. **Code invariants:** `13/13` unit and statistical-invariant tests passed.
3. **Full pipeline reproduction:** All Modules A–E of `rescue_v3/run_v3_diagnostics_and_stats.py` reproduced cleanly into `rescue_v3/repro_v3/` with `max_abs_diff = 0.0` across all `68,416` numeric entries, `100%` exact byte/text equality on both sensitivity CSVs, all four `table11`/`table12` `.md`/`.tex` files, and both `fig13`/`fig14` PNGs, and zero differences in `v3_diagnostics_summary.json` outside `elapsed_seconds`.
4. **Isolation:** Zero modifications to `omega_research/`, frozen `rescue/results/rescue_suite*.csv`, or primary `rescue_v3/` files.
