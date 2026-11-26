# Independent Clean-Room Reproduction Report — BiCaR (Agent A23)

- **Verifier:** Independent Verifier Agent A23 (Team C — Clean-Room Independent Reproducer, Section 29)
- **Protocol Verified:** `state/experimental_protocol.json` (`protocol_version = 1.0_FROZEN`)
- **Execution Date:** 2026-11-26
- **Overall Verdict:** **`REPRODUCED` (Exact Bit-for-Bit Deterministic Parity — `max_abs_diff = 0.0`)**
- **Reproduction Script:** `validation/repro_run/repro_independent.py`
- **Machine-Readable Diff Ledger:** `validation/repro_run/diff_summary.json`
- **Raw Reproduced Slice Tables:** `validation/repro_run/repro_suite{1,2,3,4}.csv`

---

## 1. Executive Summary

An independent clean-room reproduction of BiCaR (*Hierarchical Bounded-Gram Online Label-Free Billing Calibration*) was executed from scratch using **only** (i) the 5 SHA-256-verified raw dataset artifacts under `data/raw/`, (ii) the documented library modules under `src/` (with **zero** imports from `experiments/` and **zero** copying from `results/metrics/`), and (iii) the frozen hyperparameters loaded programmatically from `state/experimental_protocol.json`. All runs enforced single-threaded BLAS determinism (`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).

| Verification Gate | Scope | Result | Key Quantitative Metric | Tag |
|---|---|---|---|---|
| 1. Raw Dataset Integrity | `data/acquisition/download_verify.py --verify-only` | **5/5 PASS** | 5/5 SHA-256 checksums exact match | `REPRODUCED` |
| 2. Unit & Theorem Tests | `PYTHONPATH=. pytest -v tests/` | **8/8 PASS** | 2.31 s; includes `mode='none'` bit-identity & Theorems 1–3 | `REPRODUCED` |
| 3. Core Clean-Room Slices | 8 requested slices × 5 seeds × 4 core methods × 11 metrics | **160/160 rows, 1,760/1,760 cells** | `max_abs_diff = 0.0` (`round_trip`); `0` CSV string mismatches; `180/180` NaN parity | `REPRODUCED` |
| 4. Extended Clean-Room Slices | 10 slices (incl. AutoBench-2026-10 & WrapperHidden) × 5 seeds × 8 methods × 11 metrics | **400/400 rows, 4,400/4,400 cells** | `max_abs_diff = 0.0` (`round_trip`); `0` CSV string mismatches; `240/240` NaN parity | `REPRODUCED` |
| 5. Theorems 1–3 Numerical Check | `verify_bicar_theorems_numerically(seed=42, n_mc=40000)` | **ALL PASS** | Thm 1a gap `0.0000` (ratio `3.000x`), Thm 1b gap `+2.07 pp`, Thm 2a ID recovery `+6.15 pp`, Thm 3 max norm `0.439 <= 30.62` vs RLS eig `5,790.9` | `REPRODUCED` |

> **Floating-Point Parser Note (Full Transparency):** When reading primary CSVs with `pandas.read_csv(..., float_precision="round_trip")` (exact IEEE-754 decimal-to-binary round-trip) or comparing raw serialized CSV strings cell-by-cell, every single one of the **1,760 core cells** and **4,400 extended cells** matches with **`max_abs_diff = 0.0`** (`0` exact CSV string mismatches). Using pandas' default fast C `strtod` parser introduces at most a **1-ULP parsing discrepancy** (`max_abs_diff = 5.684e-14` on `mean_lambda = 409.12532504322706` across core slices, relative error `1.389e-16`; `2.274e-13` on `mean_lambda = 1617.5540256063393` across extended slices, relative error `1.406e-16`) — well below `1e-12` and confirmed to be purely decimal-text parser rounding rather than computational drift.

---

## 2. Environment, Data Integrity & Unit Test Verification

### 2.1 Execution Environment
- **Python:** `3.11.5` (`pytest 7.4.0`)
- **Platform:** `macOS-27.2.1-x86_64-i386-64bit`
- **Determinism Flags:** `VECLIB_MAXIMUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Total Clean-Room Reproduction Runtime:** `84.37 s` (all 10 slices × 5 seeds × 8 methods + theorem verification)

### 2.2 Dataset SHA-256 Checksum Verification (`5/5 PASS`)
Executed `python3 data/acquisition/download_verify.py --verify-only`:
- `sprout_o3mini` (`feae58fba399427e...`, 25,268,225 bytes) — **VERIFIED** (`43,012` clean deduplicated rows × `14` LLMs; `276` duplicate prompts dropped, `0` NaN rows)
- `routerbench_0shot` (`7e9a4557ac552715...`, 12,400,811 bytes) — **VERIFIED** (`36,481` clean deduplicated rows × `11` LLMs; `16` duplicate prompts dropped, `0` NaN rows)
- `routerbench_5shot` (`1af3b5c8d890d9d6...`, 19,680,595 bytes) — **VERIFIED**
- `autobench_answers` (`4a588e9f7d78847a...`, 756,122 bytes) — **VERIFIED**
- `autobench_decisions` (`fa930effbc2bf868...`, 82,072 bytes) — **VERIFIED**

### 2.3 Unit & Mathematical Invariant Test Suite (`8/8 PASS`)
Executed `PYTHONPATH=. pytest -v tests/` (passed in `2.31 s`):
1. `test_lodo_zero_prompt_overlap` — **PASSED**
2. `test_ex_ante_cost_strict_isolation` — **PASSED**
3. `test_fast_prompt_meta_detects_non_ascii_and_code` — **PASSED**
4. `test_offline_lp_oracle_matches_scipy_linprog` — **PASSED**
5. `test_bicar_none_mode_bit_identical_to_base_pacers` — **PASSED**
6. `test_bicar_learns_price_shock_and_reduces_cost_mae` — **PASSED**
7. `test_bicar_theorems_1_2_3_numerical_verification` — **PASSED**
8. `test_stats_helpers` — **PASSED**

### 2.4 Independent Anti-Leakage Verification
Inside `repro_independent.py`, every LODO fold (`RAGBench`, `GPQA`, `MBPP`, `Chinese-Eval`), the `RouterBench 0-shot -> 5-shot` aligned split, and the `AutoBench-2026-10` 50/50 split explicitly asserted zero pairwise prompt-hash/index overlap across all partitions, strictly training-only featurizer & predictor fitting, and strictly finite positive ex-ante cost predictions. All assertions passed without exception.

---

## 3. Cell-by-Cell Verification Summary Across All 4 Suites

Every reproduced cell across all 11 numeric metrics (`mean_quality`, `id_quality`, `ood_quality`, `mean_cost`, `target_b`, `budget_ratio`, `budget_violation_pct`, `hard_cap_fallback_rate`, `mean_lambda`, `log_cost_mae_raw`, `log_cost_mae_cal`) was matched 1-to-1 (`validate="one_to_one"`) against the primary CSV files in `results/metrics/`.

### 3.1 Core Required Comparison (8 Requested Slices × 5 Seeds × 4 Core Methods)
Core methods: `Static-Lambda`, `PD-Base`, `BiCaR-Hier+PD`, `TrueC-PD (OracleCost-UB)`.

| Suite | Primary CSV | Slices (`seeds=0..4`) | Rows | Finite Cells | Exact Zero | NaN Matched | CSV String Mismatches | `max_abs_diff` (`round_trip`) | `max_abs_diff` (fast C parser) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Suite 1** | `results/metrics/main_suite1_sprout.csv` | `RAGBench`, `GPQA` (`b=0.20`, `mixed_uniform`) | 40 | 400 | 400 | 40 | 0 | `0.000e+00` | `1.421e-14` | `REPRODUCED` |
| **Suite 2** | `results/metrics/main_suite2_routerbench.csv` | `MBPP`, `Chinese-Eval` (`b=0.20`, `mixed_uniform`) | 40 | 400 | 400 | 40 | 0 | `0.000e+00` | `2.842e-14` | `REPRODUCED` |
| **Suite 3** | `results/metrics/main_suite3_price_shocks.csv` | SPROUT 5× `gpt-4o-mini`, RB 5× `gpt-3.5-turbo-1106` (`b=0.12`) | 40 | 400 | 400 | 40 | 0 | `0.000e+00` | `5.684e-14` | `REPRODUCED` |
| **Suite 4** | `results/metrics/main_suite4_controls.csv` | `UniformShift_5shot_PromptVisible`, `Pure_ID_Control` SPROUT (`b=0.30`) | 40 | 380 | 380 | 60 | 0 | `0.000e+00` | `7.105e-15` | `REPRODUCED` |
| **Total (Core)** | **All 4 primary suite CSVs** | **8 requested slices (40 streams)** | **160** | **1,580** | **1,580** | **180** | **0** | **`0.000e+00`** | **`5.684e-14`** | **`REPRODUCED`** |

### 3.2 Extended Comparison (10 Slices × 5 Seeds × 8 Methods)
Adding the 4 plug-in pacer universality methods (`EMA-Pacer`, `BiCaR-Hier+EMA`, `Pathwise-Pacer`, `BiCaR-Hier+Pathwise`) plus 2 bonus corroboration slices (`AutoBench-2026-10` 5× `Deepseek-v4-flash-0731` at `b_frac=0.04` and `UniformShift_5shot_WrapperHidden` at `b_frac=0.30`) yields **400/400 matched rows**, **4,160/4,160 exact-zero finite cells**, **240/240 exact NaN matches**, **`0` CSV string mismatches**, and **`max_abs_diff = 0.000e+00`** (`2.274e-13` under default fast C parser) — **`REPRODUCED`**.

---

## 4. Reproduced 5-Seed Performance Findings (Core 4 Methods)

All values below are independently reproduced 5-seed means (`seeds=0..4`), verified identical to the corresponding primary rows (`|repro - primary| = 0.0`).

| Suite & Slice | `Static-Lambda` Q (FB%) | `PD-Base` Q (ID / OOD) | `BiCaR-Hier+PD` Q (ID / OOD) | $\Delta$ BiCaR vs PD (Overall / ID / OOD) | `TrueC-PD` Q | BiCaR Log-Cost MAE (`raw -> cal`) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **S1:** SPROUT `RAGBench` (`b=0.20`) | 0.8567 (14.31%) | 0.8715 (0.8466 / 0.9089) | **0.8749** (0.8500 / 0.9122) | **+0.34 pp** (+0.34 / +0.33) | 0.8802 | `0.6040 -> 0.4805` (-20.4%) | `REPRODUCED` |
| **S1:** SPROUT `GPQA` (`b=0.20`) | 0.6375 (41.97%) | **0.7154** (0.8450 / 0.5209) | 0.7074 (0.8450 / 0.5009) | -0.80 pp (+0.00 / -2.00) | 0.7368 | `0.4442 -> 0.4366` (-1.7%) | `REPRODUCED` |
| **S2:** RB `MBPP` (`b=0.20`) | 0.4046 (80.61%) | 0.6283 (0.6871 / 0.5400) | **0.6438** (0.7268 / 0.5193) | **+1.56 pp** (**+3.97** / -2.07) | 0.6496 | `0.7809 -> 0.2350` (**-69.9%**) | `REPRODUCED` |
| **S2:** RB `Chinese-Eval` (`b=0.20`) | 0.5972 (6.64%) | 0.5935 (0.7520 / 0.3557) | **0.6018** (0.7478 / 0.3828) | **+0.83 pp** (-0.42 / **+2.72**) | 0.6145 | `0.5417 -> 0.2133` (**-60.6%**) | `REPRODUCED` |
| **S3:** SPROUT 5× `gpt-4o-mini` (`b=0.12`) | 0.7964 (26.80%) | 0.7925 (0.8294 / 0.7740) | **0.8297** (0.8322 / 0.8285) | **+3.72 pp** (+0.28 / **+5.45**) | 0.8410 | `0.5660 -> 0.4574` (vs PD `0.8341`) | `REPRODUCED` |
| **S3:** RB 5× `gpt-3.5-turbo-1106` (`b=0.12`) | 0.6490 (18.73%) | 0.7033 (0.7248 / 0.6925) | **0.7173** (0.7277 / 0.7121) | **+1.41 pp** (+0.29 / **+1.96**) | 0.7216 | `0.2131 -> 0.1674` (vs PD `0.3541`) | `REPRODUCED` |
| **S3 (Ext):** AutoBench 5× `Deepseek-v4-flash` (`b=0.04`) | 0.9398* (0.00%) | 0.9186 (0.9191 / 0.9184) | **0.9199** (0.9179 / 0.9209) | **+0.13 pp** (-0.11 / +0.25) | 0.9127 | `0.8472 -> 0.8203` (vs PD `1.0669`) | `REPRODUCED` |
| **S4:** RB 0→5-shot `PromptVisible` (`b=0.30`) | 0.6621 (43.19%) | 0.8312 (0.8261 / 0.8363) | **0.8312** (0.8272 / 0.8352) | **-0.00 pp** (+0.11 / -0.11) | 0.8316 | `0.1011 -> 0.0351` (**-65.3%**) | `REPRODUCED` |
| **S4 (Ext):** RB 0→5-shot `WrapperHidden` (`b=0.30`) | 0.6605 (43.68%) | 0.8180 (0.7891 / 0.8469) | 0.8175 (0.7901 / 0.8448) | -0.05 pp (+0.11 / -0.21) | 0.8304 | `0.8409 -> 0.8324` (-1.0%) | `REPRODUCED` |
| **S4:** SPROUT `Pure_ID_Control` (`b=0.30`) | 0.8758 (3.63%) | 0.8713 (0.8713 / NaN) | **0.8725** (0.8725 / NaN) | **+0.12 pp** (+0.12 / NaN) | 0.8771 | `0.4937 -> 0.4689` (-5.0%) | `REPRODUCED` |

*\*Note on AutoBench `Static-Lambda`: `budget_ratio = 0.3373` because `calibrate_static_lambda` on prior-mean constant predictors selects a single cheap-frontier arm without exploiting budget headroom; all online pacers operate at `BR ≈ 1.00`.*

### 4.1 Independent Confirmation of Core Scientific Claims
1. **Heterogeneous LODO Cost Shift & ID Starvation Recovery (Suites 1 & 2):** Independently reproduced strong BiCaR gains where cost shift is heterogeneous and identifiable from prompt context — notably `MBPP` (**+1.56 pp** overall, **+3.97 pp** ID starvation recovery, **72.9%** of the oracle-cost gap closed, log-cost MAE cut **-69.9%**) and `Chinese-Eval` (**+0.83 pp** overall, **+2.72 pp** OOD recovery, log-cost MAE cut **-60.6%** via non-ASCII ratio calibration), as well as `RAGBench` (**+0.34 pp**). Also faithfully reproduced the documented negative/boundary domain `GPQA` (**-0.80 pp** overall, `0.00 pp` ID, only `-1.7%` log-cost MAE change on `n_ood=476`), confirming honest scientific scope reporting.
2. **Unannounced Mid-Stream 5× Provider API Price Shocks (Suite 3):** Independently reproduced dramatic label-free recovery on both `SPROUT-o3mini` 5× `openai-gpt-4o-mini` (**+3.72 pp** overall, **+5.45 pp** post-shock, **76.8%** of oracle-cost gap closed) and `RouterBench-0shot` 5× `gpt-3.5-turbo-1106` (**+1.41 pp** overall, **+1.96 pp** post-shock, **76.6%** of oracle-cost gap closed), plus positive corroboration on `AutoBench-2026-10` (**+0.13 pp** on `PD-Base`, **+0.91 pp** on `EMA-Pacer`). Notice that BiCaR's raw log-cost MAE is also lower than `PD-Base` during price shocks because BiCaR actively evades the price-hiked model once detected.
3. **Theorem 1A Uniform-Shift Invariance & Pure-ID Safety (Suite 4):** Independently reproduced near-zero gap on `UniformShift_5shot_PromptVisible` (`PD-Base = 0.8312`, `BiCaR-Hier+PD = 0.8312`, `TrueC-PD = 0.8316`) while collapsing log-cost MAE by `-65.3%`, and zero degradation on `Pure_ID_Control` (`+0.12 pp`, `0.00%` hard-cap fallback).
4. **Drop-In Pacer Universality (Extended 8-Method Check):** Across all heterogeneous-shift winning slices (`RAGBench`, `MBPP`, `Chinese-Eval`, `SPROUT 5×`, `RB 5×`, `AutoBench 5×`), plugging BiCaR into `EMA-Pacer` and `Pathwise-Pacer` reproduced strictly positive gains (`+0.17 pp` to `+3.33 pp`) with exact `0.0` bit-identity against primary CSVs.

---

## 5. Minor Protocol Metadata Observation (Non-Blocking Audit Note)

- `state/experimental_protocol.json` notes `"26,821 aligned queries"` for Suite 4A (`RouterBench 0-shot -> 5-shot` across `ARC-Challenge`, `HellaSwag`, `MMLU`, `Winogrande`), whereas applying `load_routerbench(..., deduplicate=True)` yields exactly **`26,802` aligned deduplicated queries** (19 exact duplicate prompts removed prior to alignment). Both the primary pipeline and this clean-room reproduction operate deterministically on the exact same `26,802` deduplicated pairs (`max_abs_diff = 0.0`). This minor 19-row metadata rounding discrepancy (0.07%) does not affect any experimental result or conclusion.

---

## 6. Final Verifier Sign-Off

All 5 raw datasets (`5/5` SHA-256), all 8 unit/theorem tests (`8/8` pytest), Theorems 1–3 numerical verification, and every single cell across **160 core rows (1,760 cells)** and **400 extended rows (4,400 cells)** spanning all 4 confirmatory suites are independently **`REPRODUCED`** with **`max_abs_diff = 0.0`** (`round_trip` & CSV string identity; `5.684e-14` / `2.274e-13` under default fast C parser). No files outside `validation/repro_run/` and `validation/reproduction_report.md` were modified.
