# End-to-End Reproduction Instructions — M.Tech Dissertation

**Project:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Frozen Protocol Baseline:** `state/experimental_protocol.json`, `rescue/prospective_protocol.json`, and `experiments/configurations/frozen_config.yaml`  
**External API Cost:** **`$0.00` (Zero Paid API Keys Required)** — all prompts, realized model quality scores, and exact dollar billing costs are replayed deterministically from **8 SHA-256-verified public benchmark files** (`SPROUT-o3mini`, `RouterBench` 0-shot/5-shot, `FusionBench`, `AutoBench-2026-10`).

---

## 1. Hardware, Software & Determinism Requirements

All experiments, Holm-Bonferroni statistical tests, tables (`table1`–`table13`), and 300-DPI figures (`fig1`–`fig15` / `fig13_ewma_bleed_and_budget_safety.png`) execute entirely on a standard laptop CPU with **no GPU requirement**:

- **Reference Verified Hardware:** Apple M1 (8-core CPU, 8 GB RAM); Peak RSS `669.3 MB`.
- **Reference Python Runtime:** Python `3.11.5` (`numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `pyarrow`, `pytest`, `pyyaml`, `pypdf`).
- **Mandatory Single-Thread Determinism Environment Variables:**
  ```bash
  export VECLIB_MAXIMUM_THREADS=1
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  ```

---

## 2. Step-by-Step Verification & Reproduction Commands

### Step 1: Verify All 8 Cryptographic Dataset Checksums (`download_verify.py`)
```bash
python3 data/acquisition/download_verify.py --verify-only
```
Expected: `8/8` raw artifacts PASS SHA-256 verification (`SPROUT-o3mini`, `RouterBench 0-shot/5-shot`, `FusionBench`, `AutoBench` answers/decisions/questions/matrix).

### Step 2: Run All 13 Unit, Theorem & Bounded-Gram Tests (`pytest`)
```bash
VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. python3 -m pytest -v tests/
```
Expected: **`13 passed`** (including exact 40,000-MC checks of Observation 1, Theorem 1, Proposition 2, Proposition 4, `BiCaR-Hier-Clip` norm closure, and zero-leakage invariants).

### Step 3: Reproduce Retrospective Suites 1–4 & Clean-Room Parity (`validation/repro_run/`)
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 experiments/scripts/run_main_experiments.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 experiments/scripts/run_ablations_robustness.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 experiments/scripts/generate_tables_figures.py
```

### Step 4: Reproduce All 5 Rescue Suites (`24,025` Rows) & Holm-Repaired Analyzer
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue/run_rescue_experiments.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue/analyze_rescue_results.py
```
- Verified clean-room subset parity (`rescue/repro_run/`): `6,945` rows across all 4 benchmarks match with **`max|diff| = 0.000e+00`** (`0` NaNs).
- Verify long-horizon `T=5,000–6,000` full-rank `UnbRLS` SPD collapse:
  ```bash
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue/test_rls_failure_regime.py
  ```

### Step 5: Reproduce Diagnostics, Multi-Level Holm Stats, Common-Support MAE, Joseph/Chol RLS & Val-Split Sensitivity
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue_v3/run_v3_diagnostics_and_stats.py --out-dir rescue_v3/repro_v3
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rescue/run_omega_inf_diagnostics.py
```
Generates and verifies:
- `table11_master_holm_multilevel.{md,tex}` (multi-level active Holm-Bonferroni ledger)
- `table12_budget_overrun_tails.{md,tex}` (full budget overrun quantile distributions)
- `table11_common_support_and_tradeoffs.{md,tex}` (`Table 13`: unconfounded common-support MAE + unweighted 9-metric comparison)
- `suite3b_ols_sensitivity.csv` (train-only 2-param OLS `deepseek-r1` `$0.55/$2.19` sensitivity)
- `suite4a_val_split_sensitivity.csv` (leak-free 50/15/35 `AutoBench` validation-split sensitivity)
- `fig13_root_cause_gauss_seidel_ewma.png`, `fig14_regime_map_and_budget_tails.png`, & `fig13_ewma_bleed_and_budget_safety.png` (`Fig. 15`)
- `v3_diagnostics_summary.json` & `rescue/omega_inf_diagnostics/diagnostics_summary.json`

### Step 6: Rebuild Print-Clean PDFs & Run Master Deliverable Integrity Audit
```bash
python3 learning_guide/build_interactive_lab.py
python3 learning_guide/build_pdfs.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 validation/verify_all_deliverables.py
```
Expected: ALL master verification gates PASS (`8/8` SHA-256, `13/13` pytest, `58/58` TeX/Bib bijection, zero retracted stream p-values, `0` raw LaTeX leaks in PDFs, valid HTML JS & Colab AST, preserved institutional placeholders, untouched prior workspace).
