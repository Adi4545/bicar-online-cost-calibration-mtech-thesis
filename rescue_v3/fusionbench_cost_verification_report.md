# FusionBench Dataset Provenance & `deepseek-r1` Cost-Forensics Report (Rescue v3.0)

**Document ID:** `rescue_v3/fusionbench_cost_verification_report.md`  
**Audit Date:** 2026-11-26  
**Audited Dataset:** `data/raw/fusionbench_data_all.parquet` (`100,576` rows, `16` LLMs × `6,286` queries across `8` domains, SHA-256 verified)  
**Sensitivity Artifacts:** `rescue_v3/suite3b_ols_sensitivity.csv`, `rescue_v3/v3_diagnostics_summary.json` (`module_b_fusionbench_ols`).

---

## 1. Mystery Solved to IEEE-754 Machine Precision (`8.67e-19` USD)

The independent review flagged a striking anomaly in FusionBench: for `deepseek-r1`, the realized `cost` column averaged **`0.302x`** of the product `prompt_tokens * input_price/1e6 + completion_tokens * output_price/1e6`, whereas the other 15 LLMs matched `1.000x`.

Forensic verification of `data/raw/fusionbench_data_all.parquet` and the upstream FusionBench source (`ulab-ai/FusionBench@3ccab4823df6`, `ulab-uiuc/FusionFactory/query_level/data_processing.py:28–31`, Feng et al., `arXiv:2507.10540` Table 8) solved the discrepancy to floating-point machine epsilon:

1. **Exact Tariff Identity:** Across **all `6,286` queries** of `deepseek-r1` in `fusionbench_data_all.parquet`, the recorded `cost` column satisfies:
   $$\text{cost}_i \equiv \frac{0.55 \times \text{prompt\_tokens}_i + 2.19 \times \text{completion\_tokens}_i}{10^6}$$
   with **maximum absolute error `8.6736e-19` USD (`8.67e-13` micro-USD)** across all `6,286` rows!
2. **Exact Provenance of Stale Columns:** The official DeepSeek-R1 API tariff in early 2025 was **`$0.55` / 1M input tokens** and **`$2.19` / 1M output tokens**, whereas Together AI hosted DeepSeek-R1 at **`$3.00` / 1M input** and **`$7.00` / 1M output**. Upstream FusionBench authors recalculated the `cost` column using official DeepSeek-R1 `$0.55 / $2.19` rates (`Table 8` of `arXiv:2507.10540`) without overwriting the stale `input_price = 3.0, output_price = 7.0` metadata columns.
3. **Why the Ratio Clustered Near `0.302x`:** Since `$2.19 / $7.00 = 0.3129` and `$0.55 / $3.00 = 0.1833`, any query dominated by reasoning completion tokens has ratio $\frac{0.55 t_{\text{in}} + 2.19 t_{\text{out}}}{3.0 t_{\text{in}} + 7.0 t_{\text{out}}} \in [0.2358, 0.3126]$ with exact median **`0.3022`** (quantiles `[0.2358, 0.2928, 0.3022, 0.3068, 0.3126]`).
4. **All Other 15 FusionBench Models:** All other `15` models match their `input_price` / `output_price` columns cleanly (zero stale-tariff discrepancies).

---

## 2. Impact Audit on Suite 3A and Suite 3B (Zero Data Leakage Confirmed)

1. **Suite 3A (`rescue_suite3_fusionbench_lodo.csv`, `6,720` rows):** **100% UNAFFECTED.** Suite 3A predicts and bills solely against the ground-truth `cost` column (`$0.55/$2.19` exact) and never uses the stale `input_price`/`output_price` columns.
2. **Suite 3B (`rescue_suite3_fusionbench_shocks.csv`, `1,620` rows):**
   - **Zero train/test leakage** in `run_rescue_experiments.py` (train-only $\alpha_m$ normalization was fitted strictly on the training split).
   - For the **two uniform shocks** (`uniform_3x`, `uniform_5x`), scalar $\alpha_m$ cancellation made `deepseek-r1`'s shocked bill exact (`3x` and `5x` of `$0.55/$2.19`).
   - Only **`deepseek-r1|asym_out_3x`** (1 of 12 regimes) was subtly distorted: scaling stale `($3, $7)` with `3x` output and multiplying by scalar $\alpha_m$ shifted the effective input-vs-output weight slightly relative to true `($0.55, $2.19)` with `3x` output.
   - The other **3 target models (`9/12` regimes)** had zero tariff metadata discrepancy.

---

## 3. Train-Only 2-Parameter OLS Sensitivity Verification (`Module B`)

To eliminate even that 1-of-12 distortion cleanly without modifying frozen Suite 3B CSVs or touching test data, `Module B` (`run_v3_diagnostics_and_stats.py`) fitted a **strictly train-only 2-parameter OLS** regression $\text{cost}_i = \hat{p}_{\text{in}} (t_{\text{in},i}/10^6) + \hat{p}_{\text{out}} (t_{\text{out},i}/10^6)$ per split (`101, 202, 303`) and re-ran all `1,620` Suite 3B shock streams (`rescue_v3/suite3b_ols_sensitivity.csv`).

- **Exact Tariff Recovery (Train-Only):** On all three splits (`101`, `202`, `303`), train-only OLS recovered **`p_in_hat = 0.550000`**, **`p_out_hat = 2.190000`** to machine precision!
- **Effect on `deepseek-r1|asym_out_3x` (Delta vs `PD-Base`):**
  - `EWMA-PM`: `+0.060 pp` (orig) $\rightarrow$ **`+0.610 pp`** (OLS-corrected)
  - `BiCaR-Shared`: `+0.530 pp` (orig) $\rightarrow$ **`+0.790 pp`** (OLS-corrected)
  - `BiCaR-Hier-Clip`: `-0.100 pp` (orig) $\rightarrow$ **`+0.360 pp`** (OLS-corrected)
  - `TrueC-PD`: `+1.090 pp` (orig) $\rightarrow$ **`+1.359 pp`** (OLS-corrected)
- **Effect on All 12 Regimes / 4 Models (`BiCaR-Hier-Clip` vs `EWMA-PM`):**

| Evaluation Scope | `EWMA-PM` vs `PD-Base` | `BiCaR-Hier-Clip` vs `PD-Base` | `BiCaR-Hier-Clip` $-$ `EWMA-PM` | Wins (`Hier-Clip > EWMA`) | Conclusion Stability |
|---|---:|---:|---:|:---:|---|
| **Frozen Suite 3B (All `n=4` models / `12` cells)** | `+0.237 pp` | `+0.202 pp` | **`-0.034 pp`** | `1/4` (`5/12`) | `EWMA-PM` leads |
| **Frozen Suite 3B (Excl. `deepseek-r1`, `n=3` / `9` cells)** | `+0.301 pp` | `+0.271 pp` | **`-0.070 pp`** | **`0/3`** (`3/9`) | `EWMA-PM` leads every non-dsr1 model |
| **Train-Only OLS Sensitivity (All `n=4` / `12` cells)** | **`+0.282 pp`** (`9/12`, `p=0.0425`) | `+0.241 pp` (`8/12`, `p=0.0322`) | **`-0.042 pp`** | `1/4` (`5/12`) | **`EWMA-PM` widens lead (`-0.034` $\rightarrow$ `-0.042 pp`)!** |

**Forensic Verdict:** The `deepseek-r1` upstream stale-tariff column was completely benign with respect to our scientific conclusions—in fact, correcting it via leak-free train-only OLS makes `EWMA-PM`'s superiority over `BiCaR-Hier-Clip` *even clearer* (`-0.042 pp` vs `-0.034 pp`).
