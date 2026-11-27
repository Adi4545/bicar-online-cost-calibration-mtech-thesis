# PROJECT OMEGA INFINITY — Preregistered Fresh Experimental Verification Report (`X4`, `X5`, `E08/E09`)

**Director:** Agent `A070` (Department G Experimental Verification & Report Director), synthesizing verified audits from Agents `A061`–`A069`  
**Preregistration Lock:** [prereg.yaml](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml) (`prereg_lock_commit`: `bd63f6995431b1d5c32f9a794abc96229938f08e`, branch `omega-infinity-final`, date `2026-11-27`)  
**Official Thesis Title (Unchanged):** *"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"*

> **CRITICAL COUNTERFACTUAL & EPISTEMIC DISCLOSURE:**  
> All price-shift and cost-perturbation regimes reported in this document (`ID_TariffShift`, `LODO_TariffShift`, `uniform_kappa_{0.5,2.0,4.0}`, `hetero_arm_sigma_{0.25,0.5,1.0}`, `iid_noise_sigma_{0.25,0.5,1.0}`, `active_hike_5x`, and `unselected_cut_015x`) are **explicitly counterfactual price-revision simulations applied to fixed authentic benchmark prompts, quality outcomes, and token counts**. While [prereg.yaml](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml#L52) and [run_e05_absorption_mechanism.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e05_absorption_mechanism.py#L72) include counterfactual labels, the serialized summary JSONs ([e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), [e05_mechanism_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json), [e04b_e05b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json)) omit `"counterfactual"` metadata keys—a reporting defect explicitly corrected and flagged in this report.

---

## Executive Summary & Pre-Registered Gate Verdicts

1. **Data Hygiene (`A061`, Verified On-Disk SHA-256):** Two zero-overlap fresh corpora totaling `10,048` post-filter rows across `15` domains (`>= 250` rows/domain) pass exact `shasum -a 256` verification on disk and record `0` overlap (`raw_hash=0`, `core_stem100=0`, `shingle10=0`) against all 12 prior local parquets and across families.
2. **Causal Firewall (`A062`, Verified):** Split seeds `[404, 505, 606]` (never `202`), TF-IDF (`800` features, 1–2 ngrams), `TruncatedSVD` (`<= 16` components), `StandardScaler`, all quality/cost predictors, and train-only shock arm selection (`F-P0-03` fix) are fit strictly on `train` splits with zero online `Q_true` leakage.
3. **`P1` Decision Rule Verdict (`A064`, Verified):** **`REGIME_LIMITED_OR_NULL`** (`p1_passes: false`). Under LODO asymmetric tariff shift (`EWMA-PM` vs `None` with `ValTuned` $\eta$), the two fresh families diverge sharply (`LLMRouterBench-Untouched20 = +6.2086 pp` driven by `kandk = +32.8725 pp`; `xRouteBench-Generic = -1.1378 pp` with `squad = -4.8217 pp`; overall `11`-cluster mean `+2.8693 pp`, median `-0.1443 pp`, `4/11` wins, Wilcoxon `p = 0.5771`, TOST `p = 0.7865`).
4. **`C01` vs `C02` Gate Verdict (`A064`–`A066`, Verified):** Under the strict conjunctive criteria in [prereg.yaml](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml#L76-L78), **`C01_Measurement_Boundary_Theory` FAILS full confirmation** because (i) ID stationary TOST equivalence fails (`mean = +0.1639 pp`, `95% CI [-0.0309, 0.3588]`, `TOST p = 0.3060`, `equivalent_at_005 = false`; `T=1000` `E04b` `TOST p = 0.4070`), (ii) the `Q > eta > cal` causal lever hierarchy fails in LODO (`ValTuned` $\eta$ vs `PD-Base(0.02)` is `-0.8074 pp`; `ExtraTrees` vs `BestSimpleQ` is `+0.8421 pp`, Wilcoxon `p = 0.6377`), and (iii) `RepairedGuard_TrainP99` fails to reduce `>1.05x` breaches (`0.1111` vs `0.1111`) while worsening `max_trace_br` (`1.1698` vs `1.0561`). **Therefore, the thesis pivots cleanly to `C02_Verified_Null_and_Negative_Result_Compendium` as the primary empirical verdict**, enriched by the verified mechanistic invariants from `C01` (`f_sw == 0 => max_abs_dq = 0.0 <= 1e-12` across `76` cases; `mean_br` exact $\kappa$-invariance for `TariffInformed` and `TrueC`; and oracle `TrueC` vs `TariffInformed` headroom of `+3.1931 pp`, Wilcoxon `p = 0.0210`).

---

## 1. Fresh Data Hygiene & Pipeline Firewall (`A061`, `A062`)

### `FINDING ID`: `EXP-DATA-01` — Fresh Corpus Integrity, Zero-Overlap, and Firewall Compliance
- **CLAIM:** Both preregistered fresh corpora exist on disk with exact SHA-256 digests, MIT licenses, `>= 250` rows per domain, and zero overlap against prior corpora, and are processed under a strict train-only feature/predictor/shock firewall.
- **EVIDENCE:**
  - Verified against [fresh_exposure_audit.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/data/fresh_exposure_audit.json#L1-L101), [prereg.yaml](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml#L11-L34), [fresh_exp_common.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/fresh_exp_common.py#L76-L150), and direct `shasum -a 256` execution:
    - **`xRouteBench-Generic`**: repo `ulab-ai/xRouteBench`, rev `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`, license `MIT`, `2,224,931` bytes, `sha256 = 03a19331efcfd770a5fc71bef4a9c377e96a7f33cc79d12d426c46c450456374` (on-disk match confirmed). `n_rows_pre_filter = 8,216`, `n_dropped_overlap_or_microdomain = 3,893`, `n_rows = 4,323` (`train = 2,712`, `test = 1,611`), `n_models = 18`, `9` domains (`arc_challenge=293` to `openbook_qa=852`), `q_mean = 0.6736`, `cost_model_mean_ratio_max_min = 27.99`, `hash_ov = 0`, `core_stem100_ov = 0`, `shingle10_ov = 0`.
    - **`LLMRouterBench-Untouched20`**: repo `GL3MON/llmrouterbench-modernbert-embeddings`, rev `634ce7927a1f5d060644ba90f74f16c5caf3510f`, license `MIT`, `3,094,084` bytes, `sha256 = a505b00d762d2c270b3f3d0c70e3f27d08b398c95a1c7ce5925d359b5b2711d9` (on-disk match confirmed). `n_rows_pre_filter = 6,190`, `n_dropped_overlap_or_microdomain = 465`, `n_rows = 5,725`, `n_models = 11`, `6` domains (`emorynlp=696` to `meld=1,231`), `q_mean = 0.4911`, `cost_model_mean_ratio_max_min = 33.81`, `hash_ov = 0`, `core_stem100_ov = 0`, `shingle10_ov = 0`.
  - Feature/predictor firewall (`A062`): `StratifiedShuffleSplit` (ID: 70/30 then 28.57% `val`; LODO: 75/25), seeds `[404, 505, 606]`, `TfidfVectorizer(max_features=800, ngram_range=(1, 2), sublinear_tf=True, min_df=2)`, `TruncatedSVD(n_components<=16, random_state=42)`, `StandardScaler`, all predictors, and `select_train_only_shock` (`up_arms_count=2` at `4.0x`, `down_arms_count=2` at `0.25x`) are fit strictly on `train`.
- **VERIFICATION STATUS:** `VERIFIED` (minor audit note from `A061`: `splits` key is omitted for `LLMRouterBench-Untouched20` in `fresh_exposure_audit.json`, and external HF git revision metadata was not resolved over the network).
- **SCIENTIFIC IMPLICATION:** Confirmatory results are free of `seed=202` contamination, benchmark overlap, and online `Q_true` / test-set shock-arm leakage.
- **NEXT ACTION:** Preserve both locked parquets and SHA-256 digests unchanged in thesis reproducibility artifacts.

---

## 2. Confirmatory Experiment `X4`: Endpoints `EP1`–`EP4`, `P1` Rule, and `C01` vs `C02` (`A063`, `A064`, `A066`, `A067`)

All `X4` results come from [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json) (`n_curve_rows = 3000`; `elapsed_s = 0.0` because summary JSON was regenerated via `--summarize-only` in [run_e04_fresh_confirmation.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e04_fresh_confirmation.py#L553-L557)), [table1_fresh_lever_hierarchy.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table1_fresh_lever_hierarchy.csv), [table2_safety_and_switches.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table2_safety_and_switches.csv), and [e04b_e05b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json).

### 2.1 `EP1` & `EP2` Results (`Counterfactual Tariff-Shift` vs `Stationary`)

| Endpoint / Contrast | Regime | Clusters (Fam.) | Mean (`pp`) | Median (`pp`) | 95% CI (`pp`) | Wins | Wilcoxon `p` | TOST `p` (`±0.30`) | `LLMRouterBench` (`pp`) | `xRouteBench` (`pp`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `ep1_ewma_vs_none_lodo_shift` | LODO+Shift *(CF)* | 11 (2) | +2.8693 | -0.1443 | [-1.1775, 9.4135] | 4/11 | 0.5771 | 0.7865 | +6.2086 | -1.1378 |
| `ep1_bicar_shared_vs_none_lodo_shift` | LODO+Shift *(CF)* | 12 (2) | +0.2807 | +0.1906 | [-0.9699, 1.2629] | 8/12 | 0.1095 | 0.4871 | +1.2484 | -0.6869 |
| `ep1_ewma_vs_none_id_shift` | ID+Shift *(CF)* | 2 (2) | +0.6844 | +0.6844 | [0.3826, 0.9861] | 2/2 | 0.5000 | 0.7882 | +0.9861 | +0.3826 |
| `ep1_ewma_vs_none_id_stationary` | ID+Stationary | 2 (2) | +0.1639 | +0.1639 | [-0.0309, 0.3588] | 1/2 | 1.0000 | 0.3060 | +0.3588 | -0.0309 |
| `ep1_ewma_vs_none_all_shift` | All+Shift *(CF)* | 13 (2) | +2.5332 | -0.0322 | [-0.9262, 8.0908] | 6/13 | 0.9460 | 0.7950 | +5.4626 | -0.8844 |
| `ep2_shift_minus_stationary_id` (`EWMA-PM`) | ID DiD *(CF)* | 2 (2) | +0.5205 | — | — | — | — | — | +0.6274 | +0.4136 |
| `ep2_shift_minus_stationary_id` (`BiCaR-Shared`) | ID DiD *(CF)* | 2 (2) | +0.5578 | — | — | — | — | — | +1.0457 | +0.0699 |

*(Note: `*(CF)*` denotes counterfactual price-revision simulation on fixed authentic prompts and outcomes. `ep1_ewma_vs_none_lodo_shift` and `ep1_ewma_vs_none_all_shift` have 11 and 13 clusters respectively instead of 12 and 14 because `xRouteBench-Generic|gsm8k` lacked common-spend interval support; in `ep1_bicar_shared_vs_none_lodo_shift`, `gsm8k = 0.0 pp`. In `ep1_ewma_vs_none_lodo_shift`, `LLMRouterBench` is dominated by `kandk = +32.8725 pp` and `bbh = +6.5323 pp`, whereas `korbench = -1.4242`, `medqa = -0.6291`, `meld = -0.1443`, and `xRouteBench|squad = -4.8217 pp`.)*

### 2.2 `EP3` Causal Lever Hierarchy & Baseline Parity

All 8 rows of [table1_fresh_lever_hierarchy.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table1_fresh_lever_hierarchy.csv) match [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L192-L467) verbatim:

| Contrast | Clusters | Mean (`pp`) | Median (`pp`) | 95% CI (`pp`) | Wins | Wilcoxon `p` | TOST `p` (`±0.30`) | Tier |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `ExtraTrees vs BestSimpleQ (LODO+Shift)` *(CF)* | 11 | +0.8421 | +0.0749 | [-2.0714, 3.3798] | 6/11 | 0.6377 | 0.6424 | Tier 1 |
| `ValTuned eta vs PD-Base 0.02 (LODO+Shift)` *(CF)* | 12 | -0.8074 | +0.0012 | [-2.3474, 0.1949] | 6/12 | 0.4769 | 0.7484 | Tier 1 |
| `EWMA-PM vs None (LODO+Shift)` *(CF)* | 11 | +2.8693 | -0.1443 | [-1.1775, 9.4135] | 4/11 | 0.5771 | 0.7865 | Tier 1 |
| `TariffInformed vs EWMA-PM (LODO+Shift)` *(CF)* | 12 | -0.5251 | +0.0363 | [-2.4362, 1.1527] | 7/12 | 0.9697 | 0.5904 | Tier 2 vs 1 |
| `TrueC [ORACLE] vs TariffInformed (LODO+Shift)` *(CF)* | 12 | +3.1931 | +0.2271 | [0.2921, 7.2301] | 8/12 | **0.0210** | 0.9371 | Tier 3 vs 2 |
| `Q x EWMA 4-way Interaction (LODO+Shift)` *(CF)* | 10 | +0.0414 | -0.3170 | [-2.7062, 2.7418] | 4/10 | 0.9219 | 0.4326 | Tier 1 |
| `ExtraTrees vs Random2ModelMix (ID+Stationary)` | 2 | +6.2688 | +6.2688 | [5.4564, 7.0812] | 2/2 | 0.5000 | 0.9569 | Tier 1 |
| `ExtraTrees vs StaticLambda (ID+Shift)` *(CF)* | 2 | -1.0751 | -1.0751 | [-1.7387, -0.4115] | 0/2 | 0.5000 | 0.7746 | Tier 1 |

**Controller Tuning & Parity Defects (`A063`):**
- `tune_eta_on_val` searches the preregistered 6-point grid `[0.001, 0.002, 0.005, 0.01, 0.02, 0.05]` strictly on `id_val`, but hardcodes `calibrator_mode="identity"` (frozen `ValTunedFixed` $\eta$ is not retuned for `EWMA-PM`, `BiCaR-Shared`, or `TariffInformed`).
- In `LODO_TariffShift`, only `ExtraTrees` and `best_simple` are tuned/evaluated; the remaining 5 predictors (`GlobalMean`, `DomainMean`, `kNN`, `Ridge`, `HistGBR`) plus `Random2ModelMix` (`ID_Stationary` only) and `StaticLambda_Safe` (`ID_TariffShift` only) are omitted from LODO reporting.

### 2.3 `EP4` Safety, `E06` Frozen-State Switches, and `Diag 3` MAE (`A066`)

All 6 rows of [table2_safety_and_switches.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table2_safety_and_switches.csv) match [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L468-L547) verbatim:

| Policy (All Shifted Regimes *(CF)*) | `n_curves` | `mean_br` | `>1.05x` Rate | `max_trace_br` | `fallback` | `total_sw` | `score_sw` | `elig_sw` | `fb_sw` | `all_arms_log_mae` | `pd_arms_log_mae` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ExtraTrees\|PD_Base002\|None` | 210 | 0.6832 | 0.0619 | 2.7611 | 0.0248 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7998 | 1.2081 |
| `ExtraTrees\|ValTuned\|None` | 210 | 0.6944 | 0.1286 | 1.8981 | 0.0537 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7998 | 1.1807 |
| `ExtraTrees\|ValTuned\|EWMA-PM` | 210 | 0.6646 | 0.0429 | 1.2171 | 0.0243 | 0.1753 | 0.1547 | 0.0027 | 0.0179 | 0.6303 | 0.3923 |
| `ExtraTrees\|ValTuned\|BiCaR-Shared` | 210 | 0.6937 | 0.0905 | 2.7631 | 0.0324 | 0.1075 | 0.1052 | 0.0022 | 0.0001 | 1.0139 | 0.6018 |
| `ExtraTrees\|ValTuned\|TariffInformed` | 210 | 0.6741 | 0.1000 | 1.3759 | 0.0505 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4937 | 0.5538 |
| `OfflineLP_TrueCQ_Exact [ORACLE]` | 30 | 0.2316 | 0.0 | 0.7436 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 2.4 `P1` Rule, `C01` vs `C02` Gate, `E06`, `Diag 3`, `F-P0-07`, and `E04b` (`T=1000`)

### `FINDING ID`: `EXP-X4-01` — `P1` Null Verdict and `C01` vs `C02` Gate Evaluation
- **CLAIM:** The preregistered `P1` receipt-calibrator positive criterion fails (`verdict = "REGIME_LIMITED_OR_NULL"`), and `C01` fails its strict conjunctive confirmation gate in [prereg.yaml](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml#L72-L78), triggering `C02_Verified_Null_and_Negative_Result_Compendium` as the primary empirical verdict.
- **EVIDENCE:**
  - `p1_decision` ([e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L570-L576)): `both_families_ge_025_pp_under_lodo_shift = false` (`LLMRouterBench = +6.2086 pp`, `xRouteBench = -1.1378 pp`), `shift_minus_stationary_positive = true` (`+0.5205 pp` on ID), `safety_and_fallback_ok = true` (`0.0429 <= 0.1286`, `0.0243 <= 0.0537`), `p1_passes = false`, `verdict = "REGIME_LIMITED_OR_NULL"`.
  - `C01` gate checklist: (1) Stationary TOST equivalence (`±0.30 pp`, `p < 0.05`) **FAILS** (`tost_p = 0.3060` at `T=300`; `0.4070` at `T=1000`); (2) `f_sw == 0 => |dQ| <= 1e-12` **PASSES** (`e06_zero_switch_count = 76`, `e06_zero_switch_max_abs_dq = 0.0`); (3) Causal lever hierarchy `Q > eta > cal` **FAILS** in LODO (`ValTuned` vs `PD-Base = -0.8074 pp`; `ExtraTrees` vs `BestSimpleQ = +0.8421 pp`, `p = 0.6377`; `EWMA-PM` vs `None = +2.8693 pp` mean / `-0.1443 pp` median, `p = 0.5771`); (4) `ExtraTrees` does not collapse below `Random2ModelMix` on ID (`+6.2688 pp`), though `ExtraTrees` vs `StaticLambda` on ID+Shift is `-1.0751 pp`.
- **VERIFICATION STATUS:** `VERIFIED`
- **SCIENTIFIC IMPLICATION:** On unseen zero-overlap corpora with fresh seeds `[404, 505, 606]`, online receipt calibration (`EWMA-PM`, `BiCaR-Shared`) does not deliver reliable cross-family LODO gains, validating `C02`'s negative/null synthesis while preserving `C01`'s verified polytope zero-switch invariant and oracle output-token gap.
- **NEXT ACTION:** Frame the final thesis contribution around `C02` supported by the verified `C01` mechanistic invariants (`E06` zero-switch boundary and `TrueC` vs `TariffInformed` residual floor).

### `FINDING ID`: `EXP-X4-02` — `E06` Zero-Switch Polytope, `Diag 3` MAE Separation, `F-P0-07`, and `E04b` (`T=1000`)
- **CLAIM:** Frozen-state zero-switch trajectories produce exact zero quality drift (`max_abs_dq = 0.0`), `pd_arms` vs `all_arms` `LogMAE` diverge structurally (`Diag 3`), retuning $\eta$ only partially mitigates `Platt`/`Isotonic` Q-calibration harm (`F-P0-07`), and `T=1000` (`E04b`) preserves the stationary null and positive ID-shift contrast.
- **EVIDENCE:**
  - `E06` ([e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L548-L549)): `e06_zero_switch_count = 76`, `e06_zero_switch_max_abs_dq = 0.0 <= 1e-12`. Switch decomposition (`table2`): `EWMA-PM` switches `17.53%` (`15.47%` score, `0.27%` eligibility, `1.79%` fallback); `BiCaR-Shared` switches `10.75%` (`10.52%` score, `0.22%` eligibility, `0.01%` fallback); `TariffInformed` reports `0.0%` because `calibrator_mode="identity"` compares its tariff cost against itself rather than `C_hat`. Secondary `prereg.yaml` L68 boundary-proximity rank correlations (`rho`) and margin-binned `delta_Q` were not aggregated into `e04_fresh_summary.json`.
  - `Diag 3` (`table2`): `all_arms_log_mae` ranks `TariffInformed (0.4937) < EWMA-PM (0.6303) < None (0.7998) < BiCaR-Shared (1.0139)`, whereas `pd_arms_log_mae` ranks `EWMA-PM (0.3923) < TariffInformed (0.5538) < BiCaR-Shared (0.6018) < ValTuned|None (1.1807) < PD_Base002|None (1.2081)`, proving on-policy sampling bias in `pd_arms` MAE.
  - `F-P0-07` ([e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L550-L569), [e04_fp07_sensitivity.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fp07_sensitivity.csv)): `Platt|FrozenEta005 = -0.6636 pp` vs `Platt|RetunedEta = -0.5066 pp` (`+0.1570 pp` recovery); `Isotonic|FrozenEta005 = -1.4271 pp` vs `Isotonic|RetunedEta = -0.8621 pp` (`+0.5650 pp` recovery). Retuning $\eta$ helps but both Q-calibrators remain net negative vs `Uncal`.
  - `E04b` (`T=1000`, [e04b_e05b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json#L3-L138)): `id_stat_ewma_vs_none` (`n=2`) `= -0.2306 pp` (`tost_p = 0.4070`, `equivalent_at_005 = false`); `id_shift_ewma_vs_none` (`n=2`) `= +0.7655 pp` (`LLMRouterBench +0.9127 pp`, `xRouteBench +0.6183 pp`, `tost_p = 0.9025`). On the 3 large `LLMRouterBench-Untouched20` LODO domains (`meld, korbench, bbh`, `n_families = 1`—`xRouteBench` omitted): `lodo_shift_ewma_vs_none = +3.0381 pp` (`CI95 [0.1821, 6.2405]`, `3/3` wins, `Wilcoxon p = 0.25`), `lodo_shift_tariff_vs_ewma = +1.8877 pp` (`CI95 [0.0, 4.2177]`, `2/3` wins), `lodo_shift_val_vs_pdbase = -0.1735 pp`, `lodo_shift_hsqrt_vs_val = +0.6129 pp` (`CI95 [-0.2333, 1.5105]`, `2/3` wins).
- **VERIFICATION STATUS:** `VERIFIED` (with disclosed omissions: `E06` correlation/binning aggregates absent in summary JSON; `E04b` LODO restricted to `n=3` domains in `LLMRouterBench` only).
- **SCIENTIFIC IMPLICATION:** `all_arms_log_mae` and `pd_arms_log_mae` cannot be used interchangeably; post-hoc `Q` calibration (`Platt`/`Isotonic`) hurts on fresh data even with $\eta$ retuning.
- **NEXT ACTION:** Report `all_arms` and `pd_arms` metrics side-by-side and discard post-hoc `Q` calibration.

---

## 3. Mechanism Experiment `X5`: Cost-Absorption Split & Tail Safety (`A065`, `A067`)

All `X5` scenarios are **counterfactual cost-perturbation simulations on fixed authentic prompts and outcomes** ([e05_mechanism_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json), `elapsed_s = 220.13`; 5-knot matched-spend `E05b` in [e04b_e05b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json#L139-L194), `elapsed_s = 307.95` combined with `E04b`; tail safety in [e05_tail_safety.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_tail_safety.csv)).

### 3.1 `E05` (`ExtraTrees`, unmatched `dq_pp` vs `None_Tuned` & `mean_br`) & `E05b` (5-Knot Matched Spend `dq_pp`)

| Scenario *(Counterfactual)* | `E05` `EWMA-PM` `dq_pp` (`mean_br`) | `E05` `BiCaR` `dq_pp` (`mean_br`) | `E05` `Tariff` `dq_pp` (`mean_br`) | `E05` `TrueC` `dq_pp` (`mean_br`) | `E05b` Matched `EWMA-PM` | `E05b` Matched `BiCaR` | `E05b` Matched `Tariff` | `E05b` Matched `TrueC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_kappa_0.5` | -0.1111 (0.9188) | -0.0833 (0.9164) | -0.0833 (0.9243) | +1.0556 (0.9119) | -0.4441 | -0.0342 | -0.6637 | +1.1868 |
| `uniform_kappa_2.0` | +0.0833 (0.9291) | +0.4722 (0.9294) | +0.3074 (0.9243) | +1.4463 (0.9119) | +0.3124 | +0.1175 | +0.3659 | +2.2260 |
| `uniform_kappa_4.0` | +0.2299 (0.9323) | +0.6963 (0.9363) | +0.7241 (0.9243) | +1.8630 (0.9119) | +1.0380 | +0.5960 | +1.0209 | +2.8086 |
| `hetero_arm_sigma_0.25` | +0.1825 (0.8976) | +0.1389 (0.8996) | +0.2659 (0.8977) | +1.2024 (0.8767) | +0.6173 | +0.2518 | +0.7688 | +2.6728 |
| `hetero_arm_sigma_0.5` | +0.3889 (0.8685) | -0.2759 (0.8837) | +0.7519 (0.8677) | +1.5852 (0.8536) | -0.2527 | -0.3948 | -0.0978 | +1.1886 |
| `hetero_arm_sigma_1.0` | +0.4722 (0.7162) | -0.1944 (0.7431) | +0.4444 (0.7102) | +0.5833 (0.6978) | +0.9741 | -0.1959 | +1.1229 | +1.4342 |
| `iid_noise_sigma_0.25` | -0.7161 (0.9241) | +0.0278 (0.9195) | -0.0852 (0.9240) | +0.9167 (0.8966) | — | — | — | — |
| `iid_noise_sigma_0.5` | +0.1111 (0.8843) | -0.0556 (0.8904) | -0.0833 (0.8888) | +1.1389 (0.8674) | -0.4058 | +0.0113 | +0.0566 | +2.3110 |
| `iid_noise_sigma_1.0` | -0.1093 (0.8053) | -0.0278 (0.8033) | -0.0537 (0.7885) | +0.6288 (0.7251) | — | — | — | — |
| `active_hike_5x` | -0.1111 (0.9372) | +0.1370 (0.9320) | -0.0278 (0.9385) | +1.1111 (0.9143) | +0.1275 | +0.2076 | +0.0982 | +2.2109 |
| `unselected_cut_015x` | +0.6746 (0.8260) | +0.0278 (0.8378) | +0.7222 (0.8262) | +0.8889 (0.8110) | +1.2123 | -0.4583 | +1.3768 | +1.6409 |

### `FINDING ID`: `EXP-X5-01` — Uniform $\kappa$ Invariance, Hetero $\sigma$ vs i.i.d. Noise, and `U50` Passive Cut (`A065`)
- **CLAIM:** Under uniform scaling $\kappa \in \{0.5, 2.0, 4.0\}$, `TariffInformed` and `TrueC [ORACLE]` exhibit exact `mean_br` invariance, zero-mean i.i.d. noise remains unrecoverable by Tier-1/Tier-2 calibrators, and `TariffInformed` achieves the top gain on `unselected_cut_015x` (`U50`), though `EWMA-PM` captures most of that gain (`+0.6746` vs `+0.7222 pp` in `E05`; `+1.2123` vs `+1.3768 pp` in `E05b`) while `BiCaR-Shared` fails (`+0.0278 pp` / `-0.4583 pp`).
- **EVIDENCE:**
  - `mean_br` across `uniform_kappa_{0.5,2.0,4.0}` ([e05_mechanism_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json#L327-L479)): `ExtraTrees` `TariffInformed = 0.9243`, `TrueC [ORACLE] = 0.9119`, `StaticLambda_Safe = 0.9449` (`mean_total_sw = 0.0` for all three). **Script caveat ([run_e05_absorption_mechanism.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e05_absorption_mechanism.py#L117-L153)):** `b_target` scales with `c_true_sc`, so `StaticLambda_Safe`'s `budget_ratio = c_sl / b_target` cancels $\kappa$ algebraically, whereas `None_Tuned` is *not* $\kappa$-invariant because `C_hat` is unscaled while `b_target` scales—driving identical `+0.3907 pp` (`0.5 -> 2.0`) and `+0.4167 pp` (`2.0 -> 4.0`) shifts in `dq_pp` vs `None_Tuned`.
  - Under `iid_noise_sigma_{0.25,0.5,1.0}`, `ExtraTrees` `TariffInformed` (`-0.0852, -0.0833, -0.0537 pp`) and `EWMA-PM` (`-0.7161, +0.1111, -0.1093 pp`) cannot beat `None_Tuned`, whereas `TrueC [ORACLE]` retains `+0.9167, +1.1389, +0.6288 pp` (ex-post token/noise floor).
  - Under `unselected_cut_015x` (`GlobalMean`), `EWMA-PM`, `TariffInformed`, and `TrueC [ORACLE]` are identically `+0.4747 pp` (`mean_br = 0.3670`, `e05_mechanism_summary.json` L509–L523).
- **VERIFICATION STATUS:** `VERIFIED`
- **SCIENTIFIC IMPLICATION:** Confirms the three-way absorption split (scale/shared drift vs heterogeneous tariff shift vs irreducible ex-post token floor), while showing that `U50` passive-cut blindness is narrower in `E05`/`E05b` (`EWMA-PM` still moves via dual-pacer/exploration dynamics) and `StaticLambda_Safe` was not evaluated against a fixed nominal dollar cap.
- **NEXT ACTION:** Document the `b_target` scaling convention in `E05` explicitly so `StaticLambda_Safe` invariance is not misread as dollar-budget robustness.

### `FINDING ID`: `EXP-X5-02` — Tight-Budget Tail Safety: `Guard_RunningCheapest` vs `RepairedGuard_TrainP99` (`A067`)
- **CLAIM:** `RepairedGuard_TrainP99` fails to reduce `overrun_gt_105_rate`, substantially worsens `max_trace_br`, and lowers mean quality across tight budgets (`bf in {0.05, 0.10, 0.15}`).
- **EVIDENCE:**
  - From [e05_mechanism_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json#L527-L542) and [e05_tail_safety.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_tail_safety.csv#L1-L37) (`36` rows, `18` traces per guard):
    - `Guard_RunningCheapest`: `mean_br = 1.0146`, `overrun_gt_105_rate = 0.1111` (`2/18`: `LLMRouterBench` seed `505` `bf=0.05` `br=1.0561`; seed `606` `bf=0.10` `br=1.0556`), `max_trace_br = 1.0561`, `fallback_rate = 0.068`, `mean_quality_pp = 70.0889`.
    - `RepairedGuard_TrainP99`: `mean_br = 1.0109`, `overrun_gt_105_rate = 0.1111` (`2/18`: `LLMRouterBench` seed `404` `bf=0.05` `br=1.1698`; seed `606` `bf=0.10` `br=1.0565`), `max_trace_br = 1.1698` (`+0.1137` worse), `fallback_rate = 0.0537`, `mean_quality_pp = 69.9251` (`-0.1638 pp` worse).
- **VERIFICATION STATUS:** `VERIFIED` (analytical Proposition 5 bound scalar is not logged in the summary JSON, though empirical breaches exceed `1.05x`).
- **SCIENTIFIC IMPLICATION:** Confirms Proposition 5's tail-impossibility warning: without hard ex-ante `max_tokens` or request-level caps, empirical `TrainP99` reserve multipliers cannot guarantee `< 1.05x` trace compliance.
- **NEXT ACTION:** Report `RepairedGuard_TrainP99` strictly as a falsified repair in `C02`.

---

## 4. `E08/E09` Ablations, CPU Latency/Memory, Tables, and Figures (`A068`)

### `FINDING ID`: `EXP-E08-01` — Hyperparameter Ablations (`gamma_pm`, `reg_pm`, `use_guard`) and CPU Footprint
- **CLAIM:** Higher `reg_pm` monotonically suppresses frozen-state action switching without severe quality loss, `reserve_guard` curbs tight-budget overruns on `LLMRouterBench-Untouched20`, and per-query online routing executes in `0.21 ms/query` (`3.83–9.76 ms/query` including feature extraction) within `262.79 MB` peak RSS.
- **EVIDENCE:**
  - **CPU Timing & RAM** ([e08_e09_timing_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e08_e09_timing_summary.json#L1-L22)): `macOS-27.2.1-x86_64-i386-64bit`, `processor: i386`, `python: 3.11.5`, `max_rss_mb = 262.79`.
    - `xRouteBench-Generic` (`n_models = 18`): `feat_ms_per_query = 3.6221`, `router_step_ms_per_query = 0.2116` (`3.8337 ms/query` total), `train_predictors_s = 1.689`.
    - `LLMRouterBench-Untouched20` (`n_models = 11`): `feat_ms_per_query = 9.5434`, `router_step_ms_per_query = 0.2141` (`9.7575 ms/query` total), `train_predictors_s = 1.302`.
    - *(Timing limitation: `max_rss_mb` is aggregate-only, and `n_queries`/repeat count/dispersion p95 are omitted.)*
  - **`gamma_pm` / `reg_pm` (`use_guard=True`, `T=300`)** ([e08_ablations.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e08_ablations.csv#L1-L49), 48 rows):
    - `xRouteBench-Generic` (`bf=0.15`): `mean_quality` `0.794588` (`0.85, 10.0`) to `0.811255` (`0.95, 2.0`), `budget_ratio` `0.9543–0.9692`, zero overruns (`>1.00` or `>1.05`), `total_switch_rate` falls with `reg_pm` (`0.19` at `reg_pm=0.5` -> `0.0533–0.11` at `reg_pm=10.0`). At `bf=0.35`, `budget_ratio` drops to `0.5811–0.5859` (`underutil_lt_90=True`).
    - `LLMRouterBench-Untouched20` (`bf=0.15`): `mean_quality` `0.666667` (`0.95/0.99, 0.5`) to `0.693333` (`0.95, 10.0`), `budget_ratio` `0.9999–1.0040` (`overrun_gt_100=True` in 8/9 configs, `overrun_gt_105=False`), `total_switch_rate` `0.1167–0.2833`.
  - **`reserve_guard` (`gamma_pm=0.95, reg_pm=2.0`)**: On `xRouteBench-Generic` (`bf in {0.10, 0.20, 0.35}`), `use_guard=False` vs `True` yields identical `mean_quality` (`0.8113, 0.8079, 0.8179`) and `budget_ratio` (`0.9997, 0.8564, 0.5859`). On `LLMRouterBench-Untouched20` at `bf=0.10`, `use_guard=True` cuts `budget_ratio` from `1.0290` to `1.0009` (`-2.81 pp` spend) at `-0.67 pp` quality (`0.6467` vs `0.6533`, `fallback_rate=0.0033`); at `bf in {0.20, 0.35}`, both modes are identical (`0.6933/0.9504` and `0.6967/0.6698`).
  - **Tables & Figures Verified:**
    - [table1_fresh_lever_hierarchy.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table1_fresh_lever_hierarchy.csv) (8 rows, exact match to `e04_fresh_summary.json`).
    - [table2_safety_and_switches.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/tables/table2_safety_and_switches.csv) (6 rows, exact match to `ep4_safety_and_switches`).
    - [fig1_lever_hierarchy.png](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig1_lever_hierarchy.png) (7 LODO/ID contrasts + `TOST ±0.30 pp` band; visual defect: right end of title `"LODO"` clipped).
    - [fig2_absorption_mechanism.png](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig2_absorption_mechanism.png) (8 `E05b` scenarios; visual defect: `iid_noise_sigma_0.5` present in `e04b_e05b_summary.json` is omitted from plot).
    - [fig3_budget_safety_tail.png](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig3_budget_safety_tail.png) (`Guard_RunningCheapest` vs `RepairedGuard_TrainP99` `>1.05x` rate & worst trace BR).
    - [fig4_switch_decomposition.png](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/figures/fig4_switch_decomposition.png) (`EWMA-PM` vs `BiCaR-Shared` stacked score/eligibility/fallback switch bars).
- **VERIFICATION STATUS:** `VERIFIED`
- **SCIENTIFIC IMPLICATION:** Lightweight online calibration adds negligible latency (`~0.21 ms/query`), and `gamma_pm=0.95, reg_pm=2.0` provides a stable operating point, while `fig1`/`fig2` minor plotting omissions must be noted.
- **NEXT ACTION:** Include timing/memory benchmarks and disclose the `fig1` title clip and `fig2` omitted scenario in thesis figure captions.

---

## 5. Information-Tier Separation, Counterfactual Compliance, and Limitations (`A069`)

| Information Tier | Policies Evaluated | Observables Allowed | Counterfactual Status on Shifted Runs |
|---|---|---|---|
| **Tier 1 (Blind Online Receipts)** | `None`, `EWMA-PM`, `BiCaR-Shared`, `StaticLambda_Safe` | `prompt`, frozen `id_train` predictors, realized cost `c_{t, a_t}` of chosen arm only | Authentic prompts/outcomes; **counterfactual** price multipliers (`Shift`, `E05`/`E05b` sweeps) |
| **Tier 2 (Public Tariff Informed)** | `TariffInformed` | Tier 1 + public per-token tariffs `(p_in, p_out)` + `id_train` `out_tok_hat` | Authentic prompts/outcomes; **counterfactual** scaled tariffs matching shock matrix |
| **Tier 3 (`[ORACLE]` Upper Bound)** | `TrueC [ORACLE]`, `OfflineLP_TrueCQ_Exact [ORACLE]` | Exact ex-post true costs `c_{t,m}` (and `q_{t,m}` for `OfflineLP`) | Upper-bound reference only; strictly non-deployable |

### Consolidated Audit Limitations & Defects (`A061`–`A069`)
1. **Counterfactual Metadata Omission (`A069`):** `e04_fresh_summary.json`, `e05_mechanism_summary.json`, `e04b_e05b_summary.json`, and `final_novelty_justification.md` contain zero occurrences of `"counterfactual"`, despite `prereg.yaml` L52 requiring explicit counterfactual labeling. All shifted/perturbed regimes are explicitly tagged counterfactual in this report.
2. **Missing Cluster / Coverage Asymmetries (`A063`, `A064`):** `xRouteBench-Generic|gsm8k` drops out of `ep1_ewma_vs_none_lodo_shift` (`11/12` clusters), `ep3_lever_ExtraTrees_vs_BestSimple_lodo` (`11/12`), and `ep3_lever_Q_x_EWMA_interaction_lodo` (`10/12`) due to zero common-spend interval overlap; `E04b` LODO covers only `3` `LLMRouterBench` domains (`0` `xRouteBench` domains); LODO omits `GlobalMean`, `DomainMean`, `kNN`, `Ridge`, `HistGBR`, `Random2ModelMix`, and `StaticLambda` baselines; `ValTunedFixed` tunes $\eta$ only under `identity`, not per calibrator.
3. **`E05` `StaticLambda_Safe` Target Scaling (`A065`):** Scaling `b_target` proportionally with $\kappa$ in `run_e05_absorption_mechanism.py` cancels $\kappa$ in `StaticLambda_Safe`'s `budget_ratio`, masking nominal-dollar collapse.
4. **Incomplete Secondary Diagnostics (`A066`, `A068`):** `E06` boundary-proximity rank correlation (`rho`) and margin-binned `delta_Q` are absent from `e04_fresh_summary.json`; `e08_e09_timing_summary.json` omits `n_queries`, dispersion, CPU model, and per-family RSS; `fig1` clips `"LODO"` at the right margin and `fig2` omits `iid_noise_sigma_0.5`.
