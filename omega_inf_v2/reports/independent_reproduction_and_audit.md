# Independent Clean-Room Reproduction & Audit Report (`omega_inf_v2`)

**Auditor Role:** Independent Clean-Room Reproduction Auditor (Division H, Roles 54–57)  
**Target Scope:** `omega_inf_v2/` under `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Verdict:** **PASS (13/13 SHA-256 Locks Verified · 0 Files Touched Outside `omega_inf_v2/` & `path_b/` · 0-Leakage Firewall Confirmed · Statistical `max|diff| = 0.000e+00` · Clean-Room Reproduction `max|diff| <= 2.220e-16` across 188 Cells in EV1A–EV5 · `45 passed` in Pytest)**

---

## 1. SHA-256 Lock & Workspace Isolation Audit

### 1.1 Pre-Evaluation SHA-256 Lock Verification (`13/13 PASS`)

Verified all 13 locked files listed in [frozen_protocol_lock_v2.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_lock_v2.json) directly against on-disk bytes:

| # | Locked File | Expected & Observed SHA-256 | Status |
|---|---|---|---|
| 1 | `omega_inf_v2/config/frozen_protocol_v2.json` | `f67157400acd365b10552bec1bfe95b3abcca313bf81ebd887ca0cfd1d827723` | PASS |
| 2 | `omega_inf_v2/data/fusionbench_think_test_compact.parquet` | `39724718091ec107090dcc6ddc29c9b6bad7e367a45105eb1f24142be122c595` | PASS |
| 3 | `omega_inf_v2/data/llmrouterbench_frontier_compact.parquet` | `7ddbdd0b3801121994a35139f4e28a25b1c4578088b9f49ef8759082d370892c` | PASS |
| 4 | `omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet` | `8f25af2fc97cd9aec468e41098ca4e0a4e4b64c34a2bb9dba7ff8cdedaab2d53` | PASS |
| 5 | `omega_inf_v2/src/__init__.py` | `61f1214545632b3af07ced9273916dcb67012d6fbb10ee648047d53f78fc34ab` | PASS |
| 6 | `omega_inf_v2/src/calibrators_alt.py` | `de7792b8b7e01ef1fe1d6444794fa3211382aca2028a1fd08a262017fba77471` | PASS |
| 7 | `omega_inf_v2/src/fresh_loaders_v2.py` | `5d0f42524cb45d37e9687c2df9a28e046c2a770da92aede0de001f06943f89aa` | PASS |
| 8 | `omega_inf_v2/src/predictors_alt.py` | `0eb9676b4b69db061fdcc26999556810f7602cc7cb4c79d355d4c363e5a028bd` | PASS |
| 9 | `omega_inf_v2/src/risk_control.py` | `392515bc12675c3f0e49042079e6ab5e2f63f4bcd7e20637799f8b5b06491c40` | PASS |
| 10 | `omega_inf_v2/src/router_v2.py` | `50ca8245d72bbb1ede8f6d8ce17188cde87a956f0e2fd4cf3410afcfc410e2e8` | PASS |
| 11 | `omega_inf_v2/src/stats_v2.py` | `36686acb215aa9832c600d57507a1a643ab4b6ba51fd35ea74c3e61d6a8b1f71` | PASS |
| 12 | `omega_inf_v2/src/token_calibrator.py` | `b268031d494232e5f79f7c3e713adb1cb80ae640ee280408e636c26bc711994` | PASS |
| 13 | `omega_inf_v2/tests/test_omega_v2.py` | `bde676693d99876cae032da61bfee19f18f35af271199e0ffc97068378f05343` | PASS |

### 1.2 Git Isolation Proof

- Command: `git diff --name-only main -- ':!path_b/' ':!omega_inf_v2/'`
- Output: **empty** (exit code `0`; `0` files modified outside `omega_inf_v2/` and preserved `path_b/`).
- `git status --short` shows only untracked artifacts strictly inside `omega_inf_v2/` and `path_b/`.

---

## 2. Line-by-Line Code, Firewall & Leakage Audit

Inspected files:
- [predictors_alt.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/predictors_alt.py)
- [calibrators_alt.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/calibrators_alt.py)
- [token_calibrator.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/token_calibrator.py)
- [risk_control.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/risk_control.py)
- [router_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/router_v2.py)
- [fresh_loaders_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/fresh_loaders_v2.py)
- [stats_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/stats_v2.py)
- [run_independent_eval_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/experiments/run_independent_eval_v2.py)
- Supporting upstream modules: [featurizer.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/features/featurizer.py), [predictors.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py), [baselines.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py)

### 2.1 Zero Quality-Label Leakage (`Y_true` / `Q_true`)

| Component | Exact Location | Verified Behavior |
|---|---|---|
| Pre-selection routing | `router_v2.py` L79–136 | Arm selection `m_t` uses only `Psi[t]`, `Q_hat_arr[t]`, `C_hat_arr[t]`, `in_tok_hat[t]`, `out_tok_hat[t]`, `cal.predict_log_corr(psi)` / `token_calibrator.predict_cost_row(...)`, `guard.get_guard_mult()`, and `rem_budget`. `Q_true_arr` is never accessed pre-selection. |
| Post-selection logging | `router_v2.py` L140, L143, L193–207 | `q_t = float(Q_true_arr[t, m_t])` is read only after `m_t` is finalized, written solely to `q_real[t]` for offline metric reporting (`mean_quality`, `id_quality`, `ood_quality`). |
| Online calibrators | `calibrators_alt.py` L17–764; `router_v2.py` L169 | `predict_log_corr(psi)` and `update(m_t, psi, y_r, t, mu_norm)` have zero quality-label inputs; `mu_norm` (`router_v2.py` L131–136) is computed strictly from ex-ante `valid_scores` and `Q_hat_arr[t, m_t]`. |
| Token calibrators | `token_calibrator.py` L78–187; `router_v2.py` L158–167 | `predict_cost_row` and `update` depend only on ex-ante features/predictions and realized billing/tokens. Zero `Q_true` access. |
| Risk guards & pacer | `risk_control.py` L15–94; `router_v2.py` L171–187 | `guard.update(m_t, c_t, c_eff_chosen)` and `_step_pacer(...)` observe only realized cost `c_t` and ex-ante `c_eff_chosen` / `target_b`. |

### 2.2 Zero Counterfactual Cost Leakage

- In `router_v2.py` L139, realized cost is indexed strictly for the single selected arm: `c_t = float(C_true_arr[t, m_t])`.
- In `router_v2.py` L146–148, `c_hat_m = float(C_hat_arr[t, m_t])` and `y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(c_hat_m, 1e-8)), -clip_y, clip_y))` depend exclusively on arm `m_t`.
- In `router_v2.py` L158–167, `token_calibrator.update` receives `in_tok_t=float(in_tok_true[t, m_t])` and `out_tok_t=float(out_tok_true[t, m_t])` — unselected arms `m != m_t` are never read.
- Note: `TrueC-PD` in `run_independent_eval_v2.py` L209–211 passes `use_realized_cost_leakage=True` strictly as the explicitly labeled clairvoyant upper-bound reference baseline.

### 2.3 Strictly Train-Only OLS Tariff Inference

- `fresh_loaders_v2.py` L69–75 sets `p_in = None, p_out = None` whenever `p_in__<model>` columns are absent (sealed `LLMRouterBench-Frontier` and `LLMRouterBench-WinoGrande`).
- `fresh_loaders_v2.py` L19–33 (`infer_tariffs_train_only`) solves per-model OLS `np.linalg.lstsq(X_tok, np.maximum(C_tr[:, j], 0.0), rcond=None)` on `in_tok_tr / 1e6` and `out_tok_tr / 1e6`, clamping tariffs to `>= 1e-4`.
- `run_independent_eval_v2.py` L124–130 invokes `infer_tariffs_train_only(in_tok[tr], out_tok[tr], ds.C[tr])` strictly on `tr` (`id_train`) rows; `r2_tr` and `r2_te` (L127–130) are strictly observational diagnostics logged to [ev_metadata.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev_metadata.json) (`R^2 >= 0.99988` on Frontier and `1.0` on WinoGrande).
- In `EV3C_FusionBench_ThinkTest` (`run_independent_eval_v2.py` L764–781), tariffs `(pin_tr, pout_tr)` come from `FusionBench-Train`, completely disjoint from `FusionBench-ThinkTest`.

### 2.4 Strictly Train-Only `TrainP99`, Scalers, and Offline Predictors

- `risk_control.py` L97–108 (`compute_train_p99_guard`) computes the 0.99 quantile of `max(C_train, 1e-8) / max(C_hat_train, 1e-8)` clipped to `[1.0, 10.0]`.
  - `run_independent_eval_v2.py` L148–149 (`_prepare_fold_with_factorized`), L793–795 (`EV3C`), and L868–871 (`EV4A`) all pass strictly `tr` arrays (`ds.C[tr]`, `pr.predict_cost(f_tr)`).
  - Minor dead-code note: `run_independent_eval_v2.py` L949 computes `p99_r` on `C_va` for `EV5` RouterBench, but `rb_methods` (L941) contains no `TrainP99` method so `p99_r` is unused.
- `PromptFeaturizer` (`src/features/featurizer.py` L62–122) fits `TfidfVectorizer`, `TruncatedSVD`, `surf_scaler`, and `dense_scaler` strictly inside `fit_transform_all(ds.prompts[tr])` and applies `.transform_all(...)` on `va`, `te`, `ood`.
- `AlternativeCostPredictor` (`predictors_alt.py` L118–291) fits `SplineTransformer` (L119–128, only when `fit_spline=True` in `.fit`), all regression estimators, and `_duan_smearing` (L72–74) strictly on `feats_train, C_train`.
- `FactorizedTokenCostPredictor` (`predictors_alt.py` L331–376) fits `in_model` on `X_d[:, :10]`, `out_model` on `X_d`, and `out_smearing` strictly on `feats_train, in_tok_train, out_tok_train`.

### 2.5 Mathematical Validity Audit

1. **`SignRun-EWMA` (`calibrators_alt.py` L669–718):**
   - **Update rule:** At step $t$ for selected arm $m_t$, compute innovation $e = y_r - \theta_{m_t}$. If $|e| \le \delta_0$ ($\delta_0 = 0.25$), reset `run_cnt[m_t] = 0` (L702–703). Otherwise `sgn = +1` if $e > 0$ else `-1` (L705); extend `run_cnt[m_t] += 1` if `sgn == run_sign[m_t]` else reset `run_sign[m_t] = sgn, run_cnt[m_t] = 1` (L706–710). When `run_cnt[m_t] >= k_run` ($k_{\mathrm{run}} = 4$, L711–715), apply partial reset `cnt[m_t] *= rho_reset`, `sum[m_t] *= rho_reset` ($\rho_{\mathrm{reset}} = 0.25$), and reset `run_cnt[m_t] = 0`. Finally update EWMA accumulators (`gamma_pm = 0.95`, `reg_pm = 2.0`, L716–718).
   - **False-alarm probability bound:** Under zero-median symmetric i.i.d. residuals, let $q_0 = \mathbb{P}(|e| \le \delta_0) \in [0, 1)$. Conditioned on $|e| > \delta_0$, symmetry gives $\mathbb{P}(\mathrm{sgn}(e) = +1 \mid |e| > \delta_0) = \mathbb{P}(\mathrm{sgn}(e) = -1 \mid |e| > \delta_0) = 1/2$. Thus in any $k$-step window, the probability of $k$ consecutive same-sign exceedances is $2 \cdot \left(\frac{1 - q_0}{2}\right)^k \le 2^{-(k-1)}$. For $k = 4$, this bound is $2^{-3} = 1/8 = 0.125$.
   - **Single-outlier spike immunity:** Any single extreme residual with $|e_t| > \delta_0$ increments `run_cnt[m_t]` by at most $1$ (from equilibrium `run_cnt = 0`, `run_cnt = 1 < 4`), so it **cannot** trigger a reset regardless of outlier magnitude (unlike `CUSUM-EWMA-PM` L429–436, which resets immediately whenever $|e_t| > h + k = 1.75$). In addition, `y_r` is clipped to `[-3.0, 3.0]` before EWMA accumulation.
   - **Complexity:** $O(1)$ state per model (5 scalars per arm: `cnt`, `sum`, `theta`, `run_sign`, `run_cnt`) and $O(1)$ per-step time (zero matrix solves; measured median latency `0.0915 ms/q` vs `0.0848 ms/q` for `EWMA-PM`, `218.27 KB` peak memory in [ev5_latency_memory_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev5_latency_memory_clean.json)).

2. **`FTTC` (`FactorizedTokenTariffCalibrator`, `token_calibrator.py` L18–187):**
   - **Bilinear receipt model & normal equations:** Realized cost satisfies $c_{t,m} = (p_{\mathrm{in},m} n_{\mathrm{in},t,m} + p_{\mathrm{out},m} n_{\mathrm{out},t,m}) / 10^6$. Rescaling $x_{\mathrm{tok}} = [n_{\mathrm{in}} / 10^3, n_{\mathrm{out}} / 10^3]^\top$ and $y_{\mathrm{tok}} = 10^3 c_t$ (L137–138) preserves exact units $x_{\mathrm{tok}}^\top p = 10^3 c_t$. Discounted Gram accumulation $A_{\mathrm{io},m_t} \leftarrow \gamma_{\mathrm{io}} A_{\mathrm{io},m_t} + x_{\mathrm{tok}} x_{\mathrm{tok}}^\top$, $b_{\mathrm{io},m_t} \leftarrow \gamma_{\mathrm{io}} b_{\mathrm{io},m_t} + y_{\mathrm{tok}} x_{\mathrm{tok}}$ ($\gamma_{\mathrm{io}} = 0.70$, L139–140) is stabilized via prior-centered $2 \times 2$ ridge solve $(A_{\mathrm{io},m_t} + R_0)\Delta p = b_{\mathrm{io},m_t} - A_{\mathrm{io},m_t} p_0$ with $R_0 = \mathrm{diag}(\mathrm{reg\_io} / \max(p_{\mathrm{in},0}^2, 10^{-6}), \mathrm{reg\_io} / \max(p_{\mathrm{out},0}^2, 10^{-6}))$ ($\mathrm{reg\_io} = 10^{-4}$, L142–147), guaranteeing $A_{\mathrm{io}} + R_0 \succ 0$ even on a single observation.
   - **Why Duan-smeared output-token baseline can trail direct $\log(C)$ under reasoning shift:** `FactorizedTokenCostPredictor` (`predictors_alt.py` L349–390) predicts $\log(\hat{n}_{\mathrm{out}})$ and multiplies by a static `id_train` Duan smearing factor `out_smearing` (L371, L389). Under OOD reasoning shifts (`FusionBench-ThinkTest`, `HLE`), output-token distributions become sharply right-skewed/multimodal, causing static `id_train` smearing to mis-scale $\hat{n}_{\mathrm{out}}$. On sealed EV-3 (`F1`), `FTTC-Receipt-PM` outperforms static `Receipt-IO` (`+0.3157 pp`, `p_holm_family = 0.005937`, `p_holm_global = 0.020780`), confirming output-token adaptation adds value over `Receipt-IO`, yet trails `EWMA-PM` slightly (`-0.1084 pp`, `p_holm_family = 0.8035`) and trails on EV-5 matched-spend Pareto (`-0.2073 pp` vs `EWMA-PM`), whereas contextual `FTTC-Receipt-Shared` achieves `+0.2445 pp` vs `EWMA-PM` on EV-5 Pareto.

3. **`ACI-Q90`, `TrainP99`, and Proposition 5 Heavy-Tail Disclaimer (`risk_control.py` L1–108, `router_v2.py` L101–129):**
   - `ACIQuantileGuard` updates $q_{m_t, \tau} \leftarrow \mathrm{clip}(q_{m_t,\tau} + \eta_q(\mathbf{1}[e_t \ge q_{m_t,\tau}] - (1-\tau)), 0, q_{\max})$ ($\tau=0.90, \eta_q=0.08, q_{\max}=2.30$) on $e_t = \mathrm{clip}(\log(c_t / c_{\mathrm{eff,chosen}}), -3, 3)$, yielding reserve multiplier $\exp(q_{m,\tau}) \in [1, e^{2.30}]$.
   - `TrainP99` computes `clip(quantile(C_train / C_hat_train, 0.99), 1.0, 10.0)` strictly on `tr`.
   - **Proposition 5 disclaimer:** Because $c_t$ is revealed strictly post-call and affordability gating (`router_v2.py` L117–123) falls back to unconstrained `scores` if `aff_mask` is empty, no causal ex-ante guard can enforce a probability-1 hard budget cap under unbounded heavy-tailed bills. In EV-4, `TrainP99` reduces `max_br` over `NoGuard` on both `EWMA-PM` (`-0.0156`, `wilcoxon_p = 1.144e-5`) and `FTTC-Receipt-PM` (`-0.0164`, `wilcoxon_p = 0.0210`), yet `EV4A_AutoBench_Sealed25` still reaches `max_br = 1.1091` (`TrainP99`) and `1.2132` (`ACI-Q90`/`NoGuard`), confirming Proposition 5 empirically.

---

## 3. Independent Statistical Re-Verification (`ev1..ev5*.csv` vs `omega_v2_summary.json`)

Recomputed all summaries directly from `omega_inf_v2/results/ev{1..5}*.csv` using `omega_inf_v2/src/stats_v2.py` and compared every float against [omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json):

| Verification Block | Records Checked | Verified Row Counts / Fields | `max\|diff\|` | Threshold |
|---|---|---|---|---|
| CSV Row Counts | 5 suites | `ev1=1032, ev2=3354, ev3=5088, ev4=2280, ev5=1890` | `0` | Exact |
| Pre-registered Holm Tests (`F1`–`F5` + `Global_Holm`) | 24 tests | `n, win_count, mean_a, mean_b, mean_diff, median_diff, ci_lo, ci_hi, wilcoxon_p, sign_p, perm_p, p_holm_family, p_holm_global` | `0.000e+00` | `< 1e-12` |
| `EV-5` Matched-Spend Pareto Deltas | 190 pairs | `pareto_dq_pp` across all `(regime, backbone, method, ref)` | `0.000e+00` | `< 1e-12` |
| Spend-Confounding Spearman Checks (incl. `SignRun-EWMA` vs `EWMA-PM`) | 9 checks | `n, mean_dq, mean_dbr, spearman_rho, spearman_p` | `0.000e+00` | `< 1e-12` |
| `EV-4` Heavy-Tail Summaries | 23 `(sub_suite, method)` rows | `n, mean_q, mean_br, p95_br, p99_br, max_br, pct_gt_102, pct_gt_105, pct_gt_110, fb_rate` | `0.000e+00` | `< 1e-12` |

### Key Verified Findings from `omega_v2_summary.json`

- **24-Test Holm Summary (`F1`–`F5`):**
  - `F1` (`EV-3` sealed): `FTTC-Receipt-PM` vs `Receipt-IO` achieves `+0.3157 pp` (`38/58`, `wilcoxon_p = 0.000990`, `p_holm_family = 0.005937`, `p_holm_global = 0.020780`), and vs `PD-Base` `+0.2677 pp` (`37/58`, `wilcoxon_p = 0.010161`, `p_holm_family = 0.050806`). `FTTC-Receipt-PM` vs `EWMA-PM` is `-0.1084 pp` (`29/58`, `p_holm_family = 0.8035`).
  - `F2` (`EV-2` non-dev): all 6 FTTC comparisons have `p_holm_family >= 0.4924`.
  - `F3` (`EV1B + EV3` Tier 1): `SignRun-EWMA` vs `PD-Base` achieves `+0.4625 pp` (`51/72`, `wilcoxon_p = 1.820e-5`, `p_holm_family = 7.279e-5`, `p_holm_global = 4.367e-4`) and vs `EWMA-PM` achieves `+0.0943 pp` (`45/72`, `wilcoxon_p = 0.017453`, `p_holm_family = 0.034906`, `p_holm_global = 0.331608`). `Adaptive-EWMA-PM` vs `PD-Base` achieves `+0.4592 pp` (`51/72`, `p_holm_family = 2.365e-4`, `p_holm_global = 1.735e-3`).
  - `F4` (`EV1A` offline predictors): none of `Spline-Ridge`, `GammaGLM-Dense`, or `HistGBR-Gamma` beat `Ridge-Dense` (`p_holm_family >= 0.7582`).
  - `F5` (`EV4` risk guards `max_br`): `EWMA-PM+ACI-Q90` vs `EWMA-PM+NoGuard` (`-0.003568`, `p_holm_family = 0.1172`) and vs `EWMA-PM+TrainP99` (`+0.012030`, `p_holm_family = 2.136e-4`, `p_holm_global = 1.228e-3`). Secondary diagnostic: `TrainP99` vs `NoGuard` achieves `-0.0156` (`wilcoxon_p = 1.144e-5`) on `EWMA-PM` and `-0.0164` (`wilcoxon_p = 0.0210`) on `FTTC-Receipt-PM`.
- **Spend-Confounding Checks (`SignRun-EWMA`):**
  - `EV3_SignRun_vs_EWMA`: `n=43`, `mean_dq=0.000012`, `mean_dbr=-0.000613`, `spearman_rho=-0.0003`, `spearman_p=0.9987` (zero spend confounding).
  - `EV2_SignRun_vs_EWMA`: `n=23`, `spearman_rho=-0.0492`, `spearman_p=0.8237`.
  - `EV1B_SignRun_vs_EWMA`: `n=8`, `spearman_rho=0.0000`, `spearman_p=1.0`.
- **`EV-5` Mean Pareto Deltas (pp across regimes/backbones):**
  - vs `EWMA-PM`: `BiCaR-Shared` `+0.3883`, `Agg-FS-PerModel` `+0.4400`, `FTTC-Receipt-Shared` `+0.2445`, `SignRun-EWMA` `+0.1005`, `Adaptive-EWMA-PM` `+0.0477`, `EWMA-PM+ACI-Q90` `+0.0072`, `FTTC-Receipt-PM` `-0.2073`.

---

## 4. Clean-Room End-to-End Reproduction (`reproduce_v2.py`)

Implemented [reproduce_v2.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/experiments/reproduce_v2.py), loading raw Parquets and executing `omega_inf_v2/src/` pipelines end-to-end across a deterministic stratified subset of **188 cells** spanning `EV1A`, `EV1B`, `EV2` (`EV2A`, `EV2C`), `EV3` (`EV3A_Frontier_LODO`, `EV3A_Frontier_Price`, `EV3B_WinoGrande`, `EV3C_FusionBench_ThinkTest` with both `ridge_dense` and `hgb`), `EV4` (`EV4A_AutoBench_Sealed25`, `EV4B_Frontier_HeavyTails`), and `EV5` (`SPROUT_202_Combined_LODO+asym`, `Frontier_202_Combined_HLE+asym`), covering `SignRun-EWMA`, `EWMA-PM`, `PD-Base`, `FTTC-Receipt-PM`, `FTTC-Receipt-Shared`, `Receipt-IO`, `Spline-Ridge`, `TrainP99`, and `ACI-Q90`.

**Command:**  
`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 omega_inf_v2/experiments/reproduce_v2.py`  
**Exit Code:** `0` (`elapsed=165.23s`, `[LOCK VERIFIED] 13/13 files match pre-evaluation SHA-256 lock.`)

| Suite | Cells Reproduced | `max\|diff\| mean_quality` | `max\|diff\| post_quality` | `max\|diff\| mean_cost` | `max\|diff\| budget_ratio` | Status |
|---|---|---|---|---|---|---|
| `EV1A` | 16 | `0.000e+00` | `0.000e+00` | N/A (not in CSV) | `2.220e-16` | PASS |
| `EV1B` | 9 | `0.000e+00` | `0.000e+00` | `9.996e-17` | `2.220e-16` | PASS |
| `EV2` | 24 | `0.000e+00` | `0.000e+00` | `9.975e-17` | `2.220e-16` | PASS |
| `EV3` | 81 | `5.551e-17` | `5.551e-17` | `9.975e-17` | `2.220e-16` | PASS |
| `EV4` | 16 | `1.110e-16` | `1.110e-16` | `9.996e-17` | `2.220e-16` | PASS |
| `EV5` | 42 | `0.000e+00` | `5.551e-17` | `9.996e-17` | `2.220e-16` | PASS |
| **Total** | **188** | **`<= 1.110e-16`** | **`<= 1.110e-16`** | **`<= 9.996e-17`** | **`<= 2.220e-16`** | **PASS (`<= 1e-12`)** |

*(Schema note observed during reproduction: `ev3_sealed_prospective.csv` omits a `domain` column for `EV3A_Frontier_LODO`, storing the 5 LODO domains sequentially under the shared key `EV3A_Frontier_LODO:Frontier_LODO|bf=0.20`, so `analyze_v2.py` aggregates all 5 domains into one `(sub_suite, scenario, backbone)` cluster per backbone — a conservative choice reducing `n` from 66 to 58.)*

---

## 5. Automated Test Suite Verification

- **Command:** `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q tests path_b/tests omega_inf_v2/tests`
- **Result:** `45 passed in 12.92s` (exit code `0`).
