# Previous Failure Mechanisms & Structural Diagnosis Ledger (`omega_inf_v4`)

**Author:** `claim-auditor` (Div A/B Roles 02, 05, 08, 14)  
**Date:** `2026-11-27`  
**Scope:** Complete cross-lineage technical record of **all verified failure mechanisms** across `main` / `rescue_v3`, `path-b-research`, `omega_inf_v2`, and `omega_inf_v3` (including v4 audit discoveries), compiled so `omega_inf_v4` never repeats falsified mechanisms.

---

## Summary Taxonomy of 10 Verified Failure Mechanisms

| # | Mechanism Class | Lineage(s) | Representative Methods | Root Structural Cause |
|---|---|---|---|---|
| 1 | **Unregularized Exponential Forgetting Blow-Up** | `main` / `rescue_v3` | `BiCaR-UnboundedRLS`, `Joseph-Unreg-RLS` | Dormant features inflate $P_t = V_t^{-1}$ as $\gamma^{-t}$, amplifying `1e-16` float asymmetry into indefinite matrices (`min_eig = -5.89e3`, `14` `exp` overflows). |
| 2 | **Collinear Hierarchical Intercept Leakage** | `main` / `rescue_v3` / `v2` | `BiCaR-Hier`, `BiCaR-Hier-Clip` | Shared & per-model intercepts leak `75/173` (`43.35%`) of single-arm shocks to unshocked arms (`+0.212 nats`), compounded by `3.40x` slower `gamma_m = 0.985` forgetting. |
| 3 | **Log-Loss Residual Aggregation & Probe Tax** | `path_b` / `v2` | `Agg-FS-PerModel`, `Agg-FS-Global`, `StaleArmExplorer` | Fixed-Share on `|log(c_t/c_hat)|` misaligns with KKT boundaries (`9.33x` slower); blind staleness probes burn `1.1%–2.6%` of budget in non-cut streams. |
| 4 | **Offline Cost-MAE vs. Routing Disconnect** | `v2` | `Spline-Ridge`, `HistGBR-Gamma/LogSq/LogMAE`, `FTTC-Receipt-*`, `MLP-Log` | Cutting cost `Log-MAE` by `19%–30%` with fixed $\hat{Q}$ yields null/negative routing (`EV-1A`: `p >= 0.39`); Duan smearing inflates `out_tok_hat` `1.37x–1.89x`; `FTTC` suffers from weaker `Factorized-Token-Ridge` base (`+23% Log-MAE`). |
| 5 | **Prompt-Difficulty & Truncation Confounding (`D2`)** | `v3` | `B1-LengthResid` (`NegOnly` / `TwoSided`), `LengthResidMonitor` | Raw `out_tok` vs `score` correlations are `35%–51%` cap artifacts (`8192/8196`, `2048` R2-Bench, `16384` WinoGrande) + shared prompt difficulty (`Spec 4` flips signs); stationary `|ACF_1| <= 0.014` (`AUC 0.487–0.522`). |
| 6 | **Binary Bandit Censoring ("Cold Death")** | `v3` | `B3-SparseQ` (`1%–10%`), `B3-AlertTriggered-SparseQ` | High-variance `{0,1}` residuals with forgetting Ridge (`gamma_q=0.92`) freeze arms after early negative draws, causing catastrophic blind loss (`F5`: `-0.9188 pp`, `p_holm_global = 8.49e-7`). |
| 7 | **Reparameterized / Non-Smooth Cost Shaping (`D3`)** | `v3` | `UnifMult`, `ExpStep`, `CloseCall`, `VarInflate`, `Press`, `Convex(0.15)` | `UnifMult(alpha)` is bit-identical (`0.000e+00`) to `(lambda_0, eta, lam_max)` scaling; margin/variance shaping hurts; `Convex(0.15)` vanishes on `pd_damped` (`+0.023 pp`, `p=0.144` NS). |
| 8 | **Dual-Controller Oscillation, Asymmetric Clipping & Short-Stream Lag** | `main` / `v2` / `v3` | `pd_base(eta=0.02)`, `v3` `mirror_exp`, `static_lam`, `pathwise`, `horizon_pd`, `warmup_*` | `eta=0.02` causes `3.3x–4.0x` excess `lambda` oscillation and underspending (`0.935`); `v3` `mirror_exp` pre-clips `[-5,5]` causing downward `lambda` drift (`29.8%` fallbacks); `pd_damped(0.005)` lags on `T=600` `WinoGrande` (`-0.2482 pp`). |
| 9 | **Ex-Ante Tail Impossibility & Cold Conformal Decay** | `main` / `v2` / `v3` | `ACI-Q90`, `TrainP99` on tight/heavy tails, `TrueC-PD` on `HLE`/`AutoBench` | Post-call reasoning spikes break ex-ante caps (Prop. 5: `1.69–2.05x` `Frontier_Tight`, `1.39–1.64x` `R2Bench_Tight`); `ACI-Q90` (`q_0=0`) decays by `0.008/step` to `NoGuard`; `TrueC-PD` fails on `13/36` dev curves & `HLE`. |
| 10 | **Target-Domain Accuracy Leakage in `E_Q_Proxy` (`v4` Audit)** | `v3 D1` -> `v4` | `fit_oof_eq_proxy(..., pool_idx=[tr,va,te,ood])` | `exp_d1_oracle_headroom.py` L495-496 pools `tr+va+te+ood` in 3-fold CV with domain/subdataset OHE & empirical `dom_means`, leaking 2/3 of target OOD labels (`Q[ood]`) into `E_Q_Proxy`. Must be classified `[ORACLE: Target-Domain Pooled]`. |

---

## 1. Lineage 1 (`main` / `rescue_v3` / `path_b`) Verified Failures

1. **`BiCaR-UnboundedRLS` & `Joseph-Unreg-RLS` (`Diag 6`):**
   - Without prior covariance regularization $V_0 = \text{reg} \cdot I$, dormant prompt directions decay as $\gamma^t$, causing $P_t = V_t^{-1}$ to explode (`||w_sh|| = 1.30e7`, `min_eig = -5.89e3`, `max_eig = 4.05e11`, `14` `exp` overflows, `-2.45` to `-13.78 pp` quality drop). Even Joseph-stabilized symmetrization explodes by `T=6000` on `RouterBench Chinese-Eval` (`max_eig = 1.246e15`, `min_eig = -354.4`, `||w_sh|| = 76,655.5`).
2. **`BiCaR-Hier` & `BiCaR-Hier-Clip` (`Rescue v3`, `EV-5`):**
   - Unclipped `BiCaR-Hier` ties `BiCaR-Hier-Clip` on `90%–100%` of `3,255` runs (`S1 Ridge`: `0.73033` vs `0.73039`) while lacking the `[-3, 3]` cross-residual bound required for Proposition 4.
   - `BiCaR-Hier-Clip` suffers from collinear `[1, ctx]` and `[1, non_ascii]` intercepts (`75/173 = 0.4335` shock leakage = `+0.212 nats` unshocked inflation), `3.40x` slower per-arm forgetting (`gamma_m=0.985` vs `0.95`), and wall-clock vs event-time decay asymmetry, losing to `EWMA-PM` on `8/9` pooled shock models (`-0.123 pp`, `p=0.0117`) and `5/5` `S2B` models (`-0.193 pp`).
3. **`Agg-FS-PerModel` & Path B Aggregators (`PB-1`–`PB-5`, `EV-3`, `EV-5`):**
   - Fixed-Share on `|log(c_t / c_hat)|` (`LogMAE`) optimizes a proxy misaligned with KKT routing boundaries and splits updates `~1/M` across models (`0.66435 ms/q`, `9.33x` slower than `EWMA-PM` in Path B; `0.2376 ms/q` in `EV-5`).
   - Out-of-sample, it **statistically loses** to `BiCaR-Shared` on `PB-1` Ridge Mixed (`-0.1094 pp`, `3/10` wins, `p=0.0488`), is NS vs `EWMA-PM` on `PB-4` (`19/46` wins, `p=0.9674`, `p_holm_global=1.0`), hits `max_br=1.3729x` (`1.2879x` `p99Guard`) on `PB-3 AutoBench`, and trails `SignRun-EWMA` on sealed `EV-3` (`0.6319` vs `0.6331`).
4. **`StaleArmExplorer` (`EWMA-BA-Explore`, `Agg-FS-PM+Explore`):**
   - Blind staleness probes fire `~15–16` times in non-cut streams, imposing a `1.1%–2.63%` budget tax (`12.75%` for `Periodic40`, `2.23%` for `FixedEps02`) and losing across `PB-1` (`-0.130 pp, p=0.0273`), `PB-2` (`-0.116 pp`), `PB-4` (`-0.082 pp`), and `4/4` `PB-5` Pareto curves.
5. **`OSPR-PriorShrink`, `Hull-Pruned-PD`, `Static-Lambda`, `RunningAvg-PM`:**
   - `OSPR-PriorShrink` destroys prompt specificity (`-5.28 pp` on `RB:MBPP`); `Hull-Pruned-PD` discards domain specialists (`-7.59 pp`); `Static-Lambda` (`eta=0`) suffers OOD budget hijacking (`-5.24 pp` on `S1`, `23.68%` fallbacks); `RunningAvg-PM` (`1/N`) cannot track mid-stream shocks.

---

## 2. Lineage 2 (`omega_inf_v2`) Eliminations & Falsifications

1. **Stage 1–3 Dev Eliminations (`30` candidates across `5,946` dev runs):**
   - `14` offline cost predictors (`ElasticNet-Sparse` `464s`, `Lasso-Sparse` `581s`, `MLP-Log` `-0.808 pp` small-`n` collapse, `Huber`/`Tweedie`/`Quantile`/`ET`/`RF`/`HistGBR-LogMAE/Q80`, `Factorized-Token-HGB`), `12` online calibrators (`Online-PA`, `NLMS`, `SlidingWindow-Ridge/Median`, `Online-SGD-Sq/Huber`, `CUSUM`/`PageHinkley`/`Huber`/`Robust-CUSUM`, `MarginWeighted-BiCaR/EWMA` where `MarginWeighted-EWMA` collapsed on LODO under bandit selection bias), `2` FTTC variants (`CUSUM`, `SignRun`), and `2` `Static-UCB` guards (`K05`, `K10`).
2. **Offline Predictor Capacity Null (`EV-1A`, Family `F4`):**
   - With `Q_hat` fixed to `Ridge-Dense`, cutting cost `Log-MAE` by `18.7%` (`Spline-Ridge`: `-0.0268 pp, p=0.4274`), `22.1%` (`HistGBR-Gamma`: `-0.2569 pp, p=0.9664`), or `23.8%` (`HistGBR-LogSq`: `-0.2723 pp`) failed to improve routing (`p_holm_family = 1.0`).
3. **`FTTC-Receipt-PM` & `FTTC-Receipt-Shared` (`Option D` Rejected):**
   - Although `FTTC-Receipt-PM` beat `Receipt-IO` (`+0.3157 pp, p_holm_global=0.02078`), its `Factorized-Token-Ridge` base suffered `+23.0%` worse `Log-MAE` (`0.6060` vs `0.4927`) and Duan-smearing inflation (`1.37x–1.89x`), losing to `EWMA-PM` on `EV-3` (`-0.1084 pp`), `EV-2` (`-0.1222 pp`), and `EV-5` (`0/6` curves, `-0.2073 pp`). `FTTC-Receipt-Shared` collapsed `-2.38 pp` on `EV3C_FusionBench_ThinkTest` (`0.3883` vs `0.4121`) due to 19-dim contextual underfitting on `T=600` short prompts.
4. **`Adaptive-EWMA-PM` (`F3` Null) & `SignRun-EWMA` Boundaries:**
   - `Adaptive-EWMA-PM` failed `F3` vs `EWMA-PM` (`+0.0909 pp`, `p_holm_family=0.1645`, `p_holm_global=1.0`). `SignRun-EWMA` passed `F3` family Holm (`+0.0943 pp, p=0.0349`) at `eta=0.02`, **but failed 24-test global Holm (`0.3316`), failed `EV-2` (`p=0.6463`), and became statistically indistinguishable from `EWMA-PM` everywhere once `pd_damped(eta=0.005)` stabilized `lambda_t` (`v3` `F1/F2/F3`: `p_holm_global = 0.638–1.0`)**.
5. **`ACI-Q90` Conformal Guard (`Option E` Rejected):**
   - Initializing `q_0 = 0.0` with `0.008` per-step decay (`0.08 * 0.10`) kept `ACI-Q90` asleep (`=NoGuard` on `AutoBench Sealed25` `1.2132x` and `EV4B` `1.1080x`), losing decisively to `TrainP99` (`2/36` wins, `p_holm_global=0.00123`).

---

## 3. Lineage 3 (`omega_inf_v3`) Falsifications & `v4` Audit Discoveries

1. **`B1-LengthResid` & Confounded Length Correlations (`D2` + `V3-EV5`):**
   - `D2` proved raw negative `out_tok`-`score` correlations are inflated **`35%` on SPROUT** (`-0.1389 -> -0.0903`) and **`51%` on WinoGrande** (`-0.2892 -> -0.1423`; `94%` artifact on `DeepSeek-R1-Distill-Qwen-7B`) by hard generation/context caps (`8192/8196`, `16384`, `32768`, `65536`, plus `2048` on `R2-Bench` where `477` capped cells average `0.0%–3.7%` vs `47.5%–75.9%` uncapped).
   - Controlling for shared prompt difficulty (`Spec 4`) flips the sign positive on `SPROUT` (`+0.0249, p=1.5e-10`) and `AutoBench` (`+0.0643, p=0.0753` NS) and shrinks `FusionBench`/`Frontier`/`WinoGrande` `2.2x–3.5x`.
   - Stationary streams exhibit zero temporal signal (`|ACF_1| <= 0.014`, `prosp_auc_err = 0.487–0.522`), silent swaps exhibit FP/FN/sign traps, and `B1-LengthResid-TwoSided` failed both dev (`-0.091 pp`) and blind `V3-EV5` (`+0.1304 pp`, `p=0.6753`, `p_holm_global=1.0`).
2. **`B3-SparseQ` & `B3-AlertTriggered-SparseQ` Cold Death (`Dev C1/Part2` + `V3-EV5 F5`):**
   - High-variance binary `{0,1}` residuals with `gamma_q=0.92` (`N_eff ≈ 12.5`) cause permanent arm censoring ("cold death") after early unlucky `0` outcomes, losing `-0.84` to `-1.73 pp` in dev and **collapsing catastrophically on blind `V3-EV5`** (`B3-AlertTriggered-SparseQ(<=1%,d=0)`: **`-0.9188 pp`** vs `EWMA-PM|pd_damped`, `11/78` wins, `p_holm_global = 8.49e-7`; **`-1.0068 pp`** vs `B3-SparseQ-1%-d0`, `13/78` wins, `p_holm_global = 3.46e-8`).
3. **`D3` Cost Transforms & `Convex(0.15)` Non-Orthogonality:**
   - `UnifMult(alpha)` was proven algebraically and to `0.000e+00` machine precision to equal scaling `(lambda_0, eta, lam_max)` by `1+alpha`. `ExpStep`, `CloseCall`, `VarInflate`, and `Press` all failed; `Convex(0.15)` dropped from `+0.0875 pp` (`eta=0.02`) to non-significant `+0.0229 pp` (`p=0.1436`, `ALL_50`) atop `pd_damped(eta=0.005)`.
4. **`D4` / `B4` Controller Failures & `v3` `mirror_exp` Bug:**
   - `static_lam` (`-2.01 pp`, `19.05%` fallbacks), `pathwise` (`-0.10 to -0.12 pp`), `horizon_pd` (`-0.07 to -0.92 pp`), and `warmup_*` (`-0.09 to -0.32 pp`, `max_br 1.136x`) all failed.
   - `v3` `mirror_exp` in [mechanisms_v3.py:34-38](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L34-L38) pre-clipped `diff_norm` to `[-5, 5]` before `eta=0.05`, causing multiplicative downward drift under right-skewed heavy-tailed bills (`29.8%` fallbacks on Frontier, `-1.62 to -1.78 pp` collapse, `0/50` wins).
5. **Short-Stream `WinoGrande` `T=600` Shortfall of `pd_damped` (`V3-EV2C`):**
   - Omitted from `F3_Unpooled_LODO_A2_and_NonDev`, `V3_EV2C_WinoGrande_HeldOut` (`T=600`) shows `pd_damped(0.005)` losing to `EWMA-PM|pd_base(0.02)` (`-0.2482 pp`, `-9.69%` saved for `EWMA-PM|pd_damped`; `-0.2749 pp` for `SignRun-EWMA|pd_damped`; `-0.4540 pp` for `BiCaR-Shared|pd_damped`; `-0.6534 pp` for `PD-Base|pd_damped`), motivating horizon-aware pacing (`eta(T) = c / sqrt(T)`) in `omega_inf_v4`.
6. **Heavy-Tail Overspending & `TrueC-PD` Non-Monotonicity (`EV4` + `D1`):**
   - Even with `TrainP99`, `V3-EV4B Frontier_Tight` reaches `max_br = 1.6871–2.0540x` and `V3-EV4C R2Bench_Tight` reaches `1.3895–1.6389x`, while `pd_damped+TrainP99` incurs a significant `+0.0136` `max_br` penalty vs `pd_base+TrainP99` (`p_holm_global = 0.0446`).
   - `TrueC-PD` fails to beat `PD-Base`/`Agg-FS-PerModel` on `13/36` dev curves and `Frontier A2` (`aime -0.50 pp`, `arc-agi -0.46 pp`, `hle -0.08 pp`) due to dual oscillation, per-query cost-noise injection on close calls, and Lipsey–Lancaster non-monotonicity (`Corr(C_true, Q_true) = -0.290` on `Frontier`).
7. **`E_Q_Proxy` Target-Domain Leakage Defect (`v4` Section 14 Audit):**
   - `exp_d1_oracle_headroom.py` L495-496 pooled `[tr, va, te, ood]` into 3-fold `fit_oof_eq_proxy` with domain/subdataset one-hot features and `dom_means` computed from `Q_pool[tr_loc]`, leaking target-domain accuracy labels into `EQ_te` and `EQ_oo`. Consequently, `+2.05 pp` overall (`+8.08 pp` FusionBench, `+4.03 pp` RB OOD) is an **optimistic target-domain-pooled oracle**, NOT legitimate zero-shot quality headroom (detailed quantitatively in [eq_proxy_oracle_audit.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/eq_proxy_oracle_audit.md)).
