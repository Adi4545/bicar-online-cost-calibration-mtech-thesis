# Previous Method Registry & Phase I Candidate Audit — Project Omega Absolute $\infty$

**Auditor:** Method Registry & Failure Auditor (Divisions A+B: Roles 02, 07–12)  
**Date:** `2026-11-26`  
**Machine-Readable Registry:** [previous_method_registry.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/previous_method_registry.json)  
**Evidence Sources:** [predictors.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py), [ood.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/ood.py), [bicar.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py), [baselines.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py), [policies.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py), [featurizer.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/features/featurizer.py), [rescue_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/results/rescue_summary.json), [v3_diagnostics_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue_v3/v3_diagnostics_summary.json), [path_b_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/path_b_summary.json), [dev_tournament.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/dev_tournament.csv), [hostile_peer_review.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md).

---

## 1. Classification Summary (72 Cataloged Entries Across Section 03's 8 Statuses)

| Section 03 Classification | Count | Key Entries |
|---|---:|---|
| **`Evaluated successfully`** | **12** | `ridge_dense`, `hgb`, `CosineKNNOOD`, `PD-Base`, `EMA-Pacer`, `Pathwise-Pacer`, `TrueC-PD / OnlineLabel / LP`, `BiCaR-Shared`, `EWMA-PM`, `Receipt-Scalar`, `Receipt-IO`, `EFRA-Shared` |
| **`Evaluated unsuccessfully`** | **16** | `OSPR-PriorShrink`, `Hull-Pruned-PD`, `train_p99_guard & k_pad`, `RunningAvg-PM`, `Agg-FS-PerModel`, `Agg-FS-Global`, `Agg-Equal-Log`, `Agg-Equal-Arith`, `Agg-Hedge-Global`, `Agg-DiscHedge-g97`, `Agg-FS-a03-e4`, `EWMA-BA-Explore`, `Agg-FS-PM+Explore`, Explore variants (`4x`), `EWMA-Periodic40`, `EWMA-FixedEps02` |
| **`Investigated inadequately`** | **9** | `ridge_sparse`, `MahalanobisOOD`, `EnsembleVarOOD`, `LengthOnlyOOD`, `OSPR-HardGate & OSPR-EnsVar`, `BiCaR-PerModel`, `Expl-Decoupled`, `Separate Input/Output Token Prediction`, `Factorized Token-Tariff Calibration` |
| **`Implemented but not evaluated`** | **2** | `ExAnteRoutingPredictors.predict_cost (ucb_kappa > 0)` ([predictors.py:123-130](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L123-L130)), `ExpertAggregator (floor_hedge)` ([aggregation.py:44,121-124](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py#L44)) |
| **`Failed because of implementation problems`** | **3** | `ExAnteRoutingPredictors (mlp)` (`max_iter=40` unconverged), `BiCaR-Hier-Clip` (Gauss-Seidel `75/173` leakage + `3.40x` lag + `7.5x` shrinkage), `BiCaR-UnboundedRLS` (SPD collapse `-5.89e3` min_eig) |
| **`Failed because of fundamental limitations`** | **3** | `Static-Lambda` (KKT Theorem 1), `EnforceHardCap` (Proposition 5 tail impossibility), `Joseph-Unreg-RLS` (unregularized forgetting windup without PE) |
| **`Scientifically redundant`** | **4** | `BiCaR-Hier` (with `BiCaR-Hier-Clip`), `Chol-Reg-RLS` (with forward-Gram), `EWMA-PM-Stale985` (with `EWMA-PM`), `Agg-FS-3Exp & Agg-DiscHedge-3Exp` |
| **`Never investigated`** | **23** | Phase I Families A (`10`), B (`6`), C (`5`), and E (`2`: `ACI-QuantileGuard`, `Margin-Weighted Calibration`) |
| **Total** | **72** | — |

---

## 2. Code Audit Catches (Unverified / Dormant Components)

1. **`ExAnteRoutingPredictors.predict_cost(ucb_kappa > 0)` ([predictors.py:123-130](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L123-L130)):** Implements `exp(logC_hat + ucb_kappa * self.cost_log_std[None, :]) - eps_cost`, yet `ucb_kappa > 0.0` was **never called or evaluated** anywhere in `experiments/`, `rescue/`, `rescue_v3/`, or `path_b/`. Status: **`Implemented but not evaluated`**.
2. **`ExAnteRoutingPredictors(backbone="mlp")` ([predictors.py:54-63](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L54-L63)):** Hardcodes `max_iter=40` in `MLPRegressor((128, 64), alpha=1e-2, max_iter=40, early_stopping=True)`. In Suite B4 (`ablations_robustness.py`), this terminated unconverged (`MBPP +0.10 pp`, `RAGBench +0.08 pp`); the War Room rerun (`warroom_resolutions.json`) showed convergence requires `76–110` iterations (`MBPP +0.23 pp`, `RAGBench -0.21 pp`), yet `predictors.py` was never updated and `mlp` was never evaluated in Rescue or Path B. Status: **`Failed because of implementation problems`**.
3. **`ExpertAggregator(rule="floor_hedge")` ([aggregation.py:44,121-124](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py#L44)):** Fully implemented in Path B's aggregator class but never included in `run_dev_tournament.py` or `run_final_evaluation.py`. Status: **`Implemented but not evaluated`**.
4. **`PB4D_FusionBench_PartialTest` Token Omission ([run_final_evaluation.py:623,667](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/experiments/run_final_evaluation.py#L623)):** Loads `fb_in, fb_out, fb_pin, fb_pout` at line 623 but fails to pass them into `eval_methods`, omitting `Receipt-Scalar` and `Receipt-IO` on `PB4D`.

---

## 3. Complete Registry Table: Existing Codebase Methods (47 Entries)

| Method | Category | Classification | Key Config & Datasets | Empirical Performance & Cost | Failure Mechanism / Remaining Opportunity |
|---|---|---|---|---|---|
| `ExAnteRoutingPredictors (ridge_dense)` | Predictor | **`Evaluated successfully`** | `Ridge(10.0)` on 58-dim `dense`, Duan smearing; All 6 benchmarks | `0.224 ms/q` inf (`1.69–3.04 ms/q` E2E); `BiCaR-Shared` wins S1 `+0.225 pp`, FB `+0.223 pp` | Linear bias leaves `79.4% %Q` (RB); heavy-tail `SqUSD` error in top-1% (`68–79%`) |
| `ExAnteRoutingPredictors (hgb)` | Predictor | **`Evaluated successfully`** | `HistGBR(80, depth=5, lr=0.08, l2=1.0)`; SPROUT, RB, FB, AB, QA | `49.23 ms/q` inf (`52.04 ms/q` E2E); cuts RB residual var `-56.2%`; collapses FB LODO headroom (`TrueC +0.195 pp` NS) | `squared_error` + Duan smearing still tail-sensitive (`80–89%` top-1% `SqUSD`); small-sample AB dev `R2=0.151` |
| `ExAnteRoutingPredictors (ridge_sparse)` | Predictor | **`Investigated inadequately`** | `Ridge(3.0)` on `[TF-IDF 15k \| 0.25*surf]`; Stage F MuSR & ARC only | Stage F dev pilot: `cost_log_r2_id=0.526` SPROUT, `0.908` RB; `q_r2_ood=-0.71 / -0.48` | Dropped before Main/Rescue/Path B; test sparse `ElasticNet`/`Lasso`/`Huber` |
| `ExAnteRoutingPredictors (mlp)` | Predictor | **`Failed because of implementation problems`** | `MLPRegressor((128,64), max_iter=40)`; Suite B4 (MBPP, RAGBench) + War Room | Unconverged: `+0.10 / +0.08 pp`; Converged (`max_iter=200`): `+0.23 / -0.21 pp`, `~32 s/fold` | `max_iter=40` stops before cost convergence (`76–110` iters); never fixed in `src/` |
| `ExAnteRoutingPredictors.predict_cost (ucb_kappa > 0)` | Predictor / Tail | **`Implemented but not evaluated`** | `exp(logC_hat + ucb_kappa * cost_log_std)`; Never invoked | Unknown (`0` runs) | Homoscedastic global std; benchmark against `ACI-QuantileGuard` |
| `CosineKNNOOD` | OOD Detector | **`Evaluated successfully`** | `k=15` L2-SVD bank `<=8000`; Stage F + Suite A | AUROC `0.6818` RB:ARC, `0.1716` SP:MuSR | Fails length-only shifts; OOD detection alone does not solve cost calibration |
| `MahalanobisOOD` | OOD Detector | **`Investigated inadequately`** | Ledoit-Wolf on `dense`; Stage F only | AUROC `0.8896` SP:MuSR, `0.3867` RB:ARC | Never evaluated in online routing or full 10 LODO folds |
| `EnsembleVarOOD` | OOD Detector | **`Investigated inadequately`** | `n_ensemble=5` bootstrap gain std; Stage F only | AUROC `0.4011` SP:MuSR, `0.5436` RB:ARC | Near-random OOD discrimination |
| `LengthOnlyOOD` | OOD Detector | **`Investigated inadequately`** | Standardized `\|log1p(char_len)-mu\|`; Stage F only | AUROC `0.9973` SP:MuSR, `0.0726` RB:ARC | Collapses when OOD prompts match/under-shoot ID length |
| `OSPR-PriorShrink (smooth_dist)` | OOD Guard | **`Evaluated unsuccessfully`** | `tau=1.5` shrink toward `prior_q_mean`; Stage F + Suite A | RB:MBPP `0.5825` vs `PD 0.6353` (`-5.28 pp`) | Destroys informative OOD quality differences |
| `OSPR-HardGate & OSPR-EnsVar` | OOD Guard | **`Investigated inadequately`** | `hard_gate (0.5)`, `ens_var (2.0)`; Stage F only | RB:ARC `0.5922 / 0.5641` vs `PD 0.5925` | Never evaluated in Suite A; inherits OSPR flaw |
| `PD-Base` | Base Pacer | **`Evaluated successfully`** | Normalized primal-dual `eta=0.02`; All suites | `0.051 ms/q`; S1 Ridge `0.7288`, PB4B Ridge `0.3401`, AB `0.9383` | Scalar $\lambda_t$ blind to heterogeneous shifts (KKT Theorem 1) |
| `EMA-Pacer` | Base Pacer | **`Evaluated successfully`** | EMA cost-excess `ema_beta=0.10, eta=0.05`; Main + Suite D | `0.050 ms/q`; compatible plug-in pacer in Main Suites | Same KKT Theorem 1 scalar blindness without calibration |
| `Pathwise-Pacer` | Base Pacer | **`Evaluated successfully`** | `(target_b / b_rem)^1.5, eta=0.02`; Main + Suite D | `0.065 ms/q`; `max B/b=1.0782` on SPROUT S1 (with Hier) | Exponent `1.5` increases late-stream tail risk |
| `Static-Lambda` | Offline Dual | **`Failed because of fundamental limitations`** | Val bisection fixed $\lambda^*$; Main + Diag 2 (`16,320` rows) | `0.009 ms/q`; S1 Ridge `0.6764` (`-5.24 pp`, `23.68%` fallback) | KKT impossibility (Theorem 1 / Prop. 1) under OOD shift |
| `Hull-Pruned-PD` | Portfolio | **`Evaluated unsuccessfully`** | Global Upper Convex Hull on ID_train; Suite A | RB:MBPP `0.5594` (`11->4` models) vs `PD 0.6353` (`-7.59 pp`) | Discards domain specialists below global average hull |
| `EnforceHardCap` | Tail Guard | **`Failed because of fundamental limitations`** | Reserve check + `c_eff <= 1.15*max_aff`; All suites | AB `max_br=1.6860` (`4.69% > 1.10`), S2B `1.1056` | Proposition 5: deterministic ex-ante caps impossible without `max_tokens` |
| `train_p99_guard & k_pad` | Tail Guard | **`Evaluated unsuccessfully`** | Static train p99 / `2x,4x` padding; Diag 5 & PB3 | PB3 AB `max_br=1.2879` (`2.78% > 1.10`), quality `-0.4` to `-0.5 pp` | Static quantile hurts benign quality yet misses extreme tails |
| `TrueC-PD / OnlineLabel / LP` | Oracles | **`Evaluated successfully`** | Realized `C_true` / online `Q_true` / 1D LP; All suites | `TrueC`: S1 `+1.03 pp`, PB4 `+4.75 pp`, FB HGB `+0.195 pp` (NS) | Upper-bound diagnostics only |
| `BiCaR-Shared` | Calibrator | **`Evaluated successfully`** | 19-dim forward-Gram Ridge `gamma=0.992, reg=30`; All suites | `0.109 ms/q`; S1 `+0.225 pp` (`p=0.027`), FB Ridge `+0.223 pp` (`8/8`) | Averages across arms (loses S2B `+0.11 pp` NS, `FB:mbpp -0.177 pp`) |
| `BiCaR-PerModel` | Calibrator | **`Investigated inadequately`** | 2-dim per-arm Gram `gamma=0.985, reg=15`; Suite A & D only | `0.101 ms/q`; MBPP `0.6376` (`+0.23 pp`) | Slow/over-regularized; replaced by `EWMA-PM` before Rescue |
| `BiCaR-Hier` | Calibrator | **`Scientifically redundant`** | Unclipped coupled Gauss-Seidel; Main & Rescue (`3,255` pairs) | `<0.003 pp` diff vs `Hier-Clip` (`90–100%` exact `0.00000` ties) | Empirical duplicate of `Hier-Clip` without Prop. 4 clip closure |
| `BiCaR-Hier-Clip` | Calibrator | **`Failed because of implementation problems`** | Clipped Gauss-Seidel `gamma_sh=0.992, reg_sh=30, gamma_m=0.985, reg_m=15`; Rescue & PB | `0.220 ms/q`; loses to `EWMA-PM` on `8/9` shocks (`-0.123 pp, p=0.0117`) & `5/5` S2B (`-0.193 pp`) | `75/173` shared-intercept leakage + `3.40x` lag + `7.5x` shrinkage + wall/event mismatch |
| `EWMA-PM` | Calibrator | **`Evaluated successfully`** | Scalar EWMA `gamma=0.95, reg=2.0`; Rescue & PB | `0.071 ms/q` (`78 KB`); `5/5` S2B, `8/9` shocks, `PB4B +3.76 pp`, `FB:mbpp +1.33 pp` | Misses `%Q` prompt shifts (`S1 -0.076 pp`), outlier-sensitive, event-stale, cut-blind |
| `RunningAvg-PM` | Calibrator | **`Evaluated unsuccessfully`** | Cumulative arithmetic mean; Rescue Suites 1–4 | S1 Ridge `0.7284` (`-0.040 pp`, `p=0.770`) | Infinite memory cannot track mid-stream tariff shifts |
| `Receipt-Scalar` | Token Cal. | **`Evaluated successfully`** | Receipt ratio EWMA `g_rc=0.60`; S2A/PB2, PB4B | `0.8387` PB2 (beats all cost-only), `0.3790` PB4B, `107.3` hike steps | Requires tokens + `p_0`; scalar assumption misses asymmetric hikes |
| `Receipt-IO` | Token Cal. | **`Evaluated successfully`** | 2x2 `(p_in, p_out)` RLS `g_io=0.70`; S2A/PB2, PB4B | `0.8388` PB2, `max B/b=1.0196` S2A (`0% > 2%`) | Duan smearing inflates `out_tok_hat` `1.37x–1.89x`; omitted in PB4D |
| `BiCaR-UnboundedRLS` | Ablation | **`Failed because of implementation problems`** | Textbook `P /= gamma`; Suite A, PB1 T=5000, Diag 6 | `-2.45` to `-13.78 pp` collapse at `T=5000–6000`, `min_eig=-5.89e3`, `14` overflows | Covariance windup & float64 loss of SPD along dormant features |
| `Joseph-Unreg-RLS` | Ablation | **`Failed because of fundamental limitations`** | Symmetrized Joseph RLS without prior reg; Diag 6 | `max_eig=1.246e15`, `min_eig=-3.54e2`, `||w_sh||=76,655` at `T=6000` | Unregularized forgetting fundamentally winds up without PE |
| `Chol-Reg-RLS` | Ablation | **`Scientifically redundant`** | Cholesky-solved regularized RLS every step; Diag 6 | `0.66537` vs `Hier-Clip 0.66508` at `T=6000` | Algebraically identical to forward-Gram solve |
| `Expl-Decoupled` | Diagnostic | **`Investigated inadequately`** | Zero-intercept `w_sh` + `EWMA-PM` (`0.95, 2.0`); Quarantined Module D only | S2B `+1.084 pp`, MBPP `+1.250 pp`, **Chinese-Eval `+0.018 pp`** (vs Shared `+0.511 pp`) | Quarantined diagnostic; fast `w_m` absorbs shared shifts on `Chinese-Eval` |
| `EFRA-Shared` | Calibrator | **`Evaluated successfully`** | Salgado (1988) EFRA (`beta=0.002, delta=0.005`); Path B Dev, PB1, PB2, PB4 | `0.269 ms/q`; beats `Agg-FS-PM` on PB1 non-dev Ridge (`+0.211` vs `+0.111 pp`) & `T=5000` (`0.6399`) | Pooled vector fails single-model tariff shocks (`PB2=0.8122`) |
| `EWMA-PM-Stale985` | Calibrator | **`Scientifically redundant`** | `EwmaPmExpert(stale_gamma=0.985)` no probes; Dev Tournament | `0.76643` vs `EWMA-PM 0.76644` | Identical without probes |
| `Agg-FS-PerModel` | Aggregator | **`Evaluated unsuccessfully`** | Per-model Fixed-Share (`alpha=0.02, eta_w=2.0`); Dev & PB1–PB5 | `0.664 ms/q` (`9.33x` EWMA); PB4 vs PD `p_holm=0.048`, **vs EWMA `p=0.967` (`19/46`)**, PB1 non-dev vs Shared `-0.109 pp` (`p=0.049`) | Residual MAE vs decision-boundary mismatch, per-arm weight inertia, `9.33x` latency |
| `Agg-FS-Global` | Aggregator | **`Evaluated unsuccessfully`** | Global Fixed-Share (`alpha=0.02, eta_w=2.0`); Dev & PB1–PB5 | `0.278 ms/q`; within `0.007–0.04 pp` of FS-PM (`p>0.23`), PB4 `p_holm=0.335`, vs EWMA `p=0.928` | Global weight cannot isolate single-arm shocks |
| `Agg-Equal-Log` | Aggregator | **`Evaluated unsuccessfully`** | 50/50 geometric mean in log-space; Dev & PB1–PB5 | `0.193 ms/q`; PB4 `p_holm=0.0268` vs PD (`+1.11 pp`), yet vs EWMA `p=0.897`, hike recov `455.7` steps | Permanent 50% specialist dilution |
| `Agg-Equal-Arith` | Aggregator | **`Evaluated unsuccessfully`** | 50/50 arithmetic mean; Dev Tournament | `0.7656` vs `Agg-Equal-Log 0.7669` | Violates multiplicative log-cost structure |
| `Agg-Hedge-Global` | Aggregator | **`Evaluated unsuccessfully`** | Standard Hedge (`alpha=0`); Dev Tournament | `0.7665` dev post-Q | Weight lock-in slows shift recovery |
| `Agg-DiscHedge-g97` | Aggregator | **`Evaluated unsuccessfully`** | Discounted Hedge (`gamma_w=0.97`); Dev Tournament | `0.7671` dev post-Q | Dominated by `Agg-FS-PerModel` |
| `Agg-FS-a03-e4` | Aggregator | **`Evaluated unsuccessfully`** | Global FS (`alpha=0.03, eta_w=4.0`); Dev Tournament | `0.7671` dev post-Q (`-0.225 pp` Combined) | Over-reactive step `eta_w=4.0` |
| `Agg-FS-3Exp & Agg-DiscHedge-3Exp` | Aggregator | **`Scientifically redundant`** | 3 experts (+ `IdentityExpert`); Dev Tournament | `0.7677 / 0.7670` dev post-Q | Weight dilution vs 2 experts |
| `ExpertAggregator (floor_hedge)` | Aggregator | **`Implemented but not evaluated`** | `rule='floor_hedge'` (`w_floor=0.02`); Code only | Unknown (`0` runs) | Written in `aggregation.py:121`, never called |
| `EWMA-BA-Explore` | Exploration | **`Evaluated unsuccessfully`** | `StaleArmExplorer` (`stale_thr=100, cap=12, min_q=0.03`); Dev & PB1–PB5 | `0.176 ms/q`; degrades EWMA on PB2 NonDev (`-0.133 pp`), PB1 (`-0.091 pp`), slower PB4 cut (`323` vs `307`) | Non-cut probe misallocation tax (`1.1–2.3%` of B) |
| `Agg-FS-PM+Explore` | Explore+Agg | **`Evaluated unsuccessfully`** | `Agg-FS-PerModel` + `StaleArmExplorer`; Dev & PB1–PB5 | `0.553 ms/q`; strictly worse than passive `Agg-FS-PM` on PB1 (`-0.130 pp, p=0.027`), PB2 (`-0.116`), PB4 (`-0.082`), `4/4` PB5 Pareto | `2.5%` probe budget tax on non-cut streams (`-0.67 pp` Combined, `-0.46 pp` Hikes dev) |
| `BA-Explore Variants (4x)` | Exploration | **`Evaluated unsuccessfully`** | `DiscHedge-BA`, `FS-3Exp-BA`, `Shared-BA`, `EWMA-BA-NoDecay`; Dev only | `0.7644–0.7669` dev post-Q (below passive `Agg-FS-PM`) | Same non-cut probe tax |
| `EWMA-Periodic40` | Exploration | **`Evaluated unsuccessfully`** | Probe stalest arm every 40 steps; Dev & PB Sec 21 | `24.3` cut delay, `0.7630` dev post-Q (`-0.34 pp`) | Spends `12.75%` of budget $B$ on probes |
| `EWMA-FixedEps02` | Exploration | **`Evaluated unsuccessfully`** | Uniform random probe `eps=0.02`; Dev only | `0.7628` dev post-Q, `248.9` cut delay | Misses rare frontier arms; `2.23%` tax |

---

## 4. Phase I Families A–E Candidates (25 Entries)

| Family | Candidate | Classification | Target Failure Mode & Opportunity |
|---|---|---|---|
| **A: Ex-Ante Predictors** | `Huber` | **`Never investigated`** | Bounds heavy-tail leverage (`68–89%` top-1% SqUSD error) on linear log-cost/token fits |
| **A: Ex-Ante Predictors** | `ElasticNet` | **`Never investigated`** | Regularized L1+L2 linear fit on sparse/dense prompt features |
| **A: Ex-Ante Predictors** | `Lasso` | **`Never investigated`** | Sparse L1 feature selection for cost/token drivers |
| **A: Ex-Ante Predictors** | `GammaGLM` | **`Never investigated`** | Log-link Gamma GLM estimates $\mathbb{E}[C\mid x]$ directly without `1.37x–1.89x` Duan-smearing inflation |
| **A: Ex-Ante Predictors** | `TweedieGLM` | **`Never investigated`** | Power $p \in (1,2)$ log-link GLM handles zero-inflated reasoning/output tokens cleanly |
| **A: Ex-Ante Predictors** | `QuantileLinear` | **`Never investigated`** | Median (`q=0.50`) resists heavy tails; upper quantiles (`0.90/0.95`) estimate heteroscedastic tail risk |
| **A: Ex-Ante Predictors** | `Spline+Ridge` | **`Never investigated`** | Captures non-linear prompt-length curvature (like `HistGBR`) at sub-millisecond Ridge CPU speed |
| **A: Ex-Ante Predictors** | `ExtraTrees` | **`Never investigated`** | Variance-reduced randomized trees for non-linear cost & leaf-quantile prediction |
| **A: Ex-Ante Predictors** | `RandomForest` | **`Never investigated`** | Bagged trees for non-linear cost & empirical out-of-bag quantile estimates |
| **A: Ex-Ante Predictors** | `HistGBR-Gamma/MAE/Quantile` | **`Never investigated`** | Non-L2 loss trees eliminate squared-error tail sensitivity & Duan smearing while retaining curvature |
| **B: Online Calibrators** | `Online-SGD-Sq` | **`Never investigated`** | $O(p)$ first-order contextual baseline vs $O(p^2)$ `BiCaR-Shared` |
| **B: Online Calibrators** | `Online-SGD-Huber` | **`Never investigated`** | $O(p)$ Huberized gradient prevents heavy-tail spikes from corrupting contextual weights |
| **B: Online Calibrators** | `Online-PA` | **`Never investigated`** | $\epsilon$-insensitive passive-aggressive updates ignore minor routine noise |
| **B: Online Calibrators** | `NLMS` | **`Never investigated`** | Feature-norm normalized LMS avoids Gram inversion while keeping scale invariance |
| **B: Online Calibrators** | `SlidingWindow-Ridge` | **`Never investigated`** | Finite-window contextual ridge forgets burst shifts cleanly after $W$ steps |
| **B: Online Calibrators** | `SlidingWindow-Median-PM` | **`Never investigated`** | Per-arm window median has 50% breakdown point against reasoning spikes and zero stale drag after $W$ hits |
| **C: Drift & Robust EWMA** | `Adaptive-EWMA` | **`Never investigated`** | Dynamically lowers $\gamma$ on detected drift and raises $\gamma$ in stationary regimes (resolves `Expl-Decoupled` trade-off) |
| **C: Drift & Robust EWMA** | `CUSUM` | **`Never investigated`** | Sequential change-point detector triggers immediate arm reset upon tariff shifts |
| **C: Drift & Robust EWMA** | `Page-Hinkley` | **`Never investigated`** | Drift detector sensitive to gradual tariff ramps as well as abrupt steps |
| **C: Drift & Robust EWMA** | `Huber-EWMA` | **`Never investigated`** | Winsorizes/Huberizes per-step log-cost residuals before EWMA to suppress AutoBench/SPROUT reasoning spikes |
| **C: Drift & Robust EWMA** | `Robust-CUSUM` | **`Never investigated`** | Huberized CUSUM prevents single outlier prompts from firing false tariff resets |
| **D: Token-Factored** | `Separate Input/Output Token Prediction` | **`Investigated inadequately`** | Only partially tested inside S2A `Receipt-IO` via Duan-inflated Ridge (`1.37x–1.89x`); dev101 shows $R^2(\text{in\_tok}) = 0.97$ vs $R^2(\text{out\_tok}) = 0.28–0.32$ |
| **D: Token-Factored** | `Factorized Token-Tariff Calibration` | **`Investigated inadequately`** | Tested only via `Receipt-IO` (`g_io=0.70`) on S2A/PB4B (omitted on PB4D); needs robust token predictors + adaptive tariff tracking |
| **E: Guards & Margins** | `ACI-QuantileGuard` | **`Never investigated`** | Adaptive Conformal Inference tracks realized cost-ratio quantiles online to prevent `1.69x` tail overruns without taxing benign streams |
| **E: Guards & Margins** | `Margin-Weighted Calibration` | **`Never investigated`** | Weights online updates toward boundary queries (`62%–100%` of quality loss vs `TrueC-PD`) rather than unweighted MAE |
