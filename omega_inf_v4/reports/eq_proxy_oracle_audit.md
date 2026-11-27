# Line-by-Line & Counterfactual Audit of `E_Q_Proxy` (`omega_inf_v4`)

**Auditor:** `claim-auditor` (Div A/B Roles 02, 05, 08, 14)  
**Audit Date:** `2026-11-27`  
**Target Audited:** `fit_oof_eq_proxy` and `prepare_dev_dataset` in [exp_d1_oracle_headroom.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d1_oracle_headroom.py#L135-L241) and [d1_oracle_headroom_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d1_oracle_headroom_report.md).  
**Primary Verdict:** **`E_Q_Proxy` MUST BE RETRACTED AS A DEPLOYABLE OR ZERO-SHOT QUALITY ESTIMATE AND PRESERVED STRICTLY AS `[ORACLE: Target-Domain Pooled]`.** Across the 36 D1 Pareto curves, **`68.5%` (`+1.4029 pp` out of `+2.0466 pp`) of `E_Q_Proxy`'s matched-spend Pareto gain comes from target-domain accuracy leakage**, and **`93.4%–118.1%` of the headline unseen-domain gains (`+8.08 pp` `FusionBench` LODO/Combined, `+4.03 pp` `RouterBench` LODO/Combined) vanish or turn negative under strict train-only fitting**.

---

## 1. Line-by-Line Code Forensics (`exp_d1_oracle_headroom.py`)

In [exp_d1_oracle_headroom.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d1_oracle_headroom.py), the `v3` D1 script constructs `E_Q_Proxy` via `prepare_dev_dataset` (lines `493–500`) calling `fit_oof_eq_proxy` (lines `135–241`):

1. **Lines `495–496` — Target-Split Pooling (`pool_idx`):**
   ```python
   pool_idx = np.concatenate([tr, va, te, ood]) if len(ood) > 0 else np.concatenate([tr, va, te])
   eq_full = fit_oof_eq_proxy(ds.prompts, ds.domains, ds.subdatasets, ds.Q, pool_idx, n_splits=3, seed=sp_seed)
   ```
   - Rather than fitting on `tr` (`id_train`) alone, `L495` concatenates **`tr` + `va` + `te` (ID evaluation stream) + `ood` (held-out LODO target domain)** into a single pool (`pool_idx`) and passes the full label matrix `ds.Q` into `fit_oof_eq_proxy`.
   - Under LODO (`SPROUT:RAGBench`, `RouterBench:MBPP`, `FusionBench:math`), `ood` belongs to a domain with **zero representation** in `tr` and `va`.

2. **Lines `158–185` — Transductive Feature, Vocabulary & Target-Domain Encoding on `pool_idx`:**
   - `L159`: `StandardScaler().fit_transform(surf_raw)` fits prompt surface scalers across `pool_idx` (`tr + va + te + ood`).
   - `L160–170`: `OneHotEncoder` fits `D_all` (`domains[pool_idx]`) and `S_all` (`subdatasets[pool_idx]`), and builds domain × surface interaction terms `inter_all` (`L170`). Crucially, this creates dedicated one-hot indicator columns for the **held-out LODO target domain** (`RAGBench`, `MBPP`, `math`) and its subdatasets!
   - `L173–176`: `TfidfVectorizer` (`max_features = 4000/8000`) and `TruncatedSVD` (`24/48` dims) are fit transductively on `prompts[pool_idx]`, exposing `te` and `ood` n-gram statistics.

3. **Lines `187–225` — Cross-Split Random `KFold` Shuffling & Target-Domain Accuracy Leakage:**
   - `L187`: `kf = KFold(n_splits=min(n_splits, max(2, n_pool // 15)), shuffle=True, random_state=seed)` randomly shuffles `pool_idx` across `tr`, `va`, `te`, and `ood`.
   - `L197–215`: For every validation index `va_loc` (including `te` and `ood` queries!), `tr_loc` contains **~2/3 of `te` and ~2/3 of `ood` along with their true ground-truth accuracy labels `Q_pool[tr_loc]`**. Both `Ridge(X_sp_all[tr_loc], Q_pool[tr_loc])` (which includes `D_all`, `S_all`, `inter_all`) and per-model `HistGradientBoostingRegressor(X_dn_all[tr_loc], Q_pool[tr_loc, j])` directly learn the **target OOD domain's per-model accuracy intercepts** from `Q[ood]`!
   - `L216–225` (`dom_means` Explicit Target-Domain Mean Leakage):
     ```python
     for dom_val in np.unique(dom_tr):
         mask_d = dom_tr == dom_val
         cnt_d = float(mask_d.sum())
         dom_means[dom_val] = (Q_pool[tr_loc][mask_d].sum(axis=0) + 5.0 * glob_mean) / (cnt_d + 5.0)
     for i_loc, dv in enumerate(dom_va):
         oof_dom[va_loc[i_loc]] = dom_means.get(dv, glob_mean)
     ```
     When predicting `EQ_oo` for an unseen LODO query `i in ood`, `dom_means[dv]` is literally the shrunk empirical accuracy of all `M` models computed on **~2/3 of the target OOD domain (`2/3 * N_ood` labelled target-domain queries)**!

4. **Lines `228–237` — Global Blend Weight Optimization Over `Q_pool`:**
   - Inverse-MSE-squared weights across `(oof_ridge, oof_hgb, oof_dom)` are computed using `Q_pool[:, j]` across the entire pooled set `[tr, va, te, ood]`, using `te` and `ood` labels to weight the target-domain mean model `oof_dom` heavily wherever OOD shift is large.

---

## 2. Exact Counterfactual Quantification: Leakage vs. Genuine Feature Generalization

To quantify **exactly** how much of `E_Q_Proxy`'s reported `+2.05 pp` overall (`+8.08 pp` `FusionBench` LODO/Combined, `+4.03 pp` `RouterBench` LODO/Combined, `+1.63 pp` `SPROUT` LODO/Combined) came from target-domain accuracy leakage versus genuine train-only feature capacity, we ran the exact `exp_d1_oracle_headroom.py` 5-dataset, 36-curve, 376-stream pipeline comparing three nested variants of the identical `(TF-IDF + SVD + Surface + Domain/Subdataset + Ridge + HistGBR + DomainPrior)` architecture:

1. **`EQ_Leaky` (Exact `v3` `L495-496`):** `fit_oof_eq_proxy` on `pool_idx = [tr, va, te, ood]` via 3-fold random CV.
2. **`EQ_IDPool` (ID-Only Pool, OOD Leakage Removed):** `fit_oof_eq_proxy` on `pool_idx = [tr, va, te]` (excluding `ood`; OOD predictions come from `TrainOnly`), isolating **OOD target-domain leakage** (`EQ_Leaky - EQ_IDPool`).
3. **`EQ_TrainOnly` (Strict Train-Only, Zero Leakage):** All scalers, encoders, TF-IDF, SVD, Ridge, HistGBR, `dom_means`, and 3-fold OOF inverse-MSE blend weights `W` fit **strictly on `tr` (`id_train`)**, predicting `va`, `te`, and `ood` zero-shot. This isolates **genuine train-only feature generalization** (`EQ_TrainOnly - PD-Base`) and **ID `te`/`va` in-pool leakage** (`EQ_IDPool - EQ_TrainOnly`).

### 2.1 MSE Comparison (`Q_hat` vs. `EQ_Leaky` vs. `EQ_IDPool` vs. `EQ_TrainOnly`)

| Dataset | Backbone | ID `Q_hat` MSE | ID `EQ_Leaky` MSE | ID `EQ_IDPool` MSE | ID `EQ_TrainOnly` MSE | OOD `Q_hat` MSE | OOD `EQ_Leaky` MSE | OOD `EQ_TrainOnly` MSE | OOD MSE Change (`Leaky` vs `TrainOnly`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SPROUT` (`RAGBench`) | `ridge_dense` | `0.1349` | `0.1292` | `0.1291` | `0.1292` | `0.1540` | **`0.0692`** | **`0.1500`** | `55.0%` claimed drop collapses to **`2.6%`** |
| `SPROUT` (`RAGBench`) | `hgb` | `0.1301` | `0.1292` | `0.1291` | `0.1292` | **`0.1227`** | **`0.0692`** | **`0.1500`** | TrainOnly is **`-22.2%` WORSE** than `hgb` `Q_hat` |
| `RouterBench` (`MBPP`) | `ridge_dense` | `0.1536` | `0.1532` | `0.1532` | `0.1528` | `0.2477` | `0.2302` | `0.2440` | `7.1%` claimed drop collapses to **`1.5%`** |
| `RouterBench` (`MBPP`) | `hgb` | `0.1530` | `0.1532` | `0.1532` | `0.1528` | `0.2521` | `0.2302` | `0.2440` | `8.7%` claimed drop collapses to **`3.2%`** |
| `AutoBench_Dev25` | `ridge_dense` | `0.0061` | `0.0060` | `0.0060` | `0.0058` | — | — | — | ID-only (`0.0060 -> 0.0058`) |
| `AutoBench_Dev25` | `hgb` | `0.0067` | `0.0060` | `0.0060` | `0.0058` | — | — | — | ID-only (`0.0060 -> 0.0058`) |
| `Frontier_Dev25` | `ridge_dense` | `0.1514` | `0.1431` | `0.1431` | `0.1431` | — | — | — | ID-only (`5.5%` genuine ID MSE gain) |
| `Frontier_Dev25` | `hgb` | `0.1486` | `0.1431` | `0.1431` | `0.1431` | — | — | — | ID-only (`3.7%` genuine ID MSE gain) |
| `FusionBench` (`math`) | `ridge_dense` | `0.1744` | `0.1671` | `0.1662` | `0.1661` | `0.2243` | **`0.1608`** | **`0.2547`** | TrainOnly is **`-13.6%` WORSE** than `ridge` `Q_hat` |
| `FusionBench` (`math`) | `hgb` | `0.1729` | `0.1671` | `0.1662` | `0.1661` | `0.2487` | **`0.1608`** | **`0.2547`** | TrainOnly is **`-2.4%` WORSE** than `hgb` `Q_hat` |

**Key MSE Finding:** On ID test splits (`te`), the higher-capacity `TF-IDF + SVD + Surface + HGB/Ridge` architecture generalizes legitimately (`MSE` drops cleanly on `SPROUT`, `Frontier_Dev25`, `FusionBench ID`, `AutoBench_Dev25`, matching `EQ_Leaky` ID MSE). **On OOD (`RAGBench`, `MBPP`, `math`), the dramatic `28%–55%` MSE reductions reported in `d1_oracle_headroom_report.md` §2 were 100% leakage artifacts**: without target-domain labels, `E_Q_Proxy_TrainOnly` OOD MSE jumps from `0.0692 -> 0.1500` on `SPROUT` (worse than `hgb` `0.1227`) and from `0.1608 -> 0.2547` on `FusionBench` (worse than both `ridge_dense` `0.2243` and `hgb` `0.2487`)!

### 2.2 Matched-Spend Pareto Decomposition Across All 36 Curves (`pp` vs. `PD-Base`)

| Dataset | Scenario | `EQ_Leaky` (`pp`) | `EQ_IDPool` (`pp`) | `EQ_TrainOnly` (`pp`) | Total Leakage (`Leaky - TrainOnly`) | OOD Leakage (`Leaky - IDPool`) | ID Leakage (`IDPool - TrainOnly`) | % of Claim Due to Leakage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`AutoBench_Dev25`** | `ID` | `+1.2550` | `+1.2550` | `+1.0592` | `+0.1958` | `0.0000` | `+0.1958` | `15.6%` |
| **`AutoBench_Dev25`** | `Price_5x` | `+1.2888` | `+1.2888` | `+1.0365` | `+0.2523` | `0.0000` | `+0.2523` | `19.6%` |
| **`Frontier_Dev25`** | `Cut025` | `+1.1117` | `+1.1117` | `+0.8638` | `+0.2479` | `0.0000` | `+0.2479` | `22.3%` |
| **`Frontier_Dev25`** | `ID` | `+1.0897` | `+1.0897` | `+0.8699` | `+0.2198` | `0.0000` | `+0.2198` | `20.2%` |
| **`Frontier_Dev25`** | `Price_5x` | `+0.9529` | `+0.9529` | `+0.9019` | `+0.0510` | `0.0000` | `+0.0510` | `5.4%` |
| **`FusionBench`** | **`LODO` (`math`)** | **`+8.1149`** | `+0.1690` | **`+0.4054`** | **`+7.7095`** | **`+7.9459`** | `-0.2364` | **`95.0%`** |
| **`FusionBench`** | **`Combined`** | **`+8.0081`** | `-0.0445` | **`+0.5296`** | **`+7.4785`** | **`+8.0527`** | `-0.5741` | **`93.4%`** |
| **`FusionBench`** | `Cut025` | `+0.9673` | `+1.6508` | `+1.4261` | `-0.4588` | `-0.6835` | `+0.2247` | *(pooled `ood` hurt ID)* |
| **`FusionBench`** | `ID` | `+0.6142` | `+1.5187` | `+1.2230` | `-0.6088` | `-0.9045` | `+0.2957` | *(pooled `ood` hurt ID)* |
| **`FusionBench`** | `Price_5x` | `+0.5226` | `+1.3260` | `+1.0744` | `-0.5518` | `-0.8034` | `+0.2516` | *(pooled `ood` hurt ID)* |
| **`RouterBench`** | **`LODO` (`MBPP`)** | **`+3.9454`** | `-0.5132` | **`-0.5069`** | **`+4.4523`** | **`+4.4586`** | `-0.0063` | **`112.8%`** *(reverses)* |
| **`RouterBench`** | **`Combined`** | **`+4.1011`** | `-0.6171` | **`-0.7431`** | **`+4.8442`** | **`+4.7183`** | `+0.1260` | **`118.1%`** *(reverses)* |
| **`RouterBench`** | `ID` | `+0.0488` | `+0.0919` | `+0.2466` | `-0.1978` | `-0.0432` | `-0.1547` | *(small ID diff)* |
| **`SPROUT`** | **`LODO` (`RAGBench`)** | **`+1.9131`** | `+0.7132` | **`+0.7502`** | **`+1.1629`** | **`+1.1999`** | `-0.0370` | **`60.8%`** |
| **`SPROUT`** | `Combined` | `+1.3350` | `+0.8748` | `+1.0732` | `+0.2618` | `+0.4603` | `-0.1984` | `19.6%` |
| **`SPROUT`** | `Cut025` | `+0.4499` | `+0.4872` | `+0.6300` | `-0.1801` | `-0.0373` | `-0.1429` | — |
| **`SPROUT`** | `ID` | `+0.6651` | `+0.5613` | `+0.3609` | `+0.3042` | `+0.1038` | `+0.2004` | `45.7%` |
| **`SPROUT`** | `Price_5x` | `+0.4559` | `+0.8472` | `+0.3869` | `+0.0690` | `-0.3912` | `+0.4602` | `15.1%` |
| **GRAND MEAN** | **All 36 Curves** | **`+2.0466`** | **`+0.7091`** | **`+0.6438`** | **`+1.4029`** | **`+1.3376`** | **`+0.0653`** | **`68.5%`** |

*(Note: `EQ_Leaky` grand mean `+2.0466 pp` matches `d1_pareto_decomposition.csv` `+2.0489 pp` within `0.0023 pp` from `n_grid=50` vs `100` interpolation grid resolution.)*

---

## 3. Scientific & Architectural Consequences for `omega_inf_v4`

1. **Formal Retraction of Deployable Interpretation:**
   - The `v3` `D1` claims that predictable quality error is `+2.05 pp` overall and `+8.08 pp` on `FusionBench` / `+4.03 pp` on `RouterBench` under domain shift **cannot** be cited as achievable by any zero-shot deployable quality predictor (`PredQ`).
   - Across all 36 curves, **`68.5%` (`+1.4029 pp`) is target-domain accuracy leakage**, leaving **`+0.6438 pp` (`31.5%`)** as genuine train-only feature generalization (`+0.86` to `+1.43 pp` on ID `AutoBench`/`Frontier`/`FusionBench ID`, but collapsing to **`+0.41 pp`** on `FusionBench` LODO and **`-0.51` to `-0.74 pp`** on `RouterBench` LODO!).
2. **Preservation Strictly as `[ORACLE: Target-Domain Pooled]`:**
   - `E_Q_Proxy` remains informative **strictly as an upper-bound oracle** quantifying the *theoretical ceiling* if a router knew the target domain's smooth conditional expectation $E[Y \mid x, m]$ (separating prompt/domain-level predictable signal from `+15.40 pp` per-query Bernoulli outcome noise).
3. **Why `v4` Splits Quality Improvement Into Two Distinct Mechanisms:**
   - **ID / Within-Support Quality Prediction (`qual-scientist`):** Train-only predictors (`TF-IDF + SVD + Surface + calibrated Ridge/LogReg/HGB/Pairwise`) can genuinely capture **`+0.64 pp`** overall (up to `+1.0`–`+1.4 pp` on ID) without target labels.
   - **Unseen-Domain Bias (`probe-scientist`):** Zero-shot train-only models cannot bridge severe domain shifts (`FusionBench math`: `+7.71 pp` gap between target-pooled oracle and zero-shot; `RouterBench MBPP`: `+4.45 pp` gap), which **requires explicit labelled domain probes (`Few-Shot Labelled Adaptation`)**—whose net value must be evaluated after subtracting inference + annotation costs!
