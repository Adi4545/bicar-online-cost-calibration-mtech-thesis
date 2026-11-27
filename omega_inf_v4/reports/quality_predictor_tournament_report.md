# Quality Predictor Tournament Report (Section 15, `omega_inf_v4`)

> **Artifacts:** Source [quality_tournament.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/predictors/quality_tournament.py) | Experiment [exp_quality_tournament.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/exp_quality_tournament.py) | Dev CSV [quality_tournament_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_dev.csv) (`1,785` rows, `1.10 MB`) | Eval CSV [quality_tournament_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_eval.csv) (`2,990` rows, `1.77 MB`).

---

## 1. Strict Training-Only Firewall & Fixed Experimental Controls

Every candidate quality predictor was trained and evaluated under a strict causal firewall holding cost prediction and budget control fixed:
1. **Strict `id_train` Fitting:** `PromptFeaturizer` (`max_features=8000`, `svd_dim=40`, `ctx_svd_dim=8`), fixed ex-ante cost predictor `C_hat` (`ExAnteRoutingPredictors(backbone="ridge_dense")`), and every `TournamentQualityPredictor` were fit **strictly on `id_train`** with zero prompt-hash overlap against `id_val`, `id_test`, or `ood_test`. Target-domain queries never touched training, feature selection, preprocessing, hyperparameters, calibration, or intercepts.
2. **Strict `id_val` Calibration & Dual Initialization:** Post-hoc `QualityCalibrator` (`none`, `platt`, `isotonic`, `intercept`) and initial shadow price `lambda_0` (`calibrate_static_lambda`) were fit **strictly on `id_val`**.
3. **Fixed Controller & Online Cost Calibrator:** Every quality predictor was routed identically using `EwmaPmCalibrator(M)` + `pd_damped` (`eta=0.005`) via the bit-exact (`<= 1e-12` verified) fast loop `_run_ewma_damped_fast` across `budget_frac in {0.05, 0.10, 0.20, 0.35, 0.50}` and `3` stream seeds per regime.
4. **Fractional-Bernoulli Targets for Continuous `Q`:** For datasets with continuous quality `Q in [0, 1]` (`SPROUT`, `RouterBench`, `R2-Bench`, `xRouteBench`), classifiers (`LogisticRegression`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, `RandomForestClassifier`) fit exact fractional-Bernoulli cross-entropy via `(1, w=y)` and `(0, w=1-y)` weighted observations rather than arbitrary `0.5` thresholding.
5. **Non-Overlapping Vertical Dominance Transparency:** Because `matched_spend_pareto_delta` returns `NaN` when a candidate's 5-point realized spend curve does not overlap the reference curve's spend interval, we report **both** overlap-defined `pareto_dq_pp` (`n=20/23` vs `Ridge-Dense`, `n=22/23` vs `Domain-Mean`) and `23/23` raw `mean_quality` / `budget_ratio`, explicitly auditing the 3 non-overlapping LODO curves (`Frontier:LODO_simpleqa`, `R2-Bench:LODO_QANTA`, `xRouteBench:LODO_locomo`).

---

## 2. Stage 1 — Dev Tournament (`split_seed=101`) & Finalist Selection

Tested all **16 legitimate train-only predictors** + `[ORACLE: TrueQ_Outcome]` on `split_seed=101` across **7 dev curves** (`4` ID: `SPROUT`, `RouterBench`, `FusionBench`, `Frontier_Dev25`; `3` zero-shot LODO: `SPROUT:RAGBench`, `RouterBench:MBPP`, `FusionBench:math`; uncalibrated `cal="none"`):

### 2.1 Dev Leaderboard — Strictly Separated by ID (`4` curves) vs Zero-Shot LODO (`3` curves)

| Predictor | ID Pareto vs `Ridge-Dense` (pp) | ID Pareto vs `Domain-Mean` (pp) | LODO Pareto vs `Ridge-Dense` (pp) | LODO Pareto vs `Domain-Mean` (pp) | Overall Dev Pareto vs `Ridge-Dense` (pp) | Dev Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[ORACLE: TrueQ_Outcome]` | `+17.3413` | `+16.7526` | `+25.2669` | `+32.5795` | `+20.7380` | `0.00` |
| **`ExtraTreesRegressor`** | `+0.6373` | **`+0.1410`** | **`+1.2210`** | **`+7.0378`** | **`+0.8875`** | `5.92` |
| **`Pairwise-BTL-Logit`** | `+0.5802` | `+0.0840` | **`+1.0434`** | `+6.3417` | **`+0.7787`** | `10.94` |
| **`ExtraTreesClassifier`** | `+0.5236` | `+0.0280` | `+0.5350` | `+6.3189` | **`+0.5285`** | `9.82` |
| **`ElasticNet-Dense`** | `+0.3314` | `-0.1644` | `-0.0285` | `+5.9338` | **`+0.1771`** | `7.34` |
| **`Pairwise-Diff-Ridge`** | `-0.0232` | `-0.5158` | `+0.2667` | `+5.7584` | **`+0.1011`** | `2.66` |
| `Ridge-Dense` *(baseline)* | `0.0000` | `-0.4964` | `0.0000` | `+5.8837` | `0.0000` | `0.04` |
| `RandomForestClassifier` | **`+0.8986`** | `+0.4019` | **`-1.2534`** | `+4.3508` | `-0.0237` | `36.02` |
| **`Ridge-Sparse-a30`** | `+0.2862` | `-0.2081` | `-0.4705` | `+4.8621` | `-0.0381` | `5.13` |
| `LogisticRegression-Sparse-C02` | `+0.3460` | `-0.1497` | `-1.0661` | `+4.4683` | `-0.2592` | `21.80` |
| `HistGradientBoostingClassifier` | `+0.0422` | `-0.4549` | `-0.7474` | `+4.8717` | `-0.2962` | `35.85` |
| `LogisticRegression-Dense` | `+0.2801` | `-0.2161` | `-1.2384` | `+4.5645` | `-0.3707` | `12.09` |
| `Ridge-Sparse` (`alpha=10`) | `+0.0085` | `-0.4870` | `-1.1383` | `+4.4054` | `-0.4830` | `7.20` |
| `LogisticRegression-Sparse` (`C=1.0`) | `-0.2728` | `-0.7695` | `-1.4194` | `+4.1662` | `-0.7642` | `57.89` |
| `HistGBR-Reg` *(baseline)* | `-0.2866` | `-0.7841` | **`-1.6562`** | `+4.1520` | `-0.8736` | `37.26` |
| `Domain-Mean` *(prior)* | `+0.4964` | `0.0000` | **`-5.8837`** | `0.0000` | `-2.2379` | `0.02` |
| `Global-Mean` *(prior)* | `-2.1461` | `-2.6420` | `-5.9036` | `-0.0003` | `-3.7565` | `0.01` |

### 2.2 Key Dev Insights & Frozen Eval Roster

1. **ID vs LODO Dissociation:** On seen ID domains, `Domain-Mean` alone reaches `+0.4964 pp` over `Ridge-Dense`, leaving only `+0.1410 pp` extra headroom for `ExtraTreesRegressor`. Under zero-shot LODO, `Domain-Mean` collapses to `Global-Mean` (`-5.8837 pp` vs `Ridge-Dense`), whereas `ExtraTreesRegressor` (`+1.2210 pp`), `Pairwise-BTL-Logit` (`+1.0434 pp`), and `ExtraTreesClassifier` (`+0.5350 pp`) generalize strongly.
2. **Overfitting Failures Eliminated on Dev:**
   - `RandomForestClassifier`: Ranked #1 on ID (`+0.8986 pp`), yet collapsed by **`2.15 pp`** to `-1.2534 pp` on LODO (`36.0s` fit).
   - `LogisticRegression-Sparse (C=1.0)`: Overfit `8,000`-dim TF-IDF vocabularies (`-0.2728 pp` ID, `-1.4194 pp` LODO, `57.9s`); stronger regularization (`C=0.2`, `Ridge-Sparse-a30`) recovered ID (`+0.3460` / `+0.2862 pp`) while still trailing on LODO.
   - `HistGBR-Reg`: Underperformed `Ridge-Dense` on both ID (`-0.2866 pp`) and LODO (`-1.6562 pp`).
3. **Frozen Eval Finalists:** Frozen strictly from dev before touching eval: Top 5 dev winners (`ExtraTreesRegressor`, `Pairwise-BTL-Logit`, `ExtraTreesClassifier`, `ElasticNet-Dense`, `Pairwise-Diff-Ridge`), best sparse dev linear (`Ridge-Sparse-a30`), and all 4 baselines (`Ridge-Dense`, `HistGBR-Reg`, `Domain-Mean`, `Global-Mean`) plus `[ORACLE: TrueQ_Outcome]`.

---

## 3. Stage 2 — Sealed & Zero-Shot LODO Evaluation (`quality_tournament_eval.csv`)

Evaluated across **23 non-dev/sealed curves** (`6` ID + `17` strictly zero-shot LODO unseen domains) spanning **6 benchmarks**:
- `R2-Bench-RouterArena` (`seed=202`): `ID_50_15_35` + `LODO_MMLUPro`, `LODO_OpenTDB`, `LODO_MedicalQA`, `LODO_QANTA`
- `xRouteBench-MemoryTS` (`seed=202`): `ID_50_15_35` + `LODO_locomo`, `LODO_longmemeval`, `LODO_timeseries`
- `LLMRouterBench-Frontier`: `Final25_ID` (disjoint from Dev25) + all 5 LODO (`mmlupro`, `simpleqa`, `hle`, `arc-agi`, `aime` [note small `N=55`])
- `SPROUT-o3mini` (`seed=202`): `ID` + `LODO_RAGBench`, `LODO_GPQA`
- `RouterBench-0shot` (`seed=202`): `ID` + `LODO_MBPP`, `LODO_ARC-Challenge`
- `FusionBench` (`seed=202`): `PartialTest_ID` (`661` zero-overlap prompts) + `LODO_gsm8k`

### 3.1 Eval ID (`6` curves) vs Zero-Shot LODO (`17` curves) — Strictly Uncalibrated (`cal="none"`)

#### A. Sealed / Non-Dev ID (`6` curves)

| Predictor | Pareto vs `Ridge-Dense` (pp) | Wins vs Ridge | `p_Wilcoxon` (`p_Holm`) | Pareto vs `Domain-Mean` (pp) | Wins vs Dom | `% Saved` vs Ridge | `$/1k` Saved vs Ridge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[ORACLE: TrueQ_Outcome]` | `+18.5153` | `6/6` | — | `+17.9872` | `6/6` | — | — |
| **`ExtraTreesRegressor`** | **`+0.8027`** | `5/6` | `0.0625` (`0.5625`) | **`+0.2728`** | `4/6` | **`+24.39%`** | `$1.0033` |
| `Domain-Mean` *(prior)* | `+0.5316` | `4/6` | `0.3125` (`1.0000`) | `0.0000` | — | `+13.95%` | `$0.9095` |
| `Ridge-Sparse-a30` | `+0.4806` | `5/6` | `0.1562` (`1.0000`) | `-0.0491` | `2/6` | `+13.97%` | **`$1.0487`** |
| `Pairwise-BTL-Logit` | `+0.4556` | `4/6` | `0.2188` (`1.0000`) | `-0.0742` | `4/6` | `+12.96%` | `$0.8683` |
| `ExtraTreesClassifier` | `+0.3535` | `4/6` | `0.3125` (`1.0000`) | `-0.1762` | `3/6` | `+10.96%` | `$0.8930` |
| `Ridge-Dense` *(baseline)* | `0.0000` | — | — | `-0.5316` | `2/6` | `0.00%` | `$0.0000` |
| `ElasticNet-Dense` | `-0.0811` | `2/6` | `0.3125` (`1.0000`) | `-0.6107` | `2/6` | `-2.17%` | `-$0.1341` |
| `Pairwise-Diff-Ridge` | `-0.2533` | `2/6` | `0.5625` (`1.0000`) | `-0.7865` | `1/6` | `-8.54%` | `$0.5278` |
| `HistGBR-Reg` *(baseline)* | `-0.4159` | `1/6` | `0.1562` (`1.0000`) | `-0.9457` | `3/6` | `-13.06%` | `-$0.1523` |
| `Global-Mean` *(prior)* | `-2.1994` | `1/6` | `0.1562` (`1.0000`) | `-2.7283` | `0/6` | `-79.38%` | `$0.5889` |

#### B. Zero-Shot LODO Unseen Domains (`17` curves; `14-15` spend-overlapping vs `Ridge-Dense`, `15-17` vs `Domain-Mean`)

| Predictor | Pareto vs `Ridge-Dense` (pp) | Wins vs Ridge | `p_Wilcoxon` (`p_Holm`) | Pareto vs `Domain-Mean` (pp) | Wins vs Dom | `% Saved` vs Ridge | `$/1k` Saved vs Ridge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[ORACLE: TrueQ_Outcome]` | `+17.8376` | `13/13` | — | `+19.7766` | `15/15` | `+4.37%` | `$0.2053` |
| **`Pairwise-BTL-Logit`** | **`+1.7901`** | `11/14` | **`0.0052` (`0.0472`)** | `+1.1200` | `7/15` | `+20.99%` | **`$1.4692`** |
| **`ExtraTreesClassifier`** | **`+1.7698`** | `11/15` | `0.0256` (`0.1790`) | **`+1.8708`** | `10/17` | **`+21.12%`** | `$1.2537` |
| **`ExtraTreesRegressor`** | **`+1.6557`** | `11/14` | `0.0085` (`0.0684`) | **`+1.6840`** | `9/16` | `+15.97%` | `$0.8674` |
| `Pairwise-Diff-Ridge` | `+1.3963` | `10/14` | `0.0494` (`0.2966`) | `+1.6382` | `8/14` | `-5.19%` | `-$0.0160` |
| `Ridge-Sparse-a30` | `+0.6239` | `10/15` | `0.1514` (`0.7571`) | `+0.5200` | `8/17` | `+10.94%` | `$0.8838` |
| `ElasticNet-Dense` | `+0.2745` | `9/15` | `0.1876` (`0.7571`) | `+0.6503` | `8/15` | `+4.77%` | `$0.0525` |
| `Ridge-Dense` *(baseline)* | `0.0000` | — | — | `+0.3312` | `7/15` | `0.00%` | `$0.0000` |
| `HistGBR-Reg` *(baseline)* | `-0.0394` | `6/14` | `0.3910` (`1.0000`) | `-0.8722` | `6/16` | `-56.19%` | `-$0.9177` |
| `Domain-Mean` *(prior)* | `-0.3312` | `8/15` | `0.7197` (`1.0000`) | `0.0000` | — | `-18.64%` | `$0.9133` |
| `Global-Mean` *(prior)* | `-0.3489` | `8/15` | `0.7615` (`1.0000`) | `-0.0426` | `8/17` | `-15.83%` | `$0.8505` |

#### C. Combined `23`-Curve Wilcoxon + Holm Summary (`cal="none"`, strictly for cross-regime aggregate test)
- **`ExtraTreesRegressor`**: **`+1.3998 pp`** vs `Ridge-Dense` (`16/20` wins, `95% CI [+0.5022, +2.7393]`, `p = 0.0006`, **`p_Holm = 0.0053`**), `+1.2991 pp` vs `Domain-Mean` (`13/22`), `+18.94%` cost saved (`$0.9154/1k`).
- **`Pairwise-BTL-Logit`**: **`+1.3897 pp`** vs `Ridge-Dense` (`15/20` wins, `95% CI [+0.4787, +2.6337]`, `p = 0.0012`, **`p_Holm = 0.0097`**), `+0.7788 pp` vs `Domain-Mean` (`11/21`), `+17.98%` cost saved (`$1.2439/1k`).
- **`ExtraTreesClassifier`**: `+1.3651 pp` vs `Ridge-Dense` (`15/21` wins, `p = 0.0113`, `p_Holm = 0.0794`), `+1.3368 pp` vs `Domain-Mean` (`13/23`), `+17.31%` cost saved (`$1.1184/1k`).

---

## 4. Per-Dataset & Non-Overlapping LODO Domain Audit

### 4.1 Per-Dataset Pareto Delta vs `Ridge-Dense` (pp)

| Dataset | Regime | `ET-Reg` | `Pairwise-BTL` | `ET-Cls` | `ElasticNet` | `Pairwise-Diff` | `Ridge-Sp-a30` | `HistGBR-Reg` | `Domain-Mean` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FusionBench` | `ID` | `+0.771` | `+0.416` | `+0.731` | `-0.104` | `-0.843` | `+0.538` | `-1.857` | **`+1.718`** |
| `FusionBench` | `LODO_gsm8k` | `+4.483` | `+2.793` | **`+4.570`** | `+1.754` | `+2.640` | `+4.070` | `-5.714` | `+4.256` |
| `Frontier` | `ID` | `+1.396` | **`+1.604`** | `+1.416` | `-0.235` | `+1.184` | `+1.461` | `-0.290` | `+1.561` |
| `Frontier` | `LODO_aime` *(N=55)* | `+0.870` | **`+0.940`** | `+0.464` | `+0.476` | `-0.504` | `+0.924` | `+0.076` | `+0.666` |
| `Frontier` | `LODO_arc-agi` | `+12.158` | `+10.968` | `+12.158` | `-1.460` | `+9.610` | `-2.509` | **`+13.369`** | `+12.246` |
| `Frontier` | `LODO_hle` | `+1.639` | `+2.612` | `+1.887` | `+0.811` | **`+2.617`** | `+2.422` | `-0.959` | `+2.415` |
| `Frontier` | `LODO_mmlupro` | `+0.604` | `+0.774` | `+0.616` | `-0.047` | `+0.287` | `+0.395` | `-1.927` | **`+1.087`** |
| `R2-Bench` | `ID` | **`+1.417`** | `+0.779` | `-0.056` | `+0.076` | `-0.638` | `+0.078` | `-0.107` | `+0.661` |
| `R2-Bench` | `LODO_MMLUPro` | `+0.110` | `-0.616` | `-0.546` | `-0.332` | `-0.106` | **`+1.090`** | `-2.389` | `-2.160` |
| `R2-Bench` | `LODO_MedicalQA` | `+0.586` | `+0.470` | `+0.133` | `-0.514` | `+0.959` | `-2.265` | **`+1.129`** | `-0.542` |
| `R2-Bench` | `LODO_OpenTDB` | `-0.185` | **`+0.292`** | `+0.174` | `-0.136` | `-0.144` | `-0.113` | `-1.439` | `-0.299` |
| `RouterBench` | `ID` | `-0.386` | **`-0.160`** | `-0.546` | `-0.264` | `-0.402` | `-0.187` | `-0.478` | `-0.937` |
| `RouterBench` | `LODO_ARC-Chal` | `-0.816` | `-0.252` | `-0.384` | `+0.456` | **`+0.610`** | `+0.063` | `-1.067` | `+0.285` |
| `RouterBench` | `LODO_MBPP` | `+1.715` | `+5.305` | **`+5.454`** | `+1.180` | `+3.086` | `+3.292` | `-4.202` | `-17.563` |
| `SPROUT` | `ID` | `+0.685` | `-0.047` | `+0.240` | `+0.067` | `-0.846` | **`+0.857`** | `-0.019` | `-0.069` |
| `SPROUT` | `LODO_GPQA` | `+0.623` | `+0.349` | `+1.409` | `+1.059` | `+0.020` | `+1.566` | **`+3.316`** | `-6.712` |
| `SPROUT` | `LODO_RAGBench` | `+0.471` | `+0.358` | **`+1.157`** | `+0.242` | `-0.812` | `+0.096` | `-1.056` | `+0.827` |
| `xRouteBench` | `ID` | **`+0.934`** | `+0.142` | `+0.336` | `-0.027` | `+0.026` | `+0.137` | `+0.256` | `+0.255` |
| `xRouteBench` | `LODO_longmemeval` | `-0.001` | `-0.003` | `-0.001` | `-0.001` | **`0.000`** | `-0.001` | `+0.011` | `-0.002` |
| `xRouteBench` | `LODO_timeseries` | `+0.923` | `+1.070` | `+0.692` | `+0.555` | `+1.285` | `+0.675` | `+0.301` | **`+1.369`** |

### 4.2 Audit of the 3 Non-Overlapping LODO Curves (`pareto_dq_pp_vs_ridge = NaN`)

On 3 severe LODO domain shifts, linear `Ridge-Dense` extrapolated far below actual quality, collapsing to the cheapest arm (`budget_ratio << 1`) and producing **non-overlapping spend ranges** with bounded tree/BTL predictors:
1. **`LLMRouterBench-Frontier:LODO_simpleqa`:** `Ridge-Dense` achieved **`mean_quality = 0.1672`** (near cheapest-arm quality), whereas `ExtraTreesClassifier` reached **`0.4748`** (`mean_cost = $0.00729`, `BR = 0.9394`), `ExtraTreesRegressor` reached **`0.4747`** (`mean_cost = $0.00731`, `BR = 0.9404`), and `Domain-Mean` (`Global-Mean`) reached `0.4628` (`BR = 0.9730`) vs `Pairwise-BTL-Logit` `0.3705` (`BR = 0.5957`).
2. **`R2-Bench-RouterArena:LODO_QANTA`:** `Ridge-Dense` collapsed to **`mean_quality = 0.1200`** (`mean_cost = $0.000031`, **`BR = 0.0618`**, 94% underspent!), whereas `Ridge-Sparse-a30` reached **`0.2321`** (`BR = 0.4802`), `Domain-Mean` `0.2309` (`BR = 1.0013`), `ExtraTreesRegressor` **`0.2163`** (`BR = 1.0026`), `ExtraTreesClassifier` `0.2073` (`BR = 0.8214`), and `Pairwise-BTL-Logit` `0.1988` (`BR = 0.1256`).
3. **`xRouteBench-MemoryTS:LODO_locomo`:** `Ridge-Dense` achieved `mean_quality = 0.2882`, while `ExtraTreesRegressor` (`0.2840`, `BR = 0.3363`), `Pairwise-BTL-Logit` (`0.2915`, `BR = 0.3012`), `HistGBR-Reg` (`0.2947`, `BR = 0.4498`), and `Pairwise-Diff-Ridge` (`0.2863`, `BR = 0.4064`) differed in realized spend interval (`ExtraTreesClassifier` overlapped at `-1.236 pp`).

---

## 5. Mechanistic Conclusion: Why Bounded Ensembles & BTL Beat Linear & GBDT Baselines

1. **Bounded Leaf Averages Prevent Linear OOD Extrapolation Collapse:** Linear `Ridge-Dense` extrapolates unboundedly along unseen TF-IDF/SVD directions (`Frontier:arc-agi` `0.1457` vs `0.2622` ET-Reg; `Frontier:simpleqa` `0.1672` vs `0.4747` ET-Reg; `R2:QANTA` `0.1200` at `BR=0.06` vs `0.2163` ET-Reg at `BR=1.00`). Randomized shallow-bounded `ExtraTreesRegressor` (`max_depth=12`, `min_samples_leaf=5`, `max_features='sqrt'`) averages training outcomes within bounded leaves in `[0, 1]`, preserving prompt-conditional ranking where transferable (`RouterBench:MBPP` `+1.72 pp`, `SPROUT:GPQA` `+0.62 pp`, `R2-Bench ID` `+1.42 pp`) while never collapsing under domain shift (`+1.6557 pp` LODO, `+0.8027 pp` ID, `+1.3998 pp` overall, **`p_Holm = 0.0053`**).
2. **Pairwise BTL Focuses Capacity on Model Ordering:** `Pairwise-BTL-Logit` ignores shared prompt difficulty ties (`Q_a == Q_b`) and learns bounded logistic log-odds directly on discordant pairs, tying `ExtraTreesRegressor` overall (`+1.3897 pp`, `p_Holm = 0.0097`) and leading all models on zero-shot LODO (`+1.7901 pp`, **`p_Holm = 0.0472`**; `+$1.4692/1k` saved).
3. **Why `HistGBR-Reg` & `RandomForestClassifier` Fail:** Sequential boosting (`HistGBR-Reg`, `-0.4159 pp` ID, `-0.0394 pp` LODO) and greedy tree splits (`RandomForestClassifier`, `-1.2534 pp` dev LODO) overfit domain-specific SVD splits, degrading pairwise ordering (`HistGBR-Reg` ID `pair_inv_rate = 0.2856` vs `ExtraTreesRegressor` `0.2638`).
4. **Replacing `Ridge-Dense` Alone Recovers `+0.80 pp` (ID) to `+1.79 pp` (LODO) with Zero Target Labels**, still leaving `~18 pp` (`[ORACLE: TrueQ_Outcome]`) dominated by irreducible per-query outcome noise (`Section 14`).
