# Candidate Hypotheses & Mathematical Blueprint — Project Omega Absolute ∞ (`omega_inf_v2`)

**Author:** Subagent 4 — Alternative Models & Calibration Architect (Divisions D + E, Roles 21–40)  
**Target Scope:** `omega_absolute/omega_inf_v2/`  
**Verified Runtime:** Python 3 / `scikit-learn == 1.3.0` (verified empirically in-workspace via `python3 -c` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`)  
**Codebase Anchors:** [predictors.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py), [featurizer.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/features/featurizer.py), [bicar.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py), [baselines.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py), [experts.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py), [router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py), [failure_modes_verification.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/failure_modes_verification.md).

---

## 0. Section 15 Seven-Question Standard & Global Contracts

Every candidate across **Track 1**, **Track 2**, **Track 3A**, and **Track 3B** answers all **7 Section 15 Blueprint Questions**:
1. **Q1 — Exact Mathematical Specification & Minimal Implementation:** Closed-form equations plus verified `sklearn==1.3.0` API or `<=30`-line NumPy code.
2. **Q2 — Principled Hyperparameters (1–2 Parameters Max):** Frozen defaults derived from theory or dev-only prior knowledge (zero test-set peeking).
3. **Q3 — Information Parity Contract:** Strict ex-ante/post-call firewall:
   - *Ex-ante (pre-selection):* prompt features (`dense`, `sparse`, `bicar_ctx`, `surface_raw`), training-fitted predictors $(\hat{Q}, \hat{C})$, and online calibrator state from steps $0, \dots, t-1$.
   - *Post-call (selected arm $m_t$ only):* realized billing cost $c_t = C_{\text{true}}[t, m_t]$ (and for Track 3A receipt modes only, $(\text{in\_tok}_{t,m_t}, \text{out\_tok}_{t,m_t})$). **NEVER** online $Q_{\text{true}}[t, m_t]$; **NEVER** unselected $C_{\text{true}}[t, m \ne m_t]$; **NEVER** future $t' > t$.
4. **Q4 — Computational Cost:** Big-O time/memory plus verified single-thread CPU cost (`OMP_NUM_THREADS=1`).
5. **Q5 — Student Whiteboard Explanation:** Plain-language intuition + **1 concrete numerical worked example** fit for an M.Tech viva whiteboard.
6. **Q6 — Falsification Criterion:** Pre-registered quantitative rejection rule (matched-spend / spend-confounding check, non-dev cluster Holm-Bonferroni / exact Wilcoxon, or Rule D `0.05 pp` complexity gate).
7. **Q7 — Target Failure Mode & Expected Boundary Regime:** Which verified failure mode ([failure_modes_verification.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/failure_modes_verification.md) Failures A–E or QA-LODO null) it targets and where it is expected to tie or fail.

### Verified `sklearn == 1.3.0` Compatibility Facts
Empirical checks run in-workspace established four critical API constraints:
- `HistGradientBoostingRegressor` supports `loss in {'squared_error', 'absolute_error', 'poisson', 'quantile', 'gamma'}` (`HalfGammaLoss` confirmed), **but** `loss='gamma'` raises `ValueError: loss='gamma' requires strictly positive y` if any $y \le 0$. Target must be $C_{\text{pos}} = \max(C_{\text{train}}, \epsilon_c)$ with $\epsilon_c = 10^{-7}$.
- `TweedieRegressor(power=2.0, link='log')` also fails on exact `0.0` (`ValueError: Some value(s) of y are out of the valid range of the loss 'HalfTweedieLoss'`), requiring $C_{\text{pos}} = \max(C_{\text{train}}, 10^{-7})$; `power=1.5, link='log'` accepts $C_{\text{train}} \ge 0$.
- `HuberRegressor`, `ElasticNet`, `Lasso`, `TweedieRegressor`, and `QuantileRegressor(solver='highs')` all accept CSR `sparse` matrices, **however** `QuantileRegressor(solver='highs')` took `1,071 ms` per target on `(1000, 58)` dense and scales super-linearly with columns, making `10,000`-dim `sparse` intractable; `QuantileLinear` is therefore restricted to `dense` (`58`-dim).
- On macOS, `HistGradientBoostingRegressor` with default OpenMP threads stalled under default environment settings; setting `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` gave deterministic `0.87–1.83 s` per target (`N=1000, d=58`). `RandomForestRegressor(n_estimators=100, max_features=1.0, n_jobs=1)` took `10.6 s` per single target; capping `n_estimators=60, max_depth=10, max_features='sqrt'` keeps multi-output RF practical.

---

## 1. Track 1 — Alternative Offline Cost Predictors (Holding `Q_hat` Fixed)

Across all Track 1 candidates, `q_model` (`Q_hat`) is held **bit-identical** to [predictors.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py) (`Ridge` on `sparse`/`dense` or `HistGBR` on `dense`), isolating the effect of the offline cost predictor `c_model` on:
1. Ex-ante cost accuracy (`Log-MAE`, `$MAE`, `$RMSE`),
2. Downstream uncalibrated `PD-Base` quality, and
3. Residual variance decomposition (`%Q`, `%M`, `%E`) and online calibration headroom (`Failure D`).

For log-target estimators targeting conditional mean ($\mathbb{E}[\ln C \mid x]$), dollar prediction uses the same Duan smearing clamp as `predictors.py:102,131`:
$$s_m = \operatorname{clip}\!\left(\frac{1}{N_{\text{tr}}}\sum_{i=1}^{N_{\text{tr}}} \exp\!\big(\operatorname{clip}(\ln(C_{i,m}+\epsilon_c) - \hat{z}_{i,m}, -3, 3)\big),\, 0.5,\, 3.0\right),\quad \hat{c}_{t,m} = \max\!\big(e^{\operatorname{clip}(\hat{z}_{t,m}, -18, 2)} s_m - \epsilon_c,\, 10^{-8}\big).$$
For median/quantile/GLM-dollar estimators, **no Duan smearing** is applied (quantile equivariance $\exp(Q_\tau(\ln C|x)) = Q_\tau(C|x)$; log-link GLMs directly estimate $\mathbb{E}[C|x]$).

---

### 1.1 Linear / Regularized / Robust / GLM / Spline Predictors

#### T1-01: `Huber(logC)` (`dense` & `sparse`)
- **Q1 (Math & API):** Minimizes Huber loss $L_\epsilon(r) = \frac{1}{2}r^2$ for $|r|\le \epsilon$ and $\epsilon(|r| - \frac{1}{2}\epsilon)$ for $|r| > \epsilon$ with $\ell_2$ penalty $\alpha \|w\|_2^2$ over $y_m = \ln(C_{:,m} + 10^{-7})$. Fit per model $m \in \{1,\dots,M\}$ via `HuberRegressor(epsilon=1.35, alpha=alpha_c, max_iter=200, tol=1e-4)` on `dense` (`58`-dim) and `sparse` (`10,010`-dim). Uses Duan smearing on clipped residuals.
- **Q2 (Hyperparameters):** `epsilon = 1.35` (95% Gaussian efficiency), `alpha = 1.0` (`dense`) or `3.0` (`sparse`).
- **Q3 (Parity):** Uses strictly `id_train` prompts and `C_train`; zero `id_val`/`test` exposure.
- **Q4 (Cost):** `116.7 ms` per target on `(1000, 58)` dense (`~1.2–2.3 s` across `M=10–20` models); `O(N d)` memory.
- **Q5 (Whiteboard):** *"Ridge squares a `10x` output-length outlier into `100x` pull on the slope; Huber caps the pull linearly beyond `1.35` standard deviations."* **Example:** If 9 prompts have residual `0.0` and 1 prompt has log-cost spike `+4.0` ($\sigma=1$), Ridge shifts the intercept by `+0.40` (`+49%`), whereas Huber clips its gradient at `1.35` and shifts by only `+0.135`.
- **Q6 (Falsification):** Rejected if post-calibration or `PD-Base` quality delta vs `Ridge(logC)` is `< +0.05 pp` AND `Log-MAE` improvement is `< 0.01` across `PB-1`/`PB-4`.
- **Q7 (Target / Boundary):** Targets heavy-tailed datasets (`AutoBench-2026-10`, `SPROUT` reasoning outliers). Will tie `Ridge` when log-residuals are symmetric Gaussian.

#### T1-02 & T1-03: `ElasticNet(logC)` & `Lasso(logC)` (`dense` & `sparse`)
- **Q1 (Math & API):**
  - `ElasticNet(logC)`: $\min_{w,b} \frac{1}{2N}\|y_m - Xw - b\|_2^2 + \alpha \rho \|w\|_1 + \frac{\alpha(1-\rho)}{2}\|w\|_2^2$ via `ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=1000, random_state=seed)`.
  - `Lasso(logC)`: $\rho = 1.0$ via `Lasso(alpha=0.003, max_iter=1000, random_state=seed)`.
  - Fit on both `dense` (`58`-dim) and `sparse` (`10,010`-dim, note `y` is in natural log units $\text{std}\approx 0.5\text{--}1.5$, so $\alpha \in [10^{-3}, 10^{-2}]$ avoids zeroing all coefficients!).
- **Q2 (Hyperparameters):** `alpha = 0.005`, `l1_ratio = 0.5` (`ElasticNet`); `alpha = 0.003` (`Lasso`).
- **Q3 (Parity):** Strictly `id_train` only.
- **Q4 (Cost):** Verified `28.6 ms` (`ElasticNet`) and `12.0 ms` (`Lasso`) per target on `(1000, 58)` dense; `< 1 s` per `M` models.
- **Q5 (Whiteboard):** *"Sparse TF-IDF has 10,000 n-grams where 9,800 are noise under LODO shift; Lasso/ElasticNet zeroes spurious domain tokens so OOD queries don't trigger hallucinated cost swings."* **Example:** On a `10,000`-dim prompt with 50 spurious `MBPP`-only n-grams having weight `0.02` each in Ridge, Lasso zeroes those $< \alpha$ weights, preventing `1.0` nat (`2.7x`) OOD drift.
- **Q6 (Falsification):** Rejected if OOD `Log-MAE` does not beat `Ridge(logC)` by `>= 0.01` or if over-shrinkage degrades ID `Log-MAE` by `> 0.02` (or causes `> 0.10 pp` loss in `PD-Base`).
- **Q7 (Target / Boundary):** Targets `sparse` LODO generalization (`RouterBench`, `PB4A/4C` QA-LODO). Can underfit dense `58`-dim if `alpha` is too large.

#### T1-04 & T1-05: `GammaGLM(C)` & `TweedieGLM(C, power=1.5)` (`dense` & `sparse`)
- **Q1 (Math & API):** Log-link GLM $\hat{\mu}_m(x) = \exp(w_m^T x + b_m)$ minimizing Tweedie deviance with variance function $V(\mu) = \mu^p$:
  - `GammaGLM(C)` ($p=2$): `TweedieRegressor(power=2.0, link='log', alpha=0.05, max_iter=300, tol=1e-4)` on $C_{\text{pos}} = \max(C_{\text{train}}, 10^{-7})$. Deviance: $2\big[\ln(\hat{\mu}/C) + C/\hat{\mu} - 1\big]$.
  - `TweedieGLM(C, power=1.5)`: `TweedieRegressor(power=1.5, link='log', alpha=0.05, max_iter=300, tol=1e-4)` on $C_{\text{train}} \ge 0$.
  - Prediction: $\hat{c}_{t,m} = \max(\operatorname{clip}(\text{model.predict}(X_t), 10^{-8}, 10.0), 10^{-8})$ (no Duan smearing).
- **Q2 (Hyperparameters):** `power` fixed (`2.0` or `1.5`), `alpha = 0.05` (regularization in L-BFGS on standardized `dense`; `0.1` on `sparse`).
- **Q3 (Parity):** Strictly `id_train` only.
- **Q4 (Cost):** Verified `602.4 ms` (`Gamma`, `p=2`) and `79.0 ms` (`Tweedie`, `p=1.5`) per target on `(1000, 58)` dense (`~1.6–12 s` across `M=20`).
- **Q5 (Whiteboard):** *"Log-OLS fits $\mathbb{E}[\ln C]$ and applies a single constant smearing multiplier; Gamma GLM fits $\mathbb{E}[C|x]$ directly in dollars so a `10%` error on a `\$0.05` call matters more than `10%` on a `\$0.0001` call."* **Example:** Under heteroscedastic variance where long prompts have higher log-variance, constant Duan smearing `1.2` underpredicts long-prompt expected dollars (`\$0.010` vs true `\$0.014`), whereas Gamma GLM shifts the slope directly toward the dollar expectation.
- **Q6 (Falsification):** Rejected if neither `$MAE` nor `PD-Base` quality improves over `Ridge(logC)` (`< +0.05 pp` quality and `< 2%` `$MAE` reduction) on `PB-1`/`PB-4`.
- **Q7 (Target / Boundary):** Targets dollar-budget fidelity and `AutoBench` / `LLMRouter-QA` heteroscedasticity. Vulnerable to extreme single-row dollar outliers (`C / mu_hat`) unless L2 `alpha` is adequate.

#### T1-06: `QuantileLinear(logC, q=0.50 / 0.80)` (`dense`)
- **Q1 (Math & API):** Pinball loss $\rho_q(r) = \max(q r, (q - 1) r)$ with $\ell_1$ penalty $\alpha \|w\|_1$ over $y_m = \ln(C_{:,m} + 10^{-7})$ on `dense` (`58`-dim):
  `QuantileRegressor(quantile=q, alpha=0.005, solver='highs')` for $q \in \{0.50, 0.80\}$. Prediction: $\hat{c}_{t,m} = \exp(\operatorname{clip}(\hat{y}_{t,m}, -18, 2)) - 10^{-7}$ (exact dollar quantile by monotonicity of $\exp$, zero smearing).
- **Q2 (Hyperparameters):** `quantile in {0.50, 0.80}`, `alpha = 0.005`.
- **Q3 (Parity):** Strictly `id_train` only; restricted to `dense` (`58`-dim) for tractable LP runtime.
- **Q4 (Cost):** Verified `1,070.8 ms` per target on `(1000, 58)` (`~5–21 s` per `M=5–20` models); `O(N d)` LP.
- **Q5 (Whiteboard):** *"`q=0.50` predicts the median bill (half of calls cost less, half more, unaffected by extreme outliers); `q=0.80` predicts the 80th-percentile bill so the router is conservative against heavy-tail overruns."* **Example:** On 5 calls costing `[1, 1, 1, 2, 20]` cents, `mean = 5.0` cents, `q=0.50 = 1.0` cent, `q=0.80 = 2.0` cents.
- **Q6 (Falsification):** `q=0.50` rejected if `Log-MAE` fails to beat `Ridge(logC)` by `>= 0.01`; `q=0.80` rejected if it fails to cut `pct_gt_105` on `AutoBench` without losing `> 0.5 pp` stationary ID quality.
- **Q7 (Target / Boundary):** `q=0.50` targets log-MAE accuracy under skewed errors; `q=0.80` targets `Failure E` budget tails.

#### T1-07: `Spline+Ridge(logC)` (`dense`)
- **Q1 (Math & API):** Nonlinear B-spline expansion on the 10 structural surface features (`dense[:, :10]`, `meta_10`) concatenated with linear `dense[:, 10:]` (`48` SVD dims):
  ```python
  spline = SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant", include_bias=False)
  X_sp = np.hstack([spline.fit_transform(X_dense[:, :10]), X_dense[:, 10:]])  # 60 + 48 = 108 cols
  model = Ridge(alpha=alpha_c, random_state=seed).fit(X_sp, logC)
  ```
  (Note: `knots='quantile'` handles skewed `non_ascii_ratio` / `digit_ratio` cleanly; `extrapolation='constant'` prevents polynomial blow-up on OOD prompt lengths!)
- **Q2 (Hyperparameters):** `n_knots = 5` (fixed degree `3`), `alpha_c = 10.0` (stronger Ridge penalty for `108` vs `58` cols).
- **Q3 (Parity):** `SplineTransformer` knot boundaries fit strictly on `id_train`.
- **Q4 (Cost):** Verified `16.8 ms` for `SplineTransformer` on `(1000, 10)` + `< 5 ms` multi-output `Ridge` across all `M` arms simultaneously (`< 25 ms` total!).
- **Q5 (Whiteboard):** *"Output length saturates for very long prompts instead of growing linearly forever; splines bend the 10 prompt-length/non-ASCII curves smoothly while keeping a linear solver that runs in 25 milliseconds."* **Example:** When `log1p(char_len)` doubles from `4` to `8`, linear Ridge forces `logC` up proportionally, whereas cubic splines with `extrapolation='constant'` flatten at the upper knot.
- **Q6 (Falsification):** Rejected if `Log-MAE` does not beat `Ridge(dense)` by `>= 0.01` OR if `PD-Base` quality gain is `< +0.05 pp` (Rule D).
- **Q7 (Target / Boundary):** Targets `Failure D` (capturing smooth length curvature at `1/100th` the cost of `HistGBR`) and `extrapolation='constant'` protects OOD length shifts (`MBPP`/multihop).

---

### 1.2 Tree / Ensembles / MLP Predictors

#### T1-08, T1-09, T1-10: `HistGBR(C, loss='gamma')`, `HistGBR(logC, mae)`, `HistGBR(logC, quantile=0.80)`
- **Q1 (Math & API):** Per-model gradient-boosted trees on `dense` (`58`-dim), matching `predictors.py:65-75` tree budget (`max_iter=80, max_depth=5, learning_rate=0.08, l2_regularization=1.0, random_state=seed+j`):
  - `HistGBR(C, gamma)`: `loss='gamma'`, target `np.maximum(C_train[:, j], 1e-7)`. Directly predicts $\mathbb{E}[C|x]$ via log-link Gamma deviance (no smearing).
  - `HistGBR(logC, mae)`: `loss='absolute_error'`, target `logC[:, j]`. Predicts conditional log-median; dollar cost `exp(clip(pred, -18, 2)) - 1e-7`.
  - `HistGBR(logC, q80)`: `loss='quantile', quantile=0.80`, target `logC[:, j]`. Predicts 80th percentile cost.
- **Q2 (Hyperparameters):** Fixed backbone budget from `predictors.py` (`max_iter=80, max_depth=5`); only `loss` (and `quantile=0.80`) varies.
- **Q3 (Parity):** Strictly `id_train` on `dense`.
- **Q4 (Cost):** Verified with `OMP_NUM_THREADS=1`: `869.8 ms` (`gamma`), `1,096.2 ms` (`mae`), `1,830.8 ms` (`q80`) per target on `1000x58` (`~4.5–36 s` across `M=5–20`).
- **Q5 (Whiteboard):** *"Default `HistGBR(logC)` treats a `\$0.0001` error and a `\$0.05` error identically in log space; `loss='gamma'` weights splits by dollar deviance, while `mae` ignores single-query reasoning-length outliers."* **Example:** A `50%` error on a `\$0.04` call contributes much more Gamma deviance than `50%` on `\$0.0002`, focusing tree splits on expensive routing boundaries.
- **Q6 (Falsification):** Rejected if none of the 3 losses beats `HistGBR(logC, squared_error)` by `>= +0.05 pp` quality or `>= 10%` tail overrun reduction (`AutoBench`).
- **Q7 (Target / Boundary):** Targets `AutoBench` heavy tails (`mae`, `q80`) and dollar-accuracy (`gamma`). Note `Failure D`: stronger offline trees will still attenuate shared `%Q` online calibration headroom.

#### T1-11 & T1-12: `ExtraTrees(logC)` & `RandomForest(logC)` (`dense`)
- **Q1 (Math & API):** Native multi-output `(N, M)` bagging ensembles on `dense` (`58`-dim) predicting `logC` + Duan smearing:
  - `ExtraTrees(logC)`: `ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5, max_features='sqrt', random_state=seed, n_jobs=1)`.
  - `RandomForest(logC)`: `RandomForestRegressor(n_estimators=60, max_depth=10, min_samples_leaf=5, max_features='sqrt', random_state=seed, n_jobs=1)`.
- **Q2 (Hyperparameters):** `n_estimators` (`100` / `60`), `max_depth` (`12` / `10`).
- **Q3 (Parity):** Strictly `id_train`.
- **Q4 (Cost):** Multi-output `ExtraTrees` fits all `M` arms in one pass (~`1.9 s` at `N=1000`); `RandomForest` with `max_features='sqrt', n_estimators=60, max_depth=10` takes `~1.5 s` (avoiding the `10.6 s`/arm bottleneck observed when `max_features=1.0`).
- **Q5 (Whiteboard):** *"Boosting fits residuals sequentially and can overfit LODO quirks; ExtraTrees/RandomForest average independent randomized trees, giving natural variance reduction and flat extrapolation outside the training box."* **Example:** On an OOD prompt with extreme `char_len`, a tree leaf predicts the training-leaf average rather than extrapolating exponentially like linear `Ridge`.
- **Q6 (Falsification):** Rejected if outperformed by `HistGBR(logC)` AND `Spline+Ridge` on both `Log-MAE` and `PD-Base` quality across `PB-1`/`PB-4`.
- **Q7 (Target / Boundary):** Targets LODO stability where linear `Ridge` extrapolates badly (`PB4A/4C` QA-LODO). Boundary: tree averaging cannot extrapolate linearly when longer OOD prompts genuinely cost linearly more.

#### T1-13: `MLP(logC)` (`predictors.py` Existing Untested Backbone)
- **Q1 (Math & API):** Exact existing implementation in [predictors.py:54-63](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L54-L63): `MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=40, early_stopping=True, random_state=seed)` predicting multi-output `logC` on `dense` (`58`-dim) + Duan smearing.
- **Q2 (Hyperparameters):** Frozen from `predictors.py`: `hidden_layer_sizes=(128, 64)`, `alpha=1e-2`, `max_iter=40`.
- **Q3 (Parity):** Strictly `id_train` (`early_stopping=True` holds out 10% internally inside `id_train` only).
- **Q4 (Cost):** Verified `897.8 ms` for multi-output fit on `1000x58`.
- **Q5 (Whiteboard):** *"`predictors.py` already implemented `backbone='mlp'` but Path B never evaluated it; a 2-layer ReLU net learns smooth joint interactions between prompt length, code markers, and SVD topics across all models at once."* **Example:** ReLU smoothly composes `char_len * code_markers` without axis-aligned stair-steps.
- **Q6 (Falsification):** Rejected if inferior to `HistGBR(logC)` and `Spline+Ridge` on `Log-MAE` and `PD-Base` quality (`< +0.05 pp` vs `Ridge(dense)`).
- **Q7 (Target / Boundary):** Diagnostic check of existing code + tests whether smooth non-linear interactions help `PB4A/4C` QA-LODO.

---

### 1.3 Factorized Ex-Ante Token Predictors (Token-Available Benchmarks)

#### T1-14 & T1-15: `Factorized-Token-Ridge` & `Factorized-Token-HGB`
- **Q1 (Math & API):** Exploit the exact billing identity $C_{i,m} = (\text{in\_tok}_{i,m} p_{\text{in},0,m} + \text{out\_tok}_{i,m} p_{\text{out},0,m})/10^6$:
  1. **Input-token predictor** from standardized `meta_10` (`dense[:, :10]`): per-model `Ridge(alpha=1.0)` predicting $\text{in\_tok}_{:,m}$ directly (since tokenizer length is a near-linear function of `char_len`, `word_count`, and `non_ascii_ratio`), clamped $\widehat{\text{in\_tok}}_{t,m} = \max(\text{pred}_{t,m}, 1.0)$.
  2. **Output-token predictor** from `dense` (`58`-dim):
     - `Factorized-Token-Ridge`: multi-output `Ridge(alpha=3.0)` on $\ln(\max(\text{out\_tok}_{:,m}, 1.0))$ + Duan smearing $s_{\text{out},m}$.
     - `Factorized-Token-HGB`: per-model `HistGradientBoostingRegressor(max_iter=80, max_depth=5, learning_rate=0.08, l2_regularization=1.0)` on $\ln(\max(\text{out\_tok}_{:,m}, 1.0))$ + Duan smearing.
  3. **Recomposed dollar prediction** using **training-known baseline tariffs** $(p_{\text{in},0}, p_{\text{out},0})$:
     $$\hat{c}_{t,m} = \max\!\left(\frac{\widehat{\text{in\_tok}}_{t,m}\, p_{\text{in},0,m} + \widehat{\text{out\_tok}}_{t,m}\, p_{\text{out},0,m}}{10^6},\; 10^{-8}\right).$$
- **Q2 (Hyperparameters):** `alpha_in = 1.0`, `alpha_out = 3.0` (Ridge) or existing `HistGBR` defaults.
- **Q3 (Parity):** Applicable strictly on benchmarks with training token tables (`SPROUT`, `FusionBench`). Uses **zero** test tokens and **zero** test tariffs; test-time tariff shocks remain invisible ex-ante.
- **Q4 (Cost):** `Ridge` variant `< 15 ms` total; `HGB` variant `~1 s/model`.
- **Q5 (Whiteboard):** *"Predicting total dollars directly mixes deterministic input length with noisy output length; factorizing predicts input tokens from character/non-ASCII counts (`R^2 > 0.98`), predicts output tokens separately, and multiplies by training prices."* **Example:** A `2,000`-char CJK prompt (`non_ascii=0.8`) yields $\widehat{\text{in\_tok}} = 1{,}400$ at `\$3/1M` (`\$0.0042`) + $\widehat{\text{out\_tok}} = 300$ at `\$15/1M` (`\$0.0045`) $\Rightarrow \hat{c} = \$0.0087$, whereas unfactorized `logC` smears input and output uncertainty together.
- **Q6 (Falsification):** Rejected if `Log-MAE` does not beat direct `Ridge(logC)` / `HistGBR(logC)` OR if downstream `PD-Base` / `FTTC-Receipt` fails to gain `>= +0.05 pp` on `SPROUT`/`FusionBench`.
- **Q7 (Target / Boundary):** Eliminates input-length confounding in `SPROUT`/`FusionBench` (`non_ascii_ratio` tokenizer inflation) and serves as the clean ex-ante frontend for **Track 3A (`FTTC-Receipt`)**. Cannot run on `RouterBench`/`AutoBench`/`LLMRouter-QA` where token columns do not exist.

---

## 2. Track 2 — Online Calibration Mechanisms (Holding `Q_hat`, `C_hat` Fixed)

All Track 2 candidates implement `BaseCalibrationExpert` (`predict_log_corr(psi)` pre-selection, `update(m_t, psi, y_r, t)` post-call with $y_r = \operatorname{clip}(\ln(\max(c_t,10^{-8})/\max(\hat{c}_{t,m_t},10^{-8})), -3.0, 3.0)$). Every mechanism fits cleanly in `<= 30` lines of NumPy with zero matrix inversions (except `SlidingWindowRidge` on `d+1 = 19` dims).

### 2.1 Family B — Online Gradient, Passive-Aggressive, NLMS, & Sliding-Window

#### T2-01: `OnlineSGDSq` & T2-02: `OnlineSGDHuber`
- **Q1 (Math & NumPy):** Maintains per-model vector `w[m]` of size $p$ (default $p=1$ intercept-only per model, or $p=d+1$ on `bicar_ctx`; **recommend both**, with scalar `pm=1` as primary and `bicar_ctx` variant `Shared` for `Failure D` parity):
  - Error $e_t = y_r - \theta_{m_t}$, gradient $g_t = e_t$ (`Sq`) or $g_t = \operatorname{clip}(e_t, -\delta, \delta)$ (`Huber`, $\delta = 1.0$).
  - Update: $\theta_{m_t} \leftarrow (1 - \eta_s \lambda_2) \theta_{m_t} + \eta_s g_t$ (or $w \leftarrow (1 - \eta_s \lambda_2) w + \eta_s g_t \psi_t / p_{\text{norm}}$).
  ```python
  # <= 12 lines NumPy (per-model scalar; for shared contextual replace theta[m_t] with psi @ w)
  err = y_r - self.theta[m_t]
  grad = float(np.clip(err, -self.delta, self.delta)) if self.huber else err
  self.theta[m_t] = (1.0 - self.eta * self.l2) * self.theta[m_t] + self.eta * grad
  ```
- **Q2 (Hyperparameters):** $\eta_s = 0.08$ (comparable to EWMA $\gamma=0.92$ initial rate), $\lambda_2 = 0.01$ (or `delta = 1.0` for Huber).
- **Q3 (Parity):** Strict feedback firewall; `m_t` only.
- **Q4 (Cost):** `O(1)` per step (`< 0.02 ms/q`), `O(M)` memory (`8*M` bytes).
- **Q5 (Whiteboard):** *"Unlike EWMA's $1/(1+\text{reg})$ shrinkage ceiling (`90.9%`), fixed-step SGD with tiny $\lambda_2$ converges all the way to `99%` of a permanent price shift, and Huber SGD caps any single freak bill at $\pm 1.0$ nat."* **Example:** On a `3x` hike (`y_r = +1.10`), `theta` moves `+0.08 * 1.10 = +0.088` on hit 1 (`8.0%` vs `4.5%` for `EWMA-PM`) and reaches `+1.0` in ~30 hits.
- **Q6 (Falsification):** Rejected if inferior to `EWMA-PM` on `PB-2` price shocks AND `PB-1` stationary ID (non-inferiority threshold `< -0.05 pp` or Holm loss).
- **Q7 (Target / Boundary):** Targets `Failure B` (slow `EWMA-PM` step response) and `AutoBench` spikes (`Huber`). Boundary: higher steady-state variance under constant $\eta_s$ on noisy stationary streams.

#### T2-03: `OnlinePA` (Passive-Aggressive Regression, Crammer et al. 2006)
- **Q1 (Math & NumPy):** On `bicar_ctx` ($\psi_t \in \mathbb{R}^{19}$, or per-model scalar $\psi=1$):
  $e_t = y_r - \psi_t^T w$, $\ell_\epsilon = \max(0, |e_t| - \epsilon_{\text{pa}})$, step $\tau_t = \min(C_{\text{pa}},\, \ell_\epsilon / \max(\|\psi_t\|_2^2, 10^{-8}))$, $w \leftarrow w + \tau_t \operatorname{sign}(e_t) \psi_t$.
  ```python
  err = y_r - float(psi @ self.w)
  loss = max(0.0, abs(err) - self.eps_pa)
  if loss > 0.0:
      tau = min(self.C_pa, loss / max(float(np.dot(psi, psi)), 1e-8))
      self.w += tau * np.sign(err) * psi
  ```
- **Q2 (Hyperparameters):** $\epsilon_{\text{pa}} = 0.10$ nats (~10% deadzone), $C_{\text{pa}} = 0.15$ (aggressiveness bound).
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(p)` (`p=19`), `< 0.03 ms/q`, zero matrix ops (`6.0x` faster than `BiCaR-Shared`).
- **Q5 (Whiteboard):** *"Don't touch the weights if the prediction is already within $\pm 10\%$ ($\epsilon=0.10$); if it misses by more, take the smallest step needed to fix it, capped at $C_{\text{pa}}$ so one spike can't blow up `w`."* **Example:** If $\|\psi\|_2^2 = 10$ and $e_t = +0.50$, $\ell = 0.40$, $\tau = \min(0.15, 0.40/10) = 0.04$, updating $w \leftarrow w + 0.04 \psi$.
- **Q6 (Falsification):** Rejected if worse than `BiCaR-Shared` on `PB-1`/`PB-3` LODO (`> 0.05 pp` deficit) or higher `Log-MAE`.
- **Q7 (Target / Boundary):** Targets prompt-context shift without `O(p^3)` matrix solves or dormant-feature RLS drift. Boundary: ignores cross-feature correlations that `A_sh^{-1}` whitens.

#### T2-04: `NLMSCalibrator` (Normalized Least Mean Squares)
- **Q1 (Math & NumPy):** Scale-normalized contextual update on `bicar_ctx` ($p=19$):
  $$e_t = y_r - \psi_t^T w,\qquad w \leftarrow w + \frac{\mu_{\text{nlms}}}{\epsilon_0 + \|\psi_t\|_2^2}\, e_t \psi_t.$$
  ```python
  err = y_r - float(psi @ self.w)
  self.w += (self.mu / (self.eps0 + float(np.dot(psi, psi)))) * err * psi
  ```
- **Q2 (Hyperparameters):** $\mu_{\text{nlms}} = 0.20 \in (0, 2)$ (guaranteed $L_2$ stability), $\epsilon_0 = 5.0$ (damping for small $\|\psi\|$).
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(p)` per step (`< 0.02 ms/q`), `19` floats memory.
- **Q5 (Whiteboard):** *"Standard SGD explodes when an OOD prompt has a huge feature norm $\|\psi\|_2^2$; NLMS divides the step by $\|\psi\|_2^2 + \epsilon_0$ so every update contracts error cleanly regardless of feature scale."* **Example:** On an OOD query with $\|\psi\|_2^2 = 25$ vs ID $\|\psi\|_2^2 = 5$, NLMS scales the step by $0.20/30 = 0.0067$ vs $0.20/10 = 0.020$, keeping $\|\Delta w\| \le 0.20 |e_t| / \|\psi\|$.
- **Q6 (Falsification):** Rejected if `Log-MAE` or routing quality trails `BiCaR-Shared` by `> 0.05 pp` on `PB-1` LODO.
- **Q7 (Target / Boundary):** Targets OOD `bicar_ctx` norm spikes (`PB-1` LODO) in `O(p)` time.

#### T2-05: `SlidingWindowRidge` ($W=60$ on `bicar_ctx`)
- **Q1 (Math & NumPy):** Exact unweighted Ridge regression over a circular FIFO buffer of the last $W=60$ tuples $(\psi_s, y_s)$:
  $A_W = \sum_{s \in \text{win}} \psi_s \psi_s^T$, $b_W = \sum_{s \in \text{win}} y_s \psi_s$, $w = (A_W + \lambda_W I_p)^{-1} b_W$ (solved every `resolve_every=5` steps). Uses exact rank-1 add + rank-1 evict with clean recompute every 500 steps to prevent floating-point drift.
  ```python
  idx = self.ptr % self.W
  if self.n_fill >= self.W:
      old_x, old_y = self.buf_x[idx], self.buf_y[idx]
      self.A -= np.outer(old_x, old_x); self.b -= old_y * old_x
  self.buf_x[idx], self.buf_y[idx] = psi, y_r
  self.ptr += 1; self.n_fill = min(self.n_fill + 1, self.W)
  self.A += np.outer(psi, psi); self.b += y_r * psi
  if self.ptr % 500 == 0:
      self.A = self.buf_x[:self.n_fill].T @ self.buf_x[:self.n_fill]
      self.b = self.buf_x[:self.n_fill].T @ self.buf_y[:self.n_fill]
  if self.ptr % self.resolve_every == 0 or self.ptr < 20:
      self.w = np.linalg.solve(self.A + self.I_reg, self.b)
  ```
- **Q2 (Hyperparameters):** $W = 60$ (sharp 60-step horizon), $\lambda_W = 15.0$.
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(p^2)` per step + `O(p^3)` every 5 steps (`p=19`, `~0.09 ms/q`), memory `60*19*8 ≈ 9 KB`.
- **Q5 (Whiteboard):** *"Exponential decay leaves a faint ghost of old data forever; a 60-query sliding window completely deletes data from 61 queries ago."* **Example:** After 60 queries in a new OOD burst (`ood_mid_burst`), `100%` of $A_W, b_W$ comes from the new regime (`0%` stale pre-burst history).
- **Q6 (Falsification):** Rejected if worse than `BiCaR-Shared` on `ood_mid_burst` and `mixed_uniform` (`PB-1` non-dev).
- **Q7 (Target / Boundary):** Targets sharp non-stationary bursts (`ood_mid_burst`, `alternating_bursts`). Boundary: smaller effective sample size ($60$ vs $125$ in `BiCaR-Shared`) increases variance in `mixed_uniform`.

#### T2-06: `SlidingWindowMedianPM` ($W=40$ per model)
- **Q1 (Math & NumPy):** Stores a circular buffer of the last $W=40$ clipped log-residuals `buf[m]` per arm $m$, predicting empirical-Bayes shrunk median:
  $$\theta_{\text{pm}}[m] = \frac{n_m}{n_m + \text{reg}_{\text{pm}}} \operatorname{median}(\text{buf}[m, :n_m]).$$
  ```python
  idx = self.ptr[m_t] % self.W
  self.buf[m_t, idx] = y_r
  self.ptr[m_t] += 1
  n_m = min(self.ptr[m_t], self.W)
  med = float(np.median(self.buf[m_t, :n_m]))
  self.theta[m_t] = (n_m / (n_m + self.reg_pm)) * med
  ```
- **Q2 (Hyperparameters):** $W = 40$, $\text{reg}_{\text{pm}} = 2.0$.
- **Q3 (Parity):** Strict feedback firewall (`m_t` only).
- **Q4 (Cost):** `O(W log W)` (`W=40`, `< 0.03 ms/q`), `40*M*8` bytes (`< 7 KB`).
- **Q5 (Whiteboard):** *"Even if 15 out of the last 40 queries had crazy output-length spikes, the median doesn't budge—and as soon as 21 queries reflect a real price change, the median jumps completely without exponential lag."* **Example:** Buffer `[0, 0, 0, +3.0, +3.0]` has median `0.0` (2 spikes ignored); `[0, 0, +1.6, +1.6, +1.6]` has median `+1.6` (step change captured completely!).
- **Q6 (Falsification):** Rejected if `Log-MAE` or routing quality trails `EWMA-PM` on `PB-2` shocks AND `AutoBench` heavy tails.
- **Q7 (Target / Boundary):** Targets heavy-tailed noise + sudden shocks simultaneously. Boundary: discrete median steps can be noisy when $n_m$ is small (`< 10`), and on rare arms ($1$ visit per 50 steps) 20 visits still take a long time if unvisited arms aren't aged out.

---

### 2.2 Mod A — Adaptive Forgetting (`AdaptiveEwmaPM`)

#### T2-07: `AdaptiveEwmaPM`
- **Q1 (Math & NumPy):** Uses a normalized Trigg–Leach (1967) tracking signal per model $m$ to vary the forgetting factor smoothly $\gamma_{m,t} \in [\gamma_{\min}, \gamma_{\max}]$ without reacting to isolated 1-step spikes:
  Let $e_t = y_r - \theta_{\text{pm}}[m_t]$. Maintain smoothed signed residual $s_m$ and smoothed absolute residual $v_m$:
  $$s_m \leftarrow (1 - \beta) s_m + \beta e_t,\qquad v_m \leftarrow (1 - \beta) v_m + \beta |e_t|,$$
  $$\text{ratio}_m = \frac{|s_m|}{v_m + 0.05},\qquad \gamma_{m,t} = \gamma_{\max} - (\gamma_{\max} - \gamma_{\min}) \cdot \text{ratio}_m^2.$$
  Then run the standard Bounded-Gram EWMA update with $\gamma_{m,t}$:
  $$\text{cnt}_y[m_t] = \gamma_{m,t} \text{cnt}_y[m_t] + 1,\quad \text{sum}_y[m_t] = \gamma_{m,t} \text{sum}_y[m_t] + y_r,\quad \theta_{\text{pm}}[m_t] = \frac{\text{sum}_y[m_t]}{\text{cnt}_y[m_t] + \text{reg}_{\text{pm}}}.$$
  ```python
  e = y_r - self.theta[m_t]
  self.s[m_t] = (1.0 - self.beta) * self.s[m_t] + self.beta * e
  self.v[m_t] = (1.0 - self.beta) * self.v[m_t] + self.beta * abs(e)
  ratio = abs(self.s[m_t]) / (self.v[m_t] + 0.05)
  gamma_t = self.gamma_max - (self.gamma_max - self.gamma_min) * (ratio * ratio)
  self.cnt[m_t] = gamma_t * self.cnt[m_t] + 1.0
  self.sum[m_t] = gamma_t * self.sum[m_t] + y_r
  self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)
  ```
- **Q2 (Hyperparameters):** $\gamma_{\min} = 0.70$, $\gamma_{\max} = 0.96$ (fixed $\beta = 0.20, \text{reg}_{\text{pm}} = 2.0$; effectively 2 tunable bounds).
- **Q3 (Parity):** Strict feedback firewall (`m_t` only).
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `4*M` floats.
- **Q5 (Whiteboard):** *"Compare the net direction of errors ($s_m$) to their total magnitude ($v_m$): random + and - noise cancels in $s_m$ so $\gamma$ stays slow at `0.96`, while consistent same-sign errors make $|s_m|/v_m \to 1$ and drop $\gamma$ to `0.70` ($\alpha = 0.30$)."* **Example:** Isolated spike $e_1=+2.0, e_2=0$: at $t=1$, $s=0.4, v=0.4 \implies \text{ratio}=0.89$, **squaring** and initial EWMA inertia mean `cnt` only nudges modestly, and at $t=2$ if $e_2=-0.3$, $s$ drops to $0.26$ vs $v=0.38$ ($\text{ratio}^2 = 0.47$). On 4 consecutive `+1.6` errors, $\text{ratio} \to 0.95$, $\gamma_t \to 0.72$, forgetting the old regime in ~3 hits!
- **Q6 (Falsification):** Rejected if hike-recovery steps and post-shock quality fail to improve over `EWMA-PM` ($\gamma=0.95$) on `PB-2`/`PB4B`, OR if stationary `AutoBench`/`PB-1` degrades by `> 0.05 pp`.
- **Q7 (Target / Boundary):** Targets `Failure B` (slow adaptation after warm start). Boundary: if a single spike hits when $v_m$ is very small, `ratio` briefly peaks on that single step (`0.05` floor mitigates this).

---

### 2.3 Mod B — Change-Point Triggered Resets (`CusumEwmaPM` & `PageHinkleyEwmaPM`)

#### T2-08: `CusumEwmaPM`
- **Q1 (Math & NumPy):** Two-sided CUSUM on $e_t = y_r - \theta_{\text{pm}}[m_t]$ with slack $k$ and threshold $h$:
  $$g^+_m = \max(0,\, g^+_m + e_t - k),\qquad g^-_m = \max(0,\, g^-_m - e_t - k).$$
  If $\max(g^+_m, g^-_m) > h$: partial state reset `cnt[m] *= rho_reset; sum[m] *= rho_reset; g_plus[m] = g_minus[m] = 0.0`, followed by standard EWMA update ($\gamma=0.95, \text{reg}=2.0$).
  ```python
  e = y_r - self.theta[m_t]
  self.gp[m_t] = max(0.0, self.gp[m_t] + e - self.k)
  self.gm[m_t] = max(0.0, self.gm[m_t] - e - self.k)
  if self.gp[m_t] > self.h or self.gm[m_t] > self.h:
      self.cnt[m_t] *= self.rho_reset
      self.sum[m_t] *= self.rho_reset
      self.gp[m_t] = 0.0; self.gm[m_t] = 0.0
  self.cnt[m_t] = self.gamma * self.cnt[m_t] + 1.0
  self.sum[m_t] = self.gamma * self.sum[m_t] + y_r
  self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)
  ```
- **Q2 (Hyperparameters):** $k = 0.25$ nats (~28% tolerance), $h = 1.50$ nats ($\rho_{\text{reset}} = 0.10$ fixed).
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `5*M` floats.
- **Q5 (Whiteboard):** *"Accumulate surprise above $0.25$ nats; once total surprise crosses $1.5$ nats, flush $90\%$ of the stale memory so the next price takes over immediately."* **Example:** On a `5x` hike ($\Delta = +1.61$), $e_1 = +1.61 \implies g^+_1 = 1.36 < 1.5$; hit 2 gives $g^+_2 = 1.36 + 1.53 - 0.25 = 2.64 > 1.5 \implies$ resets `cnt` from `18.5` down to `1.85`, jumping `theta` to `+0.99` immediately on hit 2 instead of hit 25!
- **Q6 (Falsification):** Rejected if false-reset rate on stationary `AutoBench` causes `> 0.10 pp` degradation or if `PB-2`/`PB4B` hike recovery is not `< 50%` of `EWMA-PM`.
- **Q7 (Target / Boundary):** Targets `Failure B` (post-warmup price shocks). Boundary: an extreme single outlier $e_t > k + h = 1.75$ (e.g., `6x` single-query output spike) triggers an immediate false reset (`Mod C` `RobustCusumEwmaPM` fixes this!).

#### T2-09: `PageHinkleyEwmaPM`
- **Q1 (Math & NumPy):** Page-Hinkley cumulative deviation around running error mean $\bar{e}_m$:
  $$\bar{e}_m \leftarrow (1 - \alpha_{\bar{e}})\bar{e}_m + \alpha_{\bar{e}} e_t,$$
  $$U^+_m \leftarrow U^+_m + (e_t - \bar{e}_m - \delta_{ph}),\quad m^+_m = \min(m^+_m, U^+_m),$$
  $$U^-_m \leftarrow U^-_m + (e_t - \bar{e}_m + \delta_{ph}),\quad M^-_m = \max(M^-_m, U^-_m).$$
  Trigger reset `cnt *= 0.1, sum *= 0.1` and zero PH accumulators when $\max(U^+_m - m^+_m,\, M^-_m - U^-_m) > \lambda_{ph}$.
  ```python
  e = y_r - self.theta[m_t]
  self.ebar[m_t] = 0.9 * self.ebar[m_t] + 0.1 * e
  self.Up[m_t] += e - self.ebar[m_t] - self.delta_ph
  self.mp[m_t] = min(self.mp[m_t], self.Up[m_t])
  self.Um[m_t] += e - self.ebar[m_t] + self.delta_ph
  self.Mm[m_t] = max(self.Mm[m_t], self.Um[m_t])
  if (self.Up[m_t] - self.mp[m_t] > self.lam_ph) or (self.Mm[m_t] - self.Um[m_t] > self.lam_ph):
      self.cnt[m_t] *= 0.1; self.sum[m_t] *= 0.1
      self.ebar[m_t] = self.Up[m_t] = self.mp[m_t] = self.Um[m_t] = self.Mm[m_t] = 0.0
  ```
- **Q2 (Hyperparameters):** $\delta_{ph} = 0.15$ nats, $\lambda_{ph} = 1.50$ nats.
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `8*M` floats.
- **Q5 (Whiteboard):** *"Unlike CUSUM around zero, Page-Hinkley subtracts the arm's recent baseline bias $\bar{e}_m$ so a persistent small model offset doesn't false-trigger—only a sudden jump relative to its own recent trend."* **Example:** If an arm consistently drifts `+0.1` above `theta`, $\bar{e}_m \approx +0.1$ absorbs it (`U^+` shrinks by $-\delta_{ph}$), while a sudden `+1.0` jump drives $U^+ - m^+ \approx 0.75$ per hit and resets in 2–3 steps.
- **Q6 (Falsification):** Rejected if outperformed by simpler `CusumEwmaPM` or `SignRunEwmaPM` across `PB-2` and `AutoBench`.
- **Q7 (Target / Boundary):** Targets sudden mean shifts in the presence of persistent small residual bias.

---

### 2.4 Mod C — Robust Billing Residuals (`HuberEwmaPM` & `RobustCusumEwmaPM`)

#### T2-10: `HuberEwmaPM`
- **Q1 (Math & NumPy):** Exact 1-step IRLS Huber weighting on EWMA sufficient statistics:
  $$e_t = y_r - \theta_{\text{pm}}[m_t],\qquad w_t = \min\!\left(1.0,\; \frac{\delta_h}{\max(|e_t|, 10^{-8})}\right),$$
  $$\text{cnt}_y[m_t] = \gamma \text{cnt}_y[m_t] + w_t,\qquad \text{sum}_y[m_t] = \gamma \text{sum}_y[m_t] + w_t y_r,\qquad \theta_{\text{pm}}[m_t] = \frac{\text{sum}_y[m_t]}{\text{cnt}_y[m_t] + \text{reg}_{\text{pm}}}.$$
  Note algebraically: $w_t y_r = w_t (\theta + e_t) = w_t \theta + \operatorname{clip}(e_t, -\delta_h, \delta_h)$, so both numerator and denominator stay bounded and consistent!
  ```python
  e = y_r - self.theta[m_t]
  w_t = min(1.0, self.delta_h / max(abs(e), 1e-8))
  self.cnt[m_t] = self.gamma * self.cnt[m_t] + w_t
  self.sum[m_t] = self.gamma * self.sum[m_t] + w_t * y_r
  self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)
  ```
- **Q2 (Hyperparameters):** $\delta_h = 0.75$ nats (~2.1x ratio), $\gamma = 0.95$ (`reg_pm=2.0`).
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `3*M` floats.
- **Q5 (Whiteboard):** *"On a `20x` freak spike (`y_r = +3.0`), standard EWMA adds `1` vote of weight `3.0`; Huber EWMA sees $|e|=3.0 > 0.75$, scales the vote weight down to $w_t = 0.75/3.0 = 0.25$, so `theta` only moves as if it saw a capped `+0.75` residual."* **Example:** With `cnt=18, sum=0`, standard EWMA jumps to `3.0/21 = +0.143`; Huber EWMA moves to `0.75/20.25 = +0.037` (`3.9x` less hijack!).
- **Q6 (Falsification):** Rejected if `AutoBench` / heavy-tail `Log-MAE` does not beat `EWMA-PM` OR if `w_t < 1` slows down `5x` tariff-shock recovery (`PB-2`/`PB4B`) by `> 0.15 pp`.
- **Q7 (Target / Boundary):** Targets isolated billing spikes (`AutoBench`, `SPROUT` reasoning outliers). **Boundary:** By construction, `HuberEwmaPM` *slows* adaptation to large genuine tariff shocks (`5x`, $\Delta=1.61$) because $w_t = 0.75/1.61 = 0.466$! That motivates `RobustCusumEwmaPM` below.

#### T2-11: `RobustCusumEwmaPM`
- **Q1 (Math & NumPy):** Combines `HuberEwmaPM` update weighting with a **winsorized** CUSUM trigger (`clip(e_t, -delta_c, delta_c)`):
  ```python
  e = y_r - self.theta[m_t]
  e_win = float(np.clip(e, -self.delta_c, self.delta_c))
  self.gp[m_t] = max(0.0, self.gp[m_t] + e_win - self.k)
  self.gm[m_t] = max(0.0, self.gm[m_t] - e_win - self.k)
  if self.gp[m_t] > self.h or self.gm[m_t] > self.h:
      self.cnt[m_t] *= 0.1; self.sum[m_t] *= 0.1
      self.gp[m_t] = 0.0; self.gm[m_t] = 0.0
  w_t = min(1.0, self.delta_h / max(abs(e), 1e-8))
  self.cnt[m_t] = self.gamma * self.cnt[m_t] + w_t
  self.sum[m_t] = self.gamma * self.sum[m_t] + w_t * y_r
  self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)
  ```
- **Q2 (Hyperparameters):** $\delta_h = \delta_c = 1.00$ nats, $h = 1.50$ nats (with $k=0.25, \gamma=0.95$).
- **Q3 (Parity):** Strict feedback firewall.
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `5*M` floats.
- **Q5 (Whiteboard):** *"Clipping the CUSUM input at $\pm 1.0$ guarantees an isolated spike adds at most $1.0 - 0.25 = 0.75 < 1.5$, so it CANNOT trigger a reset (and Huber damps it to `w_t=0.33`); meanwhile a real `3x` or `5x` price hike gives $+0.75$ per hit and resets in `3` hits!"* **Example:** 1 spike of `+3.0` gives $g^+ = 0.75 < 1.5$ (no reset), then normal calls decay $g^+ \to 0$. A genuine `5x` hike gives $g^+_1 = 0.75, g^+_2 = 1.50, g^+_3 = 2.25 > 1.5$ -> resets in 3 hits!
- **Q6 (Falsification):** Rejected if it fails to simultaneously match/beat `HuberEwmaPM` on `AutoBench` AND match/beat `CusumEwmaPM` on `PB-2` shocks.
- **Q7 (Target / Boundary):** Resolves the speed-vs-robustness dilemma between `HuberEwmaPM` and `CusumEwmaPM`.

---

### 2.5 Mod F — Routing-Relevant / Margin-Weighted Calibration

#### T2-12 & T2-13: `MarginWeightedEwmaPM` & `MarginWeightedBiCaRShared`
- **Q1 (Math & NumPy):** Strictly ex-ante at step $t$, compute candidate scores $s_m = \hat{q}_{t,m} - \lambda_{\text{eff}} \hat{c}_{\text{eff},t,m}$ over affordable arms (or all arms if none). Let $s_{(1)} \ge s_{(2)}$ be the top two scores, and define normalized score margin:
  $$\tilde{\mu}_t = \frac{s_{(1)} - s_{(2)}}{\max(|\hat{q}_{t,m_t}|,\, 10^{-3})},\qquad w_{\text{margin},t} = \max\!\big(0.2,\; \exp(-\tilde{\mu}_t / \tau_m)\big)$$
  (or algebraic $w_{\text{margin},t} = \max(0.2, 1/(1 + \tilde{\mu}_t / \tau_m))$).
  - `MarginWeightedEwmaPM`: `cnt[m_t] = gamma * cnt[m_t] + w_m; sum[m_t] = gamma * sum[m_t] + w_m * y_r`.
  - `MarginWeightedBiCaRShared`: `A_sh = gamma_sh * A_sh + w_m * np.outer(psi, psi); b_sh = gamma_sh * b_sh + w_m * y_r * psi`.
  ```python
  # Ex-ante before arm selection:
  s_sorted = np.sort(scores_aff)
  mu = float(s_sorted[-1] - s_sorted[-2]) if len(s_sorted) >= 2 else 0.0
  mu_norm = mu / max(abs(float(q_hat_row[m_t])), 1e-3)
  w_m = max(0.2, float(np.exp(-mu_norm / self.tau_m)))
  ```
- **Q2 (Hyperparameters):** $\tau_m = 0.15$ (decays weight smoothly when decision margin exceeds 15% of predicted quality).
- **Q3 (Parity):** Uses strictly ex-ante scores $s_{(1)}, s_{(2)}$ (zero realized $Q_{\text{true}}$ or unselected $C_{\text{true}}$).
- **Q4 (Cost):** `O(M log M)` extra (`< 0.005 ms/q`).
- **Q5 (Whiteboard):** *"If the winning model beats second place by a landslide (`margin = 0.40`), a `20%` cost error won't change the routing choice; if it's a razor-thin tie (`margin = 0.01`), cost accuracy decides who wins—so weight boundary queries `5x` higher than landslide queries."* **Example:** At $\tau_m=0.15$: tie ($\tilde{\mu}=0$) gets $w=1.0$; landslide ($\tilde{\mu}=0.30$) gets $w=\max(0.2, e^{-2}) = 0.20$.
- **Q6 (Falsification — Rigorous Bandit Selection Bias Audit):**
  - **Theoretical Diagnosis (Why Margin-Weighting Can FAIL Under Bandit Feedback):**
    1. *Delayed Hike Detection on Dominant Arms:* Under partial bandit feedback, only $m_t$ is observed. If arm $m^*$ is strongly preferred ($\tilde{\mu}_t \gg \tau_m$) *because* its `c_eff` is stale/low before a `5x` price hike, downweighting by $0.2$ requires **$5\times$ more hits** for `theta[m*]` to catch up—worsening budget overshoot and delaying $\lambda_t$ stabilization!
    2. *Endogenous Margin Confounding:* Margin $\tilde{\mu}_t$ is a function of current $c_{\text{eff},t}$; downweighting high-margin hits creates a self-reinforcing blind spot when a miscalibrated cost artificially inflates the margin.
    3. *Dual Pacer Misalignment:* The dual shadow price $\lambda_t$ updates from realized spend $c_t - b$ across **all** queries, not just boundary queries, so boundary-only calibration biases expected spend estimation.
  - **Falsification Rule:** Rejected unless `MarginWeightedBiCaRShared` or `MarginWeightedEwmaPM` beats unweighted `BiCaR-Shared` / `EWMA-PM` by `>= +0.10 pp` on non-dev `PB-1` LODO without degrading `PB-2` price-hike recovery by `> 20` steps! (Pre-registered as a **high-probability negative hypothesis** to test rigorously.)
- **Q7 (Target / Boundary):** Targets misspecified linear cost models (`BiCaR-Shared` on `PB4A/4C`) where decision-boundary fit matters more than global `Log-MAE`. Expected to degrade on `PB-2` large tariff hikes.

---

### 2.6 Mod G — Independent Discovery: `SignRunEwmaPM`

#### T2-14: `SignRunEwmaPM` (Sign-Run Concordance Reset)
- **Q1 (Math & NumPy):** Exploits a distribution-free non-parametric sign-run invariant: under any stationary calibrated estimate with symmetric noise around $\theta_{\text{pm}}[m]$, consecutive errors outside a noise deadzone $[-\delta_0, +\delta_0]$ have equal sign probability $\le 1/2$.
  - Let $e_t = y_r - \theta_{\text{pm}}[m_t]$.
  - If $|e_t| \le \delta_0$: reset `run_cnt[m_t] = 0`.
  - Else let $s_t = +1$ if $e_t > 0$ else $-1$:
    - If $s_t == \text{run\_sign}[m_t]$: `run_cnt[m_t] += 1`; else `run_sign[m_t] = s_t; run_cnt[m_t] = 1`.
  - If `run_cnt[m_t] >= k_run`: partial reset `cnt[m_t] *= 0.25; sum[m_t] *= 0.25; run_cnt[m_t] = 0`.
  - Standard EWMA update ($\gamma = 0.95, \text{reg}_{\text{pm}} = 2.0$).
  ```python
  e = y_r - self.theta[m_t]
  if abs(e) <= self.delta0:
      self.run_cnt[m_t] = 0
  else:
      sgn = 1 if e > 0.0 else -1
      if sgn == self.run_sign[m_t]:
          self.run_cnt[m_t] += 1
      else:
          self.run_sign[m_t] = sgn
          self.run_cnt[m_t] = 1
      if self.run_cnt[m_t] >= self.k_run:
          self.cnt[m_t] *= 0.25; self.sum[m_t] *= 0.25
          self.run_cnt[m_t] = 0
  self.cnt[m_t] = self.gamma * self.cnt[m_t] + 1.0
  self.sum[m_t] = self.gamma * self.sum[m_t] + y_r
  self.theta[m_t] = self.sum[m_t] / (self.cnt[m_t] + self.reg_pm)
  ```
- **Q2 (Hyperparameters):** $k_{\text{run}} = 4$ consecutive concordant steps, $\delta_0 = 0.25$ nats (~28% log-error deadzone).
- **Q3 (Parity):** Strict feedback firewall; `m_t` only.
- **Q4 (Cost):** `O(1)` (`< 0.02 ms/q`), `5*M` scalars, zero matrix ops, zero USD-scale threshold tuning!
- **Q5 (Whiteboard):** *"One giant `+3.0` billing spike only gives `run_cnt = 1`, so it is ignored completely. Four `+0.6` misses in a row happen by chance less than $(1/2)^4 = 1/16$ (and far less outside the $\pm 0.25$ deadzone), proving a real price regime shift occurred!"* **Example:** Sequence `[+3.0, -0.1, +0.2]` resets `run_cnt` back to `0` (`0` false resets!). Sequence `[+0.7, +0.7, +0.6, +0.6]` triggers `run_cnt == 4` on hit 4, cutting `cnt` from `18.5 → 4.6` and jumping `theta` from `+0.13 → +0.44` immediately!
- **Q6 (Falsification):** Rejected if `PB-2`/`PB4B` post-shock quality fails to beat `EWMA-PM` OR if `AutoBench` tail/stationary quality degrades by `> 0.05 pp` vs `EWMA-PM`.
- **Q7 (Target / Boundary):** Simultaneously solves `Failure B` (inertia) and `Mod C` spike immunity without USD-scale CUSUM threshold tuning. **Boundary:** Needs $k_{\text{run}} = 4$ hits on the *same* arm, so on ultra-rare arms ($< 4$ hits after a price cut) it behaves identically to `EWMA-PM`.

---

## 3. Track 3A (Mod D) — Online Factorized Token-Tariff Calibration

### Why Existing `Receipt-IO` in `baselines.py` Is Incomplete
In [baselines.py:202-214,265-277](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py#L202-L214), `receipt_io` adapts $(\hat{p}_{\text{in},m}, \hat{p}_{\text{out},m})$ using realized tokens, **but** assumes `in_tok_hat` and `out_tok_hat` remain unbiased ex-ante (falling back to a crude 50/50 tariff average if `tok_hat` is absent). When an OOD domain shifts output verbosity (e.g. reasoning/code tokens `2x` longer) simultaneously with a tariff revision, `receipt_io` tracks the tariff accurately yet **still mispredicts `out_tok`**, whereas non-factorized `EWMA-PM` conflates token length with API rate!

#### T3A-01: `FTTC-Receipt` (Factorized Token-Tariff Calibrator)
- **Q1 (Math & NumPy):** Maintains two **strictly decoupled** states per model $m$:
  1. **Tariff state** $(\hat{p}_{\text{in},m}, \hat{p}_{\text{out},m})$ initialized at training tariffs $(p_{\text{in},0,m}, p_{\text{out},0,m})$, updated using **only realized tokens** $(\text{in\_tok}_t, \text{out\_tok}_t)$ and $c_t$:
     $$x_{\text{tok},t} = \begin{bmatrix}\text{in\_tok}_{t,m_t}/10^3 \\ \text{out\_tok}_{t,m_t}/10^3\end{bmatrix},\quad A_{io,m_t} \leftarrow \gamma_{io} A_{io,m_t} + x_{\text{tok},t} x_{\text{tok},t}^T,\quad b_{io,m_t} \leftarrow \gamma_{io} b_{io,m_t} + (10^3 c_t) x_{\text{tok},t},$$
     $$\hat{p}_{m_t} = \operatorname{clip}\!\Big(p_{0,m_t} + (A_{io,m_t} + P_{\text{prior},m_t})^{-1}(b_{io,m_t} - A_{io,m_t} p_{0,m_t}),\; 0.05\,p_{0,m_t},\; 20\,p_{0,m_t}\Big),$$
     with $P_{\text{prior},m} = \operatorname{diag}(10^{-4} / \max(p_{0,m}^2, 10^{-6}))$.
  2. **Output-token length state** $\theta_{\text{out},m}$ (plus optional shared `w_out` on `bicar_ctx`), updated using **only realized vs predicted output tokens**:
     $$y_{\text{out},t} = \operatorname{clip}\!\left(\ln\frac{\max(\text{out\_tok}_{t,m_t}, 1.0)}{\max(\widehat{\text{out\_tok}}_{t,m_t}, 1.0)},\; -3.0,\; 3.0\right),$$
     $$\text{cnt}_{\text{out}}[m_t] = \gamma_{\text{tok}}\text{cnt}_{\text{out}}[m_t] + 1,\quad \text{sum}_{\text{out}}[m_t] = \gamma_{\text{tok}}\text{sum}_{\text{out}}[m_t] + y_{\text{out},t},\quad \theta_{\text{out}}[m_t] = \frac{\text{sum}_{\text{out}}[m_t]}{\text{cnt}_{\text{out}}[m_t] + \text{reg}_{\text{tok}}}.$$
  3. **Ex-ante recomposed cost prediction** (pre-selection across all $M$ arms):
     $$\widehat{\text{out\_eff}}_{t,m} = \widehat{\text{out\_tok}}_{t,m} \cdot \exp\!\big(\operatorname{clip}(\theta_{\text{out}}[m], -2.0, 2.0)\big),\qquad \hat{c}_{\text{eff},t,m} = \frac{\widehat{\text{in\_tok}}_{t,m}\hat{p}_{\text{in},m} + \widehat{\text{out\_eff}}_{t,m}\hat{p}_{\text{out},m}}{10^6}.$$
  *(Note: Optionally couple `FTTC-Receipt` with `SignRunEwmaPM` or `gamma_io=0.70` for near-instant tariff updates; `in_tok_hat` comes from `Factorized-Token-Ridge` and needs zero online drift calibration because input tokenizers are deterministic given the prompt text!)*
- **Q2 (Hyperparameters):** $\gamma_{io} = 0.70$ (fast tariff tracking, matching `baselines.py:267`), $\gamma_{\text{tok}} = 0.92$ (with fixed $\text{reg}_{\text{tok}} = 2.0$, $\text{reg}_{io}=10^{-4}$).
- **Q3 (Parity):** Strictly requires token-receipt benchmarks (`SPROUT`, `FusionBench`) where post-call `(in_tok_t, out_tok_t, c_t)` of selected arm $m_t$ is returned by the API receipt (standard OpenAI/Anthropic/vLLM usage object). Zero future/unselected leakage.
- **Q4 (Cost):** `O(1)` 2x2 closed-form solve + scalar EWMA (`< 0.04 ms/q`).
- **Q5 (Whiteboard):** *"When an LLM doubles its output verbosity on coding prompts AND cuts input token price by `70%`, a single dollar multiplier gets confused; `FTTC-Receipt` checks the token receipt `usage` object to separate 'price per million tokens changed' from 'model wrote 2x more tokens'."* **Example:** Prompt has $\widehat{\text{in}}=1000, \widehat{\text{out}}=200$ at $p_0=(3, 15)$, but API cuts input price to `\$1/1M` and query actually generates `400` output tokens ($c_t = 0.001 + 0.006 = \$0.007$). `FTTC` updates $\hat{p}_{\text{in}} \to 1$ using `(1000, 400)` and updates $\theta_{\text{out}} \to +\ln 2$ using `400/200`—zero cross-contamination!
- **Q6 (Falsification):** Must beat `Receipt-IO` and `EWMA-PM` under combined token-tariff + output-length OOD shift (`PB-2` / `FusionBench` combined shift) by `>= +0.10 pp` or lower `Log-MAE`, and match `Receipt-IO` within `0.03 pp` on pure tariff shifts.
- **Q7 (Target / Boundary):** Targets simultaneous tariff + verbosity shifts (`CombinedShift`). Cannot be applied on `RouterBench`/`AutoBench`/`LLMRouter-QA` lacking token receipts.

#### T3A-02: `FTTC-KnownTariff+OutTok` (Ex-Ante Announced Tariff Control)
- **Q1 (Math):** Identical to `FTTC-Receipt` except $(\hat{p}_{\text{in},m}, \hat{p}_{\text{out},m})$ are set to the announced schedule $(p_{\text{in},t,m}, p_{\text{out},t,m})$ ex-ante, and only $\theta_{\text{out}}[m]$ adapts online.
- **Q2–Q4:** 1 parameter ($\gamma_{\text{tok}}=0.92$), `< 0.02 ms/q`. **Disclosed parity difference:** assumes provider price revisions are announced ex-ante (fair diagnostic ceiling separating tariff-discovery lag from output-token residual error).
- **Q5–Q7:** Whiteboard: *"If OpenAI announces a price cut on their website, you don't need to probe to learn the price—you only need to learn how chatty the model is on the new domain."* Falsified if `FTTC-Receipt` already matches it within `0.05 pp` post-warmup.

---

## 4. Track 3B (Mod E) — Uncertainty-Aware Budget & Tail Control

### Section 13 Impossibility Guardrail (No Deterministic Hard-Bound Overclaims)
Per Section 13 / Proposition 5 and [failure_modes_verification.md Section 5](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/failure_modes_verification.md#L99-L105), realized dollar cost $c_t = C_{\text{true}}[t, m_t]$ is revealed **strictly post-call**. When a single query's realized cost can exceed ex-ante $\hat{c}_{t,m}$ by `10x` (e.g. `AutoBench-2026-10` reasoning bursts), **no causal ex-ante rule can guarantee $\sum_{t=1}^T c_t \le B$ with probability 1** unless it falls back to `cheapest_idx` unconditionally. All Track 3B methods therefore target **empirical tail-overrun reduction** (`p99_br`, `pct_gt_105`, `max_br`) without overclaiming a deterministic hard guarantee.

#### T3B-01: `ACIQuantileGuard` (Gibbs & Candès 2021 Adaptive Conformal Quantile Guard)
- **Q1 (Math & NumPy):** Maintains 1 scalar log-residual upper quantile $q_{m,\tau} \ge 0$ per model $m$ tracking the $\tau$-quantile of $e_t = \operatorname{clip}(\ln(\max(c_t,10^{-8})/\max(c_{\text{eff},t,m_t},10^{-8})), -3.0, 3.0)$ via online pinball gradient / ACI update:
  - **Ex-ante affordability check** (before selecting $m_t$, keeping quality-cost ranking score `Q_hat - lam * c_eff` unbiased!):
    $$\text{guard\_mult}_{m} = \exp\!\big(\operatorname{clip}(q_{m,\tau},\, 0.0,\, 2.3)\big),\qquad \text{aff}_m = \big[c_{\text{eff},t,m} \cdot \text{guard\_mult}_m \le \text{max\_aff}_t \cdot 1.15\big].$$
  - **Post-call update** on selected arm $m_t$ only:
    $$q_{m_t,\tau} \leftarrow \operatorname{clip}\!\Big(q_{m_t,\tau} + \eta_q \big(\tau - \mathbf{1}[e_t < q_{m_t,\tau}]\big),\; 0.0,\; 2.3\Big).$$
  ```python
  # Pre-selection affordability mask (in router loop):
  guard_mult = np.exp(np.clip(self.q_tau, 0.0, 2.3))
  aff = (c_eff * guard_mult) <= max_aff * 1.15
  # Post-call update (selected m_t only):
  err = float(np.clip(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8)), -3.0, 3.0))
  miss = 0.0 if err < self.q_tau[m_t] else 1.0  # equals (tau - 1[err < q]) = miss - (1 - tau)
  self.q_tau[m_t] = float(np.clip(self.q_tau[m_t] + self.eta_q * (self.tau - (1.0 - miss)), 0.0, 2.3))
  ```
- **Q2 (Hyperparameters):** $\tau = 0.90$ (90th-percentile residual buffer; or `0.95` ablation), $\eta_q = 0.08$.
- **Q3 (Parity):** Strictly causal; uses only selected $m_t$'s post-call residual `err` and never touches ranking score `Q_hat - lam * c_eff` (preserving unbiased stationary cost-quality trade-offs when budget slack is healthy!).
- **Q4 (Cost):** `O(1)` per step (`< 0.005 ms/q`), `M` floats memory.
- **Q5 (Whiteboard):** *"Every time an arm costs more than our safety buffer ($e_t \ge q$), raise that arm's safety buffer by $\eta_q \tau = +0.072$; every time it stays under, relax it by $\eta_q(1-\tau) = -0.008$. At equilibrium, $90\%$ of calls stay inside the buffer—keeping `max_aff` honest on heavy-tailed queries without penalizing calm arms!"* **Example:** At $\tau=0.90, \eta_q=0.08$, 1 tail miss (`err=+1.2 > q=0.3`) bumps $q: 0.300 \to 0.372$; 9 safe hits bring it back down by $9 \times 0.008 = 0.072$. Notice `max_br` improves automatically as remaining budget tightens near the end of the stream!
- **Q6 (Falsification):** Rejected if `ACIQuantileGuard` fails to cut `AutoBench` `p99_br` and `pct_gt_105` below unguarded `EWMA-PM` / `TrainP99Guard` (`1.2879` max, `2.78% > 1.10`) OR if it sacrifices `> 0.15 pp` stationary ID quality (`PB-1`/`PB-4`).
- **Q7 (Target / Boundary):** Targets `Failure E` (`AutoBench-2026-10` heavy-tail overruns, `G17`). Boundary: cannot prevent a single catastrophic spike on the *final* queries if remaining budget is tiny and the spike occurs on an arm whose $q_{m,\tau}$ hasn't yet seen a tail event.

#### T3B-02: `StaticUcbKappa` (`predictors.py:128`)
- **Q1 (Math & API):** Existing `ExAnteRoutingPredictors.predict_cost(feats, ucb_kappa=kappa)` ([predictors.py:128-129](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L128-L129)):
  $\hat{c}_{t,m} = \max(\exp(\operatorname{clip}(\widehat{\log C}_{t,m}, -18, 2) + \kappa \hat{\sigma}_{\log,m}) - 10^{-7},\, 10^{-8})$, where $\hat{\sigma}_{\log,m}$ is training residual std.
- **Q2 (Hyperparameters):** $\kappa \in \{0.5, 1.0\}$ (1 parameter).
- **Q3 (Parity):** Strictly `id_train` residual std.
- **Q4 (Cost):** Zero extra runtime overhead.
- **Q5 (Whiteboard):** *"Inflates every model's predicted cost by $\kappa$ training standard deviations before routing."* **Example:** If $\hat{\sigma}_{\log} = 0.5$ and $\kappa=1.0$, every cost prediction is multiplied by $e^{0.5} = 1.65\times$.
- **Q6 (Falsification):** Rejected if inferior to `ACIQuantileGuard` on `AutoBench` Pareto quality vs `pct_gt_105` (expected to over-penalize noisy-but-cheap arms and lose stationary quality).
- **Q7 (Target / Boundary):** Static tail-control baseline; fails when test OOD tail dispersion exceeds train-ID $\hat{\sigma}_{\log,m}$ or when $\kappa$ distorts cost-quality scoring everywhere.

#### T3B-03: `TrainP99Guard` (Existing Path B Baseline)
- **Q1 (Math & API):** Existing baseline from `run_final_evaluation.py:465`:
  `p99_guard = clip(quantile(C_train / max(C_hat_train, 1e-8), 0.99), 1.0, 10.0)` passed as `reserve_c_mult` in `aff_mask = (c_eff * p99_guard) <= max_aff * 1.15`.
- **Q2 (Hyperparameters):** Fixed quantile `0.99` (0 free params).
- **Q3–Q4:** Strictly `id_train`; `O(1)` online.
- **Q5 (Whiteboard):** *"Multiplies the affordability check by the single worst 99th-percentile cost-prediction miss seen during training."*
- **Q6–Q7 (Baseline Anchor):** Already empirically shown in `table_pb4_budget_tails.md` to still leak **`max_br = 1.2879`** (`2.78% > 1.10`) on `AutoBench-2026-10`, serving as the exact control bar that `ACIQuantileGuard` must beat!

---

## 5. Master Summary & Pre-Registered Promotion Matrix

| Track | Candidate | Tunable Params | CPU Cost (1-Thread) | Target Failure | Primary Falsification Gate |
|---|---|---|---:|---|---|
| **T1** | `Huber(logC)` / `ElasticNet` / `Lasso` | `1–2` ($\alpha, \rho$) | `12–117 ms`/arm | Outlier / sparse LODO | Beats `Ridge` `Log-MAE` by $\ge 0.01$ or `PD-Base` $\ge +0.05$ pp |
| **T1** | `GammaGLM` / `TweedieGLM(1.5)` | `1` ($\alpha$) | `79–602 ms`/arm | Dollar heteroscedasticity | Beats `Ridge` `$MAE` ($\ge 2\%$) or `PD-Base` ($\ge +0.05$ pp) |
| **T1** | `QuantileLinear(0.50/0.80)` | `1` ($\alpha$, `dense`) | `1,071 ms`/arm | Heavy tails / tail guard | `q50`: `Log-MAE` $\ge 0.01$; `q80`: cuts `>1.05` tails |
| **T1** | `Spline+Ridge(logC)` | `2` (`n_knots=5, alpha`) | `~20 ms` total | `Failure D` length curve | Beats `Ridge(dense)` `Log-MAE` & `PD-Base` ($\ge +0.05$ pp) |
| **T1** | `HistGBR(gamma/mae/q80)` / `ET` / `RF` / `MLP` | `0–2` (frozen tree/MLP) | `0.9–1.9 s` (`ET/MLP/HGB`) | Non-linear QA-LODO / tails | Beats `HistGBR(logC)` on QA-LODO or `AutoBench` tails |
| **T1** | `Factorized-Token-Ridge` / `HGB` | `1–2` ($\alpha_{\text{in}}, \alpha_{\text{out}}$) | `15 ms` / `1 s/arm` | Token inflation (`SPROUT/FB`) | Beats direct `logC` on `Log-MAE` & feeds `FTTC` |
| **T2** | `OnlineSGDSq` / `Huber` / `PA` / `NLMS` | `1–2` ($\eta$ or $C,\epsilon$) | `< 0.03 ms/q` | `Failure B` / `O(p)` ctx | Matches/beats `EWMA-PM` or `BiCaR-Shared` ($\ge +0.05$ pp) |
| **T2** | `SlidingWindowRidge(60)` / `MedianPM(40)` | `1–2` ($W, \lambda$) | `0.09` / `0.03 ms/q` | Sharp bursts / 50% spikes | Beats `BiCaR-Shared` on `mid_burst` or `EWMA-PM` on spikes |
| **T2** | `AdaptiveEwmaPM` | `2` ($\gamma_{\min}, \gamma_{\max}$) | `< 0.02 ms/q` | `Failure B` inertia | Faster hike recovery without `AutoBench` loss ($>0.05$ pp) |
| **T2** | `CusumEwmaPM` / `PageHinkleyEwmaPM` | `2` ($k, h$ or $\delta, \lambda$) | `< 0.02 ms/q` | Post-warmup shocks | `< 50%` hike recovery steps vs `EWMA-PM` |
| **T2** | `HuberEwmaPM` / `RobustCusumEwmaPM` | `2` ($\delta_h, h$) | `< 0.02 ms/q` | Spikes + sustained shocks | Beats `Huber` on shocks AND `Cusum` on `AutoBench` |
| **T2** | `MarginWeightedEwmaPM` / `BiCaRShared` | `1` ($\tau_m$) | `< 0.03 ms/q` | Boundary focus (audit) | Must beat unweighted by $\ge +0.10$ pp without hike tax |
| **T2** | **`SignRunEwmaPM`** *(Mod G Discovery)* | `2` ($k_{\text{run}}=4, \delta_0=0.25$) | `< 0.02 ms/q` | Scale-free shocks + spikes | Beats `EWMA-PM` on shocks with $0$ spike false resets |
| **T3A** | **`FTTC-Receipt`** / `KnownTariff+OutTok` | `2` ($\gamma_{io}, \gamma_{\text{tok}}$) | `< 0.04 ms/q` | Tariff + verbosity shift | Beats `Receipt-IO` & `EWMA-PM` on combined token+rate shift |
| **T3B** | **`ACIQuantileGuard`** vs `StaticUcb` / `P99` | `2` ($\tau=0.90, \eta_q=0.08$) | `< 0.005 ms/q` | `Failure E` tail overruns | Cuts `AutoBench` `p99_br` & `pct_gt_105` below `TrainP99` ($\le 0.15$ pp ID cost) |
