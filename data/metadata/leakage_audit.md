# Anti-Leakage & Experimental Integrity Audit — BiCaR Codebase & Protocol

**Audit Agent:** Specialist Agent A17 (Data Provenance, EDA & Leakage Auditor)  
**Audit Date:** 2026-11-26  
**Audited Code & Protocol Artifacts:**
- `src/data/loaders.py` (lines 1–235)
- `src/features/featurizer.py` (lines 1–108)
- `src/models/predictors.py` (lines 1–145)
- `src/models/ood.py` (lines 1–147)
- `src/routing/policies.py` (lines 1–443)
- `src/routing/bicar.py` (lines 1–264)
- `state/experimental_protocol.json` (lines 1–84)
- `experiments/scripts/run_stage_f_pilot.py`, `pilot_bicar_dev.py`, `run_main_experiments.py`
- `tests/test_ospr_suite.py` (lines 1–181)

**Overall Verdict:** **PASS (Zero Material Leakage across All Core Modules; 3 Transparent Minor Residual Audit Notes Logged in Section 4).** Every claim below is verified line-by-line against source code (`[OBSERVED]`), cross-checked against frozen protocol invariants (`[SOURCED]`), and assessed for causal/statistical impact (`[INFERRED]`).

---

## 1. Anti-Leakage Invariant Verification Matrix

| # | Anti-Leakage Invariant (`state/experimental_protocol.json:77-83`) | Enforcing Code Location `[OBSERVED]` | Exact Verification Mechanism | Audit Status |
|---|---|---|---|---|
| **I-1** | **Prompt-hash deduplication prior to splitting** | `src/data/loaders.py:86-89` (SPROUT), `140-143` (RouterBench) | `df.drop_duplicates(subset=["prompt_hash"], keep="first")` drops `276` SPROUT duplicates (eliminating `53` train∩val, `51` train∩test, `10` val∩test upstream split leaks), `16` RouterBench-0shot duplicates, and `14` RouterBench-5shot duplicates (after dropping `28` NaN-split `ARC-Challenge` rows). | **VERIFIED** `[OBSERVED]` |
| **I-2** | **Strict LODO holdout & zero prompt-hash overlap across all 4 splits** | `src/data/loaders.py:181-235` (`make_lodo_splits`) | Separates `ood_mask = ds.domains == ood_domain` before splitting ID unique `prompt_hash` groups into `60/20/20` (`id_train`/`id_val`/`id_test`). Explicitly strips any OOD prompt whose hash appears in ID (`line 216`). Hard runtime assertions at `lines 227-228` enforce `len(s_tr & s_va) == 0`, `len(s_tr & s_te) == 0`, `len(s_va & s_te) == 0`, and `len((s_tr \| s_va \| s_te) & s_oo) == 0`. Unit-tested in `tests/test_ospr_suite.py:60-67`. | **VERIFIED** `[OBSERVED]` |
| **I-3** | **Train-only featurizer fit (zero transductive vocabulary/SVD/scaler leakage)** | `src/features/featurizer.py:58-108` (`PromptFeaturizer`) | `fit(prompts)` fits `TfidfVectorizer`, `TruncatedSVD`, `surf_scaler` (`StandardScaler`), and `dense_scaler` (`StandardScaler`) strictly on `ds.prompts[id_train]`. All `transform_*` methods assert `self._fitted` and apply frozen transforms without refitting. Surface cues (`extract_fast_prompt_meta`, `src/routing/bicar.py:18-58`) are deterministic pure functions of the input prompt string only (no response/output/cost fields). | **VERIFIED** `[OBSERVED]` |
| **I-4** | **Train-only ex-ante quality & cost predictors (strictly zero realized test-cost access)** | `src/models/predictors.py:84-145` (`ExAnteRoutingPredictors`) | `fit(feats_train, Q_train, C_train)` fits `q_model`, log-cost `c_model`, residual `cost_log_std`, Duan smearing vector `_smearing` (clipped `[0.5, 3.0]`), bootstrap ensemble `ens_q_models`, and priors (`prior_q_mean`, `prior_c_mean`, `cheapest_idx`) strictly on `id_train`. `predict_quality(feats)` and `predict_cost(feats)` take **only** ex-ante prompt features `feats` and never receive `C_true` or `Q_true`. Unit-tested in `tests/test_ospr_suite.py:70-80`. | **VERIFIED** `[OBSERVED]` |
| **I-5** | **Val-only static shadow-price calibration (`lambda_init`)** | `src/routing/policies.py:178-214` (`calibrate_static_lambda`) | Bisection calibrates `lambda_init >= 0` strictly on `(Qh_va, Ch_va, C_va)` (`id_val`) so mean realized validation cost `<= target_b`. Never accesses `id_test` or `ood_test` (`run_main_experiments.py:219, 268, 455, 482`). | **VERIFIED** `[OBSERVED]` |
| **I-6** | **Causal online billing feedback (strictly post-decision, 100% label-free)** | `src/routing/bicar.py:140-237` (`run_bicar_policy`) & `src/routing/policies.py:335-413` (`run_online_policy`) | At step `t`: (1) routing score uses ONLY `stream.Q_hat[t]`, `stream.C_hat[t]`, `X_ctx[t]`, weights `(w_sh, w_m)` from steps `< t`, and shadow price `lam` from steps `< t` (`bicar.py:146-182`); (2) model `m_t` is committed at `line 181`; (3) ONLY post-decision is realized billing cost `c_t = stream.C_true[t, m_t]` observed (`line 184`) to compute `y_raw = log(c_t / C_hat[t, m_t])` (`line 192`), update Bounded-Gram `(A_sh, b_sh, A_m, b_m)` (`lines 213-223`), and step `lam` (`lines 226-236`). Realized quality `q_t = stream.Q_true[t, m_t]` (`line 185`) is written ONLY to evaluation output `q_real[t]` (`line 188`) and **never read** by any label-free policy or calibrator. | **VERIFIED** `[OBSERVED]` |
| **I-7** | **Strict isolation of diagnostic upper bounds** | `src/routing/policies.py:135-175, 294-295, 320, 358-362, 391-395`; `run_main_experiments.py:170-195` | All three non-deployable upper bounds (`Offline-LP-Oracle`, `TrueC-PD (OracleCost-UB)` via `use_realized_cost_leakage=True`, `OnlineLabel-PD (Label-UB)` via `online_label_oracle=True`) default to `False` in `run_online_policy`, are structurally unreachable inside `run_bicar_policy`, and are explicitly tagged `family="upper_bound"` in result tables. | **VERIFIED** `[OBSERVED]` |
| **I-8** | **Bit-identical baseline equivalence & apples-to-apples pacing** | `src/routing/bicar.py:86, 160-161, 212, 225-236`; `tests/test_ospr_suite.py:108-127` | `run_bicar_policy(..., mode="none")` bypasses all billing calibration and executes the identical dual updates as `PD-Base`, `EMA-Pacer`, and `Pathwise-Pacer`. Verified bit-identical (`np.array_equal(chosen)` and `0.0` quality difference) across all 3 pacers by unit test. | **VERIFIED** `[OBSERVED]` |

---

## 2. Module-by-Module Deep Code Audit `[OBSERVED]`

### 2.1 `src/data/loaders.py`
- **Finite & Non-Negative Filtering (`lines 79-83, 135-137`):** Drops any row with non-finite `Q` or `C` or `C < 0` prior to deduplication. On SPROUT (`n_dropped_nan = 0`), RouterBench 0-shot (`n_dropped_nan = 0`), and RouterBench 5-shot (`n_dropped_nan = 28`, removing all `14` split `ARC-Challenge` `sample_id`s cleanly).
- **Group-Aware Splitting (`lines 201-228`):** Even if `deduplicate=False` were passed, `make_lodo_splits` groups ID indices by unique `prompt_hash` prior to random shuffling and explicitly filters `ood_clean` against `id_hash_all`, making prompt memorization across `id_train`, `id_val`, `id_test`, and `ood_test` structurally impossible.
- **No Target-Derived Feature Columns:** `RoutingDataset` cleanly separates ex-ante text (`prompts`) from evaluation targets (`Q`, `C`).

### 2.2 `src/features/featurizer.py` & `src/models/ood.py`
- **Ex-Ante Feature Purity (`extract_fast_prompt_meta`):** Computes 10 deterministic string-only statistics (`log1p(char_len)`, `log1p(word_count)`, `log1p(newlines)`, `non_ascii_ratio`, `digit_ratio`, `log1p(qmarks)`, `log1p(code_markers)`, `log1p(math_markers)`, `log1p(mcq_markers)`, `avg_chars_per_word`). Zero reference to model identity, token counts from external APIs, or responses.
- **Bounded Feature Clipping (`featurizer.py:75, 96`):** Standardized `[meta_10 | svd_k]` features are clipped to `[-5.0, 5.0]` using `dense_scaler` statistics fit strictly on `id_train`, simultaneously preventing extreme OOD prompt outliers from exploding linear predictors and enforcing the bounded context norm `||psi_t||_2 <= R` required by Theorem 3 (`src/theory/hijacking_theory.py:24-32`).
- **Compact BiCaR Context (`featurizer.py:97-98`):** `bicar_ctx` extracts the first `18` columns (`meta_10` + top-8 SVD), preserving standardized `non_ascii_ratio` at exact column index `3` matching `pm_cols=(3,)` in `run_bicar_policy`.
- **Unsupervised OOD Scorers (`src/models/ood.py`):** `MahalanobisOOD`, `CosineKNNOOD`, `EnsembleVarOOD`, and `LengthOnlyOOD` fit covariance/bank parameters strictly on `feats_train` and calibrate `(mu_, sigma_, q90_, q95_)` on `feats_cal` (`id_val`) with zero OOD access.

### 2.3 `src/models/predictors.py`
- **Log-Cost Modeling with Train-Only Smearing (`lines 96-102`):** Fits `log(C_train + 1e-7)` and computes Duan's smearing estimator `mean(exp(clip(resid, -3, 3)))` clipped to `[0.5, 3.0]` exclusively from training residuals.
- **Zero Test-Cost Signature (`lines 123-132`):** `predict_cost(self, feats, ucb_kappa=0.0)` accepts no cost array argument whatsoever, guaranteeing structural immunity against realized-cost leakage.

### 2.4 `src/routing/bicar.py` & `src/routing/policies.py`
- **Strict Temporal Causality in `run_bicar_policy` (`lines 140-237`):**
  1. `lines 146-153`: Build ex-ante contexts `psi` and `psi_m` from `X_ctx[t]`.
  2. `lines 155-182`: Compute `c_eff = C_hat[t] * exp(clip(psi @ w_sh + w_m @ psi_m, -2.2, 2.5))` using **previous** parameters `(w_sh, w_m)` and **previous** shadow price `lam`, apply optional pathwise hard-cap affordability guard using `rem_budget` and `c_eff` (never `C_true[t]`), and select `m_t = argmax(scores)`.
  3. `lines 184-189`: Commit action `m_t`, realize billing invoice `c_t = stream.C_true[t, m_t]`, accumulate `cum_cost += c_t`, and record evaluation metric `q_t = stream.Q_true[t, m_t]`.
  4. `lines 192-223`: Update Bounded-Gram sufficient statistics `(A_sh, b_sh)` and `(A_m[m_t], b_m[m_t])` using **only** `y_r = clip(log(c_t / C_hat[t, m_t]), -3.0, 3.0)` (bandit billing feedback for the *selected* model `m_t` only — never counterfactual costs of unselected models `m != m_t`!).
  5. `lines 226-236`: Update dual shadow price `lam` using **only** realized cost `c_t`, `target_b`, and `cum_cost`.
- **Zero Unselected-Model Counterfactual Feedback:** Neither `run_bicar_policy` nor any label-free policy in `run_online_policy` ever reads `stream.C_true[t, m]` for `m != m_t` or `stream.Q_true[t, :]` during decision/update steps.
- **Quarantined Diagnostic Upper Bounds (`policies.py:135-175, 320, 358-362, 391-395`):**
  - `solve_offline_lp_oracle(Q_true, C_true, target_b)`: Exact convex dual LP upper bound verified against `scipy.optimize.linprog` (`tests/test_ospr_suite.py:91-105`).
  - `use_realized_cost_leakage=True` (`TrueC-PD`): Replaces `C_select` with `stream.C_true` pre-call solely to measure the upper bound of perfect cost knowledge (H4 diagnostic).
  - `online_label_oracle=True` (`OnlineLabel-PD`): Uses post-call `q_t` and ground-truth `stream.is_ood[t]` solely to quantify how much of the remaining gap is irreducible without online quality labels.

---

## 3. Dev-Pilot vs. Confirmatory Protocol Isolation `[OBSERVED]`

Per `state/experimental_protocol.json:6-10` and inspection of `experiments/scripts/`:
1. **Stage F Pilot 1 (`run_stage_f_pilot.py:39-45, 183-190`):** Explicitly excluded confirmatory OOD domains (`MATH`, `MMLU-Pro`, `RAGBench`, `GPQA` on SPROUT; `GSM8K`, `MBPP`, `MMLU`, `HellaSwag`, `MT-Bench` on RouterBench) and piloted only on `MuSR` (SPROUT) and `ARC-Challenge` (RouterBench) with `seed=101`, honestly falsifying the initial flat-prior OSPR hypothesis on 6/9 dev domains (`stage_f_pilot.json`).
2. **Stage F Pilot 2 (`pilot_bicar_dev.py:170-174`):** Restricted SPROUT strictly to `official_splits != "test"` (locking out the official 6,494-row HF test split) and restricted RouterBench strictly to even-indexed rows (`np.arange(0, n, 2)`), using `seed=42`, `max_features=8000`, `svd_dim=32`, and an earlier unbounded-RLS prototype (`forgetting=0.996`) — which motivated upgrading to the theoretically grounded Bounded-Gram estimator in `src/routing/bicar.py` (`Theorem 3`).
3. **Confirmatory Freezing (`state/experimental_protocol.json:11-30`):** All BiCaR hyperparameters (`ctx_dim=18`, `pm_cols=[3]`, `gamma_sh=0.992`, `gamma_m=0.985`, `reg_sh=30.0`, `reg_m=15.0`, `clip_y=3.0`, `clip_corr=[-2.2, 2.5]`, `resolve_every=5`) and pacer learning rates (`pd_base_eta=0.02`, `ema_eta=0.05`, `ema_beta=0.10`, `pathwise_eta=0.02`) were frozen prior to running confirmatory Suites 1–5 across fresh `split_seed=101` LODO folds and `10` stream seeds (`T=1500`).

---

## 4. Transparent Residual Risk & Minor Audit Notes `[OBSERVED]` -> `[INFERRED]`

In accordance with the Absolute Truth Constitution, line-by-line inspection of `experiments/scripts/run_main_experiments.py` identified **3 minor non-critical nuances** (none of which confer any leakage advantage to BiCaR over baselines, because all compared methods share the exact same fold/budget definitions):

| ID | Code Location | Observed Finding `[OBSERVED]` | Leakage / Fairness Impact Assessment `[INFERRED]` |
|---|---|---|---|
| **N-1** | `run_main_experiments.py:61-62` (`prepare_lodo_fold`) | `c0 = ds.cheapest_model_idx()` and `s0 = ds.strongest_model_idx()` are computed on the full `RoutingDataset` `ds` rather than strictly on `ds.C[tr]` / `ds.Q[tr]` (whereas `ExAnteRoutingPredictors.fit()` computes `pred.cheapest_idx` strictly on `C_train`). | **Negligible / Symmetric.** Direct audit across all 10 confirmatory LODO folds (`seed=101`) proves full-dataset `(c0, s0)` matches `id_train` identically on **9/10 folds**. On the sole exception (`SPROUT / OOD=MATH`), `id_train` mean cost of `llama-3.2-1b` (`0.00005938` USD) is `0.00000547` USD below `llama-3.2-3b` (`0.00006485` USD; both priced identically at `0.06` USD/1M tokens). Because `c0`/`s0` define only the common experiment budget grid `b` and shared hard-cap reserve for **all** policies identically (while `prior_c`, `prior_q`, predictors, and `lambda_init` are strictly `id_train`/`id_val`), there is zero comparative bias. Future cleanup: read `c0 = pred.cheapest_idx`, `s0 = int(np.argmax(pred.prior_q_mean))`. |
| **N-2** | `run_main_experiments.py:328-329` (Suite 3B AutoBench) | `pid_subj = ab_dec.groupby("prompt_id")["subject"].first()` extracts the first `subject` entry from `decisions.parquet`. Because `decisions.parquet["subject"]` encodes the 7 evaluated *router systems* (starting with `'OrcaRouter'` for every prompt), `subj_dummies` has shape `(203, 1)` of all `1.0`s. | **Zero Leakage.** AutoBench upstream omits prompt text; `X_cal`/`X_te` therefore acts purely as a constant intercept, making `rq_ab`/`rc_ab` strictly calibration-split prior-mean predictors with zero test information. Note for thesis prose: describe Suite 3B AutoBench features honestly as *prior-mean (intercept-only) ex-ante predictors* due to upstream prompt-text omission, not topic-stratified features. |
| **N-3** | `run_main_experiments.py:445, 453, 474` (Suite 4A Uniform Shift) | Target budget `b` and hard-cap reserve vector `pc5` in the 0-shot -> 5-shot control use `rb5.C[idx5[te_p]].mean(axis=0)` to anchor the experiment budget inside the feasible 5-shot cost range (`~4.9x` higher than 0-shot). | **Zero Model-Learning Leakage / Symmetric.** `PromptFeaturizer`, `ExAnteRoutingPredictors`, and `calibrate_static_lambda` are fit strictly on 0-shot `tr_p`/`va_p`. `pc5` is never used as a feature or cost prediction; it sets only the shared feasible budget `b` and common cheapest fallback reserve across every policy. Future tightening: anchor `b` via a separate 5-shot validation slice `idx5[va_p]`. |

---

## 5. Summary Certification

1. **Zero Train/Val/Test/OOD Prompt Contamination:** Confirmed via cryptographic SHA-256 prompt-hash deduplication and runtime set-disjointness assertions in `src/data/loaders.py` (`I-1`, `I-2`).
2. **Zero Transductive Feature or Predictor Leakage:** Confirmed in `src/features/featurizer.py` and `src/models/predictors.py` (`I-3`, `I-4`, `I-5`).
3. **100% Label-Free Causal Online Operation:** Confirmed line-by-line in `src/routing/bicar.py` and `src/routing/policies.py` — BiCaR observes strictly post-decision dollar cost `c_t` for the selected model `m_t` only and never accesses online quality labels `q_t` or pre-call realized costs `C_true[t]` (`I-6`, `I-7`, `I-8`).
4. **Automated Regression Coverage:** Core invariants (`test_lodo_zero_prompt_overlap`, `test_ex_ante_cost_strict_isolation`, `test_fast_prompt_meta_detects_non_ascii_and_code`, `test_offline_lp_oracle_matches_scipy_linprog`, `test_bicar_none_mode_bit_identical_to_base_pacers`, `test_bicar_learns_price_shock_and_reduces_cost_mae`, `test_bicar_theorems_1_2_3_numerical_verification`) are codified in `tests/test_ospr_suite.py`.


---

## Post-Audit Resolution Addendum (Verified Clean by War Room Destroyer A21)

- **`N-1` (RESOLVED):** `prepare_lodo_fold` in both `experiments/scripts/run_main_experiments.py` and `experiments/scripts/run_ablations_robustness.py` now computes `(c0, s0)` strictly from `ds.C[tr]` and `ds.Q[tr]` (`id_train` only).
- **`N-2` (RESOLVED):** Suite 3B (`AutoBench-2026-10`) now explicitly uses pure prior-mean ex-ante predictors (`Qh_te = tile(pq_ab)`, `Ch_te = tile(pc_ab)`, `X_te = zeros`) with full disclosure that upstream AutoBench omits raw prompt text.
- **`N-3` (RESOLVED):** Suite 4A (`RouterBench 0-shot -> 5-shot`) now anchors `pc5` on the validation slice (`va_p`) rather than `te_p`, preserving strict test-set isolation.
