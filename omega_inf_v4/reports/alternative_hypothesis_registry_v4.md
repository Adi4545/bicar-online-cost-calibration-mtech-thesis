# Alternative Hypothesis Registry & Evaluation Criteria (`omega_inf_v4`, Sections 26–27)

**Role:** Critic & Hypothesis Pre-Registration Auditor (Div G Roles 31, 32, 35)  
**Date:** `2026-11-27`  
**Purpose:** Pre-register the five competing causal explanations (**Hypotheses A–E**) and the **Section 26–27** falsification/acceptance rules before `omega_inf_v4` builders finalize out-of-sample evaluations (`@ctrl-scientist`, `@qual-scientist`, `@probe-scientist`, `@bottleneck-synth`).

---

## 1. Registry of Competing Hypotheses (Hypotheses A–E)

### Hypothesis A — Controller Horizon Pacing & Oscillation Stabilization (`H_A`)
- **Causal Claim:** The primary deployable bottleneck in `omega_inf_v1/v2` was primal-dual step-size over-oscillation (`eta = 0.02` vs. damped `eta = 0.005`), and replacing fixed `eta = 0.005` with principled horizon-aware pacing $\eta(T) = c / \sqrt{T}$ (or anytime $\eta_t = c / \sqrt{t + t_0}$) resolves the short-horizon (`WinoGrande T=600`, `-0.25 pp` under `eta=0.005`) vs. long-horizon (`T >= 1000`) speed-stability trade-off.
- **Assigned Owner:** `@ctrl-scientist` (`horizon_pacing.py`, `exp_controller_and_factorial.py`), tested in `3×3` factorial across `Controller × Cost Calibration`.
- **Falsification Criteria (Section 26–27):**
  - *Confirmed* only if `horizon_sqrt` ($\eta(T) = c/\sqrt{T}$, with $c$ frozen strictly on `split_seed=101` dev) achieves **significant matched-spend Pareto & matched-quality `$` gains** over `pd_base (eta=0.02)` across `T in {300, 600, 1000, 3000}`, **eliminates or materially improves** the `WinoGrande T=600` shortfall relative to `pd_damped (eta=0.005)`, and passes global Holm correction without worsening `TrainP99` `max_br` on heavy tails (`EV4` / `AutoBench`).
  - *Falsified / Downgraded to Heuristic* if `horizon_sqrt` fails to beat `pd_damped (eta=0.005)` on short horizons (`T=300/600`) or underperforms `pd_damped` on `T=1000/3000`.

### Hypothesis B — Train-Only Quality Prediction, Pairwise BTL Ranking & Calibration (`H_B`)
- **Causal Claim:** A substantial fraction of `D1`'s `+2.05 pp` (`+8.08 pp` FusionBench) predictable quality gap can be captured legitimately without target-domain data by upgrading `Q_hat` strictly on `id_train` (+ `id_val` for Platt/Isotonic/per-model intercept) using better model classes (e.g., `LogisticRegression`, `HistGradientBoostingClassifier`, `ExtraTrees`, or `Pairwise-Diff-Ridge`/BTL ranking) that reduce pairwise model-ordering inversion rate near routing boundaries (`score_gap < 0.05`).
- **Assigned Owner:** `@qual-scientist` (`quality_tournament.py`, `exp_quality_tournament.py`).
- **Falsification Criteria (Section 26–27):**
  - *Confirmed* only if a dev-frozen train-only predictor or `id_val` calibration variant delivers statistically significant **matched-spend Pareto gains** (and lower pairwise inversion rate) over existing `Ridge-Dense` / `HistGBR-Reg` on **BOTH** sealed ID splits and **strictly zero-shot LODO unseen domains**, with **zero target-domain leakage** (verified by `@verifier-leak`).
  - *Falsified (Transfer Ceiling Confirmed)* if train-only predictor upgrades improve ID MSE/Brier/LogLoss/ranking yet collapse to null (`~0 pp` or negative under `Ovadia et al. 2019` shift miscalibration) on zero-shot LODO domains.

### Hypothesis C — Few-Shot Labelled Domain Probe Adaptation with Empirical-Bayes Shrinkage (`H_C`)
- **Causal Claim:** Because zero-shot OOD transfer hits a representation/prior ceiling (`H_B` null on unseen domains), probing a small *strictly disjoint* target-domain sample ($n \in \{5, 10, 20, 30, 50\}$ prompts $\times M$ models via balanced probing) with James-Stein / Empirical-Bayes residual shrinkage $\hat{Q}_{\text{adapt}} = \hat{Q}_{\text{src}} + \frac{n}{n+k}\bar{\delta}_{\text{probe}}$ closes a large share of the OOD quality gap, avoids bandit cold-death (`selected-arm-only`), and achieves **positive net matched-total-spend Pareto** (including probe inference + annotation costs) at practical break-even horizons $T^*$.
- **Assigned Owner:** `@probe-scientist` (`probe_adapter.py`, `exp_probe_adaptation.py`).
- **Falsification Criteria (Section 26–27):**
  - *Confirmed* only if (i) `Shrunk-Residual` (`w = n/(n+k)`, $k$ frozen on dev LODO) strictly beats `No-Adaptation` and `Direct-Probe-Mean` on diagnostic routing quality, (ii) balanced probing strictly beats `selected-arm-only` cold-death, and (iii) **net** matched-total-spend Pareto (subtracting $n \times M$ inference + $c_{\text{ann}}$ annotation cost amortized over $T$) achieves finite, realistic break-even $T^* \le 3000$ under $c_{\text{ann}} \in \{\$0.00, \$0.01\}$.
  - *Falsified / Economically Dominated* if probe overhead ($n \times M$ calls) destroys net Pareto for $T \le 1000$ or if $T^* > 10{,}000$ under $c_{\text{ann}} = \$0.10$.

### Hypothesis D — Conditional Necessity of Online Cost Calibration & Tail Guarding (`H_D`)
- **Causal Claim:** Online cost calibration (`EWMA-PM`, `BiCaR-Shared`, `SignRun-EWMA`) and `TrainP99` remain causally necessary—even after fixing controller pacing (`H_A`) and upgrading `Q_hat` (`H_B`/`H_C`)—specifically under non-stationary tariff shocks (`A1`), linear-backbone covariate shifts (`RB:MBPP`), and heavy-tailed reasoning bursts (`AutoBench`, `Frontier_Tight`).
- **Assigned Owner:** `@ctrl-scientist` (`3×3` factorial) & `@bottleneck-synth` (6-factor causal decomposition).
- **Falsification Criteria (Section 26–27):**
  - *Confirmed (Regime-Conditional)* if the `Controller × Calibration` factorial shows statistically significant **Calibration main effects / interactions** on `A1` tariff shocks (`EWMA-PM` vs `None`) and linear LODO (`BiCaR-Shared`), while `TrainP99` reduces `max_br` on `AutoBench` (subject to Proposition 5 tight-tail limits).
  - *Falsified* if upgrading `Q_hat` or `eta(T)` renders online cost calibration redundant (`~0.0 pp`) even on `A1` tariff shocks.

### Hypothesis E — Structural Ceiling, Irreducible Outcome Noise & Oracle-Leakage Retraction (`H_E`)
- **Causal Claim:** Most (`~88%`) of the outcome-oracle gap (`+17.45 pp`) is irreducible per-query noise; `v3`'s `+2.05 pp` (`+8.08 pp` FusionBench) `E_Q_Proxy` headroom was materially inflated by K-fold target-domain leakage in `fit_oof_eq_proxy` (`pool_idx = tr+va+te+ood`); consequently, **zero-shot train-only `Q_hat` (`H_B`) faces a fundamental OOD domain-shift ceiling** that only target-domain labelled supervision (`H_C`)—or target-domain oracle access—can bridge, creating a sharp Pareto-vs-Cost trade-off rather than a free lunch.
- **Assigned Owner:** `@claim-auditor` (`eq_proxy_oracle_audit.md`) & `@bottleneck-synth` (`exp_causal_bottleneck_v4.py`).
- **Falsification Criteria (Section 26–27):**
  - *Confirmed* if `@claim-auditor` demonstrates that removing target-domain OOD rows from `fit_oof_eq_proxy` collapses its OOD gain toward legitimate train-only `Q_hat`, AND `@bottleneck-synth`'s 6-factor decomposition confirms a large remaining gap `[ORACLE: E_Q_Proxy] - Best_TrainOnly_Q` that only disjoint target-domain probing (`H_C`) recovers.

---

## 2. Section 26–27 Mandatory Evaluation & Decision Criteria (Binding on All `v4` Builders)

1. **Strict Firewall & Quarantine (Zero Exceptions):**
   - `split_seed=101` / `Dev25` ONLY for all hyperparameter tuning (`c`, `t0`, `eta*`, predictor selection, Platt/Isotonic/intercept fits, shrinkage `k`, `z_ood` thresholds). Freeze constants BEFORE running eval.
   - Zero target-domain leakage into train-only `Q_hat`, `C_hat`, featurizers, or `TrainP99`.
   - Strict probe-eval prompt disjointness in `H_C`; explicit labelling as **Few-Shot Labelled Domain Adaptation** (never "label-free").
   - Formal retraction of any deployable claim for `v3`'s `E_Q_Proxy` (tagged `[ORACLE: Target-Domain Pooled]`).
2. **Primary Evaluation Metrics (Dual Matched-Axes):**
   - **Matched-Realized-Spend Pareto Quality (`Δpp`):** Integrated over overlapping `mean_cost` ($/query) grid; raw `mean_quality` must NEVER be claimed as a win without checking Spearman spend confounding (`mean_dbr` vs `mean_dq`).
   - **Matched-Quality Dollar Savings (`%` & `$/1k`):** Computed via monotone cumulative-max upper hull (`matched_quality_dollar_savings`).
   - **Safety & Stability Metrics:** `mean_br`, `p99_br`, `max_br`, `%>1.05`, `std(lambda)`, `hard_cap_fallback_rate`.
   - **Probe Economics:** Both (a) gross diagnostic quality and (b) **net matched-total-spend** including $n \times M$ inference USD + $c_{\text{ann}} \in \{\$0.00, \$0.01, \$0.10\}$ over $T \in \{300, 600, 1000, 3000, 10000\}$ and exact break-even $T^*$.
3. **Statistical Inference & Simplicity (Rule D):**
   - Cluster-level paired inference (Wilcoxon signed-rank + cluster bootstrap 95% CIs + Holm-Bonferroni correction across pre-registered families and global test count).
   - **Rule D (Parsimony Gate):** Any added algorithmic complexity over `EWMA-PM|pd_damped` + `TrainP99` that fails global Holm significance or adds `< +0.05 pp` net gain is **rejected/demoted** and recorded in the Negative Results Ledger.
4. **Honesty & Hygiene Rules:**
   - All `0%` primitive novelty acknowledged upfront; `arXiv:2604.09613` strictly banned (use `arXiv:2604.08075`); all previously evaluated splits (`SPROUT`/`RouterBench` `{202, 303}`, `AutoBench Sealed25`, `v3` `R2-Bench`/`xRouteBench` `seed=202`) disclosed accurately rather than mislabeled as "fresh unseen".
