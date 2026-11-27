# Negative-Results Technical Compendium (`A7`) — `omega_inf_v3`

**Auditor:** Subagent W2-3 — Negative-Results & Mathematical Audit Scientist (Division G Roles 35, 36, 37)  
**Scope:** Consolidated synthesis of all eliminated, falsified, non-significant, and structurally confounded methods across **Lineage 1** (`main` / `rescue` / `path_b`), **Lineage 2** (`omega_inf_v2`: `30` dev eliminations + `6` out-of-sample falsifications), and **Lineage 3** (`omega_inf_v3` Wave 1 diagnostics `D1`–`D4`).  
**Policy:** Zero silent suppression. Every number below is taken directly from verified on-disk source artifacts and experimental tables.

---

## Primary Evidence Sources

- **Lineage 1 (`main` / `rescue_v3` / `path_b`):** [previous_method_registry.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/previous_method_registry.json), [hostile_peer_review.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md), [verified_review_claim_ledger.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/verified_review_claim_ledger.md)
- **Lineage 2 (`omega_inf_v2`):** [negative_findings_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/reports/negative_findings_report.md), [verified_review_claim_ledger.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/verified_review_claim_ledger.md)
- **Lineage 3 (`omega_inf_v3` Wave 1):** [d1_oracle_headroom_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d1_oracle_headroom_report.md), [d2_length_quality_diagnostic_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d2_length_quality_diagnostic_report.md), [d2_temporal_predictive_value_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d2_temporal_predictive_value_report.md), [d3_routing_aware_cost_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d3_routing_aware_cost_report.md), [d4_budget_controller_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d4_budget_controller_report.md), [novelty_investigation_matrix_v3.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/novelty_investigation_matrix_v3.md)

---

## Executive Taxonomy of Failure Mechanisms

| Failure Mechanism Class | Representatives Across Lineages | Core Structural Cause |
|---|---|---|
| **1. Unregularized Forgetting / Covariance Blow-Up** | `BiCaR-UnboundedRLS`, `Joseph-Unreg-RLS` | Dormant features without persistent excitation inflate $P = V^{-1}$ as $\gamma^{-t}$, turning floating-point asymmetry indefinite (`min_eig = -5.89e3`, `exp` overflow). |
| **2. Collinear Hierarchical Coupling** | `BiCaR-Hier`, `BiCaR-Hier-Clip` | Shared & per-model intercepts leak `(75/173)` of single-arm shocks into all arms (`+0.212 nats` unshocked inflation) while `gamma_m = 0.985` slows forgetting `3.40x`. |
| **3. Residual-Loss Aggregation & Probe Tax** | `Agg-FS-PerModel`, `Agg-FS-Global`, `Agg-Equal-Log/Arith`, `StaleArmExplorer` (`EWMA-BA-Explore`, `Agg-FS-PM+Explore`) | Fixed-Share on `|log(c_t/c_hat)|` is misaligned with decision-boundary regret, splits updates `1/M` (`9.33x` latency), and probes burn `1.1%–12.75%` of budget in non-cut streams. |
| **4. Offline Cost-MAE vs. Routing Disconnect** | `Spline-Ridge`, `HistGBR-Gamma/LogSq/LogMAE`, `GammaGLM`, `FTTC-Receipt-*`, `MLP-Log`, `ElasticNet/Lasso-Sparse` | Lower offline `LogMAE` (`-18.7%` to `-30.5%`) with fixed $\hat{Q}$ fails to improve routing (`EV-1A` null); Duan smearing inflates `out_tok_hat` (`1.37x–1.89x`). |
| **5. Confounded Length Residuals & Zero Stationary Signal** | `LengthResid` stationary (`B1`), `Spec 0..3` raw correlation, `Silent-Swap` FP/FN traps | `35–51%` cap/truncation artifact + shared prompt difficulty (`Spec 4` flips SPROUT/AutoBench sign); `ACF_1 ~ 0` in i.i.d. streams (`AUC 0.487–0.522`); swaps flip or hide length. |
| **6. Reparameterized / Non-Smooth Cost Shaping** | `UnifMult`, `ExpStep`, `CloseCallQGap/Score`, `VarInflate/Jensen`, `PressUnif/Exp` | `UnifMult(alpha)` is algebraically identical (`0.000e+00` diff) to `(lambda_0, eta, lam_max)` scaling; step/margin/variance penalties distort quality slopes. |
| **7. Dual-Controller Oscillation & Warmup/Pathwise Collapse** | `pd_base(eta >= 0.02)`, `static_lam`, `pathwise`, `horizon_pd`, `warmup_*_guard` | Default `eta = 0.02` has `3.3x–5.8x` excess $\lambda_t$ oscillation (`5.3%` underspend); `pathwise`/`horizon_pd` chase early noise; warmup freezes let streams overspend early. |
| **8. Ex-Ante Tail Impossibility & Cold-Start Conformal Decay** | `EnforceHardCap`, `ACI-Q90`, `TrainP99` on `EV4A`, `TrueC-PD` on `Frontier HLE` | Post-call reasoning bills cannot be deterministically capped ex-ante (Prop. 5: `1.2883x` on `EV4A`); `ACI-Q90` (`q_0=0`) decays to `NoGuard`; `TrueC-PD` rejects `gpt-5`/`gemini-2.5-pro` on `HLE` (`r <= 0`). |

---

## Part I — Lineage 1: `main` / `rescue_v3` / `path_b` Preserved Failures

### 1.1 Unbounded RLS Numerical Explosion (`BiCaR-UnboundedRLS` & `Joseph-Unreg-RLS`)
- **Failure Mechanism:** Naive exponential-forgetting RLS without prior covariance regularization or covariance floor loses persistent excitation along dormant feature directions. Under `T=5000–6000` dormant-feature bursts (`Diag 6`), $P_t = V_t^{-1}$ expands at rate $\gamma^{-t}$, amplifying `1e-16` floating-point asymmetry into an indefinite covariance matrix and exponential overflow.
- **Empirical Evidence:**
  - `BiCaR-UnboundedRLS` (`Diag 6`): `mean_q` drops **`-2.45` to `-13.78 pp`**, OOD quality drops `0.3847 -> 0.2976` (clipped) / `0.2469` (unclipped), `||w_sh||` explodes to **`1.30e7`**, `min_eig = -5.89e3`, `max_eig = 4.05e11`, with **`14` `exp` overflows**.
  - `Joseph-Unreg-RLS` (`Diag 6`, `RouterBench Chinese-Eval`): Symmetrized Joseph form holds at `T=5000` (`min_eig = 1.64e-4`, `||w_sh|| = 17.56`), then explodes catastrophically by `T=6000` (**`max_eig = 1.246e15`**, `min_eig = -3.544e2`, `||w_sh|| = 76,655.5`).
- **Control Contrast:** Forward-Gram bounded Ridge (`BiCaR-Shared` / `BiCaR-Hier-Clip`) and `Chol-Reg-RLS` maintain `max_eig(P) <= 1/reg` (`3.333e-2` at `reg=30.0`), proving regularization or EFRA is mandatory.

### 1.2 Coupled Hierarchical Instability (`BiCaR-Hier` & `BiCaR-Hier-Clip`)
- **Unclipped vs. Clipped Parity:** Across `3,255` paired runs in Rescue v3, unclipped `BiCaR-Hier` and `BiCaR-Hier-Clip` produce **`90%–100%` exact `0.00000 pp` ties** (`S1 Ridge`: `0.73033` vs `0.73039`, `mean abs diff < 0.003 pp` on Suites `1, 2, 3, 4B`, `< 0.009 pp` on `4A`), while unclipped `BiCaR-Hier` lacks the `[-3, 3]` cross-residual clip ([baselines.py:280,288](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py#L280-L288)) required for Proposition 4's uniform norm bound.
- **Three Structural Defects in `BiCaR-Hier-Clip`:**
  1. **Collinear Shared-Intercept Leakage:** Both `w_sh` (`[1, bicar_ctx]`) and `w_m` (`[1, non_ascii]`) include intercepts, causing Gauss-Seidel alternating updates to converge to steady-state leakage $w_{\text{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335\, p_1 \Delta$ (`+0.212 nats` / `+23.6%` cost inflation on unshocked arms at `k=30`).
  2. **Slow Per-Model Forgetting & Heavy Shrinkage:** `gamma_m = 0.985` gives a `45.86`-visit half-life (`3.40x` slower than `EWMA-PM`'s `13.51` visits at `gamma_pm = 0.95`), paired with `7.5x` heavier shrinkage (`reg_m = 15.0` vs `2.0`).
  3. **Wall-Clock vs. Event-Time Decay Asymmetry:** `w_sh` decays every query while `w_m` decays per arm visit.
- **Empirical Falsifications:**
  - Reduces `LogMAE` universally (`10/10` S1 `p = 0.0020`), yet **loses to `EWMA-PM` on `8/9` pooled shock models (`-0.123 pp`, `p = 0.0117`; `0/8` excluding `deepseek-r1`, `p = 0.0078`) and `5/5` `S2B` models (`-0.193 pp`)**.
  - Loses to `BiCaR-Shared` on `S1` linear LODO (`+0.155` vs `+0.225 pp`; `EV-1B` `+0.09` vs `+0.15 pp`) and trails `SignRun-EWMA` on `EV-5` `SPROUT` (`-0.4687` vs `+0.1884 pp` `hgb`) and `Frontier` `hgb`.
  - On `AutoBench`, hits `max_br = 1.6860x` (`4.69% > 1.10`) without a tail guard.
- **Decoupled Counter-Diagnostic (`Expl-Decoupled`):** Removing the shared intercept + using fast `EWMA-PM` (`gamma=0.95`) fixed `100%` of `S2B` split `101` shock losses (`+1.084 pp` vs `PD`), **but** collapsed `S1 Chinese-Eval` from `+0.511 pp` (`BiCaR-Shared`) to `+0.018 pp` because fast per-model intercepts absorbed shared prompt shifts.

### 1.3 `Agg-FS-PerModel` & Path B Aggregation Failures (`PB-1`–`PB-5`)
- **Dev Over-Optimism vs. Out-of-Sample Collapse:** `Agg-FS-PerModel` won Path B dev `split 101` (`+0.810 pp`, `LogMAE 0.3578`), but collapsed out-of-sample across `16,145` `PB-1`–`PB-5` runs:

| Evaluation Suite | Scope / Sample | `Agg-FS-PerModel` Result | Comparator / Verdict |
|---|---|---|---|
| `PB-1` Non-Dev `{202,303}` Ridge Mixed | `n = 10` | `72.7889%` (`+0.326 pp` vs `PD-Base`) | **Statistically LOSES to `BiCaR-Shared`** (`72.8984%`, **`-0.1094 pp`**, `3/10` wins, `wilcoxon_p = 0.04883`); fails Holm vs `PD-Base` (`p = 0.08398`, `p_holm_family = 0.4199`, `p_holm_global = 1.0`); spend-confounded (`mean_dbr = +0.25%`, `rho = +0.0945, p = 0.0385`). |
| `PB-2` Non-Dev Price Drift | `n = 10` | Fails Holm vs `PD-Base` | `p_holm_family = 0.1367`, `p_holm_global = 0.5195`; NS vs `EWMA-PM` (`4/10` wins, `p = 0.9219`); ties `BiCaR-Hier-Clip` (`0.8223`); hits `max_br = 1.0999x` (`1.11% > 1.05`). |
| `PB-3` `AutoBench-2026-10` | `n = 72` | `0.9365` Ridge / `0.9294` HGB | **Below `PD-Base`** (`0.9383` Ridge / `0.9315` HGB); severe tail overrun **`max_br = 1.3729x`** (`NoGuard`, `4.17% > 1.10`) and **`1.2879x`** (`p99Guard`, `2.78% > 1.10`). |
| `PB-4` Fresh External (`LLMRouter-QA` + `FB PartialTest`) | `n = 46` | `+1.368 pp` vs `PD-Base` (`36/46`) | Passes global Holm vs `PD-Base` (`p_holm_global = 0.0481`) only by damping 4 losses, yet **fails H2H vs `EWMA-PM` (`19/46` wins, `wilcoxon_p = 0.9674`, `p_holm_family = 1.0`)**; **`0.00 pp`** on `PB4A/4C` QA-LODO (`+0.03/-0.25 pp`) despite `+4.69` to `+5.65 pp` `TrueC-PD` headroom. |
| Rule D vs `Agg-FS-Global` & Latency | `PB-1..5`, `EV-3` | `0.66435 ms/q` (Path B) / `0.2376 ms/q` (`EV-5`) | **`9.33x` slower than `EWMA-PM`** (`0.07117 ms/q`, `78.28 KB`) in Path B (`2.60x` slower in `EV-5`; `251.94 KB`); within `0.007–0.04 pp` of `Agg-FS-Global` (`p = 0.232–0.695`); loses to `SignRun-EWMA` on sealed `EV-3` (`0.6319` vs `0.6331`; `EV3C` `0.4064` vs `0.4144`). |

- **Root Causes:** (1) Fixed-Share updates on `|log(c_t / c_hat)|` (`LogMAE`), which is misaligned with KKT routing boundaries; (2) per-model weights split updates `~1/M`, causing lag on rare arms and `50/50` averaging on settled arms; (3) `O(M * K)` inner-loop cost.
- **Related Aggregators Eliminated:** `Agg-Equal-Arith` (`-0.124 pp` vs `Agg-Equal-Log` on dev, violates multiplicative log-billing), `Agg-Hedge-Global` / `Agg-DiscHedge-g97` (weight lock-in), `Agg-FS-a03-e4` (`291.8` hike recovery steps, `-0.225 pp` Combined Shift), `Agg-FS-3Exp` (adding `IdentityExpert` dilutes weights), `Agg-Equal-Log` (lags on `PB-2` hike recovery `455.7` vs `187.9` steps and `RB_MBPP_mixed` Pareto `+1.07` vs `+2.51 pp` `BiCaR-Shared`).

### 1.4 `StaleArmExplorer` Falsification (`EWMA-BA-Explore` & `Agg-FS-PM+Explore`)
- **Dev Overfit Reversal:** Retuned on dev `split 101` (`probe_cost_cap: 3.0 -> 12.0`, `stale_threshold: 80 -> 100`, `min_q_upside: 0.0 -> 0.03`) to lift `SP_cut02_rare_claude35` (`+0.32 pp`), then **falsified across every out-of-sample suite**:
  - `Agg-FS-PM+Explore` vs passive `Agg-FS-PerModel`: **`-0.130 pp`** on `PB-1` Ridge Mixed (`3/10` wins, `wilcoxon_p = 0.0273`), **`-0.116 pp`** on `PB-2` (`3/10`), **`-0.082 pp`** on `PB-4` Fresh (`19/46`; spend-quality `rho = -0.1630, p = 0.0017`), `0.6319` vs `0.6349` on `T=5000`, and **`4/4` `PB-5` matched-spend Pareto losses**.
  - `EWMA-BA-Explore` vs passive `EWMA-PM`: `-0.133 pp` on `PB-2` Non-Dev, `-0.091 pp` on `PB-1`, `-0.001 pp` on `PB-4`, `-0.107 pp` Pareto on `RB_MBPP_mixed`, and **slower** `PB-4` price-cut discovery (`323.0` vs `306.9` steps).
  - Periodic/Epsilon Ablations: `EWMA-Periodic40` imposed a **`12.75%` budget tax** (`-0.34 pp` dev `post-Q`); `EWMA-FixedEps02` imposed a **`2.23%` tax** (`-0.36 pp`, `248.9`-step cut discovery).
- **Root Cause:** Blind staleness probes fire `~15–16` times in stationary/non-cut streams, burning **`1.1%–2.63%`** of total budget $B$ on misallocated arms.

### 1.5 Additional Preserved Lineage 1 Negatives
- **`OSPR-PriorShrink` (`smooth_dist`):** Collapses `RB:MBPP` (`0.5825` vs `PD-Base 0.6353`, **`-5.28 pp`**; OOD `0.5485 -> 0.4297`) because shrinking $\hat{Q}$ toward ID `prior_q_mean` destroys prompt-specific quality discrimination.
- **`Hull-Pruned-PD`:** Global average upper-convex-hull pruning discards `11 -> 4` models, losing **`-7.59 pp`** on `RB:MBPP` (`0.5594` vs `0.6353`) by removing domain-specialist models.
- **`Static-Lambda` (`eta = 0`):** Collapses **`-5.24 pp`** on `S1` Ridge (`0.6764` vs `0.7288`, `23.68%` forced fallbacks).
- **`RunningAvg-PM`:** Infinite memory (`1/N` inertia) fails mid-stream tariff shocks (`S1` Ridge `-0.040 pp`, `3/10` wins, `p = 0.770`).
- **`MLP` (`src/models/predictors.py:58`):** Default `max_iter=40` terminated unconverged (`76–110` iters needed for cost), at `31.4–32.1s/fold` (`~100x` slower than Ridge).

---

## Part II — Lineage 2: `omega_inf_v2` Eliminations (`30` Dev + `6` Out-of-Sample)

### 2.1 Stage 1 — Eliminated Offline Cost Predictors (`14` Eliminated + `Ridge-Sparse`, `1,224` Dev Runs)

| Candidate | Runs | `dq_all` vs `Ridge-Dense` (pp) | `dq_pd` vs `Ridge-Dense` (pp) | `LogMAE` (vs `0.4737`) | `max_br` | `fit_sec` (vs `0.044s`) | Primary Elimination Reason |
|---|---:|---:|---:|---:|---:|---:|---|
| `ElasticNet-Sparse` | 54 | `-0.1366` | `-0.3047` | `0.5169` | `1.0159` | `464.16s` | `>10,000x` slower fit and negative routing quality |
| `Lasso-Sparse` | 54 | `-0.1502` | `-0.2669` | `0.5214` | `1.0155` | `581.27s` | `>13,000x` slower fit and negative routing quality |
| `Huber-Dense` | 63 | `-0.0974` | `-0.2026` | `0.5236` | `1.0150` | `7.08s` | Degrades quality (`-0.614 pp` `RB:MBPP` `PD-Base`) & `LogMAE` |
| `ElasticNet-Dense` | 63 | `-0.0035` | `+0.0150` | `0.4810` | `1.0070` | `5.78s` | Negative overall at `133x` slower fit than `Ridge-Dense` |
| `Lasso-Dense` | 63 | `-0.0214` | `-0.0199` | `0.4840` | `1.0069` | `5.05s` | Negative overall and worse `LogMAE` (`0.484` vs `0.474`) |
| `TweedieGLM-Dense` | 63 | `-0.1553` | `-0.1248` | `0.5520` | `1.0090` | `0.14s` | Degrades both quality (`-0.155 pp`) and `LogMAE` (`0.552`) |
| `Quantile-Dense-50` | 63 | `-0.0886` | `-0.0759` | `0.4684` | `1.0176` | `11.48s` | Hurts `RB:MBPP` (`-0.647 pp`) despite lower `SPROUT LogMAE` |
| `Quantile-Dense-80` | 63 | `-0.1770` | `-0.3351` | `0.5384` | `1.0187` | `10.69s` | Degrades overall quality & `AutoBench-Dev25` (`-0.164 pp`) |
| `MLP-Log` | 63 | `+0.2549` | `+0.3367` | `0.6523` | `1.0035` | `16.40s` | Small-sample collapse on `AutoBench-Dev25` (`-0.808 pp`, `LogMAE 2.596`) |
| `ExtraTrees-Log` | 63 | `+0.1130` | `+0.1581` | `0.3984` | `1.0081` | `3.09s` | Dominated by `HistGBR-Gamma` (`+0.259 pp`) / `LogSq` (`+0.276 pp`) |
| `RandomForest-Log` | 63 | `+0.2117` | `+0.3208` | `0.3622` | `1.0064` | `9.45s` | Dominated by `HistGBR-Gamma/LogSq` at `9.45s` fit |
| `HistGBR-LogMAE` | 63 | `+0.1236` | `+0.1919` | `0.3294` | `1.0033` | `13.10s` | Lowest `SPROUT LogMAE` (`0.378`) yet weaker routing (`+0.124` vs `+0.276 pp` `LogSq`) |
| `HistGBR-LogQ80` | 63 | `+0.1848` | `+0.0026` | `0.4230` | `1.0035` | `12.85s` | Hurts `AutoBench-Dev25` tight Pareto (`-0.053 pp`) & raises `max_br` (`1.0243`) |
| `Factorized-Token-HGB` | 27 | `-0.0404` | `+0.1183` | `0.4528` | `1.0063` | `19.53s` | Marginally negative overall at `19.5s` fit |
| *(`Ridge-Sparse` unpromoted)* | 54 | `+0.0323` | `+0.0500` | `0.3741` | `1.0091` | `4.58s` | Below `+0.05 pp` Rule D threshold at `105x` slower fit |

### 2.2 Stage 2 — Eliminated Online Calibrators (`12` Eliminated, `2,990` Dev Runs)

| Candidate | Runs | `dq` vs `PD-Base` (pp) | `dq` vs `EWMA-PM` (pp) | `dq` vs `BiCaR-Shared` (pp) | `RecSteps` | `LogMAE` | `max_br` | Primary Elimination Reason |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Online-PA` | 130 | `-0.3474` | `-0.5608` | `-0.4424` | `322.2` | `0.5582` | `1.0596` | Deadzone `eps=0.10` leaves bias uncalibrated (`51/130` vs `EWMA-PM`) |
| `NLMS` | 130 | `+0.0398` | `-0.1735` | `-0.0551` | `318.6` | `0.4286` | `1.0570` | Trails `BiCaR-Shared` on LODO/Combined (`48/130` wins) |
| `SlidingWindow-Ridge` | 130 | `-0.0220` | `-0.2353` | `-0.1170` | `311.5` | `0.4345` | `1.0578` | Trails `BiCaR-Shared`; hurts `Ridge` price hikes (`-0.760 pp`) |
| `SlidingWindow-Median-PM` | 130 | `+0.1820` | `-0.0313` | `+0.0870` | `100.6` | `0.4048` | `1.1197` | Fails on `HGB` (`-0.127 pp` vs `EWMA-PM`), raises `max_br` to `1.120` |
| `Online-SGD-Sq` | 130 | `+0.1987` | `-0.0146` | `+0.1037` | `102.5` | `0.4082` | `1.0670` | Trails `Adaptive-EWMA-PM`; hurts stationary/cut stability |
| `Online-SGD-Huber` | 130 | `+0.1585` | `-0.0548` | `+0.0635` | `109.6` | `0.4083` | `1.0716` | Hurts both LODO and `Price_Cut` vs `EWMA-PM` |
| `CUSUM-EWMA-PM` | 130 | `+0.1925` | `-0.0209` | `+0.0975` | `132.6` | `0.4295` | `1.0801` | Trails `EWMA-PM` with noisier `LogMAE` (`0.429` vs `0.408`) |
| `PageHinkley-EWMA-PM` | 130 | `+0.1919` | `-0.0215` | `+0.0969` | `105.8` | `0.4195` | `1.0799` | Slightly worse than `EWMA-PM` (`60/130` wins) |
| `Huber-EWMA-PM` | 130 | `+0.1937` | `-0.0196` | `+0.0987` | `134.9` | `0.4063` | `1.1176` | Throttles shock recovery (`134.9` steps), raises `max_br` (`1.118`) |
| `Robust-CUSUM-EWMA` | 130 | `+0.0907` | `-0.1226` | `-0.0042` | `130.0` | `0.4219` | `1.0646` | Hurts `Ridge` price hikes (`-0.546 pp` vs `PD-Base`) |
| `MarginWeighted-BiCaR` | 130 | `+0.0440` | `-0.1694` | `-0.0510` | `316.6` | `0.4199` | `1.1233` | Strictly loses to unweighted `BiCaR-Shared` (`42/130` wins) |
| `MarginWeighted-EWMA` | 130 | `+0.2433` | `+0.0300` | `+0.1484` | `130.4` | `0.4086` | `1.0568` | Severe `HGB` LODO regression (`-0.119 pp` vs `PD-Base`, `-0.335 pp` vs `EWMA-PM`; `Ridge` `-0.278 pp`) under bandit selection bias |

### 2.3 Stage 3A & 3B — Eliminated Token-Tariff & Risk-Guard Dev Candidates (`4` Eliminated, `1,732` Dev Runs)
- `FTTC-Receipt-CUSUM` (`n=36`): `mean_post_q = 0.8438` (`-0.0559 pp` vs `Receipt-IO`, `-0.0748 pp` vs `EWMA-PM`, `14/36` wins).
- `FTTC-Receipt-SignRun` (`n=36`): `mean_post_q = 0.8473` (`+0.2908 pp` vs `Receipt-IO`, `14.75` rec steps), dominated by `FTTC-Receipt-PM` (`0.8481`) and `FTTC-Receipt-Shared` (`0.8484`).
- `Static-UCB-K05+EWMA` (`n=30` tight): `ridge_dense` `mean_q = 0.9284`, `pareto_dq = -0.0115 pp`, `max_br = 1.0087` (vs `0.9995` `NoGuard`).
- `Static-UCB-K10+EWMA` (`n=30` tight): `ridge_dense` `mean_q = 0.9287`, `pareto_dq = -0.1295 pp`, `max_br = 0.9746`.

### 2.4 Six Out-of-Sample Non-Dev & Sealed Falsifications (`EV-1`–`EV-5`)
1. **`FTTC-Receipt-PM` & `FTTC-Receipt-Shared` vs. `EWMA-PM` (Families `F1` & `F2` Falsified):**
   - `FTTC-Receipt-PM` vs `EWMA-PM`: **`-0.1084 pp`** on sealed `EV-3` (`n=58`, `29/58` wins, `p = 0.8035`, `p_holm_global = 1.0`), **`-0.1222 pp`** on `EV-2` (`n=44`, `18/44`, `p = 0.2576`), and **`-0.2073 pp`** (`0/6` wins) on `EV-5` `mean_cost` Pareto curves — driven by its weaker `Factorized-Token-Ridge` offline base (`EV1A LogMAE = 0.6060` vs `Ridge-Dense 0.4927`, `-0.2078 pp`) and static Duan-smearing drift (`1.37x–1.89x` inflation on `out_tok_hat`).
   - `FTTC-Receipt-Shared` vs `EWMA-PM`: **`-0.5722 pp`** on sealed `EV-3` (`n=58`, `22/58`, `p = 0.0332`, `p_holm_global = 0.5980`), collapsing **`-2.38 pp`** on `EV3C_FusionBench_ThinkTest` (`0.3883` vs `0.4121`) due to 19-dim contextual underfit over `T=600` short-prompt streams.
2. **Offline Predictor Capacity Null (`EV-1A`, Family `F4` Falsified, `n = 24` clusters, `Q_hat` fixed to `Ridge-Dense`):**
   - Lower offline `LogMAE` failed to improve routing: `Spline-Ridge` (`-18.73% LogMAE`: `0.4004` vs `0.4927`) yielded **`-0.0268 pp`** (`7/24` wins, `p = 0.4274`); `HistGBR-Gamma` (`-22.07% LogMAE`: `0.3840`) yielded **`-0.2569 pp`** (`11/24`, `p = 0.9664`); `HistGBR-LogSq` (`-23.82% LogMAE`: `0.3753`) yielded **`-0.2723 pp`**; `GammaGLM-Dense` (`-10.03% LogMAE`: `0.4433`) yielded `+0.0585 pp` (`14/24`, `p = 0.3902`).
3. **`Adaptive-EWMA-PM` Non-Significant (`EV-1B + EV-3`, Family `F3` Falsified):**
   - Across `n = 72` clusters, `+0.0909 pp` vs `EWMA-PM` (`39/72` wins, `p = 0.1645`, `p_holm_family = 0.1645`, `p_holm_global = 1.0`).
4. **`ACI-Q90` Falsified vs. Static `TrainP99` (`EV-4`, Family `F5` Falsified):**
   - `EWMA-PM+ACI-Q90` (`max_br = 0.9960`) lost decisively to `EWMA-PM+TrainP99` (`0.9840`, **`2/36` wins**, `p = 5.341e-5`, `p_holm_family = 2.136e-4`, `p_holm_global = 0.001228`), and was NS vs `NoGuard` (`6/36` wins, `p_holm_global = 0.6641`).
   - Initializing at `q_0 = 0.0` with `0.008` per-step decay (`eta_q * (1 - tau) = 0.08 * 0.10`) kept `ACI-Q90` bit-identical to `NoGuard` on `EV4A_Sealed25` (`1.2132x`, `mean_q = 0.9258`) and `EV4B_Frontier` (`1.1080x`). Meanwhile `TrainP99` cut `EV4B` `max_br` from `1.1080x -> 1.0389x` (`0.00% > 1.05`), yet still hit `1.1091x` on `EV4A_Sealed25` and **`1.2883x`** (`2.50% > 1.10`) on `EV4A_NonDev35`, empirically confirming Proposition 5.
5. **Frontier `HLE` Anomaly (`PD-Base > TrueC-PD`):**
   - On `EV-5` `Frontier_202_HLE_LODO` and `Combined_HLE+asym`, `TrueC-PD` lost to `PD-Base` by **`-0.7527 pp`** (`ridge_dense`) and **`-0.5711 pp`** (`hgb`) on `HLE_LODO`, and **`-0.7531` / `-0.6688 pp`** on `Combined`. On `HLE`, within-model CoT token length correlates zero or negatively with accuracy (`glm-4.6 r = -0.1015, p = 0.0249`; `claude-sonnet-4 r = -0.0480`), while `gpt-5` (`26.43%` acc) and `gemini-2.5-pro` (`23.57%`) dominate cheap models (`3.07%–6.97%`). Penalizing realized long-CoT bills with noisy $\hat{Q}$ rejects the frontier models.
6. **`SignRun-EWMA` Regime Boundaries:**
   - Passes `F3` family Holm vs `EWMA-PM` (`n = 72`, `+0.0943 pp`, `45/72`, `p_holm_family = 0.03491`) and wins `7/8` `EV-5` Pareto curves vs `EWMA-PM` (`+0.1005 pp`, vs only `3/8` `+0.0004 pp` vs `PD-Base`), **but** fails 24-test global Holm (`p_holm_global = 0.33161`), is NS on `EV-2` (`+0.0309 pp, p = 0.6463`) and `EV-1B` (`+0.1277 pp, p = 0.2334`), and trails `BiCaR-Shared` by `2.22 pp` on linear `RB_202_MBPP_mixed` (`+0.0188` vs `+2.2392 pp`).

---

## Part III — Lineage 3: `omega_inf_v3` Wave 1 Diagnostics (`D1`–`D4`, Dev `split_seed=101`)

### 3.1 `D1` Bottleneck Decomposition & `TrueC-PD` Non-Monotonicity (`7,520` Runs, `36` Curves)
- **Irreducible Outcome Noise vs. Predictable Quality:** `PredC + TrueQ_Outcome` gains `+17.45 pp` Pareto over `PD-Base`, but `E_Q_Proxy` decomposition shows **`+15.40 pp` (`88.3%`) is irreducible outcome noise**, leaving **`+2.05 pp` predictable conditional quality headroom** (`+8.08 pp` on `FusionBench LODO/Combined`, `+4.03 pp` on `RouterBench LODO/Combined`) vs **`+0.76 pp` cost oracle headroom (`TrueC-PD`)** and **`+0.82 pp` / `+0.83 pp` controller headroom** (`Oracle_StaticLam*` / `OfflineLP(Q_hat, C_true) - TrueC-PD`).
- **`TrueC-PD` Is NOT an Upper Ceiling (`13/36` curves `< +0.25 pp` or negative):**
  - Loses to `PD-Base` on `AutoBench_Dev25` (`-0.17 pp` ID, `-0.09 pp` `Price_5x`) and `RouterBench ID HGB` (`-0.09 pp`); loses to `Agg-FS-PerModel` on `Frontier Price_5x HGB` (`-0.13 pp`), `FusionBench ID/LODO HGB` (`-0.14/-0.06 pp`), `RouterBench ID HGB` (`-0.19 pp`).
  - Caused by: (i) dual-pacer oscillation & underspend (`budget_ratio` drops `0.9434 -> 0.9384`; `OfflineLP(Q_hat, C_true) - TrueC-PD = +0.83 pp`), (ii) injecting per-query `C_true` noise into close calls (`score_gap < 0.05` on `68.2%` of steps, raising arm-disagreement vs `TrueCQ-PD` from `83.40%` to `84.74%`), and (iii) Lipsey–Lancaster non-monotonicity (`Corr(C_true, Q_true) = -0.290` on `Frontier_Dev25`).
- **Close-Call Claim Caveat ([verified_review_claim_ledger.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/verified_review_claim_ledger.md)):** The `~42–65%` close-call share and `~62–100%` loss share hold only on the normalized **Lagrangian score gap** relative to `TrueC-PD`, **not** on raw `Q_hat` arrays (`14.33%–34.60%` queries; `28.87%–32.48%` loss share) and **not** relative to per-query oracle `MaxQ` (`~0.9–1.0x` proportional).

### 3.2 `D2` Part A — Raw Length-Quality Correlation Artifact (`35–51%` Cap + Shared Difficulty `Spec 4`)

| Dataset | `Spec0_Raw` `partial_r` | `Spec2_PromptControls` | `Spec3_Uncapped` (% drop) | `Spec4_PeerDifficulty` (`t_cluster`, `p`) | Error AUC (`len_resid` $\to$ `Spec4 x_perp`) |
|---|---:|---:|---:|---|---:|
| **SPROUT** (`n=139,048`) | `-0.1399` | `-0.1389` | `-0.0903` (**`-35%`**; `1.90%` capped) | **`+0.0249`** ($t=+6.41$, $p=1.5\times 10^{-10}$, **sign flip**) | `0.5008 -> 0.4905` |
| **FusionBench** (`n=31,440`) | `-0.0853` | `-0.0822` | `-0.0808` (`0.26%` capped) | **`-0.0277`** ($t=-3.98$, $p=7.3\times 10^{-5}$, **`2.9x` shrink**) | `0.5557 -> 0.5211` |
| **AutoBench** (`n=1,000`) | `-0.1943` | `-0.0866` | `-0.0869` (`1.10%` capped) | **`+0.0643`** ($t=+1.82$, $p=0.0753$ **NS, sign flip**) | `0.5553 -> 0.4573` |
| **Frontier** (`n=10,760`) | `-0.1912` | `-0.2099` | `-0.1953` (`1.15%` capped) | **`-0.0553`** ($t=-4.00$, $p=6.7\times 10^{-5}$, **`3.5x` shrink**) | `0.5991 -> 0.5537` |
| **WinoGrande** (`n=3,487`) | `-0.2892` | `-0.2891` | `-0.1423` (**`-51%`**; `2.98%` capped) | **`-0.0653`** ($t=-3.06$, $p=0.0024$, **`2.2x` shrink**) | `0.5285 -> 0.5386` |

- **Truncation Distortion:** Removing `30` (`9.5%`) context-window-truncated `16,384`-token loops in `WinoGrande` `DeepSeek-R1-Distill-Qwen-7B` drops raw Spearman $\rho$ from `-0.1978` to **`-0.0109`** (`94%` truncation artifact); `Intern-S1-mini` drops `-0.5438 -> -0.2332`.
- **AutoBench CoT Decomposition:** Controlling for peer difficulty (`Spec 4`), neither `output_tokens` (`+0.0643, p=0.075`), `reasoning_tokens` (`+0.0569, p=0.154`), nor `visible_tokens` (`+0.0025, p=0.952`) has a significant negative model-specific signal.
- **Sign Reversal Across Task Types:** `Spec 4` is **positive** in open-ended/synthesis domains (`SPROUT OpenHermes +0.094`, `RAGBench +0.048`, `FusionBench math +0.089`), **null** in `SPROUT MATH` (`+0.003, p=0.734`) and `MMLU-Pro` (`+0.002, p=0.703`), and **negative** only in constrained MCQ/lookup/code (`FusionBench mbpp -0.119`, `Frontier simpleqa -0.107`, `mmlupro -0.106`, `AUC = 0.52–0.61`).

### 3.3 `D2` Part B — Stationary Temporal Null & Silent-Swap FP/FN/Sign Traps
- **Stationary i.i.d. Temporal Null (`B1`, $\alpha = 0.10$):**
  - Across all 5 benchmarks, `|ACF_1| <= 0.014` on datasets $\ge 300$ rows, and causal `EWMA(len_resid)` yields **`prosp_r ~ 0.00` and `prosp_auc_err = 0.4871–0.5219`** (indistinguishable from shuffled controls `0.4960–0.5316`): e.g. `SPROUT` (`0.4937` unselected / `0.4951` `PD-Base`), `FusionBench` (`0.4973` / `0.5219`), `Frontier` (`0.4871` / `0.5021`), `WinoGrande` (`0.5026` / `0.5192`). On `AutoBench` (`N_dev=50`), `PD-Base` `prosp_r = -0.1463` matches shuffled `-0.1506` (static cross-arm offsets, not temporal signal).
- **Non-Stationary Bursts (`B2`):** `EWMA(len_resid)` detects OOD bursts at `AUC = 0.86–0.99` (`3–10` steps), but **cannot predict quality sign**: `SPROUT LODO RAGBench` has `delta_len = -1.134` with `delta_qual = +0.255`, and `FusionBench TriviaQA -> GPQA` has `delta_len = +0.432` with `delta_qual = +0.094`.
- **Silent-Swap Trap Taxonomy (`B3`, $t_{\text{swap}} = 400$):**
  - **False-Positive Traps (Quality Up or Flat, Length Shifts):** `DeepSeek-V3 -> DeepSeek-R1` (`delta_q = +0.101`, `delta_l = +1.816`, `AUC = 0.998` in `2.0` steps); `Nemotron-51B -> Nemotron-49B-Super` (`delta_q = -0.004`, `delta_l = +1.924`, `AUC = 0.998`); `Kimi-K2 -> GLM-4.6` (`delta_q = +0.008`, `delta_l = +1.307`, `AUC = 0.997`); `Intern-S1 -> GPT-5` (`delta_q = +0.158`, `delta_l = -0.772`, `AUC = 0.992`); `DeepSeek-R1-Distill-7B -> Gemma2-9B` (`delta_q = +0.152`, `delta_l = -2.341`, `AUC = 0.998`); `Qwen2-7B -> Qwen2.5-7B` (`delta_q = -0.009`, `delta_l = -0.542`, `AUC = 0.898`).
  - **False-Negative Traps (Quality Collapses at Same Length):** `GPT-4o-mini -> Llama-3.2-1B` (`delta_q = -0.331`, `delta_l = -0.086`, `AUC = 0.626`, delay `19.7`); `Qwen3-8B -> DeepSeek-R1-Distill-7B` (`delta_q = -0.272`, `delta_l = +0.074`, `AUC = 0.652`); `Palmyra-122B -> Llama-3.1-8B` (`delta_q = -0.063`, `delta_l = +0.029`, `AUC = 0.568`).
  - **Sign-Inversion Trap:** `GPT-4o -> Titan-Premier` (`delta_q = -0.278`, `delta_l = -1.264`, `AUC = 0.995` only via two-sided `|EWMA|`).

### 3.4 `D3` — `UnifMult` Algebraic Equivalence & Cost-Transform Nulls (`17,748` Runs, `36` Curves)
- **Exact `UnifMult` Reparameterization Equivalence:** `c_adj = (1 + alpha) * c_eff` is algebraically identical to scaling `(lambda_0, eta, lam_max)` by `(1 + alpha)` while holding `c_adj = c_eff`. Across `348` dev runs:
  - `EWMA-PM|UnifMult(-0.15)` vs `EWMA-PM|lam_eta_x0.85`: **`max|dQ| = 0.000e+00`, `max|dC| = 0.000e+00`** (`+0.0852 pp` vs `EWMA-PM`).
  - `EWMA-PM|UnifMult(+0.20)` vs `EWMA-PM|lam_eta_x1.20`: **`max|dQ| = 0.000e+00`, `max|dC| = 0.000e+00`** (`-0.0686 pp` vs `EWMA-PM`).
  - `UnifMult(-0.15)` only appeared helpful because it disguised a reduction `eta = 0.02 -> 0.017`; directly tuning `eta = 0.005` yields **`+0.4267 pp`** (`5.0x` larger). `UnifMult(+0.10..+0.30)` degrades Pareto (`-0.0621` to `-0.2005 pp`).
- **Falsified Non-Linear / Margin / Variance / Pressure Families (vs. `EWMA-PM`):**
  - `ExpStep(0.10 / 0.20 / 0.30)`: `-0.0623 / -0.0636 / -0.1120 pp` (`p <= 0.0411`).
  - `CloseCallQGap(0.20 / 0.50)`: `-0.0584 / -0.1324 pp` (`p <= 0.0069`, `6/36` wins at `0.50`, `max_br = 1.1144`).
  - `CloseCallScore(0.20 / 0.50)`: `-0.0513 / -0.1349 pp` (`p = 0.0019` at `0.50`).
  - `VarInflate(k=0.15 / 0.30 / 0.50)`: `+0.0110 pp` (`p = 0.9875` NS) / `-0.1066 pp` (`p = 0.0026`) / **`-0.2212 pp`** (`4/36`, `p < 0.00001`), failing to reduce `max_br` (`1.0721–1.0809` vs `1.0289`).
  - `VarJensen(0.50)`: **`-0.1826 pp`** (`6/36`, `p = 0.00004`).
  - `PressUnif(0.50 / 1.00)` & `PressExp(0.50 / 1.00)`: `-0.0007` to `-0.0386 pp`.
  - **Orthogonality Check on Sole `D3` Winner `Convex(0.15)`:** Gains `+0.0875 pp` (`28/36`, `p = 0.00046`) at default `eta = 0.02`, but shrinks to **`+0.0335 pp` (`23/36`, `p = 0.09276` NS)** atop tuned `eta = 0.005`.

### 3.5 `D4` — Budget Controller Failures (`20,184` Runs, `36` Curves on `EWMA-PM`)

| Controller Config (`EWMA-PM` base) | `mean_q` | `mean_br` | `max_br` | `std(lam)` | `fb_rate` | Pareto vs `EWMA(0.02)` (pp) | Wins (`p`) | Failure Cause |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `pd_base(eta=0.02)` *(legacy default)* | `0.7573` | `0.9470` | `1.0289` | `118.69` | `0.0051` | `0.0000` | *(ref)* | `3.3x–5.8x` excess oscillation vs `eta=0.005/0.002`; `5.3%` underspend |
| `static_lam(val)` (`eta=0`) | `0.7402` | `0.9626` | `1.0589` | `0.00` | **`0.1905`** | **`-2.0073`** | `7/36 (<1e-5)` | `19.05%` forced fallbacks under LODO/tariff shift |
| `pathwise(exp=0.5 / 1.0 / 1.5)` | `0.7570/71/68` | `0.976–0.977` | `1.0530` | `123.6–130.1` | `0.002–0.003` | **`-0.1026` to `-0.1199`** | `8–10/36 (<=0.0023)` | End-of-stream exponent variance amplification |
| `horizon_pd(eta=0.02, H=25 / 50)` | `0.7569/72` | `0.967–0.969` | `1.059–1.069` | `126.2–129.6` | `0.002–0.003` | **`-0.0706` to `-0.0964`** | `10–12/36 (<=0.0066)` | Chases transient early noise via `b_rem` |
| `horizon_pd(eta=0.05, H=25)` | `0.7467` | `0.9630` | `1.0575` | `444.97` | `0.0029` | **`-0.9231`** | `3/36 (<1e-5)` | Violent oscillation + `b_rem` feedback |
| `pd_base(eta=0.05 / 0.10 / 0.20)` | `0.747/732/716` | `0.907–0.930` | `1.081–1.112` | `399.6–2166.3` | `0.002–0.003` | **`-0.841 / -2.001 / -3.350`** | `0–3/36 (<1e-5)` | Extreme shadow-price instability |
| `warmup_lam_guard(20 / 50)` | `0.7565/55` | `0.955–0.962` | **`1.1357/1.1331`** | `121.4–125.3` | `0.011–0.024` | `-0.0903 / -0.2157` | `13–14/36 (0.013–0.11)` | Early unguarded overspend causes late fallbacks |
| `warmup_cal_guard(20 / 50)` | `0.7560/44` | `0.955–0.961` | `1.085 / 1.041` | `124.9–130.7` | `0.015–0.035` | `-0.1354 / -0.3200` | `10–15/36 (0.007–0.26)` | Freezes adaptation during early budget burn |
| `lam0_x0` (`lam_init=0, eta=0.02`) | `0.7568` | `0.9482` | `1.0831` | `123.93` | `0.0040` | `-0.0311` | `10/36 (0.0218)` | Cold-start overspend & elevated tail |
| *(Contrast winners)* `pd_base(0.005)` / `mirror_exp(0.05)` | `0.7627 / 0.7631` | `0.9673 / 0.9816` | `1.0498 / 1.0561` | `35.75 / 42.18` | `0.0070 / 0.0102` | **`+0.4267 / +0.4104`** | `31/36` / `28/36` (`<=5e-5`) | Damped dual tracking cuts oscillation `3x` |

---

## Part IV — Novelty & Citation Hygiene Boundaries (`novelty_investigation_matrix_v3.md`)

1. **Zero Primitive Novelty Across All Online Mechanisms:**
   - `SignRun-EWMA` = nonparametric EWMA sign & runs-rules SPC charts (`Graham, Chakraborti & Human, 2011`; `Yang, Lin & Cheng, 2011`).
   - `mirror_exp` = Dual Mirror Descent (`Balseiro, Lu & Mirrokni, 2023`).
   - `D3` routing-aware cost bias = `SPO+` / Decision-Focused Learning (`Elmachtoub & Grigas, 2022`).
   - `SparseDelayedQCal` = delayed-feedback bandits (`Joulani, György & Szepesvári, 2013`).
   - `LengthResidMonitor` silent update check = receipt-only specialization of silent API drift auditing (`Gao et al., 2025`; `Abraham et al., 2026`).
   - `EWMA-PM` = per-pool EMA (`Liu, He, Liu, Luo, Zhang & Chen, 2026`, **`arXiv:2604.08075`**).
2. **Mandatory Citation Rule:** **NEVER cite `arXiv:2604.09613`** (withdrawn 2026-04-14 as duplicate); cite `arXiv:2604.08075`.

---

## Part V — Operational Rules: What NOT to Repeat

1. **Never deploy unregularized RLS (`P = V^{-1}`) or Joseph-form unregularized RLS** without a bounded-Gram prior or EFRA floor.
2. **Never couple shared contextual and per-model residual estimators with collinear intercepts** (`BiCaR-Hier-Clip` leakage).
3. **Never aggregate experts on `LogMAE` (`Agg-FS-PerModel`) or deploy unconditioned `StaleArmExplorer` probes** in stationary/non-cut streams.
4. **Never optimize offline `LogMAE` (or Duan-smeared `log1p` token models) assuming routing Pareto gains** (`EV-1A` & `FTTC` falsifications); evaluate routing quality directly.
5. **Never use `EWMA(len_resid)` as a stationary online quality penalty (`B1` null)** or treat `|EWMA(len_resid)|` alerts as signed quality degradation (`B3` FP/FN/sign traps).
6. **Never use uniform cost multipliers (`UnifMult`), `ExpStep`, `CloseCall`, `VarInflate`, `pathwise`, `horizon_pd`, or `warmup` gating** — tune dual pacing (`pd_damped eta=0.005` / `mirror_exp eta=0.05`) instead.
7. **Never initialize online conformal guards at `q_0 = 0` (`ACI-Q90`)**, and **never claim hard ex-ante budget caps under heavy-tailed post-call reasoning bills (Proposition 5)**.
8. **Never treat `TrueC-PD` as a universal upper bound** (`Frontier HLE` & `AutoBench` reversals); always evaluate against `OfflineLP` and `E_Q_Proxy` at matched realized spend.
