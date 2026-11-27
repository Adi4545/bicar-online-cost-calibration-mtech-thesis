# Hostile Scientific Peer Review (`omega_inf_v4` — All 16 Section 44 Adversarial Vectors)

**Auditor:** `@hostile-judge` — Hostile Scientific Peer Reviewer, G01–G30 Gate Auditor & Supreme Decision Auditor (Division G Roles 39b, 40)  
**Audit Date:** `2026-11-27`  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute` (branch `omega-absolute-v4`)  
**Strict Approval Lock (Section 52):** Research audit only. Zero thesis chapters, paper prose, synopsis, study guides, or viva documents have been created or modified.  
**Upstream Verification Anchor:** Every metric below is cross-checked directly against raw `v4` CSVs (`7` files), `omega_v3_summary.json`, `@claim-auditor`'s [eq_proxy_oracle_audit.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/eq_proxy_oracle_audit.md), `@lit-critic`'s [scientific_novelty_matrix_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/scientific_novelty_matrix_v4.md), and `@verifier-leak`'s [information_leakage_and_math_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/information_leakage_and_math_audit_v4.md), [statistical_verification_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/statistical_verification_v4.md), and [clean_room_reproduction_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/clean_room_reproduction_v4.md) (`max|diff| = 2.842e-14 <= 1e-12`, `110/110` pytest passing).

---

## Executive Hostile Summary

If a ruthless NeurIPS / MLSys / M.Tech external examiner strips away narrative framing and interrogates what `omega_inf_v4` actually discovered, overturned, and falsified, four hard truths emerge:

1. **Zero Primitive Novelty Across Every Pillar:** Not a single finalist in `v4` introduces a novel mathematical primitive (`0%` primitive novelty). `horizon_sqrt` ($c/\sqrt{T}$) and `anytime_decay` ($c/\sqrt{t+t_0}$) are textbook Agrawal & Devanur (2014) / Balseiro et al. (2023) / Zinkevich (2003) schedules; `ExtraTreesRegressor` and `Pairwise-BTL-Logit` are standard ensembles and Bradley–Terry log-odds; `Shrunk-Residual` ($n/(n+k)$) is textbook James–Stein / Empirical-Bayes shrinkage; `EWMA-PM` is `arXiv:2604.08075` per-pool EMA; `TrainP99` is an empirical quantile.
2. **Major Self-Correction (`v3` `E_Q_Proxy` Retracted):** `v4` caught and quantified a critical methodological flaw in `v3` (`exp_d1_oracle_headroom.py` L495–496): `E_Q_Proxy` pooled `[tr, va, te, ood]` in 3-fold random CV with domain/subdataset one-hot indicators and empirical `dom_means`, so **`68.5%` (`+1.4029` of `+2.0466 pp`)** of `v3`'s headline "predictable quality headroom" (`93.4%–118.1%` of `FusionBench`/`RouterBench` LODO gains) was **target-domain accuracy leakage**. It is now formally quarantined as `[ORACLE: Target-Domain Pooled]`.
3. **Genuine Deployable Breakthroughs (`ExtraTreesRegressor` + Controller Damping):** Removing all target leakage, legitimate train-only **`ExtraTreesRegressor` (`cal=none`)** emerges as the **#1 deployable bottleneck** (**`+1.6806 pp`** in the 92-curve bottleneck suite, `p_holm = 2.26e-11`; **`+1.3998 pp`** across 23 quality-tournament curves, `p_holm = 5.27e-3`), capturing **both** ID (`+0.80` to `+1.07 pp`) and zero-shot LODO (`+1.66` to `+2.16 pp`) headroom while outperforming `HistGBR-Reg` and `Ridge-Dense` via bounded leaf averages and low pairwise inversion rates (`r = -0.607` to `-0.728`). Second, **controller gain damping** (`eta: 0.02 -> 0.002..0.005` / `0.08/sqrt(T)`) delivers **`+0.45` to `+0.56 pp`** (`p_holm <= 7.69e-19`), **`2.2x–2.8x` larger** than cost calibration (`+0.18` to `+0.24 pp`), AND upgrading `Q_hat` **amplifies** (rather than eliminates) the value of cost calibration under domain + tariff shifts (`+0.343 pp` `EWMA-PM` synergy on `LODO+5x`).
4. **Honest Hypothesis Falsifications Preserved Intact:**
   - **Strong `H_A` (`c/sqrt(T) > fixed eta`) FALSIFIED:** `horizon_sqrt(0.08/sqrt(T))` **ties** `pd_fixed_tuned(0.002)` on `factorial_2x3_eval.csv` (`+0.0103 pp`, `75/150`, `p = 0.990`), trails it slightly on `causal_bottleneck_v4.csv` (`-0.1023 pp`, `p = 0.082`), and **fails to eliminate** the `WinoGrande T=600` loss vs `eta=0.02` (`-0.0994 pp`).
   - **`id_val` Calibration (`Platt`/`Isotonic`/`Intercept`) FALSIFIED for Routing:** Lowers `ECE`/`LogLoss` yet **degrades** routing Pareto on both ID (`-0.17` to `-0.53 pp`) and LODO (`-0.06` to `-1.75 pp`) by distorting cross-model pairwise ordering.
   - **Short-Horizon Few-Shot Probing (`H_C`) ECONOMICALLY FALSIFIED:** `Shrunk(k*=5)` at `n=20` gains `+2.56 pp` gross across 20 OOD domains (and beats `selected_arm_only_matched` `+0.941 pp`, `p_Holm=0.025`), **but** hurts ID (`-0.86`/`-1.43 pp`), adds only **`+0.1175 pp`** LODO atop `ExtraTreesRegressor`, has **`T* = inf` on `27/40` (`67.5%`) clusters**, breaks even on **`0/40`** clusters at $T \le 1000$ under $c_{\text{ann}} \ge \$0.01$, and `z_ood_trigger` misses **`42%`** of OOD shifts.

---

## Vector-by-Vector Ruthless Audit (All 16 Section 44 Vectors)

### Vector 1 — False Novelty & Hyperparameter Inflation Attack
> **Hostile Reviewer:** *"Are `horizon_sqrt`, `ExtraTreesRegressor`, `Pairwise-BTL-Logit`, and `Shrunk-Residual(k=5)` literally off-the-shelf textbooks and scikit-learn calls dressed up as new routing algorithms?"*

**Honest Verdict: YES — `0%` algorithmic primitive novelty across every `v4` component.**
Verified against [scientific_novelty_matrix_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/scientific_novelty_matrix_v4.md):
- `horizon_sqrt` ($\eta(T)=0.08/\sqrt{T}$) and `anytime_decay` ($\eta_t=0.12/\sqrt{t+50}$) are standard $O(1/\sqrt{T})$ and $O(1/\sqrt{t})$ online primal-dual / OCO step schedules (`Agrawal & Devanur, 2014`; `Balseiro et al., 2023`; `Zinkevich, 2003`; `Hazan, 2016`). Furthermore, `0.08/\sqrt{T}` over $T \in [300, 1000]$ spans `[0.00462, 0.00253]`, merely bracketing tuned constant `eta = 0.002`.
- `ExtraTreesRegressor` is standard `sklearn.ensemble.ExtraTreesRegressor(n_estimators=50, max_depth=12, min_samples_leaf=5, max_features='sqrt')`; `Pairwise-BTL-Logit` is classical Bradley–Terry (1952) already used in `RouteLLM` (2025).
- `Shrunk-Residual` ($n/(n+k)$) is textbook James–Stein / Empirical-Bayes linear shrinkage (`Robbins, 1956`; `James & Stein, 1961`; `Efron & Morris, 1973`), and **must NEVER be called label-free** (it consumes $n \times M = 100\text{–}1000$ labelled target evaluations).
- `EWMA-PM` is `Liu et al. (2026)` (`arXiv:2604.08075`; withdrawn `arXiv:2604.09613` strictly banned); `BiCaR-Shared` is `D-LinUCB`/`Leaky RLS`; `SignRun-EWMA` is SPC runs-rules (`Graham et al., 2011`); `TrainP99` is a sample 99th percentile.
- **Surviving Scientific Contribution:** Strictly **causal diagnosis, boundary discovery, and empirical hierarchy**—NOT primitive invention.

### Vector 2 — Causal Interpretations & Spend Confounding
> **Hostile Reviewer:** *"Does `horizon_sqrt` or `ExtraTreesRegressor` win simply by spending closer to $1.00 \times B$ instead of underspending?"*

**Audit Check:**
- In raw metrics on `factorial_2x3_eval.csv` (`n=150` curves), `pd_base` still under-spends (`mean_br = 0.9688–0.9735`) relative to `pd_damped` (`0.9917–0.9920`) and `horizon_sqrt` (`0.9938–0.9972`), raising raw `mean_q` by `+0.6264 pp` alongside `mean_dbr = +0.0203`.
- **However, rank-correlation spend confounding is zero**, and **both matched-axes confirm true efficiency**:
  - Paired spend confounding (`n=750`, [statistical_verification_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/statistical_verification_v4.md)): `EWMA-PM|horizon_sqrt` vs `pd_base` gives Spearman $\rho = +0.0331$ (`p = 0.3653` NS); `pd_fixed_tuned` gives $\rho = +0.0310$ (`p = 0.3965` NS); `pd_damped` gives $\rho = -0.0175$ (`p = 0.6318` NS).
  - Matched-realized-spend Pareto (`mean_cost` $/query grid): `EWMA-PM|horizon_sqrt` wins **`+0.5362 pp`** (`137/150`, `p_holm = 3.08e-18`), saving **`+13.59%` (`+$0.4223/1k`)** at matched quality.
  - `ExtraTreesRegressor` saves **`+26.10%`** cost at matched quality in `causal_bottleneck_v4.csv` (`+1.6806 pp` matched-spend Pareto, `73/82` wins) and **`+24.39%`** (`+$1.0033/1k`) on `ID` / **`+15.97%`** (`+$0.8674/1k`) on `LODO` in `quality_tournament_eval.csv`.

### Vector 3 — Prompt Difficulty & Truncation Confounding (`D2` + `R2-Bench` 2048 Cap)
> **Hostile Reviewer:** *"Are quality or length heuristics inflated by benchmark generation ceilings and shared prompt difficulty?"*

**Confirmed & Preserved:**
- `v3 D2` + `v4` [dataset_provenance_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/dataset_provenance_audit_v4.md) verify massive hard-cap truncation across benchmarks: `R2-Bench` hard-caps `out_tok` at `2048` (`477/100,704` cells across `364/8,392` rows, where accuracy collapses to `0.0%–3.7%`, e.g. `gpt-5.2` `0.004` vs `0.759` uncapped); `SPROUT` caps at `8192/8196` (`11,119` exact `8196` + `138` `8192`); `Frontier` caps at `65536` (`201` hits); `WinoGrande` hits context-window caps (`448` rows at `8192/16384/32768`, driving `51%` of raw length-quality correlation and `94%` on `DeepSeek-R1-Distill-Qwen-7B`).
- Controlling for peer difficulty (`Spec 4`) flips `out_tok` vs `score` positive on `SPROUT` (`+0.0249`, `p=1.5e-10`) and `AutoBench` (`+0.0643`, `p=0.0753` NS), confirming that any model-specific length penalty (`B1`) is confounded. `v4` preserves `B1` strictly as falsified.

### Vector 4 — Invalid Temporal & $O(1/\sqrt{T})$ Theory Assumptions
> **Hostile Reviewer:** *"You invoke Agrawal & Devanur (2014) / Balseiro et al. (2023) $1/\sqrt{T}$ pacing, yet LLM routing streams are non-stationary, use noisy $\hat{C}_t$, and have heavy-tailed bills."*

**Directly Conceded & Quantified (`information_leakage_and_math_audit_v4.md` §2.2):**
Three of the four theoretical assumptions behind $O(1/\sqrt{T})$ primal-dual regret bounds are **violated** in real LLM routing:
1. **Stationarity violated** under `A1` tariff steps, `Price_5x` shocks, and `LODO` bursts.
2. **Exact ex-ante cost violated:** argmax uses noisy $\hat{c}^{\mathrm{eff}}_{t,m}$ while dual updates use realized $c_{t,m_t}$.
3. **Bounded dual subgradients violated:** $|(c_t - b)/b|$ reaches `10x–80x` on tight heavy-tailed streams (`Frontier_Tight`, `AutoBench`, `WinoGrande`).
- **Empirical Fallout:** Consequently, `horizon_sqrt(0.08/sqrt(T))` does **NOT** beat tuned constant `pd_fixed_tuned(0.002)` overall (`+0.0103 pp`, `p = 0.990` NS in `factorial_2x3_eval`; `-0.1023 pp`, `p = 0.082` NS in `causal_bottleneck_v4`), and `anytime_decay(0.12/sqrt(t+50))` starts at $\eta_0 = 0.0170 \approx 0.02$, causing `pd_base`-like early oscillation at $T=300$ (`+0.1791 pp` dev vs `+0.4704 pp` `horizon_sqrt`).

### Vector 5 — Information Leakage, Quarantine & `v3` `E_Q_Proxy` Retraction
> **Hostile Reviewer:** *"How can we trust `v4`'s numbers when `v3`'s flagship `+2.05 pp` / `+8.08 pp` `E_Q_Proxy` headroom turned out to be target-domain leakage?"*

**Audit Verdict — Brutally Confirmed for `v3`, Cleanly Verified for `v4`:**
- **Retraction of `v3 E_Q_Proxy` ([eq_proxy_oracle_audit.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/eq_proxy_oracle_audit.md)):** Line-by-line forensics of `exp_d1_oracle_headroom.py` (`L135–241`, `L495–496`) proved `pool_idx = concatenate([tr, va, te, ood])` passed target `te` and `ood` prompts and labels into `StandardScaler`/`OneHotEncoder`/`TfidfVectorizer`/`SVD`, 3-fold random CV (`~2/3` of `Q[ood]` in `tr_loc`), empirical `dom_means[ood_domain]`, and global blend weights. Re-execution across all 36 `D1` curves proved **`68.5%` (`+1.4029` of `+2.0466 pp`)** was target-domain leakage (`95.0%` on `FusionBench LODO`, `112.8%` on `RouterBench LODO`, `60.8%` on `SPROUT LODO`).
- **Zero Leakage in `v4`:** `@verifier-leak` audited every `v4` script line-by-line: `PromptFeaturizer`, `C_hat`, `TournamentQualityPredictor`, `QualityCalibrator`, `TrainP99`, `ZOODShiftTrigger`, and `lam0` fit strictly on `id_train`/`id_val` with `assert len(h_tr_va & h_eval) == 0`; `ProbeSplit.assert_disjoint` guarantees `0` hash overlap between probes and eval; `110/110` pytest firewall tests pass; `46/46` SHA-256 checksums match.

### Vector 6 — Selection Bias & Bandit "Cold Death"
> **Hostile Reviewer:** *"Why didn't `v4` fix `B3-SparseQ` online, and does probing still suffer arm-selection bias?"*

**Confirmed:**
- `v3` `B3-AlertTriggered-SparseQ(<=1%)` failed catastrophically on blind `V3-EV5` (`-0.9188 pp` vs `EWMA-PM|pd_damped`, `p_holm_global = 8.49e-7`; `-1.0068 pp` vs uniform `1%`, `p_holm_global = 3.46e-8`) due to non-ignorable binary `{0,1}` censoring ("cold death").
- In `v4`, `@probe-scientist` directly tested equal-spend single-arm bandit probing (`selected_arm_only_matched`, `$1.423`, `187.5` queries) and top-$K$ probing (`top_k_matched`, `$1.912`) against `balanced_random` (`$1.420`, `20` prompts $\times M$): single-arm selection left **`37.9%` of arms unobserved** (`coverage = 0.621`, `rank_inv = 0.287` vs `0.183`) and **lost by `-0.941 pp` (`p_Holm = 0.0251`)**, while `top_k_matched` missed OOD sleeper arms and **lost by `-2.532 pp` (`p_Holm = 0.0192`)**. Thus avoiding cold-death *requires* expensive all-model balanced probing (`n * M` evaluations).

### Vector 7 — Baseline Strength & Excluded-Baseline Attacks (Stage B/C Challenges Resolved)
> **Hostile Reviewer:** *"Did builders cherry-pick weak baselines—comparing `horizon_sqrt` only against un-tuned `0.02`/`0.005`, `Shrunk-Residual` without `Direct-Probe-Mean`, or `ExtraTrees` without `Domain-Mean`?"*

**Audit Check Across All 3 Stage B/C Challenges (`#28`, `#35`, `#43`):**
1. **`horizon_sqrt(0.08)` vs `pd_fixed_tuned(0.002)` (`#28`):** On dev, `pd_fixed(0.002)` actually beat `horizon_sqrt(0.08)` (`+0.6037` vs `+0.5750 pp`). After challenge `#28`, `pd_fixed_tuned(0.002)` was added across all eval suites including `TrainP99`: on `factorial_2x3_eval.csv` (`n=150`), `horizon_sqrt` and `pd_fixed(0.002)` **tie** (`+0.0103 pp`, `p = 0.990`), and on `causal_bottleneck_v4.csv` (`n=92`), `pd_fixed(0.002)` edges `horizon_sqrt` (`+0.5592` vs `+0.4504 pp`, `p = 0.082` NS). Thus the true causal discovery is **damping `eta` into `[0.002, 0.005]`**, not $1/\sqrt{T}$ superiority over `0.002`.
2. **`Shrunk-Residual(k*=5)` vs `Direct-Probe-Mean` (`#35`):** On dev (`n=20`), `Direct-Probe-Mean` beat `Shrunk(k=5)` on all 4 datasets (`FusionBench:math +7.40 vs +5.57`, `RB:MBPP +8.04 vs +6.64`, `Frontier:hle +0.22 vs -1.11`, `SPROUT:RAGBench -0.84 vs -0.62`), and was initially omitted from `k*` selection (`exp_probe_adaptation.py` L602). On 20-domain eval, `Shrunk(k=5)` beat `Direct-Probe-Mean` at tiny `n=5` (`+1.495` vs `-0.522 pp`, `p = 0.0177`) and avoided `Direct-Probe-Mean`'s `-7.075 pp` collapse on `FB-PT`, **yet `Direct-Probe-Mean` remained competitive or superior at `n >= 20` on `R2-Bench` (`+1.53 vs +0.76`), `RB:MBPP` (`+5.36 vs +4.03`), and `FB:gsm8k` (`+7.70 vs +6.45 pp`)**! Both are reported head-to-head.
3. **`ExtraTreesRegressor` vs `Domain-Mean` & `Pairwise-BTL-Logit` (`#43` + `task-387`):**
   - On `ID` (`6` curves), `Domain-Mean` alone recovers `+0.5316 pp` over `Ridge-Dense`, leaving `ExtraTreesRegressor` (`+0.8027 pp`) with a modest `+0.2728 pp` (`4/6` wins) increment—while `RandomForestClassifier` hit `+0.8986 pp` on dev ID yet overfit LODO (`-1.2534 pp`).
   - On `LODO` (`17` curves), `Pairwise-BTL-Logit` (`+1.7901 pp` vs `Ridge`, `p_Holm=0.0472`) benefits from **`NaN`-exclusion survivor bias**: on `LODO_simpleqa` (excluded vs `Ridge`), `Pairwise-BTL-Logit` **crashed `-12.237 pp` vs `Domain-Mean`**, and on `LODO_QANTA` it collapsed to `BR=0.1256` (`NaN` vs both), because its linear Ridge anchor extrapolates unboundedly OOD. `ExtraTreesRegressor` (`+1.6557 pp` LODO, `+1.6840 pp` vs `Domain-Mean`, `+1.525 pp` on `simpleqa`, `0.2055` LODO ECE vs `0.2789`) is strictly more robust.

### Vector 8 — Brutal Failure & Negative-Result Preservation
All `v1`–`v4` failures are preserved without spin in [negative_results_ledger_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/negative_results_ledger_v4.md), including `v4`'s own failures: `horizon_sqrt` failing to beat `pd_fixed(0.002)` (`p=0.990`) or fix `WinoGrande T=600` (`-0.0994 pp`), `anytime_decay` `T=300` lag, `SignRun-EWMA` (`p_holm=1.0`) and pooled `BiCaR-Shared` (`p_holm=0.360`) NS vs `EWMA-PM`, `Platt/Isotonic/Intercept` calibration harming Pareto (`-0.17` to `-1.75 pp`), `RandomForestClassifier`/`HistGBR-Reg`/`Domain-Mean` LODO failures, `Pairwise-BTL-Logit` `simpleqa` crash (`-12.24 pp`), and `Probe20` failing ID (`-1.43 pp`), `FB-PT` (`-0.66 pp`), and short-horizon economics (`27/40` $T^*=\infty$).

### Vector 9 — Statistical Multiplicity & Non-Overlapping Curve Bias
> **Hostile Reviewer:** *"Are your p-values Holm-corrected globally, and what happens to `NaN` Pareto curves?"*

**Audit Check:**
- All primary families ran cluster-paired Wilcoxon signed-rank tests + cluster bootstrap CIs + Holm-Bonferroni corrections (`30`-test global Holm in `factorial_2x3_eval`, `10`-test Holm in `quality_tournament_eval`, `13`-test Holm in `causal_bottleneck_v4`, `6`-test Holm in probe sampling), independently recomputed to `< 1e-12` by `@verifier-leak`.
- **Non-Overlapping Curve Disclosure:** In `quality_tournament_eval.csv`, `3/17` LODO curves (`simpleqa`, `QANTA`, `locomo`) yield `NaN` vs `Ridge-Dense` because `Ridge-Dense` collapsed to `BR=0.06` (`QANTA`) or cheapest-arm quality (`simpleqa` `0.167` vs `0.475`); as exposed in Vector 7, `Pairwise-BTL-Logit`'s `p_Holm=0.0472` omits `simpleqa` where it crashed `-12.24 pp`. Similarly, in `probe_adaptation_eval.csv` (`n=20`), `13/40` `usd_saved_per_1k_diag` values are `NaN` (`q_overlap_span == 0`), and at `c_ann >= $0.01`, `34/40` to `40/40` curves fail spend overlap at $T \le 1000$. All `n_fin` counts are explicitly reported.

### Vector 10 — Contamination, Prior Split Exposure & External Validity
> **Hostile Reviewer:** *"Which eval splits were actually fresh/untouched vs recycled across `v2`/`v3`/`v4`, and how artificial is `A1`?"*

**Verified Against [dataset_provenance_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/dataset_provenance_audit_v4.md) & [historical_pricing_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/historical_pricing_audit_v4.md):**
- **Prior Exposure:** `SPROUT` `{202,303}`, `RouterBench` `{202,303}`, `AutoBench Sealed25`, and `WinoGrande heldout25` were previously evaluated in `v2`/`v3` (and `Frontier:hle` `seed=202` overlaps `Dev25` `hle` in `probe_adaptation_eval.csv`, explicitly flagged `dev_overlap=1` with `n=34` strict unseen sensitivity `+2.6378 pp`). Conversely, `R2-Bench` (`14` unused domains + `4` dev-untouched domains) and `xRouteBench` (`0` dev contact) had **zero dev exposure**. Note that `R2-Bench` (`4` domains) and `xRouteBench` (`seed=202`) were used in `v3 EV1`, though never tuned on. `Frontier:aime` has tiny sample size (`N=55`).
- **`A1` Epistemic Boundaries:** `A1` uses `10` verified historical tariff announcements replayed over frozen recorded benchmark tokens (`in_tok_true`, `out_tok_true`), ignoring production elasticity/caching, and carries **5 schema approximations**: (i) `o3` `-80%` ratio applied to `o3-mini`, (ii) `Gemini 2.5 Flash` non-thinking `$0.60/1M` pre-GA baseline, (iii) `R2-Bench` `gemini-flash` (`$0.10/$0.40`) mapped to `Gemini 2.5 Flash` GA in `MultiProvider_Hist_Combined`, (iv) `V3.1->V3.2` rates applied to `0324`/`0528` snapshots, and (v) discretized `100/300` diurnal cycles.

### Vector 11 — Probe Economics & Break-Even Horizon Realism
> **Hostile Reviewer:** *"Isn't probing $M=10..20$ LLMs on $n=20$ prompts prohibitively expensive in real deployments?"*

**Confirmed — Brutal Economic Reality:**
Across `probe_adaptation_eval.csv` (`n=20`, `40` clusters):
- **`27/40` (`67.5%`) have $T^* = \infty$** (`13/40` `NaN` vertical-dominance `q_overlap_span == 0`, `14/40` genuinely zero/negative matched-quality savings!).
- Only **`13/40` (`32.5%`)** achieve finite $T^*$:
  - `c_ann = $0.00`: `6/40` break even at $T \le 1000$, `9/40` at $T \le 3000$, `11/40` at $T \le 10{,}000$ (median finite `T* = 1,494.7`).
  - `c_ann = $0.01`: **`0/40`** at $T \le 1000$, `1/40` at $T \le 3000$, `6/40` at $T \le 10{,}000$ (median finite `T* = 10,072.3`).
  - `c_ann = $0.10`: **`0/40`** at $T \le 3000$, `1/40` at $T \le 10{,}000$ (median finite `T* = 95,243.0`).
- In `causal_bottleneck_v4.csv`, once `ExtraTreesRegressor` is deployed, `Probe20` adds only **`+0.1175 pp`** gross on LODO while hurting ID **`-2.1075 pp`**, and `$1.0379` probe inference USD equals `1.88x` baseline $T=300$ spend (`58%` of $T=1000$ spend). Moreover, `ZOODShiftTrigger` requires a `50`-prompt unlabelled warmup window and **misses `42%` of OOD shifts** (`58.0%` recall, failing on concept-drift domains like `MuSR` `20%`, `R2-Bench` `25%`, `FB-LODO` `40%`).

### Vector 12 — Compute Complexity, Fit Overhead & Online Latency
- **Online Routing Latency (`V3` clean benchmark, `< 350 KB` RAM):** `EWMA-PM|pd_damped` = `0.0521 ms/q`, `SignRun-EWMA` = `0.0529 ms/q`, `BiCaR-Shared` = `0.0691 ms/q` (`horizon_pacing.py` inner loop is `6.1x` faster than `router_v3.py`).
- **Offline Training Cost Tradeoff:** `Ridge-Dense` fits in **`0.04s`** on dev, whereas **`ExtraTreesRegressor` takes `5.92s`** (`~148x` slower offline, still trivial one-time CPU cost), `Pairwise-BTL-Logit` takes `10.94s`, and `HistGBR-Reg` takes `37.26s` (while performing worse!). Inference of `50` depth-12 trees across $M=10..20$ models remains sub-millisecond in batch/lightweight deployment, though higher than single dot-product `Ridge-Dense`.

### Vector 13 — Mathematical & Theoretical Validity (`Prop. 5`, `clip_01`, `TrueC-PD`)
- **Proposition 5 (`TrainP99`):** `EWMA-PM|horizon_sqrt+TrainP99` cuts `max_br` (`0.9973 -> 0.9828`, `p_holm = 2.90e-3`) and removes `v3`'s `pd_damped` penalty (`0.9828` vs `pd_base+TrainP99` `0.9926`), **yet** heavy-tail breaches persist on `Frontier_Tight` (`1.1217x`, `11.67% > 1.05`) and `R2Bench_Tight` (`1.5792x`, `11.67% > 1.05`). Provider hard `max_tokens` caps remain mandatory for probability-1 guarantees.
- **Unclipped Probe Scores (`clip_01=False`):** Required to avoid `[0,1]` saturation collapse on `SPROUT:RAGBench` (`+0.481` vs `-1.742 pp`), though scores outside `[0,1]` lose probabilistic interpretation (explicitly clipped only for `q_mse_eval`).
- **`TariffInformed` vs `TrueC-PD`:** Knowing exact historical tariff announcements adds `+0.1036 pp` (`p_holm=0.0135`) over blind `EWMA-PM|horizon_sqrt`, leaving `+0.9390 pp` (`~90%`) in unpredictable `out_tok_true`.

### Vector 14 — Quality-Ranking vs. Calibration Paradox (Sections 16–17)
- Across `23` eval curves, `MSE`/`Brier` (`r = -0.0560`, `p = 0.471`), `LogLoss` (`r = +0.0208`, `p = 0.789`), and `ECE` (`r = +0.0028`, `p = 0.971`) have **zero correlation** with routing Pareto quality, whereas `pair_inv_rate` (`r = -0.6067`, `p = 2.85e-18`; `-0.7284` incl. cals) and `spearman_within_prompt` (`r = +0.6019`) govern routing performance.
- Fitting `M` independent per-model `Platt`/`Isotonic`/`Intercept` maps on `id_val` improves ID `ECE` (`0.0234 -> 0.0187–0.0199`) yet introduces differing slopes/steps across arms that invert within-prompt rankings (`pair_inv_rate` rises `0.2713 -> 0.2801` ID, `0.3308 -> 0.3551` LODO), hurting Pareto on both ID and LODO.

### Vector 15 — Reproducibility, Parity & Artifact Integrity
- **Clean-Room Reproduction ([clean_room_reproduction_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/clean_room_reproduction_v4.md)):** `reproduce_v4.py` closes `v3`'s missing single-entrypoint gap—reproducing `46/46` SHA-256 checksums, `consolidated_router.py` vs `minimal_reference_v4.py` (`212` lines) vs `horizon_pacing.py` (`max|diff| = 2.842e-14 <= 1e-12`), and stratified slices across all `7` v4 CSVs (`0.000e+00` to `2.220e-14`) in `178.3s`.
- **Tests & Isolation:** `110/110` tests pass across all 5 suites (`tests`, `path_b/tests`, `v2`, `v3`, `v4`); `git diff --name-only` is empty (`0` tracked edits outside `omega_inf_v4/`). *(Note: `artifact_manifest_v4.json` was generated by `@consolidator` prior to `@verifier-leak` and `@hostile-judge` finalizing their reports, so the 46 hashed entries exclude the later audit files.)*

### Vector 16 — Honest Framing, Pedagogy & Viva Defensibility
- **Strengths:** Every piece (`ExtraTreesRegressor`, damped `eta` in `[0.002, 0.005]` / `0.08/sqrt(T)`, `EWMA-PM`, `TrainP99`, `minimal_reference_v4.py` in `212` lines) is crystal-clear to explain and defend in an M.Tech viva without hiding behind black-box deep nets or inflated novelty.
- **Mandatory Guardrail:** Never pitch `v4` as a "novel primal-dual algorithm" or "label-free probe adaptation," never cite `v3`'s `+2.05 / +8.08 pp` `E_Q_Proxy` as deployable headroom, and never conceal the `horizon_sqrt` vs `pd_fixed(0.002)` tie, `WinoGrande T=600` limit, calibration paradox, or `Probe20` short-horizon economic infeasibility.
