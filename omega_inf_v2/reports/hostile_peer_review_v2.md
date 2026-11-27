# Hostile Scientific Peer Review (v2) — Project Omega Absolute $\infty$ (`omega_inf_v2`)

**Reviewer Role:** Hostile Scientific Peer Reviewer & Gate Auditor (Division H, Roles 58 & 60)  
**Date:** `2026-11-26`  
**Audit Scope:** Full pre-evaluation lock ([frozen_protocol_v2.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_v2.json), [frozen_protocol_lock_v2.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_lock_v2.json)), `5,946` quarantined dev runs ([candidate_search_history.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/candidate_search_history.json)), and `13,644` non-dev/sealed runs across `EV-1`–`EV-5` ([omega_v2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/omega_v2_summary.json)).

---

## Executive Summary (Zero-Spin Verdict)

If `omega_inf_v2` is pitched to a tough NeurIPS/ICML/M.Tech committee as a breakthrough algorithmic paper—whether claiming **Factorized Token-Tariff Calibration (`FTTC`)**, **Adaptive Conformal Tail Guards (`ACI-Q90`)**, **higher-capacity offline cost predictors**, or **`SignRun-EWMA`** as a new universal theorem—**it will be rejected or dismantled in viva**. Every algorithmic primitive is classical (`1954`–`2026`), `FTTC` overfits dev split `101` and fails to beat `EWMA-PM` on blind sealed `EV-3`, `ACI-Q90` loses decisively to static `TrainP99`, `HistGBR-Gamma` / `Spline-Ridge` reduce `Log-MAE` by `19%–22%` with null-to-negative routing impact, and even `SignRun-EWMA` yields a modest `+0.0943 pp` over `EWMA-PM` that fails conservative 24-test global Holm correction (`p_holm_global = 0.3316`).

What **does** survive hostile scrutiny—cleanly, honestly, and with zero spin—is the **Section 23 Option G + Option H synthesis** (preserving `BiCaR-Shared` for linear-backbone LODO):
1. **Option G (`SignRun-EWMA`):** A ~10-line core non-parametric Tier-1 upgrade over `EWMA-PM` (`0.0915 ms/q`, `218.27 KB`) that achieves `+0.4625 pp` vs `PD-Base` (`p_holm_global = 0.000437`), `+0.0943 pp` vs `EWMA-PM` across `n=72` clusters (`45/72` wins, `p_holm_family = 0.0349`), `+0.0862 pp` on sealed `EV-3` (`36/58` wins, `p = 0.0375`), and `+0.1005 pp` (`7/8` wins) on `EV-5` `mean_cost` Pareto curves with zero spend confounding (`rho = -0.00025, p = 0.9987`).
2. **Option H (Empirical Boundary, Observability-Tier, Predictor-Capacity & Heavy-Tail Study):** Falsifying `FTTC` vs `EWMA-PM` while proving why `FTTC-Receipt-PM` beats `Receipt-IO` (`+0.3157 pp, p_holm_global = 0.02078`), falsifying offline MAE-to-routing transfer (`EV-1A`), falsifying `ACI-Q90` vs `TrainP99` (`p_holm_global = 0.00123`) while showing `TrainP99` eliminates `>1.05x` frontier heavy-tail breaches (`1.1080 -> 1.0389`), documenting the frontier CoT negative cost-quality anomaly on `HLE`, and preserving `BiCaR-Shared` for linear-backbone LODO (`+2.24 pp` vs `EWMA-PM` on `RB_202_MBPP_mixed`).

---

## Attack Vector 1: Zero Primitive Novelty

1. **Every Building Block Is Prior Art (`1954`–`2026`):** As already documented in [literature_and_novelty_destruction.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/reports/literature_and_novelty_destruction.md), none of `omega_inf_v2`'s mechanisms introduce a new mathematical theorem or primitive:
   - `SignRun-EWMA` combines classical non-parametric sign-run change detection (consecutively concordant residuals outside a deadzone, related to Wald/Page sequential run tests and `CD-UCB` resets, Liu et al. 2018) with scalar exponential forgetting (`EWMA-PM`, structurally identical to Liu et al., 2026, `arXiv:2604.08075`).
   - `FTTC-Receipt-PM` / `Shared` combines 2×2 discounted RLS on `(in_tok, out_tok)` receipts (existing `Receipt-IO` baseline + standard RLS) with an EWMA/discounted-Ridge residual on `log(out_tok / out_tok_hat)`.
   - `BiCaR-Shared` is mathematically equivalent to the point estimator of `D-LinUCB` (Russac et al., 2019).
   - `ACI-Q90` is verbatim Adaptive Conformal Inference (Gibbs & Candès, 2021) applied to receipt log-ratios, and tail-quantile gating echoes `ADP-HT` (Qin et al., 2026).
   - `TrainP99` is an empirical `0.99` quantile multiplier on training residuals.
2. **No Breakthrough Regret Bound:** `omega_inf_v2` introduces no new KKT, dynamic-regret, or sample-complexity theorem beyond `BiCaR` Propositions 1–5.
3. **Mandatory Citation Hygiene:** As audited in `literature_and_novelty_destruction.md` §1.2, `arXiv:2604.09613` was withdrawn on `2026-04-14` as a duplicate of **`arXiv:2604.08075`** (Liu et al., 2026). Any thesis chapter or bibliography must cite `arXiv:2604.08075` exclusively.
4. **Survival Condition:** The contribution must be framed strictly around **problem-setting constraints (100% quality-label-free, receipt-only causal firewall)** and **falsification-driven empirical engineering**, never algorithmic invention.

---

## Attack Vector 2: Dev-to-Blind Overfitting & Reversal (`FTTC-Receipt-PM` & `FTTC-Receipt-Shared`)

`FTTC` was the headline Tier-2 hypothesis in [frozen_protocol_v2.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_v2.json) (`mod_d_token_tariff_tier2_primary`). On blind evaluation, **both variants failed `Option_D_TokenLevel`**.

| Metric / Split | `FTTC-Receipt-PM` | `FTTC-Receipt-Shared` | `Receipt-IO` | `EWMA-PM` | `PD-Base` |
|---|---:|---:|---:|---:|---:|
| **Dev Stage 3A (`SPROUT 101`, `n=36`)** | `0.8481` (`+0.356` vs EWMA) | `0.8484` (`+0.381` vs EWMA) | `0.8444` | `0.8446` | `0.8448` |
| **Non-Dev `EV-2` (`n=44` clusters, %)** | `62.6904` | `62.8579` | `62.6511` | `62.8126` | `61.6635` |
| **Sealed `EV-3` (`n=58` clusters, %)** | `60.4932` | `60.0294` | `60.1774` | **`60.6016`** | `60.2254` |
| **Sealed `EV-3` Row-Weighted Mean** | `0.6324` | `0.6298` | `0.6300` | **`0.6325`** | `0.6293` |
| **`EV3C_FusionBench_ThinkTest`** | `0.4049` | **`0.3883`** *(collapse)* | `0.3977` | **`0.4121`** | `0.4037` |
| **`EV-5` Pareto vs `EWMA-PM` (6 curves)** | **`-0.2073 pp`** (`0/6` wins) | `+0.2445 pp` (`6/6` wins) | *(ref)* | `0.0000` | *(ref)* |

1. **Complete Reversal vs `EWMA-PM` on Sealed `EV-3`:**
   - `FTTC-Receipt-PM` gained `+0.3555 pp` over `EWMA-PM` on dev `SPROUT 101`, yet **lost `-0.1084 pp`** on sealed `EV-3` (`29/58` wins, Wilcoxon `p = 0.8035`, `p_holm_family = 0.8035`, `p_holm_global = 1.0000`) and lost `0/6` `EV-5` Pareto curves (`-0.2073 pp`, range `-0.2899` to `-0.0368 pp`).
   - `FTTC-Receipt-Shared` gained `+0.3808 pp` over `EWMA-PM` on dev `SPROUT 101`, yet **lost `-0.5722 pp`** on sealed `EV-3` (`22/58` wins, Wilcoxon `p = 0.0332`, `p_holm_family = 0.1329`, `p_holm_global = 0.5980`).
2. **Collapse of `FTTC-Receipt-Shared` on `EV3C_FusionBench_ThinkTest`:**
   - On the `126 × 20` sealed `*_think` split (`T=600`, zero-shot from non-think `FusionBench-Train`), `FTTC-Receipt-Shared` drops to **`0.3883`**, trailing `EWMA-PM` (`0.4121`) by **`-2.38 pp`**, `PD-Base` (`0.4037`) by **`-1.54 pp`**, and `FTTC-Receipt-PM` (`0.4049`) by **`-1.66 pp`**.
   - **Mechanism:** `FTTC-Receipt-Shared` fits a 19-dimensional discounted Ridge vector (`gamma_sh_tok = 0.992, reg_sh_tok = 30.0`) on `log(out_tok / out_tok_hat)` across all 20 models over `T=600` steps. Under the non-think-to-think zero-shot shift on 126 short prompts (`<200` chars), the 19-dim shared contextual vector under-fits heterogeneous model-specific CoT verbosity (`LogMAE = 0.4586` hgb / `0.4512` ridge vs `EWMA-PM` `0.4084` / `0.3486`) while its slow `gamma_sh_tok = 0.992` lags behind `EWMA-PM`.
3. **Why `FTTC-Receipt-PM` Still Legitimately Beats `Receipt-IO`—And Why Its Base Drags It Below `EWMA-PM`:**
   - Against `Receipt-IO` on sealed `EV-3` (`n=58`), `FTTC-Receipt-PM` wins **`+0.3157 pp`** (`38/58` wins, `95% CI [+0.1482, +0.4984]`, Wilcoxon `p = 0.000990`, `p_holm_family = 0.00594`, **`p_holm_global = 0.02078`**). It legitimately fixes `Receipt-IO`'s output-verbosity blind spot (tracking per-model `out_tok / out_tok_hat` with `gamma_tok = 0.92`, cutting `EV-3` `LogMAE` from `0.5985` to `0.5356`, and `EV-2` `LogMAE` from `0.5166` to `0.4955`).
   - However, `FTTC-Receipt-PM` depends on `Factorized-Token-Ridge` as its ex-ante cost base. In `EV1A`, `Factorized-Token-Ridge` has **`+23.00%` worse ex-ante `Log-MAE`** than `Ridge-Dense` (`0.6060` vs `0.4927`) and loses **`-0.2078 pp`** overall (`-0.3325 pp` on `PD-Base`). Similarly on `EV3C`, `Factorized-Offline+PD` scores `0.3988` (`LogMAE 0.5851` ridge) vs `PD-Base` `0.4037` (`0.5299` ridge). Thus, `FTTC-Receipt-PM` spends its online token-tariff gain digging out of a weaker offline `Factorized-Token-Ridge` base, leaving it below monolithic `EWMA-PM` (`EV-3` `LogMAE 0.5356` vs `0.5123`; quality `0.6049` vs `0.6060`).
4. **Gate Decision:** `Option_D_TokenLevel` is **REJECTED**.

---

## Attack Vector 3: Modest Effect Size & Global Multiplicity Caveat of `SignRun-EWMA`

`SignRun-EWMA` (`k_run = 4, delta0 = 0.25, rho_reset = 0.25`) is the cleanest survivor of the tournament, **but a hostile reviewer can attack its small magnitude and multiplicity boundary**:

1. **Positive Evidence (Genuine, Unconfounded Signal):**
   - **Pre-registered Family `F3` (`EV1B + EV3`, `n=72` clusters):** Beats `PD-Base` by **`+0.4625 pp`** (`51/72` wins, Wilcoxon `p = 1.82e-5`, `p_holm_family = 7.28e-5`, **`p_holm_global = 0.000437`**) and beats `EWMA-PM` by **`+0.0943 pp`** (`63.2777%` vs `63.1834%`, `45/72` wins, `95% CI [+0.0277, +0.1645]`, Wilcoxon `p = 0.01745`, `sign_p = 0.01034`, `perm_p = 0.00750`, **`p_holm_family = 0.03491`**). By contrast, `Adaptive-EWMA-PM` fails `F3` vs `EWMA-PM` (`+0.0909 pp`, `39/72` wins, `p_holm_family = 0.1645`).
   - **Sealed `EV-3` (`n=58` clusters):** Beats `EWMA-PM` by `+0.0862 pp` (`36/58` wins, Wilcoxon `p = 0.03751`, `perm_p = 0.02870`).
   - **`EV-5` Matched-Spend `mean_cost` Pareto (`8` curves):** Mean **`+0.1005 pp`** over `EWMA-PM` with **`7/8` wins** (and `-0.0001 pp` virtual tie on `Frontier_202_Combined_HLE+asym` `hgb`; max `+0.2221 pp` on `Frontier_202_HLE_LODO` `hgb` and `+0.1884 pp` on `SPROUT_202_Combined_LODO+asym` `hgb`).
   - **Zero Spend Confounding:** `EV3` `mean_dbr = -0.00061`, Spearman `rho = -0.00025` (`p = 0.9987`); `EV2` `mean_dbr = -0.00019`, `rho = -0.049` (`p = 0.8237`); `EV1B` `mean_dbr = 0.0`, `rho = 0.0` (`p = 1.0`).
2. **Three Unavoidable Hostile Weaknesses:**
   - **Global 24-Test Holm Miss vs `EWMA-PM`:** Under conservative 24-test Holm correction across all five families `F1`–`F5`, `SignRun-EWMA` vs `EWMA-PM` yields **`p_holm_global = 0.3316`** (`> 0.05`). It is statistically significant *within* its pre-registered family `F3` (`0.0349`) and on `EV-3` unadjusted (`0.0375`), NOT under experiment-wide 24-test correction.
   - **Null on `EV-2` Alone (`n=44` clusters):** `+0.0309 pp` (`62.8436%` vs `62.8126%`, `20/44` wins, Wilcoxon `p = 0.6463`), and trails `EWMA-PM` slightly on `EV2C_FusionBench_PartialTest` (`0.6382` vs `0.6435`) and `EV1B` `ID:SPROUT ridge_dense` (`-0.2675 pp`).
   - **Severe Deficit vs `BiCaR-Shared` on Linear-Backbone LODO:** On `EV-5` `RB_202_MBPP_mixed` with `ridge_dense`, `BiCaR-Shared` achieves **`+2.2392 pp`** over `EWMA-PM` (`+2.1579 pp` vs `PD-Base`), whereas `SignRun-EWMA` gets only **`+0.0188 pp`** vs `EWMA-PM` (`-0.0521 pp` vs `PD-Base`)—trailing `BiCaR-Shared` by **`2.22 pp`** (`+2.24 pp` `BiCaR-Shared` lead over `EWMA-PM`). A scalar per-model calibrator cannot capture cross-model linear prompt-length residuals (`%Q`).

---

## Attack Vector 4: Offline Predictor Capacity Null (`EV-1A`)

| Offline Cost Predictor (`EV1A`, `n=24` clusters) | Ex-Ante `Log-MAE` | `Log-MAE` Δ vs `Ridge-Dense` | `mean_q` | `dq_vs_ridge_pp` | Family `F4` Wilcoxon `p` (`p_holm_family`) |
|---|---:|---:|---:|---:|---|
| `Ridge-Dense` | `0.4927` | `0.00%` | `0.7690` | `0.0000` | *(ref)* |
| `GammaGLM-Dense` | `0.4433` | `-10.03%` | `0.7696` | `+0.0585` | `0.3902` (`1.000`) |
| `Spline-Ridge` | `0.4004` | **`-18.73%`** | `0.7687` | **`-0.0268`** | `0.4274` (`1.000`) |
| `HistGBR-Gamma` | `0.3840` | **`-22.07%`** | `0.7664` | **`-0.2569`** | `0.9664` (`1.000`) |
| `HistGBR-LogSq` | `0.3753` | `-23.82%` | `0.7663` | `-0.2723` | *(ref vs Gamma: `p=0.1895`)* |
| `Factorized-Token-Ridge` *(SPROUT only, `n=48`)* | `0.6060` | `+23.00%` | `0.8565` | `-0.2078` | *(eliminated base)* |

**Hostile Finding:** Better offline cost regression does **not** improve fixed-`Q_hat` routing. Cutting `Log-MAE` by `19%` (`Spline-Ridge`) or `22%–24%` (`HistGBR-Gamma` / `HistGBR-LogSq`) produces **null or negative** routing deltas (`-0.027 pp`, `p=0.427`; `-0.257 pp`, `p=0.966`). Why? Because fixed `Q_hat` (`Ridge-Dense` or `HistGBR`) often has correlated errors with `Ridge-Dense` `C_hat` along prompt-length axes, and improving `C_hat` uniformly off the KKT boundary changes `argmax(q_hat - lambda * c_eff)` unpredictably—or overfits LODO domains where non-linear trees extrapolate worse than `Ridge-Dense` (`Stage 1` `AutoBench-Dev25`: `HistGBR-Gamma` `LogMAE 0.7058` vs `Ridge-Dense` `0.6300`).

---

## Attack Vector 5: Heavy-Tail Conformal Guard Failure (`EV-4`)

`ACI-Q90` (`Mod E`) was hypothesized to dynamically contain heavy-tailed reasoning budget overruns better than static `TrainP99`. **The experiment cleanly falsified `ACI-Q90`:**

1. **Why `ACI-Q90` Failed Mechanistically:** In [risk_control.py:67-94](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/risk_control.py#L67-L94), `ACI-Q90` initializes at `q_init = 0.0` (multiplier `1.0x`) and updates `q <- clip(q + 0.08 * (exceed - 0.10), 0.0, 2.30)`. Between rare `>10x` CoT tail events, every normal call shrinks `q` by `0.008`, pinning `q_tau` near `0` so the guard is effectively asleep when an extreme spike strikes (`AutoBench Sealed25`: `EWMA-PM+ACI-Q90` is literally bit-identical to `NoGuard` at `max_br = 1.2132`, `mean_q = 0.9258`).
2. **Decisive Defeat vs `TrainP99` (`Family F5`):**
   - Across `n=36` `EV-4` clusters (`EWMA-PM+ACI-Q90` vs `EWMA-PM+TrainP99`): `ACI-Q90` has significantly **worse** `max_br` (`0.9960` vs `0.9840`, `+0.0120`, only `2/36` wins, Wilcoxon `p = 0.0000534`, `p_holm_family = 0.000214`, **`p_holm_global = 0.001228`**).
   - On `EV4B_Frontier_HeavyTails` (`n=120`, tight `bf in {0.05, 0.10, 0.15}`): `NoGuard` hits `max_br = 1.1080`, `p99_br = 1.0848`, `1.67% > 1.05`; `ACI-Q90` still hits `max_br = 1.1080`, `0.83% > 1.05`; **`TrainP99` cuts `max_br` `1.1080 -> 1.0389`, `p99_br` `1.0848 -> 1.0150`, achieves `0.00% > 1.05` and `0.00% > 1.10`, cuts fallback rate `1.18% -> 0.15%`, and slightly improves quality (`0.7280 -> 0.7288`)**.
   - On `EV4A_AutoBench_Sealed25` (`n=60`): `TrainP99` cuts `max_br` `1.2132 -> 1.1091`, `p99_br` `1.1517 -> 1.0863`, `p95_br` `1.0670 -> 1.0103`, `pct > 1.05` `6.67% -> 5.00%`, and raises `mean_q` `0.9258 -> 0.9260`.
3. **Preserved Proposition 5 Limit:** Even `TrainP99` reaches `max_br = 1.2883` (`2.50% > 1.10`) on `EV4A_AutoBench_NonDev35` (`n=120`), confirming that no ex-ante affordability check can guarantee a probability-1 hard cap when realized CoT bills are revealed post-call.

---

## Attack Vector 6: Frontier Reasoning Negative Cost-Quality Anomaly (`EV-5`)

On sealed `LLMRouterBench-Frontier` (`EV-5` `Frontier_202_HLE_LODO` and `Frontier_202_Combined_HLE+asym`), **`PD-Base` beats BOTH `EWMA-PM` and oracle `TrueC-PD` on 7-budget matched-spend Pareto curves**:
- Relative to `PD-Base` on `Frontier_202_HLE_LODO`: `TrueC-PD` loses **`-0.7527 pp`** (`ridge_dense`) and **`-0.5711 pp`** (`hgb`); `SignRun-EWMA` loses `-0.2085 pp` (`ridge_dense`) / `-0.6376 pp` (`hgb`); `EWMA-PM` trails `TrueC-PD` by `-0.3093 pp` (`hgb`) and leads `TrueC-PD` by `+0.4274 pp` (`ridge_dense`), still remaining `-0.31 pp` to `-0.86 pp` below `PD-Base`!
- Relative to `PD-Base` on `Frontier_202_Combined_HLE+asym`: `TrueC-PD` loses **`-0.7531 pp`** (`ridge_dense`) and **`-0.6688 pp`** (`hgb`).
- **Verified Empirical Cause (`llmrouterbench_frontier_compact.parquet`, `hle`, `n=488`):** Within individual frontier models on `HLE`, realized token cost has **near-zero or negative correlation with correctness**: `glm-4.6` (`r = -0.1015, p = 0.0249`), `claude-sonnet-4` (`r = -0.0480`), `deepseek-v3-0324` (`r = -0.0463`), `kimi-k2-0905` (`r = -0.0345`), `intern-s1` (`r = -0.0248`), and only `r = +0.0641` (`gemini-2.5-pro`) and `r = +0.1020` (`gpt-5`). Because `gemini-2.5-pro` (`23.57%` acc, `$0.1330`/q) and `gpt-5` (`26.43%` acc, `$0.0777`/q) massively outperform cheap models (`3.07%–6.35%` acc, `$0.0008–$0.0045`/q), knowing per-query realized CoT cost spikes (`TrueC-PD`) causes the router to reject expensive `gpt-5`/`gemini-2.5-pro` draws on long-CoT queries (`TrueC-PD` spends `$0.006248`, `br=0.9619` vs `PD-Base` `$0.006477`, `br=0.9922`), losing accuracy (`0.4759` vs `0.4851`), whereas `PD-Base`'s smoother ex-ante cost averages keep routing to the capable frontier models.

---

## Attack Vector 7: System Complexity, Latency & Memory (`EV-5` Clean Profile)

Measured on single-thread M1 CPU (`OMP_NUM_THREADS=1`, Pass 1 timing without `tracemalloc`, Pass 2 `tracemalloc` peak KB, `SPROUT` `T=1000`, `M=14`) in [ev5_latency_memory_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/results/ev5_latency_memory_clean.json):

| Method | Online Step Median (`ms/q`) | Online Step Mean (`ms/q`) | Peak Memory (`KB`) | Complexity / Practical Note |
|---|---:|---:|---:|---|
| `PD-Base` | `0.0696` | `0.0697` | `217.08` | Uncalibrated baseline |
| `EWMA-PM` | `0.0848` | `0.0850` | `217.78` | Scalar per-arm EWMA |
| `Adaptive-EWMA-PM` | `0.0880` | `0.0881` | `218.25` | Trigg–Leach VFF; NS vs `EWMA-PM` |
| **`SignRun-EWMA`** | **`0.0915`** | **`0.0938`** | **`218.27`** | ~10-line core sign-run logic (`calibrators_alt.py:700-718`); `+0.0068 ms/q`, `+0.49 KB` vs `EWMA-PM` |
| `BiCaR-Shared` | `0.1136` | `0.1150` | `223.49` | `O(p^2)` 19-dim Gram; essential for linear-backbone LODO |
| `Receipt-IO` | `0.1578` | `0.1571` | `229.24` | 2×2 RLS + `Factorized-Token-Ridge` base |
| `FTTC-Receipt-PM` | `0.1881` | `0.1881` | `229.24` | `2.05x` slower step than `SignRun-EWMA` |
| `FTTC-Receipt-Shared` | `0.2132` | `0.2131` | `229.97` | `2.33x` slower step than `SignRun-EWMA` |
| `Agg-FS-PerModel` | `0.2376` | `0.2387` | `251.94` | `2.60x` slower step than `SignRun-EWMA` |
| `FTTC-Receipt-PM+ACI-Q90` | `0.2344` | `0.2391` | `229.74` | `2.56x` slower step than `SignRun-EWMA` |

*(Offline frontend overhead: `PromptFeaturizer` `0.1758 ms/q` + `Ridge-Dense` `0.00051 ms/q` with `0.0049 s` 3k-row fit, vs `HistGBR-LogSq` `0.1351 ms/q` with `5.22 s` fit.)* `SignRun-EWMA` adds `< 7 microseconds/query` and `< 0.5 KB` over `EWMA-PM`.

---

## Attack Vector 8: Section 23 Final Verdict & M.Tech Viva Defensibility

Under the pre-registered decision rules in [frozen_protocol_v2.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/config/frozen_protocol_v2.json):
- `Option_D_TokenLevel` (`FTTC-Receipt-PM` / `Shared` as primary contribution): **REJECTED** (loses to `EWMA-PM` on `EV-3` and `EV-2`; `FTTC-Shared` collapses on `EV3C`).
- `Option_E_RiskGuard` (`ACI-Q90`): **REJECTED** (statistically loses to static `TrainP99`, `p_holm_global = 0.00123`).
- **Final Selected Position: Option G (`SignRun-EWMA` 10-line Tier-1 upgrade) + Option H (Unified Empirical Regime, Observability-Tier, Predictor-Capacity & Heavy-Tail Study with `TrainP99` guard), explicitly preserving `BiCaR-Shared` for linear-backbone LODO (`RB:MBPP` `+2.24 pp` vs `EWMA-PM`).**

### Why This Verdict Is M.Tech Viva-Proof
1. **Zero Overclaiming:** We do not pretend `SignRun-EWMA` solves linear-LODO cross-model prompt shifts (we keep `BiCaR-Shared` for that regime), we do not claim `p_holm_global < 0.05` vs `EWMA-PM` (`0.3316` is disclosed openly alongside `p_holm_family = 0.0349`, `EV-3 p = 0.0375`, `7/8` `EV-5` Pareto wins, and `p_holm_global = 0.00044` vs `PD-Base`), and we do not salvage falsified `FTTC`, `ACI-Q90`, or `HistGBR-Gamma` claims.
2. **Complete Negative Preservation:** All `30` dev eliminations and `6` sealed/non-dev falsifications remain on record, proving genuine hypothesis testing rather than post-hoc storytelling.
3. **Clear Engineering Takeaway:** Under a 100% quality-label-free receipt-only firewall, **simple per-arm sign-run reset (`SignRun-EWMA`, `0.0915 ms/q`) + static `TrainP99` reserve (`0.00% > 1.05` on `EV4B`) + `BiCaR-Shared` for linear-backbone domain shifts** outperforms complex token-factorized, adaptive-conformal, tree-cost, and Fixed-Share mixture routers on reliability, speed, and out-of-sample fidelity.
