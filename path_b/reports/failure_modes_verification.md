# Failure Mode & Code Audit Report (Failures A–E) — Project Omega Infinity (Path B)

**Auditor:** Failure Mode & Code Auditor (Division C, Agent 14 & Division F, Agent 41)  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Verification Basis:** Direct inspection of source code (`src/routing/bicar.py`, `src/routing/baselines.py`, `src/routing/policies.py`, `src/features/featurizer.py`, `src/models/predictors.py`, `rescue/run_rescue_experiments.py`, `rescue_v3/run_v3_diagnostics_and_stats.py`), raw CSVs (`rescue/results/rescue_suite*.csv`), `rescue_v3/table12_budget_overrun_tails.md`, and `rescue_v3/v3_diagnostics_summary.json`.

---

## 1. Failure A — Hierarchical Interference (Gauss-Seidel Coupling & Shared-Intercept Leakage)

### 1.1 Exact Code Verification
- **Design Matrices Include Collinear Intercepts:**
  - `src/routing/bicar.py:146-153`: `Psi` (`(T, d+1)`) sets `Psi[:, 0] = 1.0` and `Psi[:, 1:] = X_ctx`; `Psi_m` (`(T, 1 + len(pm_cols))`, default `pm_cols=(3,)`, standardized `non_ascii_ratio` per `src/features/featurizer.py:25-26`) sets `Psi_m[:, 0] = 1.0`.
  - `src/routing/baselines.py:152-159`: Identical intercept construction for `bicar_hier_clipped` (`Psi[:, 0] = 1.0`, `Psi_m[:, 0] = 1.0`).
  - Both `w_sh` and `w_m[m]` are added linearly in prediction: `tot_corr = np.clip(sh_corr + mod_corr, clip_corr_lo, clip_corr_hi)` (`src/routing/bicar.py:176-179`; `src/routing/baselines.py:215-218`).
- **Alternating Gauss-Seidel Updates:**
  - `src/routing/bicar.py:225-257` (for `mode == "hier"`):
    1. **Shared step (`lines 225-232`):** Computes `target_sh = y_r - (float(w_m[m_t] @ psi_m) if use_pm else 0.0)` (`line 226`), updates `A_sh *= gamma_sh; A_sh += np.outer(psi, psi)`, `b_sh *= gamma_sh; b_sh += target_sh * psi` (`lines 227-230`), and solves `w_sh = np.linalg.solve(A_sh + I_sh, b_sh)` every `resolve_every=5` steps or `t < 20` (`lines 231-232`).
    2. **Per-model step (`lines 233-257`):** Uses the *just-updated* `w_sh` to compute `rem_y = y_r - (float(psi @ w_sh) if use_sh else 0.0)` (`line 234`), updates only arm `m_t` (`Am *= gamma_m; bm *= gamma_m`, `lines 235-238`), and solves `w_m[m_t]` via 2x2 Cramer solve with `reg_m` (`lines 239-253`) or `np.linalg.solve(Am + I_m, bm)` (`lines 255-257`).
  - `src/routing/baselines.py:278-310` (for `mode == "bicar_hier_clipped"`):
    - Identical alternating Gauss-Seidel update with cross-residual clipping to `[-clip_y, clip_y]` (`clip_y=3.0`): `target_sh = float(np.clip(y_r - float(w_m[m_t] @ psi_m), -clip_y, clip_y))` (`line 280`), shared Gram update & solve (`lines 281-286`), followed by `rem_y = float(np.clip(y_r - float(psi @ w_sh), -clip_y, clip_y))` (`line 288`) and per-model update & solve (`lines 289-310`).

### 1.2 Mechanism of Single-Arm Shock Leakage via `w_sh`
1. **Collinear Intercept + Ridge Shrinkage:** Because both `w_sh[0]` and `w_m[m, 0]` represent intercept log-cost shifts, any single-arm shock $\Delta$ on arm $1$ leaves a positive residual `target_sh = y_r - w_m[1]@psi_m` until `w_m[1]` catches up. Because `w_m[1]` is shrunk by `reg_m=15.0` and decays slowly (`gamma_m=0.985`), `w_sh` absorbs a permanent fraction of the shock.
2. **Closed-Form Fixed-Point Approximation:** With `c_sh = (1 - 0.992)*30.0 = 0.24` and `c_m = (1 - 0.985)*15.0 = 0.225`, if arm $1$ is visited with probability $p_1$, steady-state elimination in the intercept-only approximation gives:
   $$w_{\text{sh}}^* = \frac{c_m}{(1 + c_{\text{sh}})(1 + c_m) - 1} p_1 \Delta = \frac{0.225}{0.519} p_1 \Delta = \frac{75}{173} p_1 \Delta \approx 0.4335\, p_1 \Delta.$$
3. **Timescale Asymmetry:** `A_sh, b_sh` decay on **every step** (`gamma_sh=0.992`, $n_\infty = 125.0$), whereas `A_m[m_t], b_m[m_t]` decay **only when arm `m_t` is selected**. Thus `w_sh` reacts first and broadcasts `+w_sh[0]` to **all unshocked arms** via `c_eff = C_hat[t] * exp(sh_corr + mod_corr)`.
4. **Verified 2-Arm Warm-Start Trace (`rescue_v3/v3_diagnostics_summary.json` `toy_gauss_seidel_vs_ewma`, $\Delta = \ln 5 = 1.60944$):**
   - Hit $k=1$: `ewma_rel_sep = 0.07316`, `hier_rel_sep = 0.01958` (`3.74x` gap), `w_sh = 0.01038`, `wm1 = 0.01958`, `wm2 = 0.0`.
   - Hit $k=10$: `ewma_rel_sep = 0.58710`, `hier_rel_sep = 0.18320`, `w_sh = 0.09164`, `wm1 = 0.17814`, `wm2 = -0.00506`.
   - Hit $k=30$: `ewma_rel_sep = 1.14908` (`71.40%`), `hier_rel_sep = 0.47664` (`29.62%`), while leaked `w_sh = +0.21224` nats and `wm2 = -0.03708` nats — leaving a net upward bias of `+0.17516` nats (`+19.14%` cost inflation) on the *unshocked* arm!

### 1.3 Empirical Shock Deficits (`BiCaR-Hier-Clip` vs `EWMA-PM`, Post-Shock Quality)
Verified directly from `rescue/results/rescue_suite2_price_drift.csv`, `rescue/results/rescue_suite3_fusionbench_shocks.csv`, and `rescue_v3/v3_diagnostics_summary.json`:

| Slice | Cluster Unit | `EWMA-PM` | `BiCaR-Hier-Clip` | `Hier-Clip - EWMA-PM` | Wins (`Hier-Clip > EWMA`) | Exact Wilcoxon $p$ |
|---|---|---:|---:|---:|:---:|---:|
| **S2A** (`S2A_SPROUT_TokenTable`) | 6 regimes (90 streams/meth) | `0.838279` | `0.837525` | **`-0.0754 pp`** | `2/6` | `0.4375` |
| **S2B** (`S2B_BillDrift`) | `n=5` models (`n=15` cells) | `0.798342` | `0.796409` | **`-0.1933 pp`** | **`0/5`** (`5/15` cells) | `0.0625` (`p=0.01245` cells) |
| **S3B** (`FusionBench Shocks`) | `n=4` models (`n=12` cells) | `0.671881` | `0.671539` | **`-0.0341 pp`** | `1/4` (`0/3` excl. dsr1) | `0.3750` |
| **Pooled (`S2B + S3B`)** | **`n=9` unique models** | `0.742137` | `0.740911` | **`-0.1226 pp`** | **`1/9`** | **`0.01172`** (`95% CI [-0.1880, -0.0543] pp`) |
| **Pooled Excl. `deepseek-r1`** | `n=8` unique models | `0.751533` | `0.750063` | **`-0.1471 pp`** | **`0/8`** | **`0.00781`** |

---

## 2. Failure B — Slow Adaptation & Event-Time Staleness

### 2.1 Hyperparameter & Forgetting-Speed Verification
- **`BiCaR-Hier` / `BiCaR-Hier-Clip`:** `gamma_m = 0.985`, `reg_m = 15.0` (`src/routing/bicar.py:78,80`; `src/routing/baselines.py:88,90`); `gamma_sh = 0.992`, `reg_sh = 30.0` (`bicar.py:77,79`; `baselines.py:87,89`).
- **`EWMA-PM`:** `gamma_pm = 0.95`, `reg_pm = 2.0` (`src/routing/baselines.py:71-72`; `rescue/run_rescue_experiments.py:232`).

| Metric | `EWMA-PM` ($\gamma=0.95, \text{reg}=2.0$) | `BiCaR-Hier` Per-Model ($\gamma_m=0.985, \text{reg}_m=15.0$) | Ratio / Gap |
|---|---:|---:|---|
| Effective Sample Size $n_\infty = 1/(1-\gamma)$ | `20.00` | `66.67` | `3.33x` heavier inertia |
| Event-Time Half-Life $\ln 2 / |\ln \gamma|$ | **`13.51` visits** | **`45.86` visits** | **`3.40x` slower forgetting** |
| Ridge Penalty `reg` | `2.0` | `15.0` | **`7.50x` stronger shrinkage** |
| Asymptotic Ceiling $n_\infty / (n_\infty + \text{reg})$ | `90.91%` | `81.63%` | `-9.28 pp` attenuation |
| Uncoupled Step Response at $k=1$ | `4.55%` | `1.22%` | **`3.71x`** (`3.07x` coupled relative sep.; `3.74x` trace hit 1) |
| Uncoupled Step Response at $k=10$ | `36.48%` | `11.45%` | **`3.19x`** (`3.20x` coupled) |
| Uncoupled Step Response at $k=30$ | `71.40%` | `29.76%` | **`2.40x`** (`2.41x` coupled) |

### 2.2 Event-Time Staleness After 500 Unvisited Steps (`ewma_pm`)
In `src/routing/baselines.py:252-255`, `cnt_y` and `sum_y` decay **only at index `[m_t]`** when `m_t` is visited (`A_m[m_t], b_m[m_t]` behave identically at `bicar.py:235-238`). Unvisited arms undergo **0% decay** regardless of elapsed global steps:
- If arm $m$ accumulated 50 pre-cut visits at $+ \ln 3$ (`cnt_y[m] = 18.4611, sum_y[m] = 20.2816, theta_pm[m] = +0.9912`), after **500 unvisited steps** `theta_pm[m]` stays frozen at **`+0.9912`** (`2.695x` inflation). Even after one post-cut observation (`0.3x`), `theta_pm[m]` moves only to `+0.8795` (`2.410x`) — motivating Path B's wall-clock staleness decay (`stale_gamma ** (gap - 1)`).

---

## 3. Failure C — Passive Price-Cut Blindness

### 3.1 Exact Metrics Across All Price-Cut Regimes
| Regime (Suite, # Streams/Method) | Metric | `PD-Base` | `EWMA-PM` | `BiCaR-Shared` | `BiCaR-Hier-Clip` | `TrueC-PD` |
|---|---|---:|---:|---:|---:|---:|
| **S2A `token_cut_03x_gpt4o`** (`n=15`) | `post_quality` | `0.849204` | `0.857496` (`+0.829 pp`) | `0.852438` (`+0.323 pp`) | `0.853588` (`+0.438 pp`) | `0.866896` (`+1.769 pp`) |
| **S2A `token_multi_provider_revision`** (`n=15`) | `post_quality` | `0.834354` | **`0.831046` (`-0.331 pp`)** | **`0.827279` (`-0.708 pp`)** | **`0.830546` (`-0.381 pp`)** | **`0.844308` (`+0.995 pp`)** |
| **S2B `0.3x_cut_at_T3`** (`n=75`, 5 models) | `post_quality` | `0.808125` | `0.813592` (`+0.547 pp`) | `0.812205` (`+0.408 pp`) | `0.813292` (`+0.517 pp`) | `0.817508` (`+0.938 pp`) |
| **S3B `0.3x_price_cut_at_T3`** (`n=60`, 4 models) | `post_quality` | `0.675287` | `0.676637` (`+0.135 pp`) | `0.676312` (`+0.103 pp`) | `0.677086` (`+0.180 pp`) | `0.680935` (`+0.565 pp`) |

### 3.2 Root-Cause Diagnosis via Pre-Cut vs. Post-Cut Selection Rates (S2A Replay)
1. **Why passive routers gain on `token_cut_03x_gpt4o`:** Pre-cut ($t < 400$), `openai-gpt-4o` already has a `6.03%–6.62%` baseline selection rate (`PD-Base 6.033%`, `EWMA-PM 6.217%`), so passive traffic naturally samples the cut (`19.075%` `EWMA-PM` post-cut vs `22.142%` `TrueC-PD`).
2. **Why ALL passive routers lose on `token_multi_provider_revision`:** `aws-claude-3-5-sonnet-v1` (cut `0.40x`) has only **`0.300%–0.433%`** pre-cut selection (~1.5 calls per 400 queries). Post-cut ($t \ge 400$), concurrent hikes (`3.0x` `gpt-4o-mini`, `2.0x` `o3-mini`) tighten $\lambda_t$ and suppress `claude-3-5-sonnet` to **`0.083%–0.267%`** (<1 call per 800 queries), whereas oracle `TrueC-PD` jumps to **`4.792%`**. Passive routers rapidly flee `gpt-4o-mini` into weaker open-weight arms (`granite-3-8b`, `llama-3-1-8b`, `llama-3-1-70b`) while missing the discounted frontier model, losing `-0.331` to `-0.708 pp` vs `PD-Base`.

---

## 4. Failure D — Strong Predictor Attenuation (`HistGBR` vs. `Ridge`)

| Benchmark & Backbone | Mean Total Residual Var | Shared Query (`%Q`) | Per-Model (`%M`) | Interaction (`%E`) | `%M / %Q` |
|---|---:|---:|---:|---:|---:|
| **RouterBench (`Ridge`)** | `0.3905` | `79.40%` | `2.08%` | `18.52%` | `0.026` |
| **RouterBench (`HistGBR`)** | `0.1709` (`-56.2%`) | `57.95%` | `4.34%` | `37.71%` | `0.075` |
| **SPROUT (`Ridge`)** | `0.4194` | `47.20%` | `6.81%` | `45.99%` | `0.144` |
| **SPROUT (`HistGBR`)** | `0.3528` (`-15.9%`) | `41.71%` | `4.90%` | `53.39%` | `0.118` |
| **FusionBench (`Ridge`)** | `0.1877` | `39.59%` | `4.62%` | `55.79%` | `0.117` |
| **FusionBench (`HistGBR`)** | `0.1770` (`-5.7%`) | `33.31%` | `4.33%` | `62.36%` | `0.130` |

Under `HistGBR`, non-linear trees absorb shared prompt-length curvature, shrinking `BiCaR-Shared` on `S3A mixed` from `+0.2992 pp` -> `-0.0275 pp` and collapsing oracle `TrueC-PD` headroom on `S3A` from `+0.6646` (`mixed`) / `+0.7081` (`pooled`) down to `+0.1954` / `+0.1171 pp`.

---

## 5. Failure E — Budget Tail Overruns (Soft Ex-Ante Reserve Guard)

In `bicar.py:168-171,188-193`, `baselines.py:190-193,227-232`, and `policies.py:341-345,375-380`, `enforce_hard_cap=True` checks `rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback` and masks `c_eff <= max_aff * 1.15` ex-ante before observing `c_t`. Because realized bills are revealed post-call, heavy-tailed outliers breach cumulative $B$:
- **S2A (`N=90`):** `BiCaR-Hier-Clip` `max B/b = 1.0842` (`4.44% > 1.05`), `EWMA-PM = 1.0821` (`2.22% > 1.05`), `TrueC-PD = 1.0024`.
- **S2B (`N=225`):** `BiCaR-Hier-Clip` `max B/b = 1.1056` (`1.33% > 1.05`, `0.44% > 1.10`), `EWMA-PM = 1.0714`.
- **S4A AutoBench (`N=320`):** `BiCaR-Hier-Clip` `max B/b = 1.6860` (`4.69% > 1.10`), `EWMA-PM = 1.6229`, `BiCaR-Shared = 1.6202`, `PD-Base = 1.5313`, `TrueC-PD = 1.0233` (`0% > 1.05`).
- **S5 Pareto (`N=140`):** `EWMA-PM` `max B/b = 1.1265` (`2.14% > 1.05`, `0.71% > 1.10`).
