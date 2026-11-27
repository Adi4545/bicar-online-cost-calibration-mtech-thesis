# Controller Origin, Horizon-Aware Pacing & DEV Tuning Report (`omega_inf_v4`)

**Role:** `@ctrl-scientist` — Controller Intelligence & 2x3 Factorial Scientist (Div C/F Roles 09–14, 27–30, 33)  
**Source Module:** [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py)  
**Experiment Script:** [exp_controller_and_factorial.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/exp_controller_and_factorial.py)  
**DEV Dataset:** [controller_horizon_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/controller_horizon_dev.csv) (`11,808` rows, `1.82 MB`, strictly `split_seed=101`)

---

## 1. Exact Provenance of `eta = 0.02` (Section 11 Forensic Trace)

Direct inspection of `src/`, `experiments/`, `omega_inf_v2/`, and `omega_inf_v3/` establishes that the legacy default `eta = 0.02` was **not** theoretically derived—it was a pilot-stage heuristic frozen prematurely before its own ablation log was acted upon:

1. **Stage F Pilot (`eta = 0.25`):** [policies.py:287](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py#L287) defined `run_online_policy(..., policy_type="pd_base", eta=0.25, ...)`, and [run_stage_f_pilot.py:125-128](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/experiments/scripts/run_stage_f_pilot.py#L125-L128) ran `eta = 0.25` (causing violent bang-bang dual oscillation).
2. **BiCaR Dev Pilot (`eta: 0.25 -> 0.02`):** [pilot_bicar_dev.py:60,229-232](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/experiments/scripts/pilot_bicar_dev.py#L60) stepped `pd_base` and `pathwise` down to `eta = 0.02` (and `ema` to `0.05` at L151).
3. **Frozen Config & Core Modules:** [frozen_config.yaml:36-38](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/experiments/configurations/frozen_config.yaml#L36-L38) locked `pd_base: {eta: 0.02}`, `ema: {eta: 0.05, ema_beta: 0.10}`, `pathwise: {eta: 0.02}`, and both [bicar.py:74](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L74) and [baselines.py:69](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/baselines.py#L69) hardcoded `eta: float = 0.02`.
4. **Ignored Early Warning in Suite B2 (`ablations_robustness.log`):** [run_ablations_robustness.py:336-341](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/experiments/scripts/run_ablations_robustness.py#L336-L341) swept `eta in [0.005, 0.02, 0.08, 0.25]` and [ablations_robustness.log:32-44](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/experiments/logs/ablations_robustness.log#L32-L44) already recorded `eta = 0.005` beating `eta = 0.02` on both `RAGBench` (`PD 0.8749 vs 0.8716`, `lam_sd 30.4 vs 100.8`) and `MMLU-Pro` (`PD 0.8390 vs 0.8308`, `lam_sd 26.3 vs 103.2`), yet `eta = 0.02` remained frozen through `omega_inf_v2` ([router_v2.py:37](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v2/src/router_v2.py#L37)) and `omega_inf_v3` ([router_v3.py:30](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L30)) until `D4` isolated controller gain over-oscillation.

---

## 2. Implemented Controller Families (`horizon_pacing.py`)

All controllers preserve the exact dimensionless normalized subgradient scaling `(eta_t / scale_b) * ((c_t - target_b) / scale_b)` with `scale_b = max(target_b, 1e-6)` and `lam_max = 100.0 / scale_b`:

- **`pd_base`**: Constant `eta = 0.02`. Bit-identical (`max |dQ| <= 1e-12, max |dC| <= 1e-12`) to `router_v3.py`.
- **`pd_damped`**: Constant `eta = 0.005` (`v3` D4 default).
- **`pd_fixed_tuned`**: Constant `eta = eta*` tuned strictly on DEV (`split_seed=101`).
- **`horizon_sqrt`** *(known horizon)*: `eta(T) = c / sqrt(max(T, 1))`, motivated by $O(1/\sqrt{T})$ primal-dual regret pacing (Agrawal & Devanur, 2014; Balseiro et al., 2023).
- **`anytime_decay`** *(unknown horizon)*: `eta_t = c / sqrt(t + t0)` (`t = 0, ..., T-1`, `t0 >= 1`), requiring zero knowledge of $T$.
- **`pathwise`**: Existing remaining-budget ratio pacer (`lam_eff = clip(lam * (target_b / b_rem)**1.5, 0, lam_max)`, `eta = 0.02`).
- **`TrainP99`** & **`TariffInformed`**: Strictly `id_train`-fit global P99 cost-ratio guard (`StaticMultRiskGuard`), plus ex-ante A1 known-tariff schedule multipliers `build_ex_ante_tariff_multiplier` (using announced `(p_in_t, p_out_t)` and train-fit `(in_tok_hat, out_tok_hat)` — zero realized token or `C_true` leakage).

---

## 3. Strict DEV-Only Tuning Results (`split_seed=101`, `11,808` rows)

**DEV Scope:** `SPROUT` (`RAGBench` LODO), `RouterBench` (`MBPP` LODO), `Frontier_Dev25` (`HLE` LODO + `Dev25` ID) across $T \in \{300, 600, 1000, 3000\}$, `5` budgets `{0.05, 0.10, 0.20, 0.35, 0.50}`, `4` regimes (`ID`, `LODO`, `Price_5x`, `Price_Cut025`), `2` backbones (`ridge_dense`, `hgb`), `2` seeds; plus `AutoBench_Dev25` across $T \in \{300, 600\}$, `4` tight budgets `{0.03, 0.06, 0.10, 0.20}`, `3` regimes, and `{NoGuard, TrainP99}`.

### 3.1 Master DEV Table (`SPROUT + RouterBench + Frontier_Dev25`, `EWMA-PM`, `NoGuard`)

| Config | `mean_q` | `mean_br` | `max_br` | `std(lam)` | `rec_steps` | `fb_rate` | Pareto vs `pd_base` (`pp`) | Pareto vs `pd_damped` (`pp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EWMA-PM\|pd_fixed(0.002)`** | **0.7575** | 0.9881 | 1.0888 | **21.13** | 175.1 | 0.0122 | **+0.6037** | **+0.1068** |
| **`EWMA-PM\|horizon_sqrt(c=0.08)`** | 0.7574 | 0.9875 | 1.0892 | 26.38 | 176.6 | 0.0087 | **+0.5750** | **+0.0811** |
| `EWMA-PM\|pd_fixed(0.0035)` | 0.7571 | 0.9860 | **1.0847** | 29.57 | 172.6 | 0.0084 | +0.5450 | +0.0512 |
| `EWMA-PM\|horizon_sqrt(c=0.12)` | 0.7567 | 0.9850 | 1.1306 | 34.44 | 176.7 | 0.0074 | +0.5177 | +0.0255 |
| `EWMA-PM\|pd_damped(0.005)` | 0.7565 | 0.9837 | 1.0971 | 36.95 | 173.6 | 0.0070 | +0.4916 | 0.0000 |
| `EWMA-PM\|horizon_sqrt(c=0.16)` | 0.7557 | 0.9830 | 1.1275 | 43.03 | 167.3 | 0.0067 | +0.4300 | -0.0648 |
| **`EWMA-PM\|anytime(c=0.12,t0=50)`** | 0.7556 | 0.9747 | 1.1677 | 56.33 | 171.7 | 0.0028 | +0.4289 | -0.0619 |
| `EWMA-PM\|anytime(c=0.16,t0=100)` | 0.7550 | 0.9747 | 1.1071 | 62.44 | 174.2 | 0.0024 | +0.3698 | -0.1197 |
| `EWMA-PM\|pd_fixed(0.0075)` | 0.7550 | 0.9797 | 1.1373 | 51.06 | 164.7 | 0.0067 | +0.3658 | -0.1237 |
| `EWMA-PM\|horizon_sqrt(c=0.25)` | 0.7549 | 0.9781 | 1.2759 | 59.37 | 167.4 | 0.0046 | +0.3639 | -0.1271 |
| `EWMA-PM\|anytime(c=0.25,t0=200)` | 0.7542 | 0.9737 | 1.2163 | 72.71 | 163.0 | 0.0033 | +0.3008 | -0.1903 |
| `EWMA-PM\|anytime(c=0.25,t0=100)` | 0.7540 | 0.9683 | 1.1188 | 85.20 | 170.1 | 0.0021 | +0.2915 | -0.1993 |
| `EWMA-PM\|pd_fixed(0.01)` | 0.7541 | 0.9765 | 1.2023 | 64.31 | 151.2 | 0.0046 | +0.2816 | -0.2087 |
| `EWMA-PM\|horizon_sqrt(c=0.35)` | 0.7534 | 0.9728 | 1.1436 | 82.77 | 163.6 | 0.0048 | +0.2338 | -0.2564 |
| `EWMA-PM\|anytime(c=0.35,t0=100)` | 0.7516 | 0.9636 | 1.1556 | 124.20 | 170.4 | 0.0029 | +0.1038 | -0.3877 |
| `EWMA-PM\|horizon_sqrt(c=0.5)` | 0.7509 | 0.9678 | 1.2641 | 122.93 | 151.1 | 0.0048 | +0.0349 | -0.4547 |
| `EWMA-PM\|pd_base(0.02)` *(ref)* | 0.7505 | 0.9646 | 1.1436 | 127.30 | 144.5 | 0.0047 | 0.0000 | -0.4916 |
| `EWMA-PM\|pathwise(0.02)` | 0.7500 | 0.9872 | 1.1212 | 137.94 | **134.1** | 0.0039 | -0.1067 | -0.5856 |
| `PD-Base\|pd_base(0.02)` | 0.7461 | 0.9617 | 1.2784 | 163.25 | 311.4 | 0.0120 | -0.3338 | — |
| `PD-Base\|pd_damped(0.005)` | 0.7514 | 0.9816 | 1.1433 | 63.12 | 301.4 | 0.0215 | +0.1324 | — |
| `PD-Base\|horizon_sqrt(c=0.16)` | 0.7512 | 0.9812 | 1.1532 | 69.15 | 307.7 | 0.0203 | +0.1154 | — |

### 3.2 Horizon ($T$) & Regime Breakdown (`pareto_vs_base_pp`)

| Config | $T=300$ | $T=600$ | $T=1000$ | $T=3000$ | `ID` | `LODO` | `Price_5x` | `Price_Cut025` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EWMA-PM\|pd_fixed(0.002)` | **+0.5579** | **+0.5446** | **+0.6573** | +0.6551 | **+0.6623** | **+0.6176** | +0.4654 | **+0.6697** |
| `EWMA-PM\|horizon_sqrt(c=0.08)` | +0.4704 | +0.5063 | +0.6468 | **+0.6764** | +0.5583 | +0.5868 | **+0.5204** | +0.6345 |
| `EWMA-PM\|pd_fixed(0.0035)` | +0.4584 | +0.5193 | +0.5838 | +0.6184 | +0.5138 | +0.5817 | +0.4807 | +0.6038 |
| `EWMA-PM\|horizon_sqrt(c=0.12)` | +0.3493 | +0.4809 | +0.5756 | +0.6648 | +0.4858 | +0.5898 | +0.4786 | +0.5163 |
| `EWMA-PM\|pd_damped(0.005)` | +0.4641 | +0.4609 | +0.4916 | +0.5498 | +0.4369 | +0.5703 | +0.4324 | +0.5267 |
| `EWMA-PM\|anytime(c=0.12,t0=50)` | +0.1791 | +0.3938 | +0.5380 | +0.6049 | +0.3749 | +0.5351 | +0.3950 | +0.4107 |
| `EWMA-PM\|pathwise(0.02)` | -0.1763 | -0.0719 | -0.1077 | -0.0708 | -0.1129 | -0.0659 | -0.1309 | -0.1170 |

### 3.3 Tight-Budget DEV Safety (`AutoBench_Dev25`, $T \in \{300, 600\}$)

| Guard | Config | `mean_q` | `mean_br` | `max_br` | `%>1.05` | `std(lam)` |
|---|---|---:|---:|---:|---:|---:|
| `NoGuard` | `EWMA-PM\|pd_base(0.02)` | 0.9286 | 0.8268 | 1.0419 | 0.00% | 42.39 |
| `NoGuard` | `EWMA-PM\|pd_damped(0.005)` | 0.9313 | 0.8677 | 1.0883 | 3.13% | 9.60 |
| `NoGuard` | `EWMA-PM\|horizon_sqrt(c=0.08)` | 0.9313 | 0.8766 | 1.0902 | 3.13% | 7.64 |
| `NoGuard` | `EWMA-PM\|pd_fixed(0.002)` | **0.9320** | 0.8944 | 1.0443 | 0.00% | **3.09** |
| `TrainP99` | `EWMA-PM\|pd_base(0.02)` | 0.9290 | 0.8209 | **0.9869** | 0.00% | 36.82 |
| `TrainP99` | `EWMA-PM\|pd_damped(0.005)` | 0.9314 | 0.8618 | 1.0357 | 0.00% | 9.39 |
| `TrainP99` | `EWMA-PM\|horizon_sqrt(c=0.08)` | 0.9314 | 0.8698 | 1.0355 | 0.00% | 7.47 |
| `TrainP99` | `EWMA-PM\|pd_fixed(0.002)` | **0.9320** | 0.8890 | 1.0367 | 0.00% | **3.07** |

---

## 4. Honest DEV Findings & Frozen Constants

1. **Speed-vs-Safety Tradeoff & Fixed vs Horizon-Scaled Comparison:**
   - Larger $\eta$ speeds post-shock recovery (`rec_steps`: `134.1` for `pathwise`, `144.5` for `pd_base(0.02)`, `167.3–176.6` for `horizon_sqrt`, `175.1` for `pd_fixed(0.002)`), yet induces `4x–6x` higher shadow-price oscillation (`std(lam) = 127.3` vs `21.1–26.4`) that destroys Pareto efficiency across both stationary and shifted streams.
   - **Critical Honest Observation (`pd_fixed(0.002)` vs `horizon_sqrt(c=0.08)`):** On DEV, `pd_fixed(0.002)` (`+0.6037 pp`) actually **outperformed** `horizon_sqrt(c=0.08)` (`+0.5750 pp`) overall and at $T \in \{300, 600, 1000\}$ (`+0.5579/+0.5446/+0.6573` vs `+0.4704/+0.5063/+0.6468`), `ID` (`+0.6623` vs `+0.5583`), `LODO` (`+0.6176` vs `+0.5868`), and `Price_Cut025` (`+0.6697` vs `+0.6345`). Meanwhile, `horizon_sqrt(c=0.08)` beat `pd_fixed(0.002)` specifically on `Price_5x` (`+0.5204` vs `+0.4654 pp`) and long horizon $T=3000$ (`+0.6764` vs `+0.6551 pp`, where $\eta(3000) = 0.00146 < 0.002$), with a lower forced-fallback rate (`0.0087` vs `0.0122`).
   - **Why `anytime_decay(c=0.12, t0=50)` lost at $T=300$ (`+0.1791 pp`):** At $t=0$, $\eta_0 = 0.12 / \sqrt{50} = 0.0170$ starts close to `pd_base(0.02)`, injecting early oscillation that dominates short $T=300$ streams before decaying to $+0.6049\text{ pp}$ at $T=3000$.
   - **Tight-Budget `TrainP99` Safety:** On `AutoBench_Dev25` ($T=300$), unguarded `pd_damped(0.005)` and `horizon_sqrt(c=0.08)` had `max_br = 1.0883–1.0902` (`6.25% > 1.05`), which `TrainP99` eliminated completely (`0.00% > 1.05`, `max_br = 1.0355–1.0357`).

2. **Constants Frozen Strictly From DEV Before Sealed Evaluation:**
   - `FROZEN_HORIZON_SQRT_C = 0.08` ($\eta(T) = 0.08 / \sqrt{T}$: `0.00462` at $T=300$, `0.00327` at $T=600$, `0.00253` at $T=1000$, `0.00146` at $T=3000$)
   - `FROZEN_PD_FIXED_ETA = 0.002`
   - `FROZEN_ANYTIME_C = 0.12`, `FROZEN_ANYTIME_T0 = 50.0`

*(See [factorial_2x3_and_trainp99_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/factorial_2x3_and_trainp99_report.md) for the frozen sealed 3x3 factorial, head-to-head `horizon_sqrt` vs `pd_fixed(0.002)`, `WinoGrande T=600`, `A1 TariffInformed`, and `TrainP99` evaluation.)*
