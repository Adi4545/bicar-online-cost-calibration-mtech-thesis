# Level-3 Viva Defense & Hand-Calculable Worked Examples (`PROJECT OMEGA INFINITY`)

**Verified Reference Basis:**
- [`mathematical_derivations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md)
- [`counterexamples.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md)
- [`router_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py)
- [`experiment_report_omega_infinity.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md), [`e04_fresh_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), [`e04b_e05b_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json), [`e05_mechanism_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json)
- [`verified_primary_references.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/verified_primary_references.md)

> **CRITICAL COUNTERFACTUAL DISCLOSURE:**  
> All price-shift and cost-perturbation scenarios (`ID_TariffShift`, `LODO_TariffShift`, `uniform_kappa`, `hetero_arm_sigma`, `iid_noise_sigma`, `active_hike_5x`, `unselected_cut_015x`) are **counterfactual price-revision simulations** applied to fixed authentic benchmark prompts, quality outcomes, and token counts ([`experiment_report_omega_infinity.md#L7-L8`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md#L7-L8)).

---

## Part 1: Worked Numerical Example 1 — Uniform $\kappa$ Scaling Invariance Trace (`Obs 1`, `Eqs. (1)–(4)`, `E05`)

### Purpose
Demonstrates by exact hand arithmetic:
1. Closed-loop $\kappa$-invariance of **Eqs. (1)–(4)** when perceived costs $\tilde{c}_{t,m}$, realized costs $c_{t,m}$, target budget $b$, and initial dual $\lambda_0$ all scale uniformly as $(c_t, \tilde{c}_t, b, \lambda_0) \mapsto (\kappa c_t, \kappa\tilde{c}_t, \kappa b, \lambda_0/\kappa)$ (corresponding to `TariffInformed` / `TrueC [ORACLE]`).
2. Why `None_Tuned` (unscaled $\hat{c}_{t,m}$) **breaks** $\kappa$-invariance and triggers a budget overrun when `b_target` scales with $\kappa$ as implemented in [`run_e05_absorption_mechanism.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e05_absorption_mechanism.py#L117-L153).

### Setup ($T = 3$, $M = 2$)
- Parameters matching [`router_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py): $\eta = 0.05$, $\lambda_0 = 0.0$, $g_0 = g_1 = 1$, `guard_slack = 0.0`, `use_reserve_guard = True`, `calibrator_mode = "identity"`.
- Constant stream across $t \in \{0, 1, 2\}$: $\hat{q}_t = [0.76, 0.80]$, base costs $\hat{c}_t = c_t = [0.50, 1.50]$, base target $b = 1.00$ ($B_{\text{total}} = bT = 3.00$, $\lambda_{\max} = 100/b = 100$).

### Trace A: Base Scale ($\kappa = 1.0$, $b = 1.00$, $\eta / b^2 = 0.05$)
- **$t = 0$:** $\lambda_0 = 0$, $R_0 = 3.00$, $u_0 = \min_m \hat{c}_{0,m} = 0.50$, $\text{aff}_0 = 3.00 - 2(0.50) = 2.00$. Both arms eligible ($0.50 \le 2.00$, $1.50 \le 2.00$). Scores: $s_{0} = [0.76, 0.80] \implies \mathbf{m_0 = 1}$, $c_0 = 1.50$.
  - Post-step: $R_1 = 3.00 - 1.50 = 1.50$, `seen_min_realized` $= 1.50$, $u_1 = \min(0.50, 1.50) = 0.50$, $\lambda_1 = \mathrm{clip}(0 + 0.05(1.50 - 1.00), 0, 100) = \mathbf{0.025}$.
- **$t = 1$:** $\lambda_1 = 0.025$, $\text{aff}_1 = 1.50 - 1(0.50) = 1.00$. Guard mask: $0.50 \le 1.00$ (Arm 0 eligible), $1.50 > 1.00$ (Arm 1 ineligible), so $E_1 = \{0\}$. Score: $s_{1,0} = 0.76 - 0.025(0.50) = 0.7475 \implies \mathbf{m_1 = 0}$, $c_1 = 0.50$.
  - Post-step: $R_2 = 1.50 - 0.50 = 1.00$, $u_2 = \min(0.50, 0.50) = 0.50$, $\lambda_2 = \mathrm{clip}(0.025 + 0.05(0.50 - 1.00), 0, 100) = \mathbf{0.000}$.
- **$t = 2$:** $\lambda_2 = 0.000$, $\text{aff}_2 = 1.00 - 0 = 1.00$. $E_2 = \{0\}$. Score: $s_{2,0} = 0.76 \implies \mathbf{m_2 = 0}$, $c_2 = 0.50$.
- **Summary ($\kappa = 1.0$):** Picks $[1, 0, 0]$, Total Cost $= 2.50 / 3.00$, **`budget_ratio = 0.833333`**, **`mean_quality = 0.773333`**, `fallback_rate = 0.0`, `std_lambda = 0.011785`.

### Trace B: Scaled $\kappa = 2.0$ with `TariffInformed` ($\tilde{c}'_t = c'_t = [1.00, 3.00]$, $b' = 2.00$, $B'_{\text{total}} = 6.00$, $\eta / (b')^2 = 0.05/4 = 0.0125$)
- **$t = 0$:** $\lambda'_0 = 0/2 = 0$, $R'_0 = 6.00$, $u'_0 = 1.00$, $\text{aff}'_0 = 6.00 - 2(1.00) = 4.00 = 2\,\text{aff}_0$. $E'_0 = \{0, 1\}$, $s'_0 = [0.76, 0.80] \implies \mathbf{m'_0 = 1}$, $c'_0 = 3.00$.
  - Post-step: $\lambda'_1 = 0 + 0.0125(3.00 - 2.00) = \mathbf{0.0125} = \lambda_1 / 2$.
- **$t = 1$:** $\text{aff}'_1 = 3.00 - 1(1.00) = 2.00 = 2\,\text{aff}_1$. $E'_1 = \{0\}$ ($3.00 > 2.00$). $s'_{1,0} = 0.76 - 0.0125(1.00) = \mathbf{0.7475}$ (identical to Trace A!). $\mathbf{m'_1 = 0}$, $c'_1 = 1.00$.
  - Post-step: $\lambda'_2 = 0.0125 + 0.0125(1.00 - 2.00) = \mathbf{0.000} = \lambda_2 / 2$.
- **$t = 2$:** $\text{aff}'_2 = 2.00$, $E'_2 = \{0\} \implies \mathbf{m'_2 = 0}$, $c'_2 = 1.00$.
- **Summary ($\kappa = 2.0$, `TariffInformed`):** Picks $[1, 0, 0]$, Total Cost $= 5.00 / 6.00$, **`budget_ratio = 0.833333`** (EXACT invariance!), **`mean_quality = 0.773333`** (EXACT invariance!), `std_lambda = 0.005893` (exactly $\frac{1}{2}$ of Trace A).

### Trace C: Scaled $\kappa = 2.0$ with `None_Tuned` (Unscaled $\hat{c}_t = [0.50, 1.50]$, True $c'_t = [1.00, 3.00]$, $b' = 2.00$)
- **$t = 0$:** $\lambda'_0 = 0$, $R'_0 = 6.00$, $u'_0 = 0.50$ (**unscaled!**), $\text{aff}'_0 = 6.00 - 2(0.50) = 5.00$. $\mathbf{m_0 = 1}$, $c'_0 = 3.00$, $\lambda'_1 = 0.0125$.
- **$t = 1$:** $R'_1 = 3.00$, $u'_1 = \min(0.50, 3.00) = 0.50$, $\text{aff}'_1 = 3.00 - 0.50 = 2.50$. Because $\hat{c}_{1,1} = 1.50 \le 2.50$, **Arm 1 remains eligible**! Scores: $s_{1,0} = 0.76 - 0.0125(0.50) = 0.75375$, $s_{1,1} = 0.80 - 0.0125(1.50) = 0.78125 \implies \mathbf{m_1 = 1}$, $c'_1 = 3.00$.
  - Post-step: $R'_2 = 0.00$, $\lambda'_2 = 0.0125 + 0.0125(3.00 - 2.00) = 0.025$.
- **$t = 2$:** $R'_2 = 0.00, \text{aff}'_2 = 0.00$. Neither arm fits ($0.50 > 0$), forcing **fallback** ($E_2 = \varnothing \implies \mathbf{m_2 = 0}$, $c'_2 = 1.00$).
- **Summary (`None_Tuned`):** Picks $[1, 1, 0]$, Total Cost $= 7.00 / 6.00$, **`budget_ratio = 1.166667`** (**`>1.05x` budget overrun!**), `fallback_rate = 0.333333`, `mean_quality = 0.786667` (non-invariant!).

---

## Part 2: Worked Numerical Example 2 — Asymmetric Shock (`EWMA-PM` vs. `None` vs. `TariffInformed`)

### Case 2A: Active-Arm $5\times$ Hike (`MECH-02`, `Eq. (3)`, `Eq. (5)` Frozen-State Switch)
- **Setup ($T=3, M=2$):** $\eta = 0.05$, $\lambda_0 = 0.05$, $b = 2.50$ ($B_{\text{total}} = 7.50$, $\eta / b^2 = 0.05 / 6.25 = 0.008$ exact).
- Qualities: $\hat{q}_0 = \hat{q}_1 = [0.70, 0.73]$ (small gap $0.03$), $\hat{q}_2 = [0.20, 0.90]$ (high-stakes query!).
- Costs: Stale $\hat{c}_t = [0.20, 0.60]$; realized $5\times$ hike on Arm 1: $c_t = [0.20, 3.00]$. `EWMA-PM` uses $\gamma = 0.95, \text{reg} = 2.0, L = 3.0$.

1. **Uncalibrated `None`:**
   - $t=0$: $\text{aff}_0 = 7.50 - 2(0.20) = 7.10$. $s_0 = [0.70 - 0.05(0.20),\, 0.73 - 0.05(0.60)] = [0.6900, 0.7000] \implies \mathbf{m_0 = 1}$, $c_0 = 3.00$, $\lambda_1 = 0.05 + 0.008(3.00 - 2.50) = 0.054$.
   - $t=1$: $\text{aff}_1 = 4.50 - 0.20 = 4.30$. $s_1 = [0.70 - 0.054(0.20),\, 0.73 - 0.054(0.60)] = [0.6892, 0.6976] \implies \mathbf{m_1 = 1}$, $c_1 = 3.00$, $\lambda_2 = 0.058$.
   - $t=2$: $\text{aff}_2 = 1.50 \ge 0.60$. $s_2 = [0.20 - 0.058(0.20),\, 0.90 - 0.058(0.60)] = [0.1884, 0.8652] \implies \mathbf{m_2 = 1}$, $c_2 = 3.00$.
   - **Result:** Picks `[1, 1, 1]`, Total Cost $= 9.00/7.50$ (**`BR = 1.2000` — `>1.05x` budget breach!**), `mean_quality = 0.786667`.

2. **Receipt-Only `EWMA-PM`:**
   - **$t = 0$:** $f_0 = [1.0, 1.0] \implies \mathbf{m_0 = 1}$, $c_0 = 3.00$, $\lambda_1 = 0.054$.
     - EWMA update on Arm 1: $r_0 = \ln(3.00 / 0.60) = \ln 5 \approx 1.609438$; $S_{1,1} = 1.609438$, $N_{1,1} = 1.0$.
   - **$t = 1$:** $f_{1,1} = \exp\!\left(\frac{1.609438}{1.0 + 2.0}\right) = \exp(0.536479) \approx 1.709976$, so $\tilde{c}_{1,1} = 0.60 \times 1.709976 = 1.025986$.
     - $R_1 = 4.50$, $\text{aff}_1 = 4.30$ ($E_1^{\text{cal}} = E_1^{\text{raw}} = \{0, 1\}$).
     - Calibrated scores: $s^{\text{cal}}_{1,0} = 0.70 - 0.054(0.20) = \mathbf{0.6892}$, $s^{\text{cal}}_{1,1} = 0.73 - 0.054(1.025986) = \mathbf{0.674597} \implies \mathbf{m_1^{\text{cal}} = 0}$.
     - **Frozen-State `Eq. (5)` Check:** At identical $(\lambda_1 = 0.054, \text{aff}_1 = 4.30)$, raw choice is $m_1^{\text{raw}} = 1$ with $\Delta_{\text{raw}}(1,0) = 0.6976 - 0.6892 = 0.0084$. Residual difference $\delta_{1,1} - \delta_{1,0} = (1.025986 - 0.60) - 0 = 0.425986$, giving $\lambda_1(\delta_{1,1} - \delta_{1,0}) = 0.054 \times 0.425986 = 0.023003 > 0.0084 \implies$ **`score_switch`**!
     - Post-step: $c_1 = 0.20$, $\lambda_2 = 0.054 + 0.008(0.20 - 2.50) = \mathbf{0.0356}$; $r_1 = 0 \implies S_{2,0} = 0, N_{2,0} = 1.0$.
   - **$t = 2$:** $R_2 = 4.30$, $\text{aff}_2 = 4.30$. $s^{\text{cal}}_2 = [0.20 - 0.0356(0.20),\, 0.90 - 0.0356(1.025986)] = [0.192880, 0.863475] \implies \mathbf{m_2 = 1}$, $c_2 = 3.00$.
   - **Result:** Picks `[1, 0, 1]`, Total Cost $= 6.20/7.50$ (**`BR = 0.826667`, zero overrun!**), `mean_quality = 0.776667`, `score_switch_rate = 0.333333`.

3. **Tier-2 `TariffInformed` ($\tilde{c}_t = [0.20, 3.00]$ known ex-ante):**
   - $t=0$: $s_0 = [0.6900,\, 0.73 - 0.05(3.00)] = [0.6900, 0.5800] \implies \mathbf{m_0 = 0}$, $c_0 = 0.20$, $\lambda_1 = 0.0316$.
   - $t=1$: $s_1 = [0.69368, 0.63520] \implies \mathbf{m_1 = 0}$, $c_1 = 0.20$, $\lambda_2 = 0.0132$.
   - $t=2$: $s_2 = [0.19736, 0.86040] \implies \mathbf{m_2 = 1}$, $c_2 = 3.00$.
   - **Result:** Picks `[0, 0, 1]`, Total Cost $= 3.40/7.50$ (**`BR = 0.453333`**), `mean_quality = 0.766667`. *(Pedagogical lesson: `EWMA-PM` scored `+0.01` higher quality than `TariffInformed` only because it spent `6.20` vs `3.40`—illustrating why unmatched `E05` vs matched-spend `E05b` separation is essential!)*

### Case 2B: Unselected-Arm $0.15\times$ Cut (`MECH-04` / `U50` Zero-KL Blindness)
- **Setup ($T=3, M=2$):** $\eta = 0.05, \lambda_0 = 0.08, b = 1.00$ ($B = 3.00, \eta/b^2 = 0.05$). $\hat{q}_t = [0.75, 0.90]$, stale $\hat{c}_t = [0.50, 4.00]$, true discounted $c_t = [0.50, 0.60]$ ($0.15\times$ on Arm 1).
- **`EWMA-PM` (Blind):** At $t=0$, $\text{aff}_0 = 3.00 - 2(0.50) = 2.00 < 4.00 \implies E_0 = \{0\} \implies m_0 = 0$ ($c_0 = 0.50$). Because $N_{1,1} = 0$, $f_{1,1} = 1.0$, $\tilde{c}_{1,1} = 4.00 > \text{aff}_1 = 2.00$, repeating identically at $t=1, 2$: picks `[0, 0, 0]`, `total_cost = 1.50/3.00` (`BR = 0.50`), **`mean_quality = 0.750000`**. Zero receipts from Arm 1 ($D_{\text{KL}} = 0$).
- **`TariffInformed` (Tier 2):** $\tilde{c}_t = [0.50, 0.60]$. At $t=0$, $\text{aff}_0 = 2.00 \ge 0.60$, $s_0 = [0.75 - 0.08(0.50),\, 0.90 - 0.08(0.60)] = [0.710, 0.852] \implies \mathbf{m_0 = 1}$. Repeats `[1, 1, 1]`, `total_cost = 1.80/3.00` (`BR = 0.60`), **`mean_quality = 0.900000`** (**`+15.00 pp`** gain!).

---

## Part 3: Compact Worked Witnesses for `C7B`, `c4`, and `c5`

1. **`C7B` 2-Step Tail Overrun Beyond `TrainP99` ([`counterexamples.md#L103-L106`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L103-L106)):** $T=2, b=1.0$ ($B=2.0$), Arm 0: $c_0 = 0.5, q_0 = 0.2$; Arm 1: $\hat{c}_1 = 0.5, q_1 = 1.0, c_1 = 0.5\xi$ with $\mathbb{P}(\xi=1)=0.995, \mathbb{P}(\xi=10)=0.005$. Exact $\mathrm{TrainP99} = 1.0 \implies c_{\text{guard},1} = 0.5 \le \text{aff}_0 = 1.5$. On the $0.5\%$ event $\xi_0 = 10$ ($c_{0,1} = 5.0$), even $\$0$ abstention at $t=1$ leaves $C_{\text{total}} = 5.0 > 2.0$ (`150%` overrun; `2.75x` with Arm 0 fallback).
2. **`c4` Second-Best Error Cancellation ([`#L52-L57`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L52-L57)):** $q_{\text{true}} = [0.9, 0.6]$, $\hat{q} = [0.5, 0.8]$, $c_{\text{true}} = [0.02, 0.02]$, $\hat{c} = [0.005, 0.045]$, $\lambda = 10.0$. Oracle `TrueC` scores $[0.30, 0.60] \implies$ picks Arm 1 ($q_{\text{true}} = 0.6$); stale $\hat{c}$ scores $[0.45, 0.35] \implies$ picks Arm 0 ($q_{\text{true}} = 0.9$).
3. **`c5` Constant-$\eta$ Limit Cycle ([`#L59-L64`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L59-L64)):** $\lambda_0 = 1.0, \eta = 0.02, b = 1.0$, alternating $c_t \in \{0.5, 1.5\} \implies \lambda_{t+1} = \max(0, \lambda_t + 0.02(c_t - 1.0))$ oscillates in $\{1.0, 0.99\}$ forever ($\mathrm{Var}(\lambda_{\text{last50}}) = 2.5\times 10^{-5} > 0$).

---

## Part 4: Tough M.Tech Viva Defense Q&A Scripts

### Q1: *"Your `P1` rule failed (`REGIME_LIMITED_OR_NULL`) and `C01` failed full confirmation. Does that mean your thesis failed?"*
**Model Answer:** "No—preregistered falsification of an overly optimistic hypothesis is a scientific success, and our thesis pivots cleanly to **`C02_Verified_Null_and_Negative_Result_Compendium`**. On two zero-overlap fresh corpora (`10,048` rows across `15` domains) with clean seeds `[404, 505, 606]`, we showed *why* online receipt calibration (`EWMA-PM`) does not yield reliable LODO gains (`+2.8693 pp` mean, `-0.1443 pp` median, `4/11` wins, Wilcoxon `p = 0.5771`, driven heavily by `kandk = +32.8725 pp` while `xRouteBench = -1.1378 pp`): (1) the scale-normalized dual pacer (`Eq. (2)`) already absorbs common scale/offset shifts (`Obs 1`), (2) perturbations inside the Zero-Switch Polytope $\mathcal{P}^\circ$ produce exact zero quality change (`E06`: `76` runs, `max_abs_dq = 0.0`), and (3) weak unseen-domain $\hat{q}$ + irreducible output-token variance (`TrueC` vs `TariffInformed`: `+3.1931 pp`, `p = 0.0210`) dominate passive cost estimation."

### Q2: *"Wait—in `E05`, `StaticLambda_Safe` got `mean_br = 0.9449` across $\kappa \in \{0.5, 2.0, 4.0\}$. Doesn't that mean a fixed $\lambda$ handles inflation without an online pacer?"*
**Model Answer:** "That is a crucial experimental caveat we explicitly uncovered and disclosed ([`experiment_report_omega_infinity.md#L133`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md#L133)). In `run_e05_absorption_mechanism.py`, `b_target` scales proportionally with $\kappa$, so `StaticLambda_Safe`'s `budget_ratio = c_sl / b_target` cancels $\kappa$ algebraically! Under a fixed nominal dollar cap ($b$ constant while prices double), a static $\lambda$ fails to adjust spending upward or downward, whereas Eq. (2)'s online dual pacer converges to $\tilde{\lambda}^* = \kappa\lambda^*$ (up to $O(\eta)$ jitter)."

### Q3: *"Why not just use `Isotonic` or `Platt` calibration on $\hat{q}$ to fix quality errors, or `TrainP99` multipliers to guarantee `< 1.05x` budget safety?"*
**Model Answer:** "Both seemingly intuitive fixes are empirically and theoretically falsified in our work:
1. **Post-hoc `Q` calibration (`F-P0-07`, `MECH-05`):** Linear KKT routing $\arg\max_m (\hat{q}_m - \lambda \tilde{c}_m)$ requires **cardinal** cross-model differences. Nonlinear warping (`c2`) and isotonic step plateaus (`c2b`) destroy cardinal margins even at zero calibration error ($\text{REL}_m = 0$). In `X4`, `Isotonic` loses `-1.4271 pp` frozen (`-0.8621 pp` retuned) and `Platt` loses `-0.6636 pp` (`-0.5066 pp` retuned).
2. **`TrainP99` guard (`Prop. 5`, `X5`):** Empirical historical quantiles cannot bound heavy-tail or post-call token realizations (`C7A`, `C7B`). In `X5`, `RepairedGuard_TrainP99` matched `Guard_RunningCheapest`'s `11.11%` breach rate (`>1.05x`) while worsening `max_trace_br` from `1.0561` to `1.1698` and lowering quality by `-0.1638 pp`. Guaranteed compliance requires deterministic ex-ante caps (tariff $\times$ `max_tokens`) plus $\$0$ abstention."

### Q4: *"Are your tariff-shift and perturbation results real API price changes, and how do your citations stay clean?"*
**Model Answer:** "All shifted/perturbed runs (`ID_TariffShift`, `LODO_TariffShift`, `E05`, `E05b`) are **explicitly counterfactual price-revision simulations** applied to fixed authentic benchmark prompts, quality outcomes, and token counts—we explicitly flag that the raw summary JSONs omitted a `"counterfactual"` metadata key and we corrected that disclosure in [`experiment_report_omega_infinity.md#L7-L8`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md#L7-L8). On citations ([`verified_primary_references.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/verified_primary_references.md)): we exclude the withdrawn duplicate `arXiv:2604.09613` in favor of canonical `arXiv:2604.08075` (*Dual-Pool Token-Budget Routing*, Liu et al. 2026), cite Balseiro, Lu & Mirrokni (2023 *Operations Research*, `arXiv:2011.10124`, `DOI:10.1287/opre.2021.2242`) cleanly, and credit autobidding budget-only invariance to Lucier et al. (COLT 2024, `arXiv:2301.13306`) rather than Ou et al. (2023 survey)."
