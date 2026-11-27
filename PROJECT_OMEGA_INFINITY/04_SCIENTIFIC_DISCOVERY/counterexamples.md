# Verified Mathematical Counterexample Catalogue

**Authority:** `PROJECT OMEGA INFINITY` — Agent `A030` (synthesizing `A025`–`A028`, [`math_counterexamples_verified.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json), [`verify_math_counterexamples.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py), and [`test_repairs_omega_inf.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests/test_repairs_omega_inf.py)).

---

## Summary Index

| ID | Legacy Claim / Assumption Refuted | Verification Source | Status |
|---|---|---|---|
| **`c1`** | Heterogeneous cost ratios $\rho_m(x)$ automatically force $>0$ scalar-$\lambda$ regret | `math_counterexamples_verified.json:2-59` | **VERIFIED** (`quality = 0.4 == opt`) |
| **`c2`** | Ordinal rank-preserving quality transforms preserve $\arg\max_m(q_m - \lambda c_m)$ | `math_counterexamples_verified.json:60-85` | **VERIFIED** (`0 -> 1` flip under $q^2$) |
| **`c2b`** | Exact within-model calibration ($\text{REL}_m = 0$, Isotonic PAVA) prevents routing flips | `A025` exact 2-state witness | **VERIFIED** (`regret = 0.16`) |
| **`c3`** | Sensitivity to uniform cost scaling or shared per-query additive offsets | `math_counterexamples_verified.json:86-90` | **VERIFIED** (`200/200` exact match; `CE-LP1` caveat at $10^{-12}$) |
| **`c4`** | Oracle $C_{\text{true}}$ strictly dominates imperfect $\hat{C}$ when $\hat{q} \neq q$ | `math_counterexamples_verified.json:91-97` | **VERIFIED** (`0.6` vs `0.9`) |
| **`c5`** | Constant-$\eta$ PD converges pointwise with $\mathrm{Var}(\lambda_{\text{tail}}) = 0$ | `math_counterexamples_verified.json:98-101` | **VERIFIED** (`var_lam_last50 = 2.5e-5`) |
| **`c6`** | `BiCaR-Hier` $(\mu, \{\mu_m\})$ identifiability from receipts (+ JSON note correction) | `math_counterexamples_verified.json:102-105` | **VERIFIED** (`diff = 0.0`; JSON `note` **CONTRADICTED**) |
| **`LP1–4` / `CE-LP1`** | Index-0 tie-breaking, missing min-cost infeasibility, and $10^{-12}$ tolerance | `test_repairs_omega_inf.py:25-73` | **VERIFIED** (`lp_oracle_repaired.py`) |
| **`SL1–2` / `CE-SL1`** | Realized spend is monotone in $\lambda$; uniform subsampling preserves feasibility | `test_repairs_omega_inf.py:76-90` | **VERIFIED** (`10 -> 1 -> 9` non-monotone) |
| **`C7A–B` / `CE-RG1`** | `TrainP99` / `running_cheapest` reserve guard prevents budget overrun | `A027` exact Pareto / 2-step & `router_repaired.py` | **VERIFIED** (`109.5%` / `150%` overrun) |

---

## 1. Core Verified JSON Catalogue (`c1`–`c6`)

### `c1` — Heterogeneous Cost Ratios with Zero Scalar-Pacing Regret
- **JSON Reference:** [`math_counterexamples_verified.json#L2-L59`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L2-L59); construction in [`verify_math_counterexamples.py#L19-L37`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py#L19-L37).
- **Instance ($T=2$, budget $B=8$, $b=4$):**
  - Prompt A ($p=0.5$): $q_A = [0.0, 0.8]$, $\hat{c}_A = [1.0, 2.0]$, $c^{\text{true}}_A = [2.0, 3.0]$ ($\rho_A = [2.0, 1.5]$).
  - Prompt B ($p=0.5$): $q_B = [0.0, 0.2]$, $\hat{c}_B = [1.0, 2.0]$, $c^{\text{true}}_B = [5.0, 6.0]$ ($\rho_B = [5.0, 3.0]$).
- **Exhaustive Allocation Table & Verification:**
  - `[0, 0]`: `total_cost = 7.0`, `mean_quality = 0.0`, `feasible_B8 = true`.
  - `[0, 1]`: `total_cost = 8.0`, `mean_quality = 0.1`, `feasible_B8 = true`.
  - **`[1, 0]`**: `total_cost = 8.0`, `mean_quality = 0.4`, `feasible_B8 = true` (**`opt_feasible_B8`**).
  - `[1, 1]`: `total_cost = 9.0`, `mean_quality = 0.5`, `feasible_B8 = false`.
  - **Scalar $\lambda = 0.5$ on uncalibrated $\hat{c}$ (`scalar_lam_05`):** Marginal perceived ratios are $\Delta q_A/\Delta \hat{c}_A = 0.8 > 0.5 > 0.2 = \Delta q_B/\Delta \hat{c}_B$, giving `picks = [1, 0]`, `cost = 8.0`, `quality = 0.4` (`verified = true`).
- **Implication:** Refutes legacy Theorem 1's claim that heterogeneous $\rho_m(x)$ suffices for positive regret; the Scoped Scalar Threshold Proposition requires conflicting crossings of $\lambda^*$. *(At non-vertex $B=7.5$, fractional LP achieves $q=0.2$ vs. deterministic $q=0.0$.)*

### `c2` & `c2b` — Monotone Quality Transform Flip & Within-Model Calibration Flip
- **JSON Reference (`c2`):** [`math_counterexamples_verified.json#L60-L85`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L60-L85); [`verify_math_counterexamples.py#L38-L45`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py#L38-L45).
- **Exact Values (`c2`):** $q_{\text{raw}} = [0.4, 0.8]$, strictly increasing map $g(q) = q^2 \implies q_{\text{sq}} = [0.16000000000000003, 0.6400000000000001]$, $c = [1.0, 2.0]$, $\lambda = 0.44$:
  - Raw: `scores_raw = [-0.04, -0.08]`, `pick_raw = 0` ($\Delta q_{\text{raw}}/\Delta c = 0.40 < 0.44$).
  - Squared: `scores_sq = [-0.28, -0.24]`, `pick_sq = 1` ($\Delta q_{\text{sq}}/\Delta c = 0.48 > 0.44$), `verified = true`.
- **Exact Isotonic / PAVA Witness (`c2b`, `A025`):** Let $X \sim \mathrm{Unif}\{0, 1\}$, $c = [1.0, 2.0]$, $\lambda = 0.44$, $q^*_0(0)=q^*_0(1)=0.4$, $q^*_1(0)=0.6$, $q^*_1(1)=1.0$ with pooled scores $s_1(0) \ge s_1(1)$. PAVA outputs $\hat{q}^{\text{iso}}_0 \equiv 0.4$ and $\hat{q}^{\text{iso}}_1 \equiv 0.8$ (both **exact** $\text{REL}_m = 0$: $\mathbb{E}[Q_0]=0.4, \mathbb{E}[Q_1]=0.8$). Yet at $X=1$, true scores are $[-0.04, +0.12] \implies m^*(1) = 1$, while calibrated plug-in scores are $[-0.04, -0.08] \implies \hat{m}(1) = 0$ (regret $0.16$).
- **Implication:** Linear scalarization requires **cardinal (affine-unique)** quality estimates; ordinal preservation or per-model $\text{REL}_m = 0$ does not prevent routing flips.

### `c3` — Exact Positive Affine Scale & Shared Additive Invariance
- **JSON Reference:** [`math_counterexamples_verified.json#L86-L90`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L86-L90); [`verify_math_counterexamples.py#L46-L57`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py#L46-L57).
- **Exact Values:** `seed = 123`, `n_queries = 200`, $M = 5$, $Q_t \sim U(0.2, 0.95)$, $C_h \sim U(0.005, 0.05)$, $\kappa = 3.7$, $a_x \sim U(0.0, 0.02)$ added uniformly per query ($C_{\text{scaled}} = \kappa C_h + a_x$), $\lambda_{\text{ref}} = 7.5$. Comparing $\arg\max_m (Q_t - \lambda_{\text{ref}} C_h)$ against $\arg\max_m (Q_t - (\lambda_{\text{ref}}/\kappa) C_{\text{scaled}})$ yields **`exact_match = true`** ($200/200$ queries).
- **Code Boundary (`CE-LP1`, `A027`):** Hardcoded absolute tie tolerance `abs(scores - max_s) <= 1e-12` in [`lp_oracle_repaired.py#L132`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/lp_oracle_repaired.py#L132), [`static_lambda_repaired.py#L23`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/static_lambda_repaired.py#L23), and [`router_repaired.py#L63`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L63) breaks invariance at $\kappa \lesssim 10^{-12}$ (e.g., $q = [[0.0, 10^{-13}]], c = [[1.0, 10.0]], \lambda = 0$ picks arm `0` instead of `1`).

### `c4` — Error Cancellation Where Oracle `TrueC` Loses to Predicted `C_hat`
- **JSON Reference:** [`math_counterexamples_verified.json#L91-L97`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L91-L97); exact witness in [`verify_math_counterexamples.py#L59-L70`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py#L59-L70).
- **Exact Values:** $q_{\text{true}} = [0.9, 0.6]$, $\hat{q} = [0.5, 0.8]$, $c_{\text{true}} = [0.02, 0.02]$, $\hat{c} = [0.005, 0.045]$, $\lambda = 10.0$:
  - With oracle $c_{\text{true}}$: scores $= [0.5 - 0.2,\, 0.8 - 0.2] = [0.30, 0.60] \implies$ **`pick_truec = 1`**, **`q_truec = 0.6`**.
  - With predicted $\hat{c}$: scores $= [0.5 - 0.05,\, 0.8 - 0.45] = [0.45, 0.35] \implies$ **`pick_predc = 0`**, **`q_predc = 0.9`** (`verified = true`).
- **Implication:** When $\hat{q} \neq q$, replacing $\hat{c}$ by $c_{\text{true}}$ destroys Second-Best cancellation ($\lambda\Delta\xi_{01} = -0.4 < g_{01}^* + \Delta\varepsilon_{01} = -0.3 < 0$).

### `c5` — Constant-$\eta$ Dual Oscillation ($\mathrm{Var}(\lambda_{\text{tail}}) > 0$)
- **JSON Reference:** [`math_counterexamples_verified.json#L98-L101`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L98-L101); [`verify_math_counterexamples.py#L72-L79`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/verify_math_counterexamples.py#L72-L79).
- **Exact Values:** $\lambda_0 = 1.0$, $\eta = 0.02$, $b = 1.0$, alternating realized cost $c_t = 0.5$ (even $t$) and $c_t = 1.5$ (odd $t$), $\lambda_{t+1} = \max(0, \lambda_t + 0.02(c_t - 1.0))$ for $T = 100$:
  - Trajectory enters exact period-2 limit cycle $\lambda_t \in \{1.0, 0.99\}$ with step $\Delta\lambda = 0.01$.
  - **`var_lam_last50 = 2.5000000000000045e-05`** $= (0.01/2)^2 > 0$, `verified = true`.
- **Implication:** Directly refutes `Obs 1(3)` pointwise convergence under constant step size $\eta > 0$.

### `c6` — `BiCaR-Hier` Intercept Gauge Non-Identifiability (+ Correction of JSON Note)
- **JSON Reference:** [`math_counterexamples_verified.json#L102-L105`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/math_counterexamples_verified.json#L102-L105).
- **Exact Values:** Under $\mu \mapsto \mu + \delta$ and $\mu_m \mapsto \mu_m - \delta$ $\forall m$, predicted log-cost $\hat{\delta}_{t,m}^{\text{Hier}} = (\mu + \mu_m) + \dots$ has **`exact_gauge_shift_difference = 0.0`**.
- **Correction of JSON Note (`A027`):** `math_counterexamples_verified.json#L104` erroneously states `"only asymmetric prior ridge penalty breaks gauge"`. That prose note is **CONTRADICTED**: any **symmetric** positive ridge penalty $\lambda_0 \mu^2 + \lambda_0 \sum_{m=1}^M \mu_m^2$ ($\lambda_0 > 0$) has strictly positive curvature $2\lambda_0(M+1) > 0$ in $\delta$ and uniquely fixes $\mu = \sum_{m=1}^M \mu_m$. Asymmetric ridges ($\text{reg}_{\text{sh}}=30, \text{reg}_m=15$) are not required to break the gauge, and instead create cross-arm spillover $w^*_{\text{sh},0} \approx 0.4335\,\nu_1\Delta$.

---

## 2. Offline LP Tie & Infeasibility Counterexamples ([`test_repairs_omega_inf.py#L25-L73`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests/test_repairs_omega_inf.py#L25-L73))

1. **LP Fixture 1 — Cost Tie at $\lambda^* = 0$ (`L25-L34`):** $q = [[1.0, 1.0, 0.0]]$, $c = [[10.0, 1.0, 0.0]]$, $b = 2.0$. Legacy index-0 `argmax` picks arm `0` ($c = 10.0$, $5\times$ overrun). Lexicographic 2-stage LP (`solve_fractional_lp_exact`) and min-cost tiebreak pick arm `1`: `mean_quality = 1.0`, `mean_cost = 1.0`, `budget_ratio = 0.5`.
2. **LP Fixture 2 — Equal-Cost Minimum-Budget Tie (`L37-L48`):**
   - $q = [[0.0, 1.0, 0.5]], c = [[1.0, 1.0, 2.0]], b = 1.0 \implies$ `mean_quality = 1.0, mean_cost = 1.0` (must not pick arm `0`).
   - $q_2 = [[0.0, 1.0], [0.2, 0.9]], c_2 = [[1.0, 1.0], [2.0, 2.0]], b = 1.5 \implies$ `mean_quality = 0.95`.
3. **LP Fixture 3 — Infeasible Below Minimum Cost (`L51-L58`):** $q = [[0.5, 1.0]], c = [[2.0, 3.0]], b = 1.0 < \min c = 2.0$. Returns `feasible = False`, `status = "infeasible_below_min_cost"`, `mean_quality = NaN`, `min_feasible_mean_cost = 2.0` (refuting legacy silent finite-cost return).
4. **LP Fixture 4 — Micro/Macro Scale & Fractional Mixing (`L61-L73`):** $c \in [10^{-5}, 3\cdot 10^{-4}]$ at $b \in \{7\cdot 10^{-5}, 1.3\cdot 10^{-4}, 2.0\}$ and $q_s=[[0,1]], c_s=[[0, 10^6]], b = 5\cdot 10^5 \implies$ `mean_quality = 0.5, mean_cost = 5e5, budget_ratio <= 1.0 + 1e-9`.
5. **Adversarial Edge Case `CE-LP1` (`A027`):** `min_total_cost > B_total + 1e-12` in [`lp_oracle_repaired.py#L35`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/lp_oracle_repaired.py#L35) treats $c = [[2\cdot 10^{-13}, 3\cdot 10^{-13}]], B = 0$ as feasible instead of `infeasible_below_min_cost`.

---

## 3. Static-$\lambda$ Non-Monotonicity & Infeasibility Counterexamples ([`test_repairs_omega_inf.py#L76-L90`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests/test_repairs_omega_inf.py#L76-L90))

1. **SL Fixture 1 — Non-Monotone Realized Spend (`L76-L84`):** Single validation query with $q = [[1.0, 0.6, 0.0]]$, $\hat{c} = [[3.0, 2.0, 1.0]]$, $c_{\text{true}} = [[10.0, 1.0, 9.0]]$, `target_budget = 5.0`:
   - For $\lambda \in [0, 0.4)$: picks arm `0` ($c_{\text{true}} = 10.0 > 5.0$).
   - For $\lambda \in (0.4, 0.6)$: picks arm `1` ($c_{\text{true}} = 1.0 \le 5.0$, $q = 0.6$).
   - For $\lambda > 0.6$: picks arm `2` ($c_{\text{true}} = 9.0 > 5.0$).
   - Realized cost follows $10.0 \to 1.0 \to 9.0$ (strictly non-monotone in $\lambda$). Monotonicity-assuming bisection diverges to $\lambda \gg 1$ ($c_{\text{true}} = 9.0$), whereas breakpoint midpoint evaluation (`calibrate_static_lambda_safe`) finds $0.4 < \lambda < 0.6$, `feasible = True`, `val_realized_cost = 1.0`, `val_pred_quality = 0.6`.
2. **SL Fixture 2 — Validation Infeasibility (`L86-L90`):** Replacing $c_{\text{true}}$ with `[[10.0, 6.0, 9.0]]` at `target_budget = 5.0` yields `feasible = False`, `val_realized_cost = 6.0`.
3. **Adversarial Edge Case `CE-SL1` (`A027`):** When $>2000$ (`max_breakpoints`) pairwise crossings lie outside a narrow feasible valley $\lambda \in (0.4990, 0.5001)$, uniform index subsampling ([`static_lambda_repaired.py#L61-L67`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/static_lambda_repaired.py#L61-L67)) and the 400-point `geomspace` ($\sim 7\%$ spacing) can both step over the feasible interval and falsely return `feasible = False`.

---

## 4. Proposition 5 Heavy-Tail & Reserve-Guard Counterexamples (`A027`)

- **`C7A` — Heavy-Tail Pareto Invoice Violates $B_{\text{total}}$ Under Exact Population `TrainP99`:**
  - Setup: $T = 100$, $b = 1.0$ ($B_{\text{total}} = 100.0$), $M = 2$. Arm 0: $c_{t,0} = \hat{c}_{t,0} = 0.5, q_{t,0} = 0.2$ (strictly feasible: $100 \times 0.5 = 50 \le 100$). Arm 1: $\hat{c}_{t,1} = 0.8, q_{t,1} = 1.0, c_{t,1} = 0.8\,\xi_t$ with $\xi_t \sim \mathrm{Pareto}(\alpha = 1.2, x_m = 1)$ ($\mathbb{P}(\xi > x) = x^{-1.2}$, finite mean $6$).
  - Exact population `TrainP99` $= 0.01^{-1/1.2} \approx 46.416 \implies c_{\text{guard},1} \approx 37.133$. At $t=0$, $\text{aff}_0 = 100 - 99(0.5) = 50.5 > 37.133$, admitting Arm 1.
  - With probability $125^{-1.2} \approx 0.00304$, $\xi_0 > 125$ ($c_{0,1} > 100$); e.g., $\xi_0 = 200 \implies c_{0,1} = 160.0$. Even immediate fallback to Arm 0 for $t = 1,\dots,99$ yields $C_{\text{total}} = 160.0 + 49.5 = 209.5 > 100.0$ (**$109.5\%$ overrun**).
- **`C7B` — Minimal 2-Step Bounded-Support Sub-1% Tail (Fails Even With Zero-Cost Abstention):**
  - Setup: $T = 2$, $b = 1.0$ ($B_{\text{total}} = 2.0$). Arm 0: $c_0 = 0.5, q_0 = 0.2$. Arm 1: $\hat{c}_1 = 0.5, q_1 = 1.0, c_1 = 0.5\,\xi$ with $\mathbb{P}(\xi = 1) = 0.995$, $\mathbb{P}(\xi = 10) = 0.005$.
  - Exact population $\mathrm{TrainP99} = 1.0$ (blind to the $0.5\%$ tail), giving $c_{\text{guard},1} = 0.5 \le \text{aff}_0 = 1.5$. On the $0.5\%$ event $\xi_0 = 10$ ($c_{0,1} = 5.0$), **even zero-cost abstention $\bot$ ($c_{1,\bot} = 0$) at $t=1$** leaves $C_{\text{total}} = 5.0 > 2.0$ (**$150\%$ overrun**; $5.5$ under Arm 0 fallback).
  - **Exact Hard-Cap Sufficiency:** $\mathbb{P}(C_{\text{total}} \le B_{\text{total}}) = 1$ requires **both** (i) a deterministic ex-ante per-call worst-case bound $\bar{c}_{t,m} \ge c_{t,m}$ a.s. (e.g., tariff $\times$ `max_tokens`, never an empirical quantile) and (ii) a zero-cost abstention option $\bot$ ($c_{t,\bot} = 0$) invoked whenever $\min_m \bar{c}_{t,m} > R_t$.
- **`CE-RG1` — Non-Stationary Cost Floor Breaks `running_cheapest` Reserve Guard ([`router_repaired.py#L134,L166-L168`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L134)):**
  - Because `seen_min_realized` and `running_cheapest_c` update monotonically via `min`, a single cheap prompt $c_{0,0} = 0.001$ followed by $t=1,\dots,99$ with $\min_m c_{t,m} = 1.0$ ($b=1.05$) permanently pins `res_unit = 0.001`, collapsing the reserve from $98.0$ to $0.098$ and enabling budget overrun.
