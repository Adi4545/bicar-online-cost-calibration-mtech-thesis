# Project Omega Infinity (Path B) — Student Beginner-to-Master Study Guide

**Purpose:** A first-principles, arithmetic-verified guide to understanding **Label-Free Online Billing Calibration for Multi-LLM Routing** and **Path B's honest experimental findings**, written for an M.Tech student preparing to master the codebase and defend the thesis.

**Important Honest Verdict Upfront (Option E):**  
After `16,145` final evaluation runs (`PB-1`–`PB-5`) and `33` Holm-Bonferroni hypothesis tests, **Option E is the winning scientific verdict**:
- The **two-regime specialist map** from the core BiCaR study remains strongest: use **`EWMA-PM`** for API tariff drift/shocks, and **`BiCaR-Shared`** (with fast linear Ridge predictors) for shared prompt-structure / cross-domain shifts.
- Path B's adaptive **`Fixed-Share` aggregation (`Agg-FS-PerModel`)** failed to beat `EWMA-PM` with statistical significance anywhere (`p = 0.967` on fresh `PB-4`, `p = 0.922` on `PB-2`, `p = 0.084` on non-dev `PB-1`) and **statistically lost** to `BiCaR-Shared` on unseen `PB-1` mixed LODO (`-0.109 pp`, `p = 0.0488`).
- Path B's **`StaleArmExplorer` (`EWMA-BA-Explore` / `Agg-FS-PM+Explore`)** worked on dev-tuned synthetic rare-arm cuts (`+0.32 pp` on `SPROUT split=101`), **but failed out-of-sample** due to exploration budget tax on non-cut streams (`-0.130 pp` on `PB-1` Ridge Mixed, `p = 0.0273`; `-0.082 pp` on `PB-4`; worse on `4/4` `PB-5` matched-spend Pareto curves; and slower mean cut discovery on `PB-4` at `323.0` vs `306.9` steps).
- **`Agg-Equal-Log` / `Agg-FS-Global` (Option D)** survives *only* as a low-complexity engineering convenience baseline when manual regime switching is impossible (`Agg-Equal-Log` achieves `p_holm_global = 0.0268` vs `PD-Base` on `PB-4`, `+1.11 pp`, with `0` extra hyperparameters).

---

## 1. The Core Problem in Plain English

Imagine you run an enterprise AI gateway serving $T$ user prompts one by one. For each prompt $x_t$, you must pick **one** LLM from a portfolio of $M$ models (ranging from cheap small models to expensive frontier models), subject to a **cumulative dollar budget** $B = T \cdot b$ (average budget $b$ dollars per query).

Before you call an LLM, an **offline predictor** trained on past data gives you two guesses:
1. Predicted quality $\hat{q}_m(x_t) \in [0, 1]$.
2. Predicted cost $\hat{c}_m(x_t) > 0$.

Then **reality hits**:
- **No online quality labels!** In production, users rarely click 👍/👎 after every query. Your router **never observes** true quality $q_{t, m_t}$ online.
- **Exact dollar receipts DO arrive!** Every LLM API response returns exact token usage and the exact realized dollar bill $c_t = c_{t, m_t}$ — **only for the single model $m_t$ you actually called** (never for the $M-1$ unchosen models).
- **Costs drift unpredictably!** Providers silently raise or cut token prices (`5x` hikes, `0.2x` cuts), or users suddenly send long-output coding prompts instead of short QA prompts.

If your router keeps trusting the stale offline cost guess $\hat{c}_m(x_t)$, its budget pacer goes blind. **Path B** asks two concrete questions:
1. Can we **decouple** two specialist receipt-only calibrators (`EWMA-PM` and `BiCaR-Shared`) using **Fixed-Share** expert aggregation so one router handles both price shocks and prompt-domain shifts without hierarchical leakage?
2. Can we add **budget-aware stale-arm exploration** to catch silent price cuts on models the router stopped calling?

---

## 2. Our Running 3-LLM Example

To see every equation in action with real numbers, we will use this **3-LLM portfolio** throughout the entire guide (and inside [`interactive_learning_lab.html`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/deliverables/interactive_learning_lab.html) and [`colab_path_b_reproduction.ipynb`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/deliverables/colab_path_b_reproduction.ipynb)):

| Model Index | Name | Offline Predicted Cost $\hat{c}_m$ | Offline Predicted Quality $\hat{q}_m$ | Role |
|---:|---|---:|---:|---|
| $m=0$ | **Tiny-LLM** | `$0.0005` | `0.50` | Cheapest fallback arm |
| $m=1$ | **Mid-LLM** | `$0.0020` | `0.78` | Workhorse balanced model |
| $m=2$ | **Frontier-LLM** | `$0.0100` | `0.92` | High-quality expensive model |

- **Per-query budget target:** $b = \$0.0025/\text{query}$ (over $T = 500$ queries, total budget $B = \$1.2500$).
- **How the router picks a model (Primal-Dual Scoring):**
  It keeps a dynamic "dollar stinginess" knob called the shadow price $\lambda_t \ge 0$, and picks the model maximizing quality minus penalized cost:
  $$\text{score}_m = \hat{q}_m(x_t) - \lambda_t \cdot \hat{c}_{t,m}^{\text{eff}}$$
  For instance, at $\lambda_t = 40$:
  - `Tiny-LLM`: $0.50 - 40(0.0005) = 0.480$
  - `Mid-LLM`: $0.78 - 40(0.0020) = \mathbf{0.700}$ (winner!)
  - `Frontier-LLM`: $0.92 - 40(0.0100) = 0.520$

Now watch what happens under **three real-world disruptions**:
1. **Regime (i) — `5x` Price Hike on `Mid-LLM`:** `Mid-LLM`'s true bill jumps from `$0.0020` to `$0.0100` ($\rho_1 = 5.0$, log residual $\delta_1 = \ln 5 \approx +1.6094$ nats). Without per-model calibration (`PD-Base`), the router keeps picking `Mid-LLM`, overspends, cranks $\lambda_t$ sky-high, and starves everything.
2. **Regime (ii) — `0.2x` Price Cut on `Frontier-LLM`:** `Frontier-LLM`'s true bill drops from `$0.0100` to `$0.0020` ($\rho_2 = 0.2$, log residual $\delta_2 = \ln 0.2 \approx -1.6094$ nats). Because $\hat{c}_2 = \$0.0100$ looks 4x over budget, the passive router rarely or never calls `Frontier-LLM` — so it **never sees the discount**!
3. **Regime (iii) — Shift to Long-Output Coding Prompts:** Prompts with high coding cue ($\text{code\_len} = +2.0$) cause **all three models** to emit $3\times$ longer responses ($\delta = \ln 3 \approx +1.0986$ nats across all models). Because the shift depends on the *prompt context* rather than one model's ID, a contextual model (`BiCaR-Shared`) learns it immediately across *all* models at once.

---

## 3. Manual Arithmetic Walkthroughs

Every calibrator operates in **log-cost space** (natural log, units = *nats*) so multiplicative shifts (`5x`, `0.2x`) become additive shifts (`+1.6094`, `-1.6094`):
$$y_{\text{raw}} = \ln\!\left(\frac{\max(c_t, 10^{-8})}{\max(\hat{c}_{t,m_t}, 10^{-8})}\right), \qquad y_r = \mathrm{clip}(y_{\text{raw}}, -3.0, +3.0).$$
To turn a predicted log-correction $\hat{\delta}_m$ back into dollars, we clip $\hat{\delta}_m \in [-2.2, 2.5]$ and compute $\hat{c}_{t,m}^{\text{eff}} = \hat{c}_m \cdot \exp(\hat{\delta}_m)$.

### 3.1 `EWMA-PM` Update and Half-Life
In [`experts.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py#L44-L84), `EwmaPmExpert` stores just **two scalars per model**: discounted visit count `cnt_y[m]` and discounted residual sum `sum_y[m]`, with defaults $\gamma_{\text{pm}} = 0.95$ and ridge shrinkage $\text{reg}_{\text{pm}} = 2.0$.

- **Half-life in visits:** How many visits to model $m$ before an old bill's weight drops by $50\%$?
  $$\gamma_{\text{pm}}^{h_{1/2}} = 0.5 \implies h_{1/2} = \frac{\ln 2}{|\ln 0.95|} = \frac{0.693147}{0.051293} = \mathbf{13.51\text{ visits}}.$$
- **Update rule (ONLY on chosen model $m_t$):**
  $$\text{cnt}_y[m_t] \leftarrow 0.95 \cdot \text{cnt}_y[m_t] + 1, \qquad \text{sum}_y[m_t] \leftarrow 0.95 \cdot \text{sum}_y[m_t] + y_r, \qquad \theta_{\text{pm}}[m_t] = \frac{\text{sum}_y[m_t]}{\text{cnt}_y[m_t] + 2.0}.$$

**Hand calculation under Regime (i) (`5x` hike on `Mid-LLM`, $\hat{c}_1 = \$0.0020$, $c_t = \$0.0100$, $y_r = \ln 5 = 1.609438$):**
- **Visit $k = 1$:**
  - $\text{cnt}_y[1] = 0.95(0) + 1 = \mathbf{1.0000}$
  - $\text{sum}_y[1] = 0.95(0) + 1.609438 = \mathbf{1.609438}$
  - $\theta_{\text{pm}}[1] = \frac{1.609438}{1.0 + 2.0} = \mathbf{0.536479\text{ nats}}$
  - Calibrated cost: $\$0.0020 \times e^{0.536479} = \$0.0020 \times 1.7100 = \mathbf{\$0.003420}$
- **Visit $k = 2$:**
  - $\text{cnt}_y[1] = 0.95(1.0) + 1 = \mathbf{1.9500}$
  - $\text{sum}_y[1] = 0.95(1.609438) + 1.609438 = \mathbf{3.138404}$
  - $\theta_{\text{pm}}[1] = \frac{3.138404}{1.95 + 2.0} = \mathbf{0.794533\text{ nats}}$
  - Calibrated cost: $\$0.0020 \times e^{0.794533} = \$0.0020 \times 2.2134 = \mathbf{\$0.004427}$
- **Visit $k = 3$:** $\text{cnt}=2.8525$, $\text{sum}=4.590922$, $\theta = 0.946094$ ($2.5756\times \to \$0.005151$).
- **Visit $k = 10$:** $\text{cnt}=8.025261$, $\text{sum}=12.916160$, $\theta = 1.288361$ ($3.6268\times \to \$0.007254$).
- **Visit $k = 30$:** $\text{cnt}=15.707225$, $\text{sum}=25.279803$, $\theta = 1.427655$ ($4.1689\times \to \$0.008338$). Notice it stabilizes near $n_\infty / (n_\infty + \text{reg}) = 20 / 22 = 90.91\%$ of $\ln 5$ due to $\text{reg}_{\text{pm}}=2.0$.

**What if `Frontier-LLM` goes unvisited for 120 steps (Event-Time Staleness vs `stale_gamma`)?**  
Suppose `Frontier-LLM` had 10 old visits at $+0.50$ nats ($\text{cnt}=8.0253, \text{sum}=4.0126, \theta = +0.4003 \to 1.492\times$), then was abandoned for $120$ steps while its price dropped `0.2x` ($y_{\text{cut}} = \ln 0.2 = -1.609438$). When a probe finally hits it at $\text{gap} = 120$:
- **Without `stale_gamma` (`stale_gamma = 1.0`):** $\text{cnt} = 0.95(8.0253) + 1 = 8.6240$, $\text{sum} = 0.95(4.0126) - 1.609438 = 2.2026$, so $\theta = +0.2073$ (**still $+23\%$ overpriced!** One probe isn't enough to undo stale history!).
- **With `stale_gamma = 0.985`:** Prior stats decay by $0.985^{\text{gap}-1} = 0.985^{119} = 0.165543$ before the update! Thus $\text{pre\_cnt} = 8.0253 \times 0.165543 = 1.3285$, $\text{cnt} = 0.95(1.3285) + 1 = 2.2621$, $\text{sum} = 0.95(4.0126 \times 0.165543) - 1.609438 = -0.9784$, giving $\theta = \frac{-0.9784}{4.2621} = \mathbf{-0.2296}$ ($0.795\times$ — immediately registers a price cut!).

---

### 3.2 `BiCaR-Shared` Contextual Ridge Intuition & Hand Calculation
In [`experts.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py#L86-L122), `BiCaRSharedExpert` fits **one shared linear model** $w_{\text{sh}} \in \mathbb{R}^p$ across **all** $M$ LLMs using prompt context $\psi_t = [1, \phi(x_t)^\top]^\top$ ($\gamma_{\text{sh}} = 0.992, \text{reg}_{\text{sh}} = 30.0$):
$$A_{\text{sh}} \leftarrow 0.992 A_{\text{sh}} + \psi_t \psi_t^\top, \qquad b_{\text{sh}} \leftarrow 0.992 b_{\text{sh}} + y_r \psi_t, \qquad w_{\text{sh}} = (A_{\text{sh}} + 30 I)^{-1} b_{\text{sh}}.$$
**Why it excels on Regime (iii) (coding prompt shift):** If $\psi_t = [1, \text{code\_len}]^\top = [1, 2.0]^\top$ and `Tiny-LLM` sees a `3x` cost ($y_r = \ln 3 = 1.098612$):
- **At $k = 1$:**
  $$A_{\text{sh}} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}\begin{bmatrix} 1 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}, \qquad A_{\text{sh}} + 30 I_2 = \begin{bmatrix} 31 & 2 \\ 2 & 34 \end{bmatrix}, \qquad b_{\text{sh}} = \ln 3 \begin{bmatrix} 1 \\ 2 \end{bmatrix}.$$
  The determinant is $31(34) - 2(2) = 1050$, so:
  $$w_{\text{sh}} = \frac{1}{1050}\begin{bmatrix} 34 & -2 \\ -2 & 31 \end{bmatrix}\begin{bmatrix} 1 \\ 2 \end{bmatrix}\ln 3 = \frac{\ln 3}{1050}\begin{bmatrix} 30 \\ 60 \end{bmatrix} = \frac{\ln 3}{35}\begin{bmatrix} 1 \\ 2 \end{bmatrix} \approx \begin{bmatrix} 0.031389 \\ 0.062778 \end{bmatrix}.$$
  Predicted correction for **ALL 3 models** on the next coding prompt $\psi = [1, 2]^\top$: $\psi^\top w_{\text{sh}} = 0.031389 + 2(0.062778) = \mathbf{0.156945\text{ nats}}$ ($1.170\times$). By $k=10$, $\psi^\top w_{\text{sh}} = \mathbf{0.6774}$ ($1.969\times$).
- **Why it fails on Regime (i) (`5x` hike on `Mid-LLM` only):** Because `predict_log_corr` returns the **exact same scalar** $\psi_t^\top w_{\text{sh}}$ for all $M$ models! Raising `w_sh` because `Mid-LLM` got expensive unfairly marks up `Tiny-LLM` and `Frontier-LLM` too.

---

### 3.3 Why `BiCaR-Hier` Leaks (`75/173 * p1 * Delta`)
The original thesis first tried combining `w_sh` and per-model `w_m` inside **one coupled model** (`BiCaR-Hier`): $\hat{\delta}_m = \psi^\top w_{\text{sh}} + \psi_m^\top w_m$, updated via **alternating Gauss-Seidel**:
1. Update $w_{\text{sh}}$ on residual $y_r - \psi_{m_t}^\top w_{m_t}$ ($\gamma_{\text{sh}}=0.992, \mu_{\text{sh}}=30.0$).
2. Update $w_{m_t}$ on residual $y_r - \psi^\top w_{\text{sh}}$ ($\gamma_m=0.985, \mu_m=15.0$).

Look at what happens on **hit $k=1$** of a `5x` hike ($\Delta = \ln 5 = 1.609438$) on `Mid-LLM` ($m=1$, starting from zero):
1. `w_sh` goes **first**: `target_sh = 1.609438 - 0 = 1.609438`, so $w_{\text{sh}} = \frac{1.609438}{1 + 30} = \mathbf{0.051917\text{ nats}}$ ($1.0533\times$).
2. `w_m[1]` goes **second**: `rem_y = 1.609438 - 0.051917 = 1.557521`, so $w_m[1] = \frac{1.557521}{1 + 15} = 0.097345$.
3. Meanwhile, `Tiny-LLM` ($m=0$) and `Frontier-LLM` ($m=2$) were **not called**, so their $w_m = 0$, yet they receive `+w_sh = +0.051917` (**+5.33% phantom cost inflation**)!

Even worse, in steady state when `Mid-LLM` is called with probability $p_1$, solving the intercept-only fixed point with $c_{\text{sh}} = (1 - 0.992)(30) = 0.24$ and $c_m = (1 - 0.985)(15) = 0.225$ gives:
$$w_{\text{sh}}^* = \frac{c_m}{(1 + c_{\text{sh}})(1 + c_m) - 1} p_1 \Delta = \frac{0.225}{(1.24)(1.225) - 1} p_1 \Delta = \frac{0.225}{0.519} p_1 \Delta = \mathbf{\frac{75}{173} p_1 \Delta \approx 0.4335\, p_1 \Delta}!$$
In the repo's verified 2-arm trace (`v3_diagnostics_summary.json`), at hit $k=30$ of a `5x` hike, `BiCaR-Hier` leaks $+0.21224$ nats into $w_{\text{sh}}$ (and only partially cancels to $+0.17516$ nats via $w_{m,2} = -0.03708$), inflating the *unshocked* arm by **$+19.14\%$**! And `EWMA-PM` adapts **$3.40\times$ faster** ($h_{1/2} = 13.51$ vs $45.86$ visits).

---

### 3.4 Log-Space `Fixed-Share` Weight Update Step-by-Step
Path B's core architectural idea is **decoupling**: run `EwmaPmExpert` ($k=0$) and `BiCaRSharedExpert` ($k=1$) **independently** (zero cross-residual subtraction!), and let [`ExpertAggregator`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py#L26-L139) blend their predictions using **Fixed-Share** (`eta_w = 2.0, alpha_share = 0.02, K = 2`) in **log-space**.

Suppose for `Mid-LLM` ($\hat{c}_1 = \$0.0020$), current weights are $w = [0.50, 0.50]$:
1. **Pre-selection expert predictions:**
   - Expert 0 (`ewma_pm`) predicts $\delta_0 = +0.90$ nats $\implies \hat{c}_{0,1} = 0.0020 \cdot e^{0.90} = \mathbf{\$0.004919}$.
   - Expert 1 (`bicar_shared`) predicts $\delta_1 = +0.20$ nats $\implies \hat{c}_{1,1} = 0.0020 \cdot e^{0.20} = \mathbf{\$0.002443}$.
2. **Log-space geometric mixture (before selection):**
   $$\bar{\delta} = 0.50(0.90) + 0.50(0.20) = 0.55\text{ nats} \implies c_{\text{eff}} = 0.0020 \cdot e^{0.55} = \mathbf{\$0.003467}.$$
   *(Why log-space instead of arithmetic dollar average? Because geometric mean is $\exp(\sum w_k \delta_k)$, matching additive log-residuals and preserving exact scale ratios!)*
3. **Router picks `Mid-LLM` ($m_t = 1$) and observes real bill $c_t = \$0.0100$.**
4. **Compute each expert's pre-selection log-loss (clipped at `3.0`):**
   - $\ell_0 = |\ln(0.0100 / 0.004919)| = |\ln(5) - 0.90| = |1.609438 - 0.90| = \mathbf{0.709438}$
   - $\ell_1 = |\ln(0.0100 / 0.002443)| = |\ln(5) - 0.20| = |1.609438 - 0.20| = \mathbf{1.409438}$
5. **Shift by min loss (`0.709438`) for numerical stability:**
   - $\tilde{\ell}_0 = 0.0$, $\tilde{\ell}_1 = 0.700000$.
6. **Hedge multiplicative step ($\eta_w = 2.0$):**
   - Unnormalized: $0.50 \cdot e^{-2.0(0.0)} = 0.5000$, and $0.50 \cdot e^{-2.0(0.70)} = 0.50 \cdot e^{-1.4} = 0.50 \cdot 0.246597 = 0.123298$.
   - Sum $= 0.623298 \implies \tilde{w}_0 = \frac{0.5000}{0.623298} = \mathbf{0.802184}$, $\tilde{w}_1 = \frac{0.123298}{0.623298} = \mathbf{0.197816}$.
7. **Fixed-Share uniform mixing ($\alpha = 0.02, K = 2$):**
   - $w_0^{\text{new}} = (1 - 0.02)(0.802184) + \frac{0.02}{2} = 0.786140 + 0.010000 = \mathbf{0.796140}$
   - $w_1^{\text{new}} = (1 - 0.02)(0.197816) + \frac{0.02}{2} = 0.193860 + 0.010000 = \mathbf{0.203860}$
   Because of the $1\%$ uniform floor ($\alpha/K$), `BiCaR-Shared`'s weight never collapses to $0$, allowing recovery if a coding prompt shift arrives later!

---

### 3.5 `StaleArmExplorer` Gate Check Step-by-Step
In [`exploration.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py#L62-L162), `budget_aware_stale` uses frozen config defaults (`warmup_steps=30, stale_threshold=100, min_gap=35, max_exp_frac=0.02, probe_cost_cap=12.0, min_q_upside=0.03, reserve_margin=2.0, pace_slack=5.0, priority='upside_stale'`).

Suppose we are at step $t = 150$ of $T = 500$ ($b = \$0.0025 \implies B = \$1.2500$, fallback `Tiny-LLM` $c_{\text{fb}} = \$0.0005$):
- Current cumulative spend: `cum_cost = $0.3600` $\implies$ `rem_budget = $0.8900`, `rem_steps = 350`.
- Previous probe spend: `probe_cost_usd = $0.0080`, `last_probe_step = 90`.
- Greedy choice is `Mid-LLM` ($\hat{q}_1 = 0.78$). Candidate `Frontier-LLM` ($m=2$) has $\hat{q}_2 = 0.92$, ex-ante $c_{\text{eff}}[2] = \$0.0100$, and `last_seen[2] = 20`.

Check all **7 gates** in exact order:
1. **Warmup & Global Reserve:** $t=150 \ge 30$. `min_future_reserve` $= (350 - 1)(0.0005) + 2.0(0.0025) = 0.1745 + 0.0050 = \mathbf{\$0.1795}$. Is `rem_budget` $(\$0.8900) > \$0.1795$? **YES.**
2. **Probe cooldown (`min_gap`):** $t - \text{last\_probe\_step} = 150 - 90 = 60 \ge 35$. **YES.**
3. **Pace slack:** Is `cum_cost` $(\$0.3600) \le (150 + 5.0)(0.0025) = \mathbf{\$0.3875}$? **YES.**
4. **Ex-ante cumulative probe cap:** `max_exp_cap` $= 0.02 \times 1.2500 = \mathbf{\$0.0250}$. Is current `probe_cost_usd` $(\$0.0080) < \$0.0250$? **YES.**
5. **Candidate staleness & quality upside:**
   - $\text{gap} = 150 - 20 = \mathbf{130} \ge 100$ (`stale_threshold`). **YES.**
   - $q_{\text{upside}} = 0.92 - 0.78 = \mathbf{0.14} > 0.03$ (`min_q_upside`). **YES.**
6. **Candidate affordability & caps:**
   - Single-probe cost cap: $\$0.0100 \le 12.0 \times \$0.0025 = \$0.0300$. **YES.**
   - Post-probe reserve: $\$0.8900 - \$0.0100 = \$0.8800 \ge \$0.1795$. **YES.**
   - Ex-ante probe budget after probe: $\$0.0080 + \$0.0100 = \mathbf{\$0.0180} \le \$0.0250$. **YES.**
7. **Priority score (`upside_stale`):** $\text{score} = 130 \times 0.14 = \mathbf{18.20}$. `Frontier-LLM` is probed!

---

## 4. Plain-English Walkthrough of `path_b/src/*.py` & Paper Map

### 4.1 `experts.py` — Independent Calibrators ([link](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/experts.py))
- **Lines 15–26 (`BaseCalibrationExpert`):** Enforces the 2-method firewall contract: `predict_log_corr(psi)` runs *before* selection; `update(m_t, psi, y_r, t)` runs *after* selection using only `(m_t, psi, y_r)`.
- **Lines 29–41 (`IdentityExpert`):** Returns zeros (`PD-Base` control).
- **Lines 44–84 (`EwmaPmExpert`):** Per-arm discounted mean with ridge `reg_pm` and optional `stale_gamma ** (gap - 1)` wall-clock decay on lines 74–79.
  - *Paper connection:* Per-category online EMA from **Liu, He, Liu, Luo, Zhang & Chen (2026)** [`arXiv:2604.08075`](https://arxiv.org/abs/2604.08075) (*Dual-Pool Token-Budget Routing*; note `references.bib` had cited withdrawn duplicate `arXiv:2604.09613`), plus time-indexed discounting from **Garivier & Moulines (2011)**.
- **Lines 86–122 (`BiCaRSharedExpert`):** Pooled discounted-Gram ridge regression across all models, solving `(A_sh + reg_sh * I) w_sh = b_sh` every `resolve_every=5` steps (or every step for `t < 20`).
  - *Paper connection:* **D-LinUCB** point estimator of **Russac, Vernade & Cappé (2019)** (without the UCB exploration bonus).
- **Lines 124–166 (`EfraSharedExpert`):** Regularized RLS updating inverse covariance $P \leftarrow (P - g (P\psi)^\top)/\gamma + \beta I - \delta P^2$ so eigenvalues stay bounded even when a feature column stays zero for thousands of steps (`dormant_col`).
  - *Paper connection:* **EFRA** by **Salgado, Goodwin & Middleton (1988)**.

### 4.2 `aggregation.py` — Online Expert Mixture ([link](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/aggregation.py))
- **Lines 26–71 (`ExpertAggregator.__init__`):** Initializes weights uniformly (`1/K`) either as `(K,)` (`scope="global"`) or `(M, K)` (`scope="per_model"`, one weight vector per LLM).
- **Lines 72–98 (`combine_predictions`):** Clips each expert's $\delta$ to `[-2.2, 2.5]` (`[0.11x, 12.2x]`), computes `expert_c_preds` BEFORE selection, and mixes them either in `log_space` (`c_hat * exp(sum w * delta)`) or `arith_space` (`sum w * c_pred`).
- **Lines 100–139 (`_update_vector`, `update`):** Computes clipped log-loss $|\ln(c_t / \text{preds}_m)|$ ONLY on chosen arm `m_t`, then updates weights via:
  - `hedge`: **Freund & Schapire (1997)** multiplicative weights.
  - `fixed_share`: **Herbster & Warmuth (1998)** Hedge + `(1 - alpha) * w_tilde + alpha / K`.
  - `discounted_hedge`: **Cesa-Bianchi & Lugosi (2006)** discounted cumulative losses.

### 4.3 `exploration.py` — Budget-Aware Stale Explorer ([link](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/exploration.py))
- **Lines 1–8 (Safety disclaimer):** Explicitly notes ex-ante gating uses predicted `c_eff`, so it provides *risk-controlled*, not almost-sure hard-budget guarantees (**Proposition 5**).
- **Lines 62–162 (`maybe_probe`):** Implements `none`, `fixed_eps`, `periodic_stale`, and `budget_aware_stale` (the 7 gates verified in Section 3.5).
- **Lines 163–171 (`record_outcome`):** Logs probe count, realized probe USD, and post-hoc `probe_q_delta_sum` (never read back by routing!).
  - *Paper connection:* Budget-controlled forced probing inspired by **Taberner-Miller (2026)** *ParetoBandit* (`arXiv:2604.00136`, which uses online quality labels) and tail-budget exhaustion framing from **Qin et al. (2026)** *ADP-HT* (`arXiv:2611.05835`).

### 4.4 `router.py` — Unified Firewall Engine ([link](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/src/router.py))
- **Lines 181–183:** Pre-selection expert calls (`predict_log_corr`, `combine_predictions`).
- **Lines 186–220:** Soft reserve guard (`rem_budget <= (rem_steps - 1)*c_fallback + 0.5*c_fallback`), primal-dual scoring (`Q_hat - lam * c_eff`), affordability mask (`c_eff <= 1.15 * max_aff`), and optional `explorer.maybe_probe`.
- **Lines 223–250:** Observes ONLY `C_true[t, m_t]`; computes clipped `y_r`; updates `agg` on pre-selection predictions and updates each expert independently.
- **Lines 252–266 (`_step_pacer`):** Dual mirror descent shadow-price step (`lam <- clip(lam + (eta/scale_b)*((c_t - target_b)/scale_b), 0, lam_max)`) from **Balseiro, Lu & Mirrokni (2023)**.

---

## 5. What Actually Happened in Experiments (Honest Takeaways)

| Claim Tested | Verdict | Key Numbers from [`path_b_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/path_b_summary.json) & [`pb5_latency_clean.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb5_latency_clean.json) |
|---|---|---|
| Does `Agg-FS-PerModel` beat `EWMA-PM`? | **NO** | `PB-4` Fresh (`n=46`): `+0.127 pp`, only `19/46` wins, `p = 0.9674`; `PB-2` non-dev: `+0.129 pp`, `p = 0.8457`; `9.33x` slower step (`0.664` vs `0.071 ms/q`). |
| Does `Agg-FS-PerModel` beat `BiCaR-Shared` on LODO? | **NO (loses!)** | `PB-1` non-dev Ridge Mixed (`n=10`): `-0.109 pp`, `3/10` wins, **`wilcoxon_p = 0.0488`**. |
| Does `Agg-FS-PerModel` beat simpler `Agg-FS-Global`? | **NO (Rule D)** | Within `0.007–0.04 pp` on `PB-1` & `PB-4` HGB; `p = 0.355` on `PB-4` (`n=46`), `2.39x` slower (`0.664` vs `0.278 ms/q`). |
| Does `StaleArmExplorer` help out-of-sample? | **NO (Falsified)** | `Agg-FS-PM+Explore` loses to passive `Agg-FS-PerModel` on `PB-1` (`-0.130 pp`, `p=0.0273`), `PB-2` (`-0.116 pp`), `PB-4` (`-0.082 pp`), `4/4` `PB-5` Pareto curves; `EWMA-BA-Explore` is *slower* on `PB-4` cuts (`323.0` vs `306.9` steps). |
| Does `EWMA-PM` still win on fresh tariff shifts? | **YES** | On fresh `PB4B_LLMRouterQA_Price` (`n=8`), `EWMA-PM` gains `+3.76 pp` (`p=0.0156`, `p_holm=0.0469`), `+11.9–13.5 pp` on cuts/revisions. |
| Where do ALL label-free calibrators hit a wall? | **3 Hard Limits** | (1) `PB4A` QA-LODO (`0.00 pp` despite `+5 pp` `TrueC-PD` headroom), (2) `Receipt-IO`/`Scalar` beat Path B on token tables (`0.8388` vs `0.8376` on `PB-2`), (3) `AutoBench` tail overruns reach `1.373x` (`1.288x` even with `p99Guard`). |

**Bottom Line for Your Thesis:** You do **not** have to pretend Path B won. Adopting **Option E** — retaining the Two-Regime `EWMA-PM` vs `BiCaR-Shared` thesis, backed by Path B's zero-overlap `PB-4` external validation and honest falsification of `Fixed-Share` gains and `StaleArmExplorer` — is scientifically airtight.
