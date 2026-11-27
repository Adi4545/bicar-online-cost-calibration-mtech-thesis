# Level-2 Exact Mathematical & Algorithmic Derivations (`PROJECT OMEGA INFINITY`)

**Verified Reference Basis:**
- [`mathematical_derivations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md)
- [`mechanism_analysis.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md)
- [`counterexamples.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md)
- [`router_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py) & [`tariff_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/tariff_repaired.py)
- [`experiment_report_omega_infinity.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md), [`e04_fresh_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), [`e05_mechanism_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json)

> **Epistemic Scope:** All price-shift and cost-perturbation simulations in `X4`/`E04b`/`X5`/`E05b` are **counterfactual price-revision simulations** on fixed authentic prompts, quality outcomes, and token counts ([`experiment_report_omega_infinity.md#L7-L8`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/experiment_report_omega_infinity.md#L7-L8)). Only algebraically exact, hypothesis-scoped propositions are retained; legacy overclaims (`Obs 1(3)`, un-scoped `Theorem 1`, `Prop 3(3)`, `Prop 4`, `Cor 4.1`, `3.74x`/`0.07316 nats`, and `87.5%` ceiling) are explicitly withdrawn ([`mathematical_derivations.md#L141-L151`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L141-L151)).

---

## 1. The Core 5 Operational Equations

Let $t \in \{0,\dots,T-1\}$ index queries and $m \in \mathcal{M} = \{0,\dots,M-1\}$ index models, with ex-ante quality $\hat{q}_{t,m} \in \mathbb{R}$, strictly positive ex-ante cost $\hat{c}_{t,m} > 0$, strictly positive realized cost $c_{t,m} > 0$ ([`router_repaired.py#L98-L103`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L98-L103)), guard multipliers $g_m > 0$ (default $g_m = 1$, [`#L119`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L119)), and target average budget $b > 0$ ($B_{\text{total}} = bT$, [`#L106-L111`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L106-L111)).

### Eq. (1) — Budget-Paced Choice Rule
Given pre-decision dual multiplier $\lambda_t \ge 0$, multiplicative calibration factor $f_{t,m} > 0$, calibrated cost $\tilde{c}_{t,m} = \hat{c}_{t,m} f_{t,m}$, guarded cost $c^{\text{guard}}_{t,m} = \tilde{c}_{t,m} g_m$ ([`router_repaired.py#L137-L138`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L137-L138)), and affordability ceiling $\text{aff}_t$, define the eligible set and Lagrangian utility score ([`_pick_on_state`, `#L53-L69`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L53-L69)):
$$E_t := \bigl\{m \in \mathcal{M} : c^{\text{guard}}_{t,m} \le \text{aff}_t + 10^{-15}\bigr\}, \qquad s_{t,m} := \hat{q}_{t,m} - \lambda_t \tilde{c}_{t,m}.$$
Selection is:
$$m_t = \begin{cases} \arg\min_{m \in T_t} \tilde{c}_{t,m}, & E_t \neq \varnothing, \quad T_t := \{m \in E_t : |s_{t,m} - \max_{j \in E_t} s_{t,j}| \le 10^{-12}\}, \\ \arg\min_{m \in \mathcal{M}} c^{\text{guard}}_{t,m}, & E_t = \varnothing \quad (\text{explicit cheapest-guarded fallback}). \end{cases}$$
*Implementation caveat (`CE-LP1`):* Absolute tie tolerance $10^{-12}$ breaks scale invariance if cost/quality magnitudes approach $10^{-12}$ ([`counterexamples.md#L50`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L50)).

### Eq. (2) — Scale-Normalized Dual Pacer (Dual Mirror Descent)
Observing **only** the selected arm's realized cost $c_t := c_{t,m_t} > 0$ (and zero online quality labels, [`router_repaired.py#L112,L168,L179`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L112)):
$$\lambda_{t+1} = \mathrm{clip}\!\left(\lambda_t + \frac{\eta}{\max(b, 10^{-6})^2}\,(c_t - b),\; 0,\; \lambda_{\max}\right), \qquad \lambda_{\max} := \frac{100}{\max(b, 10^{-6})}.$$
- **Convex Dual Equivalence:** For the 1D LP dual $g(\lambda; b) = \lambda b + \mathbb{E}_x[\max_m(q_m(x) - \lambda c_m(x))]$, Danskin's theorem gives stochastic subgradient $\tilde{g}_t = b - c_t \in \partial_\lambda g_t(\lambda_t)$. Thus Eq. (2) is Euclidean Projected Dual Subgradient Descent / Dual Mirror Descent (Balseiro, Lu, & Mirrokni, *Operations Research* 2023, `arXiv:2011.10124`) with step $\gamma_{\text{step}} = \eta / b^2$ ([`mathematical_derivations.md#L22-L24`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L22-L24)).
- **Step-Size Bias–Variance Trade-Off:** Linearizing $B(\lambda) \approx b - \frac{\tilde{\beta}}{b}(\tilde{\lambda} - \tilde{\lambda}^*)$ in $\tilde{\lambda}_t := b\lambda_t$ yields stationary AR(1) dual variance $\mathrm{Var}(\tilde{\lambda}_t) \approx \frac{\eta\,\mathrm{Var}((c_t - B)/b)}{2\tilde{\beta}} \propto \eta$, while relaxation time scales as $\tau_{\text{relax}} = \frac{1}{\eta\tilde{\beta}}$. Under constant $\eta > 0$, $\lambda_t$ does **not** converge pointwise (`c5`: alternating $c_t \in \{0.5, 1.5\}$ at $b=1.0, \eta=0.02$ produces a period-2 cycle $\{1.0, 0.99\}$ with $\mathrm{Var}(\lambda_{\text{last50}}) = 2.5\times 10^{-5}$, [`counterexamples.md#L59-L64`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L59-L64)).

### Eq. (3) — Causal Per-Model Ridge-Shrunk EWMA (`EWMA-PM`)
[`PerModelEWMA`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L27-L50) updates **only** the chosen arm $m_t$ (defaults $\gamma = 0.95$, $\text{reg} = 2.0$, $L = 3.0$, asymptotic effective sample window $n_\infty = 1/(1-\gamma) = 20$, half-life $h_{1/2} = -\ln 2 / \ln 0.95 \approx 13.51$ visits):
$$r_t = \mathrm{clip}\!\left(\ln\frac{\max(c_t, 10^{-12})}{\max(\hat{c}_{t,m_t}, 10^{-12})},\; -L,\; L\right), \qquad S_{t+1, m_t} = \gamma S_{t, m_t} + r_t, \qquad N_{t+1, m_t} = \gamma N_{t, m_t} + 1,$$
leaving unselected arms $m \neq m_t$ unchanged ($S_{t+1,m} = S_{t,m}, N_{t+1,m} = N_{t,m}$), and predicting ex-ante multiplicative factor:
$$f_{t,m} = \begin{cases} 1, & N_{t,m} = 0, \\ \exp\!\left(\mathrm{clip}\!\left(\dfrac{S_{t,m}}{N_{t,m} + \text{reg}},\; -L,\; L\right)\right), & N_{t,m} > 0, \end{cases} \qquad \tilde{c}_{t,m} = \hat{c}_{t,m}\, f_{t,m}.$$
- **Jensen Boundary:** Without Duan smearing, $\mathbb{E}[\rho_m(x)\mid x] = \exp(\hat{\delta}_m(x))\kappa_{\text{J}, m}(x)$ where $\kappa_{\text{J},m}(x) = \mathbb{E}[e^{\varepsilon_m(x)} \mid x] > 1$. Scalar $\lambda_t$ absorbs $\kappa_{\text{J}}$ only when homoskedastic across arms ([`mathematical_derivations.md#L31`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L31)).

### Eq. (4) — Running-Cheapest Reserve Guard
With remaining budget $R_t := bT - \sum_{s < t} c_s$ ([`router_repaired.py#L122-L123,L141-L150,L175-L177`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L122-L123)):
$$\text{aff}_t = R_t - \max(T - 1 - t, 0)\,u_t\,(1 - \text{guard\_slack}), \qquad u_t = \max\!\big(0,\, \min(\text{running\_cheapest\_c}_t,\; \text{seen\_min\_realized}_t)\big),$$
updated causally post-step via $\text{seen\_min\_realized}_{t+1} = \min(\text{seen\_min\_realized}_t, c_t)$ and $\text{running\_cheapest\_c}_{t+1} = \min(\text{running\_cheapest\_c}_t, \min_m \tilde{c}_{t,m})$ (initialized at `prior_c_min` or $\min_m \hat{c}_{0,m}$; `seen_min_realized_0 = +inf`).
- **Soft-Guard Caveats:** (i) Monotone `min` permanently depresses $u_t$ after a single cheap query under upward shifts (`CE-RG1`, [`counterexamples.md#L107-L108`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L107-L108)); (ii) Proposition 5 proves no empirical quantile guard (`TrainP99`) prevents heavy-tail overruns (`C7A`, `C7B`) without deterministic ex-ante caps (tariff $\times$ `max_tokens`) and $\$0$ abstention $\bot$.

### Eq. (5) — Frozen-State Action-Switch Condition & Attribution
On the **identical pre-decision state** $(\hat{q}_t, \lambda_t, \text{aff}_t)$ ([`router_repaired.py#L152-L163`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L152-L163)), compare $m_t^{\text{cal}} = \pi(\hat{q}_t, \tilde{c}_t, c^{\text{guard,cal}}_t; \lambda_t, \text{aff}_t)$ against $m_t^{\text{raw}} = \pi(\hat{q}_t, \hat{c}_t, c^{\text{guard,raw}}_t; \lambda_t, \text{aff}_t)$. Writing $\delta_{t,m} := \tilde{c}_{t,m} - \hat{c}_{t,m}$ and raw margin $\Delta_{\text{raw}}(m_0, m) := (\hat{q}_{t,m_0} - \lambda_t \hat{c}_{t,m_0}) - (\hat{q}_{t,m} - \lambda_t \hat{c}_{t,m}) \ge 0$ (on $E_t^{\text{cal}} = E_t^{\text{raw}} \neq \varnothing$, ignoring $10^{-12}$ ties), arm $m$ flips $m_0 := m_t^{\text{raw}}$ iff:
$$\lambda_t\,(\delta_{t,m_0} - \delta_{t,m}) > \Delta_{\text{raw}}(m_0, m).$$
Switch attribution when $m_t^{\text{cal}} \neq m_t^{\text{raw}}$: (i) **fallback switch** (`fb_cal or fb_uncal`), (ii) **eligibility switch** (`elig_cal != elig_uncal` without fallback), else (iii) **score switch**.

---

## 2. Scale Invariance (`Obs 1`) & Autobidding Pacing Equivalence

**Proposition (`Obs 1(1–2)`, [`mathematical_derivations.md#L48-L60`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L48-L60)):**
1. **Joint Affine Action Invariance (`c3`):** Under $\hat{q}'_m(x) = a\hat{q}_m(x) + b_q(x)$, $\hat{c}'_m(x) = \kappa\hat{c}_m(x) + d_c(x)$, and $\lambda' = (a/\kappa)\lambda$ ($a, \kappa > 0$), pairwise score differences scale strictly by $a > 0$:
   $$(\hat{q}'_i - \lambda'\hat{c}'_i) - (\hat{q}'_j - \lambda'\hat{c}'_j) = a\bigl[(\hat{q}_i - \lambda\hat{c}_i) - (\hat{q}_j - \lambda\hat{c}_j)\bigr],$$
   preserving $\arg\max_m$ identically (`c3`: `200/200` exact match).
2. **Dual Equivalence:** If $\hat{q}_m = q_m$ and $\hat{c}_m = c_m / \kappa$, then $\tilde{g}(\kappa\lambda; b) = g(\lambda; b)$ with $\tilde{\lambda}^* = \kappa\lambda^*$.
3. **Closed-Loop Eq. (2) Pacing Invariance:** Under $(c_t, \tilde{c}_t, b, \lambda_0) \mapsto (\kappa c_t, \kappa\tilde{c}_t, \kappa b, \lambda_0/\kappa)$ (with $b \ge 10^{-6}$):
   $$\lambda'_{t+1} = \mathrm{clip}\!\left(\frac{\lambda_t}{\kappa} + \frac{\eta}{(\kappa b)^2}(\kappa c_t - \kappa b),\; 0,\; \frac{100}{\kappa b}\right) = \frac{1}{\kappa}\,\lambda_{t+1},$$
   so $\lambda'_t \tilde{c}'_{t,m} \equiv \lambda_t \tilde{c}_{t,m}$ and $\text{aff}'_t \equiv \kappa\,\text{aff}_t$ at every $t$—equivalent to scale-invariant autobidding pacing (Balseiro, Lu, & Mirrokni 2023). *Caveat:* When $\hat{c}$ is **not** scaled by $\kappa$ (`None_Tuned` in `E05`) while `b_target` scales by $\kappa$, $\kappa$-invariance breaks!

---

## 3. Dual KKT Theory & Scoped Scalar-Pacer Threshold Obstruction

- **LP Dual (`Prop. 1`) & KKT Gap Identity (`Lemma 1`):** Let $Q^*(b) = \inf_{\lambda \ge 0} g(\lambda; b)$. For any expected-budget-feasible policy $\pi$ ($\mathbb{E}[c_{\pi(x)}(x)] \le b$):
  $$Q^*(b) - \mathbb{E}[q_{\pi(x)}(x)] = \lambda^*\bigl(b - \mathbb{E}[c_{\pi(x)}(x)]\bigr) + \mathbb{E}\bigl[\Delta_{\text{Lag}}(x, \pi(x); \lambda^*)\bigr] \ge 0,$$
  where $\Delta_{\text{Lag}}(x, m; \lambda^*) := \max_j (q_j(x) - \lambda^* c_j(x)) - (q_m(x) - \lambda^* c_m(x)) \ge 0$ ([`mathematical_derivations.md#L66-L70`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L66-L70)).
- **Scoped Scalar Threshold Proposition (replacing withdrawn legacy `Theorem 1`, [`#L72-L86`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L72-L86)):** Assume **(1)** $\hat{q}_m = q_m$, **(2)** $b \in (\mathbb{E}[\min_m c_m], c_{\max}^{\text{opt}})$ and expected feasibility holds, **(3)** disjoint positive-mass events $\mathcal{S}_{\text{low}}, \mathcal{S}_{\text{high}}$ ($p_{\text{low}}, p_{\text{high}} > 0$) have conflicting threshold bounds $0 < \tau_{\text{low}} < \tau_{\text{high}}$ with uniform KKT margin $\varepsilon > 0$ ($\lambda > \tau_{\text{low}} \implies \Delta_{\text{Lag}} \ge \varepsilon$ on $\mathcal{S}_{\text{low}}$; $\lambda < \tau_{\text{high}} \implies \Delta_{\text{Lag}} \ge \varepsilon$ on $\mathcal{S}_{\text{high}}$), and **(4)** $\lambda_t \perp x_t$ i.i.d. Then for any static $\lambda \ge 0$ or online causal scalar $\lambda_t$ with marginal law $\bar{\nu}$ and $\tau \in [\tau_{\text{low}}, \tau_{\text{high}})$:
  $$Q^*(b) - \frac{1}{T}\sum_{t=1}^T \mathbb{E}[q_{m_{\text{uncal}}(x_t;\lambda_t)}(x_t)] \ge \varepsilon\bigl[p_{\text{low}}\bar{\nu}((\tau,\infty)) + p_{\text{high}}\bar{\nu}([0,\tau])\bigr] \ge \min(p_{\text{low}}, p_{\text{high}})\,\varepsilon > 0.$$
  *Why scoping is mandatory:* Heterogeneous ratios $\rho_m(x)$ alone do **not** force regret (`c1` has `0.0` regret, [`counterexamples.md#L26-L37`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md#L26-L37)), and when $\hat{q} \neq q$, `C_hat` can beat `TrueC` via error cancellation (`c4`).

---

## 4. Zero-Switch Polytope (`Obs 2`) & Second-Order Regret (`MECH-01`, `MECH-05`)

### 4.1 Zero-Switch Polytope $\mathcal{P}^\circ$ ([`mathematical_derivations.md#L92-L101`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L92-L101))
Let $m^* \in \arg\max_m (\hat{q}_{t,m} - \tilde{\lambda}\hat{c}_{t,m})$ with margin $\mu_m(x_t; \tilde{\lambda}) := (\hat{q}_{t,m^*} - \hat{q}_{t,m}) - \tilde{\lambda}(\hat{c}_{t,m^*} - \hat{c}_{t,m}) \ge 0$. For $\tilde{c}_{t,m} = r_m \hat{c}_{t,m}$, $\kappa := \tilde{\lambda}/\lambda$, and $u_m := r_m/\kappa$:
$$\bigl(\hat{q}_{t,m^*} - \lambda\tilde{c}_{t,m^*}\bigr) - \bigl(\hat{q}_{t,m} - \lambda\tilde{c}_{t,m}\bigr) = \mu_m(x_t; \tilde{\lambda}) - \tilde{\lambda}\bigl[(u_{m^*} - 1)\hat{c}_{t,m^*} - (u_m - 1)\hat{c}_{t,m}\bigr].$$
1. **Polytope Definition:** Unique $m^*$ ($\mu_m > 0$) is preserved iff $u \in \mathcal{P}^\circ(x_t; \tilde{\lambda}) := \{u \in \mathbb{R}_{++}^M : (u_{m^*} - 1)\hat{c}_{t,m^*} - (u_m - 1)\hat{c}_{t,m} < \mu_m(x_t; \tilde{\lambda})/\tilde{\lambda}\ \forall m \neq m^*\}$.
2. **Minimax Dispersion Bound:** With $\kappa_{\text{opt}} = (r_{\min} + r_{\max})/2$ and $\Delta_\delta = \ln(r_{\max}/r_{\min})$, zero switches occur whenever $\tanh(\Delta_\delta/2) < \min_{m \neq m^*} \frac{\mu_m(x_t; \kappa_{\text{opt}}\lambda)}{\kappa_{\text{opt}}\lambda(\hat{c}_{t,m^*} + \hat{c}_{t,m})}$.
3. **Closed-Loop Trajectory Invariance:** If $r_t \in \mathcal{P}^\circ(x_t; \lambda_t)$ and $E_t^{\text{cal}} = E_t^{\text{uncal}}$ at every $t$, then $m_t^{\text{cal}} \equiv m_t^{\text{uncal}}$ and $\lambda_t^{\text{cal}} \equiv \lambda_t^{\text{uncal}}$ bit-for-bit ($\Delta Q = 0$), verified across all `76` zero-switch runs in `X4` (`e06_zero_switch_max_abs_dq = 0.0`).

### 4.2 Second-Order Regret & Why `Platt`/`Isotonic` Fail (`#L103-L111`)
For $u_m = q_m - \lambda c_m$, $\varepsilon_m = \hat{u}_m - u_m$, and boundary $\mathcal{B}_{ij} = \{x : u_i(x) - u_j(x) = 0\}$, the coarea integral scales quadratically (matching Hu, Kallus, & Mao 2022 *Management Science*, $\alpha = 1 \implies O(\|E\|_{L_\infty}^2)$):
$$\mathcal{R}_{ij}(\hat{u}) = \frac{1}{2}\int_{\mathcal{B}_{ij}} \frac{(\varepsilon_i(x) - \varepsilon_j(x))^2}{\|\nabla g(x)\|_2}\,p_X(x)\,d\mathcal{H}^{d-1}(x) + O(\|\varepsilon\|_\infty^3).$$
At matched spend with dual variance $\mathrm{Var}(\lambda_t)$:
$$\Delta Q_{\text{matched}} = \Theta\!\left(\bigl(\sigma_q^2 + \lambda^2 \sigma_c^2 - 2\lambda\,\mathrm{Cov}(\varepsilon_q, \varepsilon_c)\bigr) f_g(0)\right) + \frac{1}{2}|C'(\lambda^*)|\,\mathrm{Var}(\lambda_t) + O(\mathbb{E}[|\delta\lambda_t|^3]),$$
capturing the $\lambda\sigma_c$ vs. $\sigma_q$ crossover, error cancellation (`c4`), and Eq. (2) dual-jitter concavity loss (`c5`, Prop. 3(1–2)). Post-hoc `Platt`/`Isotonic` ($\text{REL}_m = 0$) fails (`F-P0-07`: `-0.66` to `-1.43 pp` frozen, `-0.51` to `-0.86 pp` retuned) because nonlinear $f'(\xi) \neq 1$ warps cardinal slopes (`c2`), coarsens $\sigma$-algebras into step plateaus (`c2b`), and leaves cross-model resolution differences $e_i(x) - e_j(x)$ uncontrolled.

---

## 5. Information Tiers, Non-Identifiability Proofs, and `BiCaR-Hier`

1. **Tier Separation ([`tariff_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/tariff_repaired.py), [`mathematical_derivations.md#L117-L126`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mathematical_derivations.md#L117-L126)):**
   - **Tier 1 (`blind_receipt`):** `None`, `EWMA-PM`, `BiCaR-Shared`, `StaticLambda_Safe` — observe only $c_{t, m_t}$ on chosen arm $m_t$.
   - **Tier 2 (`public_tariff`):** `TariffInformed` — $\hat{c}^{\text{tariff}}_{t,m} = n^{\text{in}}_t r^{\text{in}}_{t,m} + \hat{n}^{\text{out}}_{t,m} r^{\text{out}}_{t,m}$ using exact prompt tokens, train-only output-token predictions, and live published rates.
   - **Tier 3 (`[ORACLE]`):** `TrueC` (ex-post cost leakage $c_{t,\cdot}$) and `OfflineLP_TrueCQ_Exact` (clairvoyant batch LP over $(Q_{\text{true}}, C_{\text{true}})$).
2. **Unselected-Arm Zero-KL Equivalence (`MECH-04` / `U50`):** If arm $k$ is never chosen for $t \ge t_0$ under $\mathbb{P}^{(0)}$, silently cutting $c^{(1)}_{t,k} = \alpha c^{(0)}_{t,k}$ ($\alpha \in (0,1)$) keeps $m_t \neq k$ a.s. by induction, forcing $D_{\mathrm{KL}}(\mathbb{P}^{(0)}|_{\mathcal{F}_T} \| \mathbb{P}^{(1)}|_{\mathcal{F}_T}) = 0$.
3. **`BiCaR-Hier` Gauge Null Space & `75/173` Spillover (`MECH-03`):** Adding $(\mu + \delta, \mu_m - \delta)$ leaves $\mu + \mu_m$ identically unchanged (`c6`: `diff = 0.0`). Any positive ridge breaks the gauge, but `BiCaR-Hier`'s asymmetric ridge ($\text{reg}_{\text{sh}}=30, \text{reg}_m=15$) and forgetting ($\gamma_{\text{sh}}=0.992, \gamma_m=0.985$) yield $w^*_{\text{sh},0} = \frac{75}{173}\nu_1\Delta \approx 0.4335\,\nu_1\Delta$, spilling active-arm shocks onto unshocked arms.

---

## 6. Empirical Synthesis (`X4`, `E04b`, `X5`, `E05b`, `E08/E09`)

- **Gate Verdict (`C01` vs. `C02`):** `P1` fails (`verdict = "REGIME_LIMITED_OR_NULL"`). `C01` fails conjunctive confirmation because (i) ID stationary TOST equivalence fails (`+0.1639 pp`, `TOST p = 0.3060` at $T=300$; `-0.2306 pp`, `TOST p = 0.4070` at $T=1000$), (ii) LODO causal hierarchy `Q > eta > cal` fails (`ExtraTrees vs BestSimpleQ = +0.8421 pp`, `p = 0.6377`; `ValTuned vs PD-Base(0.02) = -0.8074 pp`, `p = 0.4769`; `EWMA-PM vs None = +2.8693 pp` mean / `-0.1443 pp` median, `4/11` wins, `p = 0.5771`), and (iii) `RepairedGuard_TrainP99` fails (`11.11%` `>1.05x` breach rate, `max_trace_br = 1.1698` vs `1.0561`). **Thesis primary empirical verdict: `C02_Verified_Null_and_Negative_Result_Compendium`**, supported by verified `C01` invariants:
  - `E06`: `76` zero-switch runs $\implies \max |\Delta Q| = 0.0 \le 10^{-12}$.
  - `Diag 3`: `all_arms_log_mae` (`TariffInformed 0.4937 < EWMA-PM 0.6303 < None 0.7998 < BiCaR-Shared 1.0139`) diverges from on-policy `pd_arms_log_mae` (`EWMA-PM 0.3923 < TariffInformed 0.5538 < BiCaR-Shared 0.6018 < ValTuned|None 1.1807`).
  - `Oracle Output-Token Gap`: `TrueC [ORACLE]` beats `TariffInformed` by `+3.1931 pp` (`8/12` wins, Wilcoxon `p = 0.0210`) in `X4` LODO, and retains `+1.19` to `+2.31 pp` in `E05b` under `iid_noise_sigma_0.5` where Tier-1/Tier-2 calibrators cannot recover ex-post noise.
  - `CPU Footprint` (`E08/E09`): Router step executes in `0.21 ms/query` (`3.83–9.76 ms/query` including TF-IDF/SVD features, `262.79 MB` peak RSS).
