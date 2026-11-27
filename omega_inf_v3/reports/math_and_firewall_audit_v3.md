# Mathematical & Firewall Audit Report (`omega_inf_v3`)

**Auditor:** Subagent W2-3 — Negative-Results & Mathematical Audit Scientist (Division G Roles 35, 36, 37)  
**Audit Date:** `2026-11-26`  
**Inspected Files:**
- [mechanisms_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py) (lines 1–331)
- [router_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py) (lines 1–210)
- [historical_tariffs_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py) (lines 1–145)
- [reference_core_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/reference_core_v3.py) (lines 1–143)
- [test_omega_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py) (lines 1–209)
- [verified_historical_tariffs.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/verified_historical_tariffs.json) (lines 1–418)

---

## 1. Executive Audit Verdict & Independent Test Confirmation

- **Overall Status:** **PASS** across all firewall invariants, causal delay queues, budget-cap bounds, algebraic equivalences, reference-core parity, and historical tariff fidelity, with **5 minor code/edge-case caveats** documented explicitly in Section 5.
- **Independent Pytest Verification:**
  Executed from `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`:
  ```bash
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q omega_inf_v3/tests/test_omega_v3.py
  ```
  **Observed Output:** `20 passed in 9.65s` (exit code `0`). *(Note: invoking bare `pytest` without `python -m` or `PYTHONPATH=.` fails collection with `ModuleNotFoundError: No module named 'src'`.)*

---

## 2. Hard Firewall Audit (0%-Label Track & Zero `Q_true` Contamination)

### 2.1 Entry-Point Hard Guard (`allow_sparse_labels=False`)
- **Implementation:** [router_v3.py:35-44](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L35-L44).
  - Default parameter is `allow_sparse_labels: bool = False` (line 36).
  - Lines 43–44 enforce:
    ```python
    if sparse_q_cal is not None and not allow_sparse_labels:
        raise ValueError("Firewall violation: sparse_q_cal passed with allow_sparse_labels=False.")
    ```
  - Verified by `test_temporal_and_sparse_delay_firewall` ([test_omega_v3.py:110-114](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py#L110-L114)).

### 2.2 Zero `Q_true` / Counterfactual Leakage in the 0%-Label Path
Line-by-line inspection of `run_v3_policy` ([router_v3.py:91-185](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L91-L185)) confirms `Q_true_arr` is read **only** at line 142 (`q_t = float(Q_true_arr[t, m_t])`) **after** arm selection `m_t`:
1. **Metric-Only Accounting (0%-Label Track):** `q_real[t] = q_t` (line 145) and `q_err_cal[t] = abs(q_t - float(q_eff[m_t]))` (line 154) are written strictly to post-hoc return arrays (`q_real`, `q_mae_cal`, `mean_quality`, `id_quality`, `ood_quality`) and never feed back into state.
2. **Cost Calibrators (`cal`):** `cal.predict_log_corr(psi)` (line 100) uses only `psi = [1, X_ctx[t]]`. `cal.update(m_t=m_t, psi=psi, y_r=y_r, t=t, mu_norm=mu_norm)` (line 156) receives **only** `y_r = clip(log(c_t / c_hat_m), -clip_y, clip_y)` for selected arm `m_t` (lines 148–150) and ex-ante margin `mu_norm` (lines 133–138). Zero reads of `Q_true`, `C_true[t, m != m_t]`, or `t' > t`.
3. **Budget Controllers (`step_controller_v3`):** [mechanisms_v3.py:19-39](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L19-L39) and [router_v3.py:176-185](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L176-L185) depend solely on `(lam, c_t, target_b, scale_b, eta, lam_max, lam_floor)` — zero `Q_true` dependency.
4. **Risk Guards (`guard`):** `guard.get_guard_mult()` (line 117) and `guard.update(m_t=m_t, c_t=c_t, c_eff_chosen=c_eff_chosen)` (line 157) read only realized selected-arm cost `c_t` and ex-ante `c_eff_chosen`.
5. **Label-Free Length-Residual Monitor & Calibrator:**
   - `LengthResidMonitor.update` ([mechanisms_v3.py:78-88](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L78-L88)) takes `(m_t, out_tok_t, hat_log_out_t, t)` and computes `lr = log1p(max(out_tok_t, 0.0)) - hat_log_out_t`. Neither `LengthResidMonitor` nor `LengthResidQCal` ([mechanisms_v3.py:91-138](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L91-L138)) accepts `Q_true` or `q_t` in any method signature.
   - `router_v3.py:159-164` passes `out_t = out_tok_true[t, m_t]` (selected arm `m_t` only) and `hat_l_t = hat_log_out_arr[t, m_t]` into `label_free_q_cal.update(...)`.
6. **Automated Firewall Tests:**
   - `test_quality_label_firewall_zero_label_track` ([test_omega_v3.py:49-82](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py#L49-L82)): randomly permutes `Q_true` across all `(3 controllers × 4 cost calibrators = 12)` combinations with `LengthResidQCal` enabled; asserts bit-exact `chosen`, `c_real`, and `qcal.delta_q` (`atol=1e-15`).
   - `test_counterfactual_cost_and_token_firewall` ([test_omega_v3.py:85-105](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py#L85-L105)): multiplies unselected `C_true` by `99x` and unselected `out_tok_true` by `50x`; asserts bit-exact `chosen` and `c_real`.

---

## 3. Causality & Hard-Cap Verification (Sparse Track)

### 3.1 Strict FIFO Delay-Queue Causality (`SparseDelayedQCal`)
- **Queue Enqueue (`record_observation`, [mechanisms_v3.py:195-210](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L195-L210)):**
  - Runs strictly post-selection ([router_v3.py:166-174](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L166-L174)).
  - If `should_request_label(...)` is `True`, appends `(int(t + self.delay), int(m_t), err)` to `self.queue` (a `collections.deque`, line 164), where `err = float(q_true_t) - float(q_hat_t)` (line 207).
  - If `self.delay == 0`, calls `self._reveal_ready(t=t)` post-selection (lines 209–210) so the observation is available at step `t + 1`.
- **Queue Reveal (`reveal_before_step`, [mechanisms_v3.py:172-184](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L172-L184)):**
  - Runs strictly pre-selection at step `t` ([router_v3.py:92-93](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L92-L93)).
  - Pops from the front while `self.queue and self.queue[0][0] <= t` (line 173). Because `self.delay >= 0` is constant across an episode and `t` increments by `1`, reveal timestamps `t + delay` in `self.queue` are monotonically non-decreasing, ensuring FIFO front-popping releases every label at exact step `t_reveal = t_obs + delay` and never earlier.
  - Verified by `test_temporal_and_sparse_delay_firewall` ([test_omega_v3.py:116-144](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py#L116-L144)): corrupting `Q_true[20, :]` under `delay=25` produces zero change in `chosen[:45]` (`t_reveal = 20 + 25 = 45`).

### 3.2 Hard Query-Cap Enforcement (`AlertTriggeredSparseQCal`)
- **Cap Construction ([mechanisms_v3.py:239](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L239)):**
  `self.max_labels = max(1, int(round(float(max_label_frac) * int(stream_T))))`.
- **Hard Guard ([mechanisms_v3.py:257-261](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L257-L261) & `line 206`):**
  - `should_request_label` checks `if self.labels_requested >= self.max_labels: return False` (lines 257–258) *before* returning `True` on `self.burst_rem[m_t] > 0` (lines 259–261).
  - `record_observation` increments `self.labels_requested += 1` (line 206) immediately whenever `should_request_label` returns `True`. Since each step calls `record_observation` at most once and `labels_requested` increments by `1` per `True`, `labels_requested <= max_labels` holds unconditionally as a hard invariant.
  - Verified on `T=5000, max_label_frac=0.01` with a `15x` verbosity shift in `test_a3_dollar_savings_a1_tariffs_and_stability` ([test_omega_v3.py:198-209](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py#L198-L209)): `labels_used <= 50` and `label_rate_realized <= 0.01 + 1e-12`.

---

## 4. Mathematical Verification of Core Properties `(a)`–`(e)`

### (a) `mirror_exp` Lower Floor (`lam_floor = 1e-4 / scale_b`) & Bounded Excursions
- **Equations Implemented:** In [router_v3.py:71-75](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py#L71-L75) and [mechanisms_v3.py:30-38](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L30-L38):
  $$\text{scale}_b = \max(b,\, 10^{-6}), \quad \lambda_{\text{fl}} = \frac{10^{-4}}{\text{scale}_b}, \quad \lambda_{\max} = \frac{100}{\text{scale}_b},$$
  $$\lambda_0 = \text{clip}\!\left(\max(\lambda_{\text{init}},\, \lambda_{\text{fl}}),\, \lambda_{\text{fl}},\, \lambda_{\max}\right), \qquad d_t = \text{clip}\!\left(\frac{c_t - b}{\text{scale}_b},\, -5,\, 5\right),$$
  $$\lambda_{t+1} = \text{clip}\!\left(\max(\lambda_t, \lambda_{\text{fl}}) \cdot \exp(\eta\, d_t),\; \lambda_{\text{fl}},\; \lambda_{\max}\right).$$
- **Proof of Zero-Lock-In Prevention & Bounded Dual Excursions:**
  1. **Zero-Lock-In Prevention:** Pure multiplicative updates $\lambda_{t+1} = \lambda_t \exp(\eta d_t)$ have $0$ as an absorbing fixed point ($0 \cdot \exp(\eta d_t) = 0$) and exhibit underflow/exponential recovery lag if $\lambda_t \to 0^+$ during slack phases ($c_t < b$). Enforcing $\lambda_t \ge \lambda_{\text{fl}} = 10^{-4}/\text{scale}_b > 0$ at initialization (`router_v3.py:75`) and every step (`mechanisms_v3.py:36,38`) guarantees $\lambda_t \in [\lambda_{\text{fl}}, \lambda_{\max}]$, bounding the dynamic range ratio to $\lambda_{\max}/\lambda_{\text{fl}} = 10^6$ (reachable in at most $\lceil \ln(10^6)/(5\eta)\rceil = 56$ saturated steps at $\eta=0.05$).
  2. **Scale-Invariant Single-Step Excursion Bound:** Clipping $d_t \in [-5, 5]$ bounds the per-step multiplicative factor strictly to $[\exp(-5\eta), \exp(5\eta)]$ (for $\eta = 0.05$: $[0.7788, 1.2840]$) regardless of extreme post-call cost outliers ($c_t \gg b$), and clipping $\lambda_{t+1} \le 100/\text{scale}_b$ bounds total dual excursions across all $t$.

### (b) `UnifMult` Exact Reparameterization & `matched_quality_dollar_savings` Monotonicity
- **1. `UnifMult` Algebraic Equivalence:**
  Under `c_adj = (1 + alpha) * c_eff` (`alpha > -1`) with `pd_base` updating on unadjusted realized cost `c_t`:
  - Decision score: $Q_{\text{eff},t,m} - \lambda_t \big((1+\alpha) c_{\text{eff},t,m}\big) = Q_{\text{eff},t,m} - \tilde{\lambda}_t c_{\text{eff},t,m}$, where $\tilde{\lambda}_t := (1+\alpha)\lambda_t$.
  - Dual update (`mechanisms_v3.py:31-33`): multiplying both sides of $\lambda_{t+1} = \text{clip}(\lambda_t + \frac{\eta}{\text{scale}_b}\frac{c_t - b}{\text{scale}_b}, 0, \lambda_{\max})$ by $(1+\alpha)$ yields:
    $$\tilde{\lambda}_{t+1} = \text{clip}\!\left(\tilde{\lambda}_t + \frac{(1+\alpha)\eta}{\text{scale}_b}\frac{c_t - b}{\text{scale}_b},\; 0,\; (1+\alpha)\lambda_{\max}\right), \qquad \tilde{\lambda}_0 = (1+\alpha)\lambda_{\text{init}}.$$
  - Since the reserve guard (`router_v3.py:120`) checks `c_eff * guard_mult <= max_aff * 1.15` using unadjusted `c_eff`, `UnifMult(alpha)` is **mathematically identical** to scaling `(\lambda_{\text{init}}, \eta, \lambda_{\max})` by $(1+\alpha)$. Empirically confirmed in `D3` across `348` dev runs (`max|dQ| = 0.000e+00`, `max|dC| = 0.000e+00`).
- **2. `matched_quality_dollar_savings` Upper-Hull Monotonicity ([mechanisms_v3.py:289-331](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L289-L331)):**
  - `_upper_hull_cost_fn(c, q)` (lines 297–304) sorts `(c, q)` by cost non-decreasing (`c_s[0] <= c_s[1] <= ...`), forms the cumulative quality envelope `q_s = np.maximum.accumulate(q[order])` (monotonically non-decreasing in index), extracts unique sorted quality knots `uniq_q` (`uniq_q[0] < uniq_q[1] < ...`), and sets `min_c[k] = min { c_s[i] : q_s[i] == uniq_q[k] }`.
  - **Monotonicity Proof:** For any $k < k'$, $\text{uniq\_q}[k] < \text{uniq\_q}[k']$. Because `q_s` is non-decreasing in index $i$, every index $i$ in level $k$ satisfies $i < j$ for every index $j$ in level $k'$. Because `c_s` is sorted non-decreasing in index, $c_s[i] \le c_s[j]$ for all such $(i, j)$, so taking minima preserves $\text{min\_c}[k] \le \text{min\_c}[k']$.
  - Because `q1` and `q2` are strictly increasing (`uniq_q`) and `c1`, `c2` are non-decreasing (`min_c`), `np.interp(grid, q1, c1)` and `np.interp(grid, q2, c2)` over `[max(q1[0], q2[0]), min(q1[-1], q2[-1])]` are well-defined, piecewise-linear, monotonically non-decreasing cost-at-quality envelopes. Verified in `test_omega_v3.py:180-184` (`pct_cost_saved == 25.0` exact).

### (c) Proposition 5 Disclaimer for `compute_train_p99_per_model_guard`
- **Code Inspected:** [mechanisms_v3.py:265-286](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L265-L286).
  - Computes empirical `quantile=0.99` on training cost ratios $\text{C\_true\_tr} / \text{C\_hat\_tr}$ per model $m$ (falling back to global quantile `global_q` if `len(col) < min_valid=20`), clipped to `[1.0, 5.0]`.
- **Mathematical Proof of Proposition 5 Limitation:**
  1. **Post-Call Observability Gap:** In `router_v3.py:120,141`, the affordability gate checks `(c_eff * guard_mult) <= max_aff * 1.15` *before* observing the realized post-call bill $c_t = C_{\text{true}}(x_t, m_t)$. Even if only `cheapest_idx` remains affordable (`forced_fb`), the cheapest model itself can produce an unexpected reasoning spike on step $t$ or cumulative spend can exceed $B$ if an accepted mid-tier call realizes $C_{\text{true},t,m_t} \gg \text{mult}_{m_t} \cdot c_{\text{eff},t,m_t}$.
  2. **Distribution Shift & Heavy-Tail Vulnerability:** An empirical $0.99$-quantile on bounded training splits does **not** bound unseen test-stream ratios under (i) heavy-tailed reasoning-token distributions ($P(C_{\text{true}}/\hat{C} > q_{0.99}^{\text{train}}) > 0.01$ or infinite-variance tails), (ii) multiplicative tariff hikes (where $\hat{C}$ lags before calibration catches up, exceeding `max_mult = 5.0` or the static multiplier), or (iii) small-sample estimation error (e.g., `AutoBench-2026-10`, where `TrainP99` cuts `EV4B` `max_br` `1.1080x -> 1.0389x` yet still suffers **`max_br = 1.2883x`** on `EV4A_NonDev35`).

### (d) Exact Algebraic Correspondence: `reference_core_v3.py` vs. `router_v3.py`

| Component | `router_v3.py` / `calibrators_alt.py` / `mechanisms_v3.py` | `reference_core_v3.py` | Correspondence |
|---|---|---|---|
| Design matrix `Psi` | `router_v3.py:49-51`: `[1.0, X_arr]` | `reference_core_v3.py:37`: `np.column_stack([np.ones(T), X_ctx])` | **Exact** |
| Pacer scales & init | `router_v3.py:71-77`: `scale_b = max(b, 1e-6)`, `lam_max = 100/scale_b`, `lam_fl = 1e-4/scale_b` | `reference_core_v3.py:38-41` | **Exact** (for default `lam_floor=None`) |
| `PD-Base` / `EWMA-PM` / `BiCaR-Shared` / `SignRun-EWMA` | `calibrators_alt.py:41-45, 74-88, 96-125, 674-718` | `reference_core_v3.py:72-77, 95-118` (`gamma_pm=0.95, reg_pm=2.0`, `gamma_sh=0.992, reg_sh=30.0, resolve_every=5`, `delta0=0.25, rho_reset=0.25, k_run=4`) | **Exact** |
| Reserve fallback & mask | `router_v3.py:110-126` (`1.15 * max_aff`, fallback `0.5 * c_fallback`) | `reference_core_v3.py:82-88` | **Exact** (when `enforce_reserve_guard=True`) |
| Controller step | `mechanisms_v3.py:30-38` (`pd_base`/`pd_damped`/`mirror_exp`) | `reference_core_v3.py:129-133` | **Exact** |
| Sparse delay queue | `mechanisms_v3.py:172-210` (`gamma_q=0.92, reg_q=2.0, clip_dq=0.40`) | `reference_core_v3.py:62-66, 120-127` | **Exact** (given `sparse_sample_mask`) |
| **Empirical Parity (`test_omega_v3.py:147-176`)** | `run_v3_policy` across 5 `(cost_mode, controller, eta)` tuples | `run_reference_core` | **`chosen` identical; `mean_quality`, `mean_cost`, `std_lambda` within `1e-12`** |

### (e) Historical Tariff Fidelity (`historical_tariffs_v3.py` vs. `verified_historical_tariffs.json`)
- **Zero Invented Rates:** [historical_tariffs_v3.py:15-27](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py#L15-L27) loads all pricing exclusively from `verified_historical_tariffs.json` (`10` audited `verified_price_change_events`, `8` `verified_static_baselines`). Every scenario computes dollar costs directly from true `(in_tok_true / 1e6, out_tok_true / 1e6)` and JSON rates (or verified rate ratios):
  - `SPROUT_Hist_Aug2024_GPT4o_Cut` (lines 50–58) $\leftrightarrow$ `OPENAI_GPT4O_2024_08_06` (`$2.50 / $10.00`).
  - `SPROUT_Hist_Jun2025_o3_Cut80` (lines 60–69) $\leftrightarrow$ `OPENAI_O3_PRICE_CUT_2025_06_10` (`$10/$40 -> $2/$8`, `-80%` ratio applied to `o3-mini`).
  - `Frontier_Hist_DeepSeek_Feb2025_Hike` (lines 71–81) $\leftrightarrow$ `DEEPSEEK_V3_PROMO_END_2025_02_08` (`$0.14/$0.28 -> $0.27/$1.10`).
  - `Frontier_Hist_DeepSeek_Diurnal_OffPeak` (lines 83–100) $\leftrightarrow$ `DEEPSEEK_V3_OFFPEAK_2025_02_26` & `DEEPSEEK_R1_OFFPEAK_2025_02_26` (`100/300` off-peak cycle).
  - `Frontier_Hist_Gemini25Flash_Jun2025_GA` (lines 102–111) $\leftrightarrow$ `GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17` (`$0.15/$0.60` non-thinking $\to$ `$0.30/$2.50`).
  - `Frontier_Hist_DeepSeek_Sep2025_UnifiedCut` (lines 113–122) $\leftrightarrow$ `DEEPSEEK_V3_2_EXP_CUT_2025_09_29` (`$0.56/$1.68 -> $0.28/$0.42`).
  - `MultiProvider_Hist_Combined` (lines 124–140) $\leftrightarrow$ `DEEPSEEK_V3_PROMO_END_2025_02_08`, `DEEPSEEK_V3_2_EXP_CUT_2025_09_29`, `GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17`, `OPENAI_GPT4O_2024_08_06`.

---

## 5. Edge Cases & Minor Implementation Caveats Discovered

1. **`AlertTriggeredSparseQCal` Zero-Fraction & Short-Stream Edge Case ([mechanisms_v3.py:239](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L239)):**
   `max_labels = max(1, int(round(max_label_frac * stream_T)))` forces `max_labels >= 1` even if `max_label_frac = 0.0`, and trusts `stream_T` passed at construction (if `T < stream_T`, `labels_requested / T` can exceed `max_label_frac`). In production callers, pass exact stream length `T` and avoid `max_label_frac=0.0` (use `sparse_q_cal=None` for the 0%-label track).
2. **`SparseDelayedQCal` Monotone-Delay Assumption ([mechanisms_v3.py:173,208](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L173-L208)):**
   `while self.queue and self.queue[0][0] <= t` relies on `self.delay` remaining constant so `t + delay` is monotonically non-decreasing in the `deque`; if variable per-query delays were added later, a min-heap (`heapq`) would be required.
3. **`matched_quality_dollar_savings` Tied-Cost `argsort` Tie-Break ([mechanisms_v3.py:298-304](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L298-L304)):**
   If two points have identical cost `c_a == c_b` and different qualities `q_a < q_b`, `np.argsort(c)` may order `(c_a, q_a)` before `(c_b, q_b)`, retaining `(c_a, q_a)` as an extra knot in `(min_c, uniq_q)` even though `(c_a, q_b)` dominates it at zero extra cost (`np.lexsort((-q, c))` would strip same-cost dominated points cleanly).
4. **`reference_core_v3.py` Fallback `else:` Branches ([reference_core_v3.py:76,132](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/reference_core_v3.py#L76-L132)):**
   Unlike `step_controller_v3` and `build_calibrator` (which raise `ValueError` on unknown names), `run_reference_core` uses `else:` fallbacks that silently treat unknown `controller` as `mirror_exp` and unknown `cost_mode` as un-updated `theta = 0`. Fine for its intended 4 modes / 3 controllers, but callers should not pass unsupported names.
5. **`historical_tariffs_v3.py` Ratio Transfer & Non-Thinking Baseline ([historical_tariffs_v3.py:60-69,106](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py#L60-L106)):**
   `SPROUT_Hist_Jun2025_o3_Cut80` applies the verified `-80%` `o3` cut ratio to `o3-mini` (explicitly tagged `_ratio` in metadata), and `Frontier_Hist_Gemini25Flash_Jun2025_GA` uses `output_non_thinking` (`$0.60/1M`) pre-GA because `Frontier` data does not separate thinking vs. non-thinking output tokens for `gemini-2.5-flash`.
