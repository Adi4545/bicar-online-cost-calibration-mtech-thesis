# Section 11: D3 / B2 Routing-Aware Cost Calibration Investigation (Dev-Only)

**Scientist Role:** Subagent W1-4 — D3 Cost-Bias & D4 Budget-Controller Scientist (`omega_inf_v3`)  
**Source Script:** [exp_d3_d4_cost_bias_and_controller.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d3_d4_cost_bias_and_controller.py)  
**Source Data:** [d3_cost_bias_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d3_cost_bias_dev.csv) (`17,748` rows)

---

## 1. Strict Dev-Only Scope & Methodology

All experiments in this report adhere strictly to the quarantined dev-only boundary (`split_seed = 101` only; splits `{202, 303}` and all sealed holdouts were never accessed):

- **Dev Splits (`4` benchmarks, `split_seed = 101`):**
  1. `SPROUT-o3mini` (`RAGBench` LODO, `T = 1000`, `t_shock = 333`; hike arm: `openai-gpt-4o-mini`, cut arm: `openai-gpt-4o`)
  2. `RouterBench-0shot` (`MBPP` LODO, `T = 1000`, `t_shock = 333`; hike arm: `zero-one-ai/Yi-34B-Chat`, cut arm: `gpt-4-1106-preview`)
  3. `LLMRouterBench-Frontier` (`Dev25` 50/25/25 ID split + `hle` LODO, `T = 800`, `t_shock = 266`; hike arm: `qwen3-235b-a22b-2507`, cut arm: `gpt-5`)
  4. `AutoBench-2026-10` (`Dev25` 50/25/25 fold, `T = 400`, `t_shock = 133`; hike arm: `Deepseek-v4-flash-0731`, cut arm: `Gpt-5.6-luna`)
- **Regimes & Backbones:** `ID`, `LODO` (`pi_ood = 0.40`), `Price_5x`, `Price_Cut025`, and `Combined` (`LODO + 5x`) on SPROUT/RouterBench/Frontier (`5` budgets `bf in {0.05, 0.10, 0.20, 0.35, 0.50}`); `ID`, `Price_5x`, `Price_Cut025` on AutoBench (`4` tight budgets `bf in {0.03, 0.06, 0.10, 0.20}`). Each cell ran `2` stream seeds (`{0, 1}`) across `ridge_dense` and `hgb` offline predictors (`348` streams × `51` D3 configs = `17,748` runs; `36` matched-spend Pareto curves per config).
- **Decision Scoring Inspection:** In [router_v2.py](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v2/src/router_v2.py#L98-L129) and [bicar.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L179-L195), online routing computes `c_eff = C_hat[t] * exp(delta_pred)` and selects `argmax_m (Q_hat[t, m] - lam * c_adj[m])` subject to the ex-ante reserve affordability guard (`c_eff * guard_mult <= 1.15 * max_aff`). In all D3 tests, `c_adj` modifies **only** the decision scoring cost while `cal.update(...)` continues calibrating `C_hat -> C_true` on unadjusted `c_eff`.
- **Evaluation:** Both raw quality (`mean_quality`, `post_quality`) and realized-spend Pareto quality (`matched_spend_pareto_delta` on `mean_cost` $/query curves) are reported, with paired cluster statistics (`n = 36` `(dataset, regime, backbone)` curves) against `PD-Base`, `EWMA-PM`, `SignRun-EWMA`, and `(lambda_0, eta)`-tuned controls.

---

## 2. Mathematical & Empirical Proof: Uniform Multipliers Merely Rescale `(lambda_0, eta, lam_max)`

Consider the uniform multiplier transform `c_adj = (1 + alpha) * c_eff` under the default `pd_base` dual pacer:
1. **Scoring Identity:**
   $$Q_{\text{hat}, t, m} - \lambda_t \big((1 + \alpha) c_{\text{eff}, t, m}\big) = Q_{\text{hat}, t, m} - \tilde{\lambda}_t c_{\text{eff}, t, m}, \qquad \tilde{\lambda}_t := (1 + \alpha)\lambda_t.$$
2. **Dual Update Scaling:** Because the pacer updates $\lambda_t$ from realized cost $c_t - b$,
   $$\tilde{\lambda}_{t+1} = \text{clip}\!\left(\tilde{\lambda}_t + \frac{(1 + \alpha)\eta}{b_{\text{scale}}} \frac{c_t - b}{b_{\text{scale}}},\; 0,\; (1 + \alpha)\lambda_{\max}\right), \qquad \tilde{\lambda}_0 = (1 + \alpha)\lambda_{\text{init}}.$$
   Thus, applying `c_adj = (1 + alpha) * c_eff` (with affordability guard on physical `c_eff`) is **algebraically identical** to keeping `c_adj = c_eff` and scaling `(lambda_init, eta, lam_max)` jointly by `(1 + alpha)`.
3. **Empirical Verification (`max|dQ| = 0.000e+00`, `max|dC| = 0.000e+00`):** Across all `348` dev runs:
   - `EWMA-PM|UnifMult(-0.15)` vs `EWMA-PM|lam_eta_x0.85`: **`max|dQ| = 0.000e+00`**, **`max|dC| = 0.000e+00`**.
   - `EWMA-PM|UnifMult(+0.20)` vs `EWMA-PM|lam_eta_x1.20`: **`max|dQ| = 0.000e+00`**, **`max|dC| = 0.000e+00`**.

| Control Configuration | `mean_q` | `mean_br` | `std_lam` | Pareto vs `PD-Base` (pp) | Pareto vs `EWMA-PM` (pp) | Wins vs `EWMA-PM` | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EWMA-PM` (default `eta=0.02`) | `0.7573` | `0.9470` | `118.69` | `+0.3703` | `0.0000` | *(ref)* | *(ref)* |
| `EWMA-PM|UnifMult(-0.15)` | `0.7584` | `0.9499` | `112.37` | `+0.4560` | `+0.0852` | `26/36` | `0.00384` |
| `EWMA-PM|lam_eta_x0.85` *(exact match)* | `0.7584` | `0.9499` | `95.52` | `+0.4560` | `+0.0852` | `26/36` | `0.00384` |
| `EWMA-PM|UnifMult(+0.10)` | `0.7566` | `0.9449` | `127.14` | `+0.3092` | `-0.0621` | `10/36` | `0.02569` |
| `EWMA-PM|UnifMult(+0.20)` | `0.7565` | `0.9439` | `114.30` | `+0.3034` | `-0.0686` | `10/36` | `0.01364` |
| `EWMA-PM|lam_eta_x1.20` *(exact match)* | `0.7565` | `0.9439` | `137.16` | `+0.3034` | `-0.0686` | `10/36` | `0.01364` |
| `EWMA-PM|UnifMult(+0.30)` | `0.7550` | `0.9420` | `124.12` | `+0.1729` | `-0.2005` | `6/36` | `<0.00001` |
| **`EWMA-PM|eta_0.005`** *(`eta` tuned)* | **`0.7627`** | **`0.9673`** | **`35.75`** | **`+0.7992`** | **`+0.4267`** | **`31/36`** | **`<0.00001`** |
| `EWMA-PM|eta_0.05` *(high `eta`)* | `0.7469` | `0.9304` | `399.59` | `-0.4574` | `-0.8412` | `3/36` | `<0.00001` |

**Key Lesson:** `UnifMult(-0.15)` gains `+0.0852 pp` over default `EWMA-PM` **only** because it implicitly reduces the over-aggressive default step size `eta = 0.02 -> 0.017`, while `UnifMult(+0.10..+0.30)` inflates `eta -> 0.022..0.026` and degrades Pareto quality by `-0.062` to `-0.201 pp`. Directly tuning `eta = 0.005` delivers **`+0.4267 pp`** (`5.0x` larger than `UnifMult(-0.15)`), confirming that uniform cost multipliers add **zero** structural capability beyond `(lambda_0, eta)` scaling.

---

## 3. Master Results Across All 5 D3 Families (`EWMA-PM` & `SignRun-EWMA`)

Matched-spend `mean_cost` Pareto deltas (pp) across all `36` dev `(dataset, regime, backbone)` curves (`n = 348` runs/config):

| Config (`EWMA-PM` base unless noted) | `mean_q` | `mean_br` | `p99_br` | `max_br` | `rec_steps` | Pareto vs `PD-Base` | Pareto vs `EWMA-PM` | Pareto vs `SignRun` | Pareto vs `lam_eta_x1.20` | Wins vs `EWMA-PM` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `PD-Base` | `0.7524` | `0.9454` | `1.0208` | `1.0347` | `308.4` | `0.0000` | `-0.3703` | `-0.3239` | `-0.3034` | `13/36 (0.0028)` |
| `EWMA-PM` | `0.7573` | `0.9470` | `1.0214` | `1.0289` | `182.5` | `+0.3703` | `0.0000` | `+0.0473` | `+0.0686` | *(ref)* |
| `SignRun-EWMA` | `0.7570` | `0.9461` | `1.0143` | `1.0286` | `173.8` | `+0.3239` | `-0.0473` | `0.0000` | `+0.0218` | `14/36 (0.0713)` |
| `EWMA-PM|Convex(0.05)` | `0.7580` | `0.9454` | `1.0160` | `1.0368` | `178.4` | `+0.4226` | `+0.0517` | `+0.0989` | `+0.1204` | `26/36 (0.0326)` |
| **`EWMA-PM|Convex(0.15)`** | **`0.7581`** | `0.9438` | `1.0159` | **`1.0274`** | `180.8` | **`+0.4601`** | **`+0.0875`** | **`+0.1347`** | **`+0.1566`** | **`28/36 (0.00046)`** |
| `EWMA-PM|Convex(0.25)` | `0.7570` | `0.9419` | `1.0169` | `1.0765` | `185.2` | `+0.3743` | `+0.0003` | `+0.0475` | `+0.0695` | `19/36 (0.7178)` |
| `EWMA-PM|ExpStep(0.10)` | `0.7568` | `0.9452` | `1.0200` | `1.0294` | `166.8` | `+0.3093` | `-0.0623` | `-0.0150` | `+0.0065` | `15/36 (0.0411)` |
| `EWMA-PM|ExpStep(0.20)` | `0.7567` | `0.9433` | `1.0165` | `1.0277` | `178.7` | `+0.3086` | `-0.0636` | `-0.0163` | `+0.0052` | `12/36 (0.0192)` |
| `EWMA-PM|ExpStep(0.30)` | `0.7562` | `0.9424` | `1.0170` | `1.0724` | `168.7` | `+0.2618` | `-0.1120` | `-0.0650` | `-0.0431` | `13/36 (0.0109)` |
| `EWMA-PM|CloseCallQGap(0.20)` | `0.7567` | `0.9453` | `1.0175` | `1.0311` | `178.0` | `+0.3129` | `-0.0584` | `-0.0113` | `+0.0101` | `10/36 (0.0069)` |
| `EWMA-PM|CloseCallQGap(0.50)` | `0.7559` | `0.9439` | `1.0206` | `1.1144` | `170.1` | `+0.2385` | `-0.1324` | `-0.0852` | `-0.0636` | `6/36 (0.00004)` |
| `EWMA-PM|CloseCallScore(0.20)` | `0.7568` | `0.9442` | `1.0154` | `1.0381` | `167.0` | `+0.3193` | `-0.0513` | `-0.0043` | `+0.0177` | `13/36 (0.2647)` |
| `EWMA-PM|CloseCallScore(0.50)` | `0.7557` | `0.9422` | `1.0164` | `1.0308` | `161.0` | `+0.2386` | `-0.1349` | `-0.0874` | `-0.0655` | `11/36 (0.0019)` |
| `EWMA-PM|VarInflate(k=0.15)` | `0.7575` | `0.9454` | `1.0209` | `1.0292` | `178.8` | `+0.3820` | `+0.0110` | `+0.0582` | `+0.0797` | `18/36 (0.9875)` |
| `EWMA-PM|VarInflate(k=0.30)` | `0.7562` | `0.9435` | `1.0305` | `1.0809` | `169.3` | `+0.2643` | `-0.1066` | `-0.0601` | `-0.0381` | `10/36 (0.0026)` |
| `EWMA-PM|VarInflate(k=0.50)` | `0.7547` | `0.9419` | `1.0284` | `1.0721` | `147.0` | `+0.1512` | `-0.2212` | `-0.1745` | `-0.1525` | `4/36 (<0.00001)` |
| `EWMA-PM|VarJensen(0.50)` | `0.7552` | `0.9423` | `1.0201` | `1.0337` | `137.4` | `+0.1895` | `-0.1826` | `-0.1360` | `-0.1141` | `6/36 (0.00004)` |
| `EWMA-PM|PressUnif(0.50)` | `0.7574` | `0.9473` | `1.0270` | `1.0376` | `182.9` | `+0.3701` | `-0.0007` | `+0.0466` | `+0.0675` | `15/36 (0.9501)` |
| `EWMA-PM|PressUnif(1.00)` | `0.7569` | `0.9473` | `1.0282` | `1.0376` | `183.4` | `+0.3321` | `-0.0386` | `+0.0087` | `+0.0297` | `12/36 (0.0616)` |
| `EWMA-PM|PressExp(0.50)` | `0.7571` | `0.9471` | `1.0205` | `1.0289` | `185.8` | `+0.3377` | `-0.0331` | `+0.0142` | `+0.0350` | `12/36 (0.0171)` |
| `EWMA-PM|PressExp(1.00)` | `0.7570` | `0.9471` | `1.0214` | `1.0289` | `185.6` | `+0.3322` | `-0.0386` | `+0.0085` | `+0.0295` | `12/36 (0.0342)` |

### `SignRun-EWMA` Counterpart Summary (vs `SignRun-EWMA`, `n = 36` curves)

| Config (`SignRun-EWMA` base) | `mean_q` | `mean_br` | `max_br` | Pareto vs `EWMA-PM` | Pareto vs `SignRun-EWMA` | Wins vs `SignRun` (`p`) |
|---|---:|---:|---:|---:|---:|---|
| `SignRun-EWMA` | `0.7570` | `0.9461` | `1.0286` | `-0.0473` | `0.0000` | *(ref)* |
| `SignRun-EWMA|UnifMult(-0.15)` | `0.7580` | `0.9494` | `1.0376` | `+0.0620` | `+0.1092` | `24/36 (0.0015)` |
| `SignRun-EWMA|Convex(0.05)` | `0.7575` | `0.9453` | `1.0214` | `+0.0092` | `+0.0565` | `26/36 (0.0060)` |
| **`SignRun-EWMA|Convex(0.15)`** | `0.7575` | `0.9441` | `1.0715` | `+0.0259` | **`+0.0730`** | **`26/36 (0.0047)`** |
| `SignRun-EWMA|ExpStep(0.20)` | `0.7570` | `0.9428` | `1.0306` | `-0.0367` | `+0.0104` | `17/36 (0.9000)` |
| `SignRun-EWMA|PressUnif(0.50)` | `0.7573` | `0.9461` | `1.0289` | `-0.0120` | `+0.0352` | `21/36 (0.1361)` |
| `SignRun-EWMA|CloseCallQGap(0.20)` | `0.7563` | `0.9454` | `1.0275` | `-0.0618` | `-0.0144` | `12/36 (0.1574)` |
| `SignRun-EWMA|VarInflate(k=0.15)` | `0.7565` | `0.9450` | `1.0369` | `-0.0607` | `-0.0137` | `16/36 (0.3790)` |
| `SignRun-EWMA|VarInflate(k=0.50)` | `0.7547` | `0.9413` | `1.0700` | `-0.2360` | `-0.1897` | `7/36 (0.00001)` |

---

## 4. Mechanism Breakdown by Dataset, Regime, and Backbone

1. **Why Discontinuous / Multiplicative Penalties (`ExpStep`, `CloseCall`, `VarInflate`, `BudgetPress`) Fail:**
   - **Upper-tier step (`ExpStep`):** Penalizing `c_eff > row_median(c_eff)` by `10%–30%` systematically loses `-0.062` to `-0.112 pp` on `EWMA-PM` (`p <= 0.041`) and is neutral-to-negative on `SignRun-EWMA`. Discontinuously jumping cost at the row median distorts quality-cost trade-offs around mid-tier models (`gpt-4o-mini`, `Yi-34B`, `qwen3-235b`).
   - **Close-call margin inflation (`CloseCallQGap`, `CloseCallScore`):** Inflating costs when `q_gap < 0.05` or `mu_norm < 0.05` loses `-0.051` to `-0.135 pp` (`p <= 0.0069` for `QGap`). Even when predicted `Q_hat` differences are small (`< 0.05`), shifting toward cheaper arms sacrifices real accuracy on boundary queries (`62%–100%` of routing loss already concentrates on boundary queries!) without matching the quality-per-dollar slope of `lam`.
   - **Variance-aware inflation (`VarInflate`, `VarJensen`):** Although `VarInflate(k=0.15)` slightly lowers `log_cost_mae_cal` (`0.4706` vs `0.4733`) and is neutral overall (`+0.0110 pp`, `p = 0.987`, `18/36` wins; `+0.0632 pp` on `ridge_dense` vs `-0.0411 pp` on `hgb`), stronger inflation (`k = 0.30, 0.50` or `0.5 * s2_m`) severely over-penalizes noisy high-value reasoning models (`SPROUT` `-0.364 pp`, `LODO` `-0.357 pp`, `Frontier` `-0.242 pp`), losing `-0.107` to `-0.221 pp` (`p <= 0.0026`) and failing to lower `max_br` (`1.0721`–`1.0809` vs `1.0289`).
   - **Budget-pressure scaling (`PressUnif`, `PressExp`):** Redundant with the dual pacer `lam`, yielding `-0.001` to `-0.039 pp` on `EWMA-PM`.

2. **Why `Convex(0.15)` (`c_adj = c_eff * (c_eff / target_b)^0.15`) Is the Sole D3 Winner at `eta = 0.02` — And Its Orthogonality Check at `eta = 0.005`:**
   - Across all `4` datasets and all `5` regimes at default `eta = 0.02`, `EWMA-PM|Convex(0.15)` achieves **`+0.0875 pp`** (`28/36` wins, Wilcoxon `p = 0.00046`, 95% CI `[+0.0469, +0.1285]`):
     - By dataset: `AutoBench_Dev25` `+0.0551 pp`, `Frontier_Dev25` **`+0.1512 pp`**, `RouterBench` `+0.0740 pp`, `SPROUT` `+0.0567 pp`.
     - By regime: `ID` `+0.0975 pp`, `LODO` `+0.0832 pp`, `Price_5x` `+0.0992 pp`, `Price_Cut025` `+0.0654 pp`, `Combined` `+0.0920 pp`.
     - By backbone: `ridge_dense` `+0.1311 pp`, `hgb` `+0.0438 pp`.
   - **Mechanism & Orthogonality Test:** Notice `EWMA-PM|Convex(0.15)` lowers `mean_lambda` (`133.27` vs `142.54` for `EWMA-PM`) because cheap/mid arms with `c_eff < target_b` receive `(c_eff / target_b)^0.15 < 1.0`, while very expensive tail arms (`c_eff > target_b`) receive `(c_eff / target_b)^0.15 > 1.0`. To test whether `Convex(0.15)` provides genuine curvature beyond controller damping, we evaluated `Convex(0.15)` on top of the tuned controller `EWMA-PM|pd_base(eta=0.005)` across all `36` dev curves:
     - **`eta=0.005 + Convex(0.15)` vs `eta=0.005` alone:** **`+0.0335 pp`** (`23/36` wins, Wilcoxon `p = 0.09276` NS, 95% CI `[-0.0093, +0.0732]`).

---

## 5. Section 11 Verdict

1. **Uniform multipliers (`UnifMult`) are strictly equivalent (`0.000e+00` diff) to `(lambda_0, eta, lam_max)` rescaling.** Any apparent gain from `alpha < 0` is purely a disguised reduction of `eta`.
2. **Discontinuous, margin-based, variance-based, and budget-pressure cost transforms (`ExpStep`, `CloseCall`, `VarInflate`, `BudgetPress`) are falsified** on dev (`-0.22` to `+0.01 pp`, failing Pareto significance).
3. **`Convex(0.15)` is the only statistically significant D3 transform at default `eta = 0.02`** (`+0.0875 pp`, `28/36` wins, `p = 0.00046`), **but its headroom (`+0.088 pp`, shrinking to `+0.034 pp` NS at `eta = 0.005`) is 5x–13x smaller than D4 budget-controller tuning (`+0.427` to `+0.455 pp`)**. Consequently, D3 routing-aware cost bias is a minor secondary refinement compared to fixing the D4 dual controller.
