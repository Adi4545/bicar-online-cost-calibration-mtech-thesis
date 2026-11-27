# Section 12: D4 / B4 Budget Controller Investigation (Dev-Only)

**Scientist Role:** Subagent W1-4 — D3 Cost-Bias & D4 Budget-Controller Scientist (`omega_inf_v3`)  
**Source Script:** [exp_d3_d4_cost_bias_and_controller.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d3_d4_cost_bias_and_controller.py)  
**Source Data:** [d4_controller_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d4_controller_dev.csv) (`20,184` rows)

---

## 1. Strict Dev-Only Scope & Experimental Setup

Holding `Q_hat` and online cost calibration fixed on both **`EWMA-PM`** (primary calibrated router) and **`PD-Base`** (uncalibrated baseline), we swept `29` budget-controller configurations (`58` total configs across `348` dev streams = `20,184` runs, `36` matched-spend Pareto curves per config) strictly on dev `split_seed = 101`:

- **Datasets & Budgets:** `SPROUT-o3mini` (`RAGBench`), `RouterBench-0shot` (`MBPP`), and `LLMRouterBench-Frontier Dev25` (`hle` OOD) across `bf in {0.05, 0.10, 0.20, 0.35, 0.50}`; `AutoBench-2026-10 Dev25` across tight `bf in {0.03, 0.06, 0.10, 0.20}`.
- **Regimes & Backbones:** `ID`, `LODO`, `Price_5x`, `Price_Cut025`, `Combined` (`ID`, `Price_5x`, `Price_Cut025` on AutoBench) × `2` backbones (`ridge_dense`, `hgb`) × `2` seeds (`{0, 1}`).
- **Pacers & Ablations Tested:**
  1. `pd_base` across `eta in {0.002, 0.005, 0.01, 0.02 [default], 0.05, 0.10, 0.20}`
  2. `static_lam` (`lambda_init` from `id_val`, `eta = 0`) and `oracle_static_lam*` (clairvoyant constant `lam*` found via bisection on each stream so `mean_cost <= target_b`)
  3. `ema` (`ema_beta in {0.05, 0.10, 0.25}` at `eta = 0.02`)
  4. `pathwise` (`b_rem = (B - cum_cost)/(T - t)`, exponents `{0.5, 1.0, 1.5}`)
  5. `mirror_descent_exp` (`lam <- clip(lam * exp(eta * (c_t - target_b)/scale_b), lam_min, lam_max)`, `eta in {0.01, 0.02, 0.05, 0.10}`)
  6. `horizon_aware_pd` (updates toward damped remaining budget `b_rem_damped = clip(target_b - (cum_cost - (t+1)*target_b)/(rem_steps + H), 0.25*b, 2.0*b)` with zero selection exponent blow-up; `eta in {0.02, 0.05}`, `H in {25, 50}`)
  7. `lambda_0` sensitivity (`{0.0, 0.5, 1.0, 2.0} * lambda_init`) and warmup gating (`{0, 20, 50}` steps, both `freeze_lam_guard` and `freeze_cal_guard`).

---

## 2. Headline Discovery: Controller Headroom Exceeds Cost-Calibrator Headroom

| Benchmark / Backbone | Cost-Calibrator Headroom (`EWMA-PM - PD-Base` @ `eta=0.02`) | `EWMA-PM` + `pd_base(eta=0.005)` vs `EWMA-PM(0.02)` | `EWMA-PM` + `pd_base(eta=0.002)` vs `EWMA-PM(0.02)` | `EWMA-PM` + `mirror_exp(eta=0.05)` vs `EWMA-PM(0.02)` | `EWMA-PM` + `oracle_static_lam*` vs `EWMA-PM(0.02)` | `PD-Base` + `pd_base(eta=0.005)` vs `PD-Base(0.02)` | `PD-Base` + `mirror_exp(eta=0.05)` vs `PD-Base(0.02)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All (`n = 36` curves)** | **`+0.3703 pp`** | **`+0.4267 pp`** | **`+0.4546 pp`** | **`+0.4104 pp`** | **`+0.5885 pp`** | `+0.3628 pp` | **`+0.4981 pp`** |
| `ridge_dense` (`n = 18`) | `+0.3484 pp` | **`+0.5404 pp`** | **`+0.6680 pp`** | **`+0.5846 pp`** | **`+0.8120 pp`** | `+0.4101 pp` | **`+0.5864 pp`** |
| `hgb` (`n = 18`) | `+0.3921 pp` | **`+0.3129 pp`** | `+0.2411 pp` | `+0.2361 pp` | `+0.3651 pp` | `+0.3154 pp` | `+0.4097 pp` |

**Core Diagnostic Finding:**
- The legacy default `pd_base(eta = 0.02)` used throughout `v1`/`v2` is **4x–10x too aggressive**, inducing severe shadow-price oscillation (`std(lam) = 118.69` on `EWMA-PM`, `165.29` on `PD-Base`) and chronic budget under-utilization (`mean_br = 0.9470` / `0.9454`, leaving `~5.3%` of budget unspent!).
- **Controller headroom (`+0.4267` to `+0.4546 pp` online; `+0.5885 pp` oracle constant `lam*`) exceeds the entire `EWMA-PM - PD-Base` cost-calibrator headroom (`+0.3703 pp`)**—and on `ridge_dense` it is nearly **double** (`+0.6680` vs `+0.3484 pp`).
- Combined `EWMA-PM + pd_base(eta=0.002)` reaches **`+0.8263 pp`** over `PD-Base(eta=0.02)` (`+1.0197 pp` on `ridge_dense`, `+0.6328 pp` on `hgb`), while `EWMA-PM + pd_base(eta=0.005)` reaches **`+0.7992 pp`** (`31/36` wins over `EWMA-PM(eta=0.02)`, `p < 0.00001`).

---

## 3. Master Controller Comparison on `EWMA-PM` (`n = 36` curves, `348` runs/config)

| Controller (`EWMA-PM` fixed) | `mean_q` | `post_q` | `mean_br` | `p99_br` | `max_br` | `std(lam)` | `rec_steps` | `fb_rate` | Pareto vs `EWMA(0.02)` | Pareto vs `PD(0.02)` | Wins vs `EWMA(0.02)` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `oracle_static_lam*` *(clairvoyant)* | `0.7649` | `0.7640` | `0.9833` | `1.0000` | `1.0000` | `0.00` | `224.1` | `0.0082` | `+0.5885` | `+0.9609` | `29/36 (0.00003)` |
| `pd_base(eta=0.002)` | `0.7633` | `0.7612` | `0.9761` | `1.0198` | `1.0314` | `20.49` | `207.6` | `0.0154` | **`+0.4546`** | `+0.8263` | `28/36 (0.00005)` |
| **`pd_base(eta=0.005)`** | `0.7627` | `0.7611` | `0.9673` | `1.0198` | `1.0498` | `35.75` | `206.9` | `0.0070` | **`+0.4267`** | `+0.7992` | **`31/36 (<0.00001)`** |
| **`mirror_exp(eta=0.05)`** | `0.7631` | `0.7610` | `0.9816` | `1.0176` | `1.0561` | `42.18` | `199.4` | `0.0102` | **`+0.4104`** | `+0.7828` | `28/36 (0.00005)` |
| `mirror_exp(eta=0.10)` | `0.7622` | `0.7606` | `0.9806` | `1.0236` | `1.0506` | `214.21` | `209.7` | `0.0064` | `+0.3761` | `+0.7483` | `28/36 (0.00003)` |
| `pd_base(eta=0.01)` | `0.7608` | `0.7591` | `0.9580` | **`1.0145`** | **`1.0206`** | `61.94` | `189.4` | `0.0045` | `+0.2925` | `+0.6651` | `28/36 (0.00001)` |
| `mirror_exp(eta=0.02)` | `0.7618` | `0.7589` | `0.9793` | `1.0216` | `1.0418` | `18.12` | `201.1` | `0.0279` | `+0.2895` | `+0.6607` | `26/36 (0.00757)` |
| `ema(beta=0.05)` | `0.7589` | `0.7577` | `0.9751` | `1.0166` | `1.0308` | `93.92` | `176.0` | `0.0036` | `+0.0927` | `+0.4649` | `25/36 (0.01195)` |
| `mirror_exp(eta=0.01)` | `0.7594` | `0.7554` | `0.9758` | `1.0325` | `1.0426` | `12.56` | `193.7` | `0.0501` | `+0.0847` | `+0.4561` | `22/36 (0.37052)` |
| `ema(beta=0.10)` | `0.7583` | `0.7571` | `0.9699` | `1.0285` | `1.0740` | `101.73` | `170.2` | `0.0041` | `+0.0202` | `+0.3913` | `21/36 (0.51949)` |
| `pd_base(eta=0.02)` *(default)* | `0.7573` | `0.7562` | `0.9470` | `1.0214` | `1.0289` | `118.69` | `182.5` | `0.0051` | `0.0000` | `+0.3703` | *(ref)* |
| `ema(beta=0.25)` | `0.7575` | `0.7562` | `0.9622` | `1.0349` | `1.0986` | `113.11` | `175.1` | `0.0053` | `-0.0186` | `+0.3519` | `16/36 (0.76532)` |
| `horizon_pd(eta=0.02,H=50)` | `0.7572` | `0.7564` | `0.9665` | `1.0176` | `1.0693` | `126.23` | `178.0` | `0.0023` | `-0.0706` | `+0.3000` | `12/36 (0.00657)` |
| `horizon_pd(eta=0.02,H=25)` | `0.7569` | `0.7561` | `0.9689` | `1.0173` | `1.0590` | `129.61` | `180.7` | `0.0027` | `-0.0964` | `+0.2738` | `10/36 (0.00314)` |
| `pathwise(exp=1.0)` | `0.7571` | `0.7564` | `0.9766` | `1.0268` | `1.0530` | `123.57` | `178.5` | `0.0021` | `-0.1026` | `+0.2678` | `10/36 (0.00230)` |
| `pathwise(exp=0.5)` | `0.7570` | `0.7563` | `0.9760` | `1.0195` | `1.0530` | `128.59` | `180.7` | `0.0030` | `-0.1111` | `+0.2590` | `10/36 (0.00058)` |
| `pathwise(exp=1.5)` | `0.7568` | `0.7560` | `0.9773` | `1.0222` | `1.0530` | `130.12` | `177.1` | `0.0030` | `-0.1199` | `+0.2506` | `8/36 (0.00021)` |
| `pd_base(eta=0.05)` | `0.7469` | `0.7463` | `0.9304` | `1.0351` | `1.0810` | `399.59` | `145.5` | `0.0020` | `-0.8412` | `-0.4574` | `3/36 (<0.00001)` |
| `horizon_pd(eta=0.05,H=25)` | `0.7467` | `0.7460` | `0.9630` | `1.0378` | `1.0575` | `444.97` | `141.1` | `0.0029` | `-0.9231` | `-0.5560` | `3/36 (<0.00001)` |
| `pd_base(eta=0.10)` | `0.7324` | `0.7323` | `0.9182` | `1.0334` | `1.1118` | `1116.40` | `120.6` | `0.0033` | `-2.0011` | `-1.6065` | `3/36 (<0.00001)` |
| `static_lam(val)` | `0.7402` | `0.7292` | `0.9626` | `1.0321` | `1.0589` | `0.00` | `156.2` | **`0.1905`** | `-2.0073` | `-1.6354` | `7/36 (<0.00001)` |
| `pd_base(eta=0.20)` | `0.7161` | `0.7161` | `0.9066` | `1.0194` | `1.1051` | `2166.32` | `99.6` | `0.0017` | `-3.3502` | `-2.9450` | `0/36 (<0.00001)` |

---

## 4. Detailed Findings by Controller Axis

### 4.1 `pd_base` Step-Size Sweep (`eta in {0.002..0.20}`) & Oscillation–Adaptation Trade-Off
- Lowering `eta` from `0.02` monotonically crushes dual oscillation (`std(lam)`: `118.69 -> 61.94 -> 35.75 -> 20.49`) and steadily boosts matched-spend Pareto quality (`+0.2925 -> +0.4267 -> +0.4546 pp`).
- Increasing `eta` above `0.02` (`0.05, 0.10, 0.20`) causes violent `lam` oscillation (`std(lam) = 399.6, 1116.4, 2166.3`) and catastrophic quality collapse (`-0.841, -2.001, -3.350 pp`), even though post-hike `shock_recovery_steps` drops (`145.5, 120.6, 99.6` vs `182.5` at `0.02`).
- **Pareto-Optimal Sweet Spot (`eta = 0.005`):** While `eta = 0.002` edges `eta = 0.005` slightly on `ridge_dense` (`+0.668` vs `+0.540 pp`), `eta = 0.005` beats `eta = 0.002` on `hgb` (`+0.313` vs `+0.241 pp`), wins `31/36` curves vs `28/36`, maintains half the forced fallback rate (`0.70%` vs `1.54%`), and still beats `oracle_static_lam*` on `AutoBench_Dev25` (`+0.176` vs `-0.305 pp`). Notably, `pd_base(eta = 0.005)` trades `+24.4` steps of slower post-hike recovery (`206.9` vs `182.5`; specifically `296.5` vs `251.6` on `Price_5x`) for `+0.4267 pp` global Pareto gain.

### 4.2 `static_lam(val)` vs `oracle_static_lam*`: Why Online Pacing Is Mandatory
- Holding validation-calibrated `lambda_init` fixed (`static_lam(val)`, `eta = 0`) fails catastrophically: **`-2.0073 pp`** on `EWMA-PM` (`-1.6354 pp` on `PD-Base`), triggering **`19.05%`** forced reserve-guard fallbacks (`19.66%` on `PD-Base`) whenever LODO or price shocks shift cost distributions away from `id_val`.
- By contrast, the clairvoyant constant `oracle_static_lam*` gains **`+0.5885 pp`** on `EWMA-PM` (`+0.7705 pp` on `PD-Base`), proving that **low-variance dual tracking (`eta -> 0` around the stream's true shadow price) is the theoretical ideal** on stationary/moderate-shift streams (`SPROUT +0.950 pp`, `RouterBench +0.722 pp`, `Frontier +0.629 pp`).
- **Crucial Exception (`AutoBench_Dev25`):** Under heavy-tailed `5x` shocks on short `T = 400` tight budgets (`bf = 0.06`), `EWMA-PM|oracle_static_lam*` loses **`-0.3046 pp`** (`13.02%` forced fallbacks at `bf = 0.06`) because any constant `lam*` chosen for the full stream overspends pre-shock and hits the hard reserve wall post-shock, whereas `EWMA-PM|pd_base(eta=0.002)` adapts smoothly (`+0.2035 pp`, `0.02%` fallbacks)!

### 4.3 `mirror_descent_exp` vs `ema` vs `pathwise` vs `horizon_aware_pd`
- **`mirror_descent_exp` (`eta = 0.05`):** The strongest non-`pd_base` controller (**`+0.4104 pp`**, `28/36` wins, `p = 0.00005`, `std(lam) = 42.18`, `mean_br = 0.9816`, `rec = 199.4` steps), achieving **`+0.5846 pp`** on `ridge_dense` and **`+0.4981 pp`** even on uncalibrated `PD-Base`! Because multiplicative updates scale proportionally to `lam`, `mirror_exp` naturally prevents additive over-shooting at small `lam` (`std(lam)` stays bounded at `42.2`), though at `eta = 0.10` heavy-tail spikes inflate `std(lam)` to `214.21` (`1,043.0` on `PD-Base`).
- **`ema` (`ema_beta = 0.05` at `eta = 0.02`):** Smoothing excess spend with `beta = 0.05` recovers `+0.0927 pp` (`25/36` wins, `p = 0.01195`, `std(lam) = 93.92`, `rec = 176.0`), outperforming `pd_base(eta=0.02)` on both quality and shock recovery (`176.0` vs `182.5` steps) while staying well behind `pd_base(eta=0.005)` (`+0.4267 pp`).
- **`pathwise` (`exp in {0.5, 1.0, 1.5}`) & `horizon_aware_pd` (`H in {25, 50}`):**
  - `pathwise` loses **`-0.103` to `-0.120 pp`** (`p <= 0.0023`) across all three exponents (`0.5, 1.0, 1.5`), increasing `max_br` (`1.0530` vs `1.0289`) and `std(lam)` (`123.6–130.1`).
  - `horizon_aware_pd` (`eta=0.02`) eliminates end-of-stream exponent blow-up and slightly improves over `pathwise` (`-0.0706` at `H=50` vs `-0.1199 pp`), yet still loses significantly to `pd_base(eta=0.02)` (`-0.071` to `-0.096 pp`, `p <= 0.0066`) because targeting cumulative remaining budget `b_rem` chases transient early noise (`std(lam) = 126.2–129.6`, `max_br = 1.059–1.069`).

### 4.4 Initial `lambda_0` Sensitivity & Warmup Gating

| `lambda_0` / Warmup Ablation (`EWMA-PM`, `eta=0.02`) | `mean_q` | `mean_br` | `p99_br` | `max_br` | `std(lam)` | `fb_rate` | Pareto vs `EWMA(0.02)` | Wins (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `lam0_x1.0` *(default)* | `0.7573` | `0.9470` | `1.0214` | `1.0289` | `118.69` | `0.0051` | `0.0000` | *(ref)* |
| `lam0_x0` (`lam_init = 0`) | `0.7568` | `0.9482` | `1.0227` | `1.0831` | `123.93` | `0.0040` | `-0.0311` | `10/36 (0.0218)` |
| `lam0_x0.5` | `0.7573` | `0.9474` | `1.0199` | `1.0295` | `116.99` | `0.0039` | `-0.0114` | `17/36 (0.5736)` |
| `lam0_x2.0` | `0.7572` | `0.9459` | `1.0204` | `1.0339` | `117.03` | `0.0032` | `-0.0110` | `13/36 (0.4265)` |
| `warmup_lam_guard(20)` | `0.7565` | `0.9552` | `1.0424` | `1.1357` | `125.30` | `0.0111` | `-0.0903` | `14/36 (0.1091)` |
| `warmup_lam_guard(50)` | `0.7555` | `0.9621` | `1.0602` | `1.1331` | `121.37` | `0.0236` | `-0.2157` | `13/36 (0.0125)` |
| `warmup_cal_guard(20)` | `0.7560` | `0.9551` | `1.0406` | `1.0847` | `130.66` | `0.0151` | `-0.1354` | `15/36 (0.2580)` |
| `warmup_cal_guard(50)` | `0.7544` | `0.9610` | `1.0276` | `1.0409` | `124.94` | `0.0353` | `-0.3200` | `10/36 (0.0072)` |

- **`lambda_0` Robustness:** At `eta = 0.02`, `0.5 * lambda_init` and `2.0 * lambda_init` are indistinguishable from `1.0 * lambda_init` (`-0.011 pp`, `p >= 0.43`), while cold-starting at `lambda_0 = 0` hurts slightly (`-0.0311 pp`, `p = 0.0218`) and raises `max_br` (`1.0831` vs `1.0289`). Validation initialization `1.0 * lambda_init` is near-optimal.
- **Warmup Gating Is Strictly Harmful:** Freezing `lam`/reserve guard (`warmup_lam_guard`) or freezing `cal` predictions + reserve guard (`warmup_cal_guard`) for `20–50` steps allows uncontrolled early overspending, degrading Pareto quality (`-0.090` to `-0.320 pp`), raising `p99_br` (`1.021 -> 1.060`) and `max_br` (`1.029 -> 1.136`), and inflating late-stream forced fallbacks (`0.51% -> 3.53%`).

---

## 5. Section 12 Verdict

1. **Fixing the budget controller (`pd_base` `eta: 0.02 -> 0.005` or `0.002`, or `mirror_descent_exp` `eta = 0.05`) delivers `+0.41` to `+0.45 pp` matched-spend Pareto gain (`p <= 0.00005`), exceeding the entire `+0.370 pp` `EWMA-PM - PD-Base` cost-calibrator headroom.**
2. **Default `eta = 0.02` suffers from `3.3x–5.8x` excess dual oscillation (`std(lam) = 118.7` vs `20.5–35.8`)**, under-spending budgets by `~5.3%` and masking `~0.43–0.45 pp` of routing quality.
3. **`pd_base(eta = 0.005)` (or `mirror_exp(eta = 0.05)`) is the clean D4 finalist** for prospective testing (`omega_inf_v3`), while `static_lam`, `pathwise`, `horizon_aware_pd`, and `warmup` gating (`20/50`) are cleanly falsified on dev.
