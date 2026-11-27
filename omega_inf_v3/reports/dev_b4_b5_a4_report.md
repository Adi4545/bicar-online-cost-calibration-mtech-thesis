# Section 13: `B4` Controllers, `A1` Historical Tariffs, `B2` Orthogonality, `B5` TrainP99, & `A4` SignRun Sensitivity (Dev-Only)

**Scientist Role:** Subagent W2-2 — B4 Controller, B5 TrainP99 & A1/A4 Dev Scientist (`omega_inf_v3`)  
**Source Script:** [exp_dev_b4_b5_a4.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_dev_b4_b5_a4.py)  
**Source Data:** [dev_b4_b5_a4.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/dev_b4_b5_a4.csv) (`15,712` rows, `3.96 MB`)  
**Reused Modules:** [mechanisms_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py), [router_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py), [historical_tariffs_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py)

---

## 1. Strict Dev-Only Scope & Quarantine Compliance

All evaluations use **strictly 0% quality labels** (`allow_sparse_labels=False`) and **strictly dev splits (`split_seed = 101` only)**; splits `{202, 303}` and all sealed holdouts (`AutoBench Sealed25`, `Frontier 75%` held-out, `FusionBench PartialTest/ThinkTest`, `r2bench`, `xroutebench`) were never accessed:

- **Benchmarks & Budgets (`2` backbones `ridge_dense` + `hgb`, `2` stream seeds `{0, 1}`):**
  1. `SPROUT-o3mini` (`RAGBench` LODO, `T = 1000`, `bf in {0.05, 0.10, 0.20, 0.35, 0.50}`): `ID`, `LODO`, `Price_5x`, `Price_Cut025`, `Combined_LODO+Price`, plus `A1` replays `SPROUT_Hist_Aug2024_GPT4o_Cut` and `SPROUT_Hist_Jun2025_o3_Cut80` (`140` streams).
  2. `RouterBench-0shot` (`MBPP` LODO, `T = 1000`, `bf in {0.05, 0.10, 0.20, 0.35, 0.50}`): `ID`, `LODO`, `Price_5x`, `Price_Cut025`, `Combined_LODO+Price` (`100` streams).
  3. `LLMRouterBench-Frontier Dev25` (`Dev25` 50/25/25 ID + `hle` LODO, `T = 800`, `bf in {0.05, 0.10, 0.20, 0.35, 0.50}`): `ID`, `LODO`, `Price_5x`, `Price_Cut025`, `Combined_LODO+Price`, plus `A1` replays `Frontier_Hist_DeepSeek_Feb2025_Hike`, `Frontier_Hist_DeepSeek_Diurnal_OffPeak`, `Frontier_Hist_Gemini25Flash_Jun2025_GA`, `Frontier_Hist_DeepSeek_Sep2025_UnifiedCut`, and `MultiProvider_Hist_Combined` (`200` streams; plus `120` tight-budget streams `bf in {0.05, 0.10, 0.15}` for `B5`).
  4. `AutoBench-2026-10 Dev25` (`Dev25` 50/25/25 fold, `T = 400`, tight `bf in {0.03, 0.06, 0.10, 0.20}`): `ID`, `Price_5x`, `Price_Cut025` (`48` streams).

---

## 2. Part 1 (`B4` + `A1`): Historical Tariff Replay & Shock Tournament

We evaluated all `12` minimal pairs of `{PD-Base, EWMA-PM, SignRun-EWMA(k=4), BiCaR-Shared} x {pd_base(eta=0.02), pd_damped(eta=0.005), mirror_exp(eta=0.05)}` across `488` dev streams (`50` Pareto curves = `36` standard + `14` `A1` verified historical tariff curves).

### 2.1 Master Tournament Table (All `50` Dev Curves, `n = 488` streams/config)

| Minimal Pair (`Calibrator \| Controller`) | `mean_q` | `mean_br` | `max_br` | `%>1.05` | `std(lam)` | `rec_steps` | Pareto vs `PD(0.02)` (pp) | Pareto vs `EWMA(0.02)` (pp) | A3 `% Saved` vs `EWMA(0.02)` | A3 `$/1k` Saved vs `EWMA(0.02)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EWMA-PM \| pd_damped(0.005)`** | **`0.7690`** | `0.9684` | `1.0682` | `0.20%` | **`32.13`** | `161.9` | **`+0.8102`** | **`+0.4660`** | **`+14.20%`** | **`+$0.6069`** |
| **`SignRun-EWMA(k=4) \| pd_damped(0.005)`** | `0.7689` | `0.9684` | **`1.0464`** | **`0.00%`** | **`32.15`** | `160.6` | **`+0.7906`** | **`+0.4460`** | **`+13.19%`** | **`+$0.5480`** |
| `BiCaR-Shared \| pd_damped(0.005)` | `0.7665` | `0.9687` | `1.1102` | `0.20%` | `44.58` | `215.3` | `+0.6812` | `+0.3397` | `+9.61%` | `+$0.4250` |
| `PD-Base \| pd_damped(0.005)` | `0.7644` | `0.9659` | `1.0704` | `0.20%` | `57.38` | `214.1` | `+0.4484` | `+0.1069` | `+6.54%` | `+$0.3751` |
| `EWMA-PM \| pd_base(0.02)` *(legacy cal)* | `0.7633` | `0.9464` | `1.0702` | `0.82%` | `114.06` | `138.3` | `+0.3410` | `0.0000` | `0.00%` | `$0.0000` |
| `SignRun-EWMA(k=4) \| pd_base(0.02)` | `0.7630` | `0.9451` | `1.0696` | `0.20%` | `113.57` | **`132.0`** | `+0.2825` | `-0.0589` | `-1.29%` | `-$0.0181` |
| `BiCaR-Shared \| pd_base(0.02)` | `0.7613` | `0.9456` | `1.1658` | `0.61%` | `128.77` | `214.7` | `+0.2046` | `-0.1355` | `-3.74%` | `-$0.0829` |
| `PD-Base \| pd_base(0.02)` *(legacy)* | `0.7592` | `0.9435` | `1.0772` | `0.41%` | `148.57` | `221.2` | `0.0000` | `-0.3410` | `-7.95%` | `-$0.1331` |
| `BiCaR-Shared \| mirror_exp(0.05)` | `0.7522` | `0.9993` | `1.1457` | `3.28%` | `39.06` | `175.8` | `-1.0839` | `-1.4255` | `-76.84%` | `-$2.3081` |
| `EWMA-PM \| mirror_exp(0.05)` | `0.7508` | `0.9994` | `1.1550` | `3.48%` | `17.98` | `123.3` | `-1.2781` | `-1.6205` | `-72.99%` | `-$1.9938` |
| `SignRun-EWMA(k=4) \| mirror_exp(0.05)` | `0.7505` | `1.0003` | `1.2280` | `4.51%` | `17.68` | `119.9` | `-1.3084` | `-1.6516` | `-79.38%` | `-$2.2091` |
| `PD-Base \| mirror_exp(0.05)` | `0.7480` | `0.9989` | `1.1362` | `4.10%` | `53.56` | `172.7` | `-1.4379` | `-1.7798` | `-81.35%` | `-$2.0114` |

### 2.2 Paired Cluster Inference & `A1` Historical Tariff Replay Breakdown

- **All `50` Curves vs `EWMA-PM|pd_base(0.02)`:**
  - `EWMA-PM|pd_damped(0.005)`: **`+0.4660 pp`**, 95% CI `[+0.3765, +0.5552]`, **`45/50` wins**, Wilcoxon `p = 4.011e-9`, sign `p = 4.210e-9`.
  - `SignRun-EWMA(k=4)|pd_damped(0.005)`: **`+0.4460 pp`**, 95% CI `[+0.3529, +0.5396]`, **`44/50` wins**, Wilcoxon `p = 1.130e-8` (vs `EWMA-PM|pd_damped`: `-0.0207 pp`, `20/50` wins, `p = 0.200` NS, while cutting `max_br` from `1.0682 -> 1.0464` and `%>1.05` from `0.20% -> 0.00%`).
  - `BiCaR-Shared|pd_damped(0.005)`: `-0.1103 pp` vs `EWMA-PM|pd_damped` (`20/50` wins, `p = 0.080`), though it dominates **`LODO`** (`+0.9591 pp` vs `EWMA-PM(0.02)`, `+20.60%` A3 savings) and `SPROUT_Hist_Aug2024_GPT4o_Cut` (`+0.9665 pp`).
- **`14` `A1` Verified Historical Tariff Curves (`SPROUT` + `Frontier`):**
  - `EWMA-PM|pd_damped(0.005)` beats `EWMA-PM|pd_base(0.02)` by **`+0.5672 pp`** (`14/14` wins, `p = 1.221e-4`, **`+18.29%` / `+$1.022/1k`** A3 savings, `std(lam): 102.53 -> 23.11`), and `SignRun-EWMA(k=4)|pd_damped(0.005)` achieves **`+0.5602 pp`** (`14/14` wins, `p = 1.221e-4`, **`+16.32%` / `+$0.906/1k`**, `max_br = 1.0192` vs `1.0682`, `0` breaches `>1.05`).

| `A1` Historical Scenario | `EWMA(0.02)` `pp` vs `PD(0.02)` | `EWMA\|damped` `pp` vs `EWMA(0.02)` | `EWMA\|damped` A3 `%` (`$/1k`) | `SignRun\|damped` `pp` vs `EWMA(0.02)` | `BiCaR\|damped` `pp` vs `EWMA(0.02)` | `EWMA\|damped` vs `SignRun\|damped` `rec_steps` |
|---|---:|---:|---:|---:|---:|---|
| `SPROUT_Hist_Aug2024_GPT4o_Cut` | `+0.0472` | `+0.7964` | `+17.13%` (`+$0.215`) | `+0.8487` | **`+0.9665`** | `79.2` vs `79.8` |
| `SPROUT_Hist_Jun2025_o3_Cut80` | `+0.7206` | **`+0.7673`** | `+16.53%` (`+$0.146`) | `+0.7374` | `+0.4967` | `151.0` vs `150.4` |
| `Frontier_Hist_DeepSeek_Feb2025_Hike` | `+0.0154` | `+0.6231` | `+25.10%` (`+$1.894`) | `+0.6314` | **`+0.6999`** | `38.9` vs **`34.6`** *(BiCaR `27.9`)* |
| `Frontier_Hist_DeepSeek_Diurnal_OffPeak` | `+0.1147` | **`+0.4223`** | `+12.19%` (`+$0.855`) | `+0.4147` | `+0.3739` | *(periodic)* |
| `Frontier_Hist_Gemini25Flash_Jun2025_GA` | `+0.3705` | **`+0.3627`** | `+20.68%` (`+$1.494`) | `+0.2644` | `+0.3079` | `55.9` vs `51.3` *(BiCaR `33.3`)* |
| `Frontier_Hist_DeepSeek_Sep2025_UnifiedCut` | `+0.3922` | `+0.4506` | `+18.30%` (`+$1.400`) | **`+0.5667`** | `+0.0947` | `7.6` vs `7.3` |
| `MultiProvider_Hist_Combined` | `+0.2006` | **`+0.5478`** | `+18.12%` (`+$1.148`) | `+0.4583` | `+0.4283` | *(multi-step)* |

### 2.3 Critical Mechanistic Finding: Why `mirror_exp` Collapsed in `router_v3`

Contrary to [d4_budget_controller_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d4_budget_controller_report.md) (where unclipped `mirror_descent_exp(eta=0.05)` gained `+0.4104 pp`), `step_controller_v3` in [mechanisms_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L34-L38) performs `np.clip(diff_norm, -5.0, 5.0)` **before** multiplying by `eta = 0.05` (with `lam_floor = 1e-4 / scale_b`). Under right-skewed heavy-tailed bills (`c_t >> 6 * target_b`), positive spikes are capped at `exp(+0.25) = 1.284x` while cheap steps decay `lam` multiplicatively, creating a **downward drift bias** toward `lam_floor`:
- `mean_lambda` collapses (`5.92` vs `23.35` on `Frontier_Dev25`; `0.92` vs `6.83` on `AutoBench_Dev25`), causing chronic overspending (`mean_br = 1.019` on Frontier, `max_br = 1.228`), **`29.8%` forced reserve-guard fallbacks** on `Frontier_Dev25` (`12.0%` on `AutoBench`, `10.9%` on `SPROUT`), and a **`-1.62` to `-1.78 pp` Pareto collapse** (`0/50` wins vs `pd_damped`).
- Single-stream verification on `Frontier_Dev25` (`ID`, `bf=0.10`, `ridge_dense`, `seed=0`): `router_v3` `mirror_exp` (`clip[-5,5]`, `fl=1e-4/b`) gives `q=0.7550, br=1.0112, fb=7.75%, mean_lam=7.26`, whereas `exp_d3_d4`'s unclipped `mirror_descent_exp` (`fl=1e-3/b`) gives `q=0.7588, br=0.9885, fb=0.00%, mean_lam=11.23`. **Recommendation:** Eliminate `v3` `mirror_exp` (or fix `step_controller_v3` before Stage 4) and advance **`pd_damped(eta=0.005)`** as the sole `B4` winner.

---

## 3. Part 2 (`B2`): Orthogonality Check (`Convex(0.15)`)

We stacked `convex_beta = 0.15` onto `(EWMA-PM + pd_damped(0.005))` and `(SignRun-EWMA(k=4) + mirror_exp(0.05))` across both the `36` standard curves and all `50` dev curves, testing Rule D (`>= +0.05 pp` & Wilcoxon `p < 0.05`):

| Comparison | Scope | Mean Delta (pp) | 95% Bootstrap CI | Wins | Wilcoxon `p` | Perm `p` | Rule D Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **`EWMA-PM\|pd_damped\|Convex(0.15)` vs `EWMA-PM\|pd_damped`** | `STD_36` | `+0.0231` | `[-0.0123, +0.0573]` | `22/36` | `0.1922` | `0.2080` | **FAIL** |
| **`EWMA-PM\|pd_damped\|Convex(0.15)` vs `EWMA-PM\|pd_damped`** | `ALL_50` | `+0.0229` | `[-0.0065, +0.0529]` | `29/50` | `0.1436` | `0.1370` | **FAIL** |
| `SignRun\|mirror_exp\|Convex(0.15)` vs `SignRun\|mirror_exp` | `STD_36` | `+0.2231` | `[+0.1743, +0.2751]` | `35/36` | `2.17e-7` | `5.00e-5` | PASS *(only rescues broken `mirror_exp`)* |
| `SignRun\|mirror_exp\|Convex(0.15)` vs `SignRun\|mirror_exp` | `ALL_50` | `+0.2390` | `[+0.1891, +0.2910]` | `47/50` | `2.51e-9` | `5.00e-5` | PASS *(still `-1.41 pp` behind `pd_damped`)* |

**Verdict:** On the healthy tuned controller (`pd_damped`), `Convex(0.15)` delivers only `+0.023 pp` (`p = 0.144–0.192`), cleanly **failing Rule D**. `B2` (`Convex(0.15)`) should be **cleanly eliminated**.

---

## 4. Part 3 (`B5`): Per-Model vs Global `TrainP99` vs `NoGuard`

Guards were fit strictly on `id_train` (`C_tr` vs `Ch_tr`) ONLY:
- **`AutoBench_Dev25`:** `hgb` `global = 2.7162`, `per_model in [1.7581, 3.6784]` (`med=2.3818`); `ridge_dense` `global = 3.0261`, `per_model in [1.7451, 4.4465]` (`med=2.5506`).
- **`Frontier_Dev25`:** `hgb` `global = 3.2721`, `per_model in [1.5763, 5.0000]` (`med=2.7831`); `ridge_dense` `global = 5.4079`, `per_model in [1.9877, 5.0000]` (`med=4.6746`, `5` models capped at `max_mult = 5.0`).

### 4.1 Tight-Budget Tail & Quality Results (`AutoBench bf in {0.03..0.20}`, `Frontier bf in {0.05,0.10,0.15}`)

Because `mirror_exp` exhibits `12%–28%` forced fallbacks from `clip(-5, 5)`, we report **both** the valid `pd_base + pd_damped` pool and the full `3`-controller pool:

| Dataset (Scope) | Risk Guard | `n` | `mean_q` | `mean_cost` | `mean_br` | `p99_br` | `max_br` | `%>1.05` | `%>1.10` | `fb_rate` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AutoBench_Dev25`** (`pd_base`+`pd_damped`) | `NoGuard` | `192` | `0.92977` | `0.00433` | `0.82704` | `1.00236` | `1.02893` | `0.00%` | `0.00%` | `0.022%` |
| **`AutoBench_Dev25`** (`pd_base`+`pd_damped`) | `TrainP99-Global` | `192` | `0.92995` | `0.00432` | `0.82508` | **`0.98737`** | **`0.99438`** | `0.00%` | `0.00%` | **`0.000%`** |
| **`AutoBench_Dev25`** (`pd_base`+`pd_damped`) | `TrainP99-PerModel` | `192` | `0.92995` | `0.00432` | `0.82482` | **`0.98737`** | **`0.99438`** | `0.00%` | `0.00%` | **`0.000%`** |
| **`AutoBench_Dev25`** (all 3 ctrls) | `NoGuard` / `Global` / `PerModel` | `288` | `0.9285 / .9291 / .9292` | `0.00458` | `0.867 / .866 / .866` | `1.034 / 1.043 / 1.043` | `1.045 / 1.074 / 1.074` | `0.00 / 0.69 / 0.69%` | `0.00%` | `4.06 / 3.23 / 2.92%` |
| **`Frontier_Dev25`** (`pd_base`+`pd_damped`) | `NoGuard` | `480` | `0.68498` | `0.00304` | `0.99646` | `1.06026` | `1.07023` | `1.25%` | `0.00%` | `2.216%` |
| **`Frontier_Dev25`** (`pd_base`+`pd_damped`) | **`TrainP99-Global`** | `480` | **`0.68594`** | `0.00303` | `0.99139` | **`1.02904`** | **`1.04983`** | **`0.00%`** | `0.00%` | **`1.624%`** |
| **`Frontier_Dev25`** (`pd_base`+`pd_damped`) | `TrainP99-PerModel` | `480` | `0.68580` | `0.00303` | `0.99259` | `1.03713` | **`1.04983`** | **`0.00%`** | `0.00%` | `1.641%` |
| **`Frontier_Dev25`** (all 3 ctrls) | `NoGuard` / `Global` / `PerModel` | `720` | `0.6796 / .6803 / .6802` | `0.00307` | `1.007 / 1.003 / 1.005` | `1.097 / 1.091 / 1.113` | `1.228 / 1.228 / 1.228` | `5.83 / 5.14 / 6.25%` | `0.83 / 0.14 / 1.39%` | `10.92 / 10.27 / 10.20%` |

- **Paired Tests (`pd_base` + `pd_damped`):**
  - On `AutoBench_Dev25` (`96` clusters): Both `TrainP99-Global` (`d_max_br = -0.00255, p = 0.0176; d_q = +0.0176 pp, p = 1.33e-4`) and `TrainP99-PerModel` (`d_max_br = -0.00298, p = 0.0012; d_q = +0.0175 pp, p = 4.07e-4`) cut `max_br` below `1.00` (`0.9944`). `PerModel` vs `Global` differs by `-0.00043` `max_br` (`6/96` wins, `p = 0.031`) and `-0.0001 pp` quality (`p = 0.383`).
  - On `Frontier_Dev25` (`240` clusters): Both guards eliminate all `> 1.05` overruns (`1.25% -> 0.00%`, `max_br: 1.0702 -> 1.0498`) and improve quality (`Global +0.0966 pp, p = 4.18e-6`; `PerModel +0.0828 pp, p = 1.23e-5`). However, **`TrainP99-PerModel` slightly underperforms `TrainP99-Global`** on `p99_br` (`1.0371` vs `1.0290`) and `max_br` (`+0.00186` higher, `40/240` wins, `p = 6.07e-4`) because `compute_train_p99_per_model_guard` caps multipliers at `max_mult = 5.0` while `Frontier|ridge_dense` `Global` reaches `5.4079` (and pooled across all 3 controllers, `PerModel` hits `1.39% > 1.10` vs `0.14%` for `Global`).

**Verdict:** Keep **`TrainP99-Global`** as the clean, low-variance tail guard; `TrainP99-PerModel` adds complexity without beating `TrainP99-Global` on dev.

---

## 5. Part 4 (`A4`): `SignRun-EWMA` Run-Length Sensitivity (`k_run in {2, 3, 4, 5, 6}`)

Sweeping `k_run in {2, 3, 4, 5, 6}` against `EWMA-PM` across all `50` dev curves (`ID`, `LODO`, `Price_5x`, `Price_Cut025`, `Combined_LODO+Price`, `A1` Historical Tariffs, `Diurnal`) with `pd_damped(eta=0.005)` (and `pd_base(eta=0.02)`):

| Calibrator (`pd_damped(0.005)`) | `mean_q` | `max_br` | `log_mae` | False Resets (`ID`/`LODO`) | Shock Resets | Shock `rec_steps` | Diurnal `mean_q` (`log_mae`, resets) | Pareto vs `EWMA\|damped` (pp) | A3 `% Saved` vs `EWMA\|damped` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `EWMA-PM` *(ref)* | `0.7690` | `1.0682` | `0.4854` | `0.00` | `0.00` | `161.9` | `0.7508` (`0.5582`, `0.0`) | `0.0000` | `0.00%` |
| `SignRun-EWMA (k=2)` | `0.7681` | `1.0791` | `0.5187` | `114.32` | `140.16` | `176.6` | `0.7488` (`0.5669`, `137.8`) | `-0.0751` | `-2.07%` |
| `SignRun-EWMA (k=3)` | `0.7689` | `1.0705` | `0.5021` | `38.25` | `51.47` | `166.5` | `0.7511` (`0.5606`, `44.9`) | `-0.0196` | `-0.86%` |
| **`SignRun-EWMA (k=4)`** | **`0.7689`** | **`1.0464`** | `0.4916` | `14.35` | `20.38` | `160.6` | `0.7509` (`0.5589`, `17.8`) | `-0.0207` | `-1.54%` |
| `SignRun-EWMA (k=5)` | `0.7689` | `1.0512` | `0.4859` | `5.53` | `8.83` | `159.0` | `0.7507` (`0.5565`, `8.0`) | `-0.0173` | `-1.19%` |
| **`SignRun-EWMA (k=6)`** | **`0.7692`** | `1.0529` | **`0.4851`** | **`2.56`** | **`5.04`** | **`156.6`** | **`0.7512`** (`0.5576`, `3.9`) | **`+0.0128`** | **`+0.22%`** |

- **Under `pd_base(eta=0.02)`:** Same monotonic pattern (`false_resets`: `114.65 -> 38.23 -> 14.15 -> 5.41 -> 2.37`; `Pareto pp` vs `EWMA-PM`: `-0.1407 -> -0.0480 -> -0.0589 -> -0.0206 -> +0.0117`).
- **False-Reset & Robustness Findings:**
  1. `k = 2` triggers `~114` false resets per stationary stream (`ID`/`LODO`), inflating `log_mae` (`0.5187` vs `0.4854`) and losing `-0.075 pp` (`-0.141 pp` under `pd_base`).
  2. **Plateau across `k = 3..5`:** `mean_q` is identical (`0.7689`) across `k in {3, 4, 5}` (`Pareto` within `0.0034 pp`: `-0.0196` to `-0.0173 pp`), confirming `k = 4` sits in a flat plateau (with lowest `max_br = 1.0464`), though `k = 5..6` further cuts false resets (`14.4 -> 5.5 -> 2.6`) and slightly improves `log_mae` (`0.4916 -> 0.4851`), shock recovery (`160.6 -> 156.6`), and A3 savings (`-1.54% -> +0.22%`).

---

## 6. Consolidated Dev Recommendations for Stage 4 Freeze

1. **Promote `pd_damped(eta=0.005)` as primary `B4` controller** (`+0.466 pp` overall, `+0.567 pp` on `A1` historical tariffs, `45/50` wins, `p = 4.01e-9`), paired with **`EWMA-PM`** or **`SignRun-EWMA(k=4..5)`** (lowest `max_br = 1.0464`, `0.00% > 1.05`) and **`BiCaR-Shared`** retained for LODO context-shift regimes.
2. **Eliminate `v3` `mirror_exp`** (as implemented with `clip(diff_norm, -5, 5)` in `mechanisms_v3.py`, which induces `10.9%–29.8%` forced fallbacks and `-1.62 pp` collapse).
3. **Eliminate `B2` (`Convex(0.15)`)** — fails Rule D orthogonality on top of `pd_damped` (`+0.023 pp`, `p = 0.144–0.192`).
4. **Retain `TrainP99-Global` over `TrainP99-PerModel`** — cuts `Frontier` `> 1.05` breaches `1.25% -> 0.00%` and `AutoBench` `max_br` `1.0289 -> 0.9944` without `PerModel`'s cap/variance penalty.
