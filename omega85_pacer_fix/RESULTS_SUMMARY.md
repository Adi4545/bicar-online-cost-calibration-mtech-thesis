# Omega 8.5 post-fix and real-price replay — results summary (numbers only)

This file replaces the earlier pre-fix draft. Every number below is computed from the Colab result files named in each section. Nothing is extrapolated or filled in.

## Sources and definitions

**Post-fix simulated-shift run** (pacer units bug fixed; prices still simulated): the post-fix Colab export `curves.csv` (6,490 rows) and the addon outputs `addon_seed_ci.csv`, `addon_matched_spend.csv`, `addon_out.txt` from that run. Scenarios: the seven stationary / ProdMoh / simulated 4×–0.25× shift settings. Seeds 707/808/909; budget fractions 0.10/0.20/0.35/0.50/0.70.

**Real-price replay run** (same pacer fix; OpenRouter price-history replay added): the real-price replay Colab export `curves.csv` (14,740 rows, of which 8,250 are RealReplay rows and 6,490 are a re-run of the seven simulated scenarios) and the addon outputs under `omega_model_search/results/`. Real-replay tables below use only the nine `*_RealReplay_W1/W2/W3` scenarios from this file. The simulated-scenario rows in this run differ slightly from the dedicated post-fix run (different Colab execution); they are not mixed into Section 2.

**Pacer units fix.** Routing choice is `argmax(q_hat - lam * c_adj / bscale)` (equivalently `/b_scale`). The earlier bug used raw USD in the choice rule while the dual update was scaled.

**Windows** (from `omega85_colab_FINAL.ipynb`, `REPLAY_WINDOWS`): W1 = 2025-09-01 to 2025-12-31; W2 = 2026-08-01 to 2026-11-27; W3 = 2026-01-01 to 2026-04-30. The notebook labels W1/W2 as the windows with larger real price moves and W3 as a mild, real control window. Price provenance is in `SOURCES.md`. Scenarios named `*_RealReplay_W*` are **[REAL PRICE-HISTORY REPLAY]**; `*_Stationary`, `*_ProdMoh_Nov2026` and `*_Shift_4x_025x` / `*_Asymmetric_4x_025x` are **[SIMULATED]** (or stationary / recorded DARS prices).

**Definitions.** Quality is in points (pp). `budget_ratio` = realised spend / budget (1.0 = on budget). `overrun` = share of runs with spend > 1.05× budget. Replicate = seed after averaging datasets and budget fractions; for LODO, replicate = held-out domain (n shown). CI = 95% t-interval; with n=3 seeds the interval is wide. Matched spend = quality gap (policy minus same-model `None`) averaged over the spend range both quality-vs-spend curves share (`np.interp`, 50 points; pairs with <10% shared range are dropped, so n can be < the seed/domain count).

**Worst-case overspend** (ValStacked, used in the LODO headlines) = the maximum, over held-out domains (or DARS datasets) and budget fractions, of the seed-mean `budget_ratio`. For XRB ID there is a single pooled dataset (`all_domains`). For LODO each held-out domain has one seed in these files.

## 1. Headline findings

**Stationary DARS mean budget_ratio (post-fix, ValStacked)** sits at about 0.88: None 0.879 [0.854, 0.904]; EWMA-PM 0.876; TrueC_ORACLE 0.880. ADP-HT is lower at 0.820 [0.799, 0.842] (it underspends).

**Under real prices, calibration does not clearly improve quality at matched spend.** On DARS, XRB ID and XRB LODO, across W1/W2/W3, most ValStacked calibrator-vs-None confidence intervals include 0. Two small exceptions where the CI excludes 0: TrueC_ORACLE on DARS_RealReplay_W3, +0.54 pp [+0.21, +0.86]; EWMA-PM on XRB_ID_RealReplay_W2, +0.16 pp [+0.09, +0.22]. ADP-HT is worse on all three XRB ID real-replay windows (about −1.61, −1.76 and −1.95 pp; all CIs exclude 0). EWMA-PM otherwise tracks None.

**ADP-HT caps LODO worst-case overspend under real prices**, while None does not:

| window (LODO, real replay) | None | EWMA-PM | ADP-HT | TrueC_ORACLE |
|---|---|---|---|---|
| W1 (2025-09-01 to 2025-12-31) | 1.90× | 1.62× | 1.05× | 1.58× |
| W2 (2026-08-01 to 2026-11-27) | 1.82× | 1.59× | 1.03× | 1.55× |
| W3 control (2026-01-01 to 2026-04-30) | 2.62× | 1.53× | 1.12× | 1.38× |

The largest None overspend (2.62×) is in W3, the mild control window, not in W1/W2. That is the evidence that LODO overspend is driven by the cost predictor failing under domain shift, not by price drift. Real price moves are too small to produce a matched-spend quality gain; the simulated 4× / 0.25× shift made the drift effect look larger than the real-price replay supports.

For comparison, the **simulated** LODO 4×–0.25× shift (post-fix run) has a much larger None worst-case: 4.85×, versus ADP-HT 1.81×.

## 2. Post-fix, simulated / stationary scenarios  [SIMULATED]

Source: `user_colab_fixed` (dedicated post-fix Colab run).

### 2a. Mean quality, mean budget_ratio, and worst-case overspend (ValStacked)

| scenario | policy | n | quality [95% CI] | mean budget_ratio [95% CI] | overrun | worst-case overspend | worst cell |
|---|---|---|---|---|---|---|---|
| DARS_Authentic_Stationary | ValStacked|None | 3 | 64.71 [62.70, 66.71] | 0.879 [0.854, 0.904] | 0.133 | 1.07× | gpqa, bf=0.1 |
| DARS_Authentic_Stationary | ValStacked|EWMA-PM | 3 | 64.78 [62.85, 66.70] | 0.876 [0.864, 0.889] | 0.133 | 1.09× | gpqa, bf=0.2 |
| DARS_Authentic_Stationary | ValStacked|ADP-HT | 3 | 63.70 [61.27, 66.13] | 0.820 [0.799, 0.842] | 0.000 | 0.98× | drop-800, bf=0.2 |
| DARS_Authentic_Stationary | ValStacked|TrueC_ORACLE | 3 | 64.95 [63.02, 66.89] | 0.880 [0.865, 0.896] | 0.133 | 1.12× | gpqa, bf=0.1 |
| DARS_ProdMoh_Nov2026 | ValStacked|None | 3 | 64.79 [62.67, 66.91] | 0.871 [0.852, 0.889] | 0.111 | 1.07× | gpqa, bf=0.2 |
| DARS_ProdMoh_Nov2026 | ValStacked|EWMA-PM | 3 | 64.85 [62.64, 67.05] | 0.869 [0.859, 0.878] | 0.133 | 1.09× | gpqa, bf=0.2 |
| DARS_ProdMoh_Nov2026 | ValStacked|ADP-HT | 3 | 63.97 [61.63, 66.31] | 0.817 [0.797, 0.838] | 0.000 | 0.98× | drop-800, bf=0.2 |
| DARS_ProdMoh_Nov2026 | ValStacked|TrueC_ORACLE | 3 | 64.95 [63.27, 66.63] | 0.873 [0.861, 0.885] | 0.133 | 1.12× | gpqa, bf=0.1 |
| DARS_Asymmetric_4x_025x | ValStacked|None | 3 | 60.26 [58.60, 61.92] | 1.348 [1.320, 1.376] | 0.622 | 2.52× | math-500, bf=0.1 |
| DARS_Asymmetric_4x_025x | ValStacked|EWMA-PM | 3 | 62.35 [60.57, 64.14] | 1.109 [1.075, 1.143] | 0.444 | 1.94× | math-500, bf=0.1 |
| DARS_Asymmetric_4x_025x | ValStacked|ADP-HT | 3 | 61.96 [60.26, 63.65] | 1.041 [0.920, 1.162] | 0.356 | 1.85× | gpqa, bf=0.1 |
| DARS_Asymmetric_4x_025x | ValStacked|TrueC_ORACLE | 3 | 65.37 [63.69, 67.06] | 0.886 [0.831, 0.941] | 0.133 | 1.15× | gpqa, bf=0.2 |
| XRB_ID_Stationary | ValStacked|None | 3 | 80.44 [78.58, 82.30] | 1.001 [0.983, 1.020] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_ID_Stationary | ValStacked|EWMA-PM | 3 | 80.45 [78.61, 82.29] | 0.999 [0.986, 1.012] | 0.000 | 1.00× | all_domains, bf=0.35 |
| XRB_ID_Stationary | ValStacked|ADP-HT | 3 | 78.20 [75.95, 80.46] | 0.883 [0.854, 0.911] | 0.000 | 0.97× | all_domains, bf=0.1 |
| XRB_ID_Stationary | ValStacked|TrueC_ORACLE | 3 | 80.45 [78.74, 82.17] | 1.001 [0.980, 1.023] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_ID_Shift_4x_025x | ValStacked|None | 3 | 79.46 [76.87, 82.05] | 0.765 [0.745, 0.785] | 0.133 | 1.06× | all_domains, bf=0.1 |
| XRB_ID_Shift_4x_025x | ValStacked|EWMA-PM | 3 | 80.54 [78.69, 82.40] | 0.750 [0.727, 0.773] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_ID_Shift_4x_025x | ValStacked|ADP-HT | 3 | 80.12 [78.03, 82.20] | 0.721 [0.691, 0.750] | 0.000 | 0.98× | all_domains, bf=0.1 |
| XRB_ID_Shift_4x_025x | ValStacked|TrueC_ORACLE | 3 | 80.96 [79.05, 82.86] | 0.749 [0.724, 0.774] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_LODO_Stationary | ValStacked|None | 13 | 61.75 [42.08, 81.43] | 1.055 [0.946, 1.163] | 0.262 | 1.66× | aime_2020_2024, bf=0.1 |
| XRB_LODO_Stationary | ValStacked|EWMA-PM | 13 | 62.21 [42.36, 82.05] | 1.031 [0.948, 1.114] | 0.262 | 1.60× | aime_2020_2024, bf=0.1 |
| XRB_LODO_Stationary | ValStacked|ADP-HT | 13 | 61.48 [41.67, 81.29] | 0.901 [0.848, 0.954] | 0.000 | 1.03× | commonsense_qa, bf=0.1 |
| XRB_LODO_Stationary | ValStacked|TrueC_ORACLE | 13 | 62.28 [42.36, 82.19] | 1.033 [0.941, 1.125] | 0.246 | 1.58× | aime_2020_2024, bf=0.1 |
| XRB_LODO_Shift_4x_025x | ValStacked|None | 13 | 61.99 [41.95, 82.03] | 0.869 [0.576, 1.163] | 0.200 | 4.85× | gsm8k, bf=0.1 |
| XRB_LODO_Shift_4x_025x | ValStacked|EWMA-PM | 13 | 63.53 [43.36, 83.71] | 0.773 [0.616, 0.930] | 0.138 | 3.03× | gsm8k, bf=0.1 |
| XRB_LODO_Shift_4x_025x | ValStacked|ADP-HT | 13 | 63.53 [44.09, 82.98] | 0.693 [0.602, 0.783] | 0.046 | 1.81× | gsm8k, bf=0.1 |
| XRB_LODO_Shift_4x_025x | ValStacked|TrueC_ORACLE | 13 | 63.75 [43.31, 84.18] | 0.705 [0.639, 0.772] | 0.046 | 1.66× | aime_2020_2024, bf=0.1 |

### 2b. Matched-spend quality gap vs ValStacked|None

| scenario | policy vs ValStacked\|None | n | dq_matched_pp [95% CI] | reps better | spend overlap | dq_same_budget_pp | d_budget_ratio | d_overrun | verdict |
|---|---|---|---|---|---|---|---|---|---|
| DARS_Authentic_Stationary | ValStacked|EWMA-PM | 3 | +0.09 [-0.02, +0.21] | 3/3 | 0.972 | +0.07 | -0.003 | +0.000 | no clear difference |
| DARS_Authentic_Stationary | ValStacked|ADP-HT | 3 | -0.81 [-1.13, -0.48] | 0/3 | 0.890 | -1.01 | -0.059 | -0.133 | worse (CI<0) |
| DARS_Authentic_Stationary | ValStacked|TrueC_ORACLE | 3 | +0.34 [+0.21, +0.47] | 3/3 | 0.964 | +0.25 | +0.001 | +0.000 | better (CI>0) |
| DARS_ProdMoh_Nov2026 | ValStacked|EWMA-PM | 3 | +0.08 [-0.22, +0.38] | 2/3 | 0.971 | +0.06 | -0.002 | +0.022 | no clear difference |
| DARS_ProdMoh_Nov2026 | ValStacked|ADP-HT | 3 | -0.64 [-0.95, -0.33] | 0/3 | 0.900 | -0.82 | -0.053 | -0.111 | worse (CI<0) |
| DARS_ProdMoh_Nov2026 | ValStacked|TrueC_ORACLE | 3 | +0.22 [-0.41, +0.84] | 2/3 | 0.970 | +0.16 | +0.003 | +0.022 | no clear difference |
| DARS_Asymmetric_4x_025x | ValStacked|EWMA-PM | 3 | +7.28 [-0.30, +14.85] | 3/3 | 0.145 | +2.09 | -0.239 | -0.178 | no clear difference |
| DARS_Asymmetric_4x_025x | ValStacked|ADP-HT | 3 | +10.12 [+3.35, +16.90] | 3/3 | 0.096 | +1.70 | -0.307 | -0.267 | better (CI>0) |
| DARS_Asymmetric_4x_025x | ValStacked|TrueC_ORACLE | 3 | +11.36 [-1.98, +24.70] | 3/3 | 0.067 | +5.12 | -0.462 | -0.489 | no clear difference |
| XRB_ID_Stationary | ValStacked|EWMA-PM | 3 | -0.00 [-0.07, +0.06] | 2/3 | 0.995 | +0.01 | -0.003 | +0.000 | no clear difference |
| XRB_ID_Stationary | ValStacked|ADP-HT | 3 | -1.81 [-2.56, -1.05] | 0/3 | 0.748 | -2.24 | -0.119 | +0.000 | worse (CI<0) |
| XRB_ID_Stationary | ValStacked|TrueC_ORACLE | 3 | +0.01 [-0.29, +0.31] | 2/3 | 0.996 | +0.01 | -0.000 | +0.000 | no clear difference |
| XRB_ID_Shift_4x_025x | ValStacked|EWMA-PM | 3 | +2.42 [+0.91, +3.92] | 3/3 | 0.959 | +1.08 | -0.015 | -0.133 | better (CI>0) |
| XRB_ID_Shift_4x_025x | ValStacked|ADP-HT | 3 | +1.91 [+1.03, +2.79] | 3/3 | 0.939 | +0.66 | -0.044 | -0.133 | better (CI>0) |
| XRB_ID_Shift_4x_025x | ValStacked|TrueC_ORACLE | 3 | +3.06 [+1.59, +4.54] | 3/3 | 0.957 | +1.50 | -0.016 | -0.133 | better (CI>0) |
| XRB_LODO_Stationary | ValStacked|EWMA-PM | 13 | +0.51 [-0.70, +1.72] | 6/13 | 0.967 | +0.45 | -0.024 | +0.000 | no clear difference |
| XRB_LODO_Stationary | ValStacked|ADP-HT | 13 | +0.02 [-1.46, +1.50] | 2/13 | 0.791 | -0.28 | -0.154 | -0.262 | no clear difference |
| XRB_LODO_Stationary | ValStacked|TrueC_ORACLE | 13 | +0.62 [-0.54, +1.78] | 8/13 | 0.977 | +0.52 | -0.022 | -0.015 | no clear difference |
| XRB_LODO_Shift_4x_025x | ValStacked|EWMA-PM | 10 | +1.17 [-0.79, +3.13] | 7/10 | 0.685 | +1.54 | -0.096 | -0.062 | no clear difference |
| XRB_LODO_Shift_4x_025x | ValStacked|ADP-HT | 10 | +0.47 [-0.64, +1.58] | 5/10 | 0.641 | +1.54 | -0.176 | -0.154 | no clear difference |
| XRB_LODO_Shift_4x_025x | ValStacked|TrueC_ORACLE | 10 | +1.58 [-0.65, +3.81] | 7/10 | 0.698 | +1.75 | -0.164 | -0.154 | no clear difference |
Notes on the simulated matched-spend table: on DARS Asymmetric 4×–0.25×, ADP-HT is better at matched spend (+10.12 pp, CI excludes 0) but spend overlap is only 0.096, so the interpolation range is thin and the CI is wide. On stationary DARS and stationary XRB ID, ADP-HT is worse at matched spend (it underspends and quality drops). On XRB ID with the simulated shift, all three calibrators beat None at matched spend. On both LODO settings the CIs include 0.

## 3. Real-price replay scenarios  [REAL PRICE-HISTORY REPLAY]

Source: `user_colab_replay`. Windows as in Section 1.

### 3a. Mean quality, mean budget_ratio, and worst-case overspend (ValStacked)

| scenario | policy | n | quality [95% CI] | mean budget_ratio [95% CI] | overrun | worst-case overspend | worst cell |
|---|---|---|---|---|---|---|---|
| DARS_RealReplay_W1 | ValStacked|None | 3 | 63.27 [61.33, 65.21] | 0.976 [0.945, 1.007] | 0.267 | 1.27× | gpqa, bf=0.1 |
| DARS_RealReplay_W1 | ValStacked|EWMA-PM | 3 | 63.41 [61.22, 65.61] | 0.935 [0.908, 0.962] | 0.178 | 1.13× | gpqa, bf=0.2 |
| DARS_RealReplay_W1 | ValStacked|ADP-HT | 3 | 61.86 [59.68, 64.05] | 0.856 [0.830, 0.881] | 0.000 | 0.98× | gpqa, bf=0.1 |
| DARS_RealReplay_W1 | ValStacked|TrueC_ORACLE | 3 | 63.98 [62.02, 65.94] | 0.944 [0.908, 0.980] | 0.200 | 1.17× | gpqa, bf=0.1 |
| DARS_RealReplay_W2 | ValStacked|None | 3 | 64.14 [61.89, 66.39] | 0.923 [0.892, 0.953] | 0.156 | 1.11× | gpqa, bf=0.2 |
| DARS_RealReplay_W2 | ValStacked|EWMA-PM | 3 | 64.26 [62.11, 66.41] | 0.910 [0.885, 0.936] | 0.178 | 1.09× | gpqa, bf=0.1 |
| DARS_RealReplay_W2 | ValStacked|ADP-HT | 3 | 62.92 [60.02, 65.82] | 0.836 [0.815, 0.857] | 0.000 | 0.99× | drop-800, bf=0.1 |
| DARS_RealReplay_W2 | ValStacked|TrueC_ORACLE | 3 | 64.82 [62.25, 67.40] | 0.902 [0.868, 0.936] | 0.133 | 1.12× | gpqa, bf=0.1 |
| DARS_RealReplay_W3 | ValStacked|None | 3 | 64.46 [62.31, 66.61] | 0.889 [0.863, 0.914] | 0.089 | 1.07× | gpqa, bf=0.2 |
| DARS_RealReplay_W3 | ValStacked|EWMA-PM | 3 | 64.46 [62.26, 66.66] | 0.891 [0.865, 0.918] | 0.111 | 1.08× | gpqa, bf=0.2 |
| DARS_RealReplay_W3 | ValStacked|ADP-HT | 3 | 63.41 [60.35, 66.47] | 0.836 [0.823, 0.850] | 0.022 | 1.02× | math-500, bf=0.1 |
| DARS_RealReplay_W3 | ValStacked|TrueC_ORACLE | 3 | 64.79 [62.61, 66.98] | 0.888 [0.862, 0.914] | 0.111 | 1.10× | gpqa, bf=0.1 |
| XRB_ID_RealReplay_W1 | ValStacked|None | 3 | 80.34 [77.91, 82.78] | 0.992 [0.954, 1.031] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W1 | ValStacked|EWMA-PM | 3 | 80.47 [78.65, 82.29] | 0.997 [0.986, 1.007] | 0.000 | 1.01× | all_domains, bf=0.35 |
| XRB_ID_RealReplay_W1 | ValStacked|ADP-HT | 3 | 78.33 [75.90, 80.76] | 0.874 [0.841, 0.907] | 0.000 | 0.96× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W1 | ValStacked|TrueC_ORACLE | 3 | 80.29 [78.00, 82.59] | 0.990 [0.947, 1.034] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_ID_RealReplay_W2 | ValStacked|None | 3 | 80.09 [78.05, 82.12] | 0.999 [0.964, 1.034] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W2 | ValStacked|EWMA-PM | 3 | 80.33 [78.47, 82.18] | 1.002 [0.997, 1.008] | 0.000 | 1.01× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W2 | ValStacked|ADP-HT | 3 | 77.98 [75.54, 80.43] | 0.891 [0.863, 0.920] | 0.000 | 0.97× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W2 | ValStacked|TrueC_ORACLE | 3 | 80.17 [77.86, 82.49] | 0.997 [0.959, 1.035] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_ID_RealReplay_W3 | ValStacked|None | 3 | 80.13 [77.98, 82.29] | 1.003 [0.975, 1.030] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_ID_RealReplay_W3 | ValStacked|EWMA-PM | 3 | 80.29 [78.44, 82.14] | 1.004 [1.003, 1.006] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_ID_RealReplay_W3 | ValStacked|ADP-HT | 3 | 77.93 [75.92, 79.94] | 0.907 [0.880, 0.934] | 0.000 | 0.98× | all_domains, bf=0.1 |
| XRB_ID_RealReplay_W3 | ValStacked|TrueC_ORACLE | 3 | 80.16 [78.09, 82.23] | 0.999 [0.967, 1.032] | 0.000 | 1.01× | all_domains, bf=0.2 |
| XRB_LODO_RealReplay_W1 | ValStacked|None | 13 | 61.85 [42.03, 81.68] | 1.024 [0.899, 1.149] | 0.277 | 1.90× | aime_2020_2024, bf=0.1 |
| XRB_LODO_RealReplay_W1 | ValStacked|EWMA-PM | 13 | 62.43 [42.48, 82.38] | 1.007 [0.892, 1.123] | 0.215 | 1.62× | aime_2020_2024, bf=0.1 |
| XRB_LODO_RealReplay_W1 | ValStacked|ADP-HT | 13 | 61.85 [41.91, 81.79] | 0.872 [0.791, 0.953] | 0.015 | 1.05× | human_eval, bf=0.2 |
| XRB_LODO_RealReplay_W1 | ValStacked|TrueC_ORACLE | 13 | 62.68 [42.61, 82.76] | 0.990 [0.885, 1.095] | 0.185 | 1.58× | aime_2020_2024, bf=0.1 |
| XRB_LODO_RealReplay_W2 | ValStacked|None | 13 | 61.85 [42.12, 81.58] | 1.084 [0.934, 1.233] | 0.462 | 1.82× | gsm8k, bf=0.5 |
| XRB_LODO_RealReplay_W2 | ValStacked|EWMA-PM | 13 | 62.45 [42.49, 82.41] | 1.031 [0.917, 1.145] | 0.338 | 1.59× | aime_2020_2024, bf=0.1 |
| XRB_LODO_RealReplay_W2 | ValStacked|ADP-HT | 13 | 61.44 [41.67, 81.22] | 0.896 [0.822, 0.970] | 0.000 | 1.03× | human_eval, bf=0.2 |
| XRB_LODO_RealReplay_W2 | ValStacked|TrueC_ORACLE | 13 | 62.69 [42.64, 82.74] | 1.009 [0.909, 1.110] | 0.215 | 1.55× | aime_2020_2024, bf=0.1 |
| XRB_LODO_RealReplay_W3 | ValStacked|None | 13 | 61.80 [42.06, 81.54] | 1.095 [0.909, 1.282] | 0.385 | 2.62× | gsm8k, bf=0.1 |
| XRB_LODO_RealReplay_W3 | ValStacked|EWMA-PM | 13 | 62.48 [42.57, 82.38] | 1.034 [0.913, 1.156] | 0.308 | 1.53× | human_eval, bf=0.5 |
| XRB_LODO_RealReplay_W3 | ValStacked|ADP-HT | 13 | 61.72 [41.86, 81.58] | 0.909 [0.829, 0.988] | 0.015 | 1.12× | human_eval, bf=0.1 |
| XRB_LODO_RealReplay_W3 | ValStacked|TrueC_ORACLE | 13 | 62.87 [42.85, 82.89] | 1.005 [0.903, 1.108] | 0.246 | 1.38× | aime_2020_2024, bf=0.1 |

### 3b. Matched-spend quality gap vs ValStacked|None

| scenario | policy vs ValStacked\|None | n | dq_matched_pp [95% CI] | reps better | spend overlap | dq_same_budget_pp | d_budget_ratio | d_overrun | verdict |
|---|---|---|---|---|---|---|---|---|---|
| DARS_RealReplay_W1 | ValStacked|EWMA-PM | 3 | +0.38 [-0.41, +1.17] | 3/3 | 0.933 | +0.14 | -0.041 | -0.089 | no clear difference |
| DARS_RealReplay_W1 | ValStacked|ADP-HT | 3 | -0.88 [-1.83, +0.07] | 0/3 | 0.772 | -1.41 | -0.120 | -0.267 | no clear difference |
| DARS_RealReplay_W1 | ValStacked|TrueC_ORACLE | 3 | +0.80 [-0.03, +1.63] | 3/3 | 0.940 | +0.71 | -0.032 | -0.067 | no clear difference |
| DARS_RealReplay_W2 | ValStacked|EWMA-PM | 3 | +0.21 [-0.72, +1.15] | 2/3 | 0.940 | +0.12 | -0.012 | +0.022 | no clear difference |
| DARS_RealReplay_W2 | ValStacked|ADP-HT | 3 | -0.78 [-2.38, +0.82] | 0/3 | 0.797 | -1.22 | -0.086 | -0.156 | no clear difference |
| DARS_RealReplay_W2 | ValStacked|TrueC_ORACLE | 3 | +0.91 [-0.09, +1.91] | 3/3 | 0.910 | +0.69 | -0.021 | -0.022 | no clear difference |
| DARS_RealReplay_W3 | ValStacked|EWMA-PM | 3 | -0.05 [-0.24, +0.14] | 1/3 | 0.991 | -0.00 | +0.003 | +0.022 | no clear difference |
| DARS_RealReplay_W3 | ValStacked|ADP-HT | 3 | -0.71 [-1.78, +0.37] | 0/3 | 0.892 | -1.05 | -0.052 | -0.067 | no clear difference |
| DARS_RealReplay_W3 | ValStacked|TrueC_ORACLE | 3 | +0.54 [+0.21, +0.86] | 3/3 | 0.981 | +0.33 | -0.001 | +0.022 | better (CI>0) |
| XRB_ID_RealReplay_W1 | ValStacked|EWMA-PM | 3 | +0.13 [-0.44, +0.71] | 2/3 | 0.969 | +0.13 | +0.005 | +0.000 | no clear difference |
| XRB_ID_RealReplay_W1 | ValStacked|ADP-HT | 3 | -1.61 [-2.35, -0.87] | 0/3 | 0.751 | -2.01 | -0.118 | +0.000 | worse (CI<0) |
| XRB_ID_RealReplay_W1 | ValStacked|TrueC_ORACLE | 3 | -0.01 [-0.28, +0.25] | 1/3 | 0.991 | -0.05 | -0.002 | +0.000 | no clear difference |
| XRB_ID_RealReplay_W2 | ValStacked|EWMA-PM | 3 | +0.16 [+0.09, +0.22] | 3/3 | 0.973 | +0.24 | +0.003 | +0.000 | better (CI>0) |
| XRB_ID_RealReplay_W2 | ValStacked|ADP-HT | 3 | -1.76 [-2.65, -0.88] | 0/3 | 0.766 | -2.10 | -0.108 | +0.000 | worse (CI<0) |
| XRB_ID_RealReplay_W2 | ValStacked|TrueC_ORACLE | 3 | +0.05 [-0.30, +0.40] | 2/3 | 0.991 | +0.09 | -0.002 | +0.000 | no clear difference |
| XRB_ID_RealReplay_W3 | ValStacked|EWMA-PM | 3 | +0.15 [-0.13, +0.43] | 3/3 | 0.981 | +0.16 | +0.002 | +0.000 | no clear difference |
| XRB_ID_RealReplay_W3 | ValStacked|ADP-HT | 3 | -1.95 [-3.16, -0.74] | 0/3 | 0.787 | -2.21 | -0.096 | +0.000 | worse (CI<0) |
| XRB_ID_RealReplay_W3 | ValStacked|TrueC_ORACLE | 3 | +0.02 [-0.42, +0.45] | 1/3 | 0.987 | +0.02 | -0.003 | +0.000 | no clear difference |
| XRB_LODO_RealReplay_W1 | ValStacked|EWMA-PM | 13 | +0.69 [-0.56, +1.95] | 7/13 | 0.970 | +0.58 | -0.017 | -0.062 | no clear difference |
| XRB_LODO_RealReplay_W1 | ValStacked|ADP-HT | 13 | +0.21 [-1.18, +1.60] | 4/13 | 0.798 | -0.01 | -0.152 | -0.262 | no clear difference |
| XRB_LODO_RealReplay_W1 | ValStacked|TrueC_ORACLE | 13 | +0.99 [-0.61, +2.58] | 9/13 | 0.970 | +0.83 | -0.034 | -0.092 | no clear difference |
| XRB_LODO_RealReplay_W2 | ValStacked|EWMA-PM | 13 | +0.89 [-0.83, +2.61] | 8/13 | 0.949 | +0.60 | -0.053 | -0.123 | no clear difference |
| XRB_LODO_RealReplay_W2 | ValStacked|ADP-HT | 13 | -0.10 [-1.63, +1.43] | 3/13 | 0.763 | -0.41 | -0.187 | -0.462 | no clear difference |
| XRB_LODO_RealReplay_W2 | ValStacked|TrueC_ORACLE | 13 | +1.13 [-0.70, +2.96] | 10/13 | 0.943 | +0.84 | -0.074 | -0.246 | no clear difference |
| XRB_LODO_RealReplay_W3 | ValStacked|EWMA-PM | 13 | +0.93 [-1.09, +2.95] | 8/13 | 0.938 | +0.68 | -0.061 | -0.077 | no clear difference |
| XRB_LODO_RealReplay_W3 | ValStacked|ADP-HT | 13 | +0.34 [-2.07, +2.75] | 3/13 | 0.773 | -0.08 | -0.186 | -0.369 | no clear difference |
| XRB_LODO_RealReplay_W3 | ValStacked|TrueC_ORACLE | 13 | +1.33 [-1.14, +3.80] | 8/13 | 0.941 | +1.07 | -0.090 | -0.138 | no clear difference |
## 4. What this file is not

This is not a thesis chapter and does not change the official title or synopsis. Raw curves CSVs, `real_price_history.csv`, logs and zip files are not included in the pushed folder; the replay notebook embeds the price table. Novelty literature notes are in `NOTES.md`.
