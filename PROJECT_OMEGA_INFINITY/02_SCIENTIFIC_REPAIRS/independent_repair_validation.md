# Independent Repair Validation Report (Agent A020)

**Verifier:** Agent A020 (Independent repair verification specialist, Department B)
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute` (`git status --short` = `?? PROJECT_OMEGA_INFINITY/`, confirming zero modifications outside `PROJECT_OMEGA_INFINITY/`)
**Environment Observed:** Python `3.11.5` (`macOS-27.2.1-x86_64-i386-64bit`), `numpy==1.24.3`, `scipy==1.11.1`, `pandas==2.0.3`, `scikit-learn==1.3.0`, `statsmodels==0.14.0`, `pyarrow==11.0.0`, `pytest==7.4.0`, `datasets==2.12.0`, `huggingface_hub==0.15.1`, `pyyaml==6.0`, `pypdf==7.1.0`.

---

## 1. Exact `pytest` Commands & Counts Across All 6 Suites

### 1.1 Combined 6-Suite Command
```zsh
cd omega_absolute && pytest -q tests path_b/tests omega_inf_v2/tests omega_inf_v3/tests omega_inf_v4/tests PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests
```
**Observed Output:** `117 passed in 67.14s (0:01:07)` (exit code `0`).

### 1.2 Per-Suite Breakdown
When invoked standalone **without** `PYTHONPATH=.`, `tests`, `path_b/tests`, and `PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests` pass, whereas `omega_inf_v2/tests`, `omega_inf_v3/tests`, and `omega_inf_v4/tests` fail collection with `ModuleNotFoundError: No module named 'src'` (in the combined run, `tests/` adds the repo root to `sys.path` first).

When invoked **with** `PYTHONPATH=.`:
```zsh
cd omega_absolute && for s in tests path_b/tests omega_inf_v2/tests omega_inf_v3/tests omega_inf_v4/tests PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests; do echo "=== $s ==="; PYTHONPATH=. pytest -q "$s"; done
```
| Suite Path | Standalone (no `PYTHONPATH`) | With `PYTHONPATH=.` | Observed Timing |
|---|---:|---:|---:|
| `tests` | `13 passed` | `13 passed` | `5.48s` |
| `path_b/tests` | `6 passed` | `6 passed` | `23.74s` |
| `omega_inf_v2/tests` | `1 error` (`No module named 'src'`) | `26 passed` | `23.33s` |
| `omega_inf_v3/tests` | `1 error` (`No module named 'src'`) | `20 passed` | `2.25s` |
| `omega_inf_v4/tests` | `1 error` (`No module named 'src'`) | `45 passed` | `5.98s` |
| `PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/tests` | `7 passed` | `7 passed` | `3.14s` |
| **Total** | **—** | **117 passed** | **63.92s sum (`67.14s` combined)** |

---

## 2. `X1` LP + Guard Quantitative Diff vs `omega_inf_v4/results/causal_bottleneck_v4.csv`

Sources compared on exact merge key `["dataset", "fold", "regime", "T", "backbone", "budget_frac"]` (`460` rows per method):
- `PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_lp_repair_results.csv` (`1840` rows across `4` methods)
- `PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_guard_repair_results.csv` (`920` rows across `2` methods)
- `PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json` (`runtime_sec=968.63`)
- `omega_inf_v4/results/causal_bottleneck_v4.csv` (`12880` rows across `28` methods)

### 2.1 Offline LP Oracle Diff (`460` rows per method)
In `X1`, `444/460` rows have `all_feasible=True` (`n_feasible=3/3` seeds) and `16/460` rows are infeasible—all in `xRouteBench-MemoryTS | timeseries | LODO_timeseries`:
- `12` rows (`budget_frac` in `{0.05, 0.10, 0.20}` across `T in {300, 1000}` and `backbone in {ridge_dense, hgb}`): `n_feasible=0/3` (`NaN` LP outcomes).
- `4` rows (`budget_frac=0.35` across `T in {300, 1000}` and `backbone in {ridge_dense, hgb}`): `n_feasible=2/3` (`all_feasible=False`; finite mean computed over the 2 feasible seeds).

| Method Pair (`X1` vs `v4`) | `v4` `>1.00005` / `>1.05` | `v4` Max Mean BR / Max Trace BR | `X1` Feasible (`n=444`) `>1.000001` | `X1` Max Mean BR / Max Trace BR | `X1 - v4` Mean `dq` (Feasible) | `X1 - v4` Mean `dc` (Feasible) |
|---|---:|---:|---:|---:|---:|---:|
| `OfflineLP_TrueCQ_Exact` vs `OfflineLP_TrueCQ` | `168` / `146` | `6.3557` / `11.5134` | `0` / `0` | `1.000000000000178` / `1.000000000000250` | `-0.000008` | `-0.001259` |
| `OfflineLP_BestTrainQ_TrueC_Fixed` vs `OfflineLP_BestTrainQ_TrueC` | `32` / `12` | `1.5101` / `1.5321` | `0` / `0` | `0.999747` / `0.999998` | `-0.000126` | `-0.000016` |
| `OfflineLP_EQProxy_TrueC_Fixed` vs `OfflineLP_EQProxy_TrueC` | `42` / `12` | `1.5101` / `1.5321` | `0` / `0` | `0.999449` / `0.999995` | `-0.000189` | `-0.000019` |
| `OfflineLP_OldQ_TrueC_Fixed` vs `OfflineLP_OldQ_TrueC` | `41` / `12` | `1.5101` / `1.5321` | `0` / `0` | `0.999775` / `0.999997` | `+0.007689` | `-0.000060` |

**Notable Verified Shift (`OfflineLP_OldQ_TrueC_Fixed`):** On `LLMRouterBench-Frontier | simpleqa | LODO_simpleqa | ridge_dense`, `v4` `OfflineLP_OldQ_TrueC` had `mean_quality=0.1380..0.1630` and `budget_ratio=0.1087..0.7271`. Fixing cost tie-breaking (`eval_threshold_policy_cost_tiebreak`) changes tied OOD `Ridge` decisions from arm 0 to the cheapest tied model, shifting quality to `0.4953..0.5107` (`dq` up to `+0.368333` at `T=1000, bf=0.50`) and `budget_ratio` to `0.0029..0.0193`. Also verified: `OfflineLP_TrueCQ_Exact` is identical (`max |diff| = 0.0`) across `ridge_dense` and `hgb` rows.

### 2.2 Repaired Reserve Guard Diff vs `v4` Causal Controllers
| Policy | Subset (`n`) | Mean Quality | Mean BR | Max Mean BR | Max Trace BR | Rows Mean BR `>1.05` | Rows Max BR `>1.05` | Mean `fb_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4 EWMA_OldQ_OldCtrl` | All (`460`) | `0.57265` | `0.9341` | `1.9294` | `3.0773` | `41` | `73` | `0.03751` |
| `v4 EWMA_OldQ_Fixed002Ctrl` | All (`460`) | `0.57884` | `0.9480` | `1.7320` | `3.0745` | `50` | `81` | `0.04816` |
| `v4 EWMA_BestTrainQ_TunedCtrl` | All (`460`) | `0.60076` | `0.9615` | `1.6582` | `2.3927` | `46` | `78` | `0.04043` |
| `RepairedGuard_NoP99` (`X1`) | All (`460`) | `0.60182` | `0.9539` | `1.6784` | `2.7779` | `31` | `64` | `0.03261` |
| `RepairedGuard_TrainP99` (`X1`) | All (`460`) | `0.60192` | `0.9472` | `1.5755` | `2.7779` | `25` | `50` | `0.02830` |
| `v4 EWMA_BestTrainQ_TunedCtrl` | Feasible (`444`) | `0.60387` | `0.9499` | `1.6582` | `2.3927` | `34` | `65` | `0.02353` |
| `RepairedGuard_NoP99` (`X1`) | Feasible (`444`) | `0.60498` | `0.9418` | `1.6784` | `2.7779` | `18` | `50` | `0.02139` |
| `RepairedGuard_TrainP99` (`X1`) | Feasible (`444`) | `0.60508` | `0.9350` | `1.5755` | `2.7779` | `12` | `36` | `0.01691` |
| `RepairedGuard_TrainP99` (`X1`) | Infeasible (`16`) | `—` | `1.2879` | `1.5247` | `1.5435` | `13` | `14` | `0.34431` |

- `RepairedGuard_TrainP99` vs `v4 EWMA_BestTrainQ_TunedCtrl` (`460` rows): `mean_quality` `+0.00115`, `mean_br` `-0.01429`, `pct_gt_105` `6.30%` (`3.60%` on feasible `444`), and rows with `mean_br > 1.05` fall from `46` (`34` feasible) to `25` (`12` feasible).
- **Hard-cap falsification confirmed:** On `R2-Bench-RouterArena | MMLUPro | LODO_MMLUPro_5x | T=300 | bf=0.05` (where `hike_arm` incurs a `5x` shock at `t=100`), `RepairedGuard_NoP99` reaches `mean_br=1.6784` and `RepairedGuard_TrainP99` reaches `mean_br=1.5755`, both with `max_trace_br=2.7779` (`ridge_dense`, `3/3` LP-feasible). Causal routing cannot bound post-decision realized shocks/heavy tails without provider `max_tokens`.

---

## 3. Adversarial Python Counterexamples & Edge Cases Verified by A020

1. **`static_lambda_repaired.py` (`max_breakpoints=2000` pocket miss):**
   - Executed `calibrate_static_lambda_safe` on `N=5000, M=3` with `4999` dummy breakpoints (`ct=1.0`) outside `(0.30001, 0.30002)` and row `4999` having a feasible pocket `(0.30001, 0.30002)` (`ct=1.0`, outside `ct=100000.0`) at `target_budget=2.0`.
   - Observed return: `{'lambda': 0.0, 'feasible': False, 'val_pred_quality': 0.39782099, 'val_realized_cost': 20.9998, 'n_candidates_tested': 2401, 'n_feasible': 0}` — **contradicting** the docstring guarantee that a validation-feasible candidate is always returned if one exists on support.
   - Executed `ch = [[3e-16, 2e-16, 1e-16]]`: `abs(dc) > 1e-15` dropped all breakpoints and returned `feasible=False` (`val_realized_cost=10.0`).
   - Executed `lam_max=-1.0`: returned negative `lambda=-1.0`.

2. **`router_repaired.py` (Input validation, numerical stiffness, and switch logger):**
   - `NaN` in `C_h`: `np.any(C_h <= 0.0)` did **not** raise `ValueError`; `PerModelEWMA.update` propagated `NaN` (`RuntimeWarning: invalid value encountered in divide`), returning `mean_cost=0.2, br=1.3333333333333335`.
   - Both-in-fallback switch misclassification: On `q=[[0.9,0.5],[0.9,0.5]]`, `ch=[[1,2],[1,2]]`, `ct=[[100,0.5],[100,0.5]]`, `target=0.01`, `reg_pm=0.0`, `prior_c_min=1.0`, observed `fallback_rate=1.0`, `total_switch_rate=0.5`, `fb_switch_rate=0.0`, `elig_switch_rate=0.0`, `score_switch_rate=0.5` (a fallback-arm change misattributed to `score_switches`).
   - Boundary crashes/explosions: `T=0` raised `IndexError`; `target_avg_budget=0.0` returned `br=499999999999999.94`; `target_avg_budget=1e200` raised `OverflowError`; `calibrator_mode="typo_mode"` silently disabled calibration (`cal=None`).

3. **`lp_oracle_repaired.py` (Scale, empty inputs, and Stage 2 check):**
   - Tested `500` random tied/scaled (`q ~ [1e4, 1e6], c ~ [1e-3, 1e3]`) instances: `0/500` Stage 2 HiGHS failures, and `0/200` suboptimal Stage 2 costs vs `tol=1e-9` (confirming practical stability on tested distributions, though `res2.success` fallback at `L107` remains unflagged in code).
   - `NaN` in `c` and `T=0` raised raw `ValueError` inside `scipy.optimize.linprog` rather than clean module guards.

4. **`stats_repaired.py` (Sign test, constant inputs, zero-cost support, empty dict):**
   - `cluster_and_family_inference(np.zeros(6), ["F1","F1","F2","F2","F3","F3"])`: returned `wins=0`, `sign_p=0.03125` (false `p < 0.05` on all-zero differences), `wilcoxon_p=nan`, `tost_p=nan`, `equivalent_at_005=False`.
   - `cluster_and_family_inference(np.full(6, 0.05), ...)`: returned `wins=6`, `sign_p=0.03125`, `wilcoxon_p=nan`, `tost_p=nan`, `equivalent_at_005=False`.
   - `common_interval_multi_contrast({"A": ([0, 1e-15], [0.1, 0.2]), "B": ([0, 1e-15], [0.2, 0.3])})`: returned `supported=True, lo=0.0, hi=1e-15, span_frac=1.0`.
   - `common_interval_multi_contrast({})`: raised `ValueError: max() arg is an empty sequence`.

5. **`tariff_repaired.py` (Unvalidated negative/`NaN` inputs):**
   - `compute_public_tariff_informed_cost([[-100.0]], [[np.nan]], [[1.0]], [[2.0]])` returned `[[nan]]` without error, and has no Tier 1/Tier 3 or snapshot-mix checks.
