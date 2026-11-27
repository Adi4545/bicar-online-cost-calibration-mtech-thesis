# Clean-Room Reproduction Report (`omega_inf_v4`)

**Auditor:** `@verifier-leak` (Independent Critic — Div G Roles 20, 36, 37, 38, 39a)  
**Reproduction Harness:** [reproduce_v4.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/reproduce_v4.py)  
**Execution Command:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 omega_inf_v4/experiments/reproduce_v4.py
```

---

## 1. Clean-Room Verification Summary

**Verdict:** **PASS** (`exit code 0`, wall time **`178.3s`**, overall **`max|diff| = 2.842e-14 <= 1e-12`**).

| Stage | Target / Scope | Slice Size | Observed `max\|diff\|` | Status |
|---|---|---|---:|:---:|
| `[1/6]` | [artifact_manifest_v4.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/config/artifact_manifest_v4.json) SHA-256 & byte lengths | `46/46` tracked v4 artifacts | Exact (`0` mismatches) | **PASS** |
| `[2/6]` | Cross-module parity ([consolidated_router.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/consolidated_router.py) vs [minimal_reference_v4.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/minimal_reference_v4.py) vs [horizon_pacing.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/controllers/horizon_pacing.py)) on real `400`-step `R2-Bench` stream (`6` controllers × `4` calibrators) | `24` controller-calibrator traces (`4` trajectories + `mean_quality` + `mean_cost` + `std_lambda` + `fallback_rate`) | **`2.842e-14`** | **PASS** |
| `[3/6]` | [controller_horizon_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/controller_horizon_dev.csv) (`SPROUT`, `RouterBench` `split_seed=101`, `T in {300, 1000}`, `b_frac in {0.05, 0.20, 0.50}`, `3` calibrators × `2` controllers) | `72` rows | **`0.000e+00`** | **PASS** |
| `[4/6]` | [factorial_2x3_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/factorial_2x3_eval.csv) (`RouterBench:ID`, `SPROUT:LODO_RAGBench`, `Frontier:A1_Historical_S1`, `T in {300, 1000}`, `b_frac in {0.05, 0.20, 0.50}`, including `TariffInformed`) | `90` rows | **`0.000e+00`** | **PASS** |
| `[5/6]` | [quality_tournament_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_dev.csv) (`SPROUT:Dev_ID`) & [quality_tournament_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/quality_tournament_eval.csv) (`SPROUT:LODO_RAGBench`, `R2-Bench:LODO_math`, `RouterBench:Eval_ID`) across top predictors & calibrators | `47 × 5`-pt curves (`235` Pareto/MSE/ECE/LogLoss/PairInv checks) | **`3.553e-15`** | **PASS** |
| `[6a/6]` | [probe_adaptation_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_dev.csv) (`SPROUT:Dev_ID` `k*` sweep) & [probe_adaptation_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_eval.csv) (`SPROUT:LODO_RAGBench`, `Frontier:simpleqa` sampling + `R2-Bench:LODO_math` `z_ood_trigger`) | `9` multi-metric checks (Pareto, net Pareto, `q_mse`, `probe_inf_usd`, `n_prompts`, `trig_rate`) | **`2.220e-14`** | **PASS** |
| `[6b/6]` | [causal_bottleneck_v4.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/causal_bottleneck_v4.csv) (`SPROUT-o3mini:LODO_RAGBench`, `T in {300, 1000}`, `b_frac in {0.05, 0.20, 0.50}`, all `9` methods incl. `EQ_Proxy` & `OfflineLP`) | `54` rows | **`0.000e+00`** | **PASS** |

---

## 2. Pytest & Repository Hygiene Verification

- **All 5 Pytest Suites:**
  - Command: `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests path_b/tests omega_inf_v2/tests omega_inf_v3/tests omega_inf_v4/tests`
  - Observed result: **`110 passed in 39.42s`** (`65` legacy `v1`–`v3` tests + `45` `omega_inf_v4` tests).
- **External File Isolation (`git diff --name-only`):** `0` modified tracked files outside `omega_inf_v4/`.
- **Owned Audit Deliverables Written by `@verifier-leak`:**
  1. [reproduce_v4.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/reproduce_v4.py)
  2. [information_leakage_and_math_audit_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/information_leakage_and_math_audit_v4.md)
  3. [statistical_verification_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/statistical_verification_v4.md)
  4. [clean_room_reproduction_v4.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/clean_room_reproduction_v4.md)

---

## 3. Exact Raw Console Output (`reproduce_v4.py`)

```text
[1/6] Manifest SHA-256 verified: 46/46 files match.
[2/6] Real-stream cross-module parity (consolidated vs minimal_ref vs horizon_pacing): max|diff|=2.842e-14
[3/6] controller_horizon_dev.csv stratified slice (72 rows): max|diff|=0.000e+00
[4/6] factorial_2x3_eval.csv stratified slice (90 rows): max|diff|=0.000e+00
[5/6] quality_tournament_{dev,eval}.csv stratified slices (47 x 5-pt curves): max|diff|=3.553e-15
[6a/6] probe_adaptation_{dev,eval}.csv stratified slices (9 checks): max|diff|=2.220e-14
[6b/6] causal_bottleneck_v4.csv stratified slice (54 rows): max|diff|=0.000e+00

[CLEAN-ROOM REPRODUCTION PASS] All 7 v4 CSVs & 3 modules reproduced cleanly in 178.3s (overall max|diff| = 2.842e-14 <= 1e-12).
```
