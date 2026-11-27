# Independent Clean-Room Reproduction Report (`omega_inf_v3`)

**Auditor:** Subagent W3-1 — Independent Clean-Room Reproduction & Statistical Auditor  
**Audit Date:** `2026-11-26`  
**Reproduction Script:** [reproduce_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/reproduce_v3.py)  
**Lock File:** [frozen_protocol_lock_v3.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/frozen_protocol_lock_v3.json)

---

## 1. Pre-Evaluation SHA-256 Lock Verification (`11/11 PASS`)

All `11` locked files listed in `frozen_protocol_lock_v3.json` matched their pre-evaluation SHA-256 digests on disk (`11/11 PASS`):

| # | Locked File | Expected & Observed SHA-256 | Status |
|---|---|---|---|
| 1 | [frozen_protocol_v3.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/frozen_protocol_v3.json) | `72e47faac8afbe74f128080c84b8b60d7b4a1279baa6bf3dfbb78b134e1e570e` | **PASS** |
| 2 | [verified_historical_tariffs.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/verified_historical_tariffs.json) | `ba5b1ee4e4b62a5e47332df93e499a4a1ba0f846c8a42bd1f991fdce93967330` | **PASS** |
| 3 | [r2bench_routerarena_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/r2bench_routerarena_compact.parquet) | `2a83b63849ccc9a3728b22174486c36e48c4b9f4f564287dfb2cb904f910cff0` | **PASS** |
| 4 | [xroutebench_memory_ts_compact.parquet](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/data/xroutebench_memory_ts_compact.parquet) | `9c61ab8e60d6a13a79f2db4a2786fd6ca361ca8672985080fc802e5b086ce9b1` | **PASS** |
| 5 | [__init__.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/__init__.py) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | **PASS** |
| 6 | [fresh_loaders_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/fresh_loaders_v3.py) | `7297b9ffaef8bd2b5dcf25d84ae03941e2f833a99a4259649960295253a53b64` | **PASS** |
| 7 | [historical_tariffs_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/historical_tariffs_v3.py) | `f0c5b5a9384b081227d265e1479e7873e58997210a50ca08a04715bc2e99e17a` | **PASS** |
| 8 | [mechanisms_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py) | `3fb40029bfbd0c75c075e78fa0be702d38309de82cd539f21bdf3fe95c517020` | **PASS** |
| 9 | [reference_core_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/reference_core_v3.py) | `e8b72c2449344d6711946db86527d276e79bcdcf1a554a7756893e8bb4e2889a` | **PASS** |
| 10 | [router_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/router_v3.py) | `a714e2f2206ba6a655e0de15004447a735b1f21c0769043ea66f470b3ba9b9fc` | **PASS** |
| 11 | [test_omega_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/tests/test_omega_v3.py) | `14542c41e20f8eaae442ca1274ae9ec6ca50479a7dbcd8292133dfef7c0cdbb4` | **PASS** |

---

## 2. Repository Isolation Check

Command executed from `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`:
```bash
git diff --name-only main -- ':!path_b/' ':!omega_inf_v2/' ':!omega_inf_v3/'
```
**Result:** Empty output (`0` files modified outside `path_b/`, `omega_inf_v2/`, and `omega_inf_v3/`).

---

## 3. Clean-Room Stratified End-to-End Reproduction (`reproduce_v3.py`)

[reproduce_v3.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/reproduce_v3.py) independently loads the raw Parquets/datasets, reconstructs splits, fits `PromptFeaturizer` + `ExAnteRoutingPredictors` (`ridge_dense`, `hgb`) + train-only `hat_log_out` / `TrainP99`, builds historical tariff and shock streams via `omega_inf_v3/src/`, and runs `run_v3_policy` across a deterministic `283`-row stratified subset spanning all `5` suites (`V3-EV1`–`V3-EV5`), asserting `max|diff| <= 1e-12` against the saved rows in `v3_ev{1..5}*.csv`.

**Command Executed:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 omega_inf_v3/experiments/reproduce_v3.py
```

**Observed Output (`283` rows in `136.1s`):**

| Suite | Stratified Coverage | Rows | `max\|Δ mean_quality\|` | `max\|Δ post_quality\|` | `max\|Δ mean_cost\|` | `max\|Δ budget_ratio\|` | `max\|Δ std_lambda\|` | Overall `max\|diff\|` | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `V3-EV1` | `R2-Bench` ID/A1/5x (`ridge_dense`, `hgb`) + LODO `MMLUPro`; `xRouteBench` ID/A1 + LODO `locomo` | 155 | `5.551e-17` | `5.551e-17` | `9.996e-17` | `2.220e-16` | `4.547e-13` | `4.547e-13` | **PASS** |
| `V3-EV2` | `Frontier` A1 (Feb25 Hike, Diurnal) + 2 unpooled LODO (`mmlupro`, `hle`) + `WinoGrande` (ID, 5x) | 26 | `0.000e+00` | `0.000e+00` | `9.975e-17` | `1.110e-16` | `3.553e-15` | `3.553e-15` | **PASS** |
| `V3-EV3` | `SPROUT` `seed=202` (ID, LODO, A1) + `RouterBench` `seed=202` (ID, LODO) + A4 `k=2,5` (`SPROUT`, `Frontier`) | 24 | `0.000e+00` | `0.000e+00` | `9.975e-17` | `1.110e-16` | `3.553e-15` | `3.553e-15` | **PASS** |
| `V3-EV4` | `AutoBench` `Sealed25` (`5x_Deepseek-v4-flash-0731`, `ridge_dense`, `hgb`) + `Frontier Tight` (Natural, 5x) | 48 | `1.110e-16` | `1.110e-16` | `9.996e-17` | `2.220e-16` | `2.842e-14` | `2.842e-14` | **PASS** |
| `V3-EV5` | `C1` silent swaps on `Frontier` (`1_Qual_Down_Len_Up`, `2_Qual_Up_Len_Up_FPTrap`, `5_No_Change_Control`) & `R2-Bench` (`1_Qual_Down_Len_Up`, `3_Qual_Down_Len_Flat_FNTrap`), all 6 C1 methods | 30 | `0.000e+00` | `0.000e+00` | `9.996e-17` | `2.220e-16` | `7.105e-15` | `7.105e-15` | **PASS** |
| **Total** | **All 5 Suites (`V3-EV1`–`V3-EV5`)** | **283** | **`1.110e-16`** | **`1.110e-16`** | **`9.996e-17`** | **`2.220e-16`** | **`4.547e-13`** | **`4.547e-13`** | **PASS** |

---

## 4. Full Pytest Suite Verification (`65 passed`)

**Command Executed:**
```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests path_b/tests omega_inf_v2/tests omega_inf_v3/tests
```
**Observed Output:**
```text
.................................................................        [100%]
65 passed in 53.62s
```
All `65` tests across `tests`, `path_b/tests`, `omega_inf_v2/tests`, and `omega_inf_v3/tests` passed with zero skips and exit code `0`.
