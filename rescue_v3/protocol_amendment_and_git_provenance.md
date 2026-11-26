# Protocol Amendment History, Data Provenance & Git Versioning Audit (Rescue v3.0)

**Divisions:** Division A (Agent 5), Division C (Agents 14, 17, 20)  
**Date:** 2026-11-26  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`

---

## 1. Honest Chronological Protocol & Code Amendment Timeline (`2026-11-26`, `+05:30`)

Every timestamp below was verified directly from local APFS filesystem metadata (`stat`), `state/decision_log.jsonl`, `rescue/prospective_protocol.json`, and experiment execution logs. **No timestamps have been altered or fabricated.**

| Local Time (`+05:30`) | Artifact / Event | Exact Change & Technical Justification | Pre-Run or Post-Result? |
|---|---|---|---|
| `14:07–15:05` | Stage F Pilots (`run_stage_f_pilot.py`, `pilot_bicar_dev.py`) | Falsified `OSPR` & Upper-Convex-Hull pruning; pivoted to `BiCaR`, added `non_ascii_ratio` (`pm_cols=(3,)`), Bounded-Gram Ridge (`reg_sh=30, reg_m=15, gamma_sh=0.992, gamma_m=0.985`), and `eta=0.02`. | Dev Phase (exposed 85% SPROUT / 50% RB -> original Suites 1–4 reclassified **Retrospective Post-Pilot**, NEVER "pre-registered") |
| `15:18:00` | `state/experimental_protocol.json` & `state/hypothesis_registry.json` | Frozen hyperparameters for Retrospective Suites 1–5 (`16,760` runs). | Pre-Retrospective |
| `18:33:48` | `rescue/c2_contamination_and_external_data_report.md` | R02 audited dev-eval reuse and screened raw HuggingFace metadata/cost-span/CV summary stats of `ulab-ai/FusionBench` (`205.3x` span) and `AutoBench-2026-10` (`352.5x` span) for benchmark eligibility. **Zero predictors, routers, or policies were run.** | Screening only (no routing evaluation) |
| `18:49–18:50` | `rescue/acquire_external_benchmarks.py` | Downloaded & SHA-256 verified `autobench_2026_questions.csv`, `autobench_2026_matrix.parquet`, and compacted `fusionbench_compact.parquet` (`6,286` complete prompts × `20` LLMs; verified `0` hash and `0` prefix-200 overlap with SPROUT/RB). | Pre-Lock Data Acquisition |
| **`18:51:11` / `18:51:30`** | **`rescue/prospective_protocol.json` (Initial Lock)** | Locked frozen `BiCaR` & `EWMA-PM` defaults, 8 FusionBench LODO domains, 4 FusionBench shock models, AutoBench 5-split CV, clean holdouts, and simplification trigger. | **Protocol Lock** |
| **`18:53:34`** | **Amendment 1 (`rescue/prospective_protocol.json:81`, +2m04s)** | Updated `small_n_disclosure` from `N=203` to `N=201` because 2 of 203 `autobench_2026_matrix.parquet` complete prompts had `cost <= 0` and were filtered by strict `cost > 0`, matching `answers.parquet`'s 201 positive-cost rows. Zero impact on scientific decisions. | **Pre-Run** (4m41s before launch; zero routing runs existed) |
| `18:54:49` | `rescue/run_rescue_experiments.py` created | Initial runner implementing Rescue Suites 1–5. | **Pre-Run** |
| **`18:57:59`** | **Amendment 2 (`src/data/loaders.py:303`, +6m29s)** | Added `/ 1_000_000.0` micro-dollar-to-USD unit conversion in `load_fusionbench()` after schema inspection revealed `ulab-ai/FusionBench` stores `cost = in_tok*p_in + out_tok*p_out` in micro-dollars (`1.6–4,987.2`), which would have clipped `logC_hat` at `+2.0`. | **Pre-Run** (unit bug fix before launch) |
| **`18:58:03`** | **Amendment 3 (`src/routing/baselines.py:138,261,267`, +6m33s)** | Strengthened non-strawman receipt baselines (`g_rc: 0.85 -> 0.60`, `g_io: 0.90 -> 0.70`, `reg_io: 1e-2 -> 1e-4`) against synthetic 3-arm unit test (`tests/test_rescue_baselines.py`, `18:58:04`). Note: these three receipt parameters were not listed in `prospective_protocol.json` lines 11–32; zero `BiCaR` or `EWMA-PM` parameters changed. | **Pre-Run** (strengthened baselines before launch; zero real-benchmark runs existed) |
| **`18:58:11`** | **Amendment 4 (`rescue/run_rescue_experiments.py:526–531`, +6m41s)** | Added strictly train-only `eff_scale = np.median(ds_fb.C[tr_idx] / tr_bill_nom, axis=0)` in Suite 3B to address `deepseek-r1`'s `0.3022x` ratio between `cost` and nominal `in_tok*p_in + out_tok*p_out`. *(Later diagnosed in Rescue v3.0 to IEEE-754 machine precision `4.55e-13` as an upstream `$0.55/$2.19` vs stale `$3/$7` partial-patch bug; verified with train-only 2-parameter OLS sensitivity in `rescue_v3/suite3b_ols_sensitivity.csv`.)* | **Pre-Run** (4s before launch) |
| **`18:58:15`** | **Rescue Suites 1–5 Launch (`task-853`)** | Verified `13/13` pytest pass (`3.80s`), then ran Suites 1–5 continuously (`2,814.9s`). | Execution Start |
| `19:20:58–19:45:19` | `rescue/results/rescue_suite{1..5}_*` written | All `24,025` rows written sequentially 22–47 minutes **after** the last code edit (`18:58:11`). | Prospective & Rescue Execution Complete |
| `19:46–20:05` | Post-Run Analysis, R04 Audit, R05 Clean-Room Repro | R05 independently reproduced `6,945` rows across all 4 benchmarks with **byte-identical SHA-256 checksums (`max|diff| = 0.000e+00`)**. | Verification |
| **`20:10+`** | **Rescue v3.0 Post-Review Audit & Finalization** | Independent 6-agent audit overturned the literal `fired: false` simplification-trigger bug (`SUBSTANTIVELY FIRED`), activated Holm-Bonferroni correction, discovered 2024–2026 prior art, solved `deepseek-r1` (`$0.55/$2.19`), ran Suite 3B OLS & Suite 4A val-split sensitivity checks plus a strictly quarantined retrospective exploratory diagnostic, reframed to Option C/E, and created the first clean local Git commit. | Post-Review Scientific Rescue v3.0 |

---

## 2. Mandatory Transparency Disclosures (Zero Overstatement of Pre-Registration)

1. **Imprecise Text in `rescue/prospective_protocol.json` (Lines 8–9):** The file originally contained `"fusionbench_scores_and_costs_inspected_prior_to_lock": false` and `"autobench_contextual_inspected_prior_to_lock": false`. Literally read, this is imprecise: raw dataset summary statistics (cost spans, CVs, model ranges) were inspected during eligibility screening at `18:33:48`, and raw unit/row counts (`N=201`, micro-dollar scale, `deepseek-r1` ratio) were inspected during schema checks at `18:53–18:58`. **Accurate Disclosure:** *Zero predictors, routing policies, or calibration evaluations were executed or inspected on FusionBench or contextual AutoBench prior to protocol lock and execution launch (`18:58:15`); only raw schema, cost-unit, and summary-distribution screening preceded launch.*
2. **Absence of Pre-Run Cryptographic Git Anchor:** Prior to Rescue v3.0 Phase 4, `omega_absolute/.git` had **zero commits** on `main` (all earlier work was only staged or untracked). Therefore, local protocol-lock timing relies on mutable local filesystem metadata and execution logs rather than a pre-run cryptographic Git commit SHA or external third-party registry (such as OSF or AsPredicted).
3. **What the Rescue v3.0 Git Commit Proves (and Cannot Prove):** Creating a clean local Git commit at the conclusion of Rescue v3.0 cryptographically snapshots the finalized repository, code, configurations, statistical scripts, reports, and manuscripts **from this point forward**. It cannot — and is never claimed to — retroactively prove earlier freeze timestamps.

---

## 3. Verified Dataset & Frozen Rescue Artifact SHA-256 Inventory

### 3.1 All 8 Authentic Dataset Artifacts (Verified via `data/acquisition/download_verify.py --verify-only`)
- `data/raw/sprout_o3mini_compact.parquet` (`25.27 MB`, `43,012` dedup rows × `14` LLMs) — excluded from Git via `.gitignore` (`data/raw/*.parquet`), auto-fetched & SHA-256 verified.
- `data/raw/routerbench_0shot_compact.parquet` (`36,481` dedup rows × `11` LLMs) — excluded via `.gitignore`.
- `data/raw/routerbench_5shot_compact.parquet` (`26,802` aligned uniform-shift pairs) — excluded via `.gitignore`.
- `data/raw/fusionbench_compact.parquet` (`2.85 MB`, `6,286` rows × `20` LLMs, SHA-256 `268d666fdf796b0d43ec17b8594a26d4ff96efb2a8e4a23d020d1e43e58cb51f`) — excluded via `.gitignore`.
- `data/raw/autobench_2026_{answers,decisions,matrix}.parquet` & `autobench_2026_questions.csv` (`201` complete joined positive-cost prompts × `20` Oct-2026 LLMs).

### 3.2 Clean-Room Verified Frozen Rescue CSVs (`rescue/results/`, R05 Byte-Identity Confirmed)
- `rescue_suite2_price_drift.csv` (`2,385` rows): SHA-256 `901cd14d35652892280628c88bb222eab1342157d3348d9ecb678b8d91c4458e`
- `rescue_suite3_fusionbench_shocks.csv` (`1,620` rows): SHA-256 `9f19ed9b3ece8ca122abdef080e556a8f88289003370a0012f5afc195ff0d64e`
- `rescue_suite4a_autobench_contextual.csv` (`2,240` rows): SHA-256 `295a4aca696db45fc76c34b2a4249bf8de2c7cc8189566073ce30739f6395ab1`
- `rescue_suite5_pareto.csv` (`700` rows): SHA-256 `252fba67e764ba42b9beeb49e68479a8ccd7f6be3501e89a9338ef6d5e7845ea`

### 3.3 Git Snapshot Record (Populated Upon Phase 4 Local Commit)
- **Prior Workspace Preservation:** `/Users/adityasharma/Downloads/my mtech thesis/omega_research/` verified 100% untouched.
- **Credentials / Secrets Audit:** Verified zero API keys, tokens, `.env` files, or private user data in staged files; raw parquets remain outside Git via `.gitignore`.
- **Remote Push Policy:** Local commit ONLY (zero unauthorized remote push).
- **Local Commit SHA:** `[RECORDED IN PHASE 4 AFTER FINAL VERIFICATION]`
