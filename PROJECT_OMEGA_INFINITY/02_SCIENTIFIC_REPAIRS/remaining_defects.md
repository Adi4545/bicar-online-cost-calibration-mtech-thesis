# Remaining Defects Deferred to Phase 3 & User-Owned Locks

**Author:** Agent A020 (`PROJECT OMEGA INFINITY`, Department B)
**Scope:** Open scientific, engineering, reproducibility, and governance issues that remain unresolved after Phase 1–2 (`X1` LP + Guard) repairs and are explicitly deferred to Phase 3 (`05_EXPERIMENTS/`, `06_INDEPENDENT_VERIFICATION/`, `07_FINAL_RESEARCH/`, `08_STUDENT_MASTERY/`) or locked pending explicit user action.

---

## 1. `E04 / X4` — Untouched Fresh Confirmatory Experiment & Baseline Parity (`U19, U21, U23, U24, U25, U26, U28, U29, U31, U33, U35, U39, U51, W1-01, W1-02`)

- **Open Scientific Gap:**
  - All `v1–v4` and `X1` evaluations reuse `seed=202` and previously exposed benchmark splits (`W1-01`: Frontier Held25 `853/1075` overlap; `W1-02`: R2-Bench / xRouteBench `seed=202` 100% exposed in `v3`), rendering them strictly **retrospective**.
  - **Baseline Parity Incomplete (`A015`, `BLOCKED` for P1):** `02_SCIENTIFIC_REPAIRS/src/` lacks matched predictor baselines (`Global-Mean`, `Domain-Mean`, `Ridge`, `HistGBR`, `ExtraTrees`), equal-grid dev hyperparameter selection, and per-predictor equal-grid `eta` tuning (`U24, U25, U26`). In `01_RESEARCH_INTELLIGENCE/forensics_e02_x2_summary.json:694-772`, `HistGBR` is absent, finite denominators vary (`20–22/23`), and `ExtraTrees` vs `Domain-Mean` drops from `+1.3062 pp` to `+0.1048 pp` excluding 2 outliers (`U21`).
  - **Protocol Requirements for `X4`:**
    1. Commit and push pre-registration (`prereg.yaml`, `<= 4` primary endpoints, `TOST ±0.30 pp` for `EWMA-PM` and secondary `BiCaR-Shared` check per `U31, U32, U51`) strictly before execution.
    2. Run on verified zero-overlap domains (`3` split seeds `{404, 505, 606}`, `T in {1000, 3000}`, shared RNG stream across budget knots per `U20`, excluding tiny stress-only benchmarks per `U39`).
    3. **Observed Data-Prep Blocker in `05_EXPERIMENTS/data/fresh_exposure_audit.json`:** `xroutebench_generic_fresh.parquet` is populated (`8216` rows, `18` models, `0` hash/stem overlap), whereas `llmrouterbench_untouched20_fresh.parquet` currently records `n_rows: 0` (`domains: {}`) and must be populated or replaced before `X4` launches.

---

## 2. `E05 / X5` — Budget-Safety Tail Risk, Tariff Consistency & Structural Limits (`U02, U06, U14, U27, U36, U41, U49, U50, F-P0-08, F-P0-10`)

- **Open Engineering & Scientific Gaps:**
  - **No Hard-Cap Guarantee in Causal Routing (`U14, F-P0-10`):** Even with `RepairedGuard_TrainP99`, `X1` still records `max_trace_br = 2.7779` (`R2-Bench-RouterArena | MMLUPro | LODO_MMLUPro_5x | T=300 | bf=0.05`) and `12/444` feasible rows (`25/460` overall) exceeding `mean_br > 1.05`. Phase 3 `X5` must formalize budget-safety risk reporting (feasible rate, `>1.05x` exceedance rate, worst trace BR, fallback rate) as co-primary metrics and pair `X5` with an exact-rate historical counterfactual.
  - **`tariff_repaired.py` Incomplete Enforcement (`U02, U27, F-P0-08`):** `02_SCIENTIFIC_REPAIRS/src/tariff_repaired.py` implements only the Tier-2 formula (`compute_public_tariff_informed_cost`) without Tier 1 (`blind_receipt`) / Tier 3 (`[ORACLE: TrueC]`) runtime enforcement, without `NaN`/negative validation (`[[nan]]` verified by A020), and without a verified tariff-snapshot registry retiring invalid pairings (e.g., `o3 -80%` borrowed onto `o3-mini`).
  - **Structural Confounds Requiring Explicit Qualification (`U36, U49, U50`):** Upstream generation truncation caps (`SPROUT` 8196, `R2` 2048, `Frontier` 65536, `WinoGrande` 448), passive-feedback censoring on unselected price-cut arms, and strict `Information Class` table separation must be enforced in all Phase 3 outputs.

---

## 3. `E10 / X3` — Clean-Room Rebuild & Repaired-Module Edge-Case Hardening (`U04, U37, U43, U45, U46, F-P0-11, W1-03`)

- **Clean-Room Reproducibility (`U37, U43, U45, U46, F-P0-11, W1-03`):**
  - End-to-end clean-room reproduction from raw datasets to target CSVs (`max |diff| < 1e-9`) remains unverified.
  - Legacy `omega_inf_v4/experiments/reproduce_v4.py` mismatches `clean_room_reproduction_v4.md` across `5/6` slices (`W1-03`), `artifact_manifest_v4.json` omits `9/55` files (`U45`), `data/acquisition/download_verify.py` fetches only `5/8` `data/raw/` files with zero `path_b`/`v2`/`v3` acquisition scripts (`U37`), and hardware-documented end-to-end inference latency (`U46`) has not been re-timed.
- **Minor Code Hardening Deferred from `02_SCIENTIFIC_REPAIRS/src/*.py` (Frozen during A020 verification):**
  - `static_lambda_repaired.py`: Remove/replace uniform `max_breakpoints=2000` truncation (`L61-62`, shown by A020 `N=5000` counterexample to miss feasible pockets), make `abs(dc) > 1e-15` scale-aware, and guard `lam_max <= 0` / `N == 0`.
  - `stats_repaired.py`: Exclude zeros from sign-test denominator (`L81-82`, currently gives `p=0.03125` on `[0]*6`), use `method="exact"` in Wilcoxon (`L76`) and handle constant nonzero `v`, fix `lo=0, hi=1e-15` overlap check (`L49`), add empty-dict & exclusion-count tracking, and add `dataset x domain` aggregation + overrun separation.
  - `router_repaired.py`: Add `np.isfinite` check (`NaN` currently bypasses `C <= 0`), shape/`T=0`/`b<=0`/`b>1e154` guards, `calibrator_mode` validation, and fix both-in-fallback switch misclassification (`L148-153`).
  - `lp_oracle_repaired.py`: Check `np.isfinite` and `T > 0` before `linprog`, and expose `stage2_success` instead of silently returning `status="optimal"` on `res1.x` fallback (`L107, L113`).

---

## 4. `requirements_pinned.txt` (`U44 / W1-06`)

- Root `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/requirements.txt` (`L1-15`) uses unpinned `>=` bounds, lists `pypdf>=7.0.0`, and omits `datasets==2.12.0`.
- `PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/` is currently empty. Phase 3 must write `PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/requirements_pinned.txt` (or `requirements_locked.txt`) freezing the exact verified environment observed by A020 (`Python 3.11.5`, `numpy==1.24.3`, `scipy==1.11.1`, `pandas==2.0.3`, `scikit-learn==1.3.0`, `statsmodels==0.14.0`, `pyarrow==11.0.0`, `pytest==7.4.0`, `datasets==2.12.0`, `huggingface_hub==0.15.1`, `pyyaml==6.0`, `pypdf==7.1.0`) and verify a clean-venv build + `PYTHONPATH=. pytest -q` across all 6 suites (`117/117`).

---

## 5. User-Owned Writing, Authorship & Viva Locks (`U40, U42, U52, U53`, plus `U01, U47, U48`)

All edits outside `PROJECT_OMEGA_INFINITY/` (`thesis/`, `paper/`, `synopsis/`, `README.md`, `viva/`, `author_omega/`, `literature/`) remain **BLOCKED** pending explicit candidate/user authorization and human sign-off:

- **`U40` (CRITICAL — Contradicted Headlines):** Submission manuscripts still retain falsified figures (`+1.64 over EWMA`, `virgin +0.323/+0.414`, `universal MAE`, `strictly clustered Holm`). Retractions/corrections are staged inside `PROJECT_OMEGA_INFINITY/`; external edits require explicit writing approval.
- **`U42` (CRITICAL — Zero `v2–v4` Results in Submission Docs):** `thesis/mtech_thesis.md`, `paper/research_paper.{md,tex}`, `synopsis/research_synopsis.md`, and `README.md` contain zero occurrences of `ExtraTrees`, `EWMA-PM` TOST null, `E_Q_Proxy` retraction, `OfflineLP` tie-break repair, or `X1–X5` findings.
- **`U52` (CRITICAL — Sole-Authorship & AI-Assistance Disclosure):** `thesis/mtech_thesis.md:26,40-43` (*"represents my own bonafide research work"*) directly contradicts autonomous multi-agent swarm execution (`omega_inf_v4/reports/final_decision_report_v4.md:129`, `agent_registry.json`). `author_omega/ai_assistance_and_authorship_disclosure.md:40-43` is outdated and unsigned (`4/4` blank checkboxes), and institutional `[TO BE COMPLETED]` placeholders (`U47`) remain unfilled. Requires candidate + supervisor verification against university AI policy and signed disclosure (`01_RESEARCH_INTELLIGENCE/ai_assistance_disclosure_audit.md:70-94`).
- **`U53` (CRITICAL — Student Ownership & Viva Readiness):** `viva/` and `learning_guide/` are frozen at stale `v1`/`rescue_v3` (`Option 2`), and all `12/12` checkboxes in `author_omega/student_author_review_guide.md:23-78` remain unchecked. Candidate must execute clean-room verification, review `08_STUDENT_MASTERY/`, and sign off prior to oral defence.
- **`U48` (`arXiv:2604.09613` & `arXiv:2011.10124`):** `9` active violations of the banned duplicate `arXiv:2604.09613` and the `arXiv:2002.10421` vs `arXiv:2011.10124` misattribution remain in external `.bib`/manuscript files awaiting writing approval.
