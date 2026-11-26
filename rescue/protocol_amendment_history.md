# Protocol Amendment History, Code Provenance, and Benchmark Disclosure Log

**Project:** *Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength*  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`  
**Scope:** Complete forensic record of every protocol freeze, pre-run amendment, implementation deviation, dataset overlap audit, and post-review diagnostic quarantine. Zero timestamps, Git commits, or external registrations are invented.

---

## 1. Repository & Version-Control Provenance

1. **Zero Local Commits Baseline:** Prior to final staging, `git log` on `main` contained **0 commits** (all source files, configs, and CSV artifacts existed as working-tree/staged artifacts on APFS). No backdated Git commits were created. Every timing claim below is anchored strictly to **local APFS modification timestamps (`mtime`, `+05:30`)** and explicit `"locked_at"` / `"generated_at"` JSON metadata.
2. **Isolation Guarantee:** The sibling directory `../omega_research/` (containing unrelated historical files modified on Nov 25) was never read from or written to.

---

## 2. Reclassification of Original Suites 1–4 (Retrospective Post-Pilot)

1. `state/experimental_protocol.json` was authored at `2026-11-26T15:18:00+05:30` after the Stage F development pilots (`run_stage_f_pilot.py`, `pilot_bicar_dev.py`).
2. Although pilots were intended to use strictly isolated dev slices (`SPROUT` test slices / `RouterBench [1::2]`), the original `experiments/scripts/run_main_experiments.py` suites (`main_suite1_sprout.csv` .. `main_suite4_controls.csv`, `16:18:34`) evaluated across the full SPROUT (`43,012` rows) and RouterBench (`36,481` rows) pools—yielding `~85%` SPROUT and `50%` RouterBench overlap with observations that motivated the `OSPR -> BiCaR` pivot, `pm_cols=[3]` (`non_ascii_ratio`), Bounded-Gram stabilization, and `eta=0.02`.
3. **Correction Applied:** Original Suites 1–4 are explicitly reclassified across all state files and manuscripts as **Retrospective Post-Pilot Benchmarks with Frozen Defaults**—never `"pre-registered"` or `"confirmatory"`. There is **no external cryptographic pre-registration** (e.g., OSF/AsPredicted hash) for any suite.

---

## 3. Prospective Addendum Chronology (`FusionBench` & `Contextual AutoBench`)

Verified APFS `mtime` sequence on `2026-11-26` (`+05:30`):

| Time (`+05:30`) | Artifact / Event | Exact Change & Rationale |
|---|---|---|
| `18:49:46` | `rescue/acquire_external_benchmarks.py` | Downloaded and SHA-256 verified `FusionBench` (`fusionbench_compact.parquet`, `N=6,286`, `0` prompt-hash overlap with SPROUT + RouterBench). |
| `18:50:33` | `state/dataset_registry.json` | Logged summary schema counts (`N=6,286` FusionBench; `N=201` contextual AutoBench after positive-cost filtering). |
| `18:51:30` | `rescue/prospective_protocol.json` (`locked_at`) | Initial lock of `FusionBench` LODO/Shocks, `S1` multi-split backbones, `S2` drift, `S4A` AutoBench contextual, `S4B` virgin holdouts, and the conditional simplification trigger. |
| `18:53:34` (`+2m04s`) | `rescue/prospective_protocol.json` (amendment **A1**) | Corrected documented AutoBench sample count from `N=203` (the inline loader in `run_main_experiments.py:319` which clipped `0.0` costs to `1e-6`) to **`N=201`** (the clean inner join of `autobench_2026_questions.csv` & `autobench_2026_matrix.parquet` strictly filtering `cost > 0`, dropping `q-corpus-1/q100_6/25` and `q-corpus-1/q100_6/96`). Also disclosed `deepseek-r1` price mismatch prior to running prospective evaluators. |
| `18:57:59` | `src/data/loaders.py` (amendment **A2**) | Added `/ 1_000_000.0` micro-dollar-to-USD unit conversion in `load_fusionbench()` (`cost` column stored in USD per $10^6$ tokens / micro-dollars; verified `8.67e-19` USD exact match to DeepSeek-R1 `$0.55/$2.19` MT pricing). |
| `18:58:03` | `src/routing/baselines.py` (amendment **A3**) | Tuned **strictly comparator** parameters (`Receipt-Scalar` `g_rc=0.60`, `Receipt-IO` `g_io=0.70, reg_io=1e-4` from earlier `0.85/0.90/1e-2`) against 3-arm synthetic tests in `tests/test_rescue_baselines.py` (`18:58:04`). `bicar_hier_clipped` and `ewma_pm` frozen hyperparameters were untouched. |
| `18:58:11` | `rescue/run_rescue_experiments.py` (amendment **A4**) | Added train-only nominal tariff calibration `eff_scale = np.median(ds_fb.C[tr_idx] / tr_bill_nom, axis=0)` inside Suite 3B (`lines 526-531`) to normalize `deepseek-r1`'s `0.3022x` published-vs-realized FusionBench multiplier (`$0.55/$2.19` actual vs `$3.00/$7.00` stale table) before injecting clean `3x/5x` multiplicative tariff shocks. |
| `19:20:58` – `19:45:10` | `rescue/results/rescue_suite*.csv` | Executed all 5 rescue suites (`24,025` runs total) AFTER every `src/` and protocol file was frozen. |
| `20:30:17` – `20:30:32` | `rescue/analyze_rescue_results.py`, `rescue/results/rescue_summary.json` | Fixed norm reporting envelope to `norm <= 0.47` (replacing earlier imprecise `<= 0.45` text) and aggregated clustered Wilcoxon/Holm statistics. |
| `>20:35` | `rescue/run_omega_inf_diagnostics.py` (`Diag 1–7`) | Post-review diagnostic & mechanistic audit suite (quarantined cleanly from original frozen CSVs; zero frozen CSVs overwritten). |

---

## 4. Explicit Protocol Deviations & Scope Disclosures

1. **`bicar_hier_clipped` & `ewma_pm` Invariance:** All `BiCaR-Hier-Clip` (`max_features=10000, svd_dim=48, ctx_dim=18, pm_cols=[3], gamma_sh=0.992, gamma_m=0.985, reg_sh=30.0, reg_m=15.0, clip_y=3.0, clip_corr=[-2.2, 2.5], resolve_every=5, eta=0.02`) and `EWMA-PM` (`gamma_pm=0.95, reg_pm=2.0`) parameters remained **100% invariant** before and after acquiring `FusionBench` and `AutoBench`.
2. **Sweep Limits on `fusionbench_scores_and_costs_inspected_prior_to_lock`:** While routing trajectories (`PD-Base`, `BiCaR`, `EWMA-PM`) were never executed prior to lock, dataset-level summary inspection (`N=6,286`, `N=201`, `/1e6` units, and `deepseek-r1` `$0.55/$2.19` tariff discrepancy) DID occur during acquisition checks, so calling those tables "blindly uninspected" is overly sweeping; they are documented accurately as **pre-routing dataset-schema & unit checks**.
3. **Suite 4A Contextual AutoBench Implementation Deviation:** `rescue/run_rescue_experiments.py:596-614` instantiated `PromptFeaturizer(max_features=5000, svd_dim=32, ...)` rather than the protocol default (`10000, 48`), and calibrated `lam0` **in-sample** on `tr` (`50/50` split) instead of an isolated `id_val` slice. An isolated `50/15/35` (`tr/id_val/te`) sensitivity check in `rescue_v3/run_v3_diagnostics_and_stats.py:609-666` confirmed unchanged negative direction under leak-free `lam0` (`HistGBR` `BiCaR-Hier-Clip` `-0.223 pp`, `EWMA-PM` `-0.415 pp`).
4. **FusionBench Domain-Level vs. Prompt-Level Independence:** Prompt hashes have **`0 / 6,286` overlap** with SPROUT and RouterBench. At the benchmark-family level, **`7` of `14` FusionBench domains** (`trivia_qa`, `squad`, `openbook_qa`, `commonsense_qa`, `boolq`, `natural_qa`, `human_eval`) are **strictly unseen by domain name**, while `7` share task family names (`math`, `hellaswag`, `arc_challenge`, `mmlu`, `gsm8k`, `gpqa`, `mbpp`). In the 8-domain Suite 3A LODO benchmark, **5/8 domains are strictly unseen by name** (`trivia_qa`, `squad`, `openbook_qa`, `commonsense_qa`, `boolq`), and **Diag 7** reports `FB_Unseen5 (n=5)` separately alongside `FB_ALL (n=8)`.
5. **Conditional Simplification Trigger Ambiguity:** The scripted conjunction in `analyze_rescue_results.py:287` evaluated to `"fired": false` solely because `S1 HGB mixed` showed `+0.0886 pp` (`p = 0.7695`), whereas excluding the dev-engineered `Chinese-Eval` domain flips the 9-domain mean negative (`-0.0203 pp`) and all other trigger terms (`S2B` `-0.193 pp`, `FB Ridge` `-0.095 pp`, `FB HGB` `-0.040 pp`, `FB Shocks` `-0.034 pp`, pooled `n=9` `-0.123 pp`, `p=0.0117`) are negative. We preserve the literal boolean `false` alongside `"statistically_fired": true` / `"SUBSTANTIVELY_FIRED_ON_ACCURACY"` and execute the methodological reframing scientifically.
