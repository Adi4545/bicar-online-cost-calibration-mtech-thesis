# Cluster, Common-Spend & Equivalence Statistical Verification (`Department H`)

**Director:** Agent `A080` (Independent Verification Director, `PROJECT OMEGA INFINITY`), synthesizing Agent `A075`'s statistical audit against [stats_repaired.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/stats_repaired.py), [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), and [forensics_e02_x2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/forensics_e02_x2_summary.json).

---

### `FINDING ID`: `VER-STAT-01` — Single Shared Realized-Spend Interval Enforcement (`A075`)
- **CLAIM:** [stats_repaired.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/stats_repaired.py) enforces a single shared realized-spend interval across all comparators in any contrast, but omits the docstring-promised explicit exclusion counts, and neither [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json) nor [forensics_e02_x2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/forensics_e02_x2_summary.json) serializes `[lo, hi]`, `width`, `span_frac`, or exclusion counts.
- **EVIDENCE:**
  - **Code Audit (`stats_repaired.py:L17-L56` — `PARTIALLY VERIFIED`):**
    - `monotone_frontier()` (`L17-L31`) filters finite values, sorts by cost (`mergesort`), deduplicates by `max(q)`, and applies `np.maximum.accumulate`.
    - `common_interval_multi_contrast()` (`L34-L56`) intersects all policy curves to `[lo, hi] = [max(cx[0]), min(cx[-1])]` (`L47-L48`), rejects degenerate intervals `hi <= lo + 1e-12 * max(1.0, abs(u_hi))` (`L51`), interpolates onto a shared `201`-point grid (`L53-L54`, `* 100.0` pp), and returns `width` and `span_frac` (`L55-L56`).
    - **Defect (`L6` vs `L34-L56`):** Module docstring (`L6`) claims *"Support width, fractional overlap, and explicit exclusion counts"*, which `common_interval_multi_contrast()` never computes or returns.
  - **Summary JSON Audit (`NOT VERIFIED` for `[lo, hi]`/`span_frac`; unequal cluster counts observed):**
    - [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json#L5-L409) logs varying `n_clusters` across LODO contrasts (`12` in `bicar_shared_vs_none`, `ValTunedEta_vs_PDBase002`, `TariffInformed_vs_EWMA`, `TrueC_vs_TariffInformed`; `11` in `ewma_vs_none` and `ExtraTrees_vs_BestSimple` where `xRouteBench-Generic|gsm8k` is absent; `10` in `Q_x_EWMA_interaction`), without recording `[lo, hi]`, `width`, `span_frac`, or exclusion reasons.
    - [forensics_e02_x2_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/forensics_e02_x2_summary.json#L421,L697-L755) reports `n_curves_unscored = 10` (`BestTrainQ_vs_OldQ`) and unequal `n_finite` (`22, 22, 21, 20`) across comparators in `quality_tournament_e02` (indicating non-shared multi-way support in that legacy tournament block).
- **VERIFICATION STATUS:** `PARTIALLY VERIFIED` (shared-interval algorithm in `stats_repaired.py`) / `NOT VERIFIED` (interval widths, `span_frac`, and exclusion counts in summary JSONs).
- **SCIENTIFIC IMPLICATION:** Matched-spend comparisons in `X4` eliminate the arbitrary extrapolation of legacy evaluations, though drop-outs like `xRouteBench-Generic|gsm8k` reduce effective cluster counts (`12 -> 11 -> 10`) without serialized interval diagnostics.
- **NEXT ACTION:** Document the `n_clusters` reductions (`12 -> 11 -> 10`) explicitly whenever reporting `EP1`/`EP3` LODO tables.

---

### `FINDING ID`: `VER-STAT-02` — Cluster/Family Aggregation, TOST (`±0.30 pp`) & Nonparametric Inference (`A075`)
- **CLAIM:** `cluster_and_family_inference()` correctly implements cluster-level paired aggregation, 2000-rep percentile bootstrap CIs, LOFO ranges, exact two-sided binomial sign tests, Wilcoxon signed-rank tests, and TOST equivalence (`±0.30 pp`), but `n=2` family-level contrasts (`ID_Shift`, `ID_Stationary`) suffer severe statistical under-power (`df=1`, minimum two-sided `p=0.50`).
- **EVIDENCE:**
  - **Code Audit ([stats_repaired.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/stats_repaired.py#L59-L110)):**
    - Aggregates finite cluster values (`mean_pp`, `median_pp`, `sd_pp` with `ddof=1`), 2000-rep percentile bootstrap `ci95` (`seed=20261127`, `L89-L91`), `family_means_pp` (`L93`), `lofo_range` (`L94, L109`), exact `sign_p = binomtest(wins, nz, 0.5).pvalue` (`L88`), `wilcoxon_p = stats.wilcoxon(v, zero_method="wilcox")[1]` (`L78-L79`), and parametric TOST `max(t.sf((m + 0.30)/se, df=n-1), t.sf((0.30 - m)/se, df=n-1))` (`L77`).
    - **Defects Caught (`A075`):**
      1. **`n=2` Collapse (Low Power & Discrete CI):** When `n_clusters == 2` (`ID_Stationary`, `ID_Shift`, `Random2ModelMix`, `StaticLambda` in `e04_fresh_summary.json`), `df = 1` for TOST, the minimum achievable two-sided `sign_p` and `wilcoxon_p` is **`0.50`** (making `p < 0.05` mathematically impossible), and 2000-rep bootstrap `ci95` collapses onto `{min(v), mean(v), max(v)}`.
      2. **Threshold Mismatch (`L86-L87`):** `wins = sum(v > 1e-9)` while `nz = sum(|v| > 1e-12)`, treating `0 < v <= 1e-9` as a non-win while including it in `nz`.
      3. **`n=1` Family Edge Case (`L94, L109`):** `lofo_range` becomes `[]` if only `1` family is present.
      4. **Schema Omission (`e04_fresh_summary.json:L385-L409`):** `ep3_lever_Q_x_EWMA_interaction_lodo` omits the `"clusters"` dict present in all other `ep1`/`ep3` entries.
- **VERIFICATION STATUS:** `PARTIALLY VERIFIED` (inference code verified; `n=2` power limits and minor threshold/schema defects flagged).
- **SCIENTIFIC IMPLICATION:** On `ID_Stationary` (`n=2`), failing `TOST p < 0.05` (`tost_p = 0.3060`) reflects both `df=1` under-power and `LLMRouterBench|ID = +0.3588 pp > 0.30 pp`, which together legitimately trigger `C01` gate failure under the pre-registered `prereg.yaml` rule.
- **NEXT ACTION:** Never interpret `n=2` `sign_p = 0.50` / `wilcoxon_p = 0.50` as powered hypothesis tests; rely on `LODO` (`n=10..12`) and `E04b` (`T=1000`) diagnostics alongside the `n=2` point estimates.

---

### `FINDING ID`: `VER-STAT-03` — Verified `e04_fresh_summary.json` Statistical Outcomes & `C02` Adjudication
- **CLAIM:** Across all pre-registered `EP1`–`EP3` deployable contrasts in [e04_fresh_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), **zero** Tier-1 or Tier-2 contrasts achieve statistical significance (`wilcoxon_p >= 0.1095`, `tost_p >= 0.3060`), whereas only the non-deployable Tier-3 oracle `TrueC [ORACLE] vs TariffInformed` reaches `wilcoxon_p = 0.0210`.
- **EVIDENCE (Directly Verified from `e04_fresh_summary.json:L5-L467,L550-L576`):**

| Contrast (`e04_fresh_summary.json`) | `n_clusters` | `mean_pp` | `median_pp` | `ci95` (`pp`) | `wins` | `sign_p` | `wilcoxon_p` | `tost_p` (`±0.30`) | `lofo_range` (`pp`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `ep1_ewma_vs_none_lodo_shift` | 11 | +2.8693 | -0.1443 | [-1.1775, 9.4135] | 4/11 | 0.5488 | 0.5771 | 0.7865 | [-1.1378, 6.2086] |
| `ep1_bicar_shared_vs_none_lodo_shift` | 12 | +0.2807 | +0.1906 | [-0.9699, 1.2629] | 8/12 | 0.2266 | 0.1095 | 0.4871 | [-0.6869, 1.2484] |
| `ep1_ewma_vs_none_id_shift` | 2 | +0.6844 | +0.6844 | [0.3826, 0.9861] | 2/2 | 0.5000 | 0.5000 | 0.7882 | [0.3826, 0.9861] |
| `ep1_ewma_vs_none_id_stationary` | 2 | +0.1639 | +0.1639 | [-0.0309, 0.3588] | 1/2 | 1.0000 | 1.0000 | 0.3060 | [-0.0309, 0.3588] |
| `ep1_ewma_vs_none_all_shift` | 13 | +2.5332 | -0.0322 | [-0.9262, 8.0908] | 6/13 | 1.0000 | 0.9460 | 0.7950 | [-0.8844, 5.4626] |
| `ep3_lever_ExtraTrees_vs_BestSimple_lodo` | 11 | +0.8421 | +0.0749 | [-2.0714, 3.3798] | 6/11 | 1.0000 | 0.6377 | 0.6424 | [-0.1481, 1.6672] |
| `ep3_lever_ValTunedEta_vs_PDBase002_lodo` | 12 | -0.8074 | +0.0012 | [-2.3474, 0.1949] | 6/12 | 1.0000 | 0.4769 | 0.7484 | [-1.4021, -0.2126] |
| `ep3_lever_TariffInformed_vs_EWMA_lodo` | 12 | -0.5251 | +0.0363 | [-2.4362, 1.1527] | 7/12 | 0.7744 | 0.9697 | 0.5904 | [-1.0437, -0.0064] |
| `ep3_lever_TrueC_vs_TariffInformed_lodo` | 12 | +3.1931 | +0.2271 | [0.2921, 7.2301] | 8/12 | 0.3877 | **0.0210** | 0.9371 | [0.1419, 6.2443] |
| `ep3_lever_Q_x_EWMA_interaction_lodo` | 10 | +0.0414 | -0.3170 | [-2.7062, 2.7418] | 4/10 | 0.7539 | 0.9219 | 0.4326 | [-1.9899, 1.3957] |
| `ep3_ExtraTrees_vs_Random2ModelMix_id` | 2 | +6.2688 | +6.2688 | [5.4564, 7.0812] | 2/2 | 0.5000 | 0.5000 | 0.9569 | [5.4564, 7.0812] |
| `ep3_ExtraTrees_vs_StaticLambda_id_shift` | 2 | -1.0751 | -1.0751 | [-1.7387, -0.4115] | 0/2 | 0.5000 | 0.5000 | 0.7746 | [-1.7387, -0.4115] |

- **Additional Verified Metrics (`e04_fresh_summary.json`):**
  - `ep2_shift_minus_stationary_id`: `EWMA-PM` = `+0.5205 pp` (`LLMRouterBench +0.6274`, `xRouteBench +0.4136`); `BiCaR-Shared` = `+0.5578 pp` (`+1.0457`, `+0.0699`).
  - `fp07_secondary_calibrator_eta_sensitivity`: `Isotonic|FrozenEta005 = -1.4271 pp`, `Isotonic|RetunedEta = -0.8621 pp`, `Platt|FrozenEta005 = -0.6636 pp`, `Platt|RetunedEta = -0.5066 pp` (all net negative vs `Uncal`).
  - `p1_decision`: `p1_passes = false`, `verdict = "REGIME_LIMITED_OR_NULL"`.
- **VERIFICATION STATUS:** `VERIFIED` (exact numeric verification against `e04_fresh_summary.json`).
- **SCIENTIFIC IMPLICATION:** Statistically substantiates the `C02_Verified_Null_and_Negative_Result_Compendium` primary verdict: neither receipt calibration nor validation-tuned `eta` provides reliable cross-family LODO gains over uncalibrated or fixed-step pacing on unseen zero-overlap corpora, whereas ex-post token/realized-cost oracle information (`TrueC`) remains statistically significant (`+3.1931 pp`, `p = 0.0210`).
- **NEXT ACTION:** Use this verified statistical table as the canonical reference for Chapter 5/6 results and thesis defense slides.
