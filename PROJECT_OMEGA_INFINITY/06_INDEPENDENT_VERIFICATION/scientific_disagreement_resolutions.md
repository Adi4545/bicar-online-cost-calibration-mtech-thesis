# Scientific Disagreement Resolutions & Open Limitations Ledger (`A100`)

**Adjudicator:** Agent `A100` (Supreme Scientific Adjudicator & Final Verdict Architect, Department J)  
**Scope:** Formal reconciliation of every scientific, statistical, mathematical, systems, literature, and governance disagreement raised by the Hostile Peer Review Panel (`A091`–`A099`) and Independent Verification (`A071`–`A080`), cross-checked directly against [`e04_fresh_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04_fresh_summary.json), [`e04b_e05b_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e04b_e05b_summary.json), [`e05_mechanism_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/e05_mechanism_summary.json), [`x1_repair_summary.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json), [`fresh_exposure_audit.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/data/fresh_exposure_audit.json), [`clean_room_reproduction.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/clean_room_reproduction.md), and source scripts.

---

## 1. Master Disagreement Resolution Table (`D-01` through `D-10`)

### `D-01`: Novelty Framing & `C01` vs. `C02` Priority (`A091` vs. `final_novelty_justification.md` & `final_research_synthesis.md`)
- **Disagreement:** [`final_novelty_justification.md#L9-L22`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/final_novelty_justification.md#L9-L22) (authored pre-`X4`/`X5`) ranks `C01_Measurement_Boundary_Theory` #1 (`8.585/10`) and attributes `~90%` of remaining `TrueC` headroom to ex-post `out_tok`. `A091` attacks residual novelty inflation against `Liu2026DualPool` (`arXiv:2604.08075`), `ParetoBandit` (`arXiv:2604.00136`, App. B), `ADP-HT` (`arXiv:2611.05835`), `RoutingPlateau` (`arXiv:2606.07587`), `OpportunityRealiz` (`arXiv:2608.08265`), `RoutersMisguided` (`arXiv:2610.02762`), `Elbakoury2026` (`arXiv:2611.15911`), `Elmachtoub & Grigas` (`2022`), and `Hu, Kallus & Mao` (`2022`), rejecting NeurIPS/ICML main-track originality.
- **Direct Verification:** `e04_fresh_summary.json:570-576` confirms `p1_passes = false` (`verdict = "REGIME_LIMITED_OR_NULL"`). In `e04_fresh_summary.json:307-384`, `TariffInformed_vs_EWMA_lodo` is `-0.5251 pp` (`p = 0.9697`) while `TrueC_vs_TariffInformed_lodo` is `+3.1931 pp` (`p = 0.0210`). `final_research_synthesis.md:15-27` already executed the `C01 -> C02` fallback.
- **Formal Resolution (`UPHELD — SCOPED M.TECH THESIS / REJECT TOP-VENUE MAIN TRACK`):**
  1. Lock **`C02_Verified_Null_and_Negative_Result_Compendium`** as the sole primary empirical core, enriched only by the two directly verified `C01` mechanistic invariants (`E06` zero-switch polytope `76/76` at `0.0 <= 1e-12`; `E05`/`E05b` three-way cost-absorption split).
  2. Excise the unverified `"~90%"` retrospective fraction from confirmatory `X4`/`X5` claims and state the exact observed `X4` LODO gap (`TrueC [ORACLE] - TariffInformed = +3.1931 pp`, median `+0.2271 pp`, `8/12` wins, Wilcoxon `p = 0.0210`, correlated LODO folds) and `E05`/`E05b` splits.
  3. Explicitly concede **0% algorithmic primitive novelty** and do **not** claim NeurIPS/ICML main-track readiness without head-to-head dynamic 2026 routing baselines (`ADP-HT`, `DualPool2026`, `DR-Sparse`).

---

### `D-02`: `n=2` / `n=3` Underpowered Tests & LODO Cluster Non-Independence (`A092`, `A094` vs. `e04_fresh_summary.json` & `e04b_e05b_summary.json`)
- **Disagreement:** `e04_fresh_summary.json` runs `cluster_and_family_inference()` on `n=2` ID clusters (`ep1_ewma_vs_none_id_shift`, `ep1_ewma_vs_none_id_stationary`, `ep3_ExtraTrees_vs_Random2ModelMix_id`, `ep3_ExtraTrees_vs_StaticLambda_id_shift`), and `e04b_e05b_summary.json` runs it on `n=2` (ID) and `n=3` (`LLMRouterBench` LODO). `A092` and `A094` attack these as mathematically vacuous (`df=1`, minimum two-sided `p = 0.50` at `n=2` and `0.25` at `n=3`, bootstrap CIs collapsing onto observed endpoints) and attack `n=10..12` LODO clusters as non-independent (overlapping `5/6` or `8/9` training sets and shared shock-selection logic in `run_e04_fresh_confirmation.py:300-336`).
- **Direct Verification:** Confirmed in `e04_fresh_summary.json:82-139, 410-467` (`n=2`, `sign_p=0.5/1.0`, `wilcoxon_p=0.5/1.0`), `e04b_e05b_summary.json:4-137` (`n=2`, `n=3`, `n_families=1`), and `run_e04_fresh_confirmation.py:300-336`.
- **Formal Resolution (`UPHELD — RECLASSIFY & QUALIFY`):**
  1. Reclassify all `n=2` and `n=3` contrasts strictly as **descriptive point estimates and per-family spreads**—never cite their `sign_p`, `wilcoxon_p`, `tost_p`, or bootstrap CIs as powered confirmatory hypothesis tests. (Note: `P1`'s failure is unaffected because `P1` fails deterministically on the descriptive family-mean gate `xRouteBench-Generic = -1.1378 pp < +0.25 pp`.)
  2. Qualify all `n=10..12` LODO `p`-values (including `TrueC vs TariffInformed` `p = 0.0210`) as **paired LODO-fold diagnostics subject to overlapping source-training correlation**, paired always with `2`-family `lofo_range` (`[0.1419, 6.2443]`).

---

### `D-03`: Silent `DomainMean` Collapse in LODO & Incomplete LODO Baseline Parity (`A092` vs. `run_e04_fresh_confirmation.py` & `prereg.yaml`)
- **Disagreement:** `prereg.yaml:41` lists `["GlobalMean", "DomainMean", "kNN", "Ridge", "HistGBR", "ExtraTrees", "Random2ModelMix"]`, and `e04_fresh_summary.json` reports `ExtraTrees vs BestSimple` (`+0.8421 pp`, `n=11`). `A092` alleges silent LODO baseline omissions and a broken `DomainMean` baseline in LODO.
- **Direct Verification (`e04_fresh_curves.csv`, `fresh_exp_common.py:182`, `run_e04_fresh_confirmation.py:321-348`):**
  - Confirmed: In `run_e04_fresh_confirmation.py:338-348`, LODO evaluates only `ExtraTrees` and `best_simple_l` (chosen from `{GlobalMean, DomainMean, Ridge}` on in-distribution validation `lv_sub`), omitting `HistGBR`, `kNN`, `Random2ModelMix`, `StaticLambda_Safe`, and individual `GlobalMean`/`Ridge` rows from LODO summary endpoints.
  - Confirmed: In `e04_fresh_curves.csv` (`1,620` LODO rows), `best_simple_name` is `Ridge` (`900` rows) and `DomainMean` (`720` rows = `44.4%`). Because `fresh_exp_common.py:182` computes `dom_map.get(str(d), g_mean)` and the held-out domain `ood_dom` is absent from `l_tr`, `DomainMean` silently falls back to `GlobalMean` on `lt_sub` whenever it wins `lv_sub`.
- **Formal Resolution (`UPHELD — DISCLOSE & DOWNGRADE BASELINE CLAIM`):**
  1. Explicitly state that `BestSimple` in LODO equals `Ridge` (`900/1620` rows) or `GlobalMean` fallback (`720/1620` rows via `DomainMean` out-of-domain default), and that `HistGBR`, `kNN`, `Random2ModelMix`, and `StaticLambda_Safe` were not evaluated in LODO.
  2. Do **not** claim comprehensive LODO superiority for `ExtraTrees` (`+0.8421 pp`, `p=0.6377` NS already confirms non-significance).

---

### `D-04`: `E05` Proportional `b_target` Scaling Artifact & `ValTuned` `identity`-Only Confound (`A092`, `A065`, `A063`)
- **Disagreement:** `e05_mechanism_summary.json:339-455` shows `StaticLambda_Safe` maintaining exact `mean_br = 0.9449` across `uniform_kappa_{0.5, 2.0, 4.0}`, while `X4` tunes $\eta$ via `tune_eta_on_val(..., calibrator_mode="identity")`.
- **Direct Verification:** Confirmed in `run_e05_absorption_mechanism.py:117-153` (`b_target = c_min_sc + bf * (c_max_sc - c_min_sc)` scales proportionally with $\kappa$, canceling $\kappa$ in `c_sl / b_target` while shifting `None_Tuned` because `C_hat` stays unscaled) and `run_e04_fresh_confirmation.py:72` (`calibrator_mode="identity"`).
- **Formal Resolution (`UPHELD`):**
  1. Label `E05` `StaticLambda_Safe` `mean_br = 0.9449` strictly as an **algebraic proportional-target artifact**—not robustness to nominal dollar inflation.
  2. Label `ValTuned` $\eta$ strictly as `identity`-tuned (`ValTunedFixed`), noting that calibrator-specific $\eta$ retuning for `EWMA-PM` / `BiCaR-Shared` was not performed in `X4`.

---

### `D-05`: Common-Spend Support Dropouts, Missing Interval Diagnostics, and `E04b` Scope (`A094`, `A075`, `A064`)
- **Disagreement:** `e04_fresh_summary.json` has unequal cluster counts (`12 -> 11 -> 10` as `xRouteBench-Generic|gsm8k` drops out), omits `[lo, hi]` interval bounds, `width`, `span_frac`, and `E06` rank correlation $\rho$ / margin-binned $\Delta Q$, omits `"clusters"` in `ep3_lever_Q_x_EWMA_interaction_lodo`, and `E04b` (`T=1000`) LODO covers only `3` `LLMRouterBench` domains (`0` `xRouteBench` domains).
- **Direct Verification:** Confirmed in `e04_fresh_summary.json:5-409` and `e04b_e05b_summary.json:54-137`.
- **Formal Resolution (`UPHELD`):** All tables and prose must disclose exact cluster counts (`11/12` and `10/12` with `gsm8k` zero-overlap dropout), mark `E04b` LODO as `LLMRouterBench`-3-domain only, and record the omitted `E06` $\rho$ and `[lo, hi]` interval diagnostics as open reporting limitations.

---

### `D-06`: Clean-Room Reproduction Scope & Filter Coverage Boundaries (`A094`, `A071`, `A073`)
- **Disagreement:** `reproduce_x3_summary.json` reports `"status": "PASS"` (`datasets_verified: 14`, `x4_max_abs_diff: 6.6678e-17`, `x5b_max_abs_diff: 6.6651e-17`), which could be misread as full from-scratch reproduction of all experiments. `A094` and `clean_room_reproduction.md` show `verify_x1_and_x2()` reads static JSONs (`X2` at `1e-4`), `verify_x5b_slice()` docstring says `bf=0.15` while code tests `bf=0.10`, `X4`/`X5b` check only 1 slice each, `acquire_all_datasets.py --verify-only` overwrites the lock file for the 12 legacy parquets, and `filter_fresh_zero_overlap.py` uses strided 10-word shingles (`step=4/3/2`) and `<35`-char stem skip.
- **Direct Verification:** Verified in `clean_room_reproduction.md:8-19`, `dataset_provenance.md:18-29`, `exposure_audit.md:20-30`, plus live A100 checks in this session (`git log -1 bd63f699...` confirms pre-run lock commit on `2026-11-27 18:47:43 +0530`; `python3 minimal_final_router.py` self-test `PASSED`).
- **Formal Resolution (`UPHELD`):** Scope clean-room reproduction strictly to: (i) static JSON verification of `X1`/`X2` summaries, (ii) bit-level single-slice parity (`< 1e-9`) on `X4` (`bf=0.20`) and `X5b` (`bf=0.10`), (iii) on-disk SHA-256 verification of the two fresh corpora (`10,048` rows, post-wrapper exact hash, `>=35`-char `100`-char normalized stem, and strided `10`-word shingle deduplication), and (iv) live verification of `minimal_final_router.py` self-tests and `bd63f699...` git lock. Full from-scratch re-execution of all `3,000` `X4` curves and `117` `pytest` tests from a candidate-controlled clean environment remains **pending human execution**.

---

### `D-07`: Mathematical & Code Implementation Caveats (`A093`, `A074`, `A077`, `A078`, `A095`, `A098`)
- **Disagreement:** `mathematical_derivations.md` and `02_SCIENTIFIC_REPAIRS/src/*.py` / `minimal_final_router.py` retain subtle edge-case discrepancies:
  1. `mathematical_derivations.md:101` (Consequence 4) fallback match requires explicit `argmin(c_guard)` agreement, not just $r_t \in \mathcal{P}^\circ$.
  2. `router_repaired.py:159` retains third-arm eligibility bleed (`not np.array_equal(elig_cal, elig_uncal)`), though `fresh_exp_common.py` and `minimal_final_router.py:99` fixed it.
  3. Both `router_repaired.py` and `minimal_final_router.py` retain downward-latching `running_cheapest_c` (`CE-RG1`), unvalidated `guard_mult` shape/`NaN`, and unscaled `1e-12` tie tolerance (`CE-LP1`).
  4. `lp_oracle_repaired.py:109` can silently fall back to `res1.x` with `status="optimal"` at `tol=0.0`; `static_lambda_repaired.py` subsamples at `max_breakpoints=25000` (`CE-SL1`).
  5. `math_counterexamples_verified.json` omits raw input arrays for `c1, c3, c4, c5, c6` (stored instead in `verify_math_counterexamples.py` and `counterexamples.md`).
- **Formal Resolution (`UPHELD`):** Document all five engineering/prose caveats explicitly in the thesis Errata & Limitations section. Maintain `minimal_final_router.py` (`164` lines, live self-test `PASSED`) as a clean pedagogical/reference implementation of Eqs. (1)–(5), not production-hardened router middleware.

---

### `D-08`: Production Deployment Value & Systems Latency (`A098` vs. `e08_e09_timing_summary.json` & `minimal_final_router.py`)
- **Disagreement:** `A098` issues **`NO-GO` for production deployment of `EWMA-PM` and `RepairedGuard_TrainP99`**, warning that `EWMA-PM` injects `17.53%` request churn without reliable LODO gain (`-1.1378 pp` on `xRouteBench`, `-0.2306 pp` at `T=1000` ID stationary), `TrainP99` worsens `max_trace_br` (`1.1698` vs `1.0561`), and `0.21 ms/q` omits `3.62–9.54 ms/q` TF-IDF/SVD feature latency and missing `n_queries`/p95 dispersion.
- **Formal Resolution (`UPHELD`):** Adopt **`NO-GO` for deploying `EWMA-PM` or `TrainP99` as general production safety/quality boosters**. Recommend in production **only**: (1) dev-tuned fixed dual pacing (`Eq. 2`), (2) `Tier 2` public-tariff ingestion (`TariffInformed`) when vendor rate cards change, (3) hard ex-ante `max_tokens` caps + $\$0$ abstention for strict SLA budgets, and (4) reporting total feature+step CPU latency (`3.83–9.76 ms/query`, `262.79 MB` peak RSS) alongside step-only `0.21 ms/query`.

---

### `D-09`: Counterfactual Metadata Omission in Serialized JSONs (`A097`, `A069`)
- **Disagreement:** `e04_fresh_summary.json`, `e04b_e05b_summary.json`, `e05_mechanism_summary.json`, and `final_novelty_justification.md` contain zero occurrences of `"counterfactual"`, whereas `prereg.yaml:52` and `experiment_report_omega_infinity.md:7-8` / `final_research_synthesis.md:8-9` enforce counterfactual labeling.
- **Formal Resolution (`UPHELD`):** Every verdict, table, Q&A, and manuscript revision directive in `09_FINAL_VERDICT/` explicitly tags `ID_TariffShift`, `LODO_TariffShift`, `E05`, and `E05b` as **counterfactual price-revision simulations** over fixed authentic prompts, quality outcomes, and token counts, and logs the missing JSON metadata keys as a disclosed reporting limitation.

---

### `D-10`: External Submission Documents Locked, `arXiv:2604.09613`, & `U52`/`U53` Defense Readiness (`A095`, `A096`, `A097`)
- **Disagreement:** While `PROJECT_OMEGA_INFINITY/` is internally clean (`0` affirmative `arXiv:2604.09613` citations; `C02` + `C01` invariants aligned; `08_STUDENT_MASTERY/` complete), all external submission files (`README.md`, `thesis/`, `paper/`, `synopsis/`, `viva/`, `learning_guide/`, `literature/`, `validation/`, `author_omega/`) remain **100% unmodified** by strict scope lock. They still carry falsified `C01`/`+1.64 pp`/`6/7 virgin` headlines, `9` active violations of withdrawn `arXiv:2604.09613`, blank placeholders (`U47`), `U52` sole-authorship contradictions, and stale `Option 2` viva materials (`U53`).
- **Formal Resolution (`UPHELD — CONDITIONAL HOLD`):** Classify the **scientific audit inside `PROJECT_OMEGA_INFINITY/`** as **`COMPLETE / DEFENSIBLE UNDER C02`**, and classify **M.Tech submission & defense readiness on external disk** as **`NOT READY / BLOCKED ON HUMAN SIGNOFF`**, gated by the explicit checklist in [`final_recommendations.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/09_FINAL_VERDICT/final_recommendations.md).
