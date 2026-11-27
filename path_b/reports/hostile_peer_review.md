# Hostile Scientific Peer Review & Selection Verdict — Project Omega Infinity (Path B)

**Reviewer:** Hostile Scientific Peer Reviewer & Acceptance Gate Auditor (Division F, Agent 45 & Division G, Agent 50)  
**Date:** `2026-11-26`  
**Audit Target:** `path_b/` codebase, frozen protocol (`frozen_protocol.json`), `16,145` final evaluation runs (`PB-1`–`PB-5`), `1,560` dev tournament runs, `literature_and_novelty_matrix.md`, `fresh_benchmark_report.md`, and `failure_modes_verification.md`.

---

## 1. Executive Verdict

**Path B as a flagship improvement over original Option 2 (`BiCaR`) must be REJECTED for Options B and C, and DEMOTED for unconditioned Option A.**  

Specifically, when subjected to non-dev holdouts (`{202, 303}`), `33`-test Holm-Bonferroni multiplicity control, fresh untouched external benchmarks (`LLMRouter-QA-Bench` + `FusionBench partial_test`), matched-spend Pareto curves (`PB-5`), and heavy-tail stress tests (`AutoBench-2026-10`):

1. **Opportunity B (`EWMA-BA-Explore`) and Combined Opportunity A+B (`Agg-FS-PM+Explore`) are empirically falsified as general defaults.** Outside dev-tuned `SPROUT` rare-arm cuts, `Agg-FS-PM+Explore` is **strictly worse than passive `Agg-FS-PerModel`** on `PB-1` Ridge Mixed (`-0.130 pp`, `3/10` wins, `wilcoxon_p = 0.0273`), `PB-2` (`-0.116 pp`, `3/10`), `PB-4` Fresh (`-0.082 pp`, `19/46`), `T=5000` (`0.6319` vs `0.6349`), and **`4/4` matched-spend Pareto curves (`PB-5`)**. Even on fresh `PB-4` price-cut regimes, `EWMA-BA-Explore` had a **slower** mean cut discovery delay (`323.0` steps) than passive `EWMA-PM` (`306.9`) and `Agg-FS-PerModel` (`293.6`).
2. **Opportunity A (`Agg-FS-PerModel`) fails dual-regime statistical dominance.** Nowhere in `PB-1`, `PB-2`, `PB-3`, or `PB-4` does `Agg-FS-PerModel` beat `EWMA-PM` with statistical significance (`PB-4` Fresh `n=46`: `+0.127 pp`, `19/46` wins, `wilcoxon_p = 0.9674`; `PB-2` `n=10`: `+0.137 pp`, `4/10` wins, `p = 0.9219`). Worse, on unseen `PB-1` non-dev `{202, 303}` Ridge Mixed LODO (`n=10`), `Agg-FS-PerModel` **statistically loses to `BiCaR-Shared`** (`-0.109 pp`, `3/10` wins, `wilcoxon_p = 0.0488`) and fails Holm vs `PD-Base` (`p_holm_family = 0.4199`, `p_holm_global = 1.0`).
3. **Rule D (`0.05 pp` / statistical indistinguishability) strips away `Agg-FS-PerModel`'s justification over `Agg-FS-Global` / `Agg-Equal-Log`.** `Agg-FS-PerModel` (`0.664 ms/q` step time, `9.33x` slower than `EWMA-PM`) is within `0.007–0.04 pp` of `Agg-FS-Global` on `PB-1` (`0.7287` vs `0.7286`) and `PB-4` HGB (`0.3704` vs `0.3700`) and statistically indistinguishable across every suite (`p = 0.232–0.695`).
4. **Where Path B DOES add real value:** First, its **fresh external benchmark curation (`PB-4`)** and **receipt-based baseline parity (`Receipt-Scalar`, `Receipt-IO`)** provide genuine external validation (confirming `EWMA-PM` +11–14 pp tariff adaptation on `LLMRouter-QA` while exposing `0.00 pp` QA-LODO failure despite `+5 pp` `TrueC-PD` headroom). Second, **if** a single no-manual-switch wrapper over `EWMA-PM` + `BiCaR-Shared` is desired for deployment convenience, **`Agg-Equal-Log` / `Agg-FS-Global` (Option D)** preserves `p_holm_global = 0.0268` (`Agg-Equal-Log` vs `PD-Base` on `PB-4`) without claiming algorithmic breakthrough.

---

## 2. Red-Team Attack Across All Eight Vectors (Section 25)

### Vector 1 — Existing Equivalent Algorithms & Primitive Novelty
- **Verdict: ZERO PRIMITIVE NOVELTY.** Every component in `path_b/src/{experts,aggregation,exploration,router}.py` is standard prior art, explicitly acknowledged in [literature_and_novelty_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/literature_and_novelty_matrix.md):
  - `Fixed-Share` (`Herbster & Warmuth, 1998`), `Hedge` (`Freund & Schapire, 1997`), `Discounted Hedge` (`Cesa-Bianchi & Lugosi, 2006`).
  - `EwmaPmExpert` = per-arm EMA (`Liu/Chen et al., 2026`, `arXiv:2604.08075`; `references.bib` had cited withdrawn duplicate `arXiv:2604.09613`, caught in audit) + time-gap discounting (`Garivier & Moulines, 2011`).
  - `BiCaRSharedExpert` = `D-LinUCB` point estimator (`Russac et al., 2019`); `EfraSharedExpert` = `EFRA` (`Salgado et al., 1988`); `_step_pacer` = dual mirror descent (`Balseiro et al., 2023`).
- **Hostile Attack on System Novelty:** Path B's claimed architectural novelty rests on (a) decoupling `EWMA-PM` and `BiCaR-Shared` via log-residual Fixed-Share under a quality-label-free receipt-only firewall (unlike `ParetoBandit` `arXiv:2604.00136`, `DR-Sparse` `arXiv:2609.00662`, `ADP-HT` `arXiv:2611.05835`, `PILOT`, `BaRP`, `WISERouter`, all of which require online quality/reward or multi-arm audit feedback), and (b) budget-gated stale-arm probing. Since (b) fails empirical out-of-sample tests (Vector 4 & 6), **only (a) survives — and even (a) fails to significantly outperform `EWMA-PM` or `Agg-Equal-Log` (a 0-hyperparameter 50/50 geometric average)!**

### Vector 2 — Test-Set Contamination & Dev Tuning Overfit
- **Data Hygiene Audit:** Fresh external datasets ([fresh_benchmark_report.md](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/path_b/reports/fresh_benchmark_report.md)) pass strict zero-overlap verification (`0` `prompt_hash` and `0` 200-char-prefix overlaps across `11,010` fresh/partial-test rows and all `data/raw/` files). Pre-evaluation protocol lock [frozen_protocol_lock.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/config/frozen_protocol_lock.json) matches `9/9` file SHA-256 hashes.
- **Dev Overfitting Exposed:**
  1. `SPROUT` and `RouterBench` `split_seed=101` were used for dev tournament selection (`1,560` runs) AND manual recalibration of `StaleArmExplorer` (`probe_cost_cap: 3.0 → 12.0`, `stale_threshold: 80 → 100`, `min_q_upside: 0.0 → 0.03`, `priority: "upside_stale"`). That tuned configuration lifted `SP_cut02_rare_claude35` on split `101` (`+0.32 pp`), yet **collapsed on fresh `PB-4` price cuts** (`EWMA-BA-Explore` delay `323.0` vs `EWMA-PM` `306.9` steps; `Agg-FS-PM+Explore` `-0.082 pp` vs `Agg-FS-PerModel`).
  2. Including `split_seed=101` in `"all3_splits"` (`PB-1`, `PB-2`) inflates Path B numbers relative to pure non-dev `{202, 303}`: e.g., on `PB-1` Ridge Mixed, `Agg-FS-PerModel` is `+0.359 pp` (`p=0.0137`) across `all3_splits` vs **`+0.326 pp` (`p=0.0840`, `p_holm=0.420`) on non-dev `{202, 303}`**, where it also **loses to `BiCaR-Shared`** (`-0.109 pp`, `p=0.0488`)!
  3. On `PB4D_FusionBench_PartialTest`, the `661` clean prompts are bootstrap-sampled with replacement to `T=1000` (`run_final_evaluation.py:645`), and `n=5` regimes yield a minimum possible two-sided Wilcoxon `p_min = 0.0625` (structurally underpowered).

### Vector 3 — Weak Baselines & Omitted Strong Controls
- **Strong Non-Path-B Baselines Actually Beat Path B:**
  - **`Receipt-Scalar` & `Receipt-IO` beat ALL Path B methods when token receipts are available:** On `PB2_TokenPriceDrift` (`8` regimes), `Receipt-IO` (`0.8388`) and `Receipt-Scalar` (`0.8387`) outperform `Agg-FS-PerModel` (`0.8376`), `EWMA-BA-Explore` (`0.8380`), and `EWMA-PM` (`0.8375`), with `107.3` vs `187.9` hike recovery steps! On `PB4B_LLMRouterQA_Price` Ridge, `Receipt-Scalar` (`0.3790`) and `Receipt-IO` (`0.3787`) again beat `Agg-FS-PerModel` (`0.3777`), `Agg-FS-PM+Explore` (`0.3776`), and `EWMA-BA-Explore` (`0.3775`).
  - **Code Audit Catch (`run_final_evaluation.py:623,667`):** `PB4D_FusionBench_PartialTest` loads `fb_in, fb_out, fb_pin, fb_pout = load_fusionbench_partial_test(return_tokens=True)` at line `623`, yet never passes them into `eval_methods` and omits `Receipt-Scalar`/`Receipt-IO` on `PB4D`!
  - **`BiCaR-Hier-Clip` ties or beats `Agg-FS-PerModel` on `PB-2` & `PB-1 HGB`:** Despite Path B's core narrative that Gauss-Seidel coupling hurts `BiCaR-Hier-Clip`, across all `10` `PB-2` regimes `BiCaR-Hier-Clip` (`0.8223`) equals `Agg-FS-PerModel` (`0.8223`, diff `-0.0014 pp`, `p=0.922`), beats `Agg-FS-PerModel` on `PB2_CombinedShift` (`0.7643` vs `0.7611`), and beats `Agg-FS-PerModel` on `PB-1` HGB (`0.7234` vs `0.7227`).
  - **`EFRA-Shared` (`Salgado et al., 1988`)** beats `Agg-FS-PerModel` on `PB-1` non-dev Ridge (`+0.211` vs `+0.111 pp`), `PB-1` HGB (`0.7234` vs `0.7227`), and `PB1_LongHorizon5000` (`0.6399` vs `0.6349`, `LogMAE 0.1732` vs `0.1844`) — showing that regularized RLS alone handles dormant features better than `BiCaR-Shared` (`0.6342`), though failing on tariff shocks (`PB-2`: `0.8122`, `PB-4`: `0.3659`).
  - **`TrueC-PD` is only a cost-oracle, not a label-using router:** No online-quality bandit (`ParetoBandit`/`DR-Sparse`) is run to quantify the cost of the quality-label-free constraint itself.

### Vector 4 — Counterfactual Feedback Leakage, Exploration Fairness & Spend Confounding
- **Feedback Firewall Verified Clean:** `test_path_b.py` proves bit-exact invariance (`1e-15`) to scrambled `Q_true`, corrupted unselected `C_true`, and future cost perturbations. Note `run_final_evaluation.py:233` passes `Q_true[t, greedy_m]` into `explorer.record_outcome` strictly for post-hoc `probe_q_loss_avg` logging (not read by `maybe_probe` or routing).
- **Exploration Fails Fairness & Economic Efficiency:** `StaleArmExplorer` injects `probe_cost_frac_B ≈ 1.1–2.6%` of total budget $B$ on probes that frequently misallocate budget in non-cut and multi-hop streams (`PB-4` price-cut probe cost `1.1%`, `PB-2` `1.9–2.6%`), yielding negative net quality vs passive `Agg-FS-PerModel` across `PB-1`, `PB-2`, `PB-4`, and `PB-5`.
- **Spend Confounding Detected (`spend_confounding` in `path_b_summary.json`):**
  - `PB1_AggFSPM_vs_PD`: `n=480`, `mean_dbr = +0.00249` (`+0.25%` higher spend!), `spearman_rho = +0.0945`, **`p = 0.0385`**.
  - `PB4_AggFSPME_vs_PD`: `n=368`, `spearman_rho = -0.1630`, **`p = 0.0017`**.
  - `PB2_EWMABA_vs_PD`: `n=90`, `spearman_rho = -0.1962`, `p = 0.0638`.
  - Thus, `PB-1` unadjusted `Agg-FS-PerModel` vs `PD-Base` deltas are mildly confounded by `+0.25%` higher realized spend (`PB-5` matched-spend Pareto is therefore mandatory, and on `PB-5` `Agg-FS-PerModel` does hold `+2.26 pp` over `PD-Base` on `RB_MBPP_mixed`).

### Vector 5 — Budget Overspending & Heavy-Tail Risks
- **Proposition 5 Confirmed — Tail Overruns Persist:**
  - `PB-1` (`N=480`) and `PB-4` (`N=368`) remain bounded (`max_br = 1.0475` and `1.0382`, `0% > 1.05`).
  - `PB-2` (`N=90`): `Agg-FS-PerModel` reaches **`max_br = 1.0999`** (`6.67% > 1.02`, `1.11% > 1.05`), worse than `PD-Base` (`1.0492`), `BiCaR-Shared` (`1.0638`), and `EWMA-PM` (`1.0821`).
  - `PB-3 AutoBench501535` (`N=72`): `Agg-FS-PerModel` hits **`max_br = 1.3729`** (`p99 = 1.3125`, `4.17% > 1.10`) vs `TrueC-PD` `1.0264` (`0% > 1.05`). Even with train-only `p99Guard`, `Agg-FS-PerModel` still reaches **`max_br = 1.2879`** (`2.78% > 1.10`)! Worse, on `AutoBench`, all calibrators underperform `PD-Base` (`0.9365` vs `0.9383` Ridge; `0.9294` vs `0.9315` HGB).

### Vector 6 — Selective Reporting, Multiplicity & Statistical Power
- **Global Holm (`33` tests) Exposes Thin Evidence:**
  - **Only 2 of 6 Path B methods pass `p_holm_global < 0.05` — and ONLY vs uncalibrated `PD-Base` on `PB-4` Pooled (`n=46`):** `Agg-Equal-Log` (`p_holm_global = 0.0268`, `+1.109 pp`, `34/46`) and `Agg-FS-PerModel` (`p_holm_global = 0.0481`, `+1.368 pp`, `36/46`).
  - **Every single head-to-head test vs `EWMA-PM` (`F3_Fresh_H2H_vs_EWMA`) is `p_holm_family = 1.000`** (`Agg-FS-PerModel` `wilcoxon_p = 0.9674`, `19/46` wins; `Agg-FS-Global` `0.9281`; `Agg-Equal-Log` `0.8967`). Why did `Agg-FS-PerModel` pass vs `PD-Base` while `EWMA-PM` got `p_holm_global = 0.403`? Because `Agg-FS-PerModel` damped 4 small `PB4A/4D` losses (`popqa` HGB `-0.92` vs `-2.34 pp`), flipping `32/46 → 36/46` wins against `PD-Base`, even though H2H against `EWMA-PM` it loses `27/46` cells (`19/46` wins)!
  - **Non-dev `PB-1` (`F4`) and `PB-2` (`F5`) fail family Holm completely:** `F4` (`p_holm_family >= 0.293`), `F5` (`p_holm_family >= 0.0684`; `Agg-FS-PerModel` `0.1367`).
  - **`PB4A` & `PB4C` QA-LODO Complete Null:** Despite `TrueC-PD` showing **`+4.69` to `+5.65 pp`** headroom on `PB4A_LLMRouterQA_LODO` (`n=3` domains) and `+1.21` to `+2.46 pp` on `PB4C_MultiHop_LODO`, **every** Path B method scores `~0.00 pp` (`Agg-FS-PerModel`: `+0.03 pp` Ridge, `-0.25 pp` HGB on `PB4A`; `-0.44 pp` Ridge, `+0.11 pp` HGB on `PB4C`). `BiCaR-Shared`'s 8-dim `bicar_ctx` SVD representation cannot capture query-specific token variance in fresh QA corpora (`LogMAE` `0.5017` vs `0.5228`).

### Vector 7 — Practical Effect Sizes, Computational Overhead & Complexity
- **Headroom Captured vs `TrueC-PD`:**
  - `PB-1` Ridge: `Agg-FS-PerModel` (`+0.13 pp`) captures only **`14%`** of `TrueC-PD` (`+0.91 pp`) and trails `BiCaR-Shared` (`+0.20 pp`).
  - `PB-4` Fresh (`n=46`): `Agg-FS-PerModel` (`+1.37 pp`) captures **`29%`** of `TrueC-PD` (`+4.75 pp`), barely `+0.13 pp` above `EWMA-PM` (`+1.24 pp`, `26%`).
- **Step Latency Overhead (`pb5_latency_clean.json`):** `Agg-FS-PerModel` step time is **`0.664 ms/q`** (`9.33x` slower than `EWMA-PM` `0.071 ms/q`, `6.08x` slower than `BiCaR-Shared` `0.109 ms/q`, `2.39x` slower than `Agg-FS-Global` `0.278 ms/q`). While amortized behind TF-IDF+SVD featurization (`2.761 ms/q`) into `3.65 vs 3.06 ms/q` (`+19.4%` E2E Ridge) and `52.66 vs 52.06 ms/q` (`+1.1%` E2E HGB), paying `9.3x` routing-loop overhead for a statistically null gain over `EWMA-PM` (`p=0.967`) is hard to justify in production.

### Vector 8 — Student M.Tech Viva Defensibility
- **Fragility of Defending Option A/B/C in a Viva:** If a thesis examiner asks: *"Show me one external benchmark where your `Agg-FS-PerModel` beats `EWMA-PM` with statistical significance, or where `StaleArmExplorer` improves matched-spend quality,"* **the student has zero affirmative answers** (`p = 0.967` on `PB-4`, `p = 0.922` on `PB-2`, `p = 0.084` on `PB-1`, `-0.08` to `-0.13 pp` loss from exploration). And if asked why `Agg-FS-PerModel` beats `Agg-FS-Global` (`+0.007 pp` on `PB-1`, `p = 0.355` on `PB-4`), the student cannot defend `M × K` per-model weights under Occam's razor.
- **Strength of Defending Option E (or Option D as a bounded appendix):** Defending **Option 2's mechanistic diagnosis** (Gauss-Seidel leakage proof, Two-Regime separation, `HistGBR` `%Q` attenuation, heavy-tail `Proposition 5` impossibility, **plus** Path B's fresh `LLMRouter-QA` validation and honest falsification of Fixed-Share gains & stale-arm probing) turns every negative result into a **strength of scientific rigor**.

---

## 3. Unvarnished Selection Verdict Among Options A / B / C / D / E (Section 20)

Evaluating each rule in `frozen_protocol.json` strictly against observed evidence:

| Option | Rule Criterion (Section 20) | Observed Verdict | Evidence Basis |
|---|---|---|---|
| **Option C** (*Combined `Agg-FS-PM+Explore`*) | Materially outperforms BOTH `Agg-FS-PerModel` and `EWMA-BA-Explore` without unacceptable non-cut tax | **REJECTED** | Worse than `Agg-FS-PerModel` on `PB-1` (`-0.130 pp`, `p=0.027`), `PB-2` (`-0.116 pp`), `PB-4` (`-0.082 pp`), `4/4` `PB-5` Pareto curves, and `T=5000`. |
| **Option B** (*`EWMA-BA-Explore` alone*) | Beats `EWMA-PM` on price cuts without degrading non-cut regimes; aggregation adds no value | **REJECTED** | Degrades `EWMA-PM` on `PB-2_NonDev` (`-0.133 pp`), `PB-1` (`-0.091 pp`), `PB-4` (`-0.001 pp`), fails to speed up `PB-4` cut discovery (`323.0` vs `306.9` steps), and loses `-0.107 pp` Pareto on `RB_MBPP_mixed`. |
| **Option A** (*`Agg-FS-PerModel` alone*) | Beats BOTH `EWMA-PM` and `BiCaR-Shared` on overall regime coverage without net harm | **NOT SUPPORTED / DEMOTED** | Fails to beat `EWMA-PM` significantly anywhere (`PB-4` `p=0.967`, `PB-2` `p=0.922`, `PB-1` `p=0.084`), **statistically loses** to `BiCaR-Shared` on non-dev `PB-1` mixed (`-0.109 pp`, `p=0.0488`), and fails Rule D separation vs `Agg-FS-Global` (`+0.007` to `+0.093 pp`, `p=0.232–0.695`). |
| **Option D** (*Simpler `Agg-FS-Global` or `Agg-Equal-Log`*) | Statistically indistinguishable from `Agg-FS-PerModel` within `0.05 pp` | **CONDITIONAL FALLBACK** | `Agg-FS-Global` is within `0.007–0.04 pp` of `Agg-FS-PerModel` on `PB-1` & `PB-4` HGB (`p > 0.23` everywhere, `2.4x` faster); `Agg-Equal-Log` has `0` hyperparameters (`p_holm_global=0.0268` on `PB-4`) but lags on `PB-2` hike recovery (`455.7` vs `187.9` steps). Defensible **only** as an engineering convenience wrapper if a single default without manual regime switching is required. |
| **Option E** (*Retain Original Empirical BiCaR Study*) | Path B fails to show a robust, reproducible improvement | **RECOMMENDED PRIMARY VERDICT** | **Scientifically strongest & most viva-defensible.** Path B fails to significantly improve over `EWMA-PM` (`p=0.967` fresh) or `BiCaR-Shared` (`-0.109 pp` non-dev LODO), fails QA-LODO (`0.00 pp`), trails `Receipt-Scalar`/`IO` on token tariffs, and breaches `1.37x` tails on `AutoBench`. Retain Option 2's Two-Regime thesis as the core scientific contribution, **incorporating** Path B's fresh external `PB-4` suite, `EFRA-Shared` check, and honest negative falsification of `Fixed-Share` / `StaleArmExplorer` as a high-rigor follow-up chapter or ablation. |

### Final Actionable Recommendation to Coordinator
1. **Do NOT claim Path B (`Agg-FS-PerModel`, `EWMA-BA-Explore`, or `Agg-FS-PM+Explore`) as a validated breakthrough.**
2. **Adopt Option E as the primary scientific verdict** (retaining Option 2's Two-Regime `EWMA-PM` vs `BiCaR-Shared` thesis core), supplemented by:
   - Path B's **zero-overlap `PB-4` fresh external benchmark suite** (`LLMRouter-QA-Bench`, `FusionBench partial_test`) as an external validation section confirming `EWMA-PM` tariff adaptation (`+3.76 pp` on `PB4B` Ridge; `+11.9–13.5 pp` on price cuts/revisions) and exposing `0.00 pp` QA-LODO generalization limits;
   - **Option D (`Agg-FS-Global` or `Agg-Equal-Log`)** noted strictly as a low-complexity engineering convenience baseline (avoiding manual regime selection) rather than a superior algorithm over the regime-matched single expert;
   - Explicit reporting of the **negative falsification of `StaleArmExplorer`** (works on synthetic rare-arm cuts, fails out-of-sample on `PB-4` and incurs non-cut/Pareto tax).
