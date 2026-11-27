# Project Omega Infinity (Path B) — M.Tech Viva Questions & Honest Defenses

This guide prepares you for **18 tough, realistic M.Tech thesis viva questions** — including hostile adversarial questions drawn directly from [`hostile_peer_review.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md), [`independent_verification_and_repro.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/independent_verification_and_repro.md), and [`failure_modes_verification.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/failure_modes_verification.md). Every answer is grounded strictly in verified experiments and source code.

---

## Section A: Hostile Empirical & Peer-Review Questions

### Q1. Why didn't `Fixed-Share` (`Agg-FS-PerModel`) beat `EWMA-PM` on `PB-4` or `PB-2`?
**Direct Honest Answer:**  
On `PB-4` Fresh (`n=46` cells), `Agg-FS-PerModel` achieved `+0.1266 pp` mean difference over `EWMA-PM`, **winning only `19/46` cells (`wilcoxon_p = 0.9674`, `p_holm_family = 1.000`)**. On `PB-2` non-dev (`n=10`), it gained `+0.1292 pp` (`5/10` wins, `p = 0.8457`). There are three technical reasons:
1. **Prediction-loss regret $\neq$ routing-policy regret:** `Fixed-Share` minimizes clipped log-cost error on the *currently chosen* arm $m_t$, but routing decisions depend on discrete $\arg\max_m (\hat{q}_m - \lambda_t \hat{c}_{t,m}^{\text{eff}})$ comparisons across *all* $M$ arms.
2. **Mixture drag & `alpha_share` floor:** Keeping a non-zero mixing share (`alpha_share=0.02`) and starting at `[0.5, 0.5]` forces `Agg-FS-PerModel` to blend `BiCaR-Shared` (which lags/leaks on single-model tariff shocks) during the transient recovery window, whereas pure `EWMA-PM` adapts directly at half-life `13.51` visits.
3. **Why did `Agg-FS-PerModel` pass global Holm vs `PD-Base` (`p_holm_global = 0.0481`) when `EWMA-PM` got `0.403`?** Because blending with `BiCaR-Shared` damped 4 small `PB4A/4D` losses of `EWMA-PM` (e.g., `popqa` HGB `-0.92 pp` vs `-2.34 pp`), flipping `32/46 -> 36/46` wins against `PD-Base` — even though head-to-head against `EWMA-PM`, `Agg-FS-PerModel` lost `27/46` cells (`19/46` wins).

---

### Q2. Why did `StaleArmExplorer` (`EWMA-BA-Explore` / `Agg-FS-PM+Explore`) hurt non-cut streams and even lose on fresh `PB-4`?
**Direct Honest Answer:**  
`StaleArmExplorer` is **empirically falsified** as a general default:
- Outside dev-tuned `SPROUT split=101` (`+0.32 pp` on `SP_cut02_rare_claude35`), `Agg-FS-PM+Explore` was **strictly worse than passive `Agg-FS-PerModel`** on `PB-1` Ridge Mixed (`-0.130 pp`, `3/10` wins, `wilcoxon_p = 0.0273`), `PB-2` (`-0.116 pp`, `3/10`), `PB-4` Fresh (`-0.082 pp`, `19/46`), `T=5000` (`0.6319` vs `0.6349`), and **`4/4` matched-spend Pareto curves (`PB-5`)**.
- **Root cause 1 (Non-cut exploration tax):** In streams without price cuts, probing stale high-quality expensive arms (`probe_cost_cap = 12.0 * target_b`, `min_q_upside = 0.03`) spends `1.1–2.6%` of total budget $B$ on overpriced calls (`probe_cost_frac_B`), forcing $\lambda_t$ upward and degrading quality on the remaining $97\text{–}99\%$ of queries.
- **Root cause 2 (Overfit thresholds):** Dev-tuned `probe_cost_cap: 3.0 -> 12.0` and `stale_threshold: 80 -> 100` overfit `SPROUT split=101`. On fresh `PB-4` price-cut regimes, `EWMA-BA-Explore` actually had a **slower** mean cut discovery delay (`323.0` steps) than passive `EWMA-PM` (`306.9` steps) and `Agg-FS-PerModel` (`293.6` steps).

---

### Q3. Why did `Receipt-Scalar` and `Receipt-IO` beat ALL your Path B calibrators on `PB-2` and `PB4B`?
**Direct Honest Answer:**  
On `PB2_TokenPriceDrift` (`8` regimes), `Receipt-IO` (`0.8388`) and `Receipt-Scalar` (`0.8387`) beat `Agg-FS-PerModel` (`0.8376`) and `EWMA-PM` (`0.8375`), with faster hike recovery (`107.3` vs `187.9` steps). On `PB4B_LLMRouterQA_Price` Ridge, `Receipt-Scalar` (`0.3790`) and `Receipt-IO` (`0.3787`) again beat `Agg-FS-PerModel` (`0.3777`).  
**Why?** Because `Receipt-Scalar` and `Receipt-IO` use **privileged extra telemetry** (`in_tok_true`, `out_tok_true`, and baseline tariffs `p_in_0, p_out_0`) to separate *tariff price changes* ($\$/1\text{M}$ tokens) from *token-length noise*! When you know `bill = n_in * p_in + n_out * p_out`, one API receipt immediately solves for the new rate (`gamma_rc=0.60, gamma_io=0.70`, no cross-query length variance). By contrast, `EWMA-PM` and `BiCaR` assume **only opaque scalar dollar bills $c_t$** are available (the universal lowest-common-denominator interface when providers bundle reasoning/cached/tool fees). Whenever itemized token receipts and rate cards are logged cleanly, `Receipt-IO` should be used instead of log-dollar smoothing! (Also, our audit caught that `run_final_evaluation.py:623` loaded token counts for `PB4D_FusionBench_PartialTest` but omitted `Receipt-Scalar`/`Receipt-IO` from `eval_methods` — an honest gap we report.)

---

### Q4. How much headroom does cost calibration actually have vs quality prediction?
**Direct Honest Answer:**  
On **token tariff shocks (`PB4B_LLMRouterQA_Price`)**, cost calibration captures substantial headroom: `TrueC-PD` offers `+8.65 pp` (Ridge) / `+8.22 pp` (HGB) over `PD-Base`, and `EWMA-PM` captures `+3.76` to `+4.06 pp` (`~44–49%` of cost-oracle headroom; `+11.9–13.5 pp` on cuts/revisions).  
However, on **static cross-domain LODO shifts**, headroom is **much smaller** and bounded by offline quality prediction ($\hat{q}_m \neq q_m$):
- On `PB-1` Ridge (`all3_splits`), `TrueC-PD` has only **`+0.91 pp`** headroom over `PD-Base` (vs `+20+ pp` for an omniscient quality+cost offline LP oracle). `BiCaR-Shared` captures `+0.20 pp` (`22%`), while `Agg-FS-PerModel` captures only `+0.13 pp` (`14%`).
- On `PB4A_LLMRouterQA_LODO` (`n=3` domains), `TrueC-PD` has **`+4.69` to `+5.65 pp`** headroom, yet **every** Path B calibrator gets **`~0.00 pp`** (`Agg-FS-PerModel`: `+0.03 pp` Ridge, `-0.25 pp` HGB). Why? Because in fresh QA corpora, residual cost variance comes from unpredictable query-specific answer length that our 8-dim SVD `bicar_ctx` representation cannot predict (`LogMAE` `0.5017` vs `0.5228`). Knowing *true* costs (`TrueC-PD`) helps, but online receipt-only prompt features cannot reconstruct unseen per-query token counts on short QA prompts.

---

### Q5. How do you defend Option E? Doesn't rejecting Options A, B, and C mean Path B failed?
**Direct Honest Answer:**  
Yes — Path B **did** fail its pre-registered superiority gates for Options A, B, and C, and **Option E** (retaining the core Two-Regime `EWMA-PM` vs `BiCaR-Shared` study) is the **only scientifically honest defense**:
- A thesis is evaluated on **scientific rigor and falsifiability**, not on forcing positive p-values. Notice we froze `frozen_protocol.json` with SHA-256 checksums (`frozen_protocol_lock.json`, `9/9` matched) *before* running `PB-1`–`PB-5` and pre-registered **Rule A–E** explicitly anticipating null outcomes.
- Under Option E, our thesis makes **four bulletproof contributions**:
  1. **Formal theory + empirical two-regime map** (`Observation 1`, `Theorem 1`, `Propositions 2–5`, and the `75/173` Gauss-Seidel leakage proof explaining why `EWMA-PM` beats `BiCaR-Hier` on shocks while `BiCaR-Shared` leads linear LODO).
  2. **Fresh zero-overlap external benchmark validation (`PB-4`)** confirming `EWMA-PM` tariff adaptation (`+3.76 pp` on `PB4B`, `p=0.0156`) and exposing the `0.00 pp` QA-LODO generalization boundary.
  3. **Honest negative falsification** of `Fixed-Share` decoupled aggregation (fails to beat `EWMA-PM` or `BiCaR-Shared`, `p=0.967` / `p=0.0488` loss; `Agg-Equal-Log` / `Agg-FS-Global` relegated to Option D convenience fallback) and `StaleArmExplorer` (dev-tuned lift collapses out-of-sample due to non-cut exploration tax).
  4. **Strong baseline benchmarking** showing `EFRA-Shared` excels on dormant-feature long horizons (`0.6399` at `T=5000`) and `Receipt-IO` dominates when token-level telemetry exists.

---

## Section B: Theory, Firewall & Statistical Audit Questions

### Q6. Why did `Agg-Equal-Log` (0 hyperparameters) beat `PD-Base` under 33-test Global Holm (`p = 0.0268`), while `EWMA-PM` got `0.403`?
**Answer:**  
Because Wilcoxon signed-rank tests depend on **consistency across cells** (ranks of positive vs negative differences), not just mean difference! On `PB-4` Pooled (`n=46`), `EWMA-PM` had a higher mean (`+1.242 pp`) than `Agg-Equal-Log` (`+1.109 pp`), **but** `EWMA-PM` suffered a few sharper negative losses on `PB4A/4D` (`popqa` HGB `-2.34 pp`), winning `32/46` cells (`raw_p = 0.0183`, `p_holm_global = 0.4030`). `Agg-Equal-Log` halved `EWMA-PM`'s variance by geometrically averaging it 50/50 with `BiCaR-Shared`, flipping borderline losses into `34/46` wins (`raw_p = 0.00081`, `p_holm_global = 0.0268`). However, on `PB-2` hike recovery, `Agg-Equal-Log` takes `455.7` steps vs `187.9` for `EWMA-PM`, so Option D is strictly a low-variance convenience wrapper, not a shock-optimal policy.

---

### Q7. How do you prove mathematically and empirically that there is zero `Q_true` or counterfactual leakage?
**Answer:**  
1. **Architecture (`path_b/src/router.py`):** Before arm selection (`lines 181–183`), `experts` and `agg` see only `psi` and `C_hat_arr[t]`. `C_true_arr` and `Q_true_arr` are indexed **only** at `[t, m_t]` (`lines 223–224`) after `m_t` is finalized. While line 233 passes `Q_true_arr[t, greedy_m]` into `explorer.record_outcome`, that updates only the post-hoc reporting counter `probe_q_delta_sum` (`exploration.py:169`), which is never read by `maybe_probe` or any expert.
2. **Unit Test (`test_zero_online_label_and_counterfactual_cost_leakage` in `test_path_b.py`):** Verifies bit-exact (`atol=1e-15`) invariance of `chosen`, `weight_trace`, `lam_trace`, and `c_realized` when (a) `Q_true` is replaced with uniform random noise, (b) `C_true[t, m != m_t]` is corrupted to `999.0` / `1e-7`, and (c) future `C_true[150:]` is multiplied by `10x` (first 150 steps unchanged).

---

### Q8. Explain the `75/173` Gauss-Seidel leakage formula intuitively and mathematically. Why couldn't clipping fix it?
**Answer:**  
Clipping cross-residuals to `[-clip_y, clip_y]` (`BiCaR-Hier-Clip`) only guarantees boundedness (`Prop 4`), **not** decoupling! Because `w_sh` and `w_m` share collinear intercepts (`Psi[:,0] = 1`, `Psi_m[:,0] = 1`) and `w_sh` updates **first** on `y_r - w_m[m_t]@psi_m`, a shock $\Delta$ on arm 1 leaks into `w_sh` while `w_m[1]` is shrunk by `reg_m=15.0` and decays slower (`gamma_m=0.985` vs `gamma_sh=0.992`). Solving the intercept-only steady state with visit rate $p_1$, $c_{\text{sh}} = (1-0.992)(30) = 0.24$, and $c_m = (1-0.985)(15) = 0.225$ yields:
$$w_{\text{sh}}^* = \frac{c_m}{(1+c_{\text{sh}})(1+c_m) - 1}\, p_1 \Delta = \frac{0.225}{0.519}\, p_1 \Delta = \frac{75}{173}\, p_1 \Delta \approx 0.4335\, p_1 \Delta.$$
This broadcasts `+w_sh` onto *all* unshocked arms (`+19.14%` cost inflation at hit 30 in the verified trace), degrading `BiCaR-Hier-Clip` by `-0.123 pp` (`p=0.0117`) vs `EWMA-PM` on `S2B+S3B` shock models.

---

### Q9. Why does `Theorem 1` require $\hat{q}_m = q_m$, and what breaks when $\hat{q}_m \neq q_m$?
**Answer:**  
When $\hat{q}_m = q_m$, Lemma 1 proves all regret comes from the cost-warping Lagrangian gap $\Delta_{\mathrm{Lag}}(x, m; \lambda^*)$. When offline quality predictions also err ($\hat{q}_m \neq q_m$) under domain shift, Lemma 1 adds an uncalibrated quality-ranking error term. Cost calibration only helps if $\hat{q}_m$ still preserves useful cross-model quality ordering OOD — which fails on `AutoBench` (where `19/20` models have negative cost-quality correlation $\mathrm{corr}(C,Q) < 0$, causing `TrueC-PD` itself to trail `PD-Base`: `0.9349` vs `0.9383` Ridge!) and on `PB4A` QA-LODO (`0.00 pp`).

---

### Q10. Why did `HistGBR` collapse LODO calibration gains compared to `Ridge`?
**Answer:**  
Because `HistGBR` already models nonlinear prompt-length and TF-IDF curvature offline during training! As quantified in `failure_modes_verification.md`, upgrading from `Ridge` to `HistGBR` cuts residual cost variance on RouterBench by `-56.2%` (`0.3905 -> 0.1709`) and shrinks shared query variance `%Q` (`79.40% -> 57.95%` on RouterBench; `39.59% -> 33.31%` on FusionBench). Leftover variance is mostly unpredictable query-model interaction `%E` (`37.7%–62.4%`), collapsing `TrueC-PD` headroom on FusionBench `S3A` from `+0.665 pp` down to `+0.195 pp`. Moreover, `Ridge + BiCaR-Shared` runs `16.8x` faster end-to-end (`3.09 ms/q` vs `52.10 ms/q` in `pb5_latency_clean.json`) and beats `HistGBR` in absolute LODO accuracy!

---

### Q11. Why did `Agg-FS-PerModel` statistically lose to `BiCaR-Shared` on non-dev `PB-1` Ridge Mixed (`-0.109 pp`, `p=0.0488`)?
**Answer:**  
On mixed-domain LODO without tariff shocks, `BiCaR-Shared` is the optimal specialist because it pools receipts across all $M$ arms to learn prompt-structure shifts (`%Q = 79.4%` on RouterBench). `Agg-FS-PerModel` maintains $M$ separate `(K=2)` weight vectors (`w[m]`), each starting at `[0.5, 0.5]` with `EWMA-PM` (which is blind to prompt structure and noisy on unvisited arms). Because each model $m$ receives fewer updates in `per_model` scope, `Agg-FS-PerModel` spends significant warmup mixing weight on `EWMA-PM` and experiences `Fixed-Share` switching variance (`Prop 3`), losing `-0.109 pp` (`3/10` wins, `p = 0.0488`) to standalone `BiCaR-Shared`.

---

### Q12. You found spend confounding (`p = 0.0385` on `PB-1`, `p = 0.0017` on `PB-4`). Does that invalidate your results?
**Answer:**  
It means unadjusted quality comparisons at a fixed target budget $b$ must be cross-checked on **matched realized spend**! On `PB-1`, `Agg-FS-PerModel` spent `+0.25%` (`+0.00249` budget ratio) more than `PD-Base` (`Spearman rho = +0.0945, p = 0.0385`). That is exactly why Path B includes **`PB-5` Matched-Spend Pareto integration** (`matched_spend_pareto_delta` in `stats.py`): on `RB_MBPP_mixed`, `Agg-FS-PerModel` holds `+2.26 pp` over `PD-Base` at matched spend (and `BiCaR-Shared` holds `+2.51 pp`), proving the cross-domain LODO gain is genuine and not a spend artifact — while also confirming `Agg-FS-PM+Explore` loses on `4/4` matched-spend Pareto curves!

---

### Q13. Why did `AutoBench-2026-10` still breach `1.288x` budget even with `train_p99_guard`?
**Answer:**  
**Proposition 5 (Ex-Ante Hard-Cap Impossibility):** Realized bills $c_{t, m_t}$ are revealed **post-call** after stochastic chain-of-thought reasoning tokens finish generating. On `AutoBench-2026-10` (`N=201`, `352.5x` cost span, `50/15/35` split -> `T_test ≈ 70` queries), a single unexpected reasoning trace can cost more than the entire remaining budget (`max_br = 1.3729` unguarded, `1.2879` with `p99Guard`). Only **provider-side `max_tokens` limits** or **prepaid account hard stops** can guarantee `Spend <= B` almost surely.

---

## Section C: Prior Art, Baselines & Engineering Questions

### Q14. Why did `EFRA-Shared` beat `BiCaR-Shared` and `Agg-FS-PerModel` on `PB1_LongHorizon5000` (`0.6399` vs `0.6349`)?
**Answer:**  
`BiCaR-Shared` uses a fixed scalar ridge anchor `reg_sh = 30.0` with `gamma_sh = 0.992`. Along rare or dormant feature directions over `T=5000` steps, `A_sh + 30*I` heavily shrinks weights toward zero, whereas `EFRA-Shared` (`Salgado et al., 1988`) dynamically resets and bounds the inverse covariance $P_t$ (`+ beta*I - delta*P^2`), maintaining faster sensitivity along sparse TF-IDF SVD directions (`LogMAE 0.1732` vs `0.1844`). However, like `BiCaR-Shared`, `EFRA-Shared` is a **pooled** linear model, so it fails completely on single-model tariff shocks (`PB-2`: `0.8122`, `PB4B` Ridge: `0.3382` vs `EWMA-PM` `0.3763`), leaving the Two-Regime boundary intact.

---

### Q15. How is Path B / BiCaR different from `ParetoBandit`, `DR-Sparse`, and `Liu et al. (arXiv:2604.08075)`?
**Answer:**  
- **vs `ParetoBandit` (Taberner-Miller, `arXiv:2604.00136`):** `ParetoBandit` uses primal-dual pacing + forgetting LinUCB + forced exploration on price cuts, **but requires online quality labels** $q_{t, m_t}$ to update LinUCB quality estimates. Path B operates under a **100% quality-label-free receipt-only firewall** (frozen $\hat{q}_m$).
- **vs `DR-Sparse` (Lee & Wong, `arXiv:2609.00662`):** `DR-Sparse` relies on **multi-model shadow audits** with quality & cost labels across a fraction $\rho$ of queries, whereas Path B observes only the single chosen arm's dollar receipt $c_t$.
- **vs `Liu et al.` (`arXiv:2604.08075`, Dual-Pool Token-Budget Routing):** Closest label-free calibrator! It uses per-category online **EMA** on `usage.prompt_tokens` (analogous to `EWMA-PM`) for short/long vLLM KV-cache pool dispatch rather than cumulative dollar knapsack pacing or contextual Ridge mixing. *(Note: `paper/references.bib` had cited withdrawn duplicate `arXiv:2604.09613`; our literature audit corrected this to canonical `arXiv:2604.08075` with the verified 6-author list.)*

---

### Q16. Why is `Agg-FS-PerModel` `9.33x` slower per step (`0.664 ms/q` vs `0.071 ms/q` for `EWMA-PM`)? Does it matter in production?
**Answer:**  
In [`pb5_latency_clean.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb5_latency_clean.json), `Agg-FS-PerModel` takes `0.66435 ms/q` (vs `0.07117 ms/q` for `EWMA-PM`, `0.10923 ms/q` for `BiCaR-Shared`, `0.27825 ms/q` for `Agg-FS-Global`). That `9.33x` routing-loop overhead comes from maintaining $M$ separate `(K=2)` weight/loss vectors, calling both `EwmaPmExpert` and `BiCaRSharedExpert` (including $19 \times 19$ Gram updates and periodic `np.linalg.solve`), and computing `exp` normalizations per step. End-to-end, TF-IDF+SVD featurization (`2.761 ms/q`) and `Ridge` (`0.224 ms/q`) / `HistGBR` (`49.231 ms/q`) dominate (`3.65` vs `3.06 ms/q` E2E Ridge, `+19.4%`). Still, paying `+0.59 ms/q` (`9.33x` routing overhead) for a statistically null effect (`p = 0.967`) fails Occam's razor.

---

### Q17. Why did `split_seed=101` inflate Path B's `PB-1` numbers, and how did you prevent contamination?
**Answer:**  
`split_seed=101` of `SPROUT` and `RouterBench` was used during the `1,560`-run dev tournament and manual tuning of `StaleArmExplorer`. Including `101` in `all3_splits` makes `Agg-FS-PerModel` on `PB-1` Ridge Mixed look significant (`+0.359 pp`, `p = 0.0137`), whereas on pure non-dev holdout splits `{202, 303}` it drops to `+0.326 pp` (`p = 0.0840`, `p_holm = 0.420`) and **loses** to `BiCaR-Shared` (`-0.109 pp`, `p = 0.0488`). To guarantee zero contamination on external benchmarks, we froze [`frozen_protocol.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/config/frozen_protocol.json) with SHA-256 hashes (`9/9` verified), separated dev vs non-dev `{202, 303}`, and verified `0` `prompt_hash` and `0` 200-char-prefix overlaps across all `11,010` `PB-4` fresh rows (`LLMRouterQA-NQPopQA`, `LLMRouterQA-MultiHop`, `FusionBench-PartialTest`).

---

### Q18. What is the single biggest limitation of your `PB4D_FusionBench_PartialTest` evaluation?
**Answer:**  
Two honest limitations documented in [`hostile_peer_review.md`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/hostile_peer_review.md):
1. `FusionBench-PartialTest` has only `661` clean prompts, which `run_final_evaluation.py:645` bootstrap-resamples with replacement to `T=1000`, and `n=5` shock regimes give a minimum possible two-sided Wilcoxon $p_{\min} = 2^{-(5-1)} = 0.0625$ (structurally underpowered for standalone significance).
2. `run_final_evaluation.py:623` loaded token counts for `PB4D` (`return_tokens=True`) but omitted passing them to `eval_methods` for `Receipt-Scalar`/`Receipt-IO`. Being upfront about both gaps in our thesis ensures complete transparency.
