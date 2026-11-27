# Label-Free Online Cost Calibration for Budget-Constrained Multi-LLM Routing: Regime Boundaries, Mixture Limits, and External Validation

**[TO BE COMPLETED BY CANDIDATE / SUPERVISOR]**  
*[Department / Institution — TO BE COMPLETED BY CANDIDATE / SUPERVISOR]*  
November 26, 2026

---

## Abstract

Production multi-LLM gateways route prompts across model portfolios whose API prices span two orders of magnitude, subject to cumulative dollar budgets. While prior online budget pacers assume correctness labels arrive after every request, production gateways rarely observe online quality feedback, whereas every completion returns its exact dollar bill. We investigate how far strictly quality-label-free, receipt-only online cost calibration resolves *heterogeneous cost-shift blindness*, where scalar shadow-price pacing incurs irreducible Karush–Kuhn–Tucker regret under domain- and model-varying billing shifts. Extending our two-regime analysis of per-model `EWMA-PM` versus shared contextual `BiCaR-Shared` with zero-overlap external benchmarks (`LLMRouter-QA-Bench` and `FusionBench partial_test`), regularized `EFRA-Shared` controls, decoupled `Fixed-Share` expert mixtures, and budget-aware stale-arm probing across five public multi-LLM benchmarks and diverse shift regimes, we establish sharp empirical boundaries. On external price-shock regimes, `EWMA-PM` improves linear-backbone accuracy by +3.76 percentage points over uncalibrated pacing. Although zero-parameter geometric averaging (`Agg-Equal-Log`) passes global Holm multiplicity control against uncalibrated pacing (`p = 0.0268`), `Fixed-Share` mixtures fail to significantly outperform `EWMA-PM` (`p = 0.9674`), lose to `BiCaR-Shared` on non-development domain shifts (`-0.11` percentage points, `p = 0.0488`), and stale-arm probing degrades matched-spend Pareto frontiers. We retain the regime-matched specialist rule bounded by four verified failure limits.

---

## 1. Introduction

Large language model (LLM) serving gateways dispatch prompts across candidate portfolios spanning cheap open-weight endpoints, compact chat models, and expensive reasoning models whose per-query API costs vary by `72.0x` on `RouterBench`, `119.0x` on `SPROUT-o3mini`, `205x` on `FusionBench`, and `352.5x` on `AutoBench-2026-10`. Maximizing answer quality subject to a cumulative dollar budget $B = Tb$ is fragile when predictors are calibrated offline: prompt distribution shifts and provider price changes cause static trade-off multipliers to exhaust budgets prematurely and fall back to the cheapest arm on `27.2%–40.6%` of requests.

Online Bandits with Knapsacks (BwK) and dual mirror-descent pacers avoid premature exhaustion by adjusting a shadow price $\lambda_t$ from cumulative spend feedback. However, recent online budgeted LLM routers—including `PILOT` (Panda et al., 2025), `BaRP` (Wei et al., 2025), `ParetoBandit` (Taberner-Miller, 2026), `DR-Sparse` (Lee & Wong, 2026), `WISERouter` (Li et al., 2026), `ADP-HT` (Qin et al., 2026), and `SLARouter` (Woisetschläger et al., 2026)—assume online correctness, preference, or shadow-audit quality feedback $y_t$. In multi-tenant serving gateways, online quality labels are rarely observed without prohibitive judge latency, whereas **every API completion deterministically returns exact token usage and the realized dollar bill $c_t$**.

This operational asymmetry defines **100% quality-label-free online budget-constrained routing**: quality and cost predictors $(\hat{q}_m(x), \hat{c}_m(x))$ are fit offline and frozen, and online updates observe only the realized bill $c_t$ of the single selected arm $m_t$. Building on our prior characterization of *Heterogeneous Cost-Shift Blindness* (`BiCaR`), this paper asks whether decoupling per-model and shared contextual experts via non-stationary expert aggregation (`Fixed-Share` / `Hedge`) and adding budget-gated stale-arm probing yields a universally superior label-free calibrator—or whether empirical out-of-sample testing reinforces a simpler two-regime boundary.

---

## 2. Why Scalar Pacers and Coupled Hierarchical Calibration Fail

### 2.1 Uniform Invariance vs. Heterogeneous KKT Impossibility

Let $\rho_m(x) = c_m(x)/\hat{c}_m(x)$ denote the realized-to-predicted billing ratio for model $m$ on prompt $x$. Under globally uniform scaling ($\rho_m(x) \equiv \kappa$), rescaling the dual multiplier $\tilde{\lambda} = \kappa\lambda^*$ preserves exact pointwise Lagrangian optimality and incurs zero asymptotic Karush–Kuhn–Tucker (KKT) regret (**Observation 1**). However, real domain shifts and tariff revisions are heterogeneous: median out-of-distribution billing ratios span `0.29x` to `12.03x` across held-out domains (for instance, short `MBPP` code prompts generate long completions that underprice costs by `4.11x–12.03x`, whereas long `RAGBench` factual contexts overprice costs by `0.32x–0.74x`), and single-model API price shocks shift one arm by `0.2x–5.0x` while competitors stay flat. **Theorem 1** proves that any static scalar multiplier or adaptive scalar trajectory $\lambda_t$ with mixing run-length $L \ll 1/\eta$ incurs strictly positive asymptotic KKT regret, inducing cross-slice starvation (**Proposition 2**), concavity-driven oscillation loss (**Proposition 3**), and unavoidable single-call budget breaches under heavy-tailed reasoning bills (**Proposition 5**).

### 2.2 Gauss–Seidel Interference in Coupled Hierarchical Calibration

To address both shared prompt-length bias and model-specific price drift simultaneously, `BiCaR-Hier-Clip` pairs a shared contextual ridge term $w_{\text{sh}}^\top \psi_t$ with per-model vectors $w_m^\top \psi_{m,t}$ via alternating Gauss–Seidel updates. Direct code and fixed-point analysis exposes why this coupling underperforms simple per-model smoothing (`EWMA-PM`) on `8/9` pooled tariff-shock models (exact Wilcoxon $p = 0.01172$, $-0.1226\text{ pp}$):
1. **Closed-Form Intercept Leakage:** Both $w_{\text{sh}}[0]$ and $w_m[m, 0]$ model intercept shifts in log-cost space. Under `BiCaR-Hier-Clip` defaults ($\gamma_{\text{sh}} = 0.992, \text{reg}_{\text{sh}} = 30.0$; $\gamma_m = 0.985, \text{reg}_m = 15.0$), a single-arm shock $\Delta$ visited with probability $p_1$ induces steady-state shared leakage $w_{\text{sh}}^* = \frac{75}{173} p_1 \Delta \approx 0.4335\,p_1\Delta$, broadcasting `+0.175` nats (`+19.14%` cost inflation) onto unshocked competitors after 30 hits.
2. **Adaptation Lag and Event-Time Staleness:** `BiCaR-Hier-Clip`'s per-model half-life (`45.86` visits) is `3.40x` slower than `EWMA-PM` (`13.51` visits, $\gamma_{\text{pm}} = 0.95, \text{reg}_{\text{pm}} = 2.0$), slowing $k=1$ shock separation by `3.74x`. Moreover, event-time updates decay an arm only when visited, leaving unvisited arms frozen (e.g., at `+0.9912` nats after `500` unvisited steps) and blind to price cuts on rare frontier models (`-0.331` to `-0.708 pp` on `SPROUT` multi-provider revisions).

---

## 3. Decoupled Mixture and Stale-Arm Exploration Investigation

To test whether the failures of `BiCaR-Hier-Clip` and passive `EWMA-PM` can be resolved without online quality labels, we evaluate two orthogonal, prior-art-grounded extensions under a strict receipt-only feedback firewall:

1. **Decoupled Log-Residual Expert Aggregation (`ExpertAggregator`):** We run `EwmaPmExpert` and `BiCaRSharedExpert` with zero shared mutable state: both predict log-corrections $\delta_{t,k} \in \mathbb{R}^M$ *before* arm selection, combine in log-residual space ($\hat{c}_{t,\text{eff}} = \hat{c}_t \odot \exp(\sum_k w_{t,k} \delta_{t,k})$), and update mixture weights *after* observing $c_t$ solely via pre-selection losses $\ell_{t,k} = \min(|\ln(c_t / \hat{c}_{t,k,m_t})|, 3.0)$ on the chosen arm $m_t$. We evaluate zero-parameter `Agg-Equal-Log` ($w_k = 1/K$), global `Fixed-Share` (`Agg-FS-Global`, $\alpha = 0.02, \eta_w = 2.0$; Herbster & Warmuth, 1998), and per-model `Fixed-Share` (`Agg-FS-PerModel`, maintaining $M \times K$ weights so one arm's tariff shock shifts toward `EWMA-PM` without displacing `BiCaR-Shared` on unshocked arms; Figure 1).
2. **Budget-Gated Stale-Arm Exploration (`StaleArmExplorer`) + Wall-Clock Staleness Decay:** To test price-cut discovery without online quality labels, `EwmaPmExpert` applies wall-clock decay `stale_gamma ** (gap - 1)` ($\gamma_{\text{stale}} = 0.985$) upon revisiting an arm after `gap` steps, paired with `budget_aware_stale` probing (`EWMA-BA-Explore`, `Agg-FS-PM+Explore`). A probe overrides greedy selection only when cumulative spend is within pace slack, remaining budget satisfies an ex-ante reserve margin, predicted probe cost is within `probe_cost_cap * b`, cumulative ex-ante probe spend is below `max_exp_frac * B`, arm staleness exceeds `stale_threshold`, and $\hat{q}_m(x_t) - \hat{q}_{\text{greedy}}(x_t) > \text{min\_q\_upside}$.

All candidate configurations were screened strictly on dev split `101` of `SPROUT-o3mini` and `RouterBench-0shot` (`1,560` dev runs) and SHA-256-locked in `frozen_protocol.json` prior to evaluating held-out splits and fresh external suites (`16,145` final evaluation runs across `PB-1`–`PB-5`). Every primitive—`Hedge`, `Fixed-Share`, `EWMA` (Liu et al., 2026, `arXiv:2604.08075`), `D-LinUCB` (Russac et al., 2019), `EFRA` (Salgado et al., 1988), and dual mirror descent (Balseiro et al., 2023)—is inherited prior art with zero primitive novelty claimed.

![Figure 1: Live expert weight adaptation on alternating tariff shocks (a) and combined domain-plus-shock shifts (b).](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/figures/fig_pb1_expert_weight_trajectories.png)

---

## 4. Multi-Tier and Fresh External Evaluation (`PB-1`–`PB-5`)

### 4.1 Experimental Protocol and Zero-Overlap Fresh Benchmarks

Our evaluation spans five suites across both linear (`Ridge`) and nonlinear (`HistGBR`) ex-ante backbones:
- **`PB-1` Retrospective LODO, Controls & Long Horizon (`6,477` rows):** `SPROUT-o3mini` and `RouterBench-0shot` across splits `{101, 202, 303}` (isolating non-dev `{202, 303}`), plus `Pure-ID`, `Uniform-5shot`, and `T=5,000` dormant-feature stability (`3,500` inactive steps) benchmarking `EFRA-Shared` and `Unb-RLS`.
- **`PB-2` Price Drift and Combined Shifts (`1,404` rows):** Eight token-tariff shock regimes (`Single/Multi/Asym Hike`, `Single/Rare Cut`, `Multi Revision`, `Gradual Drift`, `Alternating`) plus two combined domain-plus-shock regimes (`RB_MBPP_mixed+5x_Yi34B`, `SP_RAGBench_mixed+02x_claude35`), including `Receipt-Scalar` and `Receipt-IO` controls.
- **`PB-3` Retrospective `FusionBench-Train` & `AutoBench-2026-10` (`1,928` rows):** `8`-domain LODO on `FusionBench-Train` and `50/15/35` disjoint-split evaluation on `AutoBench-2026-10` (with and without train-only `p99Guard`).
- **`PB-4` Fresh Untouched External Benchmarks (`5,216` rows):** Three newly curated wide matrices totaling `1.246 MB` with verified `0` prompt-hash and `0` 200-char-prefix overlap against all prior datasets: `LLMRouter-QA-Bench` (`nq`+`popqa`, `6,313 × 5`, `3` domains: `PB4A` LODO and `PB4B` 8 price-shock regimes), `LLMRouter-QA-MultiHop` (`bamboogle`+`musique`, `4,036 × 5`, `2` domains: `PB4C` LODO and combined cut), and `FusionBench partial_test` (`661 × 20`, `14` domains after dropping `33` overlapping rows: `PB4D`, `5` regimes).
- **`PB-5` 7-Budget Matched-Spend Pareto & Clean CPU Timing (`1,120` rows):** Four scenarios across seven budgets, plus single-thread Apple M1 step and end-to-end latency profiling.

Statistical inference uses cluster-level two-sided exact Wilcoxon signed-rank tests across five pre-specified disjoint Holm-Bonferroni families (`33` tests total) plus a `33`-test global Holm sensitivity audit.

### 4.2 Main Findings Across Suites

Table `table_pb1_master_summary` and Figure 2 summarize cross-suite performance. Two overarching findings emerge:

| Method | `PB-1` Ridge | `PB-1` HistGBR | `PB-2` Price/Comb | `PB-4` Fresh Ridge | `PB-4` Fresh HGB | `PB-4` LogMAE |
|:---|---:|---:|---:|---:|---:|---:|
| `PD-Base` | 0.7274 | 0.7213 | 0.8139 | 0.3671 | 0.3649 | --- |
| `EWMA-PM` | 0.7276 | 0.7222 | 0.8210 | 0.3718 | 0.3679 | 0.5228 |
| `BiCaR-Shared` | **0.7294** | 0.7227 | 0.8159 | 0.3664 | 0.3661 | 0.5026 |
| `BiCaR-Hier-Clip` | 0.7286 | **0.7234** | **0.8223** | 0.3725 | 0.3682 | 0.5117 |
| `EFRA-Shared` | 0.7292 | **0.7234** | 0.8122 | 0.3659 | 0.3649 | 0.5494 |
| `Agg-Equal-Log` | 0.7281 | 0.7225 | 0.8211 | 0.3723 | 0.3685 | 0.5093 |
| `Agg-FS-Global` | 0.7286 | 0.7230 | 0.8215 | 0.3725 | 0.3700 | 0.5060 |
| `Agg-FS-PerModel` | 0.7287 | 0.7227 | **0.8223** | **0.3741** | 0.3704 | **0.5017** |
| `EWMA-BA-Explore` | 0.7267 | 0.7218 | 0.8215 | 0.3707 | 0.3677 | 0.5269 |
| `Agg-FS-PM+Explore` | 0.7282 | 0.7233 | 0.8212 | 0.3717 | **0.3706** | 0.5053 |
| `TrueC-PD` | 0.7365 | 0.7308 | 0.8342 | 0.4177 | 0.4106 | --- |

*Table 1 (`table_pb1_master_summary`): Mean routing quality and log-cost MAE across `PB-1`, `PB-2`, and `PB-4` (full fresh external breakdown in `table_pb2_fresh_external`).*

![Figure 2: Regime comparison of routing quality deltas relative to uncalibrated `PD-Base` across `PB-1`, `PB-2`, and `PB-4`.](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/figures/fig_pb2_regime_comparison.png)

1. **External Validation Confirms Tariff Adaptation (`PB4B`), While Pooled Mixtures Do Not Beat Specialists Head-to-Head:** On `PB4B_LLMRouterQA_Price` Ridge (`n=8`), `EWMA-PM` gains `+3.7595 pp` over `PD-Base` (`7/8` wins, $p_{\text{holm,family}} = 0.04688$; `+13.75 pp` on `QA_02x_Cut_RareExp`, `+13.50 pp` on `QA_Multi_Prov_Rev`), and `Agg-FS-PerModel` reaches `+3.9084 pp` (`8/8` wins, $p_{\text{holm,family}} = 0.04688$). Across all `PB-4` Pooled cells (`n=46`), only two tests survive `33`-test global Holm control against uncalibrated `PD-Base`: zero-parameter `Agg-Equal-Log` (`+1.1091 pp`, `34/46` wins, $p_{\text{holm,global}} = 0.02679$) and `Agg-FS-PerModel` (`+1.3682 pp`, `36/46` wins, $p_{\text{holm,global}} = 0.04814$). Crucially, however, **every head-to-head comparison against `EWMA-PM` fails completely** (`F3_Fresh_H2H_vs_EWMA`, $p_{\text{holm,family}} = 1.000$): `Agg-FS-PerModel` wins only `19/46` cells against `EWMA-PM` (`+0.1266 pp`, $p = 0.96742$), passing vs. `PD-Base` solely by damping four minor `PB4A/4D` losses (`popqa` HGB `-0.92` vs. `-2.34 pp`).
2. **Non-Dev Holdouts Reverse Mixture Dominance on `PB-1`:** When dev split `101` is excluded (`{202, 303}` only), `Agg-FS-PerModel` fails family Holm on `PB-1` Ridge mixed (`+0.3257 pp`, $p = 0.08398$, $p_{\text{holm,family}} = 0.41992$) and **statistically loses to `BiCaR-Shared`** (`-0.1094 pp`, `3/10` wins, $p = 0.04883$). Moreover, `Agg-FS-PerModel` (`0.66435 ms/q` online step time, `9.33x` slower than `EWMA-PM` at `0.07117 ms/q`; `table_pb5_latency_memory`, Figure 4) is statistically indistinguishable from `Agg-FS-Global` (`0.27825 ms/q`, within `0.007–0.04 pp` on `PB-1` and `PB-4` HGB, $p = 0.232–0.695$) and ties `BiCaR-Hier-Clip` across `PB-2` (`-0.0014 pp`, $p = 0.92188$).
3. **`EFRA-Shared` and Matched-Spend Pareto (`PB-5`):** `EFRA-Shared` stabilizes `T = 5,000` dormant features (`0.63991` vs. `BiCaR-Shared` `0.63418` and `Agg-FS-PerModel` `0.63490`; Figure 5a) and matches `BiCaR-Shared` on non-dev `PB-1` mixed (`+0.4671 pp`), yet fails on tariff shocks (`PB-2`: `-0.1688 pp`). On `PB-5` matched-spend Pareto (`RB_MBPP_mixed`, Figure 4a), `BiCaR-Shared` achieves `+2.5082 pp` over `PD-Base` (`+2.9566 pp` over `EWMA-PM`), ahead of `Agg-FS-PerModel` (`+2.2636 pp`). Meanwhile, mild spend confounding (`+0.249%` spend delta, $\rho = +0.0945, p = 0.0385$) confirms why matched-spend Pareto verification is essential.

![Figure 3: Price-cut discovery delay versus post-cut quality trade-off across `PB-2` and `PB-4` cut regimes (`table_pb3_price_cuts_exploration`).](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/figures/fig_pb3_price_cut_discovery.png)

![Figure 4: Seven-budget matched-spend Pareto frontier on `RB:MBPP Mixed` (a) and clean single-thread Apple M1 CPU latency (b).](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/figures/fig_pb4_pareto_and_latency.png)

---

## 5. Negative Boundaries and Falsification of Stale-Arm Probing

1. **Out-of-Sample Falsification of `StaleArmExplorer`:** On synthetic `PB-2` rare-arm cuts, `EWMA-BA-Explore` reduces discovery delay (`248.4 -> 54.4` steps on `0.2x claude35`; `535.4 -> 79.2` on `multi_prov_rev`) and beats `EWMA-Periodic40` (`+1.1626 pp`, `42/46` wins, $p < 10^{-5}$ on `PB-4`; Figure 3). Outside dev-tuned `SPROUT` cuts, however, probing incurs a systematic cost: `Agg-FS-PM+Explore` loses to passive `Agg-FS-PerModel` on `PB-1` Ridge mixed (`-0.1298 pp`, `3/10` wins, $p = 0.02734$), `PB-2` (`-0.1156 pp`), `PB-4` (`-0.0825 pp`, `19/46`), `T=5000` (`0.63187` vs. `0.63490`), and **`4/4` `PB-5` Pareto curves**. On fresh `PB-4` cut/rare/multi-revision regimes, `EWMA-BA-Explore` is even slower (`323.02` steps) than passive `EWMA-PM` (`306.94`) and `Agg-FS-PerModel` (`293.58`).
2. **Fresh QA-LODO Null (`PB4A`/`PB4C`) and `HistGBR` Attenuation:** Despite `+4.69` to `+5.65 pp` `TrueC-PD` headroom on `PB4A_LLMRouterQA_LODO` and `+1.21` to `+2.46 pp` on `PB4C_MultiHop_LODO`, all calibrators average `~0.00 pp` because 8-dim SVD context fails to predict query-level QA output lengths (`LogMAE = 0.5017`). Similarly, `HistGBR` absorbs prompt curvature, collapsing `PB-3` `FusionBench-Train` calibration to null (`+0.0109 pp`, $p = 0.54688$).
3. **Token-Receipt Baselines Outperform Log-Bill Calibrators:** When input/output token counts and tariffs are exposed, `Receipt-IO` (`0.8388`) and `Receipt-Scalar` (`0.8387`) beat every log-bill calibrator on `PB2_TokenPriceDrift` (`0.8376` `Agg-FS-PerModel`, `0.8375` `EWMA-PM`, cutting hike recovery from `186.6–223.1` to `107.6–110.9` steps) and on `PB4B` Ridge (`0.3790`/`0.3787` vs. `0.3777`).
4. **Heavy-Tail Budget Breaches (`AutoBench-2026-10`):** Confirming Proposition 5 (`table_pb4_budget_tails`, Figure 5b), `Agg-FS-PerModel` stays bounded on `PB-1` (`max_br = 1.0446`) and `PB-4` (`1.0185`), yet reaches `1.0999` on `PB-2` and `1.3729` (`p99 = 1.3125`, `4.17% > 1.10`) on `PB3_AutoBench501535`—falling only to `1.2879` under train-only `p99Guard` (versus `TrueC-PD` `1.0264`). Negative within-model cost–quality correlation (`19/20` models, mean $r = -0.2085$) also leaves all calibrators below `PD-Base` (`0.9383` Ridge, `0.9315` HGB).

![Figure 5: Long-horizon `T=5,000` dormant-feature stability (a) and worst-case stream budget ratio across suites (b).](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/figures/fig_pb5_stability_and_tails.png)

---

## 6. Conclusion

Under rigorous multiplicity control (`33`-test Holm-Bonferroni), non-dev holdouts, and zero-overlap external validation, decoupled `Fixed-Share` mixtures and budget-gated stale-arm probing do not justify replacing regime-matched single experts. We retain the **Two-Regime BiCaR Rule (Option E)**—deploying lightweight `EWMA-PM` (`0.071 ms/q`) for API tariff drift and `BiCaR-Shared` (`0.109 ms/q`, or `EFRA-Shared` for dormant-feature horizons) for linear-backbone domain shifts, and using `Receipt-IO`/`Receipt-Scalar` whenever token tariffs are exposed—while noting zero-parameter `Agg-Equal-Log` (Option D) solely as a bounded single-configuration convenience wrapper. Future work should target provider-side `max_tokens` tail guards and direct token-length modeling for fresh QA corpora.

---

## References

1. Agarwal, A., Luo, H., Neyshabur, B., & Schapire, R. E. (2017). Corralling a Band of Bandit Algorithms (*CORRAL*). *COLT*.
2. Agrawal, S., & Devanur, N. R. (2016). Linear Contextual Bandits with Knapsacks. *NeurIPS*.
3. Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). The Nonstochastic Multiarmed Bandit Problem (*EXP3/EXP3.S*). *SIAM J. Comput.*
4. Badanidiyuru, A., Kleinberg, R., & Slivkins, A. (2013). Bandits with Knapsacks. *FOCS*.
5. Balseiro, S., Lu, H., & Mirrokni, V. (2023). The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems. *Operations Research*, 71(1), 101–119.
6. Besbes, O., Gur, Y., & Zeevi, A. (2014). Stochastic Multi-Armed-Bandit Problem with Non-stationary Rewards. *NeurIPS*.
7. Cesa-Bianchi, N., & Lugosi, G. (2006). *Prediction, Learning, and Games*. Cambridge University Press.
8. Cesa-Bianchi, N., Gaillard, P., Lugosi, G., & Stoltz, G. (2012). Mirror Descent Meets Fixed Share. *NeurIPS*.
9. de Rooij, S., van Erven, T., Grünwald, P. D., & Koolen, W. M. (2014). Follow the Leader If You Can, Hedge If You Must (*AdaHedge*). *JMLR*.
10. Feng, T., et al. (2026). FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data (*FusionBench*). *TMLR* (`arXiv:2507.10540`).
11. Freund, Y., & Schapire, R. E. (1997). A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (*Hedge*). *JCSS*.
12. Garivier, A., & Moulines, E. (2011). On Upper-Confidence Bound Policies for Switching Bandit Problems. *ALT*.
13. Guha, N., et al. (2024). Smoothie: Label Free Language Model Routing. *NeurIPS* (`arXiv:2412.04692`).
14. Herbster, M., & Warmuth, M. K. (1998). Tracking the Best Expert (*Fixed-Share*). *Machine Learning*, 32(2), 151–178.
15. Horita, E., Sumiya, K., Urakami, H., & Mitsuishi, S. (2004). A Leaky RLS Algorithm: Its Optimality and Implementation. *IEEE TSP*.
16. Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. `arXiv:2403.12031`.
17. Lai, B., & Bernstein, D. S. (2024). Generalized Forgetting Recursive Least Squares. *IEEE TAC* (`arXiv:2308.04259`).
18. Lee, C. H., & Wong, P. (2026). Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets (*DR-Sparse*). `arXiv:2609.00662`.
19. Li, Y., Gao, Z., & Lakshmanan, L. V. S. (2026). WISERouter: LLM Routing with Workload Budget Constraint. `arXiv:2607.23765`.
20. Liu, S., Jiang, J., & Li, X. (2022). Non-Stationary Bandits with Knapsacks. *NeurIPS*.
21. Liu, X., He, B., Liu, X., Luo, A., Zhang, H., & Chen, H. (2026). Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving. `arXiv:2604.08075` (canonical active record; supersedes withdrawn `arXiv:2604.09613`).
22. Panda, P., et al. (2025). Adaptive LLM Routing under Budget Constraints (*PILOT*). *EMNLP Findings* (`arXiv:2508.21141`).
23. Qin, H., et al. (2026). Pathwise-Budgeted LLM Routing: Online Allocation with K-Bit Tail-Cost Learning (*ADP-HT*). `arXiv:2611.05835`.
24. Russac, Y., Vernade, C., & Cappé, O. (2019). Weighted Linear Bandits for Non-Stationary Environments (*D-LinUCB*). *NeurIPS*.
25. Salgado, M. E., Goodwin, G. C., & Middleton, R. H. (1988). Modified Least Squares Algorithm Incorporating Exponential Resetting and Forgetting (*EFRA*). *Int. J. Control*.
26. Somerstep, S., et al. (2025). CARROT: A Cost Aware Rate Optimal Router (*SPROUT*). `arXiv:2502.03261`.
27. Taberner-Miller, A. (2026). ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving. `arXiv:2604.00136`.
28. Vovk, V. (1990, 1998, 2001). Aggregating Strategies / Game of Prediction / Competitive On-line Statistics. *COLT* / *Int. Stat. Rev.*
29. Wei, W., et al. (2025). Learning to Route LLMs from Bandit Feedback (*BaRP*). `arXiv:2510.07429`.
30. Woisetschläger, H., et al. (2026). Cost-Optimal LLM Routing with Limited User Feedback (*SLARouter*). `arXiv:2606.19376`.
