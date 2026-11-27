# Path B Development Candidate Registry & Tournament Analysis (Split 101 Only)

**Date:** `2026-11-26`  
**Contamination Policy:** Strictly restricted to **dev split `101`** of `SPROUT-o3mini` and `RouterBench-0shot`. Zero exposure to `FusionBench`, `AutoBench-2026-10`, Tier-B internal holdouts, `LLMRouter-QA-Bench`, or `FusionBench partial_test`.  
**Source Data:** [dev_tournament.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/dev_tournament.csv) (`1,560` rows across 15 scenarios × 24 methods).

---

## 1. Full 24-Candidate Dev Summary (Mean Across Dev Split 101)

| Method | Family Role | Post-Q | $\Delta$ vs `PD-Base` (pp) | Budget Ratio | Cal Log-MAE | Probes | Probe % $B$ | Cut Delay | Hike Recov. | Shortlist Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `TrueC-PD` | Oracle Cost UB | 0.7755 | +1.471 | 0.9925 | — | 0.0 | 0.00% | 9.7 | 107.5 | **KEEP (Diagnostic UB)** |
| **`Agg-FS-PerModel`** | Per-Model Fixed-Share ($\alpha=0.02, \eta_w=2$) | **0.7688** | **+0.810** | 0.9973 | **0.3578** | 0.0 | 0.00% | 224.2 | 168.6 | **SHORTLIST (Primary Agg)** |
| `Agg-FS-3Exp` | 3-Expert Fixed-Share (incl. Identity) | 0.7677 | +0.698 | 0.9972 | 0.3716 | 0.0 | 0.00% | 263.8 | 201.8 | ELIMINATED (worse than 2-Exp PM) |
| **`Agg-FS-Global`** (`a02-e2`) | Global Fixed-Share ($\alpha=0.02, \eta_w=2$) | 0.7676 | +0.689 | 0.9969 | 0.3695 | 0.0 | 0.00% | 241.6 | 222.7 | **SHORTLIST (Global Ablation)** |
| `Agg-DiscHedge-g97` | Discounted Hedge ($\gamma_w=0.97$) | 0.7671 | +0.639 | 0.9964 | 0.3675 | 0.0 | 0.00% | 229.4 | 182.6 | ELIMINATED (dominated by FS-PM) |
| `Agg-FS-a03-e4` | Global Fixed-Share ($\alpha=0.03, \eta_w=4$) | 0.7671 | +0.633 | 0.9973 | 0.3732 | 0.0 | 0.00% | 247.9 | 291.8 | ELIMINATED (-0.225 pp Combined) |
| `Agg-DiscHedge-3Exp` | 3-Expert Discounted Hedge | 0.7670 | +0.626 | 0.9959 | 0.3672 | 0.0 | 0.00% | 199.4 | 165.5 | ELIMINATED (complexity) |
| **`Agg-Equal-Log`** | Equal 50/50 Log-Space Mixture | 0.7669 | +0.612 | 0.9978 | 0.3973 | 0.0 | 0.00% | 240.9 | 454.4 | **SHORTLIST (Static Agg Baseline)** |
| `Agg-Hedge-Global` | Standard Hedge (no Fixed-Share) | 0.7665 | +0.578 | 0.9967 | 0.3691 | 0.0 | 0.00% | 254.3 | 184.6 | ELIMINATED (slower recovery) |
| **`EWMA-PM`** | Existing Per-Model Baseline | 0.7664 | +0.570 | 0.9955 | 0.4018 | 0.0 | 0.00% | 188.6 | 160.8 | **KEEP (Existing Baseline)** |
| `EWMA-PM-Stale985` | EWMA + Wall-Clock Staleness Decay | 0.7664 | +0.569 | 0.9974 | 0.4034 | 0.0 | 0.00% | 255.5 | 164.0 | ELIMINATED (identical without probes) |
| **`BiCaR-Hier-Clip`** | Existing Coupled Hierarchical | 0.7662 | +0.545 | 0.9978 | 0.3790 | 0.0 | 0.00% | 280.2 | 362.5 | **KEEP (Existing Baseline)** |
| `Agg-Equal-Arith` | Equal 50/50 Arithmetic-Space | 0.7656 | +0.488 | 0.9974 | 0.3928 | 0.0 | 0.00% | 259.6 | 373.5 | ELIMINATED (`log_space` dominates) |
| **`BiCaR-Shared`** | Existing Pooled Contextual Baseline | 0.7638 | +0.302 | 0.9965 | 0.4365 | 0.0 | 0.00% | 209.8 | 499.9 | **KEEP (Existing Baseline)** |
| **`EWMA-Periodic40`** | Periodic Stale Probe Ablation | 0.7630 | +0.221 | 0.9985 | 0.4018 | 29.1 | 12.75% | **24.3** | 156.6 | **SHORTLIST (Explore Ablation)** |
| `EWMA-FixedEps02` | Uniform $\epsilon=0.02$ Probe | 0.7628 | +0.208 | 0.9967 | 0.4050 | 20.7 | 2.23% | 248.9 | 145.5 | ELIMINATED (misses rare arms) |
| **`EFRA-Shared`** | Salgado et al. (1988) Regularized RLS | 0.7608 | +0.001 | 0.9984 | 0.4966 | 0.0 | 0.00% | 242.8 | 525.5 | **KEEP (Strong RLS Control)** |
| **`PD-Base`** | Uncalibrated Primal-Dual Baseline | 0.7607 | 0.000 | 0.9972 | — | 0.0 | 0.00% | 273.5 | 551.7 | **KEEP (Reference Control)** |

---

## 2. Key Scientific Findings from Dev Exploration Refinement (Split 101 Only)

1. **Why Per-Model Fixed-Share (`Agg-FS-PerModel`) Dominated Global Aggregation and `BiCaR-Hier-Clip`:**
   - On **Combined Shift** (`RB_MBPP_mixed + 5x Yi-34B`), `EWMA-PM` loses (`-0.131 pp`) because it misses the prompt-driven `MBPP` inflation across unshocked arms; `BiCaR-Shared` misses the `5x` shock on `Yi-34B`; `Agg-FS-Global` is forced to share one global weight across all 11 arms (`+0.586 pp`). By contrast, `Agg-FS-PerModel` shifts weight toward `EWMA-PM` specifically on `Yi-34B` while retaining `BiCaR-Shared` on the 10 unshocked arms (`+1.291 pp`).
   - Across **Price Hikes** (`+1.578 pp` vs `EWMA-PM +1.245 pp`, `BiCaR-Hier-Clip +0.925 pp`), **Ridge LODO** (`+0.677 pp`), **HistGBR LODO** (`+0.408 pp` vs `BiCaR-Hier-Clip -0.035 pp`), and **Stationary ID** (`+0.179 pp`), `Agg-FS-PerModel` achieves the highest overall accuracy and lowest log-cost MAE (`0.3578`) without any coupled Gauss-Seidel leakage.
   - `log_space` combination beat `arith_space` (`+0.612 pp` vs `+0.488 pp`), matching the multiplicative exponential-cost formulation.

2. **Why `Budget-Aware Stale Exploration` Required Probe-Cap Calibration (and Its Fundamental Economic Trade-off):**
   - With `probe_cost_cap = 3.0 * b`, `EWMA-BA-Explore` blocked probing expensive frontier arms like `claude-3-5-sonnet` until late in the stream (`delay = 119–131` steps vs `24.3` for `Periodic40`), while still spending `~2.3%` of budget on `16` probes in non-cut regimes.
   - Testing a tighter-frequency, higher-cap upside-prioritized configuration on dev split 101 (`stale_threshold=100, min_gap=35, max_exp_frac=0.02, probe_cost_cap=12.0, min_q_upside=0.03, priority="upside_stale"`, `stale_gamma=0.985`):
     - On `SP_cut02_rare_claude35`: `Agg-FS-PM+Explore` improved to `0.8443` (`+0.32 pp` over `Agg-FS-PM` `0.8411`), and `EWMA+Explore` cut discovery delay from `472.5` to **`58.0`** steps (`67.25` on `SP_multi_prov_rev`).
     - On `RB_MBPP_mixed` (no price cut): `Agg-FS-PM+Explore` paid a small exploration tax (`0.6442` vs `0.6457`, `-0.15 pp`, `4.0` probes).
   - **Shortlist Decision:** Freeze both **`EWMA-BA-Explore`** and **`Agg-FS-PM+Explore`** with those dev-selected parameters alongside passive `Agg-FS-PerModel`, `Agg-FS-Global`, `Agg-Equal-Log`, and `EWMA-Periodic40` so final independent testing resolves honestly whether exploration helps or incurs net tax across unseen price-cut and non-cut regimes.
