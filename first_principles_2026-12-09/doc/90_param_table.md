# Parameter summary table

Columns:
- **Origin:** T-dev = chosen after development results on the same benchmarks; T-val = validation-tuned by a recorded rule; Arb = no recorded justification; Math = fixed by derivation.
- **Sensitivity** comes from the one-at-a-time sweep (C1) on the reduced grid.

| Parameter | Value | Origin | Sensitivity | Evidence |
|---|---|---|---|---|
| T | 1500 | Arb | robust (near-optimal); best 1500, range 0.18 pp | figures/sweep_T.png |
| aff_slack | 1.15 | Arb | robust (flat); best 1000000000.0, range 0.00 pp | figures/sweep_aff_slack.png |
| clip_corr | [−2.2, 2.5] | T-dev (D06; pilot ±3.5) | robust (flat); best (-1, 1), range 0.09 pp | figures/sweep_clip_corr.png |
| clip_y | 3 | T-dev (D06; pilot 4) | robust (flat); best 1, range 0.13 pp | figures/sweep_clip_y.png |
| ema_beta | 0.10 | Arb | moderate (moderate); best 0.01, range 1.21 pp | figures/sweep_ema_beta.png |
| eta | 0.02 | T-dev (Stage-F pilot: 0.25 → 0.02) | fragile (fragile); best 0.002, range 11.21 pp | figures/sweep_eta.png |
| ewma_gamma_pm | 0.95 | Arb | robust (flat); best 0.999, range 0.07 pp | figures/sweep_ewma_gamma_pm.png |
| ewma_reg_pm | 2.0 | Arb | robust (flat); best 20.0, range 0.08 pp | figures/sweep_ewma_reg_pm.png |
| gamma_m | 0.985 | T-dev (D06) | robust (flat); best 0.9, range 0.07 pp | figures/sweep_gamma_m.png |
| gamma_sh | 0.992 | T-dev (D06) | robust (near-optimal); best 1.0, range 0.18 pp | figures/sweep_gamma_sh.png |
| hard_cap | on | Arb | robust (flat); best False, range 0.02 pp | figures/sweep_hard_cap.png |
| lam_init_mult | 1× (validation bisection) | Math/Arb | robust (flat); best 0.0, range 0.08 pp | figures/sweep_lam_init_mult.png |
| lam_max_num | 100/b | Arb | robust (flat); best 3, range 0.00 pp | figures/sweep_lam_max_num.png |
| pathwise_exp | 1.5 | Arb | robust (flat); best 0.0, range 0.04 pp | figures/sweep_pathwise_exp.png |
| pi_ood | 0.4 | Arb | fragile (fragile); best 0.0, range 14.09 pp | figures/sweep_pi_ood.png |
| pm_cols | (3,) non-ASCII | T-dev (Chinese-Eval) | robust (flat); best (0,), range 0.06 pp | figures/sweep_pm_cols.png |
| reg_m | 15 | T-dev (D06) | robust (near-optimal); best 10000.0, range 0.18 pp | figures/sweep_reg_m.png |
| reg_sh | 30 | T-dev (D06) | robust (near-optimal); best 10, range 0.24 pp | figures/sweep_reg_sh.png |
| reserve_factor | 0.5 | Arb | robust (flat); best 0.0, range 0.00 pp | figures/sweep_reserve_factor.png |
| resolve_every | 5 | Arb | robust (flat); best 10, range 0.06 pp | figures/sweep_resolve_every.png |
| warmup_resolve | 20 | Arb | robust (flat); best 5, range 0.06 pp | figures/sweep_warmup_resolve.png |
