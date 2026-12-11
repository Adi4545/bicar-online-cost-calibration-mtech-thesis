# Synopsis fixes 2026-12-11 — experiment 3: BiCaR-Hier on X4v2 (pinned env)

* Protocol: `PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_x4_v2_clean.py` unchanged except that one policy,
  `ExtraTrees|ValTuned|BiCaR-Hier`, is added (its own validation-tuned η, same ETA_GRID and feasibility rule as BiCaR-Shared),
  see `scripts/run_x4_v2_with_hier.py` (text patch, asserted) and `scripts/x4v2_hier_common.py`.
* BiCaR-Hier here = the X4v2 BiCaR-Shared block unchanged (γ_sh 0.992, μ_sh 30, re-solve every 5, correction clip ±3, bill clip ±3)
  + the repository per-model block (γ_m 0.985, μ_m 15, ψ_m = [1, x₃], i.e. pm_cols=(3,) applied to the X4v2 context; in X4v2's
  features column 3 is the digit ratio, not the non-ASCII ratio used on the main folds). Update order as `src/routing/bicar.py` mode='hier'.
* Parity: all 11,700 non-Hier rows equal the committed pinned re-run `review_fixes_2026-12-09/results/x4v2_rerun_pinned/x4_v2_curves.csv`
  exactly (max |Δquality| = 0, max |Δcost| = 0). 900 new Hier rows.
* Matched-spend values = X4v2's own `cluster_contrast` (in `x4v2_hier/x4_v2_summary.json`); raw and no-kandk splits in `x4v2_hier/x4v2_hier_contrasts.csv`.
