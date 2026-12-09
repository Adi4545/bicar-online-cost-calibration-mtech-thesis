# Crystal Core — Post-Review Corrections (2026-12-09)

This file is separate on purpose: the Crystal Core files are covered by the SHA-256 manifest that `verification/verify.py` checks, so they are left byte-identical.

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.


Crystal Core already scoped R1/R2 correctly (equivalence UNVERIFIED; the sign of the held-out shift mean depends on `kandk`) and already labelled the X5v2 stop an oracle-admission diagnostic. The 2026-12-09 work adds the TOST p-values at ±0.30 pp, the leave-one-domain-out analysis, and the deployable ex-ante cap.
