# BiCaR Omega repair report

27 November 2026 · Verified upstream base [9514d571](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/commit/9514d5718ee8f2183dbeaf638c6b96a957873d8b)

## Decision

The defensible result today is a **retrospective study of the conditions under which bounded-budget routing gains from receipt-based calibration**. Several implementation defects now have tested replacement paths. The archived v4 reanalysis shows a substantial predictor effect against the legacy configuration, a smaller pacing effect, and a smaller average EWMA effect. The evidence does not establish broad BiCaR-Shared superiority or practical equivalence. The current archives cannot establish a fresh cross-family confirmation. This recommendation does not change the official research direction or title.

## Implemented repairs

| Issue | Implemented and verified behavior |
|---|---|
| Fractional LP | The replacement returns the actual recovered allocation, selected and evaluated objectives, realized cost, and feasibility. It selects the cheapest quality-maximizing arm when the budget is slack, optimizes quality among minimum-cost ties, explicitly flags infeasible budgets, and verifies the binding fractional solution. On the one-prompt audit case it spends 1 against a budget of 2 while retaining quality 1. An independently formulated HiGHS-IPM fixture checked a binding multi-prompt objective. |
| Static validation penalty | The new selector evaluates realized validation spend on a fixed candidate grid. On the audit fixture lambda .5 spends 1 against a target of 5, while the old bisection returned an over-budget penalty. No feasible candidate on the declared grid is reported explicitly. |
| Soft reserve guard | The repaired path updates the reserve from past selected fallback receipts and explicitly chooses the training-defined cheapest model when the estimated affordability mask is empty. It records empty-mask frequency, fallback, initial reserve feasibility, hindsight trace feasibility, realized spend and >1.05× exceedances. An isolated regression demonstrates that this remains a soft guard. Hindsight feasibility is reported after routing. |
| Repaired cached replay | Identity and EWMA share one fixed evaluation order and budget grid. The shock arm is chosen from source training means, the event schedule is frozen, and the known-price baseline has a separate method label. The replay does not call privileged quality proxy or LP code to choose models. A regression changes logged quality and unselected bills and verifies that the selected actions and controller trajectory stay fixed. |
| Archived evaluation | The reanalysis verifies all seven v4 CSV hashes. It computes exact piecewise-linear matched-spend integrals, fixed-target risk, support/exclusions, a four-policy interaction, family sensitivity, and exploratory TOST estimates. It writes only into a new directory. |

The replacement validation selector and guard are used by the new cached replay path. The LP replacement is a separate privileged diagnostic. Legacy drivers remain available for reproducing their historical protocol, including its old choices. The original CSVs are archival records. Do not present a historical driver invocation as a rerun under the repaired protocol.

## Archived results

| Contrast | Result | Scope |
|---|---:|---|
| ExtraTrees vs legacy quality predictor, pooled cost backbones | +1.682 pp, 73 wins on 82/92 supported curves | Same controller rule and cost component. Starting penalty is independently fit for each scorer using the historical initializer. |
| Same quality effect, Ridge cost backbone only | +1.002 pp, 35 wins on 40/46 supported curves | Narrows the backbone mixture. The PDF's +0.9 pp uses a different cluster weighting. Preserve both estimates with their denominators. |
| ExtraTrees vs Ridge in the quality tournament | +1.404 pp, 16 wins on 20/23 supported curves | Prior-exposed replay. |
| ExtraTrees vs Domain-Mean in the quality tournament | +1.302 pp on 22/23 supported curves | Earlier audit found about 93% of the summed gain came from two domains. This remains a strong simple comparator. |
| Horizon-aware pacing vs legacy with the same EWMA | +0.452 pp on 92 curves | Archived causal replay. The fixed-gain comparator remains important. |
| EWMA vs no receipt correction atop ExtraTrees | +0.116 pp on 92 curves | Retrospective and regime-dependent. |
| Quality × EWMA interaction on four-policy common spend | +0.051 pp, 42 positive on 82/92 supported curves | Small and inconsistent. |
| Archived LP policy recovery | 168/460 means >1.00005× budget and 146/460 >1.05× | Max mean 6.356×, max trace 11.513×. Withdraw affected realized-spend and matched-spend headroom. An optimal-quality number at the nominal budget may remain correct in specified feasible cases. |

The archived causal driver changed the prompt draw across budget knots. Results above are retrospective interpolations of those knots. The new paired replay holds the workload order constant.

### X2 equivalence sensitivity

The PDF reports 21 clusters. Its original analysis script and cluster membership were not found in the tracked tree. The reproducible reconstruction here uses the seed-202 non-tight factorial, compares within controller and spend support, and collapses to 20 dataset/domain groups. This reconstruction is an independent approximation of the PDF analysis.

| Method vs no receipt update | Dataset/domain estimate | TOST p, margin ±0.30 pp | Equal benchmark family sensitivity |
|---|---:|---:|---|
| EWMA-PM | +0.086 pp, 90% CI [−0.062, +0.235] | 0.011 | +0.239 pp, 90% CI [−0.066, +0.544], p=0.352 |
| BiCaR-Shared | +0.204 pp, 90% CI [−0.065, +0.472] | 0.271 | +0.273 pp, 90% CI [−0.166, +0.712], p=0.454 |

The exploratory EWMA equivalence result depends on how dependence is handled. BiCaR-Shared equivalence is inconclusive in both analyses. Historical intervals cannot establish independent confirmation. The increments are study-level estimates rather than billing guarantees.

## Experiment and reproduction status

| Phase | Status and scope |
|---|---|
| X1 LP and guard | Implemented and verified on isolated fixtures. Archived scenario-level LP/guard reruns require the original raw matrices and were not executed. |
| X2 retrospective TOST | Executed from verified CSVs. The exact 21-cluster PDF implementation was unavailable. |
| X3 reproduction | Patch application, regression tests, archived hash verification and byte-identical CSV reanalysis reproduced from a fresh baseline extraction in the pinned local runtime. Full raw-to-CSV reproduction and end-to-end timing remain blocked by missing inputs, transforms or dependencies. |
| X4 fresh confirmation | Gate failed. R2 RouterArena and xRoute memory/time-series were already used in whole-compact-matrix ID splits, spanning fit, tuning and evaluation. RouterBench unused LODO names alone do not establish unused rows. No two families have verified compatible cached outcomes and a row-level freshness record against prior roles. No P1 run was executed. |
| X5 mechanism | Fixed-state diagnostic verified that a common predicted-cost multiplier k preserves scores after dividing lambda by k. A per-model cost change can reverse decisions on the fixture. This does not show a finite-horizon controller learns the adjustment or that remaining loss is quadratic. Expanded X5 was not run. |

### Exact data gaps

- The upstream repository excludes most files in `data/raw/*.parquet`. The main acquisition script covers SPROUT, RouterBench and AutoBench but does not supply all historical compact transforms. The original FusionBench compact input and the original v3/v4 acquisition scripts were not accessible.
- Git metadata lists the Frontier, R2 and xRoute compact parquet files. The authenticated file download did not return these large binaries. Five smaller tracked compact parquet blobs were retrieved and matched the pinned Git blob IDs. No inference was performed from those without a parquet runtime.
- The review machine had no parquet backend or pytest. The local verification uses Python 3.12.14, the minimal dependency pins supplied here, and `unittest`. Seventeen archived non-loader test functions were also run directly and passed. This is a targeted verification, separate from the repository's full test-suite claims.
- An exact historical prompt-role export and any newer unpushed Mac workspace remain unavailable. New evaluation candidates need independently checked canonical prompt/task overlap and verified per-model quality and billing fields. The [R2 release](https://huggingface.co/datasets/JiaqiXue/R2-Bench-RouterArena) and [xRouteBench release](https://huggingface.co/datasets/ulab-ai/xRouteBench) document candidate sources. Neither release by itself proves freshness for these project outcomes.

## Verify and reproduce

From a clean checkout of the pinned upstream source, run:

```sh
git apply --check /path/to/BiCaR_Omega_repairs.patch
git apply /path/to/BiCaR_Omega_repairs.patch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_omega_repairs.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m omega_inf_v4.experiments.analyze_repaired_evidence /new/path/recomputed_evidence
```

The original result files must be present at their repository paths. The analysis refuses hash mismatches and refuses to overwrite an existing output directory. The patch is based on the verified source subset corresponding to upstream 9514d571. No changes were published to GitHub.

## Remaining approval and human responsibilities

The issue register distinguishes implemented changes, historical exclusions and external blockers. The execution used one agent and a clean rerun from a fresh extraction. It does not claim 36-agent sign-off. Official thesis, paper, synopsis, title and viva materials were outside the approved implementation scope. The student and supervisor should determine the required authorship and AI-assistance disclosure under the institution's rules. No change to any formal declaration or claim of examiner approval was made.
