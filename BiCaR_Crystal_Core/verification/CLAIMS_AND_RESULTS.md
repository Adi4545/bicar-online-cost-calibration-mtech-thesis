# Claims, results and verification status

The numbers below refer to percentage points of each benchmark's quality score, averaged at matched mean realized spending unless otherwise stated. A quality score may be accuracy, F1 or another benchmark-defined measure. It is not a universally interchangeable unit across tasks.

## Primary comparison

X4v2 uses a shared quality-prediction setup with a controller gain chosen separately for each policy on source validation. Define the contrast as the independently tuned EWMA recipe minus independently tuned no-calibration recipe. The archived analysis averages interpolation on a 201-point dollar grid, then averages paired seeds within each domain and averages supported domains. An independent exact integration of those piecewise-linear curves preserves the central interpretation. Confidence intervals below are descriptive bootstrap intervals over domains, conditional on this evaluation, with only two benchmark families.

| X4v2 regime | Domains with support | Mean effect | 95% domain interval | LLMRouterBench mean | xRouteBench mean |
|---|---:|---:|---:|---:|---:|
| Within-domain stationary | 14 | −0.0701 | [−0.6381, +0.3901] | −0.0161 | −0.1106 |
| Held-out-domain stationary | 14 | +0.0625 | [−0.2113, +0.3390] | +0.2242 | −0.0589 |
| Within-domain simulated price shift | 14 | +2.4432 | [+0.7804, +4.9880] | +4.1756 | +1.1440 |
| Held-out-domain simulated price shift | 14 | +2.1273 | [−1.2015, +7.5106] | +5.5604 | −0.4474 |

For held-out-domain simulated shifts, **41 of 45** paired domain-by-seed cells had shared spend support. Six of the 14 supported domain means were positive, and the median was **−0.1091 pp**. The **+33.4077 pp** result on `kandk` changes the picture. Leave it out as a sensitivity and the pooled mean is **−0.2788 pp**. The natural within-domain and held-out-domain comparisons fail to establish equivalence inside the frozen ±0.25 pp margin, with TOST p-values 0.2595 and 0.1009. They also do not establish superiority. The within-domain shifted result is a positive observation in this simulated setting and remains directionally positive without `kandk`. Two positively oriented benchmark families provide limited information about generalization.

The shift modifies the prices for the evaluation regime from the first request. Describe it as transfer from training costs to altered evaluation costs. X4v2's budget grid uses predictions over the full target prompt batch, with no target answers or realized bills entering that step. A strictly online service with an externally fixed budget needs a separate justification.

Sources: [X4v2 summary](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_summary.json), [X4v2 runner](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_x4_v2_clean.py), and this package's [recalculation](statistics_results.json).

## Complementary evidence

**The fixed-quality study crosses cost predictors and pacing speed.** It fixes quality estimates and compares receipt updates on/off at the same selected gain. “Interaction” is the change in the benefit of receipt updates when the gain is reduced from .020 to .005. Positive means the receipt update became more beneficial at the slower gain.

| Panel | Ridge-cost interaction | Boosted-cost interaction | Ridge minus boosted |
|---|---:|---:|---:|
| WinoGrande | +0.308 | +0.722 | −0.415 |
| FusionBench | +0.114 | −0.434 | +0.549 |
| DARS DROP | −0.108 | −0.457 | +0.349 |

The earlier WinoGrande sign reversal disappeared in the controlled rerun. The DARS estimate's conditional 95% passage-bootstrap interval was **[−0.905, +0.872] pp**. DARS uses a separate public release and a documented train/test transfer setup. The exposure audit covers available older sources and explicitly has missing historical files. The second prespecified external candidate, BigCodeBench, was rejected before routing evaluation because prompt coverage was conditioned on positive released grades and response-to-cost linkage was insufficient. [Fixed-quality report](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/d40d456f5774bafe9fbe867e8ad410fb97dc75fd/reconfirm/DECISION.md)

**Cost and risk are a second axis.** Under X4v2 held-out-domain shifted prices, >105% overspend occurred in **53/225** no-update trajectories and **23/225** EWMA trajectories at the shared nominal targets. Worst observed ratios were **5.495** and **1.527**. These denominators include repeated settings and serve as descriptive counts. A positive operational signal for these runs can coexist with mixed matched-spend quality and substantial budget risk. [X4v2 curves](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_curves.csv)

**Other levers.** ExtraTrees vs the validation-selected simple quality estimator gives +2.0079 pp in X4v2 held-out stationary replay, while its other regimes have different estimates and substantial uncertainty. The published E4 subtracts E1 and E2 after separate pairwise support and possible seed exclusions. On strict three-policy support ExtraTrees with tuned pacing cancels algebraically, leaving ExtraTrees with the fixed gain versus the tuned simple predictor. The new contrast is +2.0215 pp for held-out stationary and +1.3123 pp for held-out shifted replay. It does not separately identify a causal hierarchy of Predictor > Controller > Calibration. The within-domain baseline ladder in the run also omits several stand-alone policies promised by the amendment. [X4v2 contrast code](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_x4_v2_clean.py#L350-L389)

## Claim ledger

| ID | Claim to defend | Status and boundary | Test or source |
|---|---|---|---|
| P1 | A paid after-call bill creates a distinction between expected and realized cost under a cumulative budget. | VERIFIED as the model and benchmark phenomenon. Deployment prevalence remains unmeasured. | Cost arrays, runner call order and pathwise routing literature |
| M1 | The reference score compares predicted quality minus a spending penalty. Receipt correction can change a particular model's estimated cost after dispatch. | VERIFIED for the checked reference implementations. Three different experiment engines require their own code pins. | Repository kernels and [argument](../research/ARGUMENT.md) |
| M2 | Spend pacing supplies global feedback. Model-specific updates retain information about the selected model's bill. | VERIFIED as an implementation and scientific distinction. Neither is an unconditional budget guarantee. | Code trace and two-model calculation |
| X1 | X4v2 has an explicit, Git-committed amendment and replays two benchmark families. | VERIFIED for artifact and commit order. PARTIALLY VERIFIED for execution provenance. The amendment followed observed v1 results. The 12 overlapping held-out domains and seeds use identical draw permutations, with v2 taking the 290-request prefix of v1's 300 where both exist. | Both protocols and both runners |
| R1 | The tested stationary EWMA contrast is close to zero descriptively. | VERIFIED via exact and grid independent recalculation. Equivalence within ±0.25 pp remains UNVERIFIED. | Primary table |
| R2 | The held-out simulated shift has opposite benchmark-family effects. | VERIFIED on the retained curves. Removing `kandk` changes the pooled mean's sign. General benefit is UNVERIFIED. | X4v2 and the outlier check |
| R3 | A consistent Ridge-versus-boosting reversal explains the earlier pattern. | CONTRADICTED as a portable observed rule by mixed fixed-quality panels and the failed WinoGrande repeat. A true effect in some workloads remains possible. | Reconfirmation |
| R4 | A universal ordering between predictor, controller and calibrator is established. | UNVERIFIED. The pairwise E4 support differs, and workload-specific estimates point in different directions. | Three-way support recomputation |
| G1 | X5v2 provides a deployable hard cap without knowing actual cost before dispatch. | CONTRADICTED. The acceptance condition reads the realized bill and discards the crossing call before charging it. Keep as retrospective realized-cost admission. Its nominal 0.30 budget fraction is also implemented as 0.275. | X5v2 lines 86–91, 206–207 and executable witness |
| G2 | A zero reported same-state switch count guarantees equal quality and spend across separate policy rollouts. | CONTRADICTED without stronger state-update assumptions. Frozen-state score invariance is still derived. In both checked routers the reserve can update with calibrated estimates and diverge. | Four-call executable counterexample |
| G3 | Pacing exactly absorbs a common cost-prediction error. | CONTRADICTED as a general dynamic guarantee. X5v2 soft-grid overspend remains under fixed nominal costs. A common scale can cancel in frozen scores with compensating lambda, and true unit rescaling requires consistent scaling through the controller. | Algebra, scale witness and X5v2 soft trace risks |
| O1 | Offline LP gives a hindsight benchmark under its stated objective and constraint. | VERIFIED as a scoped formulation. Stored repaired LP shows 444 feasible and 16 infeasible cases, with no feasible row above numerical tolerance. Oracle cost says nothing by itself about deployable savings or irreducible token noise. | LP code, result table and prior repair check |
| N1 | Per-model moving-average receipt updating, budget-pacing logic or the score crossing is a new primitive. | CONTRADICTED or unsupported by closely related work. The bounded empirical comparison is the defensible contribution. | [Literature](../research/LITERATURE.md) |
| V1 | The full amended experiment has been independently regenerated end to end here. | NOT VERIFIED. Curves and independent reanalysis reproduced, source-level witnesses ran, and the DARS fixed-quality track reran from pinned raw logs through the passage bootstrap. The original large X4v2 input matrices were inaccessible in this review. | [Verification guide](README.md) |

The v1 OMEGA study is useful as documented history, including its initial training-derived grid and earlier outlier. Keep its effect estimates distinct from X4v2 and from the fixed-quality branch.
