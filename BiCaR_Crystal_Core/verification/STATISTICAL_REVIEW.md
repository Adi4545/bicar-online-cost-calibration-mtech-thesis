# Independent statistical audit

Audited commit `234d3962b448505807f640ef05938154710f8e12` on `omega-infinity-final`. The amendment file's identical Git blob `171d1fdd3f4558b95c4d5efacdc4478f8092235a` at both the amendment commit `bf631dd040f3a167e6e5e8840e96372a729d2e18` and the result commit was verified from GitHub. Git establishes ordering of the committed artifacts. It alone cannot establish when execution happened outside Git. Downloaded GitHub CSVs match their blob hashes. Recomputed saved-path statistics through independently implemented code. No model calls or raw trajectory reruns were performed here.

| Artifact | Data rows | Git blob |
|---|---:|---|
| X4 v2 curves | 11,700 | `009dc77726ce20079001ddd736dd1ffbcccfe9dc` |
| X5 v2 soft curves | 13,050 | `c19879aa3009bb8dcbf9634bb403a1ad488946c6` |
| X5 v2 hard-stop curves | 900 | `ba673568e499e7c3b00debea9708afbbab678c00` |

From the workspace root, run `python crystal_work/recompute_statistics.py`. It reads `crystal_work/stat_inputs`, the archived X4 CSV if present, and `reconfirm/results`. It creates `statistics_results.json` with SHA-256 hashes, domain/seed exclusions, and summaries. Environment used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0.

## Primary empirical result

EWMA versus identity at comparable realized cost, with a separately validation-tuned pacing gain for each. Positive means the EWMA configuration had higher quality. Bootstrap resamples domain effects conditional on these benchmark families. Each paired cell is a seed within a domain and regime. Budget points and individual decisions do not add independent domains.

| X4 v2 condition | Supported cells / 45 | Domains / 15 | Mean and median quality difference (pp) | LLMRouterBench and xRouteBench means (pp) | TOST `p` at ±0.25 pp |
|---|---:|---:|---:|---:|---:|
| ID stationary | 42 | 14 | −0.0701 / +0.0001 | −0.0161 / −0.1106 | 0.25955 |
| LODO stationary | 42 | 14 | +0.0625 / +0.0696 | +0.2242 / −0.0589 | 0.10086 |
| ID simulated asymmetric tariffs | 42 | 14 | +2.4432 / +0.8377 | +4.1756 / +1.1440 | 0.95931 |
| LODO simulated asymmetric tariffs | 41 | 14 | +2.1273 / −0.1091 | +5.5604 / −0.4474 | 0.76544 |

Stationary equivalence did not pass at the primary margin or ±0.30 pp. The LODO tariff result has 6 of 14 winning domains. `kandk` is +33.4077 pp. Excluding it leaves −0.2788 pp across 13 domains. With exact piecewise-linear integration and raw, nonmonotonic curves, the LODO tariff family signs persist and the outlier-excluded mean is −0.2773 pp. Conversely, the ID tariff result remains positive without `kandk` (+1.3663 pp with the repository estimator; +1.1232 pp for raw exact integration). Under the repository estimator, all 14 supported ID domains are positive. Exact raw interpolation gives 13 of 14 positive, so state the estimator when quoting wins. Full ID exclusion is SQuAD and full LODO exclusion is GSM8K. LODO also loses one SQuAD seed under simulated tariffs.

A secondary four-policy check used one common realized-spend interval for the difference between tariff-shift and stationary effects within each paired seed and domain. With exact raw interpolation, the change was **+2.3321 pp** in ID (42/45 pairs across 14 domains, +1.0109 without `kandk`) and **+1.7141 pp** in LODO (41/45 pairs across 14 domains, −0.4001 without `kandk`). This is a sensitivity analysis on the existing data.

The 4× and 0.25× multipliers start on the first replayed test request and persist throughout the sequence. Train-only selection picks up to two high-efficiency models to raise and two high-cost remaining models to cut. This is a model-specific change at the training-to-replay boundary. Detecting a surprise change midway through an established live session would require a different experiment.

The runner validates a separate pacing gain `eta` for each calibrator. X4 v2 CSV does not log `eta_used`. The aggregate effect is therefore between independently tuned pipeline configurations, so component-level isolation or counts of cells with equal gains require rerunning validation or recovering a tuning trace. The smaller fixed-quality branch supplies genuine fixed-gain contrasts.

## E4 hierarchy audit

Repository E4 subtracts `E1 = ET_tuned − BestSimple_tuned` and `E2 = ET_tuned − ET_fixed` over separate pair-specific spending intervals, after seed-level folding. A common finishing domain label does not guarantee common seed or spending support. I recomputed all three curves on one exact shared interval per domain and seed, then aggregated. On a shared interval the `ET_tuned` terms cancel, so the estimand reduces to `ET_fixed − BestSimple_tuned`. This is a comparison of two concrete policy configurations. A causal decomposition of generalized predictor and controller contributions needs a quality-predictor-by-controller factorial and a declared interaction estimand.

| X4 v2 condition | Repository E4 mean (pp) | Exact three-policy E4 mean (pp) | Conditional domain bootstrap 95% | Supported cells / 45 | Domains |
|---|---:|---:|---:|---:|---:|
| ID stationary | +1.1243 | +1.2260 | [−0.025, +2.522] | 35 | 13 |
| LODO stationary | +1.9956 | +2.0215 | [+0.241, +4.175] | 42 | 14 |
| ID simulated tariffs | −0.5912 | −0.6860 | [−3.900, +1.721] | 33 | 13 |
| LODO simulated tariffs | +1.3371 | +1.3123 | [−0.609, +3.791] | 41 | 15 |

For LODO stationary the signed-rank `p` remains 0.0676. The bootstrap mean interval and signed-rank test answer distinct questions, so describe both and keep the result bounded. With no monotone envelope, the four exact means are +1.1769, +2.6524, −0.8583, and +1.0852 pp in the table's order. Every LODO 'BestSimple' row uses Ridge. ID uses Ridge or DomainMean. The amendment's broad claim of complete baseline parity should be read with the runner's actual policy lists. GlobalMean, Ridge, HistGBR, and kNN each have standalone rows in LODO. ID uses its selected simple package without standalone HistGBR/kNN policy rows. These omissions limit lever rankings.

## Spending and X5

- LODO simulated asymmetric tariffs, overrun above 105% of nominal budget: identity 53/225, EWMA 23/225, BiCaR-Shared 45/225. Maximum spend ratios were 5.4951, 1.5267, and 6.1872. ID simulated tariff overrun counts were 41/225 and 10/225 for identity and EWMA. Stationary EWMA is mixed: LODO 14/225 against identity 15/225, while ID 14/225 against identity 12/225. LODO stationary EWMA's worst ratio was 1.2075 versus 1.1612 for identity. Grid points share replay inputs, so this is descriptive risk.
- X5 common-factor perturbations hold realized costs and nominal budget fixed. Tuned identity overrun counts across `kappa=.5,2,4` are 7, 28, and 46 of 225. EWMA's matched-spend effects are +0.0672, −0.0397, and −0.0118 pp, with all ±0.25 pp TOST tests inconclusive. The experiment shows some robustness of average quality, while disproving exact budget-trajectory scale invariance for this finite-horizon dynamic implementation. Fixed-state score equivalence after suitable multiplier rescaling belongs to a mathematical explanation.
- Strong model-specific dispersion, `hetero_arm_sigma_1.0`, shows +1.0350 pp for EWMA against tuned identity, as part of several synthetic perturbation comparisons. Small dispersion gives +0.0058 pp and medium dispersion +0.4138 pp. The hindsight and tariff-informed policies operate under different information.
- In X5 the active-hike arm is highest training quality-to-cost and the cut arm is highest training quality. The labels `active` and `unselected` do not constrain actual action frequency. A claim of blind discovery delay needs action counts or a separately controlled midstream test.
- All 900 hard-stop rows respect the recorded budget. This simulator peeks at the selected would-be realized charge before debiting it and halts if the call would cross the cap. It gives an information-conditioned comparator. Its results do not validate deployment-time hard enforcement with bills known only after completion. The original runner is a direct source for this limitation.

## Reconcile distinct completed experiments

| Analysis | Effect it estimates | Recomputed decision |
|---|---|---|
| Archived X4 v1 on the earlier default branch | Earlier selected-domain, simulated-tariff calibrated-vs-identity comparison | +2.8693 pp LODO average, −0.1443 median, 4/11 wins, two families +6.2086 and −1.1378, pooled −0.1310 pp excluding `kandk`. The old 2-family ID design and source budget quantile issue justify using it for historical diagnosis. |
| X4 v2 on the audited successor branch | Policy-level performance under a fixed comparison regime, after validation tuning each policy | Stationary point estimates near zero for EWMA, failed primary TOST, opposite LODO simulated tariff family signs, positive supported ID simulated tariff gains with fewer observed overruns. |
| `omega-validated-repairs` fixed-quality reconfirmation | D = Ridge-minus-boosting difference in the slow-minus-fast incremental EWMA benefit, under recorded tariffs and a common eight-policy spend interval | WinoGrande −0.4148, FusionBench +0.5490, DARS DROP +0.3495 pp. DARS 399 supported passage resamples give [−0.90494,+0.87194] pp, conditional on the frozen fit. The prespecified external confirmation did not pass. WinoGrande's one >105% breach occurs under slow boosting with EWMA. |

The fixed-quality study answers whether the EWMA-by-gain interaction varies by cost model under its controlled setups. It cannot replicate the broader v2 price-perturbation conditional contrast because the interventions differ. Use both to narrow the thesis to the incremental value of receipt updates under a stated pacing setup and regime. Two source families, repeated model sets, overlapping sources, and reused train/validation subsets limit population inference from domain bootstrap `p` values. A positive pooled domain mean and a failed equivalence test each allow substantially more uncertainty than a headline stating “calibration helps” or “calibration has no effect.”

[Audited results and runners](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/tree/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS) · [Amendment](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/bf631dd040f3a167e6e5e8840e96372a729d2e18/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg_v2_amendment.yaml) · [Separate fixed-quality decision and protocol](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/tree/omega-validated-repairs/reconfirm)
