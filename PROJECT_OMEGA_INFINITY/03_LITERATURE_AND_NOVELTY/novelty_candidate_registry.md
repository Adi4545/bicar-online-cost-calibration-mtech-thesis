# Weighted Novelty Tournament & Candidate Registry (Phase VI–VII)

**Tournament Director:** Agent `A060` (`PROJECT OMEGA INFINITY`)  
**Official Thesis Title (Unchanged):** *"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"* ([mtech_thesis.md#L1](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/thesis/mtech_thesis.md#L1))  
**Anchored Inputs:** [prior_art_comparison_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/prior_art_comparison_matrix.md), [research_gap_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/research_gap_analysis.md), [mechanism_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md), [exploratory_hypotheses.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/exploratory_hypotheses.md), and Department F reports (`A051`–`A059`).

---

## 1. Phase VI Scoring Rubric & Mandatory Exclusion Rules

Every candidate was scored on `[0, 10]` across seven weighted criteria:
$$\text{Score} = 0.25\,\text{Orig} + 0.25\,\text{Val} + 0.15\,\text{Imp} + 0.15\,\text{Viva} + 0.10\,\text{Simp} + 0.05\,\text{Eff} + 0.05\,\text{Prac}.$$

**Hard Adjudication Gates Enforced (`NOV-ADJ-01`, `GAP-ADJ-02`):**
1. **Zero Algorithmic / Flagship-Theory Priority:** Any candidate claiming algorithmic invention (`EWMA-PM`, `D-LinUCB`, `BiCaR-Hier`, `horizon_sqrt`, `TrainP99`, `Probe20`) or flagship theorem novelty (`Obs 1(3)`, universal `Theorem 1`) is penalized to `Orig <= 2.0` and disqualified from advancing.
2. **Retracted / Confounded Exclusion:** `E_Q_Proxy` (`68.5%` leakage), `BiCaR-Hier` (`43.35%` gauge leak), and unretuned `Platt`/`Isotonic` (`F-P0-07`) cannot advance as positive claims.
3. **Advancement Cap:** At most **3** ranked candidates advance to `P1 / E05–E09` (`1` Primary Flagship + `1` Explicit Fallback + `1` Supporting Empirical Map).

---

## 2. Full Phase VI Weighted Novelty Tournament Table (12 Candidates)

| Rank | ID | Candidate Contribution | Orig (25%) | Val (25%) | Imp (15%) | Viva (15%) | Simp (10%) | Eff (5%) | Prac (5%) | Weighted Score | Tournament Disposition |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **`C01`** | **Closed-Loop Cost-Absorption Split, Zero-Switch Polytope Boundary & Calibration-Blindness Mechanism** (`N01–N04, N07–N09`) | 8.4 | 8.8 | 8.8 | 8.8 | 8.2 | 8.0 | 8.5 | **8.585** | **ADVANCE #1 — PRIMARY FLAGSHIP** |
| **2** | **`C02`** | **Null & Negative-Result Compendium + Closed-Loop Causal Lever Decomposition & Evaluation Integrity Protocol** (`N05–N06, N10, N14–N16`) | 7.6 | 9.1 | 8.5 | 8.9 | 8.6 | 8.4 | 8.4 | **8.485** | **ADVANCE #2 — EXPLICIT FALLBACK** |
| **3** | **`C03`** | **4D Calibration Usefulness Phase Diagram (`S_pred × S_cost × b_frac × T,L`) & `$0–250/M` Deployment Triage** (`A052, A058:N11–N12`) | 7.8 | 7.2 | 8.2 | 7.8 | 6.8 | 7.2 | 8.2 | **7.600** | **ADVANCE #3 — SUPPORTING MAP** |
| 4 | `C04` | Tier-2 `public_tariff_informed` + Active Probe Hybrid as New Routing Algorithm (`A057, A058:N14`) | 4.2 | 6.2 | 7.4 | 7.2 | 6.5 | 6.8 | 7.5 | **6.155** | **REJECT as novelty** *(retain as `X5` control)* |
| 5 | `C11` | `TrainP99` / `ACI-Q90` as Hard-Budget Compliance Mechanism (`A058:N11, X1`) | 1.5 | 2.8 | 7.5 | 5.0 | 7.0 | 7.5 | 4.0 | **4.225** | **REJECT** *(retain `Prop 5` impossibility only)* |
| 6 | `C07` | Post-Hoc `id_val` `Platt` / `Isotonic` Calibration & Harm Discovery Claim (`F-P0-07, c2, c2b`) | 1.0 | 3.2 | 6.5 | 5.5 | 7.0 | 7.5 | 4.5 | **4.150** | **REJECT** *(gain-retuned `X4` secondary check only)* |
| 7 | `C06` | Horizon-Aware Dual Step-Size Scheduling (`horizon_sqrt` / `anytime_decay`) Novelty (`CE-02`) | 0.5 | 2.5 | 6.0 | 4.5 | 8.0 | 8.5 | 6.0 | **3.850** | **REJECT** *(demote to tuned fixed $\eta$ baseline)* |
| 8 | `C10` | Flagship Theoretical Claims (`Theorem 1` Universal Regret & `Obs 1(3)` Zero Regret) (`c1, c5`) | 1.0 | 2.0 | 7.5 | 4.0 | 6.0 | 8.0 | 4.0 | **3.675** | **REJECT** *(demote to scoped diagnostic Prop.)* |
| 9 | `C09` | Short-Horizon Few-Shot Labelled Target Probes (`Probe20` + $n/(n+k)$ Shrinkage) (`HSO-09`) | 1.5 | 2.2 | 5.5 | 5.0 | 5.5 | 4.0 | 2.0 | **3.350** | **REJECT** *(retain negative ROI note only)* |
| 10 | `C05` | `BiCaR-Hier` / `BiCaR-Hier-Clip` / `fast_m_posthoc` Coupled Residual Calibrator (`c6, MECH-03`) | 2.0 | 1.8 | 5.5 | 4.0 | 3.5 | 4.5 | 2.5 | **3.075** | **REJECT** *(archive as `75/173` negative result)* |
| 11 | `C08` | Complex Router / Switching / Abstaining Variants (`OSPR`, `UCH`, `Meta-Switcher`, `SignRun`, `Receipt-IO`, `B3`, `StaleArm`, `Agg-FS`) | 1.5 | 1.5 | 5.0 | 3.5 | 2.5 | 4.0 | 2.0 | **2.575** | **REJECT** *(archive per Occam's razor)* |
| 12 | `C12` | `E_Q_Proxy` Outcome-vs-Signal Ceiling (`"87.5% Irreducible Noise"`) (`CE-05, C05`) | 0.0 | 0.0 | 6.0 | 2.0 | 5.0 | 6.0 | 0.0 | **2.000** | **PERMANENTLY RETRACTED** (`68.5%` leak) |

---

## 3. Top 3 Advancing Candidates for `P1 / E05–E09` & Phase VII Pre-Experimental Falsification

### `TOURN-01` — Advancing Rank #1 (`C01`, `8.585`): Closed-Loop Cost-Absorption Split, Zero-Switch Polytope Boundary & Calibration-Blindness Mechanism
- **CLAIM:** Inside the unchanged thesis title, `C01` is the highest-scoring non-colliding scientific contribution: it partitions closed-loop matched-spend routing under a 100% online quality-label-free firewall into (i) dual pacing absorption ($\kappa$ and $d_c(x_t)$ via `MECH-01`/`N03`), (ii) Tier-2 `public_tariff_informed` recovery eliminating `U50` passive price-cut blindness (`MECH-04`/`N08`), (iii) an irreducible ex-post `out_tok_true` / `%E` floor (`N09`), and (iv) the **frozen-state zero-switch polytope** ($\mathcal{P}_t^{(0)}(\lambda_t)$, `N02/N07` + `MECH-06`) explaining why `LogMAE` reductions fail to move $Q$ unless queries cross active decision chords—while isolating `EWMA-PM` as a targeted active-arm `5×` tariff-shock detector (`MECH-02`, `N04`).
- **EVIDENCE:** [prior_art_comparison_matrix.md#L31-L39](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/prior_art_comparison_matrix.md#L31-L39), [mechanism_analysis.md#L11-L63](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md#L11-L63), `A051` (`N01`–`N04`), `A055` (`N02`/`N07`), `A056` (`N03`/`N04`), `A057` (`N08`/`N09`).
- **VERIFICATION STATUS:** `PARTIALLY VERIFIED` (`c1–c6`, `MECH-01–07`, and retrospective `seed=202` TOST/shock anchors verified; `E05` $\kappa/\sigma$ sweeps, `E06` frozen-state polytope switch audit, and `X4`/`X5` zero-overlap confirmatory runs `NOT YET EXECUTED`).
- **PHASE VII PRE-EXPERIMENTAL FALSIFICATION GATE:**
  1. **Kill Condition 1 (`E05/X5`):** `TrueC-PD - PD-Base(tuned eta) > 0.30 pp` under pure common-mode $\kappa \in \{0.5, 2, 4\}$ (`H03`), OR `EWMA-PM` fails to outperform `PD-Base`/`BiCaR-Shared` under persistent $\sigma=1.0$ cross-arm spread (`H04`), OR `public_tariff_informed` fails to reverse `U50` multi-provider cut+hike losses (`H06`).
  2. **Kill Condition 2 (`E06`):** `f_sw = 0` yields `|\Delta Q| > 1e-12`, OR pre-decision $\hat{f}_{\mathrm{cross}}$ fails LODO switch prediction ($\rho < 0.50$, AUC $\le 0.60$), OR fixed-$\lambda$ replay flips $\Delta Q_{\mathrm{fixed-}\lambda} \le 0$ on $>50\%$ of positive-gain clusters (`H15`–`H17`).
  3. **Kill Condition 3 (`X4` Fresh Benchmarks):** On `xRouteBench-Generic` + `LLMRouterBench-Untouched20`, if `EWMA-PM` exceeds $\pm 0.30\text{ pp}$ globally on non-shocked shifts *and* polytope/ANOVA mechanisms fail to predict where gains occur, pivot to `C02` (`TOURN-02`).
- **SCIENTIFIC IMPLICATION:** Directly answers *when and why* online cost calibration helps or is decision-theoretically blind without claiming any published algorithm or falsified theorem.
- **NEXT ACTION:** Advance `C01` as Primary Flagship to `E05`, `E06`, and `X4`/`X5`.

### `TOURN-02` — Advancing Rank #2 (`C02`, `8.485`): Null & Negative-Result Compendium + Closed-Loop Causal Lever Decomposition & Evaluation Integrity Protocol
- **CLAIM:** `C02` serves simultaneously as a co-pillar and the **Explicit Fallback** if `P1 / X4` confirms `EWMA-PM - PD-Base < +0.25 pp` broadly under shift (`A059`): it establishes (i) the closed-loop causal lever hierarchy (`Train-Only Q > Dual Step-Size Damping > Receipt Cost Calibration`, `H08`–`H10`), (ii) the **5-Driver Calibration-Blindness Mechanism** (`H35`) and **8-Part Verified Negative-Result Compendium** (`BiCaR-Hier` `75/173` leak, `UnbRLS`/`Joseph` SPD collapse, `S2A` cut blindness, `OSPR`/`UCH`/`Naive-Greedy`, `Probe20` $T^*=\infty$, `Prop 5` `2.7779x` breach, `E_Q_Proxy` retraction), and (iii) the repaired leakage-free methodology (`X1` LP `444/460` feasible, `all_arms` common-support MAE, zero-overlap fresh benchmarks) plus `11.5x` linear latency arbitrage (`Ridge` vs `HistGBR`).
- **EVIDENCE:** [research_gap_analysis.md#L12-L24,L52-L63](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/research_gap_analysis.md#L12-L24), [competing_explanations.md#L9-L63](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/competing_explanations.md#L9-L63), [hidden_scientific_observations.md#L23-L98](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/hidden_scientific_observations.md#L23-L98), `A051` (`N05–N06, N10, N15–N16`), `A053`, `A054`, `A059`.
- **VERIFICATION STATUS:** `VERIFIED (Retrospective + X1 + c1–c6)` / `NOT YET EXECUTED (X4 against Domain-Mean, kNN, random 2-model baseline)`.
- **PHASE VII PRE-EXPERIMENTAL FALSIFICATION GATE:**
  1. **Kill Condition (`X4`):** Falsified as a clean lever hierarchy if `EWMA-PM` exceeds both tuned-vs-legacy $\eta$ damping and `BestTrainQ` vs `Domain-Mean`/`kNN` on unexposed `X4` clusters, OR if `common_interval_multi_contrast` finds a Holm-significant positive 4-way interaction $> +0.30\text{ pp}$ (`H09`), OR if `HistGBR` achieves `<2x` latency vs `Ridge` while beating `Ridge` across `X4` (`H35`).
- **SCIENTIFIC IMPLICATION:** Ensures the thesis remains 100% defensible even under a clean `< +0.25 pp` `P1` null—turning negative findings into a rigorous scientific boundary map.
- **NEXT ACTION:** Advance `C02` to `P1 / X4` with `Domain-Mean`, `Global-Mean`, `kNN`, `Static-Lambda`, and random 2-model baselines.

### `TOURN-03` — Advancing Rank #3 (`C03`, `7.600`): 4D Calibration Usefulness Phase Diagram & Practical Deployment Triage (`$0–250/M` Envelope)
- **CLAIM:** `C03` maps the 4D empirical usefulness phase boundaries across Predictor Strength ($\mathcal{S}_{\text{pred}}$: `%Q/%M/%E`, $\tau_q$, $\bar{r}_{CQ}$), Cost Spread/Geometry ($\mathcal{S}_{\text{cost}}$: $S_{\text{port}}$, $\mathrm{CV}(\rho)$, $r_{M/Q}$), Budget Tightness ($b_{\text{frac}}$ inverted-U), and Horizon/Autocorrelation ($T, L, \eta$), anchored operationally by the `$0–250/M` matched-quality dollar envelope (`$0–47/M` vs `< $0.03/M` CPU overhead) and `TrainP99` soft-guard collapse threshold (`H19`–`H21`, `H23`–`H25`).
- **EVIDENCE:** `A052` (`N01/N05/N06/N10`), `A058` (`N11/N12`), [x1_repair_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json).
- **VERIFICATION STATUS:** `PARTIALLY VERIFIED` (individual fixed points verified: `MBPP L=50`, `Diag 6` $T=6000$, `AutoBench` $\bar{r}_{CQ}$, `FB` `$8–47/M`; full 4D factorial `DRI` threshold $\tau_{\text{DRI}}$ and continuous $b_{\text{frac}} \times T \times r_{M/Q}$ sweeps `NOT YET EXECUTED`).
- **PHASE VII PRE-EXPERIMENTAL FALSIFICATION GATE:**
  1. **Kill Condition (`E07–E09`):** Falsified if `DRI <= tau_DRI` (`%E >= 0.60`) yields Holm-significant $\Delta Q > +0.30\text{ pp}$ (`H19`), if $\Delta Q(b_{\text{frac}})$ is monotonic up to $b_{\text{frac}} = 0.70$ (`H21`), or if out-of-corpus phase boundaries fitted on `xRouteBench-Generic` fail to predict `LLMRouterBench-Untouched20` regime classifications.
- **SCIENTIFIC IMPLICATION:** Provides the empirical phase-map substrate supporting `C01` (or feeding negative boundaries into `C02` if phase transitions vanish).
- **NEXT ACTION:** Advance `C03` as supporting map to `E07–E09` on the two fresh zero-overlap benchmark families (`fresh_exposure_audit.json`).
