# Rejected Novelty Candidates & Phase VI–VII Screening Failures

**Tournament Director:** Agent `A060` (`PROJECT OMEGA INFINITY`)  
**Anchored Adjudications:** [prior_art_comparison_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/prior_art_comparison_matrix.md) (`NOV-ADJ-01`), [research_gap_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/research_gap_analysis.md) (`GAP-ADJ-02`), [mechanism_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md), [counterexamples.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md), [contradiction_registry.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/01_RESEARCH_INTELLIGENCE/contradiction_registry.md), and `A051`–`A059`.

---

## Summary Screening Disposition (`9` Rejected / Retracted Candidates)

| Candidate ID | Rejected / Retracted Candidate | Tournament Score | Primary Failure Mode(s) | Permitted Residual Role in Thesis |
|---|---|---:|---|---|
| **`C05`** | `BiCaR-Hier` / `BiCaR-Hier-Clip` / `fast_m_posthoc` | **3.075** | Prior art (`Hybrid LinUCB`), `c6` gauge non-identifiability, `75/173` (`43.35%`) shock bleed, `3.40x` slower, loses `8/9` shocks | **Archived negative baseline (`MECH-03`, `HSO-08`)** |
| **`C06`** | `horizon_sqrt` / `anytime_decay` pacing novelty | **3.850** | `0%` priority vs. `Balseiro 2023` & `Zinkevich 2003`; TOST-equivalent to constant `pd_fixed(0.002)`; `WinoGrande` `-0.099` to `-0.253 pp` | **Standard fixed-$\eta$ baseline (`CE-02`, `HSO-06`)** |
| **`C07`** | `id_val` `Platt` / `Isotonic` / `Intercept` calibration | **4.150** | `0%` priority vs. `Elbakoury 2026`, `Ovadia 2019`, `Murphy 1973`, `UCCI 2026`; confounded by frozen `eta=0.005` (`F-P0-07`) | **Secondary gain-retuned check in `X4` (`MECH-05`)** |
| **`C08`** | Complex router/switching/abstaining variants (`OSPR`, `UCH`, `Meta-Switcher`, `SignRun`, `Receipt-IO`, `B3`, `StaleArm`, `Agg-FS`) | **2.575** | Fails Occam's razor (`A054`), degrades quality (`-0.11` to `-13.55 pp`), Duan smearing (`1.37–1.89x`), prior art overlap | **Archived negative-results compendium (`N14`)** |
| **`C09`** | Short-horizon few-shot probes (`Probe20` + $n/(n+k)$ shrinkage) | **3.350** | Violates 0%-label firewall; `+0.1175 pp` atop `ExtraTrees`; hurts ID (`-0.86` to `-1.43 pp`); `0/40` break-even by `T=1000` | **Negative ROI boundary note (`HSO-09`)** |
| **`C04`** | Tier-2 `public_tariff_informed` + active probe as new algorithm | **6.155** | Price-sheet lookup is engineering (`0%` algorithmic novelty); naive $\epsilon$-probing fails break-even at $T=1000$ ($T_{\min}\approx 5179$) | **Essential `I2^tariff` diagnostic control in `X5`** |
| **`C10`** | Flagship `Theorem 1` & `Obs 1(3)` zero-regret claims | **3.675** | `0%` priority vs. `Elmachtoub & Grigas 2022` / `Hu et al. 2022` / `Lucier 2024`; falsified by `c1` and `c5` | **Demoted to scoped diagnostic Proposition** |
| **`C11`** | `TrainP99` / `ACI-Q90` as hard-budget compliance mechanism | **4.225** | Superseded by `ADP-HT (2611.05835)`; `Prop 5` & `C7A–B` + `X1` `max_br=2.7779x` prove hard cap impossible ex-ante | **Statistical overrun safety diagnostic in `X5`** |
| **`C12`** | `E_Q_Proxy` ceiling (`"+2.05 pp"`, `"87.5% noise"`) | **2.000** | `68.5%` overall (`95%` FB LODO) label leakage via `[tr,va,te,ood]` KFold + `dom_means` (`C05`) | **Permanently retracted & quarantined (`CE-05`)** |

---

## Detailed Phase VI–VII Failure Analysis by Candidate

### 1. `C05` — Coupled Hierarchical Contextual Calibration (`BiCaR-Hier`, `BiCaR-Hier-Clip`, `fast_m_posthoc`)
- **FINDING ID:** `REJ-01`
- **CLAIM:** Coupled shared-plus-per-arm hierarchical residual calibration (`BiCaR-Hier` / `BiCaR-Hier-Clip` / `fast_m_posthoc`) is disqualified as a positive novelty candidate.
- **EVIDENCE:**
  1. **Prior-Art Overlap (`NOV-ADJ-01`):** Identical in architecture to `Hybrid LinUCB` (`Li et al. 2010`) + additive backfitting (`Buja et al. 1989`).
  2. **Algebraic & Dynamical Defect (`c6`, `MECH-03`):** Collinear shared and per-model intercepts ($\mu + \mu_m$) induce an exact gauge null space (`exact_gauge_shift_difference = 0.0` in `math_counterexamples_verified.json:c6`). Under asymmetric ridges (`reg_sh=30, reg_m=15`) and mismatched clocks (`gamma_sh=0.992, gamma_m=0.985`), Gauss-Seidel updates leak $\frac{75}{173}\nu_1\Delta \approx 43.35\%$ of single-arm shocks into unshocked arms (`+23.6%` inflation at $k=30$) and decay `3.40x` slower (`h_{1/2}=45.86` vs `13.51` visits).
  3. **Empirical Complexity Inversion (`HSO-08`, `A054`):** Loses `6/6` H2H complexity gates and `8/9` pooled shock models against 2-scalar `EWMA-PM` (`-0.123 pp`, `p=0.0117`; `S2B` `-0.193 pp` `5/5` models), uses `16x` larger state (`3.8 KB` vs `240 B`) and `2.3x` higher step latency (`0.102` vs `0.045 ms/q`), while matching unclipped `BiCaR-Hier` bit-for-bit on `90%–100%` of `3,255` runs. Even `fast_m_posthoc` retains `0.7346` nats peak bleed and trails `EWMA-PM` (`0.84959 < 0.85211`).
- **VERIFICATION STATUS:** `VERIFIED` (`c6`, `MECH-03`, `HSO-08`, `A054`).
- **SCIENTIFIC IMPLICATION:** Directly falsifies the original thesis premise that hierarchical shared+arm coupling improves online cost calibration.
- **NEXT ACTION:** Archive `BiCaR-Hier` strictly as a verified negative mechanism (`U09`) inside `C01`/`C02`; do not advance.

### 2. `C06` — Horizon-Aware Dual Step-Size Scheduling (`horizon_sqrt`, `anytime_decay`, `EMA-Pacer`, `Pathwise-Pacer`)
- **FINDING ID:** `REJ-02`
- **CLAIM:** `horizon_sqrt` ($0.08/\sqrt{T}$), `anytime_decay` ($c/\sqrt{t+t_0}$), `EMA-Pacer`, and `Pathwise-Pacer` possess zero algorithmic novelty and fail empirical necessity screening.
- **EVIDENCE:**
  1. **Prior-Art Overlap (`prior_art_comparison_matrix.md` Row 3):** Projected dual mirror descent / OGD with $\eta \propto 1/\sqrt{T}$ (known $T$) and $\eta_t \propto 1/\sqrt{t}$ (anytime) is 100% established by `Balseiro et al. (2023, arXiv:2011.10124 / DOI:10.1287/opre.2021.2242)`, `Agrawal & Devanur (2014/2016/2019)`, `Zinkevich (2003)`, and `Hazan (2016)`.
  2. **Empirical Collapse to Constant Tuning (`CE-02`, `HSO-06`):** Across `n=20` clusters, `horizon_sqrt` is **TOST-equivalent** to constant `pd_fixed_tuned(0.002)` (`-0.0188 pp`, CI `[-0.0467, +0.0090]`, `p_TOST = 2.41e-14`), while failing on short steep-cut/tight streams (`WinoGrande T=600`: `-0.0994 pp` `horizon_sqrt`, `-0.2529 pp` `pd_fixed_tuned`). `anytime_decay(0.12/sqrt(t+50))` re-injects $\eta_0 = 0.0170$ initial oscillation; `EMA-Pacer` (`0.7860`) and `Pathwise-Pacer` (`0.7951`, `max B/b = 1.269x`) underperform `PD-Base` (`0.7960`, `1.227x`) on SPROUT (`A054`).
- **VERIFICATION STATUS:** `VERIFIED` (`CE-02`, `HSO-06`, `A054`).
- **SCIENTIFIC IMPLICATION:** The `+0.36` to `+0.46 pp` controller gain reflects fixing mistuned `pd_base(0.02)` (`O(eta)` dual jitter, `c5`), not horizon-aware scheduling theory.
- **NEXT ACTION:** Demote to standard dev-tuned fixed $\eta$ (`U24`, `U26`) inside `C01`/`C02`; reject as a novelty candidate.

### 3. `C07` — Post-Hoc `id_val` Calibration (`Platt`, `Isotonic`, `Intercept`) & Calibration-Harm Discovery Claim
- **FINDING ID:** `REJ-03`
- **CLAIM:** Post-hoc per-model `id_val` probability calibration (`Platt`, `Isotonic`, `Intercept`) and the standalone claim of discovering its routing harm fail novelty and confounding screens.
- **EVIDENCE:**
  1. **Prior-Art Overlap (`prior_art_comparison_matrix.md` Row 7):** Calibration without discrimination in LLM routing is already isolated in `Elbakoury et al. (2026, arXiv:2611.15911)`, classical `Murphy (1973)` (`REL != RES`), OOD calibration decay in `Ovadia et al. (2019, arXiv:1906.02530)`, `Platt (1999)`, `Zadrozny & Elkan (2002)`, and `UCCI (2026, arXiv:2605.18796)`.
  2. **Empirical Harm & Unresolved Scale Confound (`c2`, `c2b`, `F-P0-07`, `CE-06`):** `Isotonic` (`-1.1970 pp`, `pair_inv_rate 0.3308 -> 0.3551`), `Platt` (`-0.0883 pp`), and `Intercept` (`-0.1253 pp`) degraded `quality_tournament_eval.csv`; mathematically (`c2`, `c2b`), non-affine slope distortion ($f'(\xi) \neq 1$) and step-plateau ties break linear scalarization even at `REL_m = 0`. However, `v4` froze `pd_damped(0.005)` without retuning $(\lambda_0, \eta)$ for recalibrated score scales (`F-P0-07`).
- **VERIFICATION STATUS:** `VERIFIED` (prior art & `c2`/`c2b`); `PARTIALLY VERIFIED` (empirical magnitude confounded by `F-P0-07`).
- **SCIENTIFIC IMPLICATION:** Cannot stand as a primary or advancing novelty claim; `Isotonic` step collapse belongs strictly as a supporting mechanism detail in `MECH-05`, subject to a clean retuned `X4` secondary check.
- **NEXT ACTION:** Reject as novelty candidate; run gain-retuned `Platt`/`Isotonic` solely as a secondary `X4` ablation (`H13`).

### 4. `C08` & `C04` — Complex Router, Switching, Shrinkage, & Hybrid Probe Variants
- **FINDING ID:** `REJ-04`
- **CLAIM:** All added complex router, switching, abstaining, and heuristic residual variants (`OSPR`, `UCH`, `Meta-Switcher`, `SignRun-EWMA`, `Expl-Decoupled`, `Receipt-Scalar`, `Receipt-IO`, `FTTC`, `B1-LengthResid`, `B3-AlertTriggered-SparseQ`, `StaleArmExplorer`, `Agg-FS-PerModel`, plus `C04` `public_tariff_informed`+probe framed as an algorithm) fail Occam's razor, empirical accuracy, or prior-art checks.
- **EVIDENCE (`A054`, `A057`, `prior_art_comparison_matrix.md` Rows 5, 9, 13):**
  - **`OSPR` (OOD quality shrinkage/abstention):** Degrades `6/9` dev domains & `4/5` Suite A (`MBPP -5.28 pp`, `Chinese-Eval -12.09 pp`); prior art `Sun et al. (2022)` kNN OOD.
  - **`UCH` (`Hull-Pruned-PD`):** Loses `5/5` Suite A domains (`MBPP -7.59 pp`, `Chinese-Eval -13.55 pp`).
  - **Meta-Switcher / `Expl-Decoupled`:** Label-free single-arm bills confound `%Q`, `%M`, burst $L$, and cuts (`S2A`). Exploratory `Expl-Decoupled` fixed `S2B` (`+1.084 pp`) only by collapsing `Chinese-Eval` (`+0.511 -> +0.018 pp`); overlaps `Page-Hinkley`/`ADWIN`/`Hedge`.
  - **`SignRun-EWMA`:** Null once $\eta$ is damped (`+0.037 pp`, `p_Holm=0.64–1.0`); identical to `Graham et al. (2011)` sign charts.
  - **`Receipt-IO` / `FTTC` / `B1-LengthResid`:** `Receipt-IO` suffers `1.37x–1.89x` Duan smearing (`S2A gpt-4o-mini` `-0.558 pp` vs `EWMA-PM`); `FTTC` loses `-0.11` to `-2.38 pp`; `B1` falsified (`EV5 p_Holm=1.0`, `|ACF_1|<=0.014`).
  - **`StaleArmExplorer` / `Agg-FS-PerModel` / `B3-AlertTriggered-SparseQ`:** `StaleArmExplorer` imposes `1.1–12.75%` probe tax (`-0.130 pp, p=0.0273`); `Agg-FS` loses `-0.1094 pp` (`p=0.0488`) at `9.33x` slower runtime; `B3` triggers greedy arm cold-death (`-0.9188 pp, p_Holm=8.49e-7`).
  - **`C04` (`public_tariff_informed` + $\epsilon$-probe as new router):** Reading public provider tariffs is operational telemetry, not algorithmic invention; meanwhile, `A058` proves naive uniform $\epsilon$-probing across 3 expensive dormant arms requires $T_{\text{post}} > 5{,}179$ queries (`D_probe ~ 0.41`, `n_rec=14`) and fails break-even on `T=1,000` streams (`H27`).
- **VERIFICATION STATUS:** `VERIFIED` (`OSPR`, `UCH`, `SignRun`, `Receipt-IO`, `FTTC`, `B1`, `B3`, `StaleArm`, `Agg-FS`); `ANALYTICAL BOUND VERIFIED` ($\epsilon$-probe break-even).
- **SCIENTIFIC IMPLICATION:** Reinforces `A054`'s Occam's razor verdict: `q_hat - lam * c_tilde` + tuned fixed `eta` + optional `EWMA-PM` (plus optional Ridge-only `BiCaR-Shared`) cannot be beat by complex switching/shrinkage layers.
- **NEXT ACTION:** Archive `C08` variants in the Negative-Result Compendium (`C02`); retain `public_tariff_informed` strictly as an **information-class control** (`I2^tariff`) in `X5` (`C01`), not as a novel algorithm.

### 5. `C09` — Short-Horizon Few-Shot Labelled Target Probes (`Probe20` + $n/(n+k)$ Shrinkage, `z_ood_trigger`)
- **FINDING ID:** `REJ-05`
- **CLAIM:** Short-horizon few-shot labelled probing (`Probe20`, $n \times M$ target calls) fails both architectural scope (0%-label firewall) and economic break-even.
- **EVIDENCE (`HSO-09`, `A051:N12`, `prior_art_comparison_matrix.md` Row 8):**
  - Overlaps `James & Stein (1961)` shrinkage, `SaveRouter (2609.37402)` `SA-BEP`, and `Pandora's Router (2608.20316)`.
  - Adds only `+0.1175 pp` gross on LODO atop train-only `ExtraTrees`, degrades ID routing (`-0.86` to `-1.43 pp`; `-2.11 pp` unshrunk), `z_ood_trigger` achieves only `58.0%` recall, and **`0/40` cells break even by `T <= 1000`** (`27/40 = 67.5%` $T^* = \infty$ at $c_{\text{ann}} \ge \$0.01$/label; AIME shrank to 5 prompts).
- **VERIFICATION STATUS:** `VERIFIED` (Retrospective `seed=202`).
- **SCIENTIFIC IMPLICATION:** Proves test-time multi-arm probing is economically non-viable in short streams once strong source predictors (`ExtraTrees`) are used.
- **NEXT ACTION:** Exclude from primary positive claims; document concisely as negative economic boundary (`H26`).

### 6. `C10`, `C11`, & `C12` — Retired Theory, Hard-Cap Guards, & Retracted `E_Q_Proxy`
- **`C10` (`Theorem 1` Universal Regret & `Obs 1(3)` Zero Regret):** `0%` priority over `Elmachtoub & Grigas (2022)`, `Hu, Kallus & Mao (2022)`, and `Lucier et al. (2024)`; directly falsified by `c1` (heterogeneous ratios with `0` regret) and `c5` (`Var(lam_t) = 2.5e-5 > 0`). Retained strictly as a demoted scoped diagnostic Proposition inside `C01`.
- **`C11` (`TrainP99` / `ACI-Q90` Hard-Budget Guard):** Superseded by `ADP-HT (2611.05835)`; `C7A–B` (`109.5%`, `150%` overruns) and `X1` `RepairedGuard_TrainP99` (`max_br = 2.7779x`, `6.30% > 1.05x`) prove ex-ante quantile guards provide statistical tail reduction only, never hard caps without provider `max_tokens` + `c_t = 0` abstention. (`ACI-Q90` also lost `2/36`, `p_Holm=0.00123` due to `q_init=0` bug.)
- **`C12` (`E_Q_Proxy` `"+2.05 pp"` / `"87.5% Irreducible Noise"`):** Permanently retracted (`C05`) due to `68.5%` overall / `95.0%` FB LODO target leakage via pooled `[tr,va,te,ood]` KFold + `dom_means` and weak lexical features.
