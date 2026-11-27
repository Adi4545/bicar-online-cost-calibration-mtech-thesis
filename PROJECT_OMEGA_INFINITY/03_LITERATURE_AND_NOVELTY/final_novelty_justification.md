# Final Novelty Justification & Minimum Decisive Experiments (`X4` & `X5`)

**Tournament Director:** Agent `A060` (`PROJECT OMEGA INFINITY`)  
**Official Thesis Title (Unchanged):** *"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"* ([mtech_thesis.md#L1](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/thesis/mtech_thesis.md#L1))  
**Source Registry:** [novelty_candidate_registry.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/novelty_candidate_registry.md), [rejected_novelty_candidates.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/rejected_novelty_candidates.md), [prior_art_comparison_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/prior_art_comparison_matrix.md), [mechanism_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md), [fresh_exposure_audit.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/data/fresh_exposure_audit.json), [x1_repair_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json).

---

## 1. Selected Primary Flagship Contribution (`C01`, Rank #1 — Score `8.585 / 10`)

### `FINDING ID`: `NOV-FINAL-01` — Primary Flagship Selection
- **CLAIM:** The selected **Primary Flagship Contribution** within the unchanged official thesis title is:  
  > **A Measurement-Level and Mechanistic Boundary Theory of Online Cost Calibration Under Closed-Loop Budget Pacing: Three-Way Cost-Absorption Splitting, Frozen-State Zero-Switch Polytope Geometry, and Regime-Specific Calibration Blindness.**
  
  Specifically, under a strict 100% online quality-label-free firewall ($\hat{Q}$ frozen from `id_train`), this contribution establishes:
  1. **Three-Way Cost-Absorption & Information-Class Split (`MECH-01`, `MECH-04`, `N01`–`N03`, `N08`–`N09`):** Realized routing cost discrepancies decompose into (a) common-mode scale $\kappa$ and shared offsets $d_c(x_t)$ absorbed losslessly by damped primal-dual pacing $\lambda_t$ (vs. `Static-Lambda` collapse), (b) exogenous provider price revisions recovered by Tier-2 `public_tariff_informed` ($\mathcal{I}_2^{\text{tariff}}$, eliminating `U50` passive price-cut blindness $D_{\text{KL}}=0$), and (c) an irreducible ex-post output-token/CoT variance floor ($\Delta_{\text{out-tok}}$, `~90%` of remaining `TrueC` headroom) governed by `%Q/%M/%E` variance shares and predictor capacity (`Ridge` vs. `HistGBR`).
  2. **Frozen-State Zero-Switch Polytope & Margin-Orthogonal `LogMAE`-vs.-$Q$ Decoupling (`N02/N07`, `MECH-06`):** Evaluating calibrated vs. uncalibrated costs on the identical pre-decision state $(\hat{q}_t, \lambda_t, \mathcal{A}_t)$ defines the convex zero-switch polytope $\mathcal{P}_t^{(0)}(\lambda_t)$. Calibration improves matched-spend quality $Q$ **only** when direct polytope exits ($f_{\mathrm{sw}}^{\mathrm{dir}} > 0$) cross active Lagrangian chords under positive quality-cost alignment ($\tau_q > 0, \bar{r}_{CQ} \not\ll 0$), explaining why universal `all_arms` `LogMAE` reductions (`Diag 3`: `p_Holm = 0.0156–0.0469`) collapse to a TOST equivalence null ($\pm 0.30\text{ pp}$) on stationary/uniform traffic once $\eta$ is damped.
  3. **Targeted Shock Isolation vs. Complexity Inversion (`MECH-02`, `MECH-03`, `N04`):** Under isolated active-arm tariff hikes (`S2B`), minimal 2-scalar `EWMA-PM` isolates per-arm log-drift (`h_{1/2}=13.51` visits) and outperforms coupled `BiCaR-Hier` (`c6` collinear intercept gauge leak `75/173 = 43.35%`).
- **EVIDENCE:** Highest weighted tournament score (`8.585`: Orig `8.4`, Val `8.8`, Imp `8.8`, Viva `8.8`, Simp `8.2`, Eff `8.0`, Prac `8.5`); satisfies `NOV-ADJ-01`/`NOV-ADJ-02` by claiming **zero** published algorithmic primitives (`EWMA-PM`, `D-LinUCB`, $1/\sqrt{T}$ pacing) or falsified flagship theorems (`Obs 1(3)`, `Thm 1` demoted to scoped Proposition); backed by `c1–c6`, `MECH-01`–`MECH-07`, and `A051`–`A059`.
- **VERIFICATION STATUS:** `PARTIALLY VERIFIED` (math/counterexamples and retrospective `seed=202` evidence verified; fresh zero-overlap `X4`/`X5` execution of `E05` $\kappa/\sigma$ sweeps, `E06` polytope switch logging, and $\mathcal{I}_2^{\text{tariff}}$ control `NOT YET EXECUTED`).
- **SCIENTIFIC IMPLICATION:** Directly honors all four pillars of the official title (*Online Cost Calibration*, *Budget-Constrained Routing*, *Price Drift & Domain Shift*, *Predictor Strength*) with zero exaggeration and zero prior-art collision.
- **NEXT ACTION:** Execute decisive experiments `X4` & `X5` below to promote `C01` from `PARTIALLY VERIFIED` to `CONFIRMED` (or trigger `C02`).

---

## 2. Selected Explicit Fallback Contribution (`C02`, Rank #2 — Score `8.485 / 10`)

### `FINDING ID`: `NOV-FINAL-02` — Explicit Fallback Selection & Automatic Trigger Rule
- **CLAIM:** If confirmatory `X4`/`X5` finds `EWMA-PM - PD-Base < +0.25 pp` globally even under shift, OR if `C01`'s polytope/absorption predictors fail pre-registered Phase VII falsification gates (`TOURN-01`), the thesis pivots cleanly without title change to **Fallback `C02`**:
  > **Calibration Blindness, Causal Lever Ranking, and Evaluation Integrity in Budget-Constrained Multi-LLM Routing: A Verified Null and Negative-Result Compendium.**
  
  Its four locked pillars are:
  1. **Closed-Loop Causal Lever Hierarchy (`H08`–`H10`):** Empirically proving on zero-overlap corpora against `Domain-Mean`, `kNN`, `Static-Lambda`, and random 2-model baselines that `Train-Only Quality > Dual Step-Size Damping > Cost Calibration`, with zero `Q × EWMA` common-spend synergy (`+0.0145 pp`, `p_TOST = 0.0024`).
  2. **Five-Driver Calibration-Blindness Mechanism (`H35`, `A059`):** Explaining why even oracle `TrueC-PD` fails to yield universal gains (`FB HistGBR p=0.25`, `AutoBench r=-0.2085`, `25%` Second-Best reversals `c4`) via Drivers A–E.
  3. **Eight-Part Verified Negative-Result Compendium (`N14`):** Archiving `BiCaR-Hier` (`75/173` leak), `UnbRLS`/`Joseph` SPD collapse (`T=6,000`), `S2A` cut blindness, `OSPR`/`UCH`/`Naive-Greedy`, `Probe20` ($T^*=\infty$), `Isotonic` step collapse (`c2b`), `Prop 5` tail breaches (`2.7779x`), and `E_Q_Proxy` leakage retraction (`68.5%`).
  4. **Repaired Evaluation Standard & `11.5x` Linear Latency Arbitrage (`H30`–`H35`):** `X1` exact LP feasibility (`444/460`), `all_arms` common-support MAE vs. `pd_arms` selection bias (`Diag 3`), and `Ridge + EWMA-PM / BiCaR-Shared` matching/beating `HistGBR` at `11.5x–11.8x` lower CPU latency (`1.68` vs `19.84 ms/q`).
- **EVIDENCE:** Second-highest tournament score (`8.485`: Orig `7.6`, Val `9.1`, Imp `8.5`, Viva `8.9`, Simp `8.6`, Eff `8.4`, Prac `8.4`) with the highest `Validity/Evidence` score (`9.1`) in the entire tournament.
- **VERIFICATION STATUS:** `VERIFIED (Retrospective + X1 + c1–c6)` / `NOT YET EXECUTED (X4 baselines)`.
- **SCIENTIFIC IMPLICATION:** Guarantees a watertight, examiner-proof M.Tech thesis under *every* plausible `X4`/`X5` outcome—no negative empirical result can sink the thesis.
- **NEXT ACTION:** Automatically lock `C02` if `C01` triggers any Phase VII kill gate in `X4`/`X5`.

*(Note: Advancing Rank #3 **`C03`** (`7.600`, 4D Phase Diagram & `$0–250/M` Deployment Triage) runs inside `X4`/`X5` (`E07`–`E09`) as the empirical parameter map feeding `C01`, or documenting flat null boundaries inside `C02` if phase transitions vanish.)*

---

## 3. Minimum Decisive Experiments `X4` & `X5` (`NOT YET EXECUTED`)

All prior `v1–v4` and `X1` results remain strictly **retrospective (`split_seed=202`)**. Confirmatory locking requires **only two lean, pre-registered experiments** (`X4` and `X5`) executed on the verified zero-overlap datasets recorded in [fresh_exposure_audit.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/data/fresh_exposure_audit.json):
- **Family 1 (`xRouteBench-Generic`):** `4,323` post-filter rows (`8,216` pre-filter), `18` models, `9` domains ($\ge 250$ rows each), cost span `27.99x`, `0` hash / `stem100` / `shingle10` overlap.
- **Family 2 (`LLMRouterBench-Untouched20`):** `5,725` post-filter rows (`6,190` pre-filter), `11` models, `6` domains ($\ge 250$ rows each), cost span `33.81x`, `0` hash / `stem100` / `shingle10` overlap.
*(Total: `15` fresh independent domain clusters across `2` disjoint benchmark families, free of `seed=202` reuse, single-thread BLAS locked, fresh seeds `{404, 505, 606}`.)*

### Experiment `X4` — Fresh Zero-Overlap Causal Lever, TOST Equivalence & Zero-Switch Polytope Verification
- **Tests Candidates & Hypotheses:** `C01` (`H01, H08–H18`), `C02` (`H30–H32, H35, H36`), `C03` (`H19, H22`).
- **Pre-Locked Protocol & Repaired Codebase:**
  1. **Quality Predictor Ladder (`id_train`-only):** `Global-Mean`, `Domain-Mean`, `kNN`, `Ridge-Dense` (OOD inversion check), `ExtraTreesRegressor`, `HistGBR` (default & `id_val`-regularized), plus **cost-matched random 2-model baseline** (`2610.02762`).
  2. **Equal-Grid Isolated-Dev Controller & Calibrator Tuning (`H32`):** Tune fixed $\eta \in \{0.001, 0.002, 0.005, 0.01, 0.02\}$, `EWMA-PM`, and `BiCaR-Shared` strictly on `id_val` (no test-domain leakage; compare `PD-Base` legacy `0.02` vs. dev-tuned fixed $\eta$ vs. `horizon_sqrt`). Include `calibrate_static_lambda_safe` (`F-P0-06` fix) and `X1` `OfflineLP` (`444/460` feasibility gate).
  3. **Frozen-State Zero-Switch Polytope & Fixed-$\lambda$ Replay (`E06`):** Run `router_repaired.py` with **`track_action_switches=True`**, logging $g_t$, $\tilde{\kappa}_t$, pre-decision $\hat{f}_{\mathrm{cross}}(\tau)$ (from `id_val` $\hat{\sigma}_\delta$ only), $f_{\mathrm{sw}}$, $f_{\mathrm{sw}}^{\mathrm{dir}}$, $f_{\mathrm{sw}}^{\mathrm{dual}}$, pre-decision margin $\Delta_{\mathrm{raw}}$ bins, **fixed-$\lambda_t^{\mathrm{base}}$ replay** ($\Delta Q_{\mathrm{fixed-}\lambda}$), and `all_arms` vs. `pd_arms` MAE (`Diag 3`).
  4. **Secondary Confirmatory Checks (Non-Primary):** Gain-retuned `id_val` `Platt`/`Isotonic` sensitivity (`F-P0-07` fix, `H13`); common-realized-spend 4-way interaction (`common_interval_multi_contrast`, `H09`); exhaustive LODO jackknife across all `15` fresh domains (`n=9` + `n=6`).
- **Decisive Pass/Fail Gate (`X4`):**
  - **`C01` Confirmed on `X4` iff:** (a) `EWMA-PM` vs. tuned `PD-Base` stays within $\pm 0.30\text{ pp}$ TOST equivalence on stationary/LODO shifts (`H01`), (b) `f_sw = 0 => |\Delta Q| <= 1e-12`, $\hat{f}_{\mathrm{cross}}$ predicts $f_{\mathrm{sw}}$ ($\rho \ge 0.50$, LODO AUC $> 0.60$), and $\Delta Q_{\mathrm{fixed-}\lambda}$ isolates direct polytope exits (`H15`–`H17`), AND (c) `BestTrainQ > tuned-eta > cost-cal` holds with TOST-null 4-way interaction (`H08`, `H09`).
  - **Fallback to `C02` triggered if:** `EWMA-PM - PD-Base < +0.25 pp` broadly *and* `E06` polytope/ANOVA predictors fail LODO AUC $> 0.60$, OR if `ExtraTrees` collapses to `Domain-Mean`/`kNN`/random 2-model baseline across fresh domains (elevating `C02`'s Negative-Result & Causal-Audit framing as standalone thesis core).

### Experiment `X5` — Fresh Price-Drift Absorption Split ($\kappa, \sigma$), Tier-2 Tariff Control, & Tail-Safety Envelope
- **Tests Candidates & Hypotheses:** `C01` (`H02–H07, H18, H20`), `C02` (`H24, H28`), `C03` (`H20, H21, H23, H25, H27`).
- **Pre-Locked Protocol & Repaired Codebase:**
  1. **Controlled Perturbation Matrix (`E05`):** On fresh `xRouteBench-Generic` + `LLMRouterBench-Untouched20` (`id_train`-selected shock arms fixing `F-P0-03`):
     - *Common-mode scale sweep:* $\kappa \in \{0.5, 2.0, 4.0\}$, $\sigma_\delta = 0$ (`Static-Lambda` vs. `PD-Base` tuned $\eta$ vs. `TrueC-PD`, `H03`).
     - *Cross-arm spread & tariff shocks:* persistent $\sigma \in \{0.25, 0.5, 1.0\}$ + `5×` single-arm hikes + multi-provider hike+cut (`U50` regime, `H04, H06`).
     - *4D Phase Slice (`E07–E09` compact grid):* $b_{\text{frac}} \in \{0.06, 0.15, 0.30, 0.50\}$ (iso-spend Pareto interpolation $\Delta Q_{\mathrm{iso}}$ fixing `H31`) $\times$ $T \in \{300, 1200, 3000\}$ $\times$ `Ridge` vs. `HistGBR` (`%Q/%M/%E` ANOVA).
  2. **Information-Class Ladder (`I0 -> I1^bill -> I2^tariff -> I2^tariff+cal -> [ORACLE: TrueC]`):** Uses [`tariff_repaired.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/tariff_repaired.py) (ratio cancellation, fixing `1.37–1.89x` Duan smearing) to partition the `PredC -> TrueC` gap into dual-absorbed drift, Tier-2 public-tariff recovery (`U50` cure), and residual `out_tok_true` floor (`H05`–`H07`), plus a tight-budget `RepairedGuard_TrainP99` safety audit reporting `overrun > 1.05x`, `max_trace_br`, and `budget_feasible` (`H23`–`H25`).
- **Decisive Pass/Fail Gate (`X5`):**
  - **`C01` Confirmed on `X5` iff:** (a) `TrueC-PD - PD-Base(tuned eta) <= 0.30 pp` for $\kappa \in \{0.5, 2, 4\}$ while `Static-Lambda` collapses (`H03`), (b) `EWMA-PM` recovery grows monotonically in $\sigma \in \{0.25, 0.5, 1.0\}$ and beats `BiCaR-Shared`/`PD-Base` on active hikes (`H04`), (c) $\mathcal{I}_2^{\text{tariff}}$ reverses `U50` multi-provider cut+hike losses while leaving the majority of residual `TrueC` headroom in ex-post `out_tok_true` (`H05`–`H07`), and (d) `RepairedGuard_TrainP99` reduces `>1.05x` breach frequency while confirming `Prop 5` tail impossibility (`max_trace_br > 1.0` without `max_tokens`, `H24`).
  - **Fallback to `C02` triggered if:** Passive `EWMA-PM` fails to separate from `PD-Base` even at $\sigma=1.0$ (`< +0.25 pp`), or $\mathcal{I}_2^{\text{tariff}}$ fails to eliminate `U50` cut blindness—leaving `C02`'s Calibration-Blindness & Negative-Result Compendium as the verified empirical conclusion.
