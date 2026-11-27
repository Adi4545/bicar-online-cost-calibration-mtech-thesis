# Exploratory Hypotheses Registry (`H01`–`H36`) — Phase VI/VII Synthesis

**Tournament Director:** Agent `A060` (Novelty Tournament Director, `PROJECT OMEGA INFINITY`)  
**Official Thesis Title (Unchanged):** *"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"* ([mtech_thesis.md#L1](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/thesis/mtech_thesis.md#L1))  
**Synthesized Evidence:** Agents `A051`–`A059`, [prior_art_comparison_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/prior_art_comparison_matrix.md), [research_gap_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/03_LITERATURE_AND_NOVELTY/research_gap_analysis.md), [mechanism_analysis.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/mechanism_analysis.md), [competing_explanations.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/competing_explanations.md), [hidden_scientific_observations.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/hidden_scientific_observations.md), [counterexamples.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/04_SCIENTIFIC_DISCOVERY/counterexamples.md), [x1_repair_summary.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/x1_repair_summary.json), [fresh_exposure_audit.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/data/fresh_exposure_audit.json).

> **Epistemic Hygiene Rule:** Every hypothesis separates **VERIFIED** retrospective/mathematical facts from **NOT YET EXECUTED** confirmatory predictions (`X4`/`X5` on zero-overlap benchmarks). No retracted (`E_Q_Proxy`, `BiCaR-Hier`, legacy infeasible `OfflineLP`) or banned (`arXiv:2604.09613`) artifacts are claimed as positive evidence.

---

## Cluster I — Cost-Absorption Split, Dual Pacing & Information-Class Hierarchy (`H01`–`H07`)

### `H01` — Receipt-Only `EWMA-PM` Equivalence Null Under Tuned Dual Pacing (`A051:N01`, `A059`, `CE-01`, `HSO-03`)
- **Assumptions:** Strict 0% online quality-label firewall (frozen train-only $\hat{Q}$); finite stream $T \in [300, 3000]$; damped dual pacer ($\eta \in \{0.002, 0.005\}$ or $0.08/\sqrt{T}$); routine ID/LODO/uniform workloads without isolated active-arm price hikes.
- **Predictions:** Cluster-mean matched-spend quality delta `EWMA-PM - PD-Base(None)` falls within $\pm 0.30\text{ pp}$ (`p_TOST < 0.05`) on unexposed `X4`/`X5` clusters, replicating retrospective `n=20` TOST equivalence (`+0.0872 pp`, `p_TOST=0.0139` under `horizon_sqrt`; `+0.0736 pp`, `p_TOST=0.0032` under `pd_damped`).
- **Competing Explanations:** `CE-01(A)` claims receipt calibration broadly boosts routing; `CE-01(B)` attributes legacy gains to mistuned $\eta=0.02$ jitter, `RB:MBPP` outlier, and curve pseudoreplication.
- **Falsification Criteria:** Reject `H01` if `EWMA-PM - PD-Base > +0.30 pp` with cluster-level Holm `p < 0.05` across unexposed non-tariff-shock `X4` clusters at equal spend.
- **Status:** `VERIFIED (Retrospective seed=202)` / `NOT YET EXECUTED (X4/X5)`.

### `H02` — Three-Way Controller Error-Absorption Split (`A050:MECH-01`, `A056`)
- **Assumptions:** Cost perturbation decomposes as $\tilde{c}_{t,m} = \kappa\hat{c}_{t,m} + d_c(x_t) + \kappa\hat{c}_{t,m}(u_m(x_t)-1)$ with binding budget $b$ and affine-safe tie tolerance ($\le 10^{-12}$ scaled).
- **Predictions:** Common scale $\kappa$ and shared additive offset $d_c(x_t)$ are absorbed with zero static KKT regret by $\tilde{\lambda} = \kappa\lambda^*$; mistuned fixed $\eta=0.02$ induces both $O(\eta)$ stationary AR(1) $\mathrm{Var}(\lambda_t)$ jitter and transient overshoot (`-0.36` to `-0.46 pp`); only unabsorbed cross-arm dispersion $u_m(x_t)-1$ drives second-order/boundary regret.
- **Competing Explanations:** Static-$\lambda$ ignores $\kappa$; legacy `Obs 1(3)` claimed constant-step PD has zero stationary variance (`c5` refutes: `Var=2.5e-5 > 0`).
- **Falsification Criteria:** Reject if $\kappa$-scaled streams break invariance beyond tie-tolerance bounds or stationary $\mathrm{Var}(\lambda_t)$ fails to scale linearly with $\eta$.
- **Status:** `VERIFIED (c3, c5, MECH-01)` / `NOT YET EXECUTED (X5 E05 sweep)`.

### `H03` — Common-Mode Scale Absorption ($\kappa \in \{0.5, 2, 4\}$) vs. `Static-Lambda` Collapse (`A056:N03`)
- **Assumptions:** Pure common-mode shift $\rho_m(x) \equiv \kappa \in \{0.5, 2, 4\}$ ($\sigma_\delta = 0$); strictly binding $b \in (c_{\min}(\kappa), c_{\max}^{\mathrm{opt}}(\kappa))$; non-oscillatory tuned $\eta$ avoiding Proposition 3 overshoot and burn-in lag.
- **Predictions:** `TrueC-PD - PD-Base(tuned eta) <= 0.30 pp` for all $\kappa \in \{0.5, 2, 4\}$, whereas `Static-Lambda` suffers $> 0.30\text{ pp}$ loss via fallback exhaustion at $\kappa \in \{2,4\}$ and unused budget slack $\lambda^*(b - \mathbb{E}[c])$ at $\kappa = 0.5$.
- **Competing Explanations:** Transient burn-in at $\kappa=4$ under untuned $\eta=0.02$ (`RB WrapperHidden` `0.339 pp` > `0.30 pp`) can mimic steady-state KKT failure if $\eta$ is not tuned.
- **Falsification Criteria:** Falsified on `E05/X5` if `TrueC-PD - PD-Base > 0.30 pp` at dev-tuned non-oscillatory $\eta$, or if `Static-Lambda` stays within $0.30\text{ pp}$ of `PD-Base` at $\kappa=4$.
- **Status:** `PARTIALLY VERIFIED (c3, RB 0->5-shot)` / `NOT YET EXECUTED (E05/X5)`.

### `H04` — Cross-Arm Relative Spread ($\sigma \in \{0.25, 0.5, 1.0\}$) Monotone Loss & `EWMA-PM` Recovery (`A056:N04`, `MECH-02`)
- **Assumptions:** Persistent arm-specific log-shifts $\tilde{\delta}_m$ with $\sum_m \tilde{\delta}_m \approx 0$ ($\kappa \approx 1$) and spread $\sigma \in \{0.25, 0.5, 1.0\}$ under binding budget $b$.
- **Predictions:** `TrueC-PD - PD-Base` increases strictly monotonically across $\sigma \in \{0.25, 0.5, 1.0\}$; `EWMA-PM` ($\gamma=0.95, \mu=2.0$, $h_{1/2}=13.51$ visits) beats `PD-Base`, `BiCaR-Shared`, and `BiCaR-Hier-Clip` on active/over-selected arms with recovery scaling monotonically in $\sigma$.
- **Competing Explanations:** Purely i.i.d. per-query noise (`%E`) rather than persistent `%M` arm bias yields zero `EWMA-PM` gain; passive $\tilde{\delta}_m < 0$ arm starvation (`U50`) limits full recovery vs. `TrueC-PD`.
- **Falsification Criteria:** Falsified on `E05/X5` if `PD-Base` loss is non-increasing in $\sigma$, or `EWMA-PM` fails to beat `PD-Base` and `BiCaR-Shared` at $\sigma=1.0$.
- **Status:** `PARTIALLY VERIFIED (S2B +0.781 pp, p=1.22e-4)` / `NOT YET EXECUTED (E05/X5)`.

### `H05` — Information-Class Hierarchy & Three-Way Headroom Split (`A051:N02`, `A057:H-N08.1/H-N09.1`)
- **Assumptions:** Frozen $\hat{Q}$ and common damped $\eta$; ordered information classes $\mathcal{I}_0 \prec \mathcal{I}_1^{\text{bill}} \prec \mathcal{I}_1^{\text{tok}} \prec \mathcal{I}_2^{\text{tariff}} \preceq \mathcal{I}_2^{\text{tariff+cal}} \prec \mathcal{I}_3^{\text{oracle}}$; baseline tariffs verified via train-only OLS (avoiding `FusionBench deepseek-r1` stale metadata).
- **Predictions:** Under tariff shifts, `Q(I2^tariff) > max{Q(I1^bill), Q(I1^tok)}`; across mixed shift + tariff drift, `PredC -> TrueC` headroom splits into dual-absorbed drift, `TariffInformed` recovery (`~10%` / `+0.1036 pp` on `A1`), and an irreducible ex-post `out_tok_true` floor (`~90%` / `+0.9390 pp`).
- **Competing Explanations:** Naive passive receipt updates (`EWMA-PM`, `Receipt-IO`) claim to track tariffs without price sheets, failing on simultaneous hike+cut shifts (`S2A`).
- **Falsification Criteria:** Falsified if `public_tariff_informed` ($\mathcal{I}_2^{\text{tariff}}$) fails to beat `EWMA-PM`/`Receipt-IO` on `S2A`/`X5` multi-provider tariff revisions, or if `TariffInformed` captures $>50\%$ of `TrueC - PD-Base` without token-length knowledge.
- **Status:** `PARTIALLY VERIFIED (A1 split)` / `NOT YET EXECUTED (I2^tariff on X5)`.

### `H06` — Asymmetric Passive Price-Cut Blindness ($D_{\text{KL}}=0$, `U50`) & Tariff-Ratio Soundness vs. Duan Smearing (`A057:H-N08.3`, `MECH-04`)
- **Assumptions:** Unchosen expensive frontier arm receives price cut $\kappa_{m^*} < 1$ while active arms stay flat or hike ($\kappa_m > 1$), with zero forced exploration ($\epsilon = 0$).
- **Predictions:** Under $\mathcal{I}_1^{\text{bill}}/\mathcal{I}_1^{\text{tok}}$, $D_{\text{KL}}(\mathbb{P}^{(0)}|_{\mathcal{F}_T}\|\mathbb{P}^{(1)}|_{\mathcal{F}_T}) = 0$ on unselected $m^*$ while hikes raise $\lambda_t$, locking passive calibrators below `PD-Base` (`-0.08` to `-0.71 pp` vs `TrueC +0.996 pp`). Under $\mathcal{I}_2^{\text{tariff}}$, multiplicative tariff-ratio scaling cancels `Receipt-IO`'s `1.37x–1.89x` Duan-smearing upward bias.
- **Competing Explanations:** Dual slack or noise might accidentally sample cut arms (`S2B 0.3x`), masking blindness unless simultaneous active-arm hikes push $\lambda_t$ up (`S2A`).
- **Falsification Criteria:** Falsified if passive `EWMA-PM` achieves positive $\Delta Q$ on multi-provider cut+hike schedules (`U50`), or canceling Duan smearing fails to close the `-0.558 pp` `Receipt-IO` deficit on `gpt-4o-mini` asymmetric shocks.
- **Status:** `VERIFIED (S2A deficit & Duan bias)` / `NOT YET EXECUTED (Tariff-ratio fix in X5)`.

### `H07` — Irreducible Output-Token Uncertainty Floor & Orthogonalized $\mathcal{I}_2^{\text{tariff+cal}}$ (`A057:H-N09.2/H-N09.3`)
- **Assumptions:** Static-tariff LODO domain shift (`S1`, `S3A`, `X4`) vs. combined tariff+domain shift; zero-intercept residual calibration (`BiCaR-Shared` or `EWMA-PM`) atop $\mathcal{I}_2^{\text{tariff}}$.
- **Predictions:** On static-tariff LODO, $\mathcal{I}_2^{\text{tariff}} \equiv \mathcal{I}_0$, leaving $\Delta_{\text{out-tok}} > 0$ dominated by `%E` latent reasoning length (`46%–62%`). Combining exact $\mathcal{I}_2^{\text{tariff}}$ with zero-intercept residual calibration ($\mathcal{I}_2^{\text{tariff+cal}}$) avoids `BiCaR-Hier`'s `-0.123 pp` shock deficit without losing `BiCaR-Shared` LODO gains.
- **Competing Explanations:** Coupled `BiCaR-Hier` tries to learn both simultaneously via intercepts; `FTTC` tries prompt-conditioned length factorization (`-0.11` to `-2.38 pp`).
- **Falsification Criteria:** Falsified if ex-ante prompt calibrators close $>50\%$ of `o3-mini` $\Delta_{\text{out-tok}}$ or if $\mathcal{I}_2^{\text{tariff+cal}}$ fails to beat `BiCaR-Hier-Clip` on pooled shock models (`n=9`).
- **Status:** `PARTIALLY VERIFIED` / `NOT YET EXECUTED (X5)`.

---

## Cluster II — Causal Lever Decomposition, Predictor Capacity & Ranking Geometry (`H08`–`H14`)

### `H08` — Closed-Loop Causal Lever Hierarchy (`Quality > Step-Size Damping > Cost Calibration`) (`A051:N05`)
- **Assumptions:** Unexposed `X4`/`X5` corpora evaluated at cluster level against `Domain-Mean`, `Global-Mean`, `kNN`, `Static-Lambda`, and a cost-matched random 2-model baseline (`2610.02762`).
- **Predictions:** Across closed-loop budget-paced routing, upgrading train-only $\hat{Q}$ (`+1.68` to `+2.74 pp` over legacy `OldQ`) exceeds dual step-size damping (`+0.36` to `+0.46 pp` over $\eta=0.02$), which exceeds receipt cost calibration (`+0.07 pp` TOST null)—subject to non-universality across domains (`H10`).
- **Competing Explanations:** Unpaced router benchmarks (`2606.07587`, `2610.02762`) omit closed-loop $\eta$ variance; legacy `v1–v3` attributed controller/quality headroom to cost calibration.
- **Falsification Criteria:** Falsified if on unexposed `X4`, `EWMA-PM` gain over `PD-Base` (at tuned $\eta$) exceeds both tuned-vs-legacy $\eta$ gain and `BestTrainQ` vs `Domain-Mean`/`kNN` gain.
- **Status:** `VERIFIED (Retrospective seed=202)` / `NOT YET EXECUTED (X4/X5)`.

### `H09` — Common-Realized-Spend Four-Way Interaction Equivalence Null (`A051:N06`, `CE-04`, `HSO-04`)
- **Assumptions:** Single shared realized-spend interval $[\max_p \min_b \bar{c}_p(b), \min_p \max_b \bar{c}_p(b)]$ across all four policies (`OldQ/BestTrainQ` $\times$ `OldPredC/EWMA` $\times$ `HorizonCtrl/TunedCtrl`).
- **Predictions:** Four-way `Q × EWMA` interaction is TOST-equivalent to zero within $\pm 0.30\text{ pp}$ overall (retrospective `+0.0145 pp`, `tost_p = 0.0024`) and non-positive under `LODO+5x` (`-0.2506 pp`), showing additive or sub-additive independence.
- **Competing Explanations:** `v4` reported `+0.343/+0.704 pp` synergy by subtracting pairwise deltas integrated over unaligned spend intervals (`exp_causal_bottleneck_v4.py:698-712`).
- **Falsification Criteria:** Falsified if `common_interval_multi_contrast` on unexposed `X4`/`X5` yields a cluster-significant positive 4-way interaction $> +0.30\text{ pp}$ (`p_Holm < 0.05`).
- **Status:** `VERIFIED (Retrospective seed=202)` / `NOT YET EXECUTED (X4/X5)`.

### `H10` — `ExtraTrees` Outlier Concentration & Linear/BTL OOD Extrapolation Collapse (`A051:N08`, `CE-03`, `HSO-01`, `HSO-02`)
- **Assumptions:** Strictly `id_train`-only fitting on lexical/embedding features tested under LODO domain shifts.
- **Predictions:** Bounded-leaf ensembles (`ExtraTreesRegressor`) avoid catastrophic OOD extrapolation of `Ridge-Dense` (`Global-Mean` beats `Ridge-Dense` by `+12.86 pp` on `Frontier:arc-agi`) and `Pairwise-BTL-Logit` (`-12.24 pp` on `simpleqa`), yet `>80%` of `ExtraTrees`'s edge over `Domain-Mean` concentrates in sparse structural-shift outliers (collapsing `+1.3062 -> +0.1048 pp` excl. top-2 retrospectively).
- **Competing Explanations:** `v4` tournament framed `ExtraTrees` as universally superior semantic routing by using `Ridge-Dense` as primary comparator (`CE-03(A)`).
- **Falsification Criteria:** Falsified on `X4` if `ExtraTrees` beats `Domain-Mean`, `kNN`, and `HistGBR` broadly across $\ge 70\%$ of untouched domains after removing top-2 outliers (`p_Holm < 0.05`), or if `Ridge-Dense` fails to exhibit OOD inversion.
- **Status:** `VERIFIED (Retrospective seed=202)` / `NOT YET EXECUTED (X4)`.

### `H11` — Asymmetric Predictor-Capacity Phase Inversion & `%Q/%M/%E` Mediation (`A052:H-N05a/H-N05b`)
- **Assumptions:** Two-way ANOVA on $\delta_{i,m} = \ln(c_{i,m}/\hat{c}_{i,m})$ decomposes residual variance into `%Q` (shared query), `%M` (per-model), `%E` (interaction), with $\psi_{\text{SNR}} = (\%Q + \%M)/\%E$.
- **Predictions:** Holding $\hat{q}$ fixed, calibration $\Delta Q$ is monotonically non-increasing in offline $\hat{c}$ capacity (`Ridge -> MLP -> HistGBR`) because stronger $\hat{c}$ absorbs `%Q` and inflates `%E` (`55.79% -> 62.36%` on FB, collapsing even `TrueC-PD` to `+0.195 pp, p=0.25` NS). Conversely, in OOD shifts where `HistGBR` overfits $\hat{q}$ while `Ridge` preserves linear cost offsets, `(Ridge + Cal)` dominates `(HistGBR + PD-Base)` in both quality and `11.5x–11.8x` CPU latency.
- **Competing Explanations:** `id_val`-tuned regularized `HistGBR` (`max_depth=3, l2=10`) might recover OOD $\hat{q}$ stability without losing `%Q` cost accuracy.
- **Falsification Criteria:** Falsified if stronger offline $\hat{c}$ increases $\Delta Q_{\text{BiCaR-Shared}}$ across $\ge 8$ LODO domains, or if `id_val`-regularized `HistGBR + PD-Base` beats `Ridge + BiCaR-Shared` across `8/8` FB domains.
- **Status:** `PARTIALLY VERIFIED (Diag 2, FB)` / `NOT YET EXECUTED (Controlled C-sweep & reg-HGB in X4)`.

### `H12` — Quality-Cost Alignment Threshold ($\tau_q \le 0, \bar{r}_{CQ} < -0.15$) & Second-Best `TrueC` Reversals (`A052:H-N05a(2)`, `A059`, `CE-07`, `HSO-07`)
- **Assumptions:** Misranked $\hat{q} \neq q$ or reasoning corpora with negative within-model cost-quality correlation ($\bar{r}_{CQ} < -0.15$, e.g., `AutoBench` `19/20` models `r = -0.2085`).
- **Predictions:** When $\tau_q \le 0$ or $\bar{r}_{CQ} < -0.15$, cost calibration (even oracle `TrueC-PD`) yields $\Delta Q \le 0$ (`TrueC` loses `3/12 = 25%` causal clusters and `-0.321 pp` on `AutoBench Suite 4A`) by stripping accidental Second-Best error cancellation (`c4`) and exploiting spurious $\hat{q}_m / c_{t,m}$ bargains.
- **Competing Explanations:** Naive monotonicity assumes replacing $\hat{c}$ with $c_{\text{true}}$ always improves or bounds routing quality (`CE-07(A)`).
- **Falsification Criteria:** Falsified if under $\tau_q \le 0$ or $\bar{r}_{CQ} < -0.15$, online cost calibration yields cluster-significant $\Delta Q > +0.25\text{ pp}$ at matched spend.
- **Status:** `VERIFIED (c4, AutoBench, 25% cluster losses)` / `NOT YET EXECUTED (Controlled tau_q sweep)`.

### `H13` — Within-Prompt Cardinal Margin Law (`pair_inv_rate`) vs. Gain-Retuned Post-Hoc Calibration (`A051:N11`, `CE-06`, `HSO-05`, `MECH-05`)
- **Assumptions:** Routing rule $\arg\max_m (\hat{q}_{t,m} - \lambda_t \tilde{c}_{t,m})$; `id_val` post-hoc transforms (`Platt`, `Isotonic`, `Intercept`) evaluated **after retuning $(\lambda_0, \eta)$** on `id_val` to remove `F-P0-07` scale-shift confounding.
- **Predictions:** Routing $Q$ correlates negatively with within-prompt `pair_inv_rate` ($r \approx -0.59$ to $-0.78$) and weakly with marginal `ECE`/`MSE`. Even after retuning $(\lambda_0, \eta)$, per-model `Isotonic` step-plateau ties (`c2b`) and non-affine `Platt` slope distortion ($f'(\xi) \neq 1$, `c2`) fail to improve OOD routing $Q$ over uncalibrated `ExtraTrees`.
- **Competing Explanations:** `F-P0-07` flags that legacy `-0.088` to `-1.197 pp` losses were confounded by frozen `eta = 0.005`, leaving open whether gain retuning rescues `Platt`/`Intercept`.
- **Falsification Criteria:** Falsified if gain-retuned `Isotonic` or `Platt` beats uncalibrated `ExtraTrees` by $> +0.30\text{ pp}$ (`p_Holm < 0.05`) on unexposed `X4` LODO clusters.
- **Status:** `VERIFIED (c2, c2b, pair_inv_rate)` / `NOT YET EXECUTED (Gain-retuned X4 check)`.

### `H14` — `BiCaR-Shared` Linear-Shift Niche vs. `BiCaR-Hier` Collinear Intercept Gauge Leak (`A051:N04`, `A054`, `MECH-03`)
- **Assumptions:** 19D discounted Ridge (`BiCaR-Shared`) vs. coupled shared+per-model intercepts (`BiCaR-Hier`) under `reg_sh=30, reg_m=15`, `gamma_sh=0.992, gamma_m=0.985`.
- **Predictions:** `BiCaR-Shared` yields cluster-level NS vs. `None` (`+0.2158 pp, p=0.3118`) and `EWMA-PM` once pacing is damped and nonlinear $\hat{Q}$ is used, concentrating gains in linear `%Q >> %M` shifts (`FB Ridge`, `RB:MBPP`). Meanwhile, `BiCaR-Hier` suffers `c6` collinear intercept non-identifiability and asymmetric-ridge spillover ($\frac{75}{173}\nu_1\Delta \approx 43.35\%$), losing `8/9` shock models to 2-scalar `EWMA-PM` (`-0.123 pp, p=0.0117`).
- **Competing Explanations:** Legacy `v3` claimed hierarchical sharing captures both `%Q` and `%M`; `Expl-Decoupled` showed removing cross-arm coupling fixes `S2B` (`+1.084 pp`) but collapses `Chinese-Eval` (`+0.511 -> +0.018 pp`).
- **Falsification Criteria:** Falsified if `BiCaR-Hier-Clip` beats `max(EWMA-PM, BiCaR-Shared)` on a continuous $r_{M/Q}$ sweep (`p < 0.05`), or if `BiCaR-Shared` achieves TOST superiority (`> +0.30 pp`) across untouched `ExtraTrees` `X4` clusters.
- **Status:** `VERIFIED (c6, 8/9 shock loss, S1/RB NS)` / `NOT YET EXECUTED (X4 ExtraTrees + r_M/Q sweep)`.

---

## Cluster III — Margin Geometry, Zero-Switch Polytope & 4D Phase Boundaries (`H15`–`H22`)

### `H15` — Zero-Switch Polytope Exact Invariance & LogMAE-vs-$Q$ Decoupling (`A055:H1/FT1`, `MECH-06`)
- **Assumptions:** Frozen pre-decision state $(\hat{q}_t, \lambda_t, \mathcal{A}_t)$ defining zero-switch polytope $\mathcal{P}_t^{(0)}(\lambda_t) = \{u \in \mathbb{R}_+^M : \lambda_t(u_{m_t^{(1)}} - u_m) \le \hat{q}_{t,m_t^{(1)}} - \hat{q}_{t,m}\}$.
- **Predictions:** Whenever $f_{\mathrm{sw}} = 0$ (effective costs stay inside $\mathcal{P}_t^{(0)}$ with matching $\lambda_t, \mathrm{fb}_t$), $\Delta Q \equiv 0$ identically regardless of `Diag 3` log-cost MAE reductions (`p_Holm = 0.0156–0.0469`), and $|\Delta Q| \le f_{\mathrm{sw}}$ holds unconditionally.
- **Competing Explanations:** Standard regression validation assumes lower cost `LogMAE` linearly improves routing quality.
- **Falsification Criteria:** Falsified on `E06` if any stream with $f_{\mathrm{sw}} = 0$ exhibits $|\Delta Q| > 10^{-12}$, if $|\Delta Q| > f_{\mathrm{sw}}$, or if within $f_{\mathrm{sw}} < 0.01$ Spearman $\rho(\Delta\text{MAE}, \Delta Q) > 0.30$ (`p < 0.05`).
- **Status:** `VERIFIED (Algebraic & c1)` / `NOT YET EXECUTED (E06 switch logging)`.

### `H16` — Strictly Pre-Decision Score-Margin Susceptibility Predicts Switch Activity (`A055:H2/FT2/FT6`, `A059:Driver E`)
- **Assumptions:** Pre-decision critical perturbation margin $\tilde{\kappa}_t(\lambda_t) = \min_{m \neq m_t^{(1)}} \frac{g_{t,m}(\lambda_t)}{\lambda_t(\hat{c}_{t,m_t^{(1)}} + \hat{c}_{t,m})}$ and `id_val` residual dispersion $\hat{\sigma}_{\delta,m}$ giving $\hat{f}_{\mathrm{cross}}(\tau)$ with zero online calibration rollout.
- **Predictions:** Cross-domain $\hat{f}_{\mathrm{cross}}(\tau)$ predicts realized label-free switch fraction $f_{\mathrm{sw}}$ ($\rho \ge 0.50$), and meaningful $\Delta Q_{\mathrm{iso}} > +0.10\text{ pp}$ concentrates in narrow-margin, switch-active strata (ROC-AUC $> 0.60$). Replacing `Ridge` with `HistGBR` shrinks $|\hat{\delta}|$ inside $\mathcal{P}_t^{(0)}$, driving $f_{\mathrm{sw}}^{\mathrm{dir}} \to 0$ on `7/8` FB domains.
- **Competing Explanations:** Gains might arise purely from closed-loop dual-variance stabilization (`f_sw^dual`) unrelated to pre-decision score margins.
- **Falsification Criteria:** Falsified on `E06` if LODO ROC-AUC $\le 0.60$, $\rho(\hat{f}_{\mathrm{cross}}, |\Delta Q_{\mathrm{iso}}|) \le 0.20$, or $\rho(\hat{f}_{\mathrm{cross}}, f_{\mathrm{sw}}) < 0.50$.
- **Status:** `NOT YET EXECUTED (E06)`.

### `H17` — Fixed-$\lambda$ Counterfactual Replay Attribution (`A055:FT3`, `MECH-06`)
- **Assumptions:** Exact replay of calibrated $\hat{c}_t^{\mathrm{eff}}$ under frozen baseline dual path $\lambda_t^{\mathrm{base}}$ vs. coupled $\lambda_t^{\mathrm{cal}}$; patched fallback accounting (`router_repaired.py#L157`) + pre-decision margin $\Delta_{\mathrm{raw}}$ binning.
- **Predictions:** Genuine cost-calibration gains (`S2B`, `FB:mbpp`, `RB:MBPP`) exhibit positive fixed-$\lambda$ replay gain ($\Delta Q_{\mathrm{fixed-}\lambda} > 0$) driven by substantive direct polytope exits ($f_{\mathrm{sw}}^{\mathrm{dir}}$ at non-trivial $|\Delta_{\mathrm{raw}}|$), whereas stationary gains disappear under fixed-$\lambda$ replay (`f_sw^dual` noise).
- **Competing Explanations:** Apparent calibration wins may stem entirely from altered $\lambda_t$ variance (`f_sw^dual`) rather than improved cost rankings inside $\mathcal{P}_t^{(0)}$.
- **Falsification Criteria:** Falsified if $\Delta Q_{\mathrm{fixed-}\lambda} \le 0$ on $>50\%$ of positive-gain clusters while coupled $\Delta Q > 0$.
- **Status:** `NOT YET EXECUTED (E06)`.

### `H18` — Adversarial Non-Sufficiency of Switching (`A055:H4/FT4`)
- **Assumptions:** High switch activity ($f_{\mathrm{sw}} > f_{\min}$) occurring under `S2A` price cuts, `AutoBench` negative $\bar{r}_{CQ}$, or misranked OOD $\hat{q}$ / long bursts $L \ge 1/\eta$.
- **Predictions:** Narrow margins and high $f_{\mathrm{sw}}$ are necessary but **not sufficient** for $\Delta Q_{\mathrm{iso}} > 0$: under adversarial regimes (`S2A`, `AutoBench`, `RB:MBPP` $L=600$), $\mathbb{P}(\Delta Q_{\mathrm{iso}} > 0 \mid f_{\mathrm{sw}} > f_{\min}) < 0.50$.
- **Competing Explanations:** Naive switch sufficiency asserts any large $f_{\mathrm{sw}}^{\mathrm{dir}}$ under cost MAE reduction improves $Q$.
- **Falsification Criteria:** Naive sufficiency is killed if precision $< 0.50$ on adversarial suites; `H18` itself is falsified if `EWMA-PM` wins $>75\%$ (`p < 0.05`) on `S2A` cuts or `AutoBench` whenever $f_{\mathrm{sw}} > f_{\min}$.
- **Status:** `PARTIALLY VERIFIED (Aggregate S2A/AutoBench losses)` / `NOT YET EXECUTED (E06 conditional on f_sw)`.

### `H19` — Decision-Relevance Index (`DRI`) & Finite-Horizon Crossover Ordering (`A052:H-N01a/H-N01b`)
- **Assumptions:** $\mathrm{DRI} = p_{\mathrm{flip}}\cdot\psi_{\mathrm{SNR}}\cdot\max(0, \tau_q) - \kappa_{\mathrm{var}}\frac{p_{\mathrm{eff}}}{\min(T, \tau_{\mathrm{cal}})}$ with $p_{\mathrm{eff}} = 1$ (`EWMA-PM`), $19$ (`BiCaR-Shared`), $19+2M$ (`BiCaR-Hier`).
- **Predictions:** Cells with $\Delta\text{MAE} > 0$ and $\mathrm{DRI} \le \tau_{\text{DRI}}$ (`FB HistGBR` $\psi_{\text{SNR}} = 0.604$) yield $\Delta Q \approx 0$. For positive headroom, crossover horizon satisfies $T^*_{\text{EWMA-PM}} < T^*_{\text{BiCaR-Shared}} < T^*_{\text{BiCaR-Hier}}$ under per-arm traffic, reversing to $T^*_{\text{BiCaR-Shared}} < T^*_{\text{EWMA-PM}}$ under distributed `%Q` OOD shifts across $M \ge 10$ arms.
- **Competing Explanations:** Constant-sign asymptotic ordering claims `BiCaR` dominates uniformly across $T \in [100, 3000]$.
- **Falsification Criteria:** Falsified if `DRI <= tau_DRI` (`%E >= 0.60`, `TrueC <= +0.20 pp`) yields clustered Holm $\Delta Q > +0.30\text{ pp}$, or if $\Delta Q_a(T)$ shows zero monotonic crossover across $T \in \{100, 250, 500, 1000, 2000\}$.
- **Status:** `NOT YET EXECUTED (4D T-sweep)`.

### `H20` — Relative Cost Spread $\times$ Heterogeneity Geometry Bifurcation (`A052:H-N06a/H-N06b`)
- **Assumptions:** Portfolio span $S_{\text{port}} = \max_m \bar{c}_m/\min_m \bar{c}_m$, dynamic shift dispersion $\mathrm{CV}(\rho)$, and variance ratio $r_{M/Q} = \%M/\%Q$.
- **Predictions:** Calibration splits into 4 geometry zones: (1) $\mathrm{CV}(\rho) < 0.05 \implies |\Delta Q| \le 0.15\text{ pp}$; (2) $\mathrm{CV}(\rho) \ge 0.15, r_{M/Q} < r_{\text{crit}} \in [0.05, 0.12] \implies$ `BiCaR-Shared` leads; (3) $r_{M/Q} > r_{\text{crit}}$ or hike $\Delta\rho_m \ge 1.5\times \implies$ `EWMA-PM` leads; (4) unchosen $\Delta\rho_m < 0 \implies$ passive trap. Shrinking $S_{\text{port}}$ ($119\times \to 5\times$) reduces `TrueC` oracle gap and tail breaches.
- **Competing Explanations:** Coupled `BiCaR-Hier` claims to bridge zones (2) and (3) continuously.
- **Falsification Criteria:** Falsified if `BiCaR-Hier-Clip` beats `max(EWMA-PM, BiCaR-Shared)` by $> +0.20\text{ pp}$ (`p < 0.05`) across $\ge 3$ interior $r_{M/Q}$ points, or if trimming $S_{\text{port}}$ to $5\times$ fails to shrink `TrueC-PD - PD-Base`.
- **Status:** `PARTIALLY VERIFIED (Fixed points)` / `NOT YET EXECUTED (Continuous r_M/Q & S_port sweeps)`.

### `H21` — Inverted-U Budget-Tightness Law & Four-Zone Dynamic Phase Diagram (`A052:H-N10a/H-N10b`)
- **Assumptions:** Normalized budget $b_{\text{frac}} \in (0, 1)$, horizon $T$, burst run-length $L$, and dual step $\eta$.
- **Predictions:** $\Delta Q(b_{\text{frac}})$ is unimodal (inverted-U), vanishing at $b_{\text{frac}} \le 0.05$ (fallback saturation) and $b_{\text{frac}} \ge b_{\text{sat}}$ ($\lambda^* = 0$), peaking in $[0.10, 0.30]$. Across $(T, L, \eta)$, calibration sits in 4 zones: cold-start/tail ($T \le 250\text{–}400$), active window ($T \in [500,3000], L \ll 1/\eta$), dual-tracking redundancy ($L \gtrsim 1/\eta$, where $L^*(\eta)$ scales inversely with $\eta$), and long-horizon RLS SPD instability ($T \ge 3{,}500\text{–}6{,}000$).
- **Competing Explanations:** Linear scaling assumes tighter budgets monotonically amplify calibration benefits and `BiCaR-Hier` helps at short $T$.
- **Falsification Criteria:** Falsified if $\Delta Q(b_{\text{frac}})$ rises monotonically to $b_{\text{frac}} = 0.70$, if `BiCaR-Hier` wins at $T \in \{100, 250\}$ across $\ge 70\%$ domains, or if $L^*(\eta)$ fails to satisfy $L^*(0.08) < L^*(0.02) < L^*(0.005)$.
- **Status:** `PARTIALLY VERIFIED (MBPP L=50, Diag 6)` / `NOT YET EXECUTED (b_frac x T x eta grid)`.

### `H22` — Dual Step-Size Damping Equivalence & Short-Stream Slew Trade-Off (`A051:N07`, `CE-02`, `HSO-06`)
- **Assumptions:** `horizon_sqrt` ($0.08/\sqrt{T}$), `anytime_decay` ($0.12/\sqrt{t+50}$), `pd_damped` ($0.005$), and `pd_fixed` ($0.002$) across $T \in \{300, 600, 1000, 3000\}$.
- **Predictions:** `horizon_sqrt` captures `+0.36` to `+0.46 pp` over $\eta=0.02$ via $O(\eta)$ variance damping alone, is TOST-equivalent to constant `pd_fixed(0.002)` (`-0.0188 pp`, `p_TOST = 2.41e-14`), and incurs slew-rate lag on short steep-cut/tight streams (`WinoGrande T=600`: `-0.099` to `-0.253 pp`).
- **Competing Explanations:** `v4` attributed `horizon_sqrt` gains to horizon-optimal OCO scheduling theory (`CE-02(A)`).
- **Falsification Criteria:** Falsified on `X4` if `horizon_sqrt` outperforms dev-tuned constant $\eta$ by $> +0.30\text{ pp}$ (`p_TOST` rejected) or avoids slew penalty on short tight-cut streams.
- **Status:** `VERIFIED (Retrospective seed=202, c5)` / `NOT YET EXECUTED (X4)`.

---

## Cluster IV — Tail Safety, Practical Economics, Probing & Occam's Razor (`H23`–`H29`)

### `H23` — `RepairedGuard_TrainP99` Tail Compression vs. Tight-Budget Collapse Threshold (`A058:H-N11a/H-N11b`)
- **Assumptions:** `RepairedGuard_TrainP99` gating each arm by $\max(\hat{c}_{t,m}^{\mathrm{eff}}, \widehat{Q}_{0.99}^{\mathrm{train}}(c_m))$ with empty-mask fallback to cheapest arm $m_0$ (`router_repaired.py`).
- **Predictions:** On heavy-tailed frontier pools (`AutoBench`), `TrainP99` cuts `max B/b` (`1.532x -> 1.033x` Ridge, `1.686x -> 1.132x` HGB) and cuts `pct_gt_105` (`8.04% -> 6.30%` post-`X1`). However, when $b < \min_m \widehat{Q}_{0.99}^{\text{train}}(c_m)/1.15$ (e.g., `SPROUT bf=0.06`, `$391/M < $510/1.15 = $443/M`), `TrainP99` collapses toward 100% $m_0$ fallback once buffer slack vanishes.
- **Competing Explanations:** Blanket `TrainP99` safety claims assume no tight-budget degradation (`-0.02 pp` seen only at slack `bf=0.20`).
- **Falsification Criteria:** Falsified if `TrainP99` maintains $< 5\%$ fallback rate on `SPROUT bf=0.06` without breaching budget, or eliminates `> 1.05x` breaches on unseen heavy-tail `X5` streams.
- **Status:** `PARTIALLY VERIFIED (Diag 5, X1)` / `NOT YET EXECUTED (Tight bf=0.06 guard test)`.

### `H24` — Proposition 5 Ex-Ante Hard-Cap Impossibility (`A051:N13`, `A058:H-N11b`, `CE-08`, `HSO-10`)
- **Assumptions:** Stochastic post-call completion tokens without provider-side `max_tokens` caps and without zero-cost abstention ($\bot$, $c_{t,\bot} = 0$).
- **Predictions:** Even post-`X1` guard repair (`RepairedGuard_TrainP99`), single-trajectory overruns persist up to `max_br = 2.7779x` (`R2-Bench/MMLUPro/5x/T=300/bf=0.05`) and exact mathematical counterexamples (`C7A: 109.5%`, `C7B: 150%` even with abstention unless deterministic worst-case call cap $\bar{c}_{t,m} \ge c_{t,m}$ a.s. holds).
- **Competing Explanations:** `v4` claimed `TrainP99` enforces hard budget compliance (`C07`).
- **Falsification Criteria:** Falsified if any causal empirical-quantile guard without provider `max_tokens` guarantees `max_br <= 1.00` across heavy-tailed `X5` reasoning streams.
- **Status:** `VERIFIED (C7A-B, X1 max_br=2.7779x)` / `NOT YET EXECUTED (X5 tight streams)`.

### `H25` — `$0–250/M` List-Price Dollar Savings Envelope & Sub-`$0.03/M` Calibrator Compute Overhead (`A058:N12a/N12b/N12c`)
- **Assumptions:** SHA-256-verified tariff sheets (`FusionBench` `$34–104/M`, `RouterBench bf=0.06` `$237/M`); Apple M1 single-thread latencies (`0.045–0.102 ms/q` calibrators, `1.68–1.73 ms/q` E2E Ridge) valued at `$0.05/vCPU-hr`.
- **Predictions:** Inside `$0–250/M` deployments, matched-quality Pareto savings range from `$0/M` (`FB_5x bf=0.06`, `FB HGB` null, `AutoBench`) to `~$5.85–8.00/M` (`12.5–14.0%` on `FB_MBPP_mixed`) and up to `~$34–47/M` exploratorily on `FB_5x_dsr1`, algebraically capped below `$115/M` (except scaled tail avoidance), while E2E Ridge routing compute costs `< $0.03/M` (`<0.1%` of budget).
- **Competing Explanations:** Headline `$261–648/M` savings (`RB_MBPP`) belong strictly to `$684–1,646/M` commercial pools outside `$0–250/M`.
- **Falsification Criteria:** Falsified on `X5` if `xRouteBench-Generic` / `Untouched20` open-weight `$34–250/M` streams violate the `[0, 115]/M` envelope or show compute overhead $>1\%$ of budget.
- **Status:** `PARTIALLY VERIFIED (FB Pareto & M1 latency)` / `NOT YET EXECUTED (X5 dollar envelope)`.

### `H26` — Short-Horizon Probe Break-Even Impossibility (`Probe20` + $n/(n+k)$ Shrinkage) (`A051:N12`, `HSO-09`)
- **Assumptions:** Explicit Few-Shot Labelled Domain Adaptation ($n=20$ target prompts $\times M$ models, realistic annotation cost $c_{\text{ann}} \ge \$0.01$/label) atop strong train-only `ExtraTrees`.
- **Predictions:** Balanced probing avoids `selected_arm_only` cold death (`+0.941 pp` matched gross), yet adds negligible gross LODO gain atop `ExtraTrees` (`+0.1175 pp`), hurts ID (`-0.86` to `-1.43 pp`), and fails to break even within $T \le 1000$ (`0/40` cells; `27/40 = 67.5%` $T^* = \infty$).
- **Competing Explanations:** `SaveRouter` (`2609.37402`) amortizes upfront offline training labels over long serving runs, not test-time target probes atop `ExtraTrees`.
- **Falsification Criteria:** Falsified if `Probe20` breaks even ($T^* \le 1000$) on $>25\%$ of unexposed `X4` folds at $c_{\text{ann}} = \$0.01$/label atop `ExtraTrees`.
- **Status:** `VERIFIED (Retrospective seed=202)` / `NOT YET EXECUTED (X4 fresh check)`.

### `H27` — Active Price-Cut Probe Break-Even Horizon Bound (`A058:N14`, `A057:H-N08.2`)
- **Assumptions:** Uniform exploration fraction $\epsilon$ across $K_{\text{arm}}$ dormant arms with detection visits $n_{\text{rec}}$ (`13.51` for `EWMA-PM`), dual slope $\lambda^*$, excess probe spend $\Delta c_{\text{probe}}$, and recoverable cut gain $\Delta Q_{\text{rec}}$.
- **Predictions:** Net probe yield $\Delta Q_{\text{net}}(\epsilon) > 0$ requires $T_{\text{post}} > \frac{4 n_{\text{rec}} K_{\text{arm}} D_{\text{probe}}}{p_{\text{cut}} \Delta Q_{\text{rec}}}$. Naive uniform $\epsilon$-probing (`n_rec=14, K=3, D_probe=0.41`) requires $T_{\text{post}} > 5{,}179$ and **cannot break even** on `S2A` ($T_{\text{post}} = 1{,}000$); break-even at $\epsilon^* \approx 0.4\%\text{–}1.2\%$ requires either fast $n_{\text{rec}}=1\text{–}3$ cheap-prompt targeting ($T_{\min} \approx 75\text{–}200$) or Tier-2 $\mathcal{I}_2^{\text{tariff}}$ webhooks (zero probe tax).
- **Competing Explanations:** Assumes fixed small $\epsilon$-greedy (`0.5%`) works universally without cheap-prompt targeting or fast step detection.
- **Falsification Criteria:** Falsified on `X5` if naive uniform $\epsilon$-probing with `EWMA-PM` ($n_{\text{rec}}=14$) achieves positive net $\Delta Q$ on `S2A` ($T_{\text{post}}=1000$) across `5x`+cut portfolios while maintaining budget parity.
- **Status:** `NOT YET EXECUTED (Analytical bound; untested closed-loop)`.

### `H28` — Passive Receipt Blindness to Length-Preserving Drift & Greedy Cold Death (`A051:N14`, `A059`)
- **Assumptions:** Silent API quality/quantization degradation that preserves completion token-length distributions; zero online quality probes (`C1`) vs. alert-triggered sparse `{0,1}` greedy quality updates (`B3`).
- **Predictions:** Zero-probe passive receipt monitoring achieves near-chance drift detection (`AUC ~ 0.57–0.65`), and coupling alerts with greedy sparse updates (`B3`) induces non-ignorable arm censoring ("cold death") worse than frozen 0%-label routing (`-0.9188 pp, p_Holm=8.49e-7`).
- **Competing Explanations:** Passive billing shifts were hypothesized to proxy silent model swaps; greedy post-alert labeling was expected to adapt faster.
- **Falsification Criteria:** Falsified if passive receipt detectors exceed `AUC > 0.75` on length-preserving quantization swaps, or if greedy sparse updates beat frozen `ExtraTrees` without shadow-audit $\rho$ sampling (`DR-Sparse`).
- **Status:** `VERIFIED (Retrospective v3 EV5)` / `NOT YET EXECUTED (DR-Sparse on X4)`.

### `H29` — Occam's Razor Rejection of Over-Engineered Switching & Coupled Layers (`A054:N13`)
- **Assumptions:** Minimal stack (`q_hat - lam * c_tilde` + tuned fixed `eta` + optional `EWMA-PM` 2 scalars/arm) vs. `OSPR`, `UCH`, `Meta-Switcher`, `EMA`/`Pathwise` Pacers, `SignRun-EWMA`, `Expl-Decoupled`, `StaleArmExplorer`, `Agg-FS`.
- **Predictions:** None of the added switching, abstaining, pruning, or sign-run layers achieves both positive Holm-significant matched-spend gain on `X4`/`X5` and Pareto dominance over the minimal stack; `OSPR` (`-5.28` to `-12.09 pp`), `UCH` (`-7.59` to `-13.55 pp`), `Agg-FS` (`-0.109 pp`, `9.33x` slower), and `StaleArmExplorer` (`-0.130 pp`) actively hurt.
- **Competing Explanations:** Conditional regime meta-switchers attempt to combine `BiCaR-Shared` and `EWMA-PM` online (`Expl-Decoupled` failed trade-off on `Chinese-Eval`: `+0.511 -> +0.018 pp`).
- **Falsification Criteria:** Falsified if any meta-switcher or shrinkage variant achieves cluster-Holm `p < 0.05` superiority over `max(PD-Base, EWMA-PM)` by $> +0.30\text{ pp}$ on unexposed `X4`/`X5` without violating 0% online quality-label isolation.
- **Status:** `VERIFIED (OSPR, UCH, EMA, Pathwise, SignRun, Agg-FS, StaleArm)` / `NOT YET EXECUTED (X4)`.

---

## Cluster V — Methodological Integrity, Numerical Stability & Calibration Blindness (`H30`–`H36`)

### `H30` — On-Policy Selection/Maximization Bias in Calibration MAE (`A051:N10`, `A053`)
- **Assumptions:** Evaluating cost calibration on executed trajectories (`pd_arms`) vs. common-support all-arms (`all_arms_mae`, `Diag 3`) across varying dual variance `std(lam_t)`.
- **Predictions:** On-policy `pd_arms` evaluation induces `argmax` selection bias (`Fan et al. 2022`), making `EWMA-PM` appear to cut log-cost MAE while degrading `all_arms_mae`; the discrepancy `MAE_common - MAE_on_policy` scales positively with `std(lam_t)` and arm concentration.
- **Competing Explanations:** Assumes on-policy receipt error is an unbiased proxy for counterfactual cost accuracy across arms.
- **Falsification Criteria:** Falsified on `X4` if `MAE_common - MAE_on_policy` shows zero or negative correlation with `std(lam_t)` and arm concentration across domains.
- **Status:** `VERIFIED (Retrospective Diag 3)` / `NOT YET EXECUTED (X4 dual-variance scaling)`.

### `H31` — Iso-Spend Pareto Separation From Tight-Budget Fallback Conservation (`A053`, `A055:H5/FT5`)
- **Assumptions:** Tight budgets (`bf <= 0.10`) where `PD-Base` incurs higher `hard_cap_fallback_rate` (`up to 0.027`) and `budget_ratio > 1.003` than `EWMA-PM`.
- **Predictions:** A fraction of raw $\Delta Q$ at fixed `budget_frac` reflects spend-mismatch / fallback-conservation differences rather than true frontier shifts; genuine KKT gains must survive iso-spend interpolation $\Delta Q_{\mathrm{iso}} > 0$ at matched `mean_cost`.
- **Competing Explanations:** Assumes fixed `budget_frac` target parity guarantees equal realized spend across calibrators.
- **Falsification Criteria:** Falsified if all tight-budget `Suite 5` / `X5` positive raw $\Delta Q$ cells remain identical in magnitude and sign after exact realized-spend interpolation.
- **Status:** `PARTIALLY VERIFIED (Module A & Suite 5)` / `NOT YET EXECUTED (E06 FT5)`.

### `H32` — Equal-Grid Isolated-Dev Controller Tuning & Exhaustive LOFO Stability (`A053`)
- **Assumptions:** Isolated dev split separated from test folds; equal hyperparameter search grids across `EWMA-PM`, `BiCaR-Shared`, `BiCaR-Hier-Clip`, and pacers (`eta`); exhaustive leave-one-domain/fold-out jackknife instead of greedy drop-top-1/2.
- **Predictions:** Placing `EWMA-PM`, `BiCaR-Shared`, and pacers on an equal isolated dev grid eliminates legacy tuning asymmetries (`PD-Base eta=0.02` vs `EMA-Pacer 0.05`; `Suite B3` 27-point `Hier`-only grid) and confirms whether `FB Ridge` wins survive full LOFO jackknife without `seed=202` leakage.
- **Competing Explanations:** Legacy tuning asymmetries (`B3`, `amendment A3`) may have artificially favored or penalized specific baselines.
- **Falsification Criteria:** Falsified if equal-grid dev tuning reverses `H01`/`H08` conclusions or if exhaustive LOFO reveals single-fold instability (`>50%` sign flip) in primary `X4` conclusions.
- **Status:** `NOT YET EXECUTED (X4 protocol upgrade)`.

### `H33` — Feasibility-Repaired `OfflineLP` & Quarantined `E_Q_Proxy` Oracle Ladder (`A051:N15`, `CE-05`, `HSO-11`)
- **Assumptions:** `X1`-repaired `OfflineLP` (`lp_oracle_repaired.py`: `444/460` feasible rows with `0` violations `> 1.000001`, `16` explicitly flagged infeasible) and quarantined `[ORACLE: Target-Domain Pooled]` `E_Q_Proxy`.
- **Predictions:** Using `X1` `OfflineLP` cleanly separates LP-infeasible micro-budget cells from true controller headroom without `168/460` budget breaches (up to `11.51x`), and prevents `68.5%` leaked `E_Q_Proxy` from distorting deployable `Q` ceilings.
- **Competing Explanations:** Legacy `v3/v4` treated `OfflineLP` and `E_Q_Proxy` as valid deployable/outcome-vs-signal ceilings (`C05`, `F-P0-05`).
- **Falsification Criteria:** Falsified if repaired `OfflineLP` produces any feasible row with `budget_ratio > 1.000001` or mislabels feasible traces on `X4`/`X5`.
- **Status:** `VERIFIED (X1 summary)` / `NOT YET EXECUTED (X4/X5 execution)`.

### `H34` — Long-Horizon Unregularized RLS Float64 SPD Collapse ($T \ge 3{,}500\text{–}6{,}000$) (`A052:H-N10b Zone IV`, `HSO-11`, `A059`)
- **Assumptions:** Long-horizon streams ($T = 5{,}000\text{–}6{,}000$) with dormant sparse covariates (e.g., `non_ascii_ratio`) followed by OOD bursts; unregularized/Joseph-unregularized RLS vs. Bounded-Gram ($\mu > 0$) / Cholesky-reg RLS.
- **Predictions:** Unregularized RLS violates float64 SPD (`min_eig = -1.076e5` / `-354.4`, `1,304` overflows) and drops `-2.45` to `-13.78 pp`, whereas Bounded-Gram ($\mu > 0$) preserves stationary stability indefinitely.
- **Competing Explanations:** Classical exact-arithmetic equivalence claims `Joseph`-form RLS guarantees SPD in finite precision.
- **Falsification Criteria:** Falsified if `Joseph-Unreg-RLS` maintains $\lambda_{\min} > 0$ and within `0.1 pp` accuracy of `Bounded-Gram` across $T=6{,}000$ dormant-feature OOD bursts under single-thread BLAS.
- **Status:** `VERIFIED (Diag 6, Prop 4, Cor 4.1)`.

### `H35` — Five-Driver Calibration-Blindness Mechanism & `11.5x` Linear Latency Arbitrage (`A059:N14–N16`)
- **Assumptions:** Fresh `P1` shift evaluations find `EWMA-PM - PD-Base < +0.25 pp` (extending observed `S1`, `FB HGB`, `Unseen5`, `AutoBench`, `S2A` patterns).
- **Predictions:** Five verified drivers—(A) uniform/burst $\lambda_t$ absorption, (B) `%E > 55%` CoT noise ceiling, (C) `EWMA` `%Q` blindness + Second-Best reversals, (D) passive $D_{\text{KL}}=0$ cut blindness, and (E) margin-orthogonal polytope invariance—jointly explain `< +0.25 pp` accuracy ceilings, while linear `Ridge + EWMA-PM / BiCaR-Shared` delivers `11.5x–11.8x` lower CPU latency than `HistGBR` (`1.68` vs `19.84 ms/q`) with universal all-arm `LogMAE` reduction.
- **Competing Explanations:** A `< +0.25 pp` `P1` result invalidates the entire thesis rather than confirming structural calibration blindness.
- **Falsification Criteria:** Falsified if fresh `P1` achieves `EWMA-PM - PD-Base >= +0.50 pp` uniformly across both linear and nonlinear predictors with `f_sw^dir` concentrated away from margins, OR if `HistGBR` runs within `2x` latency of `Ridge` while beating `Ridge` on quality across `X4`.
- **Status:** `PARTIALLY VERIFIED (Drivers A–D + latency verified; Driver E margin-flip pending E06)`.

### `H36` — Pre-Registered Zero-Overlap Confirmatory Generalization (`X4`/`X5`) (`A051:N16`, `fresh_exposure_audit.json`)
- **Assumptions:** Two freshly acquired, strictly audited zero-overlap benchmark families (`xRouteBench-Generic`: `4,323` post-filter rows, `18` models, `9` domains, `27.99x` cost span; `LLMRouterBench-Untouched20`: `5,725` post-filter rows, `11` models, `6` domains, `33.81x` cost span; `0` hash/`stem100`/`shingle10` overlap), `id_train`-only shock-arm selection (`F-P0-03` fix), monotone-safe `Static-Lambda` (`F-P0-06` fix), and cluster-level TOST/Holm inference.
- **Predictions:** Pre-registered `X4`/`X5` confirms out-of-sample whether `H01` (`EWMA-PM` TOST null on stationary/domain shift), `H04` (`EWMA-PM` recovery on active-arm tariff hikes), `H06` (`I2^tariff` eliminating `U50` cut blindness), `H08` (causal lever ranking), and `H15`–`H17` (`E06` zero-switch polytope mechanism) generalize free of `seed=202` reuse and `150 -> 20` pseudoreplication.
- **Competing Explanations:** Prior findings (`v1–v4`) may be specific to exposed `SPROUT`/`RouterBench`/`FusionBench` splits (`C04`).
- **Falsification Criteria:** Any primary (`C01`) claim contradicted at cluster Holm `p < 0.05` on `X4`/`X5` automatically triggers fallback transition to `C02` (Null & Negative-Result Compendium + Evaluation Protocol).
- **Status:** `VERIFIED (Fresh acquisition & zero-overlap audit)` / `NOT YET EXECUTED (X4/X5 runs)`.
