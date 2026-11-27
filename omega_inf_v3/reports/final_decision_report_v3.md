# Final Decision Report (`omega_inf_v3`)

**Author:** Subagent W3-2 — Hostile Peer Reviewer & Supreme Decision Auditor (Mapped Division G Roles 39b, 40)  
**Workspace Root:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Status:** **AWAITING MANDATORY HUMAN APPROVAL GATE** — No thesis chapter, paper, synopsis, study guide, or viva document has been modified.

---

## A. Actual scientific discoveries

### 1. What the Experiments Cleanly Established
1. **`D1` Oracle Bottleneck Hierarchy (Quality > Controller > Cost):**
   Across `376` dev streams (`36` Pareto curves, `5` benchmarks), decomposing routing headroom at matched realized spend (`mean_cost` $/query) proves:
   - Predictable conditional quality error (`PredC + E_Q_Proxy - PD-Base`) is **`+2.05 pp` overall** (up to `+8.08 pp` on `FusionBench LODO/Combined` and `+4.03 pp` on `RouterBench LODO/Combined`), whereas **`+15.40 pp` (`88.3%`)** of the `+17.45 pp` clairvoyant outcome-oracle gap (`TrueQ_Outcome`) is irreducible per-query outcome noise.
   - Cost-oracle error (`[ORACLE: TrueC-PD] - PD-Base`) is **`+0.76 pp` overall** (`2.7x` smaller than predictable quality error), and `TrueC-PD` is **not** a universal upper bound (failing on `13/36` dev curves and `Frontier A2` `aime`/`arc-agi`/`hle` due to `lambda_t` oscillation, per-query cost-noise injection on close calls, and Lipsey–Lancaster non-monotonicity).
2. **`D4` + `F1`–`F3` Budget-Controller Gain Over-Oscillation (Hidden #2 Bottleneck):**
   The legacy `pd_base` step size (`eta = 0.02`) caused `~3.3x–4.0x` excessive shadow-price oscillation (`std(lam)`: `2,024.2 -> 525.0` on `EV1`; `242.1 -> 62.3` on `A1`; `118.7 -> 35.8` on `D4`) and chronic budget under-utilization (`0.9353` vs `0.9680` on `EV1`). Damping the gain to `pd_damped(eta = 0.005)` delivers larger matched-spend Pareto gains—and real dollar savings (`A3`)—than all online cost-calibrator upgrades:
   - **`F1` Sealed Fresh (`V3-EV1`, `R2-Bench-RouterArena` + `xRouteBench-MemoryTS`, `n=30` curves):** `EWMA-PM|pd_damped` beats `EWMA-PM|pd_base` on **`27/30`** curves by **`+0.2391 pp`** (`p_holm_global = 9.31e-5`) and saves **`10.13%`** cost at matched quality (`+$0.0788/1k`; `SignRun-EWMA|pd_damped`: `+0.2448 pp`, `10.13%`, `p_holm_global = 1.02e-4`), even beating `[ORACLE: TrueC-PD]` (`+0.1418 pp`, `5.06%`).
   - **`F2` Verified Historical Tariffs (`A1`, `n=24` curves across `10` verified provider price changes/diurnal cycles):** `EWMA-PM|pd_damped` wins **`22/24`** curves (`+0.4118 pp`, **`11.52%` / `+$0.375/1k`** saved, `p_holm_global = 8.94e-6`), and `SignRun-EWMA|pd_damped` wins **`22/24`** (`+0.4164 pp`, **`12.15%` / `+$0.423/1k`** saved, `p_holm_global = 8.94e-6`).
   - **`F3` Unpooled LODO (`A2` 5-Domain Frontier + Non-Dev `{202,303}` `SPROUT`/`RouterBench`, `n=34` curves):** `EWMA-PM|pd_damped` wins **`34/34`** curves (`+0.8377 pp`, **`18.87%` / `+$0.511/1k`** saved, `p_holm_global = 5.84e-6`).
3. **`BiCaR-Shared` Niche Leadership & `TrainP99` Tail Boundary (Proposition 5):**
   - `BiCaR-Shared|pd_damped` retains clear leadership on linear-backbone `RouterBench-0shot MBPP` LODO (`+1.8109 pp` over `EWMA-PM|pd_damped`, `+3.0073 pp` over `EWMA-PM|pd_base`) and `Frontier A2 simpleqa` (`+1.5028 pp`), though across all 17 `ridge_dense` LODO curves it is mixed (`+0.4161 pp`, `9/17`, `p_holm_global = 1.0`).
   - `TrainP99-Global` cuts `AutoBench Sealed25` `max_br` from `1.1559x` (`EWMA-PM|pd_base+NoGuard`) down to `1.0094x` (`EWMA-PM|pd_damped+TrainP99`) and **`1.0004x`** (`SignRun-EWMA|pd_damped+TrainP99`, `0.00% > 1.02`), and lowers `F4` `budget_ratio` (`p_holm_global = 0.0134`), **yet tight heavy-tailed `Frontier_Tight` (`1.687–2.054x`) and `R2Bench_Tight` (`1.390–1.639x`) confirm Proposition 5**: no causal ex-ante guard guarantees a hard cap under heavy post-call token spikes, and `pd_damped` trades `+0.0136` higher `max_br` vs `pd_base+TrainP99` (`p_holm_global = 0.0446`).

### 2. What Was Cleanly Contradicted / Falsified
1. **Label-free length-residual quality calibration (`B1`):** Raw negative `out_tok`-quality correlations are `35–51%` cap/truncation artifacts plus shared prompt difficulty (`Spec 4` flips signs on `SPROUT` and `AutoBench`). Stationary streams have `|ACF_1| <= 0.014` and `prosp_auc_err = 0.487–0.522` (temporal null). `B1-LengthResid-TwoSided` failed in dev (`-0.091 pp` stationary/LODO) and was non-significant on sealed `V3-EV5` (`+0.1304 pp`, `p = 0.6753`, `p_holm_global = 1.0`).
2. **Naive & alert-triggered sparse delayed quality feedback (`B3` / `F5`):** Unconditional `SparseDelayedQCal` (`1%–10%`) collapsed monotonically on stationary/LODO dev streams (`-0.84` to `-1.73 pp`) via binary bandit censoring ("cold death"). On blind `V3-EV5` (`F5`, `n=78`), `AlertTriggered-SparseQ(<=1%, d=0)` **significantly lost** to `EWMA-PM|pd_damped` (`-0.9188 pp`, `11/78` wins, `p_holm_global = 8.49e-7`) and to uniform `1%` (`-1.0068 pp`, `13/78` wins, `p_holm_global = 3.46e-8`).
3. **Routing-aware cost transforms (`D3` / `B2`) & `SignRun-EWMA` edge post-damping:** `UnifMult` is algebraically identical (`0.000e+00`) to `(lambda_0, eta, lam_max)` scaling; `ExpStep`, `CloseCall`, `VarInflate`, and `Press` all failed; `Convex(0.15)` failed Rule D on `pd_damped` (`+0.0229 pp`, `p = 0.1436`). `SignRun-EWMA|pd_damped` was NS vs `EWMA-PM|pd_damped` across `F1`, `F2`, `F3` (`p = 0.106–0.877`).
4. **Alternative controllers & per-model guards:** `v3` `mirror_exp` (with `clip[-5,5]`) collapsed (`-1.62 pp`, `29.8%` fallbacks); `static_lam`, `pathwise`, `horizon_pd`, and `warmup_*` failed in `D4`; `TrainP99-PerModel` failed Rule D vs `TrainP99-Global`; prior `v2` Lagrangian close-call share (`42–65%` / `62–100%`) was shown not to hold on `Q_hat` (`14.3–34.6%`) or `MaxQ` (`~0.9–1.0x`).

### 3. What Remains Uncertain
- Whether **joint online quality calibration** (e.g., contextual/ridge exploration or conservative Bayesian UCB with non-censoring updates) can capture part of `D1`'s `+2.05 pp` predictable quality headroom (`+8.08 pp` OOD) without triggering binary bandit cold death or violating the 0%-label firewall.
- Why `pd_damped` (`eta=0.005`) underperformed `pd_base` (`eta=0.02`) on held-out `WinoGrande` (`-0.25 pp`, `T=600`) and how to automatically adapt `eta` on short, homogeneous streams with steep price cuts.

---

## B. Strongest candidate

### Candidate: **`Two-Regime + Damped Pacing + TrainP99`** (0%-Label Upgrade)
Specifically: **`pd_damped(eta = 0.005)`** + **`EWMA-PM`** (or **`SignRun-EWMA(k=4)`** for heavy-tail robustness, paired with **`BiCaR-Shared`** for linear-backbone domain shifts) + **`TrainP99-Global`** tail guard.

- **What it does:** Keeps the exact 0%-label receipt-only architecture (`Q_hat - lambda_t * c_eff`), pairs fast per-model log-cost calibration (`EWMA-PM`, `gamma_pm=0.95`, or nonparametric sign-run persistence `SignRun-EWMA`, `k_run=4`) or shared contextual calibration (`BiCaR-Shared`, `gamma_sh=0.992, reg_sh=30`) with a 4x damped dual shadow-price step (`eta = 0.005` instead of `0.02`) and offline `TrainP99-Global` reserve safety.
- **Why it works:** `eta=0.02` caused `3.3x–4.0x` excess `lambda_t` variance (`std(lam)`), mispricing mid-cost queries and leaving `~3–6%` of budget unspent (`0.935–0.948`). Damping to `eta=0.005` stabilizes `lambda_t` near the stream's true KKT shadow price while preserving online adaptation under price shocks (`A1`) and domain shifts (`A2`).
- **Algorithmic Primitive Novelty (Honest Disclosure):** **Zero (`0%`) algorithmic primitive novelty.** Every piece (`eta=0.005` step size, `EWMA`, `SignRun` SPC chart, bounded `Ridge`/RLS, empirical `TrainP99` quantile) is standard or a 1-scalar hyperparameter discovery.
- **Scientific Meaningfulness:** **Yes—economically and empirically meaningful.** Across sealed `R2-Bench` + `xRouteBench`, `A1` historical tariffs, and unpooled `A2`/non-dev LODO, it saves **`10.1%–18.9%` of LLM API spend at matched quality** (`$0.08–$0.51` per `1k` queries) and lifts matched-spend Pareto quality by **`+0.24 to +0.84 pp`** (`p_holm_global <= 9.31e-5`) at `< 0.07 ms/q` CPU latency.
- **Survival on Independent Validation:** Survived `F1`, `F2`, and `F3` with `11/11` SHA-256 lock verification (`83/88` combined wins across `F1`+`F2`+`F3` vs `EWMA-PM|pd_base`), with two honestly disclosed limits: tight-tail `max_br` penalty (`+0.0136`, `p_holm_global=0.0446` in `F4`) and held-out `WinoGrande` (`-0.25 pp`).
- **Ease of M.Tech Viva Comprehension:** **Very High.** Any examiner immediately understands reducing a primal-dual learning rate `eta` to stop shadow-price oscillation, verifying it via Pareto & matched-quality dollar curves, and bounding tail risk with `TrainP99`.

---

## C. Complete comparison

| Method / Component | Track / Role | `F1` Sealed Fresh (`EV1`, `n=30`) | `F2` Hist. Tariffs (`A1`, `n=24`) | `F3` Unpooled LODO (`n=34`) | `A3` `$` Saved (`EV1`/`A1`/`F3`) | `EV4` Tail `max_br` (`AB Sealed25` / `Fr Tight` / `R2 Tight`) | `F5` `C1` Swaps (`EV5`, `n=78`) | Latency (`ms/q`) & RAM | Global Holm (`p_holm_global`) & Limitations | Viva / Math Difficulty |
|---|---|---|---|---|---|---|---|---|---|---|
| **`PD-Base\|pd_base`** *(Orig. baseline)* | 0% label, no cal | `+0.022 pp` vs EWMA\|base | `-0.135 pp` vs EWMA\|base | `-0.742 pp` *(RB+SP)* | `+0.5%` / `-2.7%` / — | — | — | `0.0430 ms` / `336.9 KB` | Slow shock recovery; `std(lam)=2053` on `EV1` | Very Easy |
| **`EWMA-PM\|pd_base`** *(Orig. price)* | 0% label, `eta=0.02` | `0.000 pp` *(ref)* | `0.000 pp` *(ref)* | `0.000 pp` *(ref)* | `0.0%` *(ref)* | `1.156x` / `1.686x` / `1.480x` *(NoGuard)* | — | `0.0527 ms` / `337.5 KB` | `3.9x` excess `lambda` oscillation; `0.935` under-spend | Easy |
| **`BiCaR-Shared\|pd_base`** *(Orig. LODO)* | 0% label, `eta=0.02` | `+0.014 pp` | `-0.023 pp` | `+1.391 pp` *(RB Ridge)* | `+0.6%` / `+0.1%` / — | — | — | — | Linear `RB:MBPP` only; oscillates under `eta=0.02` | Moderate |
| **`EWMA-PM\|pd_damped`** *(v3 Winner)* | **0% label, `eta=0.005`** | **`+0.239 pp`** (`27/30`) | **`+0.412 pp`** (`22/24`) | **`+0.838 pp`** (`34/34`) | **`+10.1%` / `+11.5%` / `+18.9%`** | `1.023x` / `1.687x` / `1.639x` *(NoGuard)* | `66.99%` *(ref)* | **`0.0521 ms`** / `337.5 KB` | **PASS `F1/F2/F3` (`<=9.3e-5`)**; loses `WinoGrande` (`-0.25 pp`) | Very Easy |
| **`SignRun-EWMA\|pd_damped`** *(v3 Robust)* | 0% label, `k=4, eta=0.005` | **`+0.245 pp`** (`27/30`) | **`+0.416 pp`** (`22/24`) | `+0.872 pp` *(NS vs EWMA\|damp)* | **`+10.1%` / `+12.1%`** / NS vs damp | `1.018x` / `2.054x` / `1.390x` *(NoGuard)* | `66.96%` | `0.0529 ms` / `337.9 KB` | **PASS vs `base` (`<=1.0e-4`)**; **NS vs `EWMA\|damped` (`p=1.0`)** | Easy–Mod |
| **`BiCaR-Shared\|pd_damped`** *(v3 LODO)* | 0% label, `eta=0.005` | `+0.233 pp` (`27/30` vs base) | `+0.402 pp` | `+0.416 pp` vs EWMA\|damp (`Ridge`) | `+10.6%` / `+11.8%` / `+9.3%` | — | — | `0.0691 ms` / `343.2 KB` | **`+1.811 pp` on `RB:MBPP Ridge`**, NS pooled (`p=1.0`) | Moderate |
| **`+ TrainP99-Global`** *(v3 Guard)* | Tail guard (`id_train`) | — | — | — | — | **`1.0004–1.0094x`** (`AB25`), `1.687x` (`Fr`), `1.390–1.639x` (`R2`) | — | **`0.0503 ms`** / `337.7 KB` | **PASS `F4` vs NoGuard (`0.0134`)**; `pd_damped` `+0.0136` `max_br` (`0.0446`) | Easy |
| **`B1-LengthResid-TwoSided`** *(Rejected)* | 0% label quality | — | — | — | `-16.9%` *(dev)* | — | `+0.130 pp` (`40/78`) | — | **FAIL (`p_holm_global=1.0`)**; confounded by difficulty/caps | Moderate |
| **`B3-AlertTriggered-SparseQ`** *(Rejected)* | `<=1%` sparse label | — | — | — | `-23.5%` *(dev)* | — | **`-0.919 pp`** (`11/78`) | `0.0658 ms` / `341.0 KB` | **CATASTROPHIC LOSS (`p_holm=8.5e-7`)**; binary cold death | Mod–High |
| **`B3-SparseQ-1%`** *(Rejected)* | `1%` sparse label | — | — | — | `-27.7%` *(dev)* | — | `+0.088 pp` vs EWMA (`67.08%`) | — | Collapses `-0.84 to -1.73 pp` on stationary/LODO dev | Moderate |
| **`B2-Convex(0.15)`** *(Rejected)* | 0% label cost shape | — | — | — | — | — | — | — | Eliminated in dev: `+0.023 pp` (`p=0.144` NS) atop `pd_damped` | Moderate |
| **`mirror_exp` (`v3` clipped)** *(Rejected)* | 0% label controller | — | — | — | `-73.0%` *(dev)* | — | — | — | Eliminated in dev: `-1.62 pp`, `29.8%` forced fallbacks | Moderate |

---

## D. Final research options (A–G)

1. **`OPTION A` — Length-aware label-free quality calibration (`B1`):** **NOT RECOMMENDED.** Rigorously falsified by `D2` (`35–51%` cap confounding, `Spec 4` difficulty sign flips, stationary `AUC 0.49–0.52`) and `EV5` (`p=0.675` NS). Keeping it as a primary method would fail peer review; keep only as a **documented negative result**.
2. **`OPTION B` — Routing-aware cost calibration (`B2`/`D3`):** **NOT RECOMMENDED.** `UnifMult` is algebraically equivalent (`0.000e+00`) to `(lambda_0, eta, lam_max)` scaling; `ExpStep`/`CloseCall`/`VarInflate` hurt routing; `Convex(0.15)` vanishes (`+0.023 pp`, NS) once `pd_damped` is used. Keep only as a **documented negative result**.
3. **`OPTION C` — Improved budget pacing (`pd_damped(eta=0.005)`):** **STRONGLY RECOMMENDED (Deployable Winner).** Empirically strongest finding across `F1`, `F2`, and `F3` (`+0.24 to +0.84 pp`, `10.1%–18.9%` dollar savings), though must be presented honestly as a **controller gain stabilization discovery**, never as algorithmic novelty.
4. **`OPTION D` — Sparse delayed quality feedback (`B3` / `C1`):** **NOT RECOMMENDED in its current EWMA / alert-triggered form.** `AlertTriggered-SparseQ` failed catastrophically on blind `V3-EV5` (`-0.919 pp`, `p_holm_global = 8.49e-7`) due to binary bandit cold death. Safe only as a **future-work problem** (requiring contextual exploration / non-censoring estimators) and a **negative result**.
5. **`OPTION E` — Strong diagnostic & negative-results research (`D1`+`D2`+`D3`+`A1`+`A7`):** **ESSENTIAL SCIENTIFIC BACKBONE.** Supplies the genuine scientific depth of the thesis: bottleneck decomposition (`D1`), causal confounding proof (`D2`), verified real-world API pricing benchmark (`A1`), algebraic proof (`D3`), and consolidated `A7` negative compendium.
6. **`OPTION F` — Concrete Combined Method (`Combo`):** **TOP RECOMMENDATION (Strongest M.Tech Thesis + Paper Upgrade):** Combine **Option C (`pd_damped(eta=0.005)` controller stabilization)** + **Option E (`D1` bottleneck decomposition + `D2` length/difficulty confounding proof + `A1` verified historical tariffs + `A7` negative-results compendium)** anchored atop the preserved Original BiCaR 0%-label architecture (**`EWMA-PM` / `SignRun-EWMA` + `BiCaR-Shared` + `TrainP99-Global`**), with **`B1`/`B2`/`B3`/`F5` framed cleanly as rigorous falsifications**.
7. **`OPTION G` — Retain Original BiCaR Research as Baseline Fallback:** Viable fallback if the user prefers **zero changes** to the existing `v2` thesis narrative (`SignRun-EWMA` + `BiCaR-Shared` + `TrainP99`), though leaving `+0.24 to +0.84 pp` (`10–19%` cost savings), `D1`/`D2` causal explanations, `R2-Bench`/`xRouteBench`, and verified `A1` tariffs on the table.

---

## E. Independent scientific rating

*(Qualitative audit only — no fabricated numerical probabilities or publication guarantees.)*

| Dimension | Rating (Combo: Option C + E over Preserved BiCaR) | Honest Justification |
|---|---|---|
| **Originality** | **Moderate (Strong Problem & Diagnostic Originality; Low Primitive Novelty)** | Zero novel math primitives (`eta=0.005`, EWMA, SignRun, RLS, Quantile are classical); originality sits in the `0%`-label receipt-only setting, `D1` bottleneck decomposition, `D2` difficulty/cap confounding proof, and `A1` real tariff replay. |
| **Methodology** | **High** | Strict `11/11` SHA-256 pre-eval protocol lock, dev/sealed quarantine, train-only predictors/guards, `0/0` overlap checks on sealed datasets, and counterfactual `Q_true`/`C_true` firewall tests. |
| **Experimental Strength** | **High** | `54,284` dev diagnostic runs + `22,404` sealed/non-dev runs across `7` benchmarks (`R2-Bench`, `xRouteBench`, `Frontier`, `WinoGrande`, `SPROUT`, `RouterBench`, `AutoBench`), plus `A1` real tariffs and full negative-result reporting (`F5` failure kept intact). |
| **Statistical Validity** | **High** | Cluster-level paired inference, bootstrap CIs, matched-spend Pareto & `A3` matched-quality dollar savings, explicit spend-confounding checks (`EV1`), and `18`-test global Holm-Bonferroni correction (minor caveat: `WinoGrande` excluded from `F3`; missing unified `reproduce_v3.py`). |
| **Practical Relevance** | **High** | `< 0.07 ms/q` single-thread CPU overhead, `0%` quality labels required, `10.1%–18.9%` verified API spend savings at equal quality across real historical tariff hikes/cuts/diurnal schedules. |
| **Mathematical Difficulty** | **Low–Moderate** | Elementary primal-dual subgradient updates, RLS/EWMA algebra, cumulative-max Pareto envelopes, and Prop. 5 tail counterexamples—sound and clean, not deep theorem-proving. |
| **Implementation Difficulty** | **Low–Moderate** | Lightweight NumPy/scikit-learn online loop (`~300` lines in `mechanisms_v3.py` + `router_v3.py`); cleanly modular and testable (`20/20` unit tests). |
| **Ease of Viva Defence** | **Very High** | Crystal-clear narrative: why cost predictors hit a ceiling (`D1`), why length heuristics fail (`D2`), why stabilizing `eta` unlocks `10–19%` savings (`D4`+`EV1..3`), and why honest negative results (`F5`, `EV4`) strengthen rather than weaken the thesis. |
| **M.Tech Suitability** | **Strong Fit (Exceeds Standard M.Tech Rigor)** | Far exceeds typical M.Tech experimental depth, statistical discipline, and diagnostic clarity; directly defensible once `reproduce_v3.py` is added if desired. |
| **Conference-Paper Potential** | **Solid Empirical/Benchmark Track Potential (with Honest Framing)** | Best suited for an empirical/benchmark/systems track (e.g., *NeurIPS Datasets & Benchmarks* or *MLSys* / applied routing venue) emphasizing diagnostic findings, `A1` real tariffs, and honest falsifications—NOT a "novel algorithm" theory track. Acceptance is never guaranteed. |

---

## F. Approval request

**STOP — MANDATORY HUMAN APPROVAL GATE.**  
No existing M.Tech thesis chapter, paper, synopsis, study guide, or viva document has been modified. If—and **only if**—you explicitly approve **Option F (Combo: Option C `pd_damped` + Option E `D1/D2/A1/A7` Diagnostics over Preserved BiCaR)** (or specify another option A–G), the following concrete updates would be made in a subsequent approved phase:

1. **Create a unified `omega_inf_v3/experiments/reproduce_v3.py`** entrypoint to close the single-command reproducibility gap across `D1`–`D4` and `V3-EV1`–`V3-EV5`.
2. **Integrate `D1`–`D4` diagnostic chapters/sections** into the thesis: (i) `D1` bottleneck decomposition (`+2.05 pp` predictable quality vs `+0.76 pp` cost oracle vs `+0.82 pp` controller), (ii) `D2` truncation/peer-difficulty confounding & stationary temporal null, (iii) `D3` `UnifMult` equivalence proof, and (iv) `D4` controller oscillation analysis (`eta: 0.02 -> 0.005`).
3. **Update primary experimental results & tables** to report `Two-Regime + pd_damped(eta=0.005) + TrainP99` across sealed `R2-Bench` + `xRouteBench` (`F1`), `A1` verified historical tariffs (`F2`), unpooled `A2`/non-dev LODO (`F3`), `A3` dollar savings (`10.1%–18.9%`), `EV4` Proposition 5 tail trade-offs (`F4`), and clean `v3` latency (`<= 0.069 ms/q`).
4. **Add an explicit Negative Results & Falsification Section (`A7` + `F5`)** documenting `B1`, `B2`/`D3`, `v3` `mirror_exp`, `B3` cold death, `AlertTriggered-SparseQ` failure on `V3-EV5` (`-0.92 pp`), and the `WinoGrande` `T=600` caveat, plus fix `arXiv:2604.08075` citation hygiene (ensuring `arXiv:2604.09613` is never cited).
5. **Preserve the official research title** unless you explicitly request a title update.

**Please confirm which option (`Option F [Recommended Combo]`, `Option C`, `Option E`, `Option G [Keep Original BiCaR]`, or custom) you approve before any thesis or paper files are touched.**
