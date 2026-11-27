# Hostile Scientific Review & Supreme Decision Audit (`omega_inf_v3`)

**Auditor:** Subagent W3-2 — Hostile Peer Reviewer & Supreme Decision Auditor (Mapped Division G Roles 39b, 40)  
**Workspace Root:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute`  
**Audit Scope:** Full ruthless evaluation of `omega_inf_v3` Wave 1 diagnostics (`D1`–`D4`), Wave 2 dev tournaments (`dev_c1_b1_b3`, `dev_b4_b5_a4`), sealed/non-dev evaluation suites (`V3-EV1`–`V3-EV5`, `22,404` rows), pre-registered 18-test Holm multiplicity, mathematical/firewall audits, and novelty destruction across **all 13 Section 22 adversarial vectors**.  
**Strict Boundary:** Research audit report only. No thesis, paper, synopsis, study-guide, or viva document has been created or modified.

---

## Executive Hostile Verdict

If a skeptical venue reviewer or thesis examiner strips away framing and asks *"What actually survived blind out-of-sample testing in `omega_inf_v3`, and what collapsed?"*, the answer is stark:

1. **All algorithmic quality-adaptation additions (`B1` length-residual penalty, `B3` sparse delayed quality calibration, `AlertTriggered-SparseQ` on `F5`), all routing-aware cost transforms (`D3`/`B2` `Convex(0.15)`, `ExpStep`, `CloseCall`, `VarInflate`, `UnifMult`), `mirror_exp` (in its `v3` clipped form), `pathwise`/`horizon_pd`, `TrainP99-PerModel`, and `SignRun-EWMA` superiority over `EWMA-PM` (once `lambda_t` is stabilized) FAILED or proved statistically indistinguishable from zero.**
2. **What survived ruthlessly—and why it matters scientifically—is a diagnostic & stabilization insight, NOT a new algorithm:**
   - **`D1` Oracle Bottleneck Decomposition:** Predictable conditional quality error (`E_Q_Proxy`: `+2.05 pp` Pareto overall, `+8.08 pp` `FusionBench` LODO/Combined) is `2.7x` larger than cost oracle error (`TrueC-PD`: `+0.76 pp`), while `+15.40 pp` (`88.3%`) of the `+17.45 pp` outcome-oracle gap is irreducible per-query outcome noise.
   - **`D4 + F1..F3` Budget-Controller Gain Discovery (`pd_damped(eta=0.005)`):** The single-scalar step-size change `eta: 0.02 -> 0.005` on the existing `pd_base` controller cuts shadow-price oscillation `std(lam)` by `~3.3x–3.9x` (`2,024.2 -> 525.0` on `EV1`; `242.1 -> 62.3` on `A1`; `118.7 -> 35.8` on `D4`), fixes chronic `pd_base` underspending (`0.9353 -> 0.9680` on `EV1`), and delivers **`+0.239 to +0.838 pp` matched-spend Pareto gains (`10.1%–18.9%` cost saved at fixed quality)** across sealed `R2-Bench`, `xRouteBench`, verified `A1` historical tariffs, and unpooled LODO streams—surpassing every cost-only calibrator upgrade (`~0.0–0.1 pp`).
   - **Verified `D2` Confounding Proof & `A7` Negative-Results Compendium:** Raw length-quality correlations are `35–51%` truncation/cap artifacts plus shared prompt difficulty (`Spec 4` sign flips on `SPROUT` and `AutoBench`), stationary streams carry zero prospective temporal signal (`AUC 0.487–0.522`), and `Proposition 5` ex-ante tail impossibility holds empirically (`1.39x–2.05x` on tight `R2-Bench`/`Frontier`).

---

## Vector-by-Vector Ruthless Audit (All 13 Section 22 Vectors)

### 1. False Novelty & Hyperparameter Attack
> **Hostile Reviewer Question:** *"Is lowering `eta` from `0.02` to `0.005` in `pd_damped` literally just tuning one hyperparameter on the existing `pd_base` controller, with 0% algorithmic novelty?"*

**Honest Answer: YES.** `pd_damped(eta=0.005)` has **0% algorithmic novelty**. It alters zero equations in `step_controller_v3` ([mechanisms_v3.py:19-39](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L19-L39)); it is literally a single-scalar step-size change (`0.02 -> 0.005`, discovered via `D4` sweep `{0.002..0.20}`). Pitching `pd_damped` as a "novel controller architecture" would be rightly rejected as fraudulent hyperparameter inflation.

Its **legitimate scientific value** is diagnostic and mechanistic, proven jointly by `D1 + D4 + F1..F3`: across `omega_inf_v1/v2`, all 19+ online cost-calibrator variants fought over `~0.05–0.10 pp` while unknowingly sitting on a **`3.9x` over-oscillating primal-dual gain** (`eta=0.02`) that threw away `+0.24 to +0.84 pp` (`10–19%` cost at matched quality) and masked `EWMA-PM` vs `PD-Base` differences.

**Zero-Primitive-Novelty Audit Across All Other `v3` Candidates** (verified against [novelty_investigation_matrix_v3.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/novelty_investigation_matrix_v3.md)):
- **`SignRun-EWMA` (`0%` primitive novelty):** Equivalent to distribution-free EWMA sign and runs-rules SPC charts (`Graham, Chakraborti & Human, 2011`; `Yang, Lin & Cheng, 2011`). Worse, once `pd_damped` stabilizes `lambda_t`, **`SignRun-EWMA|pd_damped` vs `EWMA-PM|pd_damped` is statistically non-significant everywhere**:
  - `F1` (`EV1`, `n=30`): `+0.0053 pp` (`13/30` wins, `wilcoxon_p = 0.2756`, `p_holm_family = 0.2756`, `p_holm_global = 1.0`).
  - `F2` (`A1`, `n=26`): `+0.0005 pp` (`12/26` wins, `wilcoxon_p = 0.8774`, `p_holm_family = 0.8774`, `p_holm_global = 1.0`).
  - `F3` (`LODO`, `n=34`): `+0.0339 pp` (`13/34` wins, `wilcoxon_p = 0.1064`, `p_holm_family = 0.2128`, `p_holm_global = 0.6384`).
  - `A4` (`k=2..6`, [table_v3_6_a4_signrun_sensitivity.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/table_v3_6_a4_signrun_sensitivity.md)): flat/slightly negative plateau (`-0.1091` at `k=2`, `-0.0484` at `k=3`, `-0.0151` at `k=4`, `+0.0008` at `k=5`, `+0.0039 pp` at `k=6`). Its only residual value is marginally lower worst-case `max_br` on `R2-Bench Tight` (`1.3895x` vs `1.6389x`) and `AutoBench Sealed25` (`1.0004x` vs `1.0094x`), at the cost of higher `Frontier Tight` `max_br` (`2.0540x` vs `1.6871x`).
- **`TrainP99` (`0%` novelty):** Elementary train-only quantile inflation; `PerModel` failed Rule D in dev (`Frontier_Dev25` `max_br` worse at `p = 6.07e-4`).
- **`B1` (`0%` novelty):** Length-vs-correctness is established (`Wu et al., 2025`; `Su et al., 2025`; `Hassid et al., 2025`), and `B1` failed empirically (`-0.21 pp` dev, NS `p=0.675` on `EV5`).
- **`B3` & `C1` (`0%` novelty):** Delayed bandit updates (`Joulani et al., 2013`), sparse audit routing (`SLARouter, 2026`), and silent API drift detection (`Gao et al., 2025`; `Abraham et al., 2026`); `AlertTriggered-SparseQ` collapsed on `EV5`.
- **`EWMA-PM` / `mirror_exp` / `D3` (`0%` novelty):** `EWMA-PM` is per-pool EMA (`Liu et al., 2026`, `arXiv:2604.08075` — **never** cite withdrawn `arXiv:2604.09613`); `mirror_exp` is Dual Mirror Descent (`Balseiro et al., 2023`); `D3` is `SPO+`/DFL (`Elmachtoub & Grigas, 2022`).

---

### 2. Causal Interpretations & Spend Confounding
In raw `V3-EV1` unadjusted metrics ([table_v3_1_ev1_sealed_fresh.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/table_v3_1_ev1_sealed_fresh.md)), `EWMA-PM|pd_damped` (`mean_q = 0.5835`) beats `EWMA-PM|pd_base` (`0.5803`) by `+0.32 pp`, **but raw spend confounding is heavily positive**:
- `EV1_EWMA_damped_vs_base` ([omega_v3_summary.json:828-834](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/omega_v3_summary.json#L828-L834)): `n=750`, `mean_dq = +0.00320`, `mean_dbr = +0.03278` (`0.9680` vs `0.9353`), **`spearman_rho = +0.1671`, `spearman_p = 4.19e-6`**.
- `EV1_SignRun_damped_vs_EWMA_base`: `n=750`, `mean_dq = +0.00327`, `mean_dbr = +0.03295`, **`spearman_rho = +0.1734`, `spearman_p = 1.77e-6`**.

A hostile reviewer can rightly attack raw `mean_q` as *"just spending 3.3% more money"*. This critique is answered cleanly—**and must be reported explicitly**—by decoupling the two causal effects:
1. **Budget-Utilization Recovery:** `pd_base` (`eta=0.02`) chronically under-spent (`mean_br = 0.9353`) due to violent `lambda_t` upward spikes (`std_lam = 2,024.2`); `pd_damped` restores intended budget utilization (`0.9680`).
2. **True Equal-Dollar Pareto Dominance (`F1` & `A3`):** At **matched realized spend (`mean_cost` $/query)**, `EWMA-PM|pd_damped` still beats `EWMA-PM|pd_base` by **`+0.2391 pp`** (`27/30` curves, `95% CI [+0.1702, +0.3084]`, `wilcoxon_p = 8.46e-6`, `p_holm_global = 9.31e-5`), and at **matched quality (`A3`)** saves **`10.13%`** of spend (`$0.0788/1k` queries; `SignRun-EWMA|pd_damped`: `+0.2448 pp`, `10.13%`, `$0.0810/1k`, `p_holm_global = 1.02e-4`). Note further that `EV1` gains are concentrated on `R2-Bench-RouterArena` (`+0.3072 pp`, `13.98%` saved) and milder on `xRouteBench-MemoryTS` (`+0.1369 pp`, `3.21%` saved). Meanwhile, on `A1` (`n=600`), `SignRun-EWMA|pd_damped` vs `EWMA-PM|pd_base` shows `mean_dbr = +0.0284` with zero rank correlation (`spearman_rho = -0.0050, p = 0.9031`), and `F2` matched-spend Pareto jumps to `+0.4164 pp` (`12.15%` saved).

---

### 3. Prompt Difficulty & Truncation Confounding (`D2` Part A)
`v2` observed negative within-domain `out_tok` vs `score` correlations (`Claim 8`). `D2` Part A ([d2_length_quality_diagnostic_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/d2_length_quality_diagnostic_report.md)) proves any causal claim that *"long responses mean model confusion"* is severely confounded:
1. **Truncation / Cap Artifacts (`35–51%` inflation):** Removing `<3%` rows hitting generation/context caps (`8192/8196/16384/32768/65536`) cuts `partial_r` by **`51%`** on `WinoGrande` (`-0.2892 -> -0.1423`; `DeepSeek-R1-Distill-Qwen-7B` Spearman collapses `-0.1978 -> -0.0109`, **`94%` truncation artifact**) and **`35%`** on `SPROUT` (`-0.1389 -> -0.0903`).
2. **Shared Prompt Difficulty (`Spec 4`):** Controlling for leave-one-model-out peer residuals reverses sign on `SPROUT` (`-0.0903 -> +0.0249, t=+6.41, p=1.5e-10`; exact prompt FE `+0.0297`) and `AutoBench` (`-0.0869 -> +0.0643, p=0.0753` NS; `reasoning_tokens p=0.154`), and shrinks effects `2.2x–3.5x` on `FusionBench` (`-0.0277`), `Frontier` (`-0.0553`), and `WinoGrande` (`-0.0653`), with controlled error AUC dropping to `0.457–0.554`.
3. **Domain Sign Flip:** `Spec 4` is **positive** in open-ended/math synthesis (`SPROUT OpenHermes +0.094`, `FusionBench math +0.089`) and negative only in constrained lookup/MCQ/code (`FusionBench mbpp -0.119`, `Frontier simpleqa -0.107`, `mmlupro -0.106`).

---

### 4. Invalid Temporal Assumptions (`D2` Part B & `D3`)
- **Stationary Temporal Null (`B1`):** In stationary i.i.d. streams, `|ACF_1| <= 0.014` on all datasets `>= 300` rows, and causal `EWMA(len_resid)` yields **`prosp_r ~ 0.00` and `prosp_auc_err = 0.4871–0.5219`**, indistinguishable from time-shuffled controls (`0.4960–0.5316`). On `AutoBench` (`N_dev=50`), `PD-Base` `prosp_r = -0.1463` matches shuffled `-0.1506` (cross-arm static bias, zero temporal signal).
- **Non-Stationary Regime Sign Ambiguity (`B2`):** While `EWMA(len_resid)` detects OOD bursts at `AUC = 0.86–0.99`, length shifts do not predict quality direction (`SPROUT LODO RAGBench`: `delta_len = -1.134`, `delta_qual = +0.255`; `FusionBench TriviaQA -> GPQA`: `delta_len = +0.432`, `delta_qual = +0.094`).
- **Disguised `lambda/eta` Rescaling (`D3`):** `UnifMult(alpha)` (`c_adj = (1+alpha)*c_eff`) was proven algebraically and empirically (`max|dQ| = 0.000e+00`, `max|dC| = 0.000e+00` across `348` dev runs) to be an exact reparameterization of `(lambda_0, eta, lam_max)` scaling.

---

### 5. Feedback Leakage & Quarantine Audit
- **Pre-Eval SHA-256 Lock:** Independent verification confirms **`11/11` locked files** in [frozen_protocol_lock_v3.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/config/frozen_protocol_lock_v3.json) match their SHA-256 digests (`0` mismatches).
- **Split Quarantine:** Wave 1 (`D1`–`D4`) and Wave 2 (`dev_c1_b1_b3`, `dev_b4_b5_a4`) used strictly `split_seed=101` / `Dev25`. Sealed `V3-EV1` used newly acquired `R2-Bench-RouterArena` (`8,392 × 12`) and `xRouteBench-MemoryTS` (`2,680 × 18`) with **`0/0` exact `prompt_hash` and `prefix200` overlap** against all 14 prior files. `V3-EV2` / `V3-EV4` / `V3-EV5` used `_split_disjoint_heldout25` (`assert len(set(te) & h_dv) == 0`) for `Frontier`/`WinoGrande`, `Sealed25` for `AutoBench`, and `{202, 303}` for `SPROUT`/`RouterBench`.
- **Train-Only Fitting & Segregated Sparse-Label Firewall:** `PromptFeaturizer`, `ExAnteRoutingPredictors`, `infer_tariffs_train_only`, `compute_train_p99_guard`, and `Ridge` `out_hat` were fit strictly on `id_train`. `run_v3_policy` raises `ValueError` if `sparse_q_cal` is passed with `allow_sparse_labels=False` (default), `SparseDelayedQCal` enforces exact FIFO reveal at `t + delay`, and `test_omega_v3.py` passes **`20/20`** unit/firewall tests.
- **Minor Code Caveats Observed ([math_and_firewall_audit_v3.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/math_and_firewall_audit_v3.md)):** `AlertTriggeredSparseQCal` forces `max_labels >= 1` even if `max_label_frac=0.0` (callers must pass `None`), `deque` assumes constant delay, and `_upper_hull_cost_fn` uses `np.argsort(c)` rather than `lexsort((-q, c))` on tied costs. None affect reported `V3-EV1..5` results.

---

### 6. Selection Bias / Cold Death (`B3` Sparse Delayed Labels)
Why did `B3-SparseQ` collapse monotonically in dev (`-0.84 pp` at `1%` -> `-1.54 pp` at `5%` -> `-1.73 pp` at `10%`, `d=0`) and `B3-AlertTriggered-SparseQ(<=1%, d=0)` fail on blind `V3-EV5` (`-0.919 pp`)?
- **Mechanism — Binary Bandit Censoring ("Cold Death"):** `SparseDelayedQCal` updates `delta_q[m]` via forgetting-factor Ridge (`gamma_q = 0.92`, `N_eff ≈ 12.5`, `reg_q = 2.0`, `clip_dq = 0.40`) on high-variance binary `{0,1}` residuals `q_true - Q_hat`. When a few early noisy `0`-outcomes push `delta_q[m] < -0.15`, the arm loses argmax selection and stops receiving observations (`0` feedback = frozen negative bias), while lucky positive draws attract more picks and regress toward the mean (**optimizer's curse**). Notice that on dev `Part 2`, increasing feedback delay from `d=0` to `d=100` *reduced* damage (`5%`: `-1.54 -> -1.18 pp`) solely because delay slowed down premature arm killing!

---

### 7. Baseline Strength, Bug Disclosures, Tail-Risk Tradeoff & `WinoGrande` Caveat
A hostile audit must explicitly disclose three weaknesses/bugs:
1. **`v3` `mirror_exp` Dev Collapse (`-1.62 to -1.78 pp`, `0/50` wins):** In [mechanisms_v3.py:34-38](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/src/mechanisms_v3.py#L34-L38), `step_controller_v3` clipped `diff_norm = (c_t - b)/scale_b` to `[-5, 5]` *before* multiplying by `eta=0.05` (with `lam_floor=1e-4/scale_b`). Under right-skewed heavy-tailed bills (`c_t >> 6*b`), positive spikes were clipped at `exp(+0.25) = 1.284x` while frequent cheap queries decayed `lambda_t` downward, collapsing `mean_lambda` (`5.92` vs `23.35` on `Frontier_Dev25`) and triggering **`29.8%` forced reserve-guard fallbacks** (`12.0%` on `AutoBench`, `max_br = 1.228`). `v3` `mirror_exp` was therefore eliminated pre-freeze; only `pd_damped` advanced.
2. **`F4` Tail-Risk Tradeoff & Proposition 5 Confirmation (`V3-EV4`):** Because `pd_damped` tracks budget spikes 4x more gently than `pd_base` (`eta=0.005` vs `0.02`), `F4` (`n=48` clusters, [table_v3_4_ev4_heavy_tails.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/table_v3_4_ev4_heavy_tails.md)) reveals a **statistically significant `max_br` tradeoff**:
   - `EWMA-PM|pd_damped+TrainP99` (`mean max_br = 1.0345`) vs `EWMA-PM|pd_base+TrainP99` (`1.0209`): **`+0.0136` higher `max_br` (`14/48` wins, `wilcoxon_p = 0.00637`, `p_holm_family = 0.0127`, `p_holm_global = 0.0446`)**.
   - On `V3_EV4A_AutoBench_Sealed25` (`n=60`), `pd_damped+TrainP99` actually *improves* safety cleanly (`EWMA-PM`: `1.0094x`, `0.00% > 1.02`; `SignRun-EWMA`: **`1.0004x`, `0.00% > 1.02`** vs `pd_base+NoGuard 1.1559x`). On `AutoBench_NonDev35` (`n=120`), `TrainP99` cuts `p99_br` (`1.1142 -> 1.0444`) and `%>1.05` (`1.67% -> 0.83%`), though `max_br` stays `1.1381x`.
   - **However, on tight heavy-tailed `Frontier_Tight` and `R2Bench_Tight`, Proposition 5 bites hard even WITH `TrainP99`:** `V3_EV4C_R2Bench_Tight` hits **`1.6389x`** (`EWMA-PM|pd_damped+TrainP99`, `16.67% > 1.05`) and `1.3895x` (`SignRun-EWMA|pd_damped+TrainP99`, `11.67% > 1.05`) vs `1.4795x` (`pd_base+TrainP99`); `V3_EV4B_Frontier_Tight` hits **`1.6871x`** (`EWMA-PM|pd_damped+TrainP99`) and **`2.0540x`** (`SignRun-EWMA|pd_damped+TrainP99`, `p99_br = 1.6054x`) vs `1.5477x` (`pd_base+TrainP99`). No causal ex-ante guard eliminates worst-case post-call overruns under heavy-tailed reasoning/length spikes.
3. **Undisclosed `V3_EV2C_WinoGrande_HeldOut` Negative Anomaly (`6` curves):** `WinoGrande` (`T=600`, `ID`, `Price_5x_top`, `Price_Cut025`) was run in `V3-EV2` but omitted from `F3_Unpooled_LODO_A2_and_NonDev` (`analyze_v3.py:135-138` pooled only `V3_EV2B` + `df3` non-A1). Direct inspection of `v3_ev2_frontier_a1_a2.csv` shows `pd_damped` **lost** on held-out `WinoGrande` (`EWMA-PM|pd_damped = -0.2482 pp` [`-9.69%` saved], `SignRun-EWMA|pd_damped = -0.2749 pp`, `BiCaR-Shared|pd_damped = -0.4540 pp` vs `EWMA-PM|pd_base`; `[ORACLE: TrueC-PD] = +2.4117 pp`). On short, homogeneous `T=600` streams with large price cuts (`Cut025`), `eta=0.005` adapts slightly too slowly relative to `eta=0.02`.

---

### 8. Brutal Failure of `F5` (`C1` Silent Model Substitutions on `V3-EV5`)
**Do NOT soften or rescue this result:** `AlertTriggered-SparseQ` **FAILED decisively** on blind `V3-EV5` (`n=78` clusters across `Frontier` + `R2-Bench`, `8` geometries, [table_v3_5_c1_silent_swaps.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/tables/table_v3_5_c1_silent_swaps.md)):
- **`B3-AlertTriggered-SparseQ(<=1%, d=0)` vs `EWMA-PM|pd_damped`:** `66.070%` vs `66.989%` (**`-0.9188 pp`**, `11/78` wins, `95% CI [-1.224, -0.622] pp`, `wilcoxon_p = 5.00e-8`, `p_holm_family = 9.99e-8`, **`p_holm_global = 8.49e-7` — highly significant LOSS**).
- **`B3-AlertTriggered-SparseQ(<=1%, d=0)` vs `B3-SparseQ-1%-d0` (uniform `1%`):** `66.070%` vs `67.077%` (**`-1.0068 pp`**, `13/78` wins, `95% CI [-1.283, -0.733] pp`, `wilcoxon_p = 1.92e-9`, `p_holm_family = 5.77e-9`, **`p_holm_global = 3.46e-8` — highly significant LOSS**).
- **Why it collapsed worse than uniform `1%`:** On `R2-Bench-RouterArena`, `AlertTriggered` concentrated its `k=8` audit bursts onto an arm right when a length shift triggered, driving noisy binary `{0,1}` cold-death bias and dropping `budget_ratio` by `-0.0718` overall (`0.8092` vs `0.9568` on `R2-Bench`, `0.8428` on `1_Qual_Down_Len_Up` and `0.8283` on `3_Qual_Down_Len_Flat_FNTrap`), losing on every single `R2-Bench` and `Frontier` geometry (`mean post_quality`: `Frontier 0.6185 vs 0.6310`, `R2-Bench 0.7100 vs 0.7153`). Delayed `d=25` also trailed (`Frontier 0.6263`, `R2-Bench 0.7106`).
- **`B1-LengthResid-TwoSided` vs `EWMA-PM|pd_damped`:** `67.119%` vs `66.989%` (`+0.1304 pp`, `40/78` wins, `95% CI [-0.051, +0.318]`, `wilcoxon_p = 0.6753`, `p_holm_global = 1.0` — **completely non-significant**). Its small positive point estimate on `Frontier` (`0.6345 vs 0.6310`) is offset by `R2-Bench` (`0.7139 vs 0.7153`) and confirms `B1` cannot reliably improve routing even in `C1` swaps.

---

### 9. Statistical Multiplicity (`18`-Test Pre-Registered Global Holm)
All `18` tests in [omega_v3_summary.json:423-825](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/omega_v3_summary.json#L423-L825) were audited:
- **`F1_Sealed_Fresh_B4_Damped` (`n=30`):** `EWMA-PM|pd_damped` (`+0.2391 pp`, `27/30`, `p_holm_global=9.31e-5`), `SignRun-EWMA|pd_damped` (`+0.2448 pp`, `27/30`, `p_holm_global=1.02e-4`), `EWMA-PM|pd_damped vs PD-Base|pd_base` (`+0.2174 pp`, `26/30`, `p_holm_global=1.22e-4`), and `BiCaR-Shared|pd_damped vs BiCaR-Shared|pd_base` (`+0.2200 pp`, `27/30`, `p_holm_global=8.37e-5`) **ALL PASS**. `SignRun-EWMA|pd_damped vs EWMA-PM|pd_damped` **FAILS** (`+0.0053 pp`, `13/30`, `p_holm_global=1.0`).
- **`F2_Historical_Tariffs_A1` (`n=24–26`):** `EWMA-PM|pd_damped` (`+0.4118 pp`, `22/24`, `p_holm_global=8.94e-6`), `SignRun-EWMA|pd_damped` (`+0.4164 pp`, `22/24`, `p_holm_global=8.94e-6`), and `SignRun|pd_damped vs PD-Base|pd_base` (`+0.5511 pp`, `22/24`, `p_holm_global=3.87e-5`) **ALL PASS**. `SignRun-EWMA|pd_damped vs EWMA-PM|pd_damped` **FAILS** (`+0.0005 pp`, `12/26`, `p_holm_global=1.0`).
- **`F3_Unpooled_LODO_A2_and_NonDev` (`n=34` / `n=17` Ridge):** `EWMA-PM|pd_damped vs EWMA-PM|pd_base` **PASSES** (`+0.8377 pp`, `34/34` wins, `p_holm_global=5.84e-6`, `+18.87%` saved). `BiCaR-Shared|pd_damped vs EWMA-PM|pd_damped` (`ridge_dense`, `n=17`: `+0.4161 pp`, `9/17`, `p_holm_global=1.0` — wins `+1.811 pp` on `RB:MBPP` and `+0.527 pp` on `Frontier hgb`, mixed elsewhere) and `SignRun-EWMA|pd_damped vs EWMA-PM|pd_damped` (`n=34`: `+0.0339 pp`, `13/34`, `p_holm_global=0.6384`) **FAIL**.
- **`F4_HeavyTail_Safety_B5` (`n=48` `max_br`):** `EWMA-PM|pd_damped+TrainP99` lowers `budget_ratio` vs `NoGuard` (`-0.0106`, `p_holm_global=0.0134`), `SignRun|damped+TrainP99` vs `EWMA|base+NoGuard` is NS (`p_holm_global=1.0`), and `EWMA|pd_damped+TrainP99` incurs a **significant `max_br` penalty** vs `EWMA|pd_base+TrainP99` (`+0.0136`, `14/48`, `p_holm_global=0.0446`).
- **`F5_Segregated_C1_SilentSwap` (`n=78`):** `AlertTriggered-SparseQ` **SIGNIFICANTLY LOSES** both comparisons (`p_holm_global=8.49e-7` and `3.46e-8`); `B1-LengthResid-TwoSided` is NS (`p_holm_global=1.0`).

---

### 10. Contamination & External Validity Caveats (`A1` Tariffs)
- Sealed `R2-Bench` and `xRouteBench` have verified `0/0` prompt overlap and exact upstream pricing (`R^2 = 1.000000` on `R2-Bench`).
- However, [math_and_firewall_audit_v3.md:140-141](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/reports/math_and_firewall_audit_v3.md#L140-L141) notes two `A1` modeling approximations that must stay disclosed: (i) `SPROUT_Hist_Jun2025_o3_Cut80` applies OpenAI's verified `-80%` `o3` price-cut ratio to `o3-mini` (`_ratio` tag), and (ii) `Frontier_Hist_Gemini25Flash_Jun2025_GA` uses the `$0.60/1M` non-thinking output baseline pre-GA because `Frontier` lacks a thinking-vs-non-thinking token split.

---

### 11. Compute Complexity & Clean Latency (`V3-EV5`)
From [v3_latency_memory_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/v3_latency_memory_clean.json) (`VECLIB/OMP/OPENBLAS=1`, `T=1000`, `R2-Bench`):
- `PD-Base|pd_base`: `0.0430 ms/q` median (`0.0578` mean), `336.9 KB`
- `EWMA-PM|pd_damped+TrainP99`: `0.0503 ms/q` (`337.7 KB`)
- `EWMA-PM|pd_damped`: `0.0521 ms/q` (`337.5 KB`)
- `EWMA-PM|pd_base`: `0.0527 ms/q` (`337.5 KB`)
- `SignRun-EWMA|pd_damped`: `0.0529 ms/q` (`337.9 KB`)
- `B3-AlertTriggered-SparseQ(<=1%,d=0)`: `0.0658 ms/q` (`341.0 KB`)
- `BiCaR-Shared|pd_damped`: `0.0691 ms/q` (`343.2 KB`)
All 0%-label routers add `< 0.017 ms/q` over `PD-Base` (`~14,500–20,000 queries/sec` single-threaded CPU, `< 350 KB` RAM).

---

### 12. Mathematical & Theoretical Claims Audit
1. **`UnifMult` Exact Equivalence (`D3`):** Verified analytically and to `0.000e+00` machine precision (`max|dQ|=0`, `max|dC|=0`).
2. **`matched_quality_dollar_savings` (`A3`):** Cumulative-max upper-hull cost curve is provably monotone non-decreasing, well-defined over overlapping quality intervals.
3. **Proposition 5 (Ex-Ante Tail Impossibility):** Confirmed empirically in `V3-EV4B/4C` (`1.39x–2.05x` even with `TrainP99`) and `EV4A_NonDev35` (`1.1381x`).
4. **`TrueC-PD` Non-Monotonicity (`D1`):** Confirmed on `13/36` dev curves and `Frontier A2` (`aime` `-0.50 pp`, `arc-agi` `-0.46 pp`, `hle` `-0.08 pp`); `OfflineLP(Q_hat, C_true)` beats `TrueC-PD` by `+0.83 pp`, and `EWMA-PM|pd_damped` beats `[ORACLE: TrueC-PD]` on `V3-EV1` (`+0.2391` vs `+0.1418 pp`).
5. **Prior Close-Call Claim Correction (`verified_review_claim_ledger.md`):** The `42–65%` close-call share and `62–100%` loss share hold only for Lagrangian score gaps (`s_(1) - s_(2)`) vs `TrueC-PD` (`67.1%` in `D1`), **not** for raw `Q_hat` gaps (`14.3%–34.6%` on `RouterBench`/`SPROUT`) and **not** relative to per-query oracle `MaxQ` (`~0.9–1.0x` proportional).

---

### 13. Reproducibility & Artifact Integrity Audit
- **Verified:** All CSVs (`v3_ev1`–`v3_ev5`: `22,404` rows; `d1`–`d4` & `dev_*`: `54,284` rows), `omega_v3_summary.json`, LaTeX/MD tables, `11/11` SHA-256 locks, and `20/20` unit tests (`python -m pytest -q omega_inf_v3/tests/test_omega_v3.py`) pass cleanly.
- **Explicit Reproducibility Gap:** Unlike `omega_inf_v2/experiments/reproduce_v2.py`, **`omega_inf_v3` currently lacks a single unified `reproduce_v3.py` script**! Full regeneration currently requires running 7 separate scripts (`exp_d1_oracle_headroom.py`, `exp_d2_length_quality_signal.py`, `exp_d3_d4_cost_bias_and_controller.py`, `exp_dev_c1_b1_b3.py`, `exp_dev_b4_b5_a4.py`, `run_independent_eval_v3.py`, `analyze_v3.py`). This is an engineering/reproducibility gap that should be closed if `v3` is adopted into the thesis repository.
