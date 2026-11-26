# Independent Novelty Destruction & Rescue Tournament Report (BiCaR Emergency Scientific Rescue v3.0)

**Divisions:** Division B (Methodology Rescue, Agents 11–12), Division D (Independent Novelty Destroyer, Agent 21), Division E (Contribution Reframing & Student Protection, Agents 26–27)  
**Date:** 2026-11-26  
**Workspace:** `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`

---

## 1. Executive Decision: Why Option C/E Won (48/50) Over All Five Alternatives

After inspecting all **24,025 completed rescue rows** across 4 benchmarks (`SPROUT-o3mini`, `RouterBench-0shot/5-shot`, blind prospective `FusionBench`, and contextual `AutoBench-2026-10`) plus an exhaustive 2024–2026 & foundational prior-art audit, we evaluated all six rescue tournament options defined in Section 10:

| Option | Description | 1. Scientific Validity & Honesty | 2. Defensible M.Tech Novelty (Zero Hype) | 3. 12th-Class & Viva Defensibility | 4. Math & Code Simplicity | 5. Preservation of Valid Work | **Total (/50)** | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A** | Preserve `BiCaR-Hier` as universal headline method | 2/10 | 3/10 | 2/10 | 5/10 | 7/10 | **19/50** | **REJECT (Falsified empirically & by prior art)** |
| **B** | Simplify headline to `BiCaR-Shared` (method paper) | 4/10 | 2/10 | 5/10 | 9/10 | 5/10 | **25/50** | **REJECT (Zero estimator novelty; fails tariff drift & FB HistGBR)** |
| **C/E** | **Complementary Mechanisms, KKT Impossibility & Regime-Boundary Study** | **10/10** | **9/10** | **10/10** | **9/10** | **10/10** | **48/50** | **SELECTED WINNER** |
| **D** | Post-review methodological repair as headline | 5/10 | 5/10 | 5/10 | 8/10 | 6/10 | **29/50** | **REJECT as headline** *(Quarantined exploratory diagnostic ONLY on retrospective S1/S2B)* |
| **E (pure)** | Purely empirical benchmark study (dropping theory) | 9/10 | 6/10 | 7/10 | 8/10 | 6/10 | **36/50** | **Runner-Up (Undersells unscooped KKT theory)** |
| **F** | Nearest scientific pivot | 7/10 | 5/10 | 5/10 | 6/10 | 4/10 | **27/50** | **REJECT (Discards cohesive valid work)** |

### Why Options A, B, and D (as Headline) Fail Hostile Review
1. **Option A Fails:** `EWMA-PM` beats `BiCaR-Hier-Clip` on `5/5` unique S2B tariff-drift models (`-0.193 pp`, `n=15` cells `p = 0.0125`), `S2A` token tables (`0.8383` vs `0.8375`), `3/4` blind `FusionBench` shock models (`0/3` excl. `deepseek-r1`), `8/9` pooled shock models (`p = 0.0117`), and blind `FusionBench` LODO (`-0.095 pp` Ridge mixed, `2/8`; `-0.040 pp` HistGBR mixed). Meanwhile `BiCaR-Shared` beats `BiCaR-Hier-Clip` on retrospective S1 LODO (`+0.225` vs `+0.155 pp` Ridge pooled; `+0.234` vs `+0.162 pp` HistGBR pooled).
2. **Option B Fails:** Neither `BiCaR-Shared` nor `EWMA-PM` is algorithmically novel (Section 2 below), and `BiCaR-Shared` fails outright on single-model tariff drift (`S2A -0.10 pp`, `S2B +0.11 pp` NS) and blind `FusionBench HistGBR` (`-0.027 pp` mixed, `+0.006 pp` pooled).
3. **Option D as Headline Fails:** Promoting a post-review tuned variant (e.g., zero-intercept `w_sh` + `gamma_m=0.95, reg_m=2.0`) after observing all 4 benchmarks would violate the Fresh Evaluation Firewall (Section 17) and relapse into Critical Issue C2 (test-set optimization). We strictly quarantine our decoupled diagnostic as a **NON-CONFIRMATORY exploratory mechanistic verification** on retrospective S1/S2B ONLY (never run on blind `FusionBench` or `AutoBench`).

---

## 2. Exhaustive Prior-Art & Novelty Destruction Audit (2024–2026 + Classical Foundations)

A rigorous hostile audit established that several components initially framed as algorithmic inventions have exact classical or 2026 precedents that MUST be credited transparently:

### 2.1 Components With Zero Standalone Algorithmic Novelty (Must Credit Prior Art)
1. **Discounted Forward-Gram Ridge Regression (`BiCaR-Shared` & Theorem 3 / Bounded-Gram Stability):**
   - Mathematically identical to **D-LinUCB** discounted ridge regression $V_t = \sum_{s=1}^t \gamma^{t-s} x_s x_s^\top + \lambda I$: **Russac, Vernade, & Cappé (NeurIPS 2019)**, *"Weighted Linear Bandits for Non-Stationary Environments"*, `arXiv:1909.09146`.
   - Covariance windup prevention under loss of persistent excitation is classical control theory: **Salgado, Goodwin, & Middleton (1988)**, *"Modified least squares algorithm incorporating exponential resetting and forgetting"* (EFRA), *Int. J. Control*, 47(2):477–491; **Lai & Bernstein (2024)**, *"Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees"* (GF-RLS), *IEEE Trans. Automatic Control*, `arXiv:2308.04259`.
   - **Action Taken:** Demote Bounded-Gram Stability from a flagship "Theorem" to **Proposition 4 (Bounded-Gram Spectral Stability & Clipped-Residual Norm Envelope)** explicitly crediting Russac et al. (2019), Salgado et al. (1988), and Lai & Bernstein (2024), while retaining the real-data `T=5000–6000` RouterBench full-rank RLS SPD collapse (`-2.45` to `-13.78 pp`) as an empirical engineering warning against naive textbook forgetting-factor RLS.
2. **Per-Model Scalar EWMA (`EWMA-PM`):**
   - Standard exponential smoothing (also the $p_m=1$ scalar instance of discounted ridge). Already used in 2026 LLM routing/serving systems:
     - **Chen, Liu, Jiang, He, & Liu (Apr 2026)**, *"Token-Budget-Aware Pool Routing for Cost-Efficient LLM Inference"*, `arXiv:2604.09613` (vLLM Semantic Router — label-free online EMA self-calibration on `usage.prompt_tokens`).
     - **Taberner-Miller (Apr 2026)**, *"ParetoBandit: Budget-Paced Adaptive Routing for Non-Stationary LLM Serving"*, `arXiv:2604.00136` (geometric forgetting to track API price shifts).
   - **Action Taken:** Present `EWMA-PM` strictly as a **mandatory minimal baseline** whose empirical strength on pure tariff drift falsifies naive hierarchical dominance.
3. **Shared + Arm-Specific Additive Structure & Alternating Residual Updates (`BiCaR-Hier`):**
   - Exact structural cousin of **Hybrid LinUCB** (**Li, Chu, Langford, & Schapire, WWW 2010**, `arXiv:1003.0146`; **Das et al., 2024**, `arXiv:2406.10131`) and **Additive Backfitting / Gauss-Seidel** (**Buja, Hastie, & Tibshirani, 1989**, *Annals of Statistics*, 17(2):453–555).
   - **Action Taken:** Anchor our mechanistic failure analysis of `BiCaR-Hier` directly in Hybrid LinUCB / additive backfitting collinearity and timescale mismatch.

### 2.2 Newly Verified 2025–2026 Cost-Aware LLM Routing Literature Added to Bibliography
- **DR-Sparse:** Lee & Wong (Sep 2026), *"Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets"*, `arXiv:2609.00662` — rolling sparse contextual reward + cost estimators under drifting mixes; relies on shadow-audit verifier/reward feedback rather than 100% frozen-quality receipt-only calibration.
- **WISERouter:** Li, Gao, & Lakshmanan (Jul 2026), *"WISERouter: LLM Routing with Workload Budget Constraint"*, `arXiv:2607.23765` — online reward + cost means with Adaptive LP under stationary $\epsilon$-first exploration; requires reward labels.
- **SLARouter:** Woisetschläger et al. (Jun 2026), *"Cost-Optimal LLM Routing with Limited User Feedback under User Satisfaction Guarantees"*, `arXiv:2606.19376` — sparse binary user satisfaction feedback $y_t$, not zero-label receipt-only calibration.
- **EquiRouter:** Lai & Ye (Feb 2026, NeurIPS 2026), *"When LLM Routers Overpay: The Cost of Strong-Model Preference"*, `arXiv:2602.03478` — offline overpayment diagnosis.
- **FusionFactory / FusionBench:** Feng et al. (Jul 2025), *"FusionFactory: Fusing LLM Capabilities with Multi-LLM Log Data"*, `arXiv:2507.10540` — source of our untouched 20-LLM external benchmark.
- **Classical Primal-Dual & CBwK Foundations (replacing quarantined DOIs):** **Balseiro, Lu, & Mirrokni (2023)**, *Operations Research* 71(1):101–119 (`arXiv:2011.10124`); **Agrawal & Devanur (NeurIPS 2016)**, `arXiv:1507.06738`.
- **Note on ARR Oct 2026 #7873:** Label-free agreement-based 2-model cascade deferral under cost budget exists; hence we NEVER claim "first label-free budgeted LLM router" and strictly qualify our scope as **100% label-free (zero quality feedback, zero re-querying) online receipt-only billing calibration for multi-LLM primal-dual budget pacing**.

---

## 3. Exact Surviving Original Scientific Contribution (Option C/E)

> **Core Research Question:** *When a budget-paced multi-LLM router operates **100% label-free** (frozen quality predictor $\hat{q}_m(x)$, observing only post-call API dollar receipts $c_t$), what KKT limits govern scalar dual pacing under heterogeneous cost shifts, which receipt-only calibration structures succeed across tariff drift vs. prompt-domain shift and linear vs. nonlinear backbones, and why does naive hierarchical alternating calibration fail to dominate either regime?*

**Four Unscooped, Hostile-Review-Proof Contributions:**
1. **KKT Structural Theory of Label-Free Heterogeneous Cost-Shift Blindness (`1 Theorem + 1 Observation + 3 Propositions`):** Proves the sharp boundary between uniform scalar-invariant cost scaling (`Observation 1`: `4.87x–4.97x` across `26,802` aligned RouterBench pairs) and heterogeneous active-boundary cost-shift fields where *no* scalar or i.i.d.-mixed adaptive pacer can eliminate KKT regret (`Theorem 1`, paired with the empirical $L \approx 1/\eta = 50$ burst crossover), unified with symmetric ID/OOD cross-slice misallocation (`Proposition 2`) and concave-frontier oscillation loss (`Proposition 3`).
2. **Empirical & Structural Regime Separation Across Shift Types and Predictor Backbones (`24,025` Rescue Runs Across 4 Benchmarks):** Establishes an evidence-backed deployment map under cluster-level Holm-adjusted inference:
   - *Pure provider tariff shifts:* Simple 2-line per-model **`EWMA-PM`** dominates (`5/5` S2B models, `8/9` pooled shock models `p=0.0117`), while shared-context `BiCaR-Shared` fails (`+0.11 pp` NS).
   - *Linear-backbone & dormant-feature prompt shifts:* Shared-context **`BiCaR-Shared`** outperforms `EWMA-PM` (`S1 Ridge Pooled +0.225` vs `-0.076 pp`; `S4B Holdouts +0.323` vs `+0.039 pp`; `Chinese-Eval HGB +2.09` vs `+0.94 pp`) at `1.69 ms/q` total CPU latency (`11.5×` faster than `HistGBR`).
   - *Backbone-capacity attenuation discovery:* Upgrading offline predictors to nonlinear **`HistGBR`** absorbs static prompt-length curvature on blind `FusionBench`, collapsing *all* online calibrators—and even exact-cost oracle `TrueC-PD` (`+0.195 pp`, `p=0.25` NS)—to statistical null, while opposing per-model residuals on `FB:mbpp` (`0.46×–1.06×`) break `BiCaR-Shared` (`-0.177 pp`) in favor of `EWMA-PM` (`+1.330 pp`).
3. **First-Principles Mechanistic Diagnosis of Hierarchical Alternating Calibration Failure:** Proves analytically and empirically why coupled Gauss-Seidel `BiCaR-Hier-Clip` fails to beat either simpler specialist despite universal Holm-significant log-cost MAE reduction (`8/8–10/10`): (i) `7.5×` heavier ridge shrinkage + `3.4×` slower forgetting (`3.07×` slower at $k=1$), (ii) permanent fixed-point shared-intercept leakage $w_{\text{sh}}^* = \frac{75}{173}p_1\Delta \approx 0.4335p_1\Delta$ contaminating unshocked arms, and (iii) wall-clock vs. event-time timescale mismatch.
4. **Operational & Methodological Guardrails (`Proposition 4` + Failure Map):** Pairs classical discounted-Gram stability (`Russac 2019`; `Salgado 1988`; `Lai & Bernstein 2024`) with a real-data `T=5000–6000` full-rank `UnbRLS` SPD collapse proof (`-2.45` to `-13.78 pp`), exposes `DEFF = 5.0–17.4` stream-level pseudoreplication, proves the impossibility of deterministic ex-ante hard caps under unbounded reasoning tails (`1.686×` AutoBench single-call overshoot), and documents passive non-exploration blindness on simultaneous price cuts (`S2A token_multi_provider_revision`).
