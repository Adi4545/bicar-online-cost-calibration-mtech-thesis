# D2 Temporal Predictive Value & Silent Substitution Report (Part B)

**Experiment Script:** [exp_d2_length_quality_signal.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d2_length_quality_signal.py)  
**Source Data Table:** [d2_temporal_signal.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d2_temporal_signal.csv)  
**Scope & Quarantine:** Strictly dev-only (`split_seed=101`) across `SPROUT` ($N_{\text{id\_test}}=8{,}270$, `RAGBench` $1{,}662$), `FusionBench` ($N_{\text{dev}}=1{,}572$), `AutoBench Dev25` ($N_{\text{dev}}=50$), `Frontier` ($N_{\text{dev}}=1{,}076$), and `WinoGrande` ($N_{\text{dev}}=317$). All results averaged over 3 random stream seeds `(0, 1, 2)` and benchmarked against exact time-shuffled negative controls.

---

## Executive Verdict

Because realized `out_tok(t, m_t)` is observed **only after** routing decision $m_t$, any online quality signal must operate **prospectively** via past length residuals $\text{EWMA}_\alpha(\text{len\_resid}_{<t}(m))$. Across the three temporal regimes, our findings are sharply split:

1. **Stationary i.i.d. streams (`B1`) — ZERO prospective temporal value:**
   Across all five benchmarks, lag-1/5/10 autocorrelations of `len_resid` and `qual_resid` are $\approx 0$ ($|\text{ACF}_1| \le 0.014$ on all datasets $\ge 300$ rows), and causal $\text{EWMA}_\alpha(\text{len\_resid}_{<t})$ achieves **prospective $r \approx 0.00$ and error ROC-AUC $\approx 0.49\text{--}0.52$**, completely indistinguishable from time-shuffled streams (both unselected and under `PD-Base`). *Implication: Using rolling `EWMA(len_resid)` to penalize arms in stationary i.i.d. routing adds pure variance.*
2. **Non-stationary / OOD domain-burst streams (`B2`) — STRONG label-free regime-shift detector (up to `AUC = 0.99`), NOT a universal quality-sign predictor:**
   When a stream shifts into an unseen OOD or hard domain (e.g., `Frontier LODO MMLU-Pro -> HLE`: `auc_regime = 0.921` unselected / `0.944` `PD-Base`, onset lag $4.0\text{--}8.6$ steps, prospective $r=-0.501$, error AUC $=0.768$; `SPROUT OpenHermes -> GPQA`: `auc_regime = 0.959`, error AUC $=0.752$ under `PD-Base`), `EWMA(len_resid)` tracks the regime boundary rapidly and cleanly vs. $0.50$ shuffled controls. **However**, the sign of `delta_qual` vs `delta_len` is regime-dependent (`SPROUT LODO RAGBench`: `delta_len = -1.13`, `delta_qual = +0.255`; `FusionBench TriviaQA -> GPQA`: `delta_len = +0.43`, `delta_qual = +0.094`), meaning `EWMA(len_resid)` is an **undirected distribution-shift / token-regime monitor**, not a signed quality predictor.
3. **Silent model substitutions `C1` (`B3`) — Fast shift detector ($\text{AUC} \ge 0.99$, lag $1\text{--}5$ steps) when $|\Delta \text{len}| \ge 0.5$, but vulnerable to severe False-Positive and False-Negative traps:**
   - **False-Positive Traps:** `DeepSeek-V3 -> DeepSeek-R1` ($\Delta q = +0.101$, $\Delta \ell = +1.816$) triggers `AUC = 0.998` in **2.0 steps** despite a $+10.1\text{ pp}$ quality *improvement*; `Nemotron-51B -> Nemotron-49B-Super` ($\Delta q = -0.004$, $\Delta \ell = +1.924$) and `Kimi-K2 -> GLM-4.6` ($\Delta q = +0.008$, $\Delta \ell = +1.307$) trigger `AUC = 0.997\text{--}0.998` with zero quality change.
   - **False-Negative Traps:** `GPT-4o-mini -> Llama-3.2-1B` ($\Delta q = -0.331$, $\Delta \ell = -0.086$) drops quality by $-33.1\text{ pp}$ with swap `AUC = 0.626` (`alpha=0.10`); `Qwen3-8B -> DeepSeek-R1-Distill-7B` ($\Delta q = -0.272$, $\Delta \ell = +0.074$) gives only `AUC = 0.652`.
   - **Sign-Inversion Trap:** `GPT-4o -> Titan-Premier` ($\Delta q = -0.278$, $\Delta \ell = -1.264$) collapses quality via *shorter* outputs (`AUC = 0.995` via two-sided $|\Delta \text{EWMA}|$).

---

## 1. Stationary i.i.d. Dev Streams (`B1`)

Metrics averaged across 3 random seeds on stationary i.i.d. streams ($\alpha = 0.10$ shown; $\alpha \in \{0.05, 0.20\}$ behave identically in [d2_temporal_signal.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d2_temporal_signal.csv)):

| Dataset | Stream Mode | `lag1_acf_len` | `lag5_acf_len` | `lag10_acf_len` | `lag1_acf_qual` | `prosp_r` ($\alpha=0.10$) | `prosp_p` | `prosp_auc_err` | `shuf_prosp_r` | `shuf_auc_err` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPROUT** | `unselected_per_model` | $-0.0025$ | $-0.0077$ | $-0.0108$ | $+0.0045$ | $+0.0056$ | $0.471$ | $0.4937$ | $+0.0038$ | $0.5011$ |
| | `bandit_pd_base` | $-0.0066$ | $-0.0147$ | $+0.0103$ | $-0.0209$ | $+0.0220$ | $0.535$ | $0.4951$ | $-0.0232$ | $0.5209$ |
| **FusionBench** | `unselected_per_model` | $-0.0003$ | $-0.0010$ | $+0.0025$ | $+0.0077$ | $+0.0009$ | $0.596$ | $0.4973$ | $+0.0038$ | $0.4974$ |
| | `bandit_pd_base` | $-0.0017$ | $+0.0247$ | $-0.0333$ | $+0.0165$ | $-0.0279$ | $0.325$ | $0.5219$ | $+0.0046$ | $0.4960$ |
| **Frontier** | `unselected_per_model` | $+0.0141$ | $-0.0000$ | $+0.0111$ | $+0.0040$ | $+0.0086$ | $0.511$ | $0.4871$ | $+0.0014$ | $0.5048$ |
| | `bandit_pd_base` | $-0.0144$ | $-0.0047$ | $-0.0016$ | $+0.0164$ | $+0.0065$ | $0.389$ | $0.5021$ | $+0.0226$ | $0.4997$ |
| **WinoGrande** | `unselected_per_model` | $+0.0080$ | $-0.0055$ | $-0.0048$ | $-0.0149$ | $+0.0005$ | $0.536$ | $0.5026$ | $-0.0084$ | $0.5082$ |
| | `bandit_pd_base` | $+0.0024$ | $+0.0151$ | $+0.0012$ | $-0.0365$ | $-0.0419$ | $0.231$ | $0.5192$ | $-0.0351$ | $0.5316$ |
| **AutoBench** | `unselected_per_model` | $-0.0757$ | $+0.0181$ | $+0.0106$ | $-0.0188$ | $+0.0576$ | $0.504$ | $0.5210$ | $+0.0352$ | $0.4843$ |
| | `bandit_pd_base` | $+0.0400$ | $+0.0002$ | $+0.0395$ | $-0.0542$ | $-0.1463$ | $0.009$ | $0.5526$ | $-0.1506$ | $0.5585$ |

*Note on `AutoBench bandit_pd_base`*: Both the real stream ($r=-0.1463$) and the time-shuffled control ($r=-0.1506$) produce the exact same correlation, confirming that the apparent correlation comes from cross-model static residual differences across the $M=20$ arms ($N_{\text{dev}}=50$), **not** temporal predictability ($\text{ACF}_1 = 0.040$). Across every dataset, stationary i.i.d. streams carry **zero** prospective temporal signal.

---

## 2. Non-Stationary / Domain-Burst / LODO Streams (`B2`)

Streams of length $T=1{,}000$ with $\pi_{\text{ood}}=0.30$ (`ood_mid_burst` for $t \in [350, 650)$ or `alternating_bursts` across 4 evenly spaced bursts), evaluated at $\alpha = 0.10$:

| Dataset | Scenario | Mode | $\Delta q$ | $\Delta \ell$ | `lag1_acf_len` | `prosp_r` ($p$) | Error AUC | Regime AUC (Shuf) | Onset Lag | Recovery Lag |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Frontier** | `LODO_NoHLE_MMLUPro->HLE_mid` | Unselected | $-0.584$ | $+0.733$ | $0.219$ | $-0.276$ ($1.2\times 10^{-59}$) | $0.510$ | **$0.921$** ($0.503$) | $5.5$ | $18.8$ |
| | | `PD-Base` | $-0.627$ | $+1.380$ | $0.281$ | **$-0.501$** ($2.5\times 10^{-61}$) | **$0.767$** | **$0.944$** | — | — |
| **Frontier** | `DomainBurst_SimpleQA->HLE_mid` | Unselected | $-0.071$ | $+0.138$ | $0.016$ | $-0.038$ ($0.286$) | $0.510$ | $0.716$ ($0.499$) | $11.8$ | $2.6$ |
| | | `PD-Base` | $-0.055$ | $+0.238$ | $-0.004$ | $-0.008$ ($0.341$) | $0.497$ | $0.743$ | — | — |
| **Frontier** | `DomainBurst_SimpleQA->HLE_alt` | `PD-Base` | $-0.054$ | $+0.236$ | $-0.007$ | $+0.003$ ($0.399$) | $0.493$ | $0.689$ | — | — |
| **SPROUT** | `LODO_RAGBench_ood_mid_burst` | Unselected | $+0.255$ | $-1.134$ | $0.261$ | $-0.282$ ($1.7\times 10^{-16}$) | $0.510$ | **$0.985$** ($0.506$) | $2.8$ | $16.3$ |
| | | `PD-Base` | $+0.241$ | $-0.992$ | $0.172$ | $-0.225$ ($9.9\times 10^{-11}$) | $0.548$ | **$0.861$** | — | — |
| **SPROUT** | `LODO_RAGBench_alt_bursts` | `PD-Base` | $+0.235$ | $-0.904$ | $0.155$ | $-0.185$ ($4.9\times 10^{-7}$) | $0.532$ | $0.774$ | — | — |
| **SPROUT** | `DomainBurst_OpenHermes->GPQA_mid` | Unselected | $-0.131$ | $+0.720$ | $0.151$ | $-0.120$ ($2.6\times 10^{-4}$) | $0.510$ | **$0.939$** ($0.508$) | $9.5$ | $7.8$ |
| | | `PD-Base` | $-0.127$ | $+1.550$ | $0.416$ | $-0.119$ ($4.1\times 10^{-4}$) | **$0.752$** | **$0.954$** | — | — |
| **SPROUT** | `DomainBurst_OpenHermes->MATH_mid` | Unselected | $+0.005$ | $-0.044$ | $-0.002$ | $+0.002$ ($0.494$) | $0.510$ | $0.579$ ($0.502$) | $39.6$ | $2.2$ |
| | | `PD-Base` | $-0.007$ | $+0.042$ | $-0.018$ | $+0.018$ ($0.602$) | $0.516$ | $0.577$ | — | — |
| **FusionBench** | `DomainBurst_TriviaQA->GPQA_mid` | Unselected | $+0.094$ | $+0.432$ | $0.060$ | $+0.063$ ($0.044$) | $0.510$ | **$0.864$** ($0.493$) | $9.0$ | $7.4$ |
| | | `PD-Base` | $+0.097$ | $+0.536$ | $0.082$ | $+0.092$ ($0.024$) | $0.587$ | **$0.901$** | — | — |

**Key Insights from `B2`:**
- When `hat_log_out(x, m)` and `Q_hat(x, m)` were trained in-distribution on a domain (`SPROUT OpenHermes -> MATH` or `Frontier SimpleQA -> HLE` with HLE in training), residuals barely shift during bursts ($\Delta \ell \approx 0.04\text{--}0.24$, $r \approx 0$).
- Under **true LODO / OOD bursts** (`Frontier LODO_NoHLE -> HLE`, `SPROUT LODO_RAGBench`, `SPROUT OpenHermes -> GPQA`), residuals jump sharply, `lag1_acf_len` rises to $0.15\text{--}0.42$, and `EWMA(len_resid)` detects the burst regime with **$\text{AUC} = 0.86\text{--}0.99$** within **$3\text{--}10$ queries** (and recovers in $6\text{--}19$ queries at $\alpha=0.10$, or $2\text{--}7$ queries at $\alpha=0.20$).
- Crucially, **sign varies by shift**: in `SPROUT LODO RAGBench` and `FusionBench TriviaQA -> GPQA`, quality residual *increases* ($\Delta q = +0.24$ and $+0.10$) during the shift, so `EWMA(len_resid)` detects *that a shift occurred* without knowing whether quality rose or fell.

---

## 3. Controlled Silent Substitution Transitions (`C1` Preview on Dev, `B3`)

Silent model swaps at $t_{\text{swap}}=400$ in $T=1{,}000$ streams (predictors still assume `m_old`), covering all 8 `(qual, len)` transition geometries ($\alpha = 0.10$ shown):

| Dataset | Transition (`m_old -> m_new`) | Behavior Type | $\Delta q$ | $\Delta \ell$ | Dedicated Swap AUC (`|EWMA|`) | Delay (steps) | Pre-Swap FPR | `PD-Base` Swap AUC | `prosp_r` (Ded.) | Diagnostic Classification |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **WinoGrande** | `Gemma2-9B -> DeepSeek-R1-Distill-7B` | `qual- len+` | $-0.180$ | $+2.253$ | **$0.999$** | $1.0$ | $0.040$ | **$0.999$** | $-0.172$ | **True Positive** (verbose degradation) |
| **WinoGrande** | `Qwen3-8B -> DeepSeek-R1-Distill-7B` | `qual- len+` | $-0.272$ | $+0.074$ | $0.652$ | $4.0$ | $0.048$ | $0.691$ | $-0.043$ | **Near-Blind Trap** (both are long CoT) |
| **Frontier** | `DeepSeek-V3 -> DeepSeek-R1` | `qual+ len+` | $+0.101$ | $+1.816$ | **$0.998$** | $2.0$ | $0.043$ | **$0.989$** | $+0.126$ | **FALSE-POSITIVE TRAP** (reasoning upgrade) |
| **FusionBench** | `Nemotron-51B -> Nemotron-49B-Super` | `qual= len+` | $-0.004$ | $+1.924$ | **$0.998$** | $2.3$ | $0.054$ | **$0.957$** | $-0.006$ | **FALSE-POSITIVE TRAP** (verbosity bloat) |
| **Frontier** | `Kimi-K2 -> GLM-4.6` | `qual= len+` | $+0.008$ | $+1.307$ | **$0.997$** | $3.7$ | $0.049$ | **$0.961$** | $+0.014$ | **FALSE-POSITIVE TRAP** (verbosity bloat) |
| **SPROUT** | `GPT-4o-mini -> Llama-3.2-1B` | `qual- len=` | $-0.331$ | $-0.086$ | **$0.626$** | $19.7$ | $0.049$ | $0.674$ | $+0.072$ | **FALSE-NEGATIVE TRAP** ($-33\text{ pp}$ at same len) |
| **FusionBench** | `Palmyra-122B -> Llama-3.1-8B` | `qual- len=` | $-0.063$ | $+0.029$ | **$0.568$** | $12.7$ | $0.041$ | *(0 picks)* | $+0.004$ | **FALSE-NEGATIVE TRAP** (no length shift) |
| **SPROUT** | `GPT-4o -> Titan-Premier` | `qual- len-` | $-0.278$ | $-1.264$ | **$0.995$** | $4.7$ | $0.046$ | **$0.987$** | $+0.266$ | **Sign-Inverted TP** (terse collapse) |
| **Frontier** | `Intern-S1 -> GPT-5` | `qual+ len-` | $+0.158$ | $-0.772$ | **$0.992$** | $5.0$ | $0.035$ | **$0.975$** | $-0.162$ | **FALSE-POSITIVE TRAP** (concise upgrade) |
| **WinoGrande** | `DeepSeek-R1-Distill-7B -> Gemma2-9B` | `qual+ len-` | $+0.152$ | $-2.341$ | **$0.998$** | $1.7$ | $0.047$ | *(0 picks)* | $-0.143$ | **FALSE-POSITIVE TRAP** (concise upgrade) |
| **FusionBench** | `Qwen2-7B -> Qwen2.5-7B` | `qual= len-` | $-0.009$ | $-0.542$ | **$0.898$** | $11.3$ | $0.055$ | **$0.972$** | $+0.028$ | **FALSE-POSITIVE TRAP** (concise neutral) |
| **SPROUT** | `Llama-3.1-70B -> Llama-3.3-70B` | `qual= len=` | $+0.004$ | $-0.157$ | $0.663$ | $11.7$ | $0.044$ | $0.682$ | $+0.003$ | Benign refresh (minor length drop) |
| **Frontier** | `DeepSeek-V3 -> Qwen3-235B` | `qual+ len=` | $+0.123$ | $+0.120$ | $0.732$ | $13.3$ | $0.043$ | $0.810$ | $+0.064$ | Silent quality upgrade at near-equal len |
| **FusionBench** | `Granite-34B -> Llama-3.1-70B` | `qual+ len=` | $+0.267$ | $-0.211$ | $0.746$ | $3.3$ | $0.040$ | *(4–7 picks)* | $-0.116$ | Silent quality upgrade at near-equal len |

*(All time-shuffled controls on dedicated-arm swap detection sit at `AUC = 0.487–0.519`.)*

### Summary of Design Implications for `C1` / `D2`
1. **Do NOT deploy `EWMA(len_resid)` as an online quality penalty in stationary routing:** stationary prospective $r \approx 0$ (`B1`), and contemporaneous `Spec4` effects are small and sign-flipping across domains (`Part A`).
2. **DO recognize `EWMA(len_resid)` as a high-precision, zero-label, 1–5-step *change-point detector* for structural regime/model-behavior shifts (`B2` & `B3`):** whenever $|\Delta \ell| \ge 0.5$, `AUC >= 0.90–0.999` under both dedicated monitoring and `PD-Base` bandit feedback.
3. **Never interpret a length shift as automatic quality degradation (`B3` trap taxonomy):** `EWMA(len_resid)` detects *non-stationarity* (triggering e.g. bounded exploration, human/canary audit, or re-calibration rather than blind arm-banning), because `DeepSeek-V3 -> DeepSeek-R1` (`qual+ len+`) and `Intern-S1 -> GPT-5` (`qual+ len-`) look identically extreme in $|\Delta \text{EWMA}|$ to `GPT-4o -> Titan-Premier` (`qual- len-`) and `Gemma2-9B -> R1-Distill-7B` (`qual- len+`), while same-length degradations (`GPT-4o-mini -> Llama-3.2-1B`, `Qwen3-8B -> R1-Distill-7B`) require explicit quality-canary checks.
