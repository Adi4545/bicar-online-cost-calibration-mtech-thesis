# D2 Length-Quality Diagnostic Report (Part A — Controlled Contemporaneous Analysis)

**Experiment Script:** [exp_d2_length_quality_signal.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/experiments/exp_d2_length_quality_signal.py)  
**Source Data Table:** [d2_length_quality_controls.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v3/results/d2_length_quality_controls.csv)  
**Scope & Quarantine:** Strictly dev-only (`split_seed=101`): `SPROUT` (`id_test` + `ood_test` RAGBench, $N_{\text{dev}}=9{,}932$, $M=14$), `FusionBench` (50/25/25 dev, $N_{\text{dev}}=1{,}572$, $M=20$), `AutoBench Dev25` ($N_{\text{dev}}=50$, $M=20$), `Frontier` (50/25/25 dev, $N_{\text{dev}}=1{,}076$, $M=10$), and `WinoGrande` (50/25/25 dev, $N_{\text{dev}}=317$, $M=11$). Held-out test partitions were never accessed. All predictors (`PromptFeaturizer`, $\hat{\ell}_{\text{out}}(x,m)$ Ridge on $\log(1+\text{out\_tok})$, and $\hat{Q}(x,m)$ Ridge & HistGBR) were fit strictly on training rows.

---

## Executive Verdict

The raw negative correlation between output token length and answer quality ($\rho_{\text{raw}} \in [-0.333, -0.096]$ across all five benchmarks) is **predominantly a mixture of two confounds rather than a universal model-failure signal**:

1. **Truncation / cap artifacts** inflate negative correlations, most dramatically on `WinoGrande` (`partial_r` drops by **51%**, from $-0.289$ to $-0.142$, after excluding just $2.98\%$ capped rows) and `SPROUT` (`partial_r` drops by **35%**, from $-0.139$ to $-0.090$, after excluding $1.90\%$ capped rows hitting `8192/8196`).
2. **Shared prompt difficulty** explains the majority—and on two benchmarks **100%+**—of the remaining negative residual association. Controlling for leave-one-model-out peer performance ($\bar{q}_{-m}(x)$ and $\overline{\text{len\_resid}}_{-m}(x)$ in **Spec 4**, verified against exact within-prompt Fixed Effects):
   - **SPROUT** flips sign from $-0.090$ ($t=-19.03$) to **$+0.025$** ($t=+6.41$, $p=1.5\times 10^{-10}$; `Exact Prompt FE`: $+0.030$).
   - **AutoBench** flips sign from $-0.087$ ($p=0.034$) to **$+0.064$** ($t=+1.82$, $p=0.075$, non-significant).
   - **FusionBench** shrinks $2.9\times$ from $-0.081$ ($t=-9.09$) to **$-0.028$** ($t=-3.98$, error AUC drops $0.572 \to 0.521$).
   - **Frontier** shrinks $3.5\times$ from $-0.195$ ($t=-12.75$) to **$-0.055$** ($t=-4.00$, error AUC drops $0.699 \to 0.554$).
   - **WinoGrande** shrinks $2.2\times$ from $-0.142$ ($t=-7.07$) to **$-0.065$** ($t=-3.06$, error AUC drops $0.603 \to 0.539$).

**Bottom line for routing (`D2`):** Contemporaneous `len_resid` primarily reflects *unobserved prompt difficulty* shared by all models rather than model-specific overthinking, and its direction reverses across task types (positive in open-ended/math synthesis like `SPROUT OpenHermes` $+0.094$ and `FusionBench math` $+0.089$; negative in constrained MCQ/fact/code-synthesis like `Frontier mmlupro` $-0.106$, `simpleqa` $-0.107$, and `FusionBench mbpp` $-0.119$).

---

## 1. Raw Within-Domain Correlation & Truncation/Cap Diagnosis

### 1.1 Raw Within-Domain `spearman(out_tok, score)` and Cap Sensitivity

Mean per-model within-domain Spearman $\rho(\text{out\_tok}, \text{score})$ across all models and domains, comparing all dev rows against uncapped rows (excluding rows within $\pm 8$ tokens of `out_tok` $\in \{1024, 2048, 4096, 8192, 16384, 32768, 65536\}$ or `in_tok + out_tok` $\in \{8192, 16384, 32768, 65536\}$):

| Dataset | $N_{\text{dev}}$ | $M$ | Capped Cells / Total (%) | Mean Raw Spearman | Mean Uncapped Spearman | Key Cap Mechanism Observed |
|---|---:|---:|---:|---:|---:|---|
| **SPROUT** | 9,932 | 14 | 2,636 / 139,048 (1.90%) | $-0.1736$ | $-0.1583$ | `out_tok == 8196` (8192 + 4 chat tokens) / `8192` |
| **FusionBench** | 1,572 | 20 | 81 / 31,440 (0.26%) | $-0.0959$ | $-0.0949$ | Rare hits near `1024` (`deepseek-r1`: 37, `nemotron-51b`: 12) |
| **AutoBench** | 50 | 20 | 11 / 1,000 (1.10%) | $-0.3333$ | $-0.3342$ | Occasional hits near `1024..32768` (`output_tokens` up to `42,188`) |
| **Frontier** | 1,076 | 10 | 124 / 10,760 (1.15%) | $-0.1919$ | $-0.1833$ | `glm-4.6` hits `65536` (47 rows); `gemini-2.5-flash` hits `65535` |
| **WinoGrande** | 317 | 11 | 104 / 3,487 (2.98%) | $-0.1973$ | $-0.1392$ | `in_tok + out_tok == 8192 / 16384 / 32768` context-window caps |

### 1.2 Models Most Distorted by Generation / Context-Window Caps

| Dataset | Model | Cap Hits | Cap Rate | `p99_out` | `max_out` | `max_tot` | Raw $\rho$ | Uncapped $\rho$ | Shift ($\Delta \rho$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **WinoGrande** | `Intern-S1-mini` | 47 | 14.8% | 32,585.8 | 32,587 | 32,768 | $-0.5438$ | $-0.2332$ | $+0.3107$ |
| **WinoGrande** | `DeepSeek-R1-Distill-Qwen-7B` | 30 | 9.5% | 16,266.0 | 16,269 | 16,384 | $-0.1978$ | $-0.0109$ | $+0.1869$ |
| **WinoGrande** | `Llama-3.1-Nemotron-Nano-8B-v1` | 16 | 5.0% | 8,064.0 | 8,067 | 8,192 | $-0.2121$ | $-0.1227$ | $+0.0894$ |
| **SPROUT** | `wxai-llama-3-1-8b-instruct` | 700 | 7.0% | 8,196.0 | 8,196 | 18,924 | $-0.2334$ | $-0.1584$ | $+0.0750$ |
| **SPROUT** | `wxai-llama-3-2-1b-instruct` | 573 | 5.8% | 8,196.0 | 8,196 | 24,556 | $-0.1518$ | $-0.1082$ | $+0.0436$ |
| **SPROUT** | `wxai-llama-3-2-3b-instruct` | 520 | 5.2% | 8,196.0 | 8,196 | 24,160 | $-0.1755$ | $-0.1368$ | $+0.0386$ |
| **SPROUT** | `wxai-llama-3-1-70b-instruct` | 255 | 2.6% | 8,196.0 | 8,196 | 18,736 | $-0.2313$ | $-0.2071$ | $+0.0242$ |
| **Frontier** | `gemini-2.5-flash` | 12 | 1.1% | 24,486.3 | 65,738 | 68,220 | $-0.2596$ | $-0.2137$ | $+0.0459$ |
| **Frontier** | `glm-4.6` | 55 | 5.1% | 65,536.0 | 65,536 | 78,339 | $-0.3593$ | $-0.3141$ | $+0.0452$ |

Notice how `DeepSeek-R1-Distill-Qwen-7B` on WinoGrande drops from $\rho = -0.198$ to **$\rho = -0.011$** once the $30$ context-truncated `16,384`-token loops are removed: the apparent length-quality correlation was **94% infinite-generation truncation**! Similarly, `Intern-S1-mini` drops from $-0.544$ to $-0.233$, and `wxai-llama-3-1-8b-instruct` on SPROUT drops from $-0.233$ to $-0.158$.

---

## 2. Progressive Control Specifications (`Spec 0` – `Spec 5`)

Standard errors are Liang-Zeger cluster-robust SEs clustered by prompt (`n_clusters` $= N_{\text{dev}}$). Unexpected error AUC evaluates `len_resid` (and controlled `x_perp`) predicting $Y_{\text{true}} = 0$ among rows with $\hat{Q}(x, m) \ge 0.5$ (on continuous `AutoBench`, defined as `qual_resid < -0.10` when $\hat{Q} \ge 0.5$).

### 2.1 Primary Results (`Q_hat` = Ridge)

| Dataset | Spec | $n_{\text{obs}}$ | `partial_r` | $\beta_{\text{std}}$ | $t_{\text{cluster}}$ | $p_{\text{cluster}}$ | Error AUC (`len_resid`) | Error AUC (`x_perp`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SPROUT** | `Spec0_Raw` | 139,048 | $-0.1399$ | $-0.1743$ | $-26.22$ | $1.3\times 10^{-146}$ | $0.5008$ | $0.5279$ |
| | `Spec1_FE` | 139,048 | $-0.1333$ | $-0.1435$ | $-28.00$ | $3.6\times 10^{-166}$ | $0.5934$ | $0.5626$ |
| | `Spec2_PromptControls` | 139,048 | $-0.1389$ | $-0.1518$ | $-29.59$ | $1.7\times 10^{-184}$ | $0.5934$ | $0.5571$ |
| | `Spec3_Uncapped` | 136,412 | $-0.0903$ | $-0.1011$ | $-19.03$ | $2.3\times 10^{-79}$ | $0.5724$ | $0.5471$ |
| | **`Spec4_PeerDifficulty`** | **136,412** | **$+0.0249$** | **$+0.0305$** | **$+6.41$** | **$1.5\times 10^{-10}$** | $0.5724$ | **$0.4905$** |
| | `Spec5_ShuffledControl` | 136,412 | $-0.0065$ | $-0.0063$ | $-2.39$ | $0.0167$ | $0.5287$ | $0.4989$ |
| **FusionBench** | `Spec0_Raw` | 31,440 | $-0.0853$ | $-0.1305$ | $-9.72$ | $1.0\times 10^{-21}$ | $0.5557$ | $0.5690$ |
| | `Spec1_FE` | 31,440 | $-0.0882$ | $-0.0879$ | $-9.65$ | $1.8\times 10^{-21}$ | $0.5749$ | $0.5737$ |
| | `Spec2_PromptControls` | 31,440 | $-0.0822$ | $-0.0818$ | $-9.29$ | $5.1\times 10^{-20}$ | $0.5749$ | $0.5722$ |
| | `Spec3_Uncapped` | 31,359 | $-0.0808$ | $-0.0804$ | $-9.09$ | $2.9\times 10^{-19}$ | $0.5743$ | $0.5717$ |
| | **`Spec4_PeerDifficulty`** | **31,359** | **$-0.0277$** | **$-0.0257$** | **$-3.98$** | **$7.3\times 10^{-5}$** | $0.5743$ | **$0.5211$** |
| | `Spec5_ShuffledControl` | 31,359 | $-0.0065$ | $-0.0056$ | $-1.13$ | $0.257$ | $0.5039$ | $0.5016$ |
| **AutoBench** | `Spec0_Raw` | 1,000 | $-0.1943$ | $-0.2408$ | $-4.38$ | $6.3\times 10^{-5}$ | $0.5553$ | $0.5915$ |
| | `Spec1_FE` | 1,000 | $-0.1111$ | $-0.1129$ | $-2.62$ | $0.0116$ | $0.5448$ | $0.5665$ |
| | `Spec2_PromptControls` | 1,000 | $-0.0866$ | $-0.0989$ | $-2.22$ | $0.0308$ | $0.5448$ | $0.5606$ |
| | `Spec3_Uncapped` | 989 | $-0.0869$ | $-0.0995$ | $-2.19$ | $0.0337$ | $0.5447$ | $0.5601$ |
| | **`Spec4_PeerDifficulty`** | **989** | **$+0.0643$** | **$+0.0822$** | **$+1.82$** | **$0.0753$** | $0.5447$ | **$0.4573$** |
| | `Spec5_ShuffledControl` | 989 | $-0.0216$ | $-0.0203$ | $-0.68$ | $0.498$ | $0.4969$ | $0.5237$ |
| **Frontier** | `Spec0_Raw` | 10,760 | $-0.1912$ | $-0.2627$ | $-11.44$ | $1.2\times 10^{-28}$ | $0.5991$ | $0.6585$ |
| | `Spec1_FE` | 10,760 | $-0.1896$ | $-0.1889$ | $-12.26$ | $2.0\times 10^{-32}$ | $0.6965$ | $0.6981$ |
| | `Spec2_PromptControls` | 10,760 | $-0.2099$ | $-0.2079$ | $-14.08$ | $1.8\times 10^{-41}$ | $0.6965$ | $0.7028$ |
| | `Spec3_Uncapped` | 10,636 | $-0.1953$ | $-0.1937$ | $-12.75$ | $8.8\times 10^{-35}$ | $0.6927$ | $0.6993$ |
| | **`Spec4_PeerDifficulty`** | **10,636** | **$-0.0553$** | **$-0.0549$** | **$-4.00$** | **$6.7\times 10^{-5}$** | $0.6927$ | **$0.5537$** |
| | `Spec5_ShuffledControl` | 10,636 | $+0.0004$ | $+0.0003$ | $+0.04$ | $0.968$ | $0.5064$ | $0.5056$ |
| **WinoGrande** | `Spec0_Raw` | 3,487 | $-0.2892$ | $-0.4107$ | $-22.37$ | $4.4\times 10^{-67}$ | $0.5285$ | $0.6478$ |
| | `Spec1_FE` | 3,487 | $-0.3029$ | $-0.3033$ | $-23.87$ | $1.1\times 10^{-72}$ | $0.6511$ | $0.6473$ |
| | `Spec2_PromptControls` | 3,487 | $-0.2891$ | $-0.2909$ | $-22.10$ | $4.3\times 10^{-66}$ | $0.6511$ | $0.6447$ |
| | `Spec3_Uncapped` | 3,383 | $-0.1423$ | $-0.1590$ | $-7.07$ | $1.0\times 10^{-11}$ | $0.6142$ | $0.6025$ |
| | **`Spec4_PeerDifficulty`** | **3,383** | **$-0.0653$** | **$-0.0685$** | **$-3.06$** | **$0.0024$** | $0.6142$ | **$0.5386$** |
| | `Spec5_ShuffledControl` | 3,383 | $+0.0369$ | $+0.0350$ | $+2.38$ | $0.0181$ | $0.5099$ | $0.4933$ |

### 2.2 Sensitivity to Non-Linear `Q_hat` (`HistGBR`) and Exact Prompt FE Verification

Replacing linear `Ridge` $\hat{Q}(x,m)$ with non-linear `HistGBR` $\hat{Q}(x,m)$ yields virtually identical results across every benchmark (`Spec4` `partial_r`):
- `SPROUT`: $+0.0257$ ($t=+6.65$) vs Ridge $+0.0249$ ($t=+6.41$)
- `FusionBench`: $-0.0261$ ($t=-3.74$) vs Ridge $-0.0277$ ($t=-3.98$)
- `AutoBench`: $+0.0605$ ($p=0.103$) vs Ridge $+0.0643$ ($p=0.075$)
- `Frontier`: $-0.0568$ ($t=-4.12$) vs Ridge $-0.0553$ ($t=-4.00$)
- `WinoGrande`: $-0.0655$ ($t=-3.08$) vs Ridge $-0.0653$ ($t=-3.06$)

Direct verification with exact within-prompt Fixed Effects (demeaning both `qual_resid` and `len_resid` by prompt ID + Model FE on uncapped rows) confirms that `Spec4` is not a proxy artifact: `SPROUT` $+0.0297$ ($t=+7.47$), `FusionBench` $-0.0257$ ($t=-3.64$), `AutoBench` $+0.0816$ ($t=+2.31$), `Frontier` $-0.0532$ ($t=-3.74$), `WinoGrande` $-0.0625$ ($t=-2.89$).

### 2.3 AutoBench Visible vs. Reasoning Token Decomposition

On `AutoBench Dev25` (`output_tokens` and `reasoning_tokens` correlate at $r=0.973$, with $401/4020$ zero-reasoning rows):

| Token Component | `Spec1_FE` $r$ | `Spec3_Uncapped` $r$ ($t$) | `Spec4_PeerDifficulty` $r$ ($t$, $p$) | Error AUC (`x_perp`, `Spec4`) |
|---|---:|---:|---:|---:|
| `output_tokens` (total reported) | $-0.1111$ | $-0.0869$ ($-2.19$) | $+0.0643$ ($+1.82$, $p=0.075$) | $0.4573$ |
| `reasoning_tokens` (hidden CoT) | $-0.0579$ | $-0.0302$ ($-0.72$) | $+0.0569$ ($+1.45$, $p=0.154$) | $0.4738$ |
| `visible_tokens` ($\max(\text{out}-\text{reas}, 0)$) | $-0.0733$ | $-0.0551$ ($-1.30$) | $+0.0025$ ($+0.06$, $p=0.952$) | $0.4657$ |

Neither hidden reasoning tokens nor visible output tokens carry a statistically significant negative model-specific signal once prompt difficulty is controlled (`Spec4` $p \ge 0.075$).

---

## 3. Domain & Task Heterogeneity

Controlled within-domain effects (`Spec0_Raw` vs `Spec3_Uncapped` vs `Spec4_PeerDifficulty` for domains with $N_{\text{dev}} \ge 20$ prompts) expose why a single global length-penalty rule is structurally invalid:

### 3.1 Domains Where Longer Answers Signify BETTER Reasoning/Quality (`Spec4 > 0`)

| Dataset | Domain | $N_{\text{dev}}$ | `Spec0` $r$ | `Spec3` $r$ | `Spec4` $r$ | $t_{\text{cluster}}$ | $p_{\text{cluster}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **SPROUT** | `OpenHermes` | 3,681 | $+0.023$ | $-0.016$ | **$+0.094$** | $+11.24$ | $7.7\times 10^{-29}$ |
| **SPROUT** | `RAGBench` | 1,662 | $-0.145$ | $-0.068$ | **$+0.048$** | $+4.63$ | $4.0\times 10^{-6}$ |
| **FusionBench** | `math` | 114 | $-0.018$ | $+0.034$ | **$+0.089$** | $+3.50$ | $6.8\times 10^{-4}$ |
| **Frontier** | `hle` | 120 | $+0.046$ | $+0.059$ | $+0.060$ | $+1.93$ | $0.0559$ |
| **FusionBench** | `gsm8k` | 125 | $-0.044$ | $-0.019$ | $+0.050$ | $+1.78$ | $0.0777$ |
| **FusionBench** | `natural_qa` | 108 | $-0.063$ | $-0.050$ | $+0.048$ | $+1.97$ | $0.0511$ |

### 3.2 Domains Where Apparent Negative Correlation Is Purely Prompt Difficulty (`Spec4 ~ 0`)

| Dataset | Domain | $N_{\text{dev}}$ | `Spec0` $r$ | `Spec3` $r$ | `Spec4` $r$ | $t_{\text{cluster}}$ | $p_{\text{cluster}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **SPROUT** | `MATH` | 1,980 | $-0.375$ | $-0.207$ | **$+0.003$** | $+0.34$ | $0.734$ |
| **SPROUT** | `MMLU-Pro` | 2,356 | $-0.146$ | $-0.094$ | **$+0.002$** | $+0.38$ | $0.703$ |
| **Frontier** | `arc-agi` | 101 | $-0.210$ | $-0.116$ | $+0.045$ | $+1.36$ | $0.176$ |
| **FusionBench** | `squad` | 134 | $-0.132$ | $-0.133$ | $+0.026$ | $+1.11$ | $0.271$ |
| **SPROUT** | `GPQA` | 99 | $-0.061$ | $-0.023$ | $+0.013$ | $+0.45$ | $0.656$ |
| **FusionBench** | `trivia_qa` | 116 | $+0.009$ | $+0.047$ | $-0.001$ | $-0.03$ | $0.977$ |

*(Note: on `Frontier arc-agi`, `AUC4` on the high-confidence slice $\hat{Q}\ge 0.5$ is $0.852$ over only $n=133$ cells [$54$ errors] out of $975$, driven by high-confidence models failing on long grids, while across all $975$ observations `Spec4` is $+0.045$ NS.)*

### 3.3 Domains Where Longer Answers Genuinely Signal Model-Specific Overthinking/Failure (`Spec4 < 0`)

| Dataset | Domain | $N_{\text{dev}}$ | `Spec0` $r$ | `Spec3` $r$ | `Spec4` $r$ | $t_{\text{cluster}}$ | $p_{\text{cluster}}$ | Error AUC (`Spec4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FusionBench** | `mbpp` | 84 | $-0.363$ | $-0.345$ | **$-0.119$** | $-3.82$ | $2.6\times 10^{-4}$ | $0.543$ |
| **Frontier** | `simpleqa` | 116 | $-0.080$ | $-0.099$ | **$-0.107$** | $-3.31$ | $0.0013$ | **$0.613$** |
| **Frontier** | `mmlupro` | 729 | $-0.242$ | $-0.267$ | **$-0.106$** | $-5.53$ | $4.5\times 10^{-8}$ | $0.534$ |
| **FusionBench** | `gpqa` | 113 | $-0.124$ | $-0.084$ | **$-0.087$** | $-3.53$ | $6.0\times 10^{-4}$ | $0.523$ |
| **FusionBench** | `commonsense_qa` | 127 | $-0.104$ | $-0.106$ | **$-0.082$** | $-3.06$ | $0.0027$ | $0.513$ |
| **FusionBench** | `arc_challenge` | 124 | $-0.084$ | $-0.089$ | **$-0.078$** | $-3.36$ | $0.0010$ | $0.560$ |
| **FusionBench** | `boolq` | 125 | $-0.122$ | $-0.127$ | **$-0.071$** | $-2.48$ | $0.0144$ | $0.539$ |
| **WinoGrande** | `winogrande` | 317 | $-0.289$ | $-0.142$ | **$-0.065$** | $-3.06$ | $0.0024$ | $0.539$ |

**Interpretation:** Model-specific excess length (`Spec4 < 0`) reflects genuine failure only on tasks where concise, decisive answers are expected (`simpleqa` factual lookup where hedging/hallucination inflates length, `mbpp` code loops, and multiple-choice tasks like `mmlupro`, `arc_challenge`, `winogrande`), and even there the controlled model-specific effect size is small ($|\beta_{\text{std}}| \approx 0.06\text{--}0.12$, controlled error AUC $\approx 0.52\text{--}0.61$). In open-ended generation (`OpenHermes`) and hard synthesis (`math`, `RAGBench`), relative length correlates **positively** with quality once prompt difficulty is controlled.
