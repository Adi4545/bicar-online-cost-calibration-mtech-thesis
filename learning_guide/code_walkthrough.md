# Online Cost Calibration Code Walkthrough & 5-Minute Live Demo Playbook

> **Purpose:** This guide traces the production codebase in `src/` and `rescue/` from raw Parquet files to statistical tests and theorem verification, using **exact `[OBSERVED]` execution traces** on two real prompts (`SPROUT-o3mini / RAGBench` and `RouterBench-0shot / Chinese-Eval`), explaining **why every single safety guard line exists**, and concluding with a **5-minute live viva demo script**.

---

## 1. End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    A["loaders.py\n(Parquet → Dedup → LODO)"] --> B["featurizer.py\n(10 Surface + 48 SVD → bicar_ctx 18)"]
    B --> C["predictors.py\n(Ridge / HistGBR q_hat + Log-Cost Duan c_hat)"]
    C --> D["policies.py\n(StreamBatch + LP Oracle + Base Pacers)"]
    D --> E["bicar.py & baselines.py\n(EWMA-PM, BiCaR-Shared, BiCaR-Hier-Clip)"]
    E --> F["metrics.py\n(Clustered Wilcoxon + Holm + Bootstrap CI)"]
    E -. Verified by .-> G["hijacking_theory.py\n(40k MC Theory Checks)"]
```

---

## 2. Real-Prompt End-to-End Execution Traces (`[OBSERVED]`)

Every tensor shape, feature value, predicted cost, realized bill, and policy metric below was extracted directly via read-only Python execution on the actual verified Parquet datasets (`split_seed=101`, frozen hyperparameters from [`state/experimental_protocol.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/state/experimental_protocol.json#L11-L30), `T=1500`, `pi_ood=0.40`, `b_frac=0.20`, `stream_seed=0`).

### 2.1 Real Prompt #1 — `SPROUT-o3mini` Held-Out OOD Domain `RAGBench` (`covidqa`)

- **Loader Output (`load_sprout_o3mini()` + `make_lodo_splits(ds, "RAGBench", seed=101)`):**
  - Clean deduplicated dataset: `N = 43,012` prompts (`276` duplicates dropped from `43,288` raw rows; `0` NaNs), `M = 14` LLMs.
  - Disjoint LODO split sizes: `id_train = 24,810`, `id_val = 8,270`, `id_test = 8,270`, `ood_test = 1,662` (`0` overlapping SHA-256 prompt hashes).
  - Cheapest fallback anchor (`pred.cheapest_idx = 10`): `wxai-llama-3-2-3b-instruct`.
  - Train-only Duan smearing factors across 14 LLMs: `min = 1.0485`, `median = 1.1709`, `max = 1.6930`.
- **Featurizer Output Shapes (`ood_test`):**
  - `dense`: `(1662, 58)` (`10` surface + `48` SVD, standardized & clipped to `[-5, 5]`)
  - `bicar_ctx`: `(1662, 18)` (`10` surface + top-`8` SVD, fed as `X_ctx` to `run_bicar_policy`)
  - `svd_unit`: `(1662, 48)` (L2-normalized for cosine k-NN OOD)
  - `sparse`: `(1662, 10010)` (`10,000` TF-IDF + `0.25 * 10` surface)
  - `surface_raw`: `(1662, 10)`
- **Selected Real Prompt (`global_idx=16`, `local_ood_idx=0`, `subdataset=rungalileo/ragbench/covidqa`, `hash=b64c9b9fbe55d793...`):**
  - Length: **`3,077` chars**, **`460` words** — Preview: `'Use the following pieces of context to answer the question.\n\nTitle: RNAi Therapeutic Platforms for Lung Diseases\nPassage: actuation and inhalation coordination...'`

| Col | Feature Name | `surface_raw` `[OBSERVED]` | `bicar_ctx` (Standardized & Clipped) | Physical Meaning on This Prompt |
| :---: | :--- | ---: | ---: | :--- |
| `0` | `log1p(char_len)` | `8.032035` | **`+2.450682`** | Much longer than ID prompts (`+2.45 sigma`) |
| `1` | `log1p(word_count)` | `6.133398` | **`+2.357726`** | Long multi-paragraph medical passage |
| `2` | `log1p(newlines)` | `2.944439` | **`+1.419880`** | Structured RAG context blocks |
| **`3`** | **`non_ascii_ratio`** (`pm_cols=(3,)`) | `0.000000` | `-0.208060` | Pure English ASCII text |
| `4` | `digit_ratio` | `0.000000` | `-0.698661` | No numeric tables |
| `5` | `log1p(qmarks)` | `0.693147` | `+0.627716` | Contains 1 explicit question (`ln(2)`) |
| `6–8` | `code` / `math` / `mcq` markers | `0.0 / 0.0 / 0.0` | `-0.233 / -0.628 / -0.660` | Non-code, non-math, non-MCQ |
| `9` | `avg_chars_per_word` | `6.689130` | `+0.256171` | Biomedical vocabulary |
| `10–17` | Top-8 TF-IDF SVD (`ctx[10:18]`) | — | `[+0.031, +0.627, -0.336, -1.914, +0.590, +0.275, -0.043, -0.479]` | Semantic context coordinates |

- **Ex-Ante Predicted vs. Realized Values on This Exact Prompt (Selected Models Showing `4.93x` Cross-Model Spread!):**

| Idx | Model | $\hat{q}_m$ | $q_m$ | $\hat{c}_m$ (USD) | $c_m$ (USD) | Billing Ratio $\rho_m = c_m/\hat{c}_m$ | Log-Residual $\ln \rho_m$ |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `[4]` | `openai-o3-mini` | `0.8317` | `1.0000` | `$0.010530` | `$0.001485` | **`0.141x`** | `-1.9588` |
| `[3]` | `openai-gpt-4o-mini` | `0.6854` | `1.0000` | `$0.000626` | `$0.000114` | `0.183x` | `-1.6999` |
| `[2]` | `openai-gpt-4o` | `0.7547` | `1.0000` | `$0.007182` | `$0.001798` | `0.250x` | `-1.3852` |
| `[10]` | `wxai-llama-3-2-3b-instruct` (cheapest) | `0.5460` | `1.0000` | `$0.000122` | `$0.000043` | `0.352x` | `-1.0445` |
| `[0]` | `aws-claude-3-5-sonnet-v1` | `0.7282` | `1.0000` | `$0.011469` | `$0.004692` | `0.409x` | `-0.8938` |
| `[12]` | `wxai-llama-3-405b-instruct` | `0.7194` | `1.0000` | `$0.004163` | `$0.002632` | `0.632x` | `-0.4584` |
| `[11]` | `wxai-llama-3-3-70b-instruct` | `0.7503` | `1.0000` | `$0.000989` | `$0.000688` | **`0.695x`** | `-0.3633` |

  *Why did $\rho_m$ span `0.141x` to `0.695x` (`4.93x` spread) on ONE prompt?* Because `RAGBench` has long input context (`3,077` chars) but short factual answers—so `o3-mini` generated far fewer reasoning tokens than on ID prompts (`MATH`/`MMLU-Pro`), while Llama-3.3-70B's bill stayed closer to linear input scaling!
- **`run_bicar_policy` 1,500-Step Mixed Stream Trace (`b = $0.001158`, `lam0 = 32.85`, `seed = 0`):**
  - **Bit-identity check** (`run_online_policy("pd_base")` vs. `run_bicar_policy(mode="none")`): **`True`** (exact `0.0` difference across all 1,500 choices!).
  - `PD-Base`: `Q = 0.8817` (`ID = 0.8556`, `OOD = 0.9210`), `BR = 0.9990`, `raw_logMAE = 0.5862`.
  - `BiCaR-Hier`: `Q = 0.8816` (`ID = 0.8583` `[+0.27 pp ID]`, `OOD = 0.9165`), `BR = 1.0004`, **`cal_logMAE = 0.4886`** (`-16.6%` log-cost error), **`max_||w_sh|| = 0.4093`** (vs. Proposition 4 envelope `265.46`).
  - Learned weights (`w_sh_final[:6] = [-0.1314, -0.0653, -0.0473, +0.0415, -0.0681, -0.0692]`; top per-model intercepts: `llama-3-2-3b`: `[-0.3877, -0.1060]`, `gpt-4o-mini`: `[-0.2423, -0.0208]`, `llama-3-1-70b`: `[-0.2290, +0.0415]`).
  - On our exact prompt (which appeared at `t = 231`), both policies selected `[11] wxai-llama-3-3-70b-instruct` (`q = 1.00`, `c = $0.000688`).

---

### 2.2 Real Prompt #2 — `RouterBench-0shot` Held-Out OOD Domain `Chinese-Eval` (`Chinese_character_riddles`)

This prompt is the **textbook showcase** for `col 3: non_ascii_ratio`, `[-5, 5]` feature clipping, `clip_y = 3.0`, and CJK UTF-8 tokenizer inflation!

- **Loader Output (`load_routerbench("0shot")` + `make_lodo_splits(ds, "Chinese-Eval", seed=101)`):**
  - Clean deduplicated dataset: `N = 36,481` prompts (`16` duplicates dropped from `36,497` raw rows; `0` NaNs), `M = 11` LLMs.
  - Disjoint LODO split sizes: `id_train = 21,419`, `id_val = 7,140`, `id_test = 7,140`, `ood_test = 782`.
  - Cheapest fallback anchor (`pred.cheapest_idx = 8`): `mistralai/mistral-7b-chat`; Duan smearing factors: `1.0108 / 1.0167 / 1.0296`.
- **Selected Real Prompt (`global_idx=0`, `local_ood_idx=0`, `sample_id=Chinese_character_riddles.dev.0`, `hash=eee47de69f817cd5...`):**
  - Length: **`107` chars**, **`2` whitespace-delimited words** (Chinese text has no spaces!).
  - Exact text: `"['猜字谜，根据我给的描述猜出一个字(请从汉字的字形、发音、意义以及字的拆分组合等角度考虑)。首先提供你的推理，然后提供用英文方括号括[]起来的最终答案。', '古字刚分开，豆字挤进来，你先别生气，看后笑开怀。']"`

| Col | Feature Name | `surface_raw` `[OBSERVED]` | `bicar_ctx` (Standardized & Clipped) | Why Every Safety Clip Fires Here! |
| :---: | :--- | ---: | ---: | :--- |
| `0` | `log1p(char_len)` | `4.682131` | `-2.808029` | Looks tiny in raw characters! |
| `1` | `log1p(word_count)` | `1.098612` | **`-5.000000`** | **Hits `-5.0` safety clip** (only 2 space-separated tokens!) |
| `2` | `log1p(newlines)` | `0.000000` | `0.000000` | Zero newlines |
| **`3`** | **`non_ascii_ratio`** (`pm_cols=(3,)`) | **`0.887850`** | **`+5.000000`** | **Hits `+5.0` safety clip** (`88.8%` CJK characters -> alerts `BiCaR`!) |
| `4–8` | `digit` / `qmark` / `code` / `math` / `mcq` | all `0.000000` | `-0.625 / -0.823 / -0.180 / -4.065 / -0.075` | Zero ASCII markers |
| `9` | `avg_chars_per_word` | **`53.500000`** | **`+5.000000`** | **Hits `+5.0` safety clip** (`107 / 2 = 53.5` chars/word!) |
| `10–17` | Top-8 TF-IDF SVD (`ctx[10:18]`) | — | `[-0.706, -1.123, +0.130, +0.230, -0.052, -0.111, -0.095, -0.040]` | Unseen CJK vocabulary falls near zero TF-IDF |

- **Ex-Ante Predicted vs. Realized Values on This Exact Prompt (Up to `28.2x` Cost Underestimation!):**

| Idx | Model | $\hat{q}_m$ | $q_m$ | $\hat{c}_m$ (USD) | $c_m$ (USD) | Billing Ratio $\rho_m$ | Raw $\ln \rho_m$ | Clipped `y_r` (`±3.0`) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `[1]` | `claude-instant-v1` | `0.6238` | `0.0000` | `$0.000025` | `$0.000099` | **`3.984x`** | `+1.3822` | `+1.3822` |
| `[9]` | `mistralai/mixtral-8x7b-chat` | `0.9092` | `0.0000` | `$0.000016` | `$0.000166` | `10.668x` | `+2.3673` | `+2.3673` |
| `[8]` | `mistralai/mistral-7b-chat` | `0.5489` | `0.0000` | `$0.000005` | `$0.000062` | `13.179x` | `+2.5786` | `+2.5786` |
| `[2]` | `claude-v1` | `0.7975` | `0.0000` | `$0.000264` | `$0.004904` | `18.590x` | `+2.9226` | `+2.9226` |
| `[4]` | `gpt-3.5-turbo-1106` | `0.6699` | `0.0000` | `$0.000025` | `$0.000527` | `21.331x` | `+3.0601` | **`+3.0000`** |
| `[3]` | `claude-v2` | `0.6565` | `0.0000` | `$0.000254` | `$0.006488` | `25.565x` | `+3.2412` | **`+3.0000`** |
| `[5]` | `gpt-4-1106-preview` | `0.7658` | `0.0000` | `$0.000345` | `$0.009730` | **`28.215x`** | `+3.3398` | **`+3.0000`** |

  *Look at the `7.08x` cross-model spread (`3.984x` on `claude-instant-v1` vs. `28.215x` on `gpt-4-1106-preview`) on ONE SINGLE PROMPT!* Without `[-5, 5]` clipping on `non_ascii_ratio` (whose ID std is tiny, so raw z-score would exceed `+100`!) and without `clip_y = 3.0`, any naive linear online learner would explode!
- **`run_bicar_policy` 1,500-Step Mixed Stream Trace (`b = $0.000701`, `lam0 = 72.32`, `seed = 0`):**
  - **Bit-identity check:** **`True`**!
  - `PD-Base`: `Q = 0.5868` (`ID = 0.7499`, `OOD = 0.3421`), `BR = 0.9927`, `raw_logMAE = 0.5479`.
  - **`BiCaR-Hier`:** **`Q = 0.5926` (`+0.58 pp` overall, `+2.00 pp` OOD!)**, `BR = 0.9973`, **`cal_logMAE = 0.2269`** (**`58.6%` error reduction!**), **`max_||w_sh|| = 0.3254`**.
  - **Crucial Indexing Catch for Viva!** Look at `w_sh_final[:6] = [+0.0124, +0.0032, -0.1119, 0.0000, +0.1099, +0.0254]`. Because `psi[0] = 1.0` (the intercept), `X_ctx[:, col]` shifts by `+1`: `w_sh[3]` (`0.0000`) is `col 2` (`log1p(newlines)`, always 0 on this fold!), while **`w_sh[4]` (`+0.1099`)** is **`col 3` (`non_ascii_ratio`)**! Meanwhile `w_m_final` (`[intercept, non_ascii_slope]`) learns distinct per-model CJK slopes (`mixtral-8x7b`: `[-0.0038, +0.1559]` vs. `gpt-4`: `[-0.1049, -0.1478]`).

---

## 3. Module-by-Module Deep Walkthrough (With Exact Line Ranges & Why Every Safety Line Exists)

### Module 1: [`src/data/loaders.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/data/loaders.py) (Lines 1–235)
- **`RoutingDataset` (`L16–L57`):** Canonical immutable container separating ex-ante text (`prompts`) from ground-truth evaluation matrices (`Q` in `[0, 1]`, `C >= 0`) and carrying `audit_info` so every dropped row is transparently counted.
- **Finite & Non-Negative Filtering (`L79–L83`, `L133–L137`):** Drops any row with `NaN`/`inf` scores or negative costs *before* deduplication. On `RouterBench 5-shot`, this cleanly catches and removes all `28` broken `ARC-Challenge` NaN-split rows (`14` duplicate `sample_id`s).
- **Why `drop_duplicates(subset=["prompt_hash"], keep="first")` Exists (`L86–L89`, `L140–L143`):** Direct EDA proved SPROUT's official HuggingFace splits contain `276` duplicate prompts—leaking `53` hashes across `train ∩ val`, `51` across `train ∩ test`, and `10` across `val ∩ test`! Deduplicating by SHA-256 `prompt_hash` before splitting eliminates memorization leakage completely.
- **Why `make_lodo_splits` Groups by `prompt_hash` + Hard Runtime Asserts (`L181–L235`):** Splits `~ood_mask` unique hashes `60/20/20` into `id_train / id_val / id_test`, strips any OOD prompt whose hash ever appeared in ID (`L216`), and executes hard assertions (`L227–L228`) guaranteeing **zero** pairwise hash overlap across all 4 splits.

### Module 2: [`src/features/featurizer.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/features/featurizer.py) (Lines 1–122)
- **Strict Train-Only Fit (`L58–L82`):** `TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True, min_df=2, max_df=0.98)`, `TruncatedSVD(n_components=48)`, `surf_scaler`, and `dense_scaler` are fit **exclusively** on `id_train`. All `transform_*` methods (`L84–L122`) assert `self._fitted` and apply frozen transforms—zero transductive leakage.
- **Why `np.clip(..., -5.0, 5.0)` Exists (`L69`, `L89`, `L110`):** Two critical reasons!
  1. **Outlier safety on OOD shifts:** As observed on `Chinese_character_riddles.dev.0`, an ID-standardized `non_ascii_ratio` on CJK text would otherwise explode past `+100` (since ID prompts are nearly 100% ASCII with tiny $\sigma$!), wrecking linear predictors.
  2. **Proposition 4 bounded-context precondition:** Clipping every entry to `[-5, 5]` deterministically enforces $\|\psi_t\|_2 \le R_{\text{sh}} = \sqrt{1 + 18 \cdot 25} = \sqrt{451}$ and $\|\psi_{m,t}\|_2 \le R_m = \sqrt{1 + 25} = \sqrt{26}$, making Proposition 4's analytical condition-number and weight-norm bounds exact!
- **Why `bicar_ctx = X_dense[:, :ctx_k]` Exists (`L70–L71`, `L111–L112`):** Slices the first `18` columns (`10` surface cues + top-`8` SVD), guaranteeing column `3` is **always** standardized `non_ascii_ratio` (aligned with `pm_cols=(3,)` in `bicar.py`) while keeping $p = 19$ tiny for fast online convergence within $T = 1{,}500$ queries.

### Module 3: [`src/models/predictors.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py) (Lines 1–145)
- **Why Log-Cost Regression + Clipped Duan Smearing Exists (`L96–L102`, `L127–L132`):**
  1. LLM costs span `2–3` orders of magnitude and are strictly positive; regressing directly on raw dollars $c$ produces negative predictions on short prompts and lets `$0.05` outliers dominate squared loss. Regressing on $\ln(c + 10^{-7})$ ensures strictly positive costs and relative-error fitting.
  2. **Duan's smearing (`L102`):** Because $\exp(\cdot)$ is strictly convex, Jensen's inequality implies $\mathbb{E}[e^{\log c}] > e^{\mathbb{E}[\log c]}$; without smearing, $\exp(\widehat{\log c})$ systematically underpredicts mean dollar cost. Multiplying by `np.clip(np.mean(np.exp(np.clip(resid, -3.0, 3.0)), axis=0), 0.5, 3.0)` restores unbiased level expectation while clipping protects against heavy-tailed training outliers.
  3. **Structural zero-leakage signature (`L123`):** `predict_cost(self, feats, ucb_kappa=0.0)` accepts **no** cost matrix argument—making realized test-cost leakage syntactically impossible.
- **Bootstrap Ensemble (`L105–L112`, `L134–L145`):** Fits `n_ensemble=5` Ridge models on bootstrap resamples of `id_train` strictly to compute epistemic uncertainty `ens_std` for the `OSPR` ablation baseline.

### Module 4: [`src/routing/policies.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/policies.py) (Lines 1–443)
- **Reproducible Stream Simulator (`StreamBatch` `L11–L25`, `build_stream` `L27–L132`):** Generates exact deterministic streams across 5 arrival schedules (`id_only`, `mixed_uniform`, `ood_front_burst`, `ood_mid_burst`, `alternating_bursts`).
- **Exact 1D Dual LP Oracle (`solve_offline_lp_oracle`, `L135–L175`):** Implements Proposition 1 via boundary checks (`b <= min_possible_cost` and `b >= max_q_cost`), a 120-point log-$\lambda$ coarse bracket (`L162–L166`), and bounded Brent minimization (`L167`), verified to `< 1e-4` against `scipy.optimize.linprog` (`HiGHS`) in [`tests/test_ospr_suite.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/tests/test_ospr_suite.py#L91-L105).
- **Val-Only Static Calibration (`calibrate_static_lambda`, `L178–L214`):** 45-step bisection strictly on `id_val` (`Qh_va, Ch_va, C_va`) using the monotonicity of spend in $\lambda$ (Proposition 2 Step 1) to find $\lambda_{\text{init}}$.
- **Why Dimensionless `scale_b` & `lam_max = 100.0 / scale_b` Exist (`L306–L307`, `L400`):** SPROUT's median budget is `~$0.001` while AutoBench's is `~$0.02`. Because $\lambda$ has units `quality / $` and `c_t - b` has units `$`, dividing the update by `scale_b ** 2` (`(eta / scale_b) * ((c_t - target_b) / scale_b)`) makes $\eta$ **100% scale-invariant** across datasets!
- **Why the Hard Pathwise Reserve Guard & `1.15x` Affordability Mask Exist (`L341–L349`, `L375–L380`):** Guarantees hard-budget safety: if remaining budget `rem_budget` drops to `(rem_steps - 1) * c_fallback + 0.5 * c_fallback`, the router forces `cheapest_idx` so it can serve all remaining prompts without blowing the total horizon cap `B = T * target_b`. Before that, the `1.15 * max_affordable` mask prevents a single catastrophic model call from bankrupting the rest of the stream.
- **Quarantined Diagnostic Upper Bounds (`L294–L295`, `L320`, `L358–L362`, `L391–L395`):** `use_realized_cost_leakage` (`TrueC-PD`) and `online_label_oracle` (`Naive-Greedy-Label-PD`) default to `False` and exist solely for regret-waterfall upper-bound diagnostics.

### Module 5: [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py) (Lines 1–269)
- **Fast Deterministic Surface Extractor (`extract_fast_prompt_meta`, `L18–L63`):** Computes 10 structural prompt cues at ~15k prompts/sec on CPU. Notice line `42`: `non_ascii = L - len(s.encode("ascii", "ignore"))` uses C-level UTF-8 stripping (`~100x` faster than a Python character loop!).
- **Why `mode="none"` Guarantees Exact Bit-Identity (`L165–L166`, `L217`, `L230–L241`):** When `mode="none"`, `c_eff = stream.C_hat[t]` directly, the Bounded-Gram update block is skipped (`elif mode != "none"`), and the dual update lines `L231–L241` are **character-for-character identical** to `run_online_policy` (`policies.py:L398–L411`). Unit test `test_bicar_none_mode_bit_identical_to_base_pacers` verifies zero-bit difference across all three pacers (`pd_base`, `ema`, `pathwise`), guaranteeing 100% apples-to-apples ablation!
- **Why `clip_y = 3.0` and `clip_corr = [-2.2, 2.5]` Exist (`L81–L83`, `L170`, `L198`):**
  - `y_r = np.clip(y_raw, -3.0, 3.0)` enforces Proposition 4's bounded-residual assumption $|y_t| \le B_y = 3.0$ (capping extreme `>20x` single-query outliers like `Chinese_character_riddles.dev.0`'s `28.2x` on GPT-4).
  - `tot_corr = np.clip(sh_corr + mod_corr, -2.2, 2.5)` prevents `np.exp(tot_corr)` from overflowing or collapsing `c_eff` outside `[0.11x, 12.18x]`.
- **Why `resolve_every = 5` (and `t < 20`) Exists (`L222–L223`):** Solving the $19 \times 19$ shared SPD system `(A_sh + I_sh) w_sh = b_sh` every step costs only `~4,500` FLOPs, and amortizing it to every 5 steps after the first 20 rapid-adaptation warmup steps cuts shared linear-algebra work by **`5x`** (`< 2,000` FLOPs/query total!) while still updating `A_sh, b_sh` on every step and solving the tiny $2 \times 2$ per-model system `w_m[m_t]` on **every single step** (`L228`, `< 15` FLOPs) for instant single-model API price-shock detection!
- **Why `unbounded_rls` Mode Exists (`L121–L123`, `L202–L216`):** Deliberately implements textbook forgetting-factor RLS (`P_rls_sh /= gamma_sh`, `P_rls_m[m_t] /= gamma_m`) as a controlled scientific ablation proving Proposition 4 empirically on real streams.

### Module 6: [`src/evaluation/metrics.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/evaluation/metrics.py) (Lines 1–101)
- **`paired_bootstrap_ci` (`L10–L30`):** Resamples paired differences $d_i = x_i - y_i$ (`2,000` resamples, fixed `seed=42`) to obtain nonparametric 95% confidence intervals without Gaussian assumptions.
- **`paired_wilcoxon_test` (`L33–L76`):** Filters exact zero ties (`abs(d) > 1e-12`, `L48`) to prevent `scipy.stats.wilcoxon` edge-case warnings, computes exact signed-rank p-value, signed rank-biserial correlation $r_b = (W^+ - W^-)/(W^+ + W^-) \in [-1, 1]$ (`L56–L59`), paired Cohen's $d_z = \bar{d}/s_d$ (`L61–L62`), and exact win/loss/tie rates (`L73–L75`).
- **`holm_bonferroni` (`L79–L91`):** Step-down family-wise error rate control multiplying sorted $p_{(k)}$ by $(m - k)$ and enforcing monotonicity via `running_max` (`L89`) while restoring original hypothesis order.
- **`auroc_ood` (`L94–L101`):** Exact OOD detection AUROC via Mann-Whitney $U / (n_{\text{id}} n_{\text{ood}})$.

### Module 7: [`src/theory/hijacking_theory.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/theory/hijacking_theory.py) (Lines 1–122)
- **`verify_bicar_theorems_numerically(seed=42, n_mc=40000)` (`L41–L122`):** Self-contained Monte Carlo proof verifier testing a 3-model portfolio across `20k ID + 20k OOD` queries:
  - `L74–L78`: Verifies Observation 1 (`uniform_kkt_gap = 0.0`, `lambda_scale_ratio = 3.0` under $\rho \equiv 3$).
  - `L79–L87`: Verifies Theorem 1 (`het_kkt_gap = +2.07 pp`) & Proposition 2 (`lam` inflates `0.316 -> 0.428`, ID starvation `4.67 pp`, calibration recovery `+6.15 pp`).
  - `L88–L107`: Verifies Proposition 4 (`bounded_gram_max_norm = 0.4385 <= 30.62` while unregularized RLS eigenvalue explodes to `5790.89` on an unexcited coordinate after 1,000 steps).

---

## 4. How to Explain the Codebase in a 5-Minute Live Viva Demo

When the viva panel says *"Walk us through your implementation and prove it is clean, leakage-free, and reproducible,"* follow this exact **5-minute timed script** from `/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/`:

### Minute 0:00 – 0:45 — Prove Integrity & Unit Tests Live
Run the full `13`-test verification suite live (executes locally in ~`15` seconds with single-thread BLAS, `$0` API cost; run all suites via `pytest -v tests/`):
```bash
PYTHONPATH=. pytest -v tests/test_ospr_suite.py
```
**What to say while it passes:** *"Every mathematical and anti-leakage claim in my thesis has an automated regression test: zero prompt-hash overlap across LODO splits, exact match between our 1D dual LP oracle and `scipy.optimize.linprog`, exact bit-identity of `BiCaR(mode='none')` against all three base pacers, live `6x` API price-shock evasion, and 40,000-query numerical verification of Observation 1, Theorem 1, Proposition 2, and Proposition 4."*

### Minute 0:45 – 1:45 — Show Zero-Leakage Data & Ex-Ante Pipeline
Open [`src/data/loaders.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/data/loaders.py#L85-L90,L214-L229) and [`src/models/predictors.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/models/predictors.py#L96-L103,L123-L132):
- Point to `drop_duplicates(subset=["prompt_hash"])` and the 4-way disjointness assertions—mention your EDA caught `276` upstream duplicates in SPROUT (`51` leaking across official `train ∩ test`!).
- Point to `predict_cost(self, feats)`—highlight that it **literally cannot accept** `C_true`, and explain why log-cost regression requires clipped Duan smearing (`L102`).

### Minute 1:45 – 3:15 — Walk Through the Core `BiCaR-Hier` Loop (`src/routing/bicar.py`)
Open [`src/routing/bicar.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/src/routing/bicar.py#L145-L242) and trace the 4 beats of one online step `t`:
1. **Ex-ante calibration (`L168–L171`):** `tot_corr = np.clip(psi @ w_sh + w_m @ psi_m, -2.2, 2.5)`, `c_eff = C_hat[t] * exp(tot_corr)`. Highlight that `psi_m` uses `[1, non_ascii_ratio]` (`col 3`), catching CJK tokenizer inflation in 2 parameters per model.
2. **Drop-in Lagrangian decision (`L173–L187`):** Feeds `c_eff` into *any* pacer (`pd_base`, `ema`, or `pathwise`) with pathwise reserve protection.
3. **100% label-free post-call billing residual (`L189–L200`):** Point directly at `q_t = stream.Q_true[t, m_t]` (`L190`) and prove to the panel it is **only** saved to `q_real[t]` for offline evaluation—never read anywhere in the algorithm! Only `y_r = clip(log(c_t / C_hat[t, m_t]), -3, 3)` enters the update.
4. **Bounded-Gram vs. Unbounded RLS (`L202–L229`):** Point at `L209` (`P_rls_sh /= gamma_sh`, the covariance explosion trap) right above `L220–L228` (`A_sh = gamma_sh * A_sh + outer(psi, psi); solve(A_sh + I_sh, b_sh)`), showing how keeping `I_sh = reg_sh * I` undecayed guarantees Proposition 4 in `< 2,000` FLOPs/query!

### Minute 3:15 – 4:15 — Run a 1-Line Live Numerical Verification (`hijacking_theory.py`)
```bash
PYTHONPATH=. python3 -c "from src.theory.hijacking_theory import verify_bicar_theorems_numerically; import pprint; pprint.pprint(verify_bicar_theorems_numerically())"
```
**What to highlight on screen:** Point straight to `thm1a_uniform_kkt_gap: 0.0`, `thm1b_het_kkt_gap: +0.0207`, `thm2a_id_recovery_by_calibration: +0.0615`, and `thm3_unbounded_rls_max_eig_after_1000: 5790.89` vs `thm3_bounded_gram_max_norm: 0.4385`.

### Minute 4:15 – 5:00 — Close With Scientific Honesty (Negative Boundaries)
Point to [`state/hypothesis_registry.json`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/state/hypothesis_registry.json#L29-L33) (`H5_NEGATIVE_BOUNDARY`) and [`rescue/run_omega_inf_diagnostics.py`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/rescue/run_omega_inf_diagnostics.py) (`rescue/omega_inf_diagnostics/diagnostics_summary.json`) and say: *"Equally important to where calibration wins is where it stops: we honestly falsified flat-prior `OSPR` and global Upper-Convex-Hull pruning, confirmed Observation 1's zero-gain invariance, honored our simplification trigger in favor of `EWMA-PM` and `BiCaR-Shared`, documented the latent thinking-token (`GPQA`, `AutoBench`) and passive price-cut boundaries, and verified `Diag 1–7` (unconfounded common-support MAE, exact `HistGBR` `Static-Lambda`, `train_p99_guard` tail checks, and `T=6,000` Joseph/Cholesky RLS comparisons)."*
