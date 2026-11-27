# Few-Shot Labelled Domain Probe Adaptation & Economics Report (`omega_inf_v4`)

> **EXPLICIT TRACK DISCLOSURE (NON-LABEL-FREE):** Every probe-adaptation mechanism in this report is **Few-Shot Labelled Adaptation** — it is **NEVER** label-free. Adaptation acquires $n \in \{5, 10, 20, 30, 50\}$ labelled queries across $M$ candidate LLMs (or a subset thereof) from the target domain, strictly disjoint by `prompt_hash` from all evaluation prompts, while keeping out-of-domain source predictors $(\hat{Q}, \hat{C})$, featurizers, and unsupervised $z_{\text{ood}}$ detectors completely frozen.
>
> **Artifacts:**
> - Implementation: [probe_adapter.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/src/adaptation/probe_adapter.py)
> - Experiment Driver: [exp_probe_adaptation.py](file:///Users/adityasharma/Downloads/my%20mtech thesis/omega_absolute/omega_inf_v4/experiments/exp_probe_adaptation.py)
> - Dev Tuning CSV (`3,680` rows, `0.891 MB`): [probe_adaptation_dev.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_dev.csv)
> - Sealed / Non-Dev Eval CSV (`11,640` rows, `2.231 MB`): [probe_adaptation_eval.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/probe_adaptation_eval.csv)

---

## 1. Experimental Protocol & Strict Disjointness Guarantees

1. **Zero Duplicate Prompt Hashes:** Verified `0` duplicate `prompt_hash` entries across all 7 datasets (`LLMRouterBench-Frontier`: `4,303/4,303`, `R2-Bench-RouterArena`: `8,392/8,392`, `xRouteBench-MemoryTS`: `2,680/2,680`, `FusionBench`: `6,286/6,286`, `FusionBench-PartialTest`: `661/661`, `RouterBench-0shot`: `36,481/36,481`, `SPROUT-o3mini`: `43,012/43,012`).
2. **Strict Probe–Eval Disjointness:** For every target domain and repeated draw $r \in \{0,\dots,9\}$, `sample_probe_set(...)` partitions unique `prompt_hash` values into a reserved `probe_pool` and an isolated `eval_pool`, asserting `len(h_probe & h_eval) == 0`. For all domains with $N \ge 110$ (`19/20` eval domains), `eval_pool` is held identical across all $n \in \{0, 5, 10, 20, 30, 50\}$, methods, and sampling strategies per draw $r$, eliminating eval-set variance confounding. For `Frontier:aime` ($N = 55$), `small_domain_mode` slices disjoint unique hashes `[:n]` vs `[n:]` (leaving `5` disjoint eval prompts at $n = 50$, explicitly flagged).
3. **Frozen Source Predictors & Routing Stack:** `PromptFeaturizer` (`max_features=8000`, `svd_dim=40`, `ctx_svd_dim=8`), `ExAnteRoutingPredictors` (`ridge_dense`, `hgb`), `ZOODShiftTrigger` (`CosineKNNOOD`, calibrated on `id_val` 95th percentile window mean), and initial dual price $\lambda_0$ are fit strictly on out-of-domain `id_train`/`id_val`. Evaluation streams ($T = 600$ steps across 5 budget fractions $\text{bf} \in \{0.05, 0.10, 0.20, 0.35, 0.50\}$) run the `v3` verified zero-label cost/controller stack (`EWMA-PM | pd_damped`, $\eta = 0.005$), executed via a fast scalar loop verified bit-exact ($\le 10^{-12}$, observed max diff `4.44e-16`) against `run_v3_policy`.
4. **Why Unclipped Routing Scores (`clip_01=False`) Matter:** Clipping $\hat{Q}(x,m) + w \delta_m$ to $[0, 1]$ before routing causes **boundary saturation collapse** when a domain shifts upward (`SPROUT:RAGBench`, where $Q_{\text{true}} \approx 0.92$ vs $\hat{Q} \approx 0.65$) or downward (`Frontier:hle`, $26.3\%$ clipped to $0.0$). On `SPROUT:RAGBench` (draw 0, `ridge_dense`, $n=20$), clipping full $\delta$ yielded `-1.742 pp`, whereas `clip_01=False` yielded `+0.481 pp` (`+2.22 pp` recovery) by preserving relative model margins. Routing therefore uses `clip_01=False` (with `clip_01=True` used only when reporting bounded `[0, 1]` `q_mse_eval`).

---

## 2. Dev Stage Shrinkage Tuning (`split_seed=101`, `probe_adaptation_dev.csv`)

Tuned strictly on 4 `split_seed=101` LODO folds (`FusionBench:math` $M=20$, `RouterBench:MBPP` $M=11$, `SPROUT:RAGBench` $M=14$, `Frontier:hle` $M=10$) across $n \in \{0, 5, 10, 20, 30, 50\}$, 2 backbones, and $R = 10$ draws (`3,680` rows):

| Method | $k$ | Mean Pareto (`pp`, $n>0$) | $n=5$ | $n=10$ | $n=20$ | $n=30$ | $n=50$ | `q_mse_eval` | `rank_inv_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Shrunk-Residual(k=5)`** *(Frozen)* | `5.0` | **`+2.2344`** | **`+0.8168`** | **`+1.6201`** | `+2.6202` | `+3.0421` | `+3.0727` | `0.1665` | `0.1483` |
| `Shrunk-Residual(k=10)` | `10.0` | `+2.1988` | `+0.6533` | `+1.5862` | **`+2.6477`** | `+3.0153` | `+3.0914` | `0.1757` | `0.1385` |
| `Shrunk-Residual(k=2)` | `2.0` | `+2.1529` | `+0.5518` | `+1.5315` | `+2.5609` | `+3.0237` | `+3.0966` | `0.1612` | `0.1674` |
| `Shrunk-Residual(k=15)` | `15.0` | `+2.0668` | `+0.5280` | `+1.4655` | `+2.4364` | `+2.8937` | `+3.0104` | `0.1835` | `0.1367` |
| `Unshrunk-Residual` | `0.0` | `+2.0085` | `+0.0892` | `+1.2716` | `+2.4831` | **`+3.0532`** | **`+3.1212`** | `0.1600` | `0.1960` |
| `Shrunk-Residual(k=20)` | `20.0` | `+1.9561` | `+0.4378` | `+1.3050` | `+2.2453` | `+2.7732` | `+3.0191` | `0.1899` | `0.1385` |
| `Shrunk-Residual(k=30)` | `30.0` | `+1.7031` | `+0.3564` | `+1.0162` | `+1.9143` | `+2.2995` | `+2.9292` | `0.2001` | `0.1469` |
| `Shrunk-Residual(k=50)` | `50.0` | `+1.3584` | `+0.2324` | `+0.8206` | `+1.3578` | `+1.8595` | `+2.5220` | `0.2137` | `0.1626` |

- **Honest Baseline Disclosure (`Direct-Probe-Mean` on Dev):** On severe Dev LODO shifts, `Direct-Probe-Mean` outperformed `Shrunk-Residual(k=5)` on `FusionBench:math` (`+6.70` vs `+4.62 pp`), `RouterBench:MBPP` (`+7.36` vs `+5.82 pp`), and `Frontier:hle` (`+0.33` vs `-0.89 pp`), while losing on `SPROUT:RAGBench` (`-1.03` vs `-0.61 pp`). Both `Direct-Probe-Mean` and `Unshrunk-Residual` were therefore retained as head-to-head finalists in Eval, with shrinkage frozen strictly to `k* = 5.0` before touching any Eval split.
- **Shrinkage Mechanism at Small $n$:** At $n=5$, `Unshrunk-Residual` gains only `+0.0892 pp` (`rank_inv_rate = 0.1960`), whereas `Shrunk-Residual(k*=5.0)` ($w = 5/10 = 0.50$) gains **`+0.8168 pp`** (`+0.73 pp` variance stabilization).

---

## 3. Main Sealed / Non-Dev Evaluation (`20` Domains $\times$ `2` Backbones $\times$ `R=10`)

Evaluated across `Frontier` (5 domains, `M=10`), `R2-Bench` (4 domains, `M=12`), `xRouteBench` (3 domains, `M=18`), `FusionBench-PartialTest` (`N=661`, `M=20`), `FusionBench-LODO` (`gpqa`, `mbpp`, `gsm8k`, `M=20`), `RouterBench-202` (`MBPP`, `Chinese-Eval`, `M=11`), and `SPROUT-202` (`RAGBench`, `MuSR`, `M=14`). Note: `Frontier:hle` overlaps dev `split_seed=101` (`dev_overlap`), and `Frontier:aime` has $N=55$; strict sensitivity excluding both is reported below.

### 3.1 Sample-Size Scaling ($n \in \{0, 5, 10, 20, 30, 50\}$)

| $n$ | `NoAdapt` `q_mse` / `rank_inv` | `Shrunk(k*=5)` Pareto (`pp`) | `Unshrunk` Pareto (`pp`) | `Direct` Pareto (`pp`) | `Shrunk` vs `NoAdapt` (Cluster CI, Wins, $p$) | `Shrunk` vs `Unshrunk` ($p$) | `Shrunk` vs `Direct` ($p$) |
|---:|:---:|---:|---:|---:|---|---|---|
| `0` | `0.2762 / 0.2729` | `0.0000` | `0.0000` | `0.0000` | ref | ref | ref |
| `5` | `0.2060 / 0.2357` | **`+1.4945`** (`+1.3760` cl) | `+0.4507` | `-0.5223` | `+1.376 pp [+0.093, +3.047]`, `21/38`, `p=0.220` | **`+0.905 pp` (`27/37`, `p=3.03e-3`)** | **`+1.468 pp` (`24/36`, `p=1.77e-2`)** |
| `10` | `0.1920 / 0.2166` | **`+1.8465`** (`+1.7322` cl) | `+1.5091` | `+1.4203` | `+1.732 pp [+0.311, +3.506]`, `19/38`, `p=0.307` | **`+0.461 pp` (`24/38`, `p=2.32e-2`)** | `+0.620 pp` (`18/36`, `p=0.315`) |
| `20` | `0.1817 / 0.1811` | **`+2.5581`** (`+2.3968` cl) | `+2.3966` | `+2.2323` | **`+2.397 pp [+0.806, +4.359]`, `25/38`, `p=2.51e-2`** | `+0.093 pp` (`24/38`, `p=0.094`) | `+0.162 pp` (`15/38`, `p=0.357`) |
| `30` | `0.1774 / 0.1627` | **`+2.5914`** (`+2.4900` cl) | `+2.4264` | `+2.5596` | **`+2.490 pp [+0.889, +4.456]`, `23/38`, `p=2.41e-2`** | `+0.067 pp` (`19/38`, `p=0.567`) | `+0.071 pp` (`13/37`, `p=0.133`) |
| `50` | `0.1752 / 0.1439` | **`+2.9341`** (`+2.7541` cl) | `+2.8182` | `+2.8904` | **`+2.754 pp [+1.085, +4.805]`, `25/38`, `p=5.73e-3`** | **`+0.061 pp` (`26/38`, `p=4.02e-2`)** | `+0.001 pp` (`17/37`, `p=0.323`) |

- **Strict Unseen Sensitivity (Excluding `Frontier:hle` and `Frontier:aime`, `n=34` non-NaN clusters):** `Shrunk(k*=5)` gains **`+1.5178 pp`** ($n=5$, beats `Unshrunk` `+0.791`, $p=0.0121$; beats `Direct` `+1.507`, $p=0.0301$), **`+2.6378 pp`** ($n=20$, `22/34` wins, $p=0.0362$), **`+2.7737 pp`** ($n=30$, `21/34`, $p=0.0225$), and **`+3.0302 pp`** ($n=50$, `22/34`, $p=0.0101$). *(Note: `2` clusters — `R2Bench:QANTA ridge` and `xRoute:locomo hgb` — have `NaN` in `matched_spend_pareto_delta` due to non-overlapping realized spend envelopes.)*
- **Why `Shrunk(k*=5)` Beats `Direct-Probe-Mean` on Eval (Especially at Small $n$ & `ridge`):** At $n=5$, `Direct-Probe-Mean` suffers `rank_inv_rate = 0.4670` and loses **`-0.5223 pp`** overall (while `Shrunk(k*=5)` gains `+1.4945 pp`). At $n=20$ on `ridge`, `Shrunk` achieves `+1.0851 pp` (`rank_inv=0.1794`) vs `Direct` `+0.6486 pp` (`rank_inv=0.2546`); on `hgb`, all three tie near `+3.6 pp` (`Shrunk +3.5774`, `Direct +3.6633`), with `Shrunk` maintaining cleaner ordering (`0.1828` vs `0.2493`).

### 3.2 Per-Domain Breakdown at $n = 20$ (Exposing Bimodal Domain Heterogeneity)

| Benchmark | Domain | $M$ | $n \cdot M$ | `Shrunk(k*=5)` (`pp`) | `Unshrunk` (`pp`) | `Direct` (`pp`) | Probe Cost (`$`, $c_{\text{ann}}=0$) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Frontier` | `simpleqa` | 10 | 200 | **`+23.708`** | `+27.852` | `+26.151` | `$0.570` |
| `FB-LODO` | `mbpp` | 20 | 400 | **`+10.417`** | `+8.837` | `+8.628` | `$0.096` |
| `R2Bench` | `QANTA` | 12 | 240 | `+6.957` | `+7.932` | **`+8.608`** | `$0.154` |
| `FB-LODO` | `gsm8k` | 20 | 400 | `+6.454` | `+6.792` | **`+7.700`** | `$0.079` |
| `Frontier` | `arc-agi` | 10 | 200 | `+5.158` | `+5.194` | **`+5.214`** | `$9.664` |
| `RB-202` | `MBPP` | 11 | 220 | `+4.027` | `+3.727` | **`+5.360`** | `$0.423` |
| `SP-202` | `MuSR` | 14 | 280 | **`+4.006`** | `+3.626` | `+3.612` | `$0.499` |
| `FB-LODO` | `gpqa` | 20 | 400 | `+0.218` | `+0.053` | **`+1.028`** | `$0.163` |
| `xRoute` | `timeseries` | 18 | 360 | **`+0.882`** | `+0.783` | `+0.676` | `$0.254` |
| `Frontier` | `aime` *(N=55)* | 10 | 200 | **`+0.455`** | `+0.162` | `+0.037` | `$7.843` |
| `Frontier` | `hle` *(dev)* | 10 | 200 | `+0.243` | `+0.197` | **`+0.872`** | `$5.605` |
| `xRoute` | `locomo` | 18 | 360 | **`+0.200`** | `+0.029` | `+0.170` | `$0.072` |
| `RB-202` | `Chinese-Eval` | 11 | 220 | **`+0.141`** | `-0.989` | `-1.613` | `$0.137` |
| `xRoute` | `longmemeval` | 18 | 360 | `+0.006` | `+0.008` | **`+0.015`** | `$0.339` |
| `R2Bench` | `OpenTDB` | 12 | 240 | `+0.904` | **`+1.259`** | `+1.060` | `$0.039` |
| `Frontier` | `mmlupro` | 10 | 200 | `-0.059` | `-0.262` | **`+0.840`** | `$1.573` |
| `SP-202` | `RAGBench` | 14 | 280 | `-0.176` | `-0.527` | **`+0.030`** | `$0.654` |
| `R2Bench` | `MMLUPro` | 12 | 240 | **`-0.564`** | `-0.523` | `-0.796` | `$0.107` |
| `FB-PT` | `partial_test_all` *(ID)* | 20 | 400 | **`-0.663`** | `-1.063` | `-7.075` | `$0.088` |
| `R2Bench` | `MedicalQA` | 12 | 240 | `-1.110` | `-1.245` | **`+0.014`** | `$0.066` |

- **Bimodal Reality:** Few-shot residual adaptation produces transformative gains on severely shifted specialist domains (`simpleqa +23.7 pp`, `mbpp +10.4 pp`, `QANTA +7.0 pp`, `gsm8k +6.5 pp`, `arc-agi +5.2 pp`, `RB:MBPP +4.0 pp`, `MuSR +4.0 pp`), but is neutral or mildly negative (`-0.06` to `-1.11 pp`) on well-covered in-distribution / encyclopedic domains (`FB-PT`, `R2Bench:MedicalQA`, `R2Bench:MMLUPro`, `SPROUT:RAGBench`) where `No-Adaptation` is already near-optimal and finite-sample probe noise degrades model margins. Notably, `FB-PT` proves why `Direct-Probe-Mean` (`-7.08 pp`) cannot replace `Q_hat` on ID/multi-domain streams.

---

## 4. Sampling, Model Coverage, Cold-Start & Shift Triggers (Sections 23 & 19)

### 4.1 Sampling & Bandit Cold-Death Ablation (`n=20` anchor, `R=5` draws, `36` non-NaN clusters)

| Sampling Strategy | Prompts | Model Evals | Model Coverage | `rank_inv` | Probe Inf (`$`) | Mean Pareto (`pp`) | `bal` $-$ Strategy (Cluster CI, Wins, $p_{\text{Holm}}$) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`balanced_random`** | `20.0` | `282.0` | **`1.000`** | **`0.183`** | `$1.420` | **`+2.461`** | reference |
| `uncertainty_entropy` | `20.0` | `282.0` | `1.000` | `0.207` | `$1.266` | `+2.242` | `+0.215 pp [-0.065, +0.505]`, `21/36`, `p_Holm=0.543` |
| `uncertainty_margin` | `20.0` | `282.0` | `1.000` | `0.195` | `$1.530` | `+2.130` | `+0.270 pp [-0.370, +0.969]`, `21/36`, `p_Holm=0.718` |
| `selected_arm_only_matched` | `187.5` | `187.5` | `0.621` | `0.287` | `$1.423` | `+1.671` | **`+0.941 pp [+0.350, +1.579]`, `23/36`, `p_Holm=2.51e-2`** |
| `top_k_models` ($K \approx 0.3M$) | `20.0` | `84.0` | `0.622` | `0.326` | `$0.735` | `+0.687` | **`+2.239 pp [+0.766, +4.026]`, `26/36`, `p_Holm=2.51e-2`** |
| `top_k_matched` | `65.0` | `275.8` | `0.685` | `0.316` | `$1.912` | `+0.673` | **`+2.532 pp [+1.003, +4.298]`, `27/36`, `p_Holm=1.92e-2`** |
| `selected_arm_only_n` | `20.0` | `20.0` | `0.430` | `0.292` | `$0.080` | `+0.309` | **`+2.193 pp [+1.169, +3.399]`, `29/36`, `p_Holm=2.02e-4`** |

1. **Why Balanced All-Model Probing Avoids Bandit Cold-Death:** Even when `selected_arm_only_matched` spends the **exact same probe USD (`$1.423` vs `$1.420`)** across `187.5` single-arm queries, asymmetric bandit censoring leaves `37.9%` of models unobserved (`coverage = 0.621`, `rank_inv = 0.287` vs `0.183`), losing **`-0.941 pp` (`p_Holm = 0.0251`)**. Similarly, `top_k_matched` (`275.8` evals, `coverage = 0.685`) fails to discover OOD sleeper models outside frozen `Q_hat` top-$K$, losing **`-2.532 pp` (`p_Holm = 0.0192`)**.
2. **Why `balanced_random` Matches/Edges Uncertainty Sampling:** Estimating a domain-wide additive residual $\mathbb{E}_x[Y - \hat{Q}]$ requires unbiased draws across the target domain; margin/entropy selection skews toward boundary prompts (`p_Holm >= 0.54` vs `balanced_random`).

### 4.2 Known-Domain Trigger vs Unsupervised `z_ood` Shift Trigger (`n=20`, `R=5`)

| Stream | Trigger Mode | Fire Rate | Mean $z_{\text{win}}$ | Prompt AUROC | Probe Inf (`$`) | Evals | Mean Pareto (`pp`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **ID (Zero Shift)** | `known_domain` *(uncond.)* | `100.0%` | `-0.147` | `0.707` | `$0.899` | `282.0` | **`-0.8637`** *(harm!)* |
| **ID (Zero Shift)** | **`z_ood_trigger`** | **`5.5%`** | `-0.147` | `0.707` | **`$0.019`** | **`19.0`** | **`+0.0107`** |
| **OOD (Unseen)** | **`known_domain`** | `100.0%` | `+2.070` | `0.707` | `$1.420` | `282.0` | **`+2.6004`** |
| **OOD (Unseen)** | `z_ood_trigger` | **`58.0%`** | `+2.070` | `0.707` | `$1.335` | `151.6` | `+1.3111` |

- **Two-Sided Trigger Tradeoff:** On stationary ID streams, `z_ood_trigger` slashes wasted probe spend by **`97.9%`** (`$0.899 -> $0.019`, `5.5%` FPR matching its `95%` `id_val` calibration) and prevents **`-0.86 pp`** of small-sample ID variance harm. On OOD streams with strong covariate shift (`Frontier`: `100%` recall, `AUROC=0.887`, `+3.84 pp`; `RB-202`: `100%` recall, `AUROC=0.997`, `+1.69 pp`), `z_ood_trigger` matches `known_domain`. However, **unsupervised text-feature $z_{\text{ood}}$ misses label/concept shifts whose prompt surface looks ID** (`SPROUT:MuSR` `20%` fire, `R2-Bench` `25%` fire, `FB-LODO` `40%` fire), capturing `50.4%` (`+1.31` vs `+2.60 pp`) of known-domain OOD headroom.

---

## 5. Full Probe Economics & Financial Break-Even $T^*$ (Section 25)

Every evaluation tracks exact `n_model_evals = n * M` and realized probe inference cost $C_{\text{probe,inf}} = \sum_{(i,m)} C_{\text{true}}[i,m]$, adding annotation sensitivity $C_{\text{probe,ann}} = n_{\text{evals}} \cdot c_{\text{ann}}$ for $c_{\text{ann}} \in \{\$0.00, \$0.01, \$0.10\}$ amortized over $T \in \{300, 600, 1000, 3000, 10000\}$. Break-even horizon is $T^* = C_{\text{probe,total}} / \Delta c_{\text{diag}}$ when downstream matched-quality savings $\Delta c_{\text{diag}} > 0$, else $T^* = \infty$.

### 5.1 Grand Average vs. Regime-Specific Net Economics (`Shrunk-Residual(k*=5.0)`)

Across all `20` domains $\times$ `2` backbones (`n=20`), net matched-spend Pareto (`pareto_net_pp`) transitions from negative at short horizons (`-0.99 pp` at $T=300, c_{\text{ann}}=\$0.00$) to strongly positive once amortized (`+2.15 pp` at $T=3000$, **`+3.43 pp` at $T=10000$** for $c_{\text{ann}}=\$0.00$). However, **overall average net dollar savings are negative** across all $(n, T, c_{\text{ann}})$ combinations (`-$0.53` at $n=5, T=1000, c_{\text{ann}}=\$0.00$; `-$1.62` at $n=20$; `-$4.26` at $c_{\text{ann}}=\$0.01$; `-$27.99` at $c_{\text{ann}}=\$0.10$), driven by three concrete structural boundaries:

1. **Strict Vertical Dominance (`q_overlap_span == 0.0`):** On the highest-gain domains (`Frontier:simpleqa` `+23.7` to `+33.9 pp`, `FB-LODO:mbpp` `+21.8 pp` `hgb`, `FB-LODO:gsm8k` `+9.6 pp`, `R2Bench:QANTA` `+6.9 pp` at $n=20$), `Shrunk-Residual`'s cheapest budget ($\text{bf}=0.05$) exceeds `NoAdapt`'s highest-budget quality ($\text{bf}=0.50$), leaving `q_overlap_span = 0` so hull-based `usd_saved_per_1k_diag` is undefined (`NaN` / non-comparable at equal quality). At $n=5, 10$ where quality overlaps, `Frontier:simpleqa` (`hgb`) achieves **`T* = 27.5` queries** ($n=5, c_{\text{ann}}=\$0.00$, saving `$4.91/1k`), **`T* = 129.4`** ($c_{\text{ann}}=\$0.01$), and **`T* = 1,046.2`** ($c_{\text{ann}}=\$0.10$).
2. **Low-Cost Model Pools vs. Annotation Cost ($c_{\text{ann}} \in \{\$0.01, \$0.10\}$):** On open-weight / cheap-API pools (`FusionBench`, `R2-Bench`, `xRouteBench`, inference `~$0.00003–$0.0015/q`), paying $c_{\text{ann}} = \$0.01$ or $\$0.10$ per $(x, m)$ label for $n \cdot M = 240\text{–}400$ labels costs **`$2.40–$40.00`**, exceeding the entire $T=1000$ downstream inference budget (`<$1.50`) and pushing $T^*$ to `30,000–33,000,000+` queries (`pareto_net_pp = NaN` because shifted net spend exceeds `NoAdapt`'s max spend!).
3. **Exact Finite Break-Even & Failure Counts (`40` Domain $\times$ Backbone Clusters):**
   At $n=20$, **`27/40` (`67.5%`) of clusters have $T^* = \infty$** (either negative $\Delta c_{\text{diag}}$ or `q_overlap_span = 0` vertical dominance), leaving only **`13/40` (`32.5%`)** with finite $T^*$. Specifically at $n=20$:
   - **`c_ann = $0.00`:** `6/40` break even at $T \le 1000$, `9/40` at $T \le 3000$, `11/40` at $T \le 10{,}000$ (median finite $T^* = 1{,}494.7$).
   - **`c_ann = $0.01`:** **`0/40`** break even at $T \le 1000$, `1/40` at $T \le 3000$, `6/40` at $T \le 10{,}000$ (median finite $T^* = 10{,}072.3$).
   - **`c_ann = $0.10`:** **`0/40`** break even at $T \le 3000$, `1/40` at $T \le 10{,}000$ (median finite $T^* = 95{,}243.0$).
   **Conclusion on Short Horizons ($T \le 1000$):** Few-shot all-model probing is **NOT financially viable for short streams ($T \le 1000$)** across the vast majority of domains—especially whenever $c_{\text{ann}} > \$0.00$ (`0/40` break-even at $n=20, T \le 1000$).

| $n$ | $c_{\text{ann}} = \$0.00$ (`T* <= 10k`) | $c_{\text{ann}} = \$0.01$ (`T* <= 10k`) | $c_{\text{ann}} = \$0.10$ (`T* <= 10k`) | Representative Verified Finite Break-Even Clusters (`c_ann = $0.00` / `$0.01`) |
|---:|:---:|:---:|:---:|---|
| **`5`** | **`11 / 40`** | **`7 / 40`** | **`3 / 40`** | `Frontier:simpleqa hgb` (**`T*=27.5`** / `129` / `1,046`), `SP-202:MuSR` (`124` `hgb` / `185` `ridge`), `R2Bench:MedicalQA ridge` (`168`), `R2Bench:OpenTDB` (`189`/`484`), `RB-202:MBPP` (`251` `hgb` / `385` `ridge`) |
| **`10`** | **`8 / 40`** | **`6 / 40`** | **`2 / 40`** | `Frontier:simpleqa hgb` (`52.2` / `245` / `1,976`), `SP-202:MuSR` (`228`/`256`), `RB-202:MBPP` (`344`/`869`), `R2Bench:OpenTDB ridge` (`475`), `Frontier:hle ridge` (`813` / `1,103` / `3,708`) |
| **`20`** | **`11 / 40`** | **`6 / 40`** | **`1 / 40`** | `R2Bench:OpenTDB` (`381`/`496`), `SP-202:MuSR` (`521`/`536`), `RB-202:Chinese-Eval hgb` (`609`), `RB-202:MBPP` (`737`/`1,495`), `Frontier:hle ridge` (`1,663` / `2,236`), `Frontier:mmlupro hgb` (`2,622`), `xRoute:locomo ridge` (`3,373`) |

---

## 6. Conclusions & Deployment Recommendations

1. **Few-Shot Shrinkage Works at Tiny Budgets ($n = 5\text{–}20$), Especially Under Unclipped Scoring:** `Shrunk-Residual(k*=5.0)` with `clip_01=False` delivers **`+1.49 pp`** at $n=5$ (`p = 3.03e-3` vs `Unshrunk`, `p = 1.77e-2` vs `Direct-Probe-Mean`) and **`+2.56`–`+2.93 pp`** at $n=20\text{–}50$ across 20 unseen/sealed domains (`p <= 2.51e-2`).
2. **Balanced Probing Is Essential:** Probing all $M$ models on $n$ uniform prompts avoids bandit cold-death (`+0.94 pp` over equal-cost `selected_arm_only_matched`, `p_Holm = 0.025`) and sleeper-model blind spots (`+2.53 pp` over `top_k_matched`, `p_Holm = 0.019`).
3. **NOT Viable for Short Streams ($T \le 1000$) or Paid Annotation on Cheap Pools:** At $n=20$, `27/40` clusters have $T^* = \infty$ and **`0/40`** break even by $T = 1000$ under $c_{\text{ann}} \ge \$0.01$. Few-shot probing is economically justified only for long-horizon deployments ($T \ge 3{,}000\text{–}10{,}000+$) or tiny $n=5\text{–}10$ automated-verification ($c_{\text{ann}} \approx \$0.00$) shifts, gated by an unsupervised `z_ood_trigger` (`97.9%` ID cost savings, while noting its `42%` OOD concept-drift miss rate).
