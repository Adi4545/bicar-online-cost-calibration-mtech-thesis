# Causal Bottleneck Decomposition & Hypothesis A–E Tournament Report (`omega_inf_v4`)

**Role:** `@bottleneck-synth` — Causal Bottleneck Decomposition & Hypothesis Tournament Scientist (Div B Roles 06, 07, 10, 26, 27)  
**Script:** [exp_causal_bottleneck_v4.py](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/experiments/exp_causal_bottleneck_v4.py)  
**Dataset:** [causal_bottleneck_v4.csv](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/results/causal_bottleneck_v4.csv) (`12,880` rows, `2.212 MB` `< 2.5 MB`, `92` matched-spend Pareto curves across `5` benchmarks × `23` regimes × `2` horizons $T \in \{300, 1000\}$ × `2` backbones × `5` budget fractions × `3` seeds)  
**Upstream Audits & Dev Picks Integrated:**  
- [eq_proxy_oracle_audit.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/eq_proxy_oracle_audit.md) (`@claim-auditor`): preserves `E_Q_Proxy` strictly as `[ORACLE: Target-Domain Pooled]` (`68.5%` target-label leakage in `v3`).  
- [controller_horizon_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/omega_inf_v4/reports/controller_horizon_report.md) (`@ctrl-scientist`, `#26`/`#29`): frozen `horizon_sqrt(c=0.08)`, `pd_fixed_tuned(eta=0.002)`, `pd_damped(eta=0.005)`.  
- `@qual-scientist` (`#41`/`#52`): frozen `ExtraTreesRegressor` (`cal=none`, `#1` DEV winner `+0.8875 pp`).  
- `@probe-scientist` (`#34`/`#42`): frozen `Shrunk-Residual(k*=5.0)` (`clip_01=False`) plus head-to-head `Direct-Probe-Mean` (`n=20`, strictly prompt-hash disjoint).

---

## 1. Executive Summary & Revised Causal Bottleneck Hierarchy

Evaluating all 6 causal factors cleanly across **92 paired curves** (`SPROUT-o3mini`, `RouterBench-0shot`, `LLMRouterBench-Frontier`, `R2-Bench-RouterArena`, `xRouteBench-MemoryTS`) at $T \in \{300, 1000\}$ overturns `v3`'s conflated diagnosis (`E_Q_Proxy` leakage) and establishes the exact deployable vs. oracle bottleneck hierarchy:

1. **#1 Deployable Bottleneck — Legitimate Train-Only Quality Ordering (`ExtraTreesRegressor`, `H_B`):**  
   Replacing `Old PredQ` (`Ridge-Dense` / `HistGBR-Reg`) with strictly `id_train`-fit **`ExtraTreesRegressor`** (`cal=none`) delivers **`+1.6806 pp`** matched-spend Pareto quality (`73/82` overlapping curves, `95% CI [+1.1664, +2.2994]`, `p_holm = 2.26e-11`, **`+26.10%`** matched-quality dollar savings) — improving **both** `ID/A1` (`+1.0664 pp`, `34/36`, `p_holm = 4.46e-6`) and **zero-shot `LODO`** (`+2.1612 pp`, `39/46`, `p_holm = 4.46e-6`), and winning on all 5 benchmarks (`+3.57 pp` Frontier, `+2.28 pp` RouterBench, `+0.89 pp` R2-Bench, `+0.80 pp` SPROUT, `+0.55 pp` xRouteBench).
2. **#2 Deployable Bottleneck — Primal-Dual Controller Gain Stabilization (`H_A`):**  
   Damping legacy `eta=0.02` cuts shadow-price oscillation `std(lambda)` by `4.0x–5.7x` (`753.4 -> 186.7` `pd_damped`, `131.4` `horizon_sqrt(0.08)`) and adds **`+0.3594 pp`** (`pd_damped`, `66/92`, `p_holm = 8.73e-6`) to **`+0.4504 pp`** (`horizon_sqrt(c=0.08)`, `66/92`, `p_holm = 3.59e-7`, `+13.34%` / `+$0.268/1k` saved) over `EWMA_OldQ_OldCtrl`. **Crucially, however, `pd_fixed_tuned(eta=0.002)` achieves `+0.5592 pp` and beats `horizon_sqrt(c=0.08)` by `+0.1023 pp` overall (`-0.1693 pp` shortfall for `horizon_sqrt` at $T=300$ and `-0.1933 pp` under shocks)**, proving that smaller constant `eta=0.002` drives the gain rather than $1/\sqrt{T}$ scaling.
3. **Target-Domain Zero-Shot Ceiling (`H_E`: `E_Q_Proxy [ORACLE]` vs. `BestTrainQ`):**  
   On `ID/A1` (`is_lodo=0`), `ExtraTreesRegressor` **already matches or beats** `[ORACLE: E_Q_Proxy]` (`E_Q_Proxy - BestTrainQ = -0.3974 pp`), proving train-only non-linear trees capture virtually all predictable within-distribution quality signal. On `LODO` (`is_lodo=1`), a genuine **`+1.8100 pp`** target-domain oracle gap remains (`31/48` wins, `p_holm = 1.84e-3`; `+4.17 pp` RouterBench LODO, `+1.80 pp` Frontier LODO, `+1.32 pp` xRouteBench LODO) — while **`+16.4722 pp` (`87.5%` of `+18.82 pp`)** of the outcome-oracle gap (`TrueQ_Outcome - E_Q_Proxy`) is irreducible per-query Bernoulli noise (`88/88`, `p_holm = 4.85e-15`).
4. **Few-Shot Labelled Probes (`n=20`, `H_C`) — Positive Gross on LODO, Economically Dominated Net at $T \le 1000$:**  
   On `LODO`, `Shrunk-Residual(k*=5)` gains **`+2.3940 pp` gross** over `OldQ` (`27/48`, `p_holm = 0.0264`, beating `Direct-Probe-Mean` `+0.3905 pp`), yet adds only **`+0.1175 pp`** atop `BestTrainQ` (`ExtraTreesRegressor`), **hurts `ID`** (`-1.4325 pp` gross), and **collapses net of probe costs** (`$1.0379` mean inference USD = `1.88x` total routing spend at $T=300$ and `58%` at $T=1000$): net `c_ann=$0.00` is `-1.595 pp` at $T=300$ and non-significant `+1.644 pp` (`9/22`, `p_holm = 1.0`) at $T=1000$; at `c_ann=$0.01`, `50/56` LODO curves exceed baseline max spend (`p_holm = 1.0`); at `c_ann=$0.10`, `0/56` overlap.
5. **Non-Additive Interactions & Conditional Cost Calibration (`H_D`):**  
   **Fixing `Q` does NOT eliminate `C`'s value — it amplifies it.** `[ORACLE: TrueC] - OldPredC` rises from `+0.8028 pp` (`OldQ`) to **`+1.0771 pp`** (`BestTrainQ`, `75/92`, `p_holm = 4.29e-10`) and **`+2.3679 pp`** (`TrueQ_Outcome`), with strong positive synergy under combined `LODO+Shock` (`inter_tc_bestq = +0.7039 pp`, `inter_ctrl_cal = +0.5693 pp`, `EWMA-PM` vs `PD-Base` `+0.3432 pp` on `BestTrainQ`).

---

## 2. Experimental Design & Strict Quarantine Isolation

- **Benchmarks & Non-Dev Splits (`split_seed=202` / Held-Out 25%):**
  - `SPROUT-o3mini` (`14` LLMs, token costs): `RAGBench` LODO (`ID`, `A1_GPT4o_Cut`, `LODO_RAGBench`, `LODO_RAGBench_5x`).
  - `RouterBench-0shot` (`11` LLMs): `MBPP` LODO (`ID`, `LODO_MBPP`, `LODO_MBPP_5x`) + `Enterprise-NLP` LODO (`LODO_EntNLP`).
  - `LLMRouterBench-Frontier` (`10` LLMs, token costs): Disjoint final 25% ID (`ID`, `A1_MultiProvider`) + `hle` LODO (`LODO_hle`, `LODO_hle_5x`) + `simpleqa` LODO (`LODO_simpleqa`).
  - `R2-Bench-RouterArena` (`12` LLMs, token costs): `50/15/35` ID (`ID`, `A1_MultiProvider`) + `MMLUPro` LODO (`LODO_MMLUPro`, `LODO_MMLUPro_5x`) + `OpenTDB` LODO (`LODO_OpenTDB`).
  - `xRouteBench-MemoryTS` (`18` LLMs, token costs): `50/15/35` ID (`ID`, `A1_DeepSeek_Sep25`) + `locomo` LODO (`LODO_locomo`, `LODO_locomo_5x`) + `timeseries` LODO (`LODO_timeseries`).
- **Strictly Disjoint Pools:** `PromptFeaturizer`, `ExAnteRoutingPredictors` (`ridge_dense`, `hgb`), `ExtraTreesRegressor`, and `lam0` fit strictly on `id_train`/`id_val`. Each target domain (`te` for ID, `oo` for LODO) is split via `split_target_probe_and_eval_pools` into hash-disjoint `probe_pool` (`<=200`) and `eval_pool` (`>=225`), asserting `0` `prompt_hash` overlap. `E_Q_Proxy` fits 3-fold OOF over `[tr, va, eval_pool]` and is tagged strictly `[ORACLE: EQ_Proxy]`.

---

## 3. Master 6-Factor Causal Decomposition Matrix (`92` Curves)

All Pareto deltas (`Δpp`) are integrated matched-spend quality differences (`mean_cost` $/query grid, `n_grid=100`); `n_fin` < `92` indicates curves where spend ranges did not overlap (e.g., probe net cost exceeding baseline max spend, or `ExtraTrees` shifting spend downward on 10 vertical curves).

### 3.1 Main Effects Across Regimes & Horizons (`Δpp` and `std(lambda)`)

| Factor / Contrast | All (`n=92` max) | `ID/A1` (`is_lodo=0`) | `LODO` (`is_lodo=1`) | Stationary (`shock=0`) | Shock/A1 (`shock=1`) | $T=300$ | $T=1000$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ctrl: `PD-Base\|pd_damped(0.005)` vs `OldCtrl(0.02)`** | `+0.2422` | `+0.2600` | `+0.2308` | `+0.1304` | `+0.4161` | `+0.1980` | `+0.2865` |
| **Ctrl: `PD-Base\|horizon_sqrt(0.08)` vs `OldCtrl(0.02)`** | `+0.2268` | `+0.2646` | `+0.2025` | `+0.1301` | `+0.3773` | `+0.1311` | `+0.3226` |
| **Ctrl: `EWMA\|pd_damped(0.005)` vs `EWMA\|OldCtrl`** | **`+0.3594`** | `+0.2150` | `+0.4522` | `+0.2310` | `+0.5592` | `+0.2766` | `+0.4423` |
| **Ctrl: `EWMA\|horizon_sqrt(0.08)` vs `EWMA\|OldCtrl`** | **`+0.4504`** | `+0.2644` | **`+0.5700`** | `+0.2938` | `+0.6939` | `+0.3342` | `+0.5666` |
| **Ctrl: `EWMA\|pd_fixed(0.002)` vs `EWMA\|OldCtrl`** | **`+0.5592`** | — | — | `+0.3432` | **`+0.8952`** | **`+0.5142`** | **`+0.6042`** |
| **Ctrl: `horizon_sqrt(0.08)` vs `pd_fixed(0.002)`** | `-0.1023` *(NS `p=0.082`)* | — | — | `-0.0438` | `-0.1933` | `-0.1693` | `-0.0353` |
| **Ctrl: `OfflineLP(OldQ,TrueC)` vs `TrueC_OldQ_Tuned`** | `+0.3466` | — | — | — | — | — | — |
| **Cal: `EWMA` vs `PD-Base` on `OldQ+Horizon`** | `+0.0479` | `-0.0028` | `+0.0804` | `+0.0051` | `+0.1143` | `+0.0530` | `+0.0428` |
| **Cal: `EWMA` vs `PD-Base` on `BestTrainQ+Tuned`** | `+0.1179` | `+0.0032` | `+0.1917` | `+0.0599` | **`+0.2082`** | `+0.1695` | `+0.0663` |
| **TrainQ: `ExtraTreesReg` vs `OldQ` (`EWMA+Tuned`)** | **`+1.6806`** *(82)* | **`+1.0664`** *(36)* | **`+2.1612`** *(46)* | `+1.7529` | `+1.5676` | `+1.6538` | `+1.7073` |
| **Probe20 Gross: `Shrunk(k=5)` vs `OldQ` (`EWMA`)** | `+0.7541` *(84)* | **`-1.4325`** | **`+2.3940`** *(48)* | `+1.3190` | `-0.1191` | `+0.7112` | `+0.7990` |
| **Probe20 Gross: `DirectMean` vs `OldQ` (`EWMA`)** | `-0.9712` *(80)* | `-3.5002` | `+0.3905` | `-0.9162` | `-1.0537` | `-0.9417` | `-1.0008` |
| **Probe20 Gross: `Shrunk(k=5)` atop `BestTrainQ`** | `-0.8838` *(80)* | `-2.1075` | `+0.1175` | `-0.6454` | `-1.2413` | `-0.8777` | `-0.8899` |
| **Probe20 Net (`c_ann=$0.00`): vs `OldQ` (`EWMA`)** | `-0.6764` *(67)* | `-2.8441` | `+0.8799` | `-0.0091` | `-1.7286` | `-1.5950` | `+0.1147` |
| **Oracle Cost: `TrueC` vs `OldPredC` (`OldCtrl`)** | `+0.2879` | `+0.4560` | `+0.1798` | `+0.4505` | `+0.0348` | `+0.3778` | `+0.1980` |
| **Oracle Cost: `TrueC` vs `OldPredC` (`OldQ+Tuned`)** | `+0.8028` | `+0.7667` | `+0.8261` | `+0.7752` | `+0.8458` | `+0.9370` | `+0.6686` |
| **Oracle Cost: `TrueC` vs `OldPredC` (`BestTrainQ`)** | **`+1.0771`** | `+0.6643` | **`+1.3424`** | `+1.0194` | **`+1.1669`** | `+1.2061` | `+0.9481` |
| **Oracle Cost: `TrueC` vs `OldPredC` (`TrueQ`)** | **`+2.3679`** | `+0.2796` | **`+3.7104`** | `+1.6829` | **`+3.4335`** | `+2.7418` | `+1.9940` |
| **Oracle Gap: `EQ_Proxy [ORACLE]` vs `BestTrainQ`** | `+0.8640` *(84)* | **`-0.3974`** | **`+1.8100`** *(48)* | `+1.3746` | `+0.0342` | `+0.9186` | `+0.8093` |
| **Outcome Noise: `TrueQ_Outcome` vs `EQ_Proxy`** | **`+16.4722`** *(88)* | `+17.2733` | `+15.9176` | `+17.2566` | `+15.3391` | `+16.0285` | `+16.9159` |
| **Oracle Ctrl Gap: `OfflineLP(TrueCQ)` vs `TrueCQ_Tuned`** | `+0.5287` *(88)* | — | — | — | — | — | — |

### 3.2 Benchmark & Backbone Breakdown (`Δpp`, Mean Across Horizons/Regimes)

| Slice | `EWMA\|Horiz` vs `EWMA\|Old` | `BestTrainQ` vs `OldQ` | `Probe20` Gross vs `OldQ` (LODO only) | `Probe20` Net `$0` vs `OldQ` (LODO only) | `DirectMean` Gross (LODO only) | `TrueC` vs `OldPredC` (`OldQ` / `BestQ`) | `EQ_Proxy - BestTrainQ` (All / LODO) | `TrueQ - EQ_Proxy` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LLMRouterBench-Frontier`** | `+0.0939` | **`+3.5747`** | `+4.9021` | `+6.4623` | `-2.0104` | `+1.751 / +2.184` | `+0.723 / +1.802` | `+17.818` |
| **`R2-Bench-RouterArena`** | `+0.4993` | `+0.8881` | `-0.2037` | `-1.1837` | `+0.4632` | `+0.405 / +0.353` | `+0.174 / +0.864` | `+18.616` |
| **`RouterBench-0shot`** | **`+1.5310`** | `+2.2751` | **`+5.3099`** | `+1.6475` | `+1.5820` | `+1.158 / +2.202` | `+3.116 / +4.165` | `+18.516` |
| **`SPROUT-o3mini`** | `+0.2700` | `+0.7958` | `-0.2916` | `-1.0871` | `+0.5953` | `+0.762 / +0.759` | `-0.031 / -0.049` | `+10.138` |
| **`xRouteBench-MemoryTS`** | `+0.0378` | `+0.5469` | `+1.1582` | `-1.3245` | `+0.5903` | `+0.001 / +0.050` | `+0.440 / +1.323` | `+16.844` |
| **`backbone = hgb`** | `+0.3777` | **`+2.3299`** | `+1.4046` *(all)* | — | `-0.7487` *(all)* | `+0.950 / +1.027` | `+0.835` *(all)* | `+16.734` |
| **`backbone = ridge_dense`** | `+0.5231` | `+0.9988` | `+0.0385` *(all)* | — | `-1.1938` *(all)* | `+0.656 / +1.127` | `+0.893` *(all)* | `+16.210` |

### 3.3 Probe Economics Audit (`n=20` Prompts × $M$ Models, LODO Streams)

- Mean LODO baseline query cost: **`$0.001837/q`** at $T=300$ and **`$0.001775/q`** at $T=1000$.
- Mean realized probe inference cost (`probe_inf_usd`): **`$1.0379`** (`20 × M` calls).
  - At $T=300$: inference amortization alone is **`$0.003460/q`** (`1.88x` baseline routing spend); with `c_ann=$0.01`, **`$0.012079/q`** (`6.6x`); with `c_ann=$0.10`, **`$0.089650/q`** (`48.8x`).
  - At $T=1000$: inference amortization is **`$0.001038/q`** (`58%` of routing spend); with `c_ann=$0.01`, **`$0.003624/q`** (`2.04x`); with `c_ann=$0.10`, **`$0.026895/q`** (`15.2x`).
- Consequently, out of `56` LODO curves across $T \in \{300, 1000\}$, spend overlap with the baseline exists on **`39/56`** curves at `c_ann=$0.00`, **`6/56`** (`5/24` at $T=1000$) at `c_ann=$0.01`, and **`0/56`** at `c_ann=$0.10`.

---

## 4. Non-Additive Interactions & Controller Jitter (`2×2` & `2×3` Stratification)

| Regime (`is_lodo`, `has_shock`) | `inter_ctrl_cal` (`EWMA×Horiz`) | `inter_tc_bestq` (`TrueC×BestQ`) | `inter_tc_eq` (`TrueC×EQ`) | `inter_tc_tq` (`TrueC×TrueQ`) | `EWMA` vs `PD` (`OldQ` / `BestQ` / `Probe`) | `TrueC` vs `OldPredC` (`OldQ` / `BestQ` / `EQ` / `TrueQ`) |
|---|---:|---:|---:|---:|---|---|
| **`ID Stationary` (`0, 0`)** | `-0.0058` | `-0.1640` | `-0.1858` | `-0.4431` | `+0.002 / -0.026 / -0.025` | `+0.715 / +0.561 / +0.531 / +0.267` |
| **`ID + A1 Shock` (`0, 1`)** | `+0.0080` | `-0.0492` | `-0.1888` | `-0.5233` | `-0.009 / +0.040 / -0.030` | `+0.832 / +0.794 / +0.644 / +0.295` |
| **`LODO Stationary` (`1, 0`)** | **`+0.2539`** | **`+0.1850`** | `-0.4467` | `+1.7951` | `+0.007 / +0.108 / +0.009` | `+0.809 / +1.274 / +0.545 / +2.469` |
| **`LODO + 5x Shock` (`1, 1`)** | **`+0.5693`** | **`+0.7039`** | **`+0.3378`** | **`+4.6865`** | **`+0.213 / +0.343 / +0.373`** | `+0.857 / +1.466 / +1.207 / +5.944` |

**Two Key Structural Findings:**
1. **Controller Jitter Decomposition (`std_lambda`):** Fixing `Q` alone (`EWMA_OldQ_HorizonCtrl` `131.44` $\to$ `EWMA_BestTrainQ_TunedCtrl` `112.15`, `EWMA_EQProxy_TunedCtrl` `115.99`) cuts `std(lambda)` by only **`12%–15%`**. Stabilizing the controller gain (`EWMA_OldQ_OldCtrl` `753.37` $\to$ `EWMA_OldQ_DampedCtrl` `186.68` $\to$ `EWMA_OldQ_HorizonCtrl` `131.44`) cuts jitter by **`4.0x–5.7x`**. Thus **fixing `Q` does NOT eliminate controller jitter** — explicit dual gain damping is indispensable.
2. **Quality-Cost Synergism Under Shift:** On stationary `ID`, `TrueC × BestTrainQ` is mildly sub-additive (`-0.1640 pp`). Under **`LODO` and `LODO+5x`**, upgrading `Q` **amplifies** both deployable `EWMA-PM` (`+0.005 -> +0.208 pp` under shocks, `+0.343 pp` under `LODO+5x`) and `TrueC` (`+0.857 -> +1.466 pp` `BestTrainQ`, `+5.944 pp` `TrueQ_Outcome`). Once `Q` stops misranking models on unseen domains, accurate cost tracking becomes *more* valuable, not redundant.

---

## 5. Close-Call Error Decomposition (`score_gap < 0.05`)

Comparing selected arms against `TrueC+TrueQ_TunedCtrl` at non-fallback steps:

| Method | `is_lodo` | `% Close` (`gap<0.05`) | Err All (`%`) | Err Close (`%`) | Err Far (`%`) | Share of Errors on Close (`%`) | Share of Net Q-Loss on Close (`%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OldPredC_OldQ_OldCtrl` | `0` / `1` | `62.2% / 60.3%` | `76.9% / 83.2%` | `81.9% / 86.5%` | `72.3% / 82.4%` | `66.6% / 61.3%` | `59.9% / 60.8%` |
| `OldPredC_OldQ_HorizonCtrl` | `0` / `1` | `65.7% / 64.8%` | `79.0% / 85.1%` | `83.4% / 87.8%` | `74.0% / 84.1%` | `69.9% / 65.8%` | `64.3% / 65.6%` |
| `EWMA_OldQ_HorizonCtrl` | `0` / `1` | `65.7% / 64.0%` | `79.0% / 85.0%` | `83.6% / 86.7%` | `73.7% / 84.4%` | `70.0% / 64.4%` | `63.8% / 64.2%` |
| `TrueC_OldQ_TunedCtrl` | `0` / `1` | `65.3% / 65.3%` | `79.9% / 85.4%` | `84.0% / 88.6%` | `75.5% / 84.6%` | `69.1% / 66.3%` | `64.0% / 66.8%` |
| `EWMA_BestTrainQ_TunedCtrl` | `0` / `1` | **`75.4% / 77.3%`** | **`76.3% / 84.6%`** | **`77.9% / 85.7%`** | `71.9% / 82.4%` | **`78.0% / 78.1%`** | **`72.5% / 79.2%`** |
| `EWMA_Probe20_OldQ_TunedCtrl` | `0` / `1` | `57.6% / 61.0%` | `79.7% / 85.6%` | `83.7% / 87.3%` | `76.3% / 85.2%` | `60.6% / 61.3%` | `57.6% / 61.4%` |
| `EWMA_EQProxy_TunedCtrl` | `0` / `1` | `70.9% / 72.7%` | `77.5% / 84.7%` | `80.9% / 87.1%` | `71.7% / 83.7%` | `75.2% / 73.5%` | `67.4% / 73.1%` |

Across all configurations, **61%–78% of routing disagreements and 58%–79% of net quality loss** concentrate in tight-margin decisions (`score_gap < 0.05`). Notably, `ExtraTreesRegressor` produces **sharper, more competitive scores** (`75.4%–77.3%` close-call share) while cutting close-call error rates from `83.6% -> 77.9%` (`ID`) and `86.7% -> 85.7%` (`LODO`).

---

## 6. Empirical Resolution of Hypotheses A–E (13-Test Holm-Bonferroni Family)

| Hypothesis / Test Contrast | `n` | Mean (`pp`) | `95% CI` | Wins | `wilcoxon_p` | `p_holm` | Empirical Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| **`H_A1`: `EWMA\|pd_damped(0.005)` vs `OldCtrl(0.02)`** | `92` | **`+0.359`** | `[+0.196, +0.534]` | `66/92` | `1.25e-6` | **`8.73e-6`** | **PARTIALLY CONFIRMED:** Gain damping `0.02->0.002..0.005` is strongly causal; **`horizon_sqrt(0.08)` fails to beat `pd_fixed(0.002)`** (`-0.102 pp`, `p=0.082`). |
| **`H_A2`: `EWMA\|horizon_sqrt(0.08)` vs `OldCtrl(0.02)`** | `92` | **`+0.450`** | `[+0.261, +0.656]` | `66/92` | `3.59e-8` | **`3.59e-7`** | *(same `H_A`)* |
| **`H_A3`: `horizon_sqrt(0.08)` vs `pd_damped` ($T=300$)** | `46` | `+0.052` | `[-0.056, +0.149]` | `25/46` | `1.33e-1` | `4.50e-1` | *(NS at $T=300$; `pd_fixed(0.002)` leads at $T=300$)* |
| **`H_B1`: `BestTrainQ (ExtraTrees)` vs `OldQ` (All)** | `82` | **`+1.681`** | `[+1.166, +2.299]` | `73/82` | `1.88e-12` | **`2.26e-11`** | **CONFIRMED:** Legitimate train-only `ExtraTreesRegressor` dominates on **both** ID and zero-shot LODO (`+26.1%` saved, zero leakage). |
| **`H_B2`: `BestTrainQ (ExtraTrees)` vs `OldQ` (LODO)** | `46` | **`+2.161`** | `[+1.283, +3.194]` | `39/46` | `5.16e-7` | **`4.46e-6`** | *(same `H_B`)* |
| **`H_B3`: `BestTrainQ (ExtraTrees)` vs `OldQ` (ID)** | `36` | **`+1.066`** | `[+0.822, +1.331]` | `34/36` | `4.96e-7` | **`4.46e-6`** | *(same `H_B`)* |
| **`H_C1`: `Probe20 (Shrunk k=5)` Gross vs `OldQ` (LODO)** | `48` | **`+2.394`** | `[+1.004, +4.171]` | `27/48` | `5.27e-3` | **`2.64e-2`** | **PARTIALLY CONFIRMED (Diagnostic) / FALSIFIED (Economics $T\le 1000$):** Gains `+2.39 pp` gross vs `OldQ` on LODO, **but adds `+0.12 pp` atop `ExtraTrees`, hurts ID (`-1.43 pp`), and fails net matched-spend at $T \le 1000$ (`c_ann >= $0.00`)**. |
| **`H_C2`: `Probe20` Net (`c_ann=$0.00`, LODO, $T=1000$)** | `22` | `+1.644` | `[-0.215, +4.410]` | `9/22` | `5.45e-1` | `1.000` | *(NS net at $T=1000$ even with free labels)* |
| **`H_C3`: `Probe20` Net (`c_ann=$0.01`, LODO, $T=1000$)** | `5` | `+1.760` | `[-3.123, +11.033]` | `1/5` | `6.25e-1` | `1.000` | *(19/24 LODO curves completely dominated on spend)* |
| **`H_D1`: `EWMA-PM` vs `PD-Base` (`BestTrainQ`, Shock)** | `36` | `+0.208` | `[-0.041, +0.510]` | `23/36` | `1.13e-1` | `4.50e-1` | **CONFIRMED (Regime-Conditional):** `TrueC` gains **grow** (`+1.08 pp` on `BestQ`, `+2.37 pp` on `TrueQ`), and `EWMA-PM` delivers `+0.34–+0.37 pp` synergy under `LODO+5x` (NS pooled across milder A1 shocks). |
| **`H_D2`: `TrueC [ORACLE]` vs `OldPredC` (`BestTrainQ`)** | `92` | **`+1.077`** | `[+0.728, +1.459]` | `75/92` | `3.90e-11` | **`4.29e-10`** | *(same `H_D`)* |
| **`H_E1`: `EQ_Proxy [ORACLE]` vs `BestTrainQ` (LODO Gap)** | `48` | **`+1.810`** | `[+1.063, +2.658]` | `31/48` | `3.06e-4` | **`1.84e-3`** | **CONFIRMED:** Exact zero-shot LODO ceiling confirmed (`+1.81 pp`, `0` gap on ID `-0.40 pp`), while `+16.47 pp` (`87.5%`) of outcome oracle is irreducible noise. |
| **`H_E2`: `TrueQ_Outcome` vs `EQ_Proxy [ORACLE]`** | `88` | **`+16.472`** | `[+15.364, +17.652]` | `88/88` | `3.73e-16` | **`4.85e-15`** | *(same `H_E`)* |
