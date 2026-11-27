# Chronological Research Reconstruction (`Original` -> `Rescue` -> `Path B` -> `Omega v2` -> `Omega v3` -> `Omega v4`)

**Registry Anchor:** `PROJECT OMEGA INFINITY` / Department A (`A002`, `A003`, `A004`, `A007`, `A010`)
**Pinned Repository State:** Local `omega-infinity-final` (`fecbd1822c550ac43eb6e9af43dc5f50868fb4da`) = Remote GitHub `main` (`9514d5718ee8f2183dbeaf638c6b96a957873d8b`)
**Audit Scope:** Strictly retrospective reconstruction from tracked code, manifests, git logs, and archived CSVs (`BiCaR_scientific_audit.md` §G, §N; `Project_Omega_Final_Review.pdf`).

---

## 1. Cross-Phase Protocol Lock & Git Provenance Summary

| Phase | Branch / Directory | Protocol Lock & Git SHA(s) | Lock Integrity Verdict | Dataset / Split Footprint |
|---|---|---|---|---|
| **1. Original** | `main` (`src/`, `experiments/`, `state/`) | `state/experimental_protocol.json` (`2026-11-26T15:18:00+05:30`); Git `3b1961a` (`3b1961ac97c78bbd7519d8fc7d09a57b2fef58d0`, epoch `1795708943`) & `5486719` (`epoch 1795711297`) | **POST-HOC SNAPSHOT** (zero pre-run Git commits; Suites 1–4 reclassified Retrospective Post-Pilot after Stage F exposed `85%` SPROUT / `50%` RB) | `8` files in `data/raw/`; `16,760` runs (`1,360` streams) |
| **2. Rescue** | `main` (`rescue/`, `rescue_v3/`) | `rescue/prospective_protocol.json` (`18:51:30` + `4` pre-launch amendments up to `18:58:11`, launch `18:58:15`); Git `3b1961a` / `5486719` | **LOCAL APFS TIMESTAMPS ONLY** (no pre-run Git lock; `inspected_prior_to_lock: false` imprecise; literal `fired: false` trigger overturned to `SUBSTANTIVELY FIRED`) | Added `fusionbench_compact` (`6,286x123`) & `autobench_2026_*` (`201` joined positive-cost prompts × `20` LLMs); `24,025` prospective runs (`3,395` streams; `40,785` cumulative) |
| **3. Path B** | `path-b-research` (`path_b/`) | `3b263a2` (`epoch 1795713833`) froze code/protocol -> `path_b/config/frozen_protocol_lock.json` (`9/9` SHA-256, `22:53:55+05:30`) committed in `7991bbe` (`epoch 1795713844`) | **TRUE PRE-EVALUATION GIT LOCK** before `run_final_evaluation.py` | `1,560` dev (`seed=101`) + `16,145` eval runs; added `fusionbench_partial_test` (`661`), `llmrouter_qa` (`6,313`), `llmrouter_qa_multihop` (`4,036`) |
| **4. Omega v2** | `omega-adaptive-discovery` (`omega_inf_v2/`) | `omega_inf_v2/config/frozen_protocol_lock_v2.json` (`13/13` SHA-256) committed in `272be66` (`epoch 1795723743`) | **TRUE PRE-EVALUATION GIT LOCK** prior to EV-1..EV-5 | `5,946` dev (`seed=101`, eliminating `30` candidates) + `13,644` eval (`EV1..EV5`); added `fusionbench_think_test` (`126`), `llmrouterbench_frontier` (`4,303`), `llmrouterbench_winogrande` (`1,267`) |
| **5. Omega v3** | `omega-bottleneck-v3` (`omega_inf_v3/`) | Branch checked out `272be66` (`v2`); `frozen_protocol_lock_v3.json` (`11/11` SHA-256) & outputs committed post-hoc in `aca4d80` (`epoch 1795769063`) | **NO PRE-EVAL GIT LOCK** (post-hoc commit; `reproduce_v3.py` matched `283` rows at `4.547e-13`, `65/65` pytest) | `64,248` dev (`D1..D4`) + `22,404` eval (`EV1..EV5`); added `r2bench_routerarena` (`8,392x52`, 18 domains), `xroutebench_memory_ts` (`2,680x77`, 3 domains) |
| **6. Omega v4** | `omega-infinity-final` (`omega_inf_v4/`) | `research_state_registry_v4.json:7` lists stale `272be66`; `.git/logs/HEAD:11` shows v4 code + design + 7 CSVs co-committed in `fecbd18` (`epoch 1795769064`), tree = `9514d571` | **POST-HOC CO-COMMIT + REGISTRY DRIFT** (`110/110` pytest reported; `46/46` manifest omits `9` of `55` v4 files; `reproduce_v4.py` mismatches `5/6` documented slices) | Zero new datasets; reuses `{202,303}`, `Sealed25`, `Frontier Held25`, `R2/xRoute seed=202`; `12,880` causal + `11,310` factorial + `4,775` tournament + `15,720` probe rows |

---

## 2. Phase-by-Phase Scientific Reconstruction

### Phase 1: Original (`main`)
- **Objective & Hypotheses (`state/hypothesis_registry.json:3-36`):** Establish `BiCaR` (hierarchical/contextual log-cost residual calibration atop `PD-Base` with $\eta=0.02$) to prevent online RLS blow-up (`H4`), outperform `Static-Lambda`, `OSPR`, `Hull-Pruned-PD`, and `PD-Base` under heterogeneous domain/price shifts (`H1–H2`), verify uniform-shift invariance $\le 0.50\text{ pp}$ (`H3`), and characterize reasoning-token variance (`H5`).
- **Key Verified Results:**
  - Bounded-Gram Ridge (`reg_sh=30, reg_m=15, gamma_sh=0.992, gamma_m=0.985`) prevents covariance blow-up (`BiCaR-UnboundedRLS` & `Joseph-Unreg-RLS`: `min_eig=-5.89e3`, `max_eig=1.246e15`, `-2.45` to `-13.78 pp`, `14` `exp` overflows).
  - Baseline failures verified: `OSPR -5.28 pp`, `Hull-Pruned-PD -7.59 pp`, `Static-Lambda -5.24 pp` (`23.68%` fallbacks), `RunningAvg-PM -0.040 pp`, `MLP(max_iter=40)` unconverged (`src/models/predictors.py:55-61`).
- **Where Complexity & Claims Diverged from Evidence:**
  - Pre-registration did not exist (`3b1961a` committed post-hoc); Stage F had already exposed `85%` SPROUT and `50%` RouterBench.
  - Headline `"+1.64 pp"` (`RB_MBPP_mixed`) was over `PD-Base` ($\eta=0.02$), not `EWMA-PM` (falsified across `9` places in `thesis/`, `paper/`, `README.md`), and `BiCaR-Hier-Clip` failed universality in Phase 2.

### Phase 2: Rescue (`rescue_v3`)
- **Objective & Hypotheses (`state/hypothesis_registry.json:37-59`):** Respond to the 6-agent post-review audit (`Rescue v3.0`), test prospective external benchmarks (`FusionBench`, `AutoBench-2026-10`), fix `deepseek-r1` `$0.55/$2.19` pricing mismatch (`eff_scale`), and evaluate `EWMA-PM` vs `BiCaR-Hier-Clip` and `BiCaR-Shared`.
- **Key Verified Results:**
  - `EWMA-PM` beats `BiCaR-Hier-Clip` on `8/9` pooled shock models (`-0.1226 pp, p=0.01172`) and `5/5` `S2B` models (`-0.1933 pp`), while `BiCaR-Hier` leaks `75/173 = 43.35%` (`+0.212 nats`) across arms via collinear intercepts (`Psi[:,0]=1`, `Psi_m[:,0]=1`), Gauss-Seidel updates, and `3.40x` slower `gamma_m=0.985` (`src/routing/bicar.py:146-153,225-257`).
  - `BiCaR-Shared` leads legacy-Ridge LODO on `FusionBench` (`8/8`, `p_Holm=0.0469`) and `RB:MBPP` (`+1.64`/`+1.86 pp`), while `HistGBR` shows null online calibration (`p_Holm=1.0`).
  - `R05` verified `6,945` byte-identical rows (`13/13` pytest).
- **Where Complexity & Claims Diverged from Evidence:**
  - `prospective_protocol.json:8-9` (`inspected_prior_to_lock: false`) was imprecise (summary CVs/units were screened prior to lock), and `4` amendments occurred locally within `7` minutes before launch without Git locks.
  - Reframed to Option 2 (Two-Regime + Predictor-Capacity Trade-Off), yet `README.md` (`"6/7 virgin +0.414 pp"`) and `thesis/mtech_thesis.md` still overstate the `7` unseen-split holdouts (`paper/research_paper.md:293,309` reports `p_Holm=0.5156` NS; global 42-test LODO `p_Holm=0.328`).

### Phase 3: Path B (`path_b`)
- **Objective & Hypotheses (`path_b/config/frozen_protocol.json:117-123`):** Test whether Fixed-Share log-loss expert aggregation (`Agg-FS-PerModel` blending `EWMA-PM` + `BiCaR-Shared`, Option A) or budget-aware stale-arm probing (`StaleArmExplorer`, Options B/C) outperforms Option E (Option 2).
- **Key Verified Results:**
  - **Options B/C REJECTED:** `StaleArmExplorer` loses on `PB-1` (`-0.130 pp, p=0.0273`), `PB-2` (`-0.116 pp`), `PB-4` (`-0.082 pp`; cut discovery `323.0` vs `306.9` steps), `4/4` `PB-5` Pareto curves (`1.1–12.75%` probe tax).
  - **Option A DEMOTED:** `Agg-FS-PerModel` loses to `BiCaR-Shared` on `PB-1` (`-0.1094 pp, p=0.04883`), is NS vs `EWMA-PM` on `PB-4` (`p_Holm=1.0`), runs `9.33x` slower (`0.664 ms/q`), and hits `max_br=1.3729x` (`PB-3`).
- **Where Complexity & Claims Diverged from Evidence:**
  - `LogMAE` expert aggregation optimizes bill accuracy rather than KKT decision boundaries (`argmin/argmax`).
  - `path_b/src/stats.py` curve-level pairing shares prompt streams, and `PB4D` (`run_final_evaluation.py:623,667`) loaded token data without passing it to `Receipt-Scalar`/`IO` while bootstrapping `661` prompts to `T=1000`.

### Phase 4: Omega v2 (`omega_inf_v2`)
- **Objective & Hypotheses (`frozen_protocol_v2.json:133-196`):** Test `14` nonlinear/factorized offline cost predictors (`Spline-Ridge`, `GammaGLM`, `HistGBR-Gamma`), `FTTC-Receipt-PM/Shared` (Option D), `12` online calibrators (`Adaptive-EWMA-PM`, `SignRun-EWMA`, Option A), and `ACI-Q90` conformal risk guard (Option E) against `24`-test global Holm (`Rule D`: $\ge 0.05\text{ pp}$ or $p_{\text{Holm}} < 0.05$).
- **Key Verified Results:**
  - **`EV-1A` Cost-MAE / Decision Decoupling:** Cutting `LogMAE` by `18.7%–23.8%` moved matched routing quality by `-0.0268` to `-0.2723 pp` (`p >= 0.39`, `p_Holm=1.0`).
  - **Option D (`FTTC`) REJECTED:** Loses to `EWMA-PM` on `EV-3` (`-0.1084 pp`), `EV-2` (`-0.1222 pp`), `EV-5` (`-0.2073 pp`); `Factorized-Token-Ridge` adds `+23% LogMAE` and `1.37–1.89x` Duan smearing; `FTTC-Shared` drops `-2.38 pp` on `ThinkTest`.
  - **Option E (`ACI-Q90`) REJECTED:** Loses to `TrainP99` (`2/36, p_Holm=0.001228`) due to `q_init=0.0` + `-0.008`/step decay clamped at `0.0` (`omega_inf_v2/src/risk_control.py:67,79,86-94`).
  - **`SignRun-EWMA`:** Passed `F3` family Holm (`+0.0943 pp, p=0.0349`) under $\eta=0.02$, failed 24-test global Holm (`0.3316`), and failed replication once controllers were damped (`v3/v4 p_holm=1.0`).
- **Where Complexity & Claims Diverged from Evidence:**
  - Demonstrated that fixing $\hat{C}$ MAE under a weak fixed $\hat{Q}$ yields zero/negative routing value; `fusionbench_think_test` (`126` rows) was found to share `122/126` canonical stems with `fusionbench_partial_test`.

### Phase 5: Omega v3 (`omega_inf_v3`)
- **Objective & Hypotheses (`frozen_protocol_v3.json:55-111`):** Causal bottleneck decomposition (`D1–D4`) across `64,248` dev + `22,404` eval runs adding `R2-Bench` (`8,392x52`) and `xRouteBench` (`2,680x77`), testing `pd_damped(0.005)`, `TrainP99`, historical API tariffs (`A1`), length residuals (`B1`), and sparse quality feedback (`B3`).
- **Key Verified Results (Surviving):**
  - `pd_damped(0.005)` improves `EV1` (`27/30, +0.2391 pp`, `99.5%` from damping `PD-Base` `+0.2380 pp`) and `A1` (`22/24, +0.4118 pp`).
  - `B1-LengthResid` falsified (`35–51%` cap confounding; `R2-Bench` `2048` cap `477` hits; `SPROUT` `8192/8196` cap `11,371` hits; stationary `|ACF_1|<=0.014`, `EV5 p_Holm=1.0`).
  - `B3-AlertTriggered-SparseQ` falsified (`-0.9188 pp` cold death, `p_Holm=8.49e-7`).
  - `D3` cost shaping (`UnifMult` `0.000e+00` identical reparameterization, `VarInflate -0.2212 pp`) and `v3 mirror_exp` (`-1.62` to `-1.78 pp`, `29.8%` fb due to `diff_norm` pre-clipping) falsified.
- **Where Complexity & Claims Diverged from Evidence (Retracted / Contradicted):**
  - **`E_Q_Proxy` Leakage (`+2.05 pp` / `+8.08 pp` FB LODO):** `fit_oof_eq_proxy` (`exp_d1_oracle_headroom.py:135-241,495-496`) pooled `[tr, va, te, ood]` via `KFold(shuffle=True)` with domain OHE and empirical `dom_means`, leaking `68.5%` overall (`95.0%` FB LODO, `112.8%` RB LODO).
  - **`F3` `34/34` Omission:** Excluded `V3_EV2C_WinoGrande_HeldOut` (`T=600, -0.2482 pp` loss).
  - **`OfflineLP_TrueCQ` Bug:** Invalid spend on `168/460` rows (up to `11.51x`).
  - **`TrainP99` Soft Guard:** Still breached `Frontier_Tight` (`1.69–2.05x`).
  - **`A1` Tariff Snapshots:** Mixed `o3` ratio onto `o3-mini`, collapsed Gemini preview thinking tiers, and used `t=T//3` synthetic timing.

### Phase 6: Omega v4 (`omega_inf_v4`)
- **Objective & Hypotheses (`final_decision_report_v4.md`):** Adversarial self-audit + causal overhaul (`Option G`) across `H_A` (`horizon_sqrt 0.08/sqrt(T)` vs `pd_fixed(0.002)`), `H_B` (train-only quality predictor tournament + `id_val` calibration), `H_C` (few-shot target-domain probe economics), `H_D` (`TariffInformed` vs token noise), and `H_E` (`E_Q_Proxy` leakage audit).
- **Key Verified Results (Descriptive / Internal Replay):**
  - Retracted `v3 E_Q_Proxy` (`68.5%` leakage) and quantified `TrueQ_Outcome` outcome-noise gap (`+16.47 pp`, `87.5%`, though dependent on weak representation).
  - `ExtraTreesRegressor` beats legacy `OldQ` by `+1.6806 pp` (`73/82` finite curves, `10/92` unscored) and `Ridge-Dense` by `+1.3998 pp` (`16/20`, `3` `NaN`).
  - Controller damping (`0.08/sqrt(T)` or `pd_fixed(0.002)`) adds `+0.45–+0.56 pp` over `pd_base(0.02)`, with `horizon_sqrt` tying `pd_fixed(0.002)` (`+0.0103 pp, p=0.990`; cluster TOST `p=2.41e-14`) and losing `WinoGrande T=600` (`-0.0994 pp`).
  - `id_val` `Platt`/`Isotonic`/`Intercept` calibration degrades routing (`-0.17` to `-1.75 pp` in v4 report; `-0.088` to `-1.197 pp` in forensics); `Probe20` fails short-horizon economics (`27/40` $T^*=\infty$, `0/40 <=1000` at $c_{\text{ann}} \ge \$0.01$, `+0.1175 pp` atop `ExtraTrees`); `TariffInformed` adds `+0.1036 pp` leaving `+0.9390 pp` (`~90%`) in `out_tok_true`.
- **Where Complexity & Claims Diverged from Evidence (Audit P0 Findings):**
  - **Prior Split Exposure (`U23`):** `v4` reuses `{202,303}`, `Sealed25`, `Frontier Held25` (`79.35%` overlap / `853/1075` reported in Wave 1), and `R2/xRoute seed=202` (`100%` prior `v3` exposure)—making `v4` strictly retrospective.
  - **Curve-Wise Pseudoreplication (`U30`) & Null Calibration:** Clustering (`150 -> 20` clusters) renders `EWMA-PM` vs `PD-Base` NS and **TOST-equivalent within $\pm 0.30\text{ pp}$** (`+0.0872 pp, tost_p=0.0139` under `horizon_sqrt`; `+0.0736 pp, tost_p=0.0032` under `pd_damped`). `BiCaR-Shared` vs `PD-Base` is NS (`+0.2158 pp, p=0.3118`), driven by `RouterBench`. `BestTrainQ_vs_OldQ` across `5` independent benchmark families has exact sign-test `p=0.0625` (vs published `p_Holm=2.26e-11`), and `ExtraTrees` vs `Domain-Mean` (`+1.3062 pp`) loses `93%` of its margin excluding top-2 outliers (`+0.1048 pp` remaining; `-0.69%` matched-quality savings).
  - **Unaligned 4-Way Interaction (`exp_causal_bottleneck_v4.py:698-712`):** Common-spend 4-way interaction collapses from `+0.3432 pp`/`+0.7039 pp` to **`+0.0145 pp`** overall (`tost_p=0.0024` equivalent within $\pm 0.30\text{ pp}$) and **`-0.2506 pp`** in `LODO+5x`.
  - **Code & Reproduction Defects:** Outcome-selected shock arm (`exp_controller_and_factorial.py:552`), non-monotone `calibrate_static_lambda` (`src/routing/policies.py:178-215`), `OfflineLP_TrueCQ` infeasibility/tie bugs (`168/460 > 1.00005`), soft `TrainP99` guard (`max_br` up to `2.1352x`), `9` omitted files in `artifact_manifest_v4.json`, `5/6` slice mismatch in `reproduce_v4.py` vs `clean_room_reproduction_v4.md`, and unpinned `requirements.txt`.

---

## 3. Section G Disposition Matrix (`BiCaR_scientific_audit.md` §G & `Project_Omega_Final_Review.pdf` §K)

| Component / Lineage | Empirical Outcome | Complexity | Disposition |
|---|---|---|---|
| **PD Pacer on Realized Cost** (`lambda` dual update) | Core decision/pacing rule; absorbs uniform cost scaling | Low | **KEEP** |
| **Tuned Fixed Gain** ($\eta \approx 0.002\text{–}0.005$) | Largest robust controller lever (`+0.46 pp` over $\eta=0.02$, `19/20` clusters) | Low | **KEEP** (replace `horizon_sqrt` complexity; archive `horizon_sqrt`/`anytime`/`pathwise`) |
| **Per-Model `EWMA-PM`** | Equivalent to `None` within $\pm 0.30\text{ pp}$ overall (`tost_p=0.0139`); targeted lever for asymmetric shocks | Low | **KEEP (SIMPLIFY)** as optional switched intervention |
| **`ExtraTreesRegressor` vs Best Simple Source Prior** (`Domain-Mean` / `Global-Mean` / `Ridge`) | `+1.68 pp` over legacy `OldQ`; `+1.31 pp` vs `Domain-Mean` (`+0.10 pp` excl. top-2) | Low–Medium | **KEEP** `ExtraTrees` + strongest simple prior for P1; **ARCHIVE** rest (`BTL`, overfitters) |
| **`BiCaR-Shared`** | Linear-backbone covariate shifts (`RB:MBPP`); NS overall after damping (`+0.22 pp`, `p=0.31`) | Medium | **SIMPLIFY / ARCHIVE** as targeted contrast or negative result |
| **`TrainP99` Guard** | Reduces mean overrun frequency (`7.67% -> 5.00%`); soft guard (`1.58x`–`2.14x` worst ratio) | Low–Medium | **KEEP / REPAIR** as labelled soft ablation (drop hard-cap claims); **ARCHIVE** `ACI-Q90` |
| **`TariffInformed` & `TrueC` / `TrueQ` / `OfflineLP`** | Separates known-tariff vs receipt-only vs outcome noise | Medium | **REPAIR** (`LP` tie-break/infeasibility, exact tariff counterfactual, information-class labels); **ARCHIVE** `E_Q_Proxy` (retracted) |
| **`BiCaR-Hier`/`Clip`, `UnboundedRLS`, `Joseph-RLS`, `OSPR`, `Hull-PD`, `Static-Lam`** | Collinear leakage (`43.35%`), SPD blow-up, or `-5.3` to `-7.6 pp` failure | High | **REMOVE FROM CORE / ARCHIVE** as origin & failure evidence |
| **Path B (`Agg-FS`, `StaleArmExplorer`), `v2` (`FTTC`, `EV-1A` 14 cost predictors, `SignRun`, `ACI-Q90`), `v3` (`B1-Length`, `B3-SparseQ`, `D3` shaping, `mirror_exp`), `v4` (`Platt`/`Isotonic` cal, `Probe20`)** | Verified nulls, objective decoupling, bandit censoring, ranking distortion, or negative ROI | Medium–High | **REMOVE FROM CORE / ARCHIVE** as verified negative results (`22` ledger findings) |
