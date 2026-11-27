# Dissertation Addendum (Chapter 8): Fresh External Validation, Decoupled Mixture Falsification, and Acceptance Audit

This addendum extends the dissertation's Two-Regime `BiCaR` empirical study (`EWMA-PM` for tariff shocks; `BiCaR-Shared` for shared linear-backbone domain shifts) by integrating: (i) three zero-overlap fresh external benchmarks (`PB-4`), (ii) regularized RLS (`EFRA-Shared`) and decoupled `Fixed-Share` / `StaleArmExplorer` falsification experiments (`PB-1`–`PB-5`, `16,145` evaluation runs + `1,560` dev runs), (iii) the 22-gate acceptance audit (`G01–G22`), and (iv) a mandatory bibliography correction in `paper/references.bib`.

---

## 8.1 Fresh External Benchmark Validation (`PB-4`)

To test generalization beyond `SPROUT-o3mini`, `RouterBench`, `FusionBench-Train`, and `AutoBench-2026-10`, three wide Parquet matrices totaling `1.246 MB` (`11,010` rows) were curated under strict zero-overlap verification ([fresh_benchmark_report.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/fresh_benchmark_report.md)):
1. **`fusionbench_partial_test_compact.parquet` (`661 × 20`, `14` domains):** Derived from the untouched `ulab-ai/FusionBench` `partial_test` split after removing `13` exact `prompt_hash` and `20` SQuAD 200-char-prefix overlaps (`PB4D`, `5` regimes).
2. **`llmrouter_qa_compact.parquet` (`6,313 × 5`, `3` domains: `popqa`, `nq`, `hotpotqa`):** Derived from `luisrui/LLMRouter-QA-Bench` (`nq_1500x6` + `popqa_1500x6`) with `0/0` prompt-hash and prefix overlap (`PB4A` LODO, `PB4B` 8 price-shock regimes).
3. **`llmrouter_qa_multihop_compact.parquet` (`4,036 × 5`, `2` domains: `musique`, `bamboogle`):** Derived from `bamboogle_1500x6` + `musique_1500x6` with `0/0` overlap (`PB4C` LODO and combined cut).

### Key External Findings
- **Strong External Tariff Adaptation (`PB4B`):** On `PB4B_LLMRouterQA_Price` Ridge (`n=8` regimes), `EWMA-PM` improves post-shock quality by `+3.7595 pp` over `PD-Base` (`7/8` wins, $p_{\text{holm,family}} = 0.04688$), reaching `+13.75 pp` on `QA_02x_Cut_RareExp` and `+13.50 pp` on `QA_Multi_Prov_Rev`. `Receipt-Scalar` (`0.3790`) and `Receipt-IO` (`0.3787`) top `Agg-FS-PerModel` (`0.3777`) and `EWMA-PM` (`0.3763`) whenever token counts and pricing are exposed.
- **Fresh QA-LODO Null (`PB4A` and `PB4C`):** Although `TrueC-PD` reveals `+4.69` to `+5.65 pp` oracle headroom on `PB4A_LLMRouterQA_LODO` and `+1.21` to `+2.46 pp` on `PB4C_MultiHop_LODO`, every receipt-only calibrator averages `~0.00 pp` (`Agg-FS-PerModel`: `+0.03 pp` Ridge, `-0.25 pp` HGB on `PB4A`; `-0.44 pp` Ridge, `+0.11 pp` HGB on `PB4C`), establishing that the 8-dim `bicar_ctx` SVD projection cannot capture query-specific output-token variance in unseen QA domains (`LogMAE = 0.5017–0.5228`).
- **`PB4D` Power Caveat:** `PB4D_FusionBench_PartialTest` bootstrap-resamples `661` clean rows to $T=1000$ across only `n=5` regimes ($p_{\min} = 0.0625$), yielding statistically null results (`p = 0.625` Ridge, `0.313` HGB for `Agg-FS-PerModel`), and `run_final_evaluation.py:623` loads token arrays without passing `Receipt-Scalar`/`Receipt-IO` into `eval_methods`.

---

## 8.2 `EFRA-Shared` Control and Falsification of `Fixed-Share` / `StaleArmExplorer`

1. **`EFRA-Shared` (`Salgado et al., 1988`) Control:** Across `PB1_LongHorizon5000` (`3,500` dormant steps), `EFRA-Shared` achieves the highest stability quality (`0.63991`, `LogMAE = 0.17324`), outperforming `BiCaR-Shared` (`0.63418`, `0.19556`) and `Agg-FS-PerModel` (`0.63490`, `0.18440`), and edges out `Agg-FS-PerModel` on `PB-1` non-dev Ridge mixed (`+0.4671 pp` vs. `+0.3257 pp`). However, it fails on price shocks (`PB-2`: `-0.1688 pp`; `PB-4` Ridge: `0.3659` vs. `PD-Base` `0.3671`), confirming it belongs in the contextual domain-shift column alongside `BiCaR-Shared`.
2. **Falsification of `Agg-FS-PerModel` Dual-Regime Dominance (Option A Demoted):** Under `33`-test Holm-Bonferroni control across 5 disjoint families (`F1–F5`), `Agg-FS-PerModel` (`+1.3682 pp`, `36/46` wins, $p_{\text{holm,global}} = 0.04814$) and `Agg-Equal-Log` (`+1.1091 pp`, `34/46` wins, $p_{\text{holm,global}} = 0.02679$) pass global Holm **only** against uncalibrated `PD-Base` on `PB-4` Pooled. Head-to-head against `EWMA-PM` (`F3_Fresh_H2H_vs_EWMA`), `Agg-FS-PerModel` fails completely (`+0.1266 pp`, `19/46` wins, `p = 0.96742`, $p_{\text{holm,family}} = 1.000$); on `PB-2` (`n=10`) it is `+0.1370 pp` (`4/10` wins, `p = 0.92188`); and on non-dev `{202, 303}` `PB-1` Ridge mixed (`n=10`) it **statistically loses to `BiCaR-Shared`** (`-0.1094 pp`, `3/10` wins, `p = 0.04883`). Moreover, it is within `0.007–0.04 pp` of `Agg-FS-Global` on `PB-1` and `PB-4` HGB ($p = 0.232–0.695$) while costing `0.66435 ms/q` online (`9.33x` slower than `EWMA-PM` at `0.07117 ms/q`; [pb5_latency_clean.json](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/results/pb5_latency_clean.json)).
3. **Falsification of `StaleArmExplorer` (Options B and C Rejected):** Although `budget_aware_stale` reduces synthetic `PB-2` rare-arm cut delay (`248.4 -> 54.4` steps on `0.2x claude35`; `535.4 -> 79.2` on `multi_prov_rev`) and outperforms `EWMA-Periodic40` (`+1.1626 pp`, `42/46` wins, $p < 10^{-5}$ on `PB-4`), out-of-sample evaluation shows net harm: `Agg-FS-PM+Explore` loses to `Agg-FS-PerModel` on `PB-1` Ridge mixed (`-0.1298 pp`, `3/10` wins, `p = 0.02734`), `PB-2` (`-0.1156 pp`), `PB-4` (`-0.0825 pp`), `T=5000` (`0.63187` vs. `0.63490`), and **`4/4` `PB-5` Pareto scenarios**. On fresh `PB-4` cut/rare/multi-revision regimes, `EWMA-BA-Explore` has a slower mean discovery delay (`323.02` steps) than passive `EWMA-PM` (`306.94`) and `Agg-FS-PerModel` (`293.58`).
4. **AutoBench Heavy-Tail Breach:** On `PB3_AutoBench501535`, `Agg-FS-PerModel` reaches `max_br = 1.3729` (`p99 = 1.3125`, `4.17% > 1.10`) and `1.2879` even with train-only `p99Guard` (vs. `TrueC-PD` `1.0264`), while all calibrators score below `PD-Base` due to negative `corr(C,Q)` (`19/20` models, mean $r = -0.2085$).

---

## 8.3 Acceptance Gates Audit Summary (`G01–G22`) and Final Verdict

Across the 22 pre-specified governance, statistical, reproducibility, and safety gates ([acceptance_gates_G01_G22.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/acceptance_gates_G01_G22.md)), Path B records **`9 PASS · 9 CONDITIONAL · 4 FAIL`**:

| Outcome | Gate IDs | Summary Basis |
|---|---|---|
| **`PASS` (`9`)** | `G01, G02, G03, G04, G05, G06, G18, G20, G21` | `9/9` protocol lock SHA-256 match; honest novelty separation & citation audit; verified Gauss–Seidel/stale proofs; `0/0` fresh overlap; dev barrier on split `101`; `19/19` tests passing & `1e-15` firewall invariance; `T=5000` stability; full negative reporting; Rule D ablation completeness. |
| **`CONDITIONAL` (`9`)** | `G07, G08, G11, G12, G13, G15, G16, G19, G22` | `Receipt-Scalar`/`IO` beat log-bill calibrators on token tariffs (and omitted on `PB4D`); `Agg-FS-PerModel` ties `BiCaR-Hier-Clip` on `PB-2` overall; `PB-2` non-dev fails family Holm; `PB-4` passes vs. `PD-Base` only while failing H2H vs. `EWMA-PM` and QA-LODO; fresh `PB-4` cut delay unimproved; `33`-test global Holm passes only vs. `PD-Base`; mild `PB-1` spend confounding ($\rho = +0.0945, p = 0.0385$); `9.33x` mixture step latency; reconciliation pending outside `path_b/`. |
| **`FAIL` (`4`)** | `G09, G10, G14, G17` | **G09:** Fails dual-regime dominance over `EWMA-PM` (`p = 0.9674` fresh) and loses to `BiCaR-Shared` on non-dev `PB-1` (`p = 0.0488`). **G10:** Fails non-dev `PB-1` LODO Holm (`p_holm = 0.4199`). **G14:** Exploration fails net quality and `4/4` `PB-5` Pareto curves. **G17:** `AutoBench` tail breaches reach `1.3729x` (`1.2879x` with `p99Guard`). |

- **Adopted Dissertation Verdict — Option E (Primary) + Bounded Option D (Fallback):** Retain the dissertation's original Two-Regime `BiCaR` core (`EWMA-PM` for tariff drift; `BiCaR-Shared` / `EFRA-Shared` for linear-backbone domain shifts; `Receipt-IO`/`Receipt-Scalar` when token counts and tariffs are exposed), integrated with the `PB-4` external validation and honest falsifications of `Fixed-Share` superiority and `StaleArmExplorer`. Note `Agg-Equal-Log` (zero extra hyperparameters, $p_{\text{holm,global}} = 0.02679$ vs. `PD-Base` on `PB-4`, yet lagging on `PB-2` hike recovery `455.7` vs. `180.6` steps) or `Agg-FS-Global` strictly as a conditional convenience wrapper if manual regime switching is unavailable.

---

## 8.4 Mandatory Bibliography Correction (`arXiv:2604.09613` $\to$ `arXiv:2604.08075`)

Verification of [literature_and_novelty_matrix.md](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/path_b/reports/literature_and_novelty_matrix.md) identified that the existing bibliography (`paper/references.bib` entry `Chen2026PoolRouting`, cited as `[42]` in `paper/research_paper.md` and `[61]` in `thesis/mtech_thesis.md`) references `arXiv:2604.09613` (*Token-Budget-Aware Pool Routing for Cost-Efficient LLM Inference*, Huamin Chen, Xunzhuo Liu, Junchen Jiang, Bowei He, Xue Liu). That preprint was **withdrawn on 2026-04-14 (v2)** with the arXiv comment *"duplicate of arXiv:2604.08075"*.

All updated manuscripts and the final bibliography revision must replace `arXiv:2604.09613` with the canonical active record:

> **Canonical Entry:** Xunzhuo Liu, Bowei He, Xue Liu, Andy Luo, Haichen Zhang, and Huamin Chen. *"Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving."* `arXiv:2604.08075`, submitted April 9, 2026.

Note the updated title (*Dual-Pool Token-Budget Routing for Cost-Efficient and Reliable LLM Serving*) and author ordering (`Xunzhuo Liu` first author; `Andy Luo` and `Haichen Zhang` included; `Junchen Jiang` absent).
