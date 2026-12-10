# Executive Scientific Verdict (`PROJECT OMEGA INFINITY`)

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.



**Official Thesis Title (Unchanged):** *"Online Cost Calibration for Budget-Constrained Multi-LLM Routing: A Theoretical and Empirical Study of Price Drift, Domain Shift, and Predictor Strength"*  
**Pre-Registered Locks:** [`prereg.yaml`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg.yaml) (`bd63f69`) + [`prereg_v2_amendment.yaml`](file:///Users/adityasharma/Downloads/my%20mtech%20thesis/omega_absolute/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg_v2_amendment.yaml) (`bf631dd`).

> **Scope & Counterfactual Disclosure:**  
> All price-perturbation and tariff-shift runs (`ID_TariffShift`, `LODO_TariffShift`, `X5_v2` sweeps, `ActiveHike5x_HardStop`) are explicitly counterfactual cost-multiplier simulations (`"counterfactual": true`) overlaid on authentic prompts, model quality outcomes, and token counts across `15` zero-detected-overlap fresh domains (`4,323` `xRouteBench-Generic` + `5,725` `LLMRouterBench-Untouched20` rows). Our conclusions apply strictly to **centralized, unbidded fixed-price-sheet LLM routing with zero online quality labels** (contrasted against provider-bidded `EA-RAM arXiv:2608.12719`, decision-aligned ranking `EquiRouter arXiv:2602.03478`, and pathwise hard-stop `ADP-HT arXiv:2611.05835`).

---

## 1. Pre-Registered §5 Decision Gate & Thesis Positioning

Applying the pre-registered Second-Examiner §5 decision rule (`prereg_v2_amendment.yaml`):
- **Rule:** Lock **Path D** (universal stationary TOST equivalence within `±0.25 pp`) *only if* `E3_EWMA_vs_None` passes `±0.25 pp` TOST (`tost_p < 0.05`) under stationary fresh workloads AND `X5_v2` confirms uniform-scale absorption; otherwise lock **Path B** (disciplined empirical boundary + negative-result characterization).
- **Observed Result (`X4_v2`, `n=14` supported clusters):** Under `LODO_Stationary`, `E3_EWMA_vs_None = +0.0625 pp` (`CI95 [-0.2113, +0.3390]`, `tost_p = 0.1009`); under `ID_Stationary`, `E3_EWMA_vs_None = -0.0701 pp` (`CI95 [-0.6381, +0.3901]`, `tost_p = 0.2595`). Because both primary `±0.25 pp` TOST gates are statistically inconclusive at `n=14` (point estimates near zero, CI slightly wider than `±0.25 pp`), **Path B (Disciplined Empirical & Negative-Result Characterization)** governs our final claims alongside **zero algorithmic novelty** over `DualPool2026` (`arXiv:2604.08075`), `Balseiro2023OR`, `D-LinUCB`, and `ADP-HT`.

---

## 2. Four-Regime Answer & Clean 3-Point Viva Defense

1. **Pillar 1 — Stationary & Uniform Cost Scale (Small / Inconclusive; equivalence not shown):**  
   On stationary fresh workloads (`X4_v2`), receipt-only `EWMA-PM` yields `-0.0701 pp` (ID) and `+0.0625 pp` (LODO, `p = 0.626–1.0` vs `0`; `X2` retrospective `n=20` was `+0.0736 pp`, `tost_p = 0.0032` at `±0.30 pp`). Under fixed nominal dollar budgets in `X5_v2` (`uniform_kappa_{0.5,2.0,4.0}`), dynamic dual pacing absorbs uniform cost misprediction cleanly (`EWMA-PM` `+0.067 / -0.040 / -0.012 pp`, `p = 0.502–1.0`), whereas `StaticLambda_Safe` suffers catastrophic budget collapse (`mean_br = 2.68x`, `60.44%` >1.05x overruns, `max_br = 33.98x`).
2. **Pillar 2 — Asymmetric Cost Drift vs Predictor Strength (`E1`, `E3`, `E4`):**  
   Receipt calibration helps significantly when cost distortion is strongly asymmetric and in-distribution (`ID_TariffShift`: **`+2.4432 pp` mean / `+0.8377 pp` med, `14/14` wins, `p = 0.00012`, `+8.46%` equal-quality savings at `100%` coverage**) or under severe out-of-domain arm dispersion (`hetero_arm_sigma_1.0`: **`+1.0350 pp`, `11/14`, `p = 0.0040`**), while cutting LODO tariff-shift `>1.05x` overruns from `23.56%` to `10.22%`. Outside strong asymmetric shift, **offline quality prediction dominates**: `ExtraTrees` beats `BestSimple` (`+2.0079 pp` LODO Stationary, `E4 = +1.9956 pp`, `10/14`, `p = 0.068`), significantly outperforms `HistGBR` (`+3.0432 pp`, `13/14`, `p = 0.0006`) and paced `Random2ModelMix` (`+2.1360 pp`, `p = 0.013` LODO Stat; `+4.4987 pp`, `p = 0.042` ID Stat), whereas tuning dual step size (`E2`: `ValTuned` vs `0.02`) adds only `+0.0123 pp` on fresh LODO.
3. **Pillar 3 — Unrecoverable Output-Length Floor & Soft Guards vs Hindsight-Admission Diagnostic:**  
   Zero-mean i.i.d. noise (`X5_v2`) cannot be recovered by receipt calibration (`-0.067` to `+0.448 pp`, NS), leaving a large clairvoyant gap (`TrueC [ORACLE] - TariffInformed = +5.9255 pp` on `LODO_TariffShift`, `13/15`, `p = 0.00031`). Under soft budgets, `TrainP99` cannot prevent single-trace tail breaches (`2.7779x` in `X1`, `Prop 5`); under the hindsight-admission diagnostic (`max_br = 1.0` by construction because it sees the bill before admitting; not deployable; legacy `bf = 0.30` was really `0.275`), `RepairedGuard_TrainP99_HS` improves query completion (`88.86% -> 97.18%` under `ActiveHike5x`, `62.26` vs `59.61 pp`).

---

## 3. Governance & Submission Status

| Axis | Verdict | Evidence / Reason |
|---|---|---|
| **M.Tech Thesis (Inside `PROJECT_OMEGA_INFINITY`)** | **DEFENSIBLE AS `C02` EMPIRICAL STUDY** | Clean `15`-domain `X4_v2`/`X5_v2` evidence, zero retracted claims (`E_Q_Proxy`, `Theorem 1`, `arXiv:2604.09613`), working `minimal_final_router.py`. |
| **Top-Tier ML Venue (NeurIPS/ICML Main)** | **NOT TARGETED / REJECT** | `0%` algorithmic novelty (`0/11` primitives new); scoped strictly as an empirical/negative-result thesis or workshop submission. |
| **Production Deployment** | **SELECTIVE USE ONLY** | Use `ValTuned` dual pacing + `ExtraTrees` + Tier-2 public tariffs (`TariffInformed`); enable `EWMA-PM` only as a lightweight safeguard against unannounced asymmetric shifts/drift. |
| **External Submission Disk Status** | **UNTOUCHED / BLOCKED ON USER SIGNOFF** | Zero edits outside `PROJECT_OMEGA_INFINITY/`; `thesis/`, `paper/`, `synopsis/`, `README.md`, `viva/`, and `author_omega/` still hold pre-remediation drafts awaiting explicit human approval (`U47`, `U52`, `U53`). |
