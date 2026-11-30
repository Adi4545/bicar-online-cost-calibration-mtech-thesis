# Results notes — 2026-11-30

**This file is results notes, not thesis text.** Numbers below are from pre-registered MAIN Colab runs (and two MiniLM reruns) as pasted in the working conversation. Do not copy this wording into the thesis without rewriting and citing the raw artifacts.

Final system choices after these checks: **TF-IDF + ExtraTrees** (quality), **RidgeCV** (log-cost), **per-model EWMA** (cost calibration), **pacing + hard cap** with η=0.08.

Uploaded MAIN zips for the LightGBM controller, Azure second-trace, MiniLM reruns, and cost-predictor comparison were not in the attachment store (only the pasted MAIN prints). Those prints are recorded here. BurstGPT LSTM/TCN/hybrid CSVs, JSON, TXT, and PNGs that were uploaded are under `uploaded_results/`.

---

## LightGBM controller

- **C2 (pacing + hard cap)** is the final controller.
- **C3 (LightGBM on top of C2)** was **not significant**: quality gain **+3.2** percentage points, 95% CI **[-0.18, +8.64]**. The interval includes zero, so C3 is not adopted.

## Azure second-trace (LLM Inference Dataset 2024, MODE=MAIN)

Trace: ~980,171 rows, 147,026 test rows. Costs are tokens × OpenAI 2023 public list prices (workload-to-price-tier mapping, not a claimed model identity).

- **H1 HOLD** (steady prices, vs EWMA):
  - LSTM: MAE 0.000175131 vs 0.000256003; CI [-8.984e-05, -7.603e-05]; **rel -31.6%**
  - TCN: MAE 0.000178751 vs 0.000256003; CI [-8.622e-05, -7.241e-05]; **rel -30.2%**
- **H2 FAIL** for both LSTM and TCN: not significantly worse on **`U6_gpt4only_4x`**.
- **H3 FAIL**: EWMA per-model recovery missed the target on every listed shock for the **GPT-4-priced tier**.
- Report-only (not in H2): gradual drift / ramps were far worse than EWMA, about **+408% to +750%**:
  - LSTM: C_drift +543.9%; U8_ramp_up_8x +733.9%; U9_ramp_down_0.25x +408.4%
  - TCN: C_drift +561.4%; U8_ramp_up_8x +750.2%; U9_ramp_down_0.25x +478.9%

Same qualitative pattern as BurstGPT: learned models win on steady prices and are unsafe under drift/ramps. Report the H2/H3 failures honestly.

## MiniLM quality-predictor reruns (LODO, 5 seeds)

Pre-registered rule: gain iff the 5-seed t-CI of matched-spend quality excludes 0 **and** |mean| exceeds the seed spread. Primary contrast: MiniLM+ET100 minus ET100_ref (TF-IDF+ET) at None@tuned.

- Rerun 1: **WORSE**, dq = **-0.93** [-1.01, -0.85] pp; seed spread 0.067; overrun-rate diff +2.4 [-6.8, +11.5] pp.
- Rerun 2: **WORSE**, dq = **-0.76** [-1.01, -0.50] pp; seed spread 0.205; overrun-rate diff +3.8 [+0.3, +7.2] pp.
- MiniLM-only heads were worse; MiniLM+TF was a tie at best and sometimes slightly worse. Worse in all four scenarios (stationary and real-price replay).

**Keep TF-IDF + ExtraTrees.** Report MiniLM as tested twice with a consistent negative result.

## Cost-predictor comparison (MODE=MAIN, stationary prices)

Controller: pacing + hard cap, η=0.08, margin=0.1, EWMA β=0.1. Primary metric: per-call WAPE vs RidgeCV; unit=domain; Holm across 4 challengers. Shared ExtraTrees quality head.

| Predictor  | WAPE   | MAE      | Router quality (pp) | Notes |
|------------|--------|----------|---------------------|--------|
| RidgeCV    | 0.3860 | 0.000067 | 61.838              | reference |
| ExtraTrees | 0.3777 | 0.000064 | 62.122              | lowest WAPE, but CI includes 0; worst spend ratio 1.060; ov105=0.015 |
| LightGBM   | 0.3922 | 0.000065 | 61.944              | no significant WAPE gain |
| kNN        | 0.3950 | 0.000068 | 62.021              | no significant WAPE gain |
| Constant (per-model mean) | 0.5101 | 0.000094 | 61.977 | significantly worse WAPE |

**OVERALL: no challenger is better under the pre-registered rule. Keep RidgeCV**, report the intervals. Limit: stationary prices only; EWMA handles later price changes.

---

## Folder map

- `notebooks/` — Colab notebooks, build scripts, and READMEs for TCN, adaptive-repair, LightGBM controller, embed predictor, Azure second-trace, and cost-predictor comparison. No smoke result zips, caches, or files >50 MB.
- `research_summary/BiCaR_research_summary.md` and `lit_review/` — working literature/summary notes (not thesis chapters).
- `uploaded_results/` — user-uploaded CSV/JSON/TXT/PNG artifacts, renamed:
  - `lstm_main/`, `lstm_unseen_shock/`, `lstm_hybrid/`, `tcn_main/` — BurstGPT MAIN calibration outputs (`tcn_verdict.txt`, etc.).
  - `bpr_minilm/`, `bpr_combined/`, `matched_step/`, `embed_model_search/` — earlier routing/MiniLM/embed curve tables and backbone-sweep logs.

## Excluded from this branch

- No changes to `main`, existing repo files, thesis docs, synopsis, or title.
- BARouter PDF and other PDFs (copyrighted or redundant).
- Personal / non-result uploads (docx, patches, papers zips, dataset zips, LaTeX sources).
- Attachment zips and notebooks (source notebooks are taken from the build tree; zips included third-party papers or raw data).
- Local smoke-test result folders and executed smoke notebooks.
- `research_summary` PDF (Markdown kept).
- MAIN result zips for LightGBM, Azure second-trace, MiniLM reruns, and cost-predictor comparison were not present as files in the attachment store.
