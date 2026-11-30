# Stronger sentence embeddings vs TF-IDF+ET (BGE-small and E5-small)

**File to open in Colab:** `embed_predictor.ipynb`

This notebook tests whether `bge-small-en-v1.5` or `e5-small-v2` (with the official `query: ` prefix), each concatenated with the existing TF-IDF + lexical features and an ExtraTrees-100 head, improve held-out quality at matched spend against `ET100_ref`. MiniLM already failed this comparison; this is the pre-registered follow-up with two stronger encoders. It does not modify any repository worktree, omega directory, or other `bicar_final` folder.

## Arms

| predictor | role |
|---|---|
| `ET100_ref` | Lexical + 32-d TF-IDF SVD ExtraTrees-100 (current reference; parity-checked each fold) |
| `BGE+TF+ET100` | `BAAI/bge-small-en-v1.5` (no prefix) + TF-IDF/lexical + ET100. **Primary.** |
| `E5+TF+ET100` | `intfloat/e5-small-v2` with `query: ` prefix + TF-IDF/lexical + ET100. **Primary.** |
| `BGE+ET100`, `E5+ET100` | Embedding-only ET100. Secondary. |

Cost forecasts are the existing val-selected Ridge (MPNet + lexical + TF views), shared across every quality head. A per-encoder cost R² is logged only as a diagnostic and is not used for routing.

## Harness (same as the MiniLM notebook)

- xRouteBench-Generic, pinned revision `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`
- 13-domain leave-one-domain-out; seeds 707, 808, 909, 1010, 1111; split seed 707; held-out permutation `707 + crc32(domain) % 1000`
- Scenarios: Stationary + RealReplay W1/W2/W3
- Budget fractions 0.10, 0.20, 0.35, 0.50, 0.70
- Policies: `None@tuned`, `None@0.08`, `LogRatio@0.08`
- Matched-spend `common_interval_dq`; seed is the unit of replication; same 5-seed Student-t 95% interval

## Pass rule (frozen in `preregistration.json` before any fold is scored)

Primary contrasts: `BGE+TF+ET100 − ET100_ref` and `E5+TF+ET100 − ET100_ref`, both at `None@tuned`.

1. Raw CI pass: 95% t-interval lower bound of the seed-level matched-spend quality difference is **strictly greater than 0**.
2. Multiplicity: Holm–Bonferroni on the two two-sided t-test p-values, α = 0.05.
3. **PASS** only if the mean is positive **and** the Holm-adjusted p-value is < 0.05.

A `QUICK` (one-seed) run cannot form a t-interval and is **not a result**. Secondary contrasts use the MiniLM interval rule and are not Holm-corrected.

## How to run (you run it yourself)

1. Open `embed_predictor.ipynb` in Google Colab. A GPU helps encoding; ExtraTrees still uses the CPU. Internet must be on.
2. In Cell D, leave `MODE = "MAIN"` (or set the env var `BICAR_EMBED_MODE`). `QUICK` is one seed only — do not quote it.
3. Click Run all. No paid API calls. Public xRouteBench / sentence-transformer weights download unless already cached. A disconnected session can be resumed by running all again.
4. Upload `embed_predictor_results_MAIN.zip` (it includes `preregistration.json`, `bpr_embed_curves.csv`, `bpr_embed_fold_diag.csv`, and `bpr_embed_summary.txt`).

Estimated time: **30–60 min on a T4**, **50–90 min on CPU** for `MAIN` (first-time model downloads can add a few minutes). `QUICK` is about 10–20 min on a T4 or 20–40 min on CPU after encodings are cached. These are estimates, not timed T4 runs.

## Caveats

- This is not a fine-tuned encoder or a neural head. It is the same classical ET100 head used for MiniLM.
- The held-out LODO domains have been used in earlier research, so this is not a globally unused family.
- Costs are token × list price, not invoices. RealReplay windows are the same as the earlier notebooks.
- Official thesis files are not edited.

## Other files

- `build_embed_predictor_nb.py` and `cells/` rebuild the notebook. They write only inside this folder.
- `smoke_test_embed_predictor.py` and `smoke_test_output.txt` come from a local CPU smoke test. **They are not results.**
