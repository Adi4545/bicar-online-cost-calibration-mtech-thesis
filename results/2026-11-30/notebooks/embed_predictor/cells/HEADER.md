# BGE-small / E5-small quality-predictor challenger

**Colab:** Runtime → **GPU** if you have one (encoding is faster; ExtraTrees still runs on CPU). Internet must be on, then **Run all**.
**Kaggle:** Settings → Internet → On. A GPU is helpful but not required.

This notebook asks one question, with the decision rule written **before** any result is computed (Cell PR writes `preregistration.json` and its sha256 **before** the first fold):

> Do stronger frozen sentence embeddings — `BAAI/bge-small-en-v1.5` and `intfloat/e5-small-v2` — **concatenated** with the existing TF-IDF + lexical features, plus the same ExtraTrees-100 head, improve held-out quality at **matched realised spend** against `ET100_ref` (the current TF-IDF+ET quality predictor)?

`all-MiniLM-L6-v2` already failed this test (primary was worse; MiniLM+TF+ET100 was a tie at best). This run is the pre-registered follow-up with two stronger encoders, added **on top of** TF-IDF, not as a replacement.

**Derived from** `bpr_combined_experiment.ipynb` (sha256 `{src_sha}`). Data loaders, LODO fold construction, the five training seeds, the four LODO scenarios, the five budget fractions, the Budget-Paced Router (`route_bpr`), the existing val-selected cost predictor, `ET100_ref` (= the FINAL notebook's `TFIDF+ET`), and matched-spend scoring (`common_interval_dq`) are copied **verbatim**. That source notebook is not modified. The ValStacked GPU suite, the hard-guard arm, and the domain-balanced ExtraTrees arm are **not** re-run; this notebook is only the new predictor comparison. The same cost predictor is used for every quality head, so a quality-predictor difference is not confounded with a new cost model.

**Design (unchanged).** `XRB_LODO_Stationary` + `XRB_LODO_RealReplay_W1/W2/W3`; 13 held-out domains; budget fractions 0.10, 0.20, 0.35, 0.50, 0.70; training seeds 707, 808, 909, 1010, 1111; train/validation split seed 707; held-out permutation seed `707 + zlib.crc32(domain) % 1000`.

**New quality heads** (trained on the training split of each LODO fold, no test leakage):

- `BGE+TF+ET100` — ExtraTrees-100 on `bge-small-en-v1.5` embeddings **concatenated** with the standardised lexical + 32-d TF-IDF SVD features that `ET100_ref` already uses. **Primary arm.**
- `E5+TF+ET100` — the same head on `e5-small-v2` embeddings with the official `'query: '` prefix, concatenated the same way. **Primary arm.**
- `BGE+ET100` and `E5+ET100` — embedding-only ExtraTrees-100 (no lexical/TF-IDF). **Secondary / optional.**

**Reference (same folds, same cost forecasts, same three policies):** `ET100_ref` (unweighted lexical ExtraTrees; parity-checked against a raw `ExtraTreesRegressor` with the FINAL hyperparameters). Each predictor is routed with the Budget-Paced Router under `None@tuned` (its own validation-tuned step), `None@0.08`, and `LogRatio@0.08`.

**Pre-registered verdict rule.** Seed is the unit of replication (domains, then the four scenarios, are averaged inside each seed first). The interval is the same 5-seed Student-t 95% interval used in the MiniLM notebook. For each primary contrast (`BGE+TF+ET100 − ET100_ref` and `E5+TF+ET100 − ET100_ref`, both at `None@tuned`), let μ be the mean over seeds of the matched-spend quality difference (percentage points).

- A **raw CI pass** requires the lower bound of that interval to be **strictly greater than 0**.
- Multiplicity: **Holm–Bonferroni** on the two two-sided t-test p-values, α = 0.05. A model is declared a **PASS** only if μ > 0 **and** its Holm-adjusted two-sided p-value is < 0.05.
- If the interval lies entirely below 0, the head is reported **WORSE** (not a pass).
- Otherwise: **NO DETECTABLE GAIN** — keep `ET100_ref`, report the interval.
- Overrun rate (budget ratio > 1.05) and the worst budget ratio are reported but do not change the quality verdict on their own.
- All other head × policy pairs are **secondary** and use the MiniLM interval rule (gain if the t-interval excludes 0 and |μ| exceeds the seed spread). No Holm correction on secondary contrasts.
- A `QUICK` (one-seed) run cannot form a t-interval and is **not a result**.

**Output.** `omega_model_search/results/preregistration.json` + `.sha256`, `bpr_embed_curves.csv`, `bpr_embed_summary.txt` / `.json`, `bpr_embed_fold_diag.csv`. Rows are flushed per (seed, domain) so a disconnected session resumes. **Upload the results zip, or at least `preregistration.json`, `bpr_embed_curves.csv`, `bpr_embed_fold_diag.csv`, and `bpr_embed_summary.txt`.**

**Runtime (estimate, printed again by Cell D; not a timed T4 measurement):** first-time download of three frozen encoders is a few hundred MB. Encoding ~8k prompts for MPNet (cost views only) + BGE-small + E5-small is about 5–15 min on a T4 or 20–45 min on CPU, then cached. Then 65 folds, ExtraTrees-100 only (no ValStacked suite), about 10–25 s/fold. Full `MAIN`: about **30–60 min on a T4**, **50–90 min on CPU**. `QUICK` (1 seed, 13 folds) is about 10–20 min on a T4 or 20–40 min on CPU after encodings are cached. Resume: just Run all again.

No paid API calls. Official thesis files are not edited.
