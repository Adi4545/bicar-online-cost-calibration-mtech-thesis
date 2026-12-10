# Embedding vs TF-IDF predictor check (2026-12-10)
Setup: all-MiniLM-L6-v2 (384-d, fastembed/ONNX CPU, truncated to 128 tokens), ALL 79,493 unique prompts of SPROUT-o3mini + RouterBench-0shot
(encoded once, ~12 min on 4x2 threads, cached in cache/emb_minilm_*.npy). 10 LODO folds (5 SPROUT + 5 RouterBench domains = fp_common.ALL_FOLDS),
exact repo splits (seed 101, 60/20/20), same ExAnteRoutingPredictors (Ridge alpha=10 + Duan smearing; HGB backbone for tfidf_hgb).
Routing: T=1500, mixed_uniform, pi_ood=0.4, bf in {.10,.20,.35}, seeds 0-2, eta=0.02; methods PD-Base / EWMA-PM / BiCaR-Hier (BiCaR context = repo bicar_ctx for every variant);
regimes: stationary, and tariff_shift (train-only 4x up-shock on 2 most q/c-efficient arms, 0.25x on 2 priciest others, = repo e04 recipe) applied to realised bills.
Stats: fold-level means (n=10 folds), cluster bootstrap 95% CI over folds.
Files: predictor_table.csv, predictor_metrics_by_fold.csv, predictor_deltas_vs_tfidf_ridge.csv, routing_table.csv, routing_deltas.csv, routing_runs.csv, spend_adjusted.txt.
Scripts: scripts/emb_encode.py, emb_check.py, emb_analyze.py.
Caveats: one small embedding model only (bge-small ran at ~9 prompts/s on this CPU, skipped); no fine-tuning; no embedding of the response/length; alpha fixed=10 (a val-tuned alpha grid was also run for predictor metrics).

## DL (MLP) added 2026-12-10
New variants only: tfidf_mlp (repo ExAnteRoutingPredictors backbone="mlp": MLPRegressor (128,64), alpha 1e-2, max_iter 40, early stopping, Duan smearing)
and emb_mlp (same MLP on standardized cached MiniLM embeddings). Same 10 LODO folds, streams, budgets, seeds, tariff-shift recipe; Ridge/HGB/embedding rows unchanged (reused).
Scripts: scripts/emb_mlp.py, scripts/emb_analyze_mlp.py. Combined tables: predictor_table.csv, routing_table.csv, routing_deltas.csv, spend_adjusted_vs_tfidf_ridge.csv.
Result: MLP on TF-IDF ~ embedding Ridge / HGB level in prediction error but lower routing quality (-1.4 pp stationary, -1.5 pp tariff shift vs TF-IDF Ridge);
MLP on embeddings is the worst variant (-3.7 pp stationary, -4.6 pp tariff shift vs TF-IDF Ridge). Calibration under tariff shift still adds +1.7 pp (tfidf_mlp) and +2.1 pp (emb_mlp) EWMA-PM over PD.
Caveat: repo MLP settings are small (max_iter 40, no tuning); no fine-tuned transformer was benchmarked.
