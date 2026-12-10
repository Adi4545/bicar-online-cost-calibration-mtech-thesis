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
