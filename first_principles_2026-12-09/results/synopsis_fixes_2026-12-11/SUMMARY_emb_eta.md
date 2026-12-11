# Synopsis fixes 2026-12-11 — experiments 1 and 2 (pinned env: Python 3.11.18, scikit-learn 1.3.0, numpy 1.24.3)

All runs reuse the cached MiniLM embeddings (`cache/emb_minilm_*.npy`, no re-embedding) and the exact
`emb_check.py` / `exp_A_sweeps.py` pipelines (split_seed 101, 60/20/20 LODO, 10 folds, T = 1500).
Tariff shift = `select_train_only_shock` (×4 on the 2 most cost-efficient arms, ×0.25 on the 2 priciest remaining arms,
train statistics only), applied from t = 0 — the same regime as the predictor benchmark.

## 1. emb_ridge_tuned routing (`emb_ridge_tuned/`)
* Alpha chosen on each fold's **validation split only**, grid {0.1,0.3,1,3,10,30,100,300,1000,3000,10000,30000},
  criterion = `emb_check.tuned_alpha` (normalised val MSE of Q + normalised val MSE of log C). Chosen:
  RAGBench 300, MMLU-Pro 100, GPQA 100, MuSR 300, MATH 300, MBPP 1000, Chinese-Eval 3000, GSM8K 3000, Enterprise-NLP 3000, MMLU 10000
  (no fold at the grid edge). Streams: mixed_uniform, bf {0.10,0.20,0.35}, seeds {0,1,2} = 9 streams/fold/regime.
* Same-env references re-run: tfidf_ridge (α=10) and emb_ridge (α=10).
* Environment parity vs committed `embeddings_check/routing_runs.csv` (Python 3.13 / sklearn 1.9.1):
  emb_ridge rows 523/540 identical; tfidf_ridge rows 4/540 identical (TF-IDF features are environment-sensitive).
  In this pinned env TF-IDF Ridge gives Hier − PD +1.40 pp (10/10) and EWMA-PM − PD +1.29 pp (9/10) under tariff shift,
  which reproduces the independent audit's Python-3.11 figures (+1.40 / +1.29) rather than the committed +1.65 / +1.52.
* Full tables: `routing_table.csv`, `routing_deltas.csv` (raw and matched-spend, CI = 5,000 fold bootstraps), `analysis_stdout.txt`.

## 2. η sweep under tariff shift (`eta_shifted/`)
* Exact grid of the committed stationary sweep: {0.001,0.002,0.005,0.01,0.02,0.05,0.08,0.15,0.25,0.5};
  270 streams per value (10 folds × 3 budgets × 3 schedules × 3 seeds); methods PD-Base, EWMA-PM, BiCaR-Shared, BiCaR-Hier.
* Parity: the stationary Hier and PD rows re-run here are bit-identical to committed `sweeps/sweep_eta.csv` (2,700/2,700 each).
* Tables: `eta_table.csv`, `eta_contrasts.csv`, `analysis_stdout.txt`.
