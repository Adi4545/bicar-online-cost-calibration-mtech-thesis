# Predictor backbone invariance (Ridge, HistGBR, MLP) and per-query CPU runtime efficiency (Peak RSS: 669.3 MB).

| Configuration / Method | PD-Base Q | BiCaR-Hier Q | Delta Q | logC MAE | Apple M1 CPU Speed |
| --- | --- | --- | --- | --- | --- |
| Backbone (MBPP): ridge_dense | 0.6353 | 0.6479 | +0.0127 | 0.77 -> 0.23 | — |
| Backbone (MBPP): hgb | 0.6676 | 0.6710 | +0.0034 | 0.30 -> 0.20 | — |
| Backbone (MBPP): mlp | 0.6436 | 0.6446 | +0.0010 | 0.22 -> 0.23 | — |
| Backbone (RAGBench): ridge_dense | 0.8716 | 0.8748 | +0.0032 | 0.60 -> 0.48 | — |
| Backbone (RAGBench): hgb | 0.8664 | 0.8684 | +0.0020 | 0.47 -> 0.41 | — |
| Backbone (RAGBench): mlp | 0.8629 | 0.8637 | +0.0008 | 0.59 -> 0.48 | — |
| CPU Latency (14 LLMs): Static | — | — | — | — | 0.0091 ms/q (109,961 q/s) |
| CPU Latency (14 LLMs): PD-Base | — | — | — | — | 0.0522 ms/q (19,166 q/s) |
| CPU Latency (14 LLMs): EMA-Pacer | — | — | — | — | 0.0498 ms/q (20,071 q/s) |
| CPU Latency (14 LLMs): Pathwise-Pacer | — | — | — | — | 0.0647 ms/q (15,450 q/s) |
| CPU Latency (14 LLMs): BiCaR-Shared | — | — | — | — | 0.1312 ms/q (7,624 q/s) |
| CPU Latency (14 LLMs): BiCaR-PerModel | — | — | — | — | 0.1012 ms/q (9,885 q/s) |
| CPU Latency (14 LLMs): BiCaR-Hier (PD) | — | — | — | — | 0.1710 ms/q (5,848 q/s) |
| CPU Latency (14 LLMs): BiCaR-Hier (EMA) | — | — | — | — | 0.1720 ms/q (5,814 q/s) |
