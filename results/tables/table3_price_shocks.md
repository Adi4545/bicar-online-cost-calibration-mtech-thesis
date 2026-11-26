# Mid-stream unannounced 3x/5x provider API price shocks across SPROUT-o3mini (120 streams), RouterBench-0shot (80 streams), and AutoBench-2026-10 (80 streams, 20 Oct-2026 LLMs; constant-prior protocol).

| Benchmark | Static Q (FB%) | PD-Base Q (Post) | EMA Q | BiCaR+PD Q (Post) | Delta Q (Post) | TrueC-UB | p_Holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPROUT-o3mini | 0.8041 (25.5%) | 0.8264 (0.8175) | 0.8114 | 0.8326 (0.8250) | +0.0062 (+0.0075) | 0.8451 | <1e-4 |
| RouterBench-0shot | 0.6987 (11.3%) | 0.7304 (0.7277) | 0.7242 | 0.7358 (0.7356) | +0.0054 (+0.0079) | 0.7391 | <1e-4 |
| AutoBench-2026-10 | 0.9371 (8.3%) | 0.9246 (0.9253) | 0.9159 | 0.9262 (0.9264) | +0.0017 (+0.0011) | 0.9201 | 0.0044 |
