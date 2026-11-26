# Theorem 1A uniform cost-shift invariance (RouterBench 0-shot to 5-shot, 4.87x-4.94x uniform across 11 LLMs) and Pure-ID safety controls (pi_ood = 0).

| Control Regime | Benchmark | Static Q (FB%) | PD-Base Q | BiCaR+PD Q | Delta (BiCaR-PD) | TrueC-UB |
| --- | --- | --- | --- | --- | --- | --- |
| Pure ID Control | RouterBench-0shot | 0.7630 (0.2%) | 0.7598 | 0.7602 | +0.0004 | 0.7605 |
| Pure ID Control | SPROUT-o3mini | 0.8756 (2.5%) | 0.8666 | 0.8674 | +0.0007 | 0.8719 |
| UniformShift 5shot PromptVisible | RouterBench-0to5shot | 0.6929 (34.1%) | 0.8302 | 0.8305 | +0.0003 | 0.8303 |
| UniformShift 5shot WrapperHidden | RouterBench-0to5shot | 0.6691 (40.6%) | 0.8265 | 0.8237 | -0.0028 | 0.8299 |
