# Architectural ablations of BiCaR (Shared, Per-Model, Hierarchical, Unbounded-RLS) and honest negative baselines (OSPR flat-prior shrinkage, Upper-Convex-Hull pruning).

| Scenario | PD-Base | BiCaR-Sh | BiCaR-PM | BiCaR-Hier | Unb-RLS | OSPR (Neg) | Hull (Neg) | TrueC-UB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RB: MBPP | 0.6353 | 0.6502 | 0.6376 | 0.6479 | 0.6508 | 0.5825 | 0.5594 | 0.6537 |
| RB: Chinese-Eval | 0.5948 | 0.6004 | 0.5998 | 0.6031 | 0.6055 | 0.4739 | 0.4593 | 0.6181 |
| SP: RAGBench | 0.8716 | 0.8738 | 0.8759 | 0.8748 | 0.8727 | 0.8725 | 0.8669 | 0.8813 |
| SP: MMLU-Pro | 0.8308 | 0.8330 | 0.8294 | 0.8340 | 0.8343 | 0.8272 | 0.8122 | 0.8440 |
| SP: GPQA | 0.7164 | 0.7177 | 0.7136 | 0.7117 | 0.7091 | 0.7119 | 0.6758 | 0.7365 |
| SPROUT-PriceShock-5x-gpt4omini | 0.8191 | 0.8194 | 0.8388 | 0.8373 | 0.8380 | — | — | 0.8496 |
