### Part A: Matched-Realized-Spend Pareto Quality Gain (7 Budgets)
| Scenario | BiCaR-Hier-Clip vs PD-Base (pp) | EWMA-PM vs PD-Base (pp) | BiCaR-Hier-Clip vs EWMA-PM (pp) |
|---|---:|---:|---:|
| FB_5x_deepseekr1 | +0.343 | +0.166 | +0.176 |
| FB_MBPP_mixed | +1.087 | +1.176 | -0.089 |
| RB_MBPP_mixed | +1.936 | +0.079 | +1.857 |
| SP_5x_gpt4omini | +1.173 | +1.243 | -0.070 |

### Part B: Single-Query CPU Overhead (Apple M1, 1 thread)
| Component | CPU Time (ms/query) | Relative to Ridge Front-End |
|---|---:|---:|
| PromptFeaturizer (TF-IDF+SVD+meta) | 1.53850 | 0.9433x |
| Ridge Ex-Ante Predictors (Q & C) | 0.09250 | 0.0567x |
| HistGBR Ex-Ante Predictors (Q & C) | 18.19730 | 11.1571x |
| PD-Base Online Step | 0.02195 | 0.0135x |
| EWMA-PM Online Step | 0.04451 | 0.0273x |
| BiCaR-Shared Online Step | 0.06302 | 0.0386x |
| BiCaR-Hier Online Step | 0.07455 | 0.0457x |
| BiCaR-Hier-Clip Online Step | 0.10162 | 0.0623x |
| **End-to-End: Ridge + EWMA-PM** | **1.67551** | **1.0273x** |
| **End-to-End: Ridge + BiCaR-Shared** | **1.69402** | **1.0386x** |
| **End-to-End: Ridge + BiCaR-Hier-Clip** | **1.73262** | **1.0623x** |
| **End-to-End: HistGBR + BiCaR-Hier-Clip** | **19.83742** | **12.1627x** |
