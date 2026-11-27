# A1 Verified Historical Provider Tariff Replays Summary

| method | post_q | mean_br | max_br | std_lam | pareto_vs_ewma_base_pp | pct_saved | usd1k_saved |
|---|---|---|---|---|---|---|---|
| [ORACLE: TrueC-PD] | 0.7168 | 0.9344 | 1.0048 | 196.4980 | 0.5857 | 16.2102 | 0.8174 |
| SignRun-EWMA|pd_damped | 0.7070 | 0.9798 | 1.1147 | 60.6278 | 0.4164 | 12.1497 | 0.4232 |
| EWMA-PM|pd_damped | 0.7070 | 0.9799 | 1.0739 | 62.3254 | 0.4118 | 11.5219 | 0.3755 |
| BiCaR-Shared|pd_damped | 0.7154 | 0.9767 | 1.1037 | 68.6114 | 0.4023 | 11.7939 | 0.4478 |
| PD-Base|pd_damped | 0.7142 | 0.9738 | 1.1121 | 68.7629 | 0.2994 | 8.5385 | 0.2436 |
| BiCaR-Shared|pd_base | 0.7105 | 0.9466 | 1.1346 | 244.3328 | -0.0229 | 0.1483 | 0.1066 |
| PD-Base|pd_base | 0.7093 | 0.9421 | 1.0901 | 243.8829 | -0.1352 | -2.6944 | 0.0427 |
| EWMA-PM|pd_base | 0.7111 | 0.9479 | 1.1350 | 242.1382 | --- | --- | --- |
