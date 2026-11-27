# EV1A Non-Dev {202, 303} Alternative Offline Cost Predictors (Q_hat Fixed)

| cost_predictor | mean_q | dq_vs_ridge_pp | dq_pd_pp | log_mae_exante | max_br |
|---|---|---|---|---|---|
| Factorized-Token-Ridge | 0.8565 | -0.2078 | -0.3325 | 0.6060 | 1.0176 |
| GammaGLM-Dense | 0.7696 | 0.0585 | -0.1186 | 0.4433 | 1.0173 |
| HistGBR-Gamma | 0.7664 | -0.2569 | -0.3933 | 0.3840 | 1.0148 |
| HistGBR-LogSq | 0.7663 | -0.2723 | -0.3620 | 0.3753 | 1.0147 |
| Ridge-Dense | 0.7690 | 0.0000 | 0.0000 | 0.4927 | 1.0191 |
| Spline-Ridge | 0.7687 | -0.0268 | 0.0814 | 0.4004 | 1.0177 |
