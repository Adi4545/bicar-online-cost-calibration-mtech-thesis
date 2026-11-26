### Part A: Unconfounded Common-Support Log-Cost MAE (All M Arms Post-Warmup)
| Method | S1 Ridge All-Arms | S1 HistGBR All-Arms | FB Ridge All-Arms | FB HistGBR All-Arms | S1 Ridge PD-Arms | FB Ridge PD-Arms |
|---|---:|---:|---:|---:|---:|---:|
| PD-Base | 0.4536 | 0.3349 | 0.3186 | 0.2793 | 0.4354 | 0.3033 |
| RunningAvg-PM | 0.4928 | 0.3681 | 0.3454 | 0.3243 | 0.3738 | 0.2685 |
| EWMA-PM | 0.4663 | 0.3472 | 0.3191 | 0.2952 | 0.3716 | 0.2629 |
| BiCaR-Shared | 0.3326 | 0.2995 | 0.2924 | 0.2689 | 0.3142 | 0.2518 |
| BiCaR-Hier-Clip | 0.3317 | 0.2997 | 0.2930 | 0.2708 | 0.3068 | 0.2447 |

### Part B: Unweighted Multi-Metric Trade-Off Matrix (Accuracy, Price Shocks, Tail Budget, Latency, State)
| Method | S1 Ridge Q | S1 HistGBR Q | FB Ridge Q | FB HistGBR Q | S2B Drift Post-Q | FB Shocks Post-Q | Max B/b (All/S4A) | CPU Overhead | State |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PD-Base | 0.7288 | 0.7212 | 0.6414 | 0.6263 | 0.7905 | 0.6695 | 1.531x | 0.022 ms | 16 B |
| RunningAvg-PM | 0.7284 | 0.7225 | 0.6451 | 0.6274 | 0.7968 | 0.6724 | 1.391x | ~0.035 ms | 240 B |
| EWMA-PM | 0.7281 | 0.7219 | 0.6443 | 0.6279 | 0.7983 | 0.6719 | 1.623x | 0.045 ms | 240 B |
| BiCaR-Shared | 0.7311 | 0.7235 | 0.6437 | 0.6264 | 0.7916 | 0.6711 | 1.620x | 0.063 ms | 3.2 KB |
| BiCaR-Hier-Clip | 0.7304 | 0.7228 | 0.6447 | 0.6274 | 0.7964 | 0.6715 | 1.686x | 0.102 ms | 3.8 KB |
| TrueC-PD | 0.7391 | 0.7313 | 0.6485 | 0.6275 | 0.8050 | 0.6761 | 1.023x | Oracle | Oracle |
| Static-Lambda | 0.6764 | 0.7101 | 0.6445 | 0.6217 | -- | -- | -- | 0.009 ms | 8 B |
