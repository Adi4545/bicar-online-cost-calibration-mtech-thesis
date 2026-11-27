# V3-EV4 Heavy-Tail Budget Safety (AutoBench Sealed25, Frontier Tight, R2-Bench Tight)

| sub_suite | method | mean_q | n | mean_br | p95_br | p99_br | max_br | pct_gt_102 | pct_gt_105 | pct_gt_110 | fb_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V3_EV4A_AutoBench_Sealed25 | EWMA-PM|pd_base+NoGuard | 0.9276 | 60 | 0.8142 | 1.0077 | 1.1035 | 1.1559 | 3.3333 | 3.3333 | 1.6667 | 0.0088 |
| V3_EV4A_AutoBench_Sealed25 | EWMA-PM|pd_base+TrainP99 | 0.9281 | 60 | 0.8033 | 0.9841 | 1.0318 | 1.0671 | 1.6667 | 1.6667 | 0.0000 | 0.0047 |
| V3_EV4A_AutoBench_Sealed25 | EWMA-PM|pd_damped+NoGuard | 0.9329 | 60 | 0.8364 | 1.0014 | 1.0161 | 1.0228 | 1.6667 | 0.0000 | 0.0000 | 0.0010 |
| V3_EV4A_AutoBench_Sealed25 | EWMA-PM|pd_damped+TrainP99 | 0.9330 | 60 | 0.8304 | 0.9992 | 1.0044 | 1.0094 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| V3_EV4A_AutoBench_Sealed25 | SignRun-EWMA|pd_damped+NoGuard | 0.9331 | 60 | 0.8376 | 1.0004 | 1.0080 | 1.0179 | 0.0000 | 0.0000 | 0.0000 | 0.0016 |
| V3_EV4A_AutoBench_Sealed25 | SignRun-EWMA|pd_damped+TrainP99 | 0.9332 | 60 | 0.8311 | 0.9987 | 0.9999 | 1.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0003 |
| V3_EV4A_AutoBench_NonDev35 | EWMA-PM|pd_base+NoGuard | 0.9289 | 120 | 0.8831 | 1.0365 | 1.1334 | 1.2284 | 7.5000 | 4.1667 | 2.5000 | 0.0125 |
| V3_EV4A_AutoBench_NonDev35 | EWMA-PM|pd_base+TrainP99 | 0.9297 | 120 | 0.8777 | 1.0054 | 1.0506 | 1.1402 | 2.5000 | 1.6667 | 0.8333 | 0.0043 |
| V3_EV4A_AutoBench_NonDev35 | EWMA-PM|pd_damped+NoGuard | 0.9340 | 120 | 0.9098 | 1.0115 | 1.1142 | 1.1381 | 4.1667 | 1.6667 | 1.6667 | 0.0043 |
| V3_EV4A_AutoBench_NonDev35 | EWMA-PM|pd_damped+TrainP99 | 0.9341 | 120 | 0.9082 | 1.0072 | 1.0444 | 1.1381 | 3.3333 | 0.8333 | 0.8333 | 0.0037 |
| V3_EV4A_AutoBench_NonDev35 | SignRun-EWMA|pd_damped+NoGuard | 0.9338 | 120 | 0.9102 | 1.0082 | 1.1172 | 1.1368 | 4.1667 | 2.5000 | 1.6667 | 0.0069 |
| V3_EV4A_AutoBench_NonDev35 | SignRun-EWMA|pd_damped+TrainP99 | 0.9339 | 120 | 0.9080 | 1.0047 | 1.0454 | 1.1368 | 3.3333 | 0.8333 | 0.8333 | 0.0046 |
| V3_EV4B_Frontier_Tight | EWMA-PM|pd_base+NoGuard | 0.4632 | 60 | 1.0879 | 1.3939 | 1.6057 | 1.6859 | 56.6667 | 38.3333 | 25.0000 | 0.0835 |
| V3_EV4B_Frontier_Tight | EWMA-PM|pd_base+TrainP99 | 0.4636 | 60 | 1.0572 | 1.2846 | 1.5209 | 1.5477 | 33.3333 | 26.6667 | 18.3333 | 0.0754 |
| V3_EV4B_Frontier_Tight | EWMA-PM|pd_damped+NoGuard | 0.4722 | 60 | 1.0527 | 1.1693 | 1.6641 | 1.6871 | 35.0000 | 16.6667 | 10.0000 | 0.0401 |
| V3_EV4B_Frontier_Tight | EWMA-PM|pd_damped+TrainP99 | 0.4722 | 60 | 1.0410 | 1.1896 | 1.4567 | 1.6871 | 36.6667 | 20.0000 | 8.3333 | 0.0393 |
| V3_EV4B_Frontier_Tight | SignRun-EWMA|pd_damped+NoGuard | 0.4725 | 60 | 1.0387 | 1.0953 | 1.5151 | 2.0540 | 38.3333 | 15.0000 | 5.0000 | 0.0321 |
| V3_EV4B_Frontier_Tight | SignRun-EWMA|pd_damped+TrainP99 | 0.4724 | 60 | 1.0411 | 1.0963 | 1.6054 | 2.0540 | 33.3333 | 16.6667 | 5.0000 | 0.0329 |
| V3_EV4C_R2Bench_Tight | EWMA-PM|pd_base+NoGuard | 0.6905 | 60 | 1.0031 | 1.1009 | 1.2832 | 1.4795 | 21.6667 | 16.6667 | 5.0000 | 0.0262 |
| V3_EV4C_R2Bench_Tight | EWMA-PM|pd_base+TrainP99 | 0.6904 | 60 | 0.9936 | 1.0957 | 1.2832 | 1.4795 | 11.6667 | 11.6667 | 5.0000 | 0.0232 |
| V3_EV4C_R2Bench_Tight | EWMA-PM|pd_damped+NoGuard | 0.6938 | 60 | 1.0334 | 1.1625 | 1.4918 | 1.6389 | 23.3333 | 21.6667 | 11.6667 | 0.0408 |
| V3_EV4C_R2Bench_Tight | EWMA-PM|pd_damped+TrainP99 | 0.6938 | 60 | 1.0265 | 1.1625 | 1.4918 | 1.6389 | 16.6667 | 16.6667 | 10.0000 | 0.0385 |
| V3_EV4C_R2Bench_Tight | SignRun-EWMA|pd_damped+NoGuard | 0.6938 | 60 | 1.0210 | 1.1205 | 1.2736 | 1.3895 | 28.3333 | 16.6667 | 8.3333 | 0.0504 |
| V3_EV4C_R2Bench_Tight | SignRun-EWMA|pd_damped+TrainP99 | 0.6936 | 60 | 1.0110 | 1.1205 | 1.2751 | 1.3895 | 16.6667 | 11.6667 | 6.6667 | 0.0482 |
