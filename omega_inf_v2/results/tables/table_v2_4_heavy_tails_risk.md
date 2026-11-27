# EV-4 Heavy-Tail Budget Safety (AutoBench Sealed25/NonDev35 & Frontier Tight)

| sub_suite | method | n | mean_q | mean_br | p95_br | p99_br | max_br | pct_gt_102 | pct_gt_105 | pct_gt_110 | fb_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EV4A_AutoBench_Sealed25 | EWMA-PM+NoGuard | 60 | 0.9258 | 0.8703 | 1.0670 | 1.1517 | 1.2132 | 6.6667 | 6.6667 | 3.3333 | 0.0161 |
| EV4A_AutoBench_Sealed25 | EWMA-PM+TrainP99 | 60 | 0.9260 | 0.8660 | 1.0103 | 1.0863 | 1.1091 | 5.0000 | 5.0000 | 1.6667 | 0.0141 |
| EV4A_AutoBench_Sealed25 | EWMA-PM+TrainP99-PM | 60 | 0.9260 | 0.8660 | 1.0103 | 1.0863 | 1.1091 | 5.0000 | 5.0000 | 1.6667 | 0.0141 |
| EV4A_AutoBench_Sealed25 | EWMA-PM+ACI-Q90 | 60 | 0.9258 | 0.8703 | 1.0670 | 1.1517 | 1.2132 | 6.6667 | 6.6667 | 3.3333 | 0.0161 |
| EV4A_AutoBench_Sealed25 | BiCaR-Shared+NoGuard | 60 | 0.9280 | 0.8729 | 1.0648 | 1.1341 | 1.2120 | 6.6667 | 6.6667 | 1.6667 | 0.0155 |
| EV4A_AutoBench_Sealed25 | BiCaR-Shared+ACI-Q90 | 60 | 0.9280 | 0.8729 | 1.0648 | 1.1341 | 1.2120 | 6.6667 | 6.6667 | 1.6667 | 0.0155 |
| EV4A_AutoBench_Sealed25 | Adaptive-EWMA-PM+ACI-Q90 | 60 | 0.9263 | 0.8693 | 1.0050 | 1.1549 | 1.2210 | 5.0000 | 5.0000 | 3.3333 | 0.0128 |
| EV4A_AutoBench_Sealed25 | TrueC-PD | 60 | 0.9236 | 0.8476 | 0.9730 | 1.0019 | 1.0158 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| EV4A_AutoBench_NonDev35 | EWMA-PM+NoGuard | 120 | 0.9256 | 0.8957 | 1.0575 | 1.1392 | 1.2883 | 8.3333 | 5.8333 | 2.5000 | 0.0115 |
| EV4A_AutoBench_NonDev35 | EWMA-PM+TrainP99 | 120 | 0.9260 | 0.8923 | 1.0120 | 1.1392 | 1.2883 | 5.0000 | 3.3333 | 2.5000 | 0.0089 |
| EV4A_AutoBench_NonDev35 | EWMA-PM+TrainP99-PM | 120 | 0.9260 | 0.8924 | 1.0275 | 1.1392 | 1.2883 | 5.8333 | 4.1667 | 2.5000 | 0.0087 |
| EV4A_AutoBench_NonDev35 | EWMA-PM+ACI-Q90 | 120 | 0.9256 | 0.8952 | 1.0575 | 1.1392 | 1.2883 | 7.5000 | 5.8333 | 2.5000 | 0.0110 |
| EV4A_AutoBench_NonDev35 | BiCaR-Shared+NoGuard | 120 | 0.9260 | 0.9020 | 1.0736 | 1.2769 | 1.3702 | 11.6667 | 6.6667 | 3.3333 | 0.0193 |
| EV4A_AutoBench_NonDev35 | BiCaR-Shared+ACI-Q90 | 120 | 0.9261 | 0.9010 | 1.0736 | 1.2769 | 1.3702 | 10.8333 | 6.6667 | 3.3333 | 0.0167 |
| EV4A_AutoBench_NonDev35 | Adaptive-EWMA-PM+ACI-Q90 | 120 | 0.9254 | 0.9006 | 1.0800 | 1.2389 | 1.3396 | 9.1667 | 8.3333 | 4.1667 | 0.0152 |
| EV4A_AutoBench_NonDev35 | TrueC-PD | 120 | 0.9254 | 0.8743 | 0.9972 | 1.0213 | 1.0406 | 1.6667 | 0.0000 | 0.0000 | 0.0060 |
| EV4B_Frontier_HeavyTails | EWMA-PM+NoGuard | 120 | 0.7280 | 0.9936 | 1.0158 | 1.0848 | 1.1080 | 5.0000 | 1.6667 | 0.8333 | 0.0118 |
| EV4B_Frontier_HeavyTails | EWMA-PM+TrainP99 | 120 | 0.7288 | 0.9852 | 0.9945 | 1.0150 | 1.0389 | 0.8333 | 0.0000 | 0.0000 | 0.0015 |
| EV4B_Frontier_HeavyTails | EWMA-PM+ACI-Q90 | 120 | 0.7281 | 0.9920 | 1.0088 | 1.0279 | 1.1080 | 2.5000 | 0.8333 | 0.8333 | 0.0094 |
| EV4B_Frontier_HeavyTails | FTTC-Receipt-PM+NoGuard | 120 | 0.7283 | 0.9945 | 1.0380 | 1.0429 | 1.0699 | 10.8333 | 0.8333 | 0.0000 | 0.0113 |
| EV4B_Frontier_HeavyTails | FTTC-Receipt-PM+TrainP99 | 120 | 0.7287 | 0.9856 | 1.0176 | 1.0369 | 1.0438 | 5.0000 | 0.0000 | 0.0000 | 0.0038 |
| EV4B_Frontier_HeavyTails | FTTC-Receipt-PM+ACI-Q90 | 120 | 0.7283 | 0.9915 | 1.0250 | 1.0428 | 1.0699 | 5.8333 | 0.8333 | 0.0000 | 0.0085 |
| EV4B_Frontier_HeavyTails | TrueC-PD | 120 | 0.7216 | 0.9846 | 0.9997 | 1.0066 | 1.0117 | 0.0000 | 0.0000 | 0.0000 | 0.0031 |
