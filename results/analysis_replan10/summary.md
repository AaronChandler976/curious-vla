# Results summary

Evaluation: `eval_nas10` (n_action_steps 10).

464 finished runs. Success over 100 eval episodes per run (50 per task). Mean and std are over training seeds; CIs are 95%.

Official `smolvla_libero` checkpoint on the same tasks: 82%.

| condition | expl. steps | demos/task | seeds | mean % | std | 95% CI (t, seeds) | 95% CI (hier. bootstrap) | per seed |
|---|---:|---:|---:|---:|---:|---|---|---|
| demos only | 0 | 10 | 10 | 78.2 | 12.5 | 69.2 to 87.2 | 70.0 to 85.4 | 52 83 84 78 70 84 64 86 89 92 |
| demos only | 0 | 25 | 10 | 83.3 | 7.2 | 78.1 to 88.5 | 78.4 to 88.0 | 87 79 82 77 92 93 78 71 84 90 |
| demos only | 0 | 40 | 10 | 90.1 | 3.9 | 87.3 to 92.9 | 87.1 to 92.8 | 93 83 89 93 89 94 89 96 87 88 |
| icm | 5000 | 10 | 10 | 56.0 | 11.3 | 47.9 to 64.1 | 48.3 to 62.8 | 63 63 50 46 32 64 68 63 62 49 |
| icm | 5000 | 25 | 10 | 79.1 | 11.6 | 70.8 to 87.4 | 71.2 to 85.9 | 89 72 87 87 81 56 91 87 66 75 |
| icm | 5000 | 40 | 10 | 87.6 | 4.1 | 84.6 to 90.6 | 84.4 to 90.7 | 81 92 92 88 83 94 85 87 88 86 |
| icm | 20000 | 10 | 10 | 53.4 | 12.7 | 44.3 to 62.5 | 45.3 to 61.0 | 47 65 33 61 43 65 35 58 63 64 |
| icm | 20000 | 25 | 10 | 79.5 | 7.4 | 74.2 to 84.8 | 74.3 to 84.3 | 84 82 88 82 68 75 81 88 67 80 |
| icm | 20000 | 40 | 10 | 84.1 | 5.6 | 80.1 to 88.1 | 80.0 to 88.0 | 84 75 86 85 89 80 87 84 77 94 |
| icmw | 5000 | 10 | 10 | 41.6 | 19.6 | 27.6 to 55.6 | 30.0 to 53.3 | 25 12 27 52 22 54 51 62 39 72 |
| icmw | 5000 | 25 | 10 | 60.1 | 10.8 | 52.4 to 67.8 | 53.0 to 67.0 | 74 64 47 75 60 42 55 68 61 55 |
| icmw | 5000 | 40 | 10 | 78.8 | 5.0 | 75.3 to 82.3 | 74.8 to 82.5 | 78 69 85 84 81 80 82 76 80 73 |
| icmw | 20000 | 10 | 10 | 54.9 | 17.1 | 42.7 to 67.1 | 43.9 to 64.6 | 70 19 60 63 37 70 49 57 49 75 |
| icmw | 20000 | 25 | 10 | 78.1 | 7.7 | 72.6 to 83.6 | 73.0 to 83.4 | 80 74 86 72 77 73 84 67 93 75 |
| icmw | 20000 | 40 | 10 | 81.7 | 8.8 | 75.4 to 88.0 | 76.1 to 87.1 | 86 78 83 75 76 64 95 84 86 90 |
| random | 5000 | 10 | 10 | 68.6 | 13.5 | 58.9 to 78.3 | 60.2 to 76.9 | 51 74 53 84 63 89 52 76 76 68 |
| random | 5000 | 25 | 10 | 63.7 | 8.9 | 57.3 to 70.1 | 58.1 to 70.0 | 71 69 57 84 58 62 59 64 54 59 |
| random | 5000 | 40 | 10 | 83.6 | 11.1 | 75.7 to 91.5 | 76.0 to 89.3 | 88 85 93 83 84 83 87 54 94 85 |
| random | 20000 | 10 | 10 | 57.3 | 18.6 | 44.0 to 70.6 | 46.6 to 68.7 | 41 63 43 75 46 39 38 80 60 88 |
| random | 20000 | 25 | 10 | 82.6 | 6.1 | 78.3 to 86.9 | 78.3 to 86.9 | 86 81 84 76 84 84 72 83 95 81 |
| random | 20000 | 40 | 10 | 83.9 | 10.4 | 76.5 to 91.3 | 76.9 to 89.7 | 90 79 87 96 61 91 74 92 82 87 |

## Each exploration condition vs. demos only at the same demo budget

Rows "icm vs random" compare ICM with random instead (positive: ICM better). Rows with demos/task "all" average the per-budget differences.

| condition | expl. steps | demos/task | seeds | diff (pts) | 95% CI (bootstrap) | P(diff <= 0) | Welch p |
|---|---:|---:|---|---:|---|---:|---:|
| icm | 5000 | 10 | 10 vs 10 | -22.2 | -33.0 to -11.5 | 1.000 | 0.001 |
| icm | 5000 | 25 | 10 vs 10 | -4.2 | -13.3 to +4.5 | 0.822 | 0.345 |
| icm | 5000 | 40 | 10 vs 10 | -2.5 | -6.8 to +1.8 | 0.880 | 0.180 |
| icm | 5000 | all | pooled | -9.6 | -14.5 to -4.8 | 1.000 |  |
| icm | 20000 | 10 | 10 vs 10 | -24.8 | -35.8 to -13.6 | 1.000 | 0.000 |
| icm | 20000 | 25 | 10 vs 10 | -3.8 | -10.8 to +3.1 | 0.860 | 0.259 |
| icm | 20000 | 40 | 10 vs 10 | -6.0 | -11.1 to -1.2 | 0.993 | 0.013 |
| icm | 20000 | all | pooled | -11.5 | -16.2 to -6.8 | 1.000 |  |
| icm vs random | 5000 | 10 | 10 vs 10 | -12.6 | -23.9 to -1.7 | 0.988 | 0.037 |
| icm vs random | 5000 | 25 | 10 vs 10 | +15.4 | +5.7 to +24.3 | 0.001 | 0.004 |
| icm vs random | 5000 | 40 | 10 vs 10 | +4.0 | -2.7 to +12.1 | 0.153 | 0.308 |
| icm vs random | 5000 | all | pooled | +2.3 | -3.1 to +7.6 | 0.213 |  |
| icm vs random | 20000 | 10 | 10 vs 10 | -3.9 | -18.0 to +9.4 | 0.704 | 0.592 |
| icm vs random | 20000 | 25 | 10 vs 10 | -3.1 | -9.7 to +3.3 | 0.820 | 0.319 |
| icm vs random | 20000 | 40 | 10 vs 10 | +0.2 | -7.0 to +8.3 | 0.503 | 0.958 |
| icm vs random | 20000 | all | pooled | -2.3 | -7.9 to +3.3 | 0.778 |  |
| icmw | 5000 | 10 | 10 vs 10 | -36.6 | -50.6 to -22.4 | 1.000 | 0.000 |
| icmw | 5000 | 25 | 10 vs 10 | -23.2 | -31.8 to -14.7 | 1.000 | 0.000 |
| icmw | 5000 | 40 | 10 vs 10 | -11.3 | -16.2 to -6.6 | 1.000 | 0.000 |
| icmw | 5000 | all | pooled | -23.7 | -29.4 to -18.0 | 1.000 |  |
| icmw | 20000 | 10 | 10 vs 10 | -23.3 | -36.4 to -10.6 | 1.000 | 0.003 |
| icmw | 20000 | 25 | 10 vs 10 | -5.2 | -12.1 to +2.0 | 0.925 | 0.137 |
| icmw | 20000 | 40 | 10 vs 10 | -8.4 | -14.8 to -2.1 | 0.996 | 0.017 |
| icmw | 20000 | all | pooled | -12.3 | -17.8 to -7.0 | 1.000 |  |
| random | 5000 | 10 | 10 vs 10 | -9.6 | -20.7 to +2.1 | 0.950 | 0.117 |
| random | 5000 | 25 | 10 vs 10 | -19.6 | -27.1 to -11.6 | 1.000 | 0.000 |
| random | 5000 | 40 | 10 vs 10 | -6.5 | -14.5 to +0.1 | 0.974 | 0.108 |
| random | 5000 | all | pooled | -11.9 | -17.1 to -6.7 | 1.000 |  |
| random | 20000 | 10 | 10 vs 10 | -20.9 | -34.1 to -6.9 | 0.999 | 0.010 |
| random | 20000 | 25 | 10 vs 10 | -0.7 | -7.0 to +5.8 | 0.590 | 0.817 |
| random | 20000 | 40 | 10 vs 10 | -6.2 | -13.8 to +0.5 | 0.962 | 0.103 |
| random | 20000 | all | pooled | -9.3 | -14.7 to -3.6 | 1.000 |  |

## Exploration-data replicates

| condition | expl. steps | demos/task | collection seed | runs | mean % | std |
|---|---:|---:|---:|---:|---:|---:|
| icm | 5000 | 10 | 0 | 10 | 56.0 | 11.3 |
| icm | 5000 | 10 | 1 | 3 | 60.3 | 25.1 |
| icm | 5000 | 10 | 2 | 3 | 45.0 | 11.0 |
| icm | 5000 | 25 | 0 | 10 | 79.1 | 11.6 |
| icm | 5000 | 25 | 1 | 3 | 74.7 | 15.5 |
| icm | 5000 | 25 | 2 | 3 | 82.0 | 3.5 |
| icm | 5000 | 40 | 0 | 10 | 87.6 | 4.1 |
| icm | 5000 | 40 | 1 | 3 | 88.7 | 2.1 |
| icm | 5000 | 40 | 2 | 3 | 81.7 | 2.5 |
| icm | 20000 | 10 | 0 | 10 | 53.4 | 12.7 |
| icm | 20000 | 10 | 1 | 3 | 52.7 | 10.7 |
| icm | 20000 | 10 | 2 | 3 | 54.7 | 9.3 |
| icmw | 5000 | 10 | 0 | 10 | 41.6 | 19.6 |
| icmw | 5000 | 10 | 1 | 3 | 70.3 | 9.6 |
| icmw | 5000 | 10 | 2 | 3 | 51.0 | 2.6 |
| icmw | 5000 | 25 | 0 | 10 | 60.1 | 10.8 |
| icmw | 5000 | 25 | 1 | 3 | 83.0 | 2.6 |
| icmw | 5000 | 25 | 2 | 3 | 79.0 | 10.8 |
| icmw | 5000 | 40 | 0 | 10 | 78.8 | 5.0 |
| icmw | 5000 | 40 | 1 | 3 | 91.3 | 1.5 |
| icmw | 5000 | 40 | 2 | 3 | 81.0 | 15.1 |
| icmw | 20000 | 10 | 0 | 10 | 54.9 | 17.1 |
| icmw | 20000 | 10 | 1 | 3 | 50.0 | 10.1 |
| icmw | 20000 | 10 | 2 | 3 | 49.7 | 2.9 |
| icmw | 20000 | 25 | 0 | 10 | 78.1 | 7.7 |
| icmw | 20000 | 25 | 1 | 3 | 80.7 | 9.3 |
| icmw | 20000 | 25 | 2 | 3 | 87.0 | 3.6 |
| icmw | 20000 | 40 | 0 | 10 | 81.7 | 8.8 |
| icmw | 20000 | 40 | 1 | 3 | 81.0 | 6.2 |
| icmw | 20000 | 40 | 2 | 3 | 91.0 | 3.5 |
| random | 5000 | 10 | 0 | 10 | 68.6 | 13.5 |
| random | 5000 | 10 | 1 | 3 | 58.7 | 19.9 |
| random | 5000 | 10 | 3 | 3 | 40.7 | 3.5 |
| random | 5000 | 25 | 0 | 10 | 63.7 | 8.9 |
| random | 5000 | 25 | 1 | 3 | 80.0 | 8.0 |
| random | 5000 | 25 | 3 | 3 | 68.7 | 6.0 |
| random | 5000 | 40 | 0 | 10 | 83.6 | 11.1 |
| random | 5000 | 40 | 1 | 3 | 84.3 | 11.9 |
| random | 5000 | 40 | 3 | 3 | 76.0 | 11.5 |
| random | 20000 | 10 | 0 | 10 | 57.3 | 18.6 |
| random | 20000 | 10 | 1 | 3 | 48.3 | 8.4 |
| random | 20000 | 10 | 3 | 3 | 55.3 | 3.2 |

## Mixing-ratio ablation (exploration % of training frames)

| condition | expl. steps | demos/task | expl. % | runs | mean % | std | demos only at this budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| icm | 5000 | 10 | 10 | 5 | 63.6 | 17.2 | 78.2 |
| icm | 5000 | 10 | 25 | 5 | 55.0 | 14.9 | 78.2 |
| icm | 5000 | 10 | 50 | 10 | 56.0 | 11.3 | 78.2 |
| icm | 5000 | 25 | 10 | 5 | 76.0 | 19.1 | 83.3 |
| icm | 5000 | 25 | 25 | 5 | 76.2 | 6.6 | 83.3 |
| icm | 5000 | 25 | 50 | 10 | 79.1 | 11.6 | 83.3 |
| icm | 20000 | 10 | 25 | 5 | 52.4 | 19.4 | 78.2 |
| icm | 20000 | 10 | 50 | 10 | 53.4 | 12.7 | 78.2 |
| random | 5000 | 10 | 10 | 5 | 66.2 | 7.6 | 78.2 |
| random | 5000 | 10 | 25 | 5 | 57.6 | 18.2 | 78.2 |
| random | 5000 | 10 | 50 | 10 | 68.6 | 13.5 | 78.2 |
| random | 5000 | 25 | 10 | 5 | 73.0 | 11.5 | 83.3 |
| random | 5000 | 25 | 25 | 5 | 74.8 | 6.6 | 83.3 |
| random | 5000 | 25 | 50 | 10 | 63.7 | 8.9 | 83.3 |
| random | 20000 | 10 | 25 | 5 | 53.4 | 9.2 | 78.2 |
| random | 20000 | 10 | 50 | 10 | 57.3 | 18.6 | 78.2 |

## Paired comparisons (same demo subset, training seed and eval seed)

Each pair is one training seed at one demo budget; diff = A minus B in points. Rows with demos/task "all" average the per-budget mean differences.

| A | B | question | demos/task | pairs | diff (pts) | 95% CI (t) | 95% CI (bootstrap) | paired t p | Wilcoxon p | A wins |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|
| random 5k | demos only | co-training with random data vs demos only | 10 | 10 | -9.6 | -17.9 to -1.3 | -16.6 to -2.9 | 0.028 | 0.020 | 2/10 |
| random 5k | demos only | co-training with random data vs demos only | 25 | 10 | -19.6 | -29.1 to -10.1 | -26.8 to -11.5 | 0.001 | 0.006 | 1/10 |
| random 5k | demos only | co-training with random data vs demos only | 40 | 10 | -6.5 | -16.3 to +3.3 | -15.6 to +0.1 | 0.168 | 0.143 | 3/10 |
| random 5k | demos only | co-training with random data vs demos only | all | 30 | -11.9 | -17.0 to -6.8 | -16.4 to -7.7 | 0.000 | 0.000 | 6/30 |
| random 20k | demos only | co-training with random data vs demos only | 10 | 10 | -20.9 | -31.6 to -10.2 | -30.0 to -12.3 | 0.002 | 0.002 | 0/10 |
| random 20k | demos only | co-training with random data vs demos only | 25 | 10 | -0.7 | -6.2 to +4.8 | -5.1 to +4.0 | 0.780 | 0.904 | 4/10 |
| random 20k | demos only | co-training with random data vs demos only | 40 | 10 | -6.2 | -12.6 to +0.2 | -12.0 to -1.8 | 0.055 | 0.012 | 1/10 |
| random 20k | demos only | co-training with random data vs demos only | all | 30 | -9.3 | -14.4 to -4.2 | -13.0 to -5.6 | 0.001 | 0.000 | 5/30 |
| icm 5k | demos only | co-training with ICM data vs demos only | 10 | 10 | -22.2 | -34.7 to -9.7 | -31.5 to -11.3 | 0.003 | 0.008 | 2/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | 25 | 10 | -4.2 | -16.0 to +7.6 | -14.2 to +4.9 | 0.443 | 0.557 | 5/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | 40 | 10 | -2.5 | -6.9 to +1.9 | -6.0 to +1.2 | 0.227 | 0.250 | 3/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | all | 30 | -9.6 | -15.8 to -3.5 | -14.4 to -4.6 | 0.003 | 0.009 | 10/30 |
| icm 20k | demos only | co-training with ICM data vs demos only | 10 | 10 | -24.8 | -33.3 to -16.3 | -32.2 to -18.2 | 0.000 | 0.002 | 0/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | 25 | 10 | -3.8 | -13.1 to +5.5 | -11.4 to +3.8 | 0.380 | 0.508 | 5/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | 40 | 10 | -6.0 | -10.4 to -1.6 | -9.3 to -2.2 | 0.013 | 0.020 | 1/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | all | 30 | -11.5 | -16.8 to -6.3 | -15.3 to -7.9 | 0.000 | 0.000 | 6/30 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 10 | 10 | -36.6 | -50.0 to -23.2 | -47.7 to -26.2 | 0.000 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 25 | 10 | -23.2 | -34.3 to -12.1 | -32.3 to -14.2 | 0.001 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 40 | 10 | -11.3 | -14.9 to -7.7 | -14.3 to -8.4 | 0.000 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | all | 30 | -23.7 | -30.2 to -17.2 | -28.8 to -19.0 | 0.000 | 0.000 | 0/30 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 10 | 10 | -23.3 | -38.4 to -8.2 | -36.1 to -10.9 | 0.007 | 0.020 | 1/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 25 | 10 | -5.2 | -12.1 to +1.7 | -10.8 to +0.5 | 0.121 | 0.186 | 3/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 40 | 10 | -8.4 | -15.9 to -0.9 | -14.9 to -2.5 | 0.032 | 0.027 | 2/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | all | 30 | -12.3 | -18.4 to -6.2 | -17.4 to -7.3 | 0.000 | 0.000 | 6/30 |
| icm 5k | random 5k | ICM vs random data, same budget | 10 | 10 | -12.6 | -25.0 to -0.2 | -22.5 to -2.2 | 0.047 | 0.064 | 2/10 |
| icm 5k | random 5k | ICM vs random data, same budget | 25 | 10 | +15.4 | +6.5 to +24.3 | +8.1 to +22.6 | 0.004 | 0.010 | 9/10 |
| icm 5k | random 5k | ICM vs random data, same budget | 40 | 10 | +4.0 | -4.3 to +12.3 | -1.8 to +11.5 | 0.305 | 0.559 | 5/10 |
| icm 5k | random 5k | ICM vs random data, same budget | all | 30 | +2.3 | -4.4 to +8.9 | -2.4 to +7.2 | 0.493 | 0.459 | 16/30 |
| icm 20k | random 20k | ICM vs random data, same budget | 10 | 10 | -3.9 | -14.4 to +6.6 | -12.4 to +5.0 | 0.423 | 0.432 | 4/10 |
| icm 20k | random 20k | ICM vs random data, same budget | 25 | 10 | -3.1 | -11.3 to +5.1 | -10.4 to +3.0 | 0.416 | 0.770 | 5/10 |
| icm 20k | random 20k | ICM vs random data, same budget | 40 | 10 | +0.2 | -8.7 to +9.1 | -6.4 to +8.0 | 0.960 | 0.750 | 3/10 |
| icm 20k | random 20k | ICM vs random data, same budget | all | 30 | -2.3 | -7.0 to +2.4 | -6.5 to +2.1 | 0.333 | 0.254 | 12/30 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 10 | 10 | -27.0 | -40.9 to -13.1 | -38.2 to -15.5 | 0.002 | 0.006 | 1/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 25 | 10 | -3.6 | -9.4 to +2.2 | -8.6 to +0.9 | 0.192 | 0.225 | 4/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 40 | 10 | -4.8 | -12.6 to +3.0 | -10.2 to +2.2 | 0.195 | 0.100 | 2/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | all | 30 | -11.8 | -18.2 to -5.4 | -16.4 to -7.1 | 0.001 | 0.001 | 7/30 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 10 | 10 | -2.4 | -19.5 to +14.7 | -16.1 to +11.4 | 0.758 | 0.865 | 4/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 25 | 10 | -4.5 | -9.9 to +0.9 | -8.6 to +0.2 | 0.092 | 0.105 | 2/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 40 | 10 | -2.2 | -12.6 to +8.2 | -10.7 to +6.1 | 0.644 | 0.574 | 4/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | all | 30 | -3.0 | -9.1 to +3.0 | -8.6 to +2.5 | 0.313 | 0.225 | 10/30 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 10 | 10 | +1.5 | -13.4 to +16.4 | -11.5 to +12.8 | 0.826 | 0.576 | 6/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 25 | 10 | -1.4 | -10.3 to +7.5 | -8.3 to +6.2 | 0.731 | 0.477 | 3/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 40 | 10 | -2.4 | -8.5 to +3.7 | -7.5 to +2.5 | 0.395 | 0.375 | 4/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | all | 30 | -0.8 | -6.2 to +4.6 | -6.1 to +3.9 | 0.774 | 0.746 | 13/30 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 10 | 10 | -1.9 | -5.0 to +1.2 | -4.6 to +0.5 | 0.199 | 0.262 | 3/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 25 | 10 | -0.6 | -4.5 to +3.3 | -3.9 to +2.5 | 0.735 | 0.844 | 4/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 40 | 10 | +2.9 | -0.2 to +6.0 | +0.2 to +5.3 | 0.063 | 0.062 | 6/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | all | 30 | +0.1 | -1.7 to +2.0 | -1.5 to +1.7 | 0.885 | 0.666 | 13/30 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -19.0 | -30.3 to -7.7 | -28.4 to -10.1 | 0.004 | 0.006 | 1/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -0.1 | -6.0 to +5.8 | -4.6 to +4.9 | 0.970 | 0.910 | 3/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -9.1 | -16.0 to -2.2 | -15.0 to -3.7 | 0.015 | 0.012 | 2/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -9.4 | -14.5 to -4.3 | -13.3 to -5.4 | 0.001 | 0.001 | 6/30 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -22.9 | -31.4 to -14.4 | -30.1 to -16.1 | 0.000 | 0.002 | 0/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -3.2 | -12.3 to +5.9 | -10.6 to +4.1 | 0.448 | 0.418 | 4/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -8.9 | -13.0 to -4.8 | -12.2 to -5.4 | 0.001 | 0.004 | 0/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -11.7 | -16.6 to -6.7 | -15.3 to -8.1 | 0.000 | 0.000 | 4/30 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -7.7 | -16.2 to +0.8 | -14.8 to -0.9 | 0.070 | 0.102 | 3/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -19.0 | -27.9 to -10.1 | -26.0 to -11.7 | 0.001 | 0.004 | 0/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -9.4 | -16.9 to -1.9 | -16.4 to -4.4 | 0.020 | 0.006 | 1/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -12.0 | -16.6 to -7.4 | -16.0 to -8.2 | 0.000 | 0.000 | 4/30 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -20.3 | -34.3 to -6.3 | -30.7 to -7.8 | 0.009 | 0.010 | 2/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -3.6 | -14.9 to +7.7 | -12.9 to +5.9 | 0.491 | 0.520 | 4/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -5.4 | -9.1 to -1.7 | -8.7 to -2.6 | 0.010 | 0.008 | 1/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -9.8 | -15.8 to -3.7 | -14.7 to -4.6 | 0.003 | 0.004 | 7/30 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | +6.7 | -2.8 to +16.2 | -1.4 to +14.6 | 0.146 | 0.137 | 7/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | -5.5 | -14.3 to +3.3 | -12.8 to +1.6 | 0.192 | 0.105 | 2/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -13.1 | -18.4 to -7.8 | -17.6 to -9.0 | 0.000 | 0.002 | 0/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | -4.0 | -9.1 to +1.2 | -7.8 to -0.1 | 0.124 | 0.096 | 9/30 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | -1.5 | -14.0 to +11.0 | -10.9 to +9.6 | 0.792 | 0.574 | 4/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | -10.2 | -18.4 to -2.0 | -17.0 to -3.4 | 0.020 | 0.027 | 1/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -22.3 | -29.3 to -15.3 | -28.1 to -16.7 | 0.000 | 0.002 | 0/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | -11.3 | -17.1 to -5.5 | -15.8 to -6.7 | 0.000 | 0.001 | 5/30 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | -2.9 | -9.9 to +4.1 | -8.8 to +2.4 | 0.371 | 0.568 | 4/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | -5.8 | -16.5 to +4.9 | -14.1 to +3.6 | 0.250 | 0.287 | 3/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -13.8 | -18.8 to -8.8 | -18.0 to -9.9 | 0.000 | 0.002 | 0/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | -7.5 | -11.8 to -3.2 | -11.2 to -3.6 | 0.001 | 0.002 | 7/30 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | +4.8 | -3.1 to +12.7 | -1.9 to +11.0 | 0.203 | 0.160 | 8/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | -6.1 | -16.1 to +3.9 | -15.1 to +1.2 | 0.200 | 0.121 | 3/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -10.2 | -15.7 to -4.7 | -14.9 to -5.8 | 0.002 | 0.004 | 1/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -3.8 | -8.5 to +0.9 | -7.9 to -0.2 | 0.106 | 0.077 | 12/30 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | -3.4 | -13.7 to +6.9 | -11.5 to +5.5 | 0.474 | 0.443 | 4/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | -10.8 | -20.2 to -1.4 | -18.4 to -2.9 | 0.028 | 0.039 | 1/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -19.4 | -25.6 to -13.2 | -24.5 to -14.4 | 0.000 | 0.002 | 0/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -11.2 | -16.3 to -6.1 | -15.3 to -6.9 | 0.000 | 0.000 | 5/30 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | -4.8 | -11.4 to +1.8 | -9.9 to +0.8 | 0.132 | 0.113 | 2/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | -6.4 | -14.6 to +1.8 | -12.4 to +0.7 | 0.110 | 0.105 | 2/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -10.9 | -17.0 to -4.8 | -15.7 to -5.9 | 0.003 | 0.006 | 1/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -7.4 | -11.0 to -3.7 | -10.6 to -3.9 | 0.000 | 0.001 | 5/30 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 10 | 10 | +25.7 | +11.1 to +40.3 | +13.0 to +37.3 | 0.003 | 0.010 | 9/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 25 | 10 | -5.4 | -13.7 to +2.9 | -12.9 to +0.6 | 0.173 | 0.312 | 4/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 40 | 10 | -4.0 | -13.0 to +5.0 | -11.2 to +3.7 | 0.340 | 0.406 | 2/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | all | 30 | +5.4 | -2.3 to +13.2 | +0.2 to +10.6 | 0.163 | 0.387 | 15/30 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 10 | 10 | +21.4 | +5.8 to +37.0 | +8.6 to +34.1 | 0.013 | 0.008 | 8/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 25 | 10 | -7.0 | -18.8 to +4.8 | -16.7 to +2.8 | 0.212 | 0.266 | 4/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 40 | 10 | -13.4 | -21.4 to -5.4 | -20.5 to -7.1 | 0.004 | 0.004 | 0/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | all | 30 | +0.3 | -8.1 to +8.7 | -5.6 to +6.2 | 0.936 | 0.854 | 12/30 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 10 | 10 | -8.2 | -18.7 to +2.3 | -16.5 to +0.8 | 0.112 | 0.111 | 3/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 25 | 10 | -4.7 | -16.9 to +7.5 | -14.6 to +5.4 | 0.405 | 0.432 | 4/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 40 | 10 | -9.2 | -13.4 to -5.0 | -12.6 to -5.8 | 0.001 | 0.004 | 0/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | all | 30 | -7.4 | -12.3 to -2.5 | -11.8 to -2.7 | 0.004 | 0.003 | 7/30 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 10 | 10 | -9.6 | -17.6 to -1.6 | -16.1 to -3.1 | 0.023 | 0.027 | 1/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 25 | 10 | -0.3 | -11.4 to +10.8 | -8.5 to +9.6 | 0.953 | 0.570 | 3/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 40 | 10 | -0.7 | -6.2 to +4.8 | -5.3 to +3.7 | 0.781 | 0.820 | 3/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | all | 30 | -3.5 | -8.1 to +1.0 | -7.4 to +0.6 | 0.125 | 0.059 | 7/30 |
