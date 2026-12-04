# Results summary

Evaluation: `eval` (n_action_steps 50, the checkpoint default).

464 finished runs. Success over 100 eval episodes per run (50 per task). Mean and std are over training seeds; CIs are 95%.

Official `smolvla_libero` checkpoint on the same tasks: 64%.

| condition | expl. steps | demos/task | seeds | mean % | std | 95% CI (t, seeds) | 95% CI (hier. bootstrap) | per seed |
|---|---:|---:|---:|---:|---:|---|---|---|
| demos only | 0 | 10 | 10 | 46.4 | 15.9 | 35.0 to 57.8 | 36.7 to 56.0 | 21 38 48 62 36 54 24 56 67 58 |
| demos only | 0 | 25 | 10 | 45.0 | 15.1 | 34.2 to 55.8 | 36.6 to 54.9 | 28 46 31 41 60 45 34 38 48 79 |
| demos only | 0 | 40 | 10 | 58.0 | 17.8 | 45.3 to 70.7 | 46.3 to 68.2 | 57 48 64 83 65 69 59 71 18 46 |
| icm | 5000 | 10 | 10 | 35.8 | 12.3 | 27.0 to 44.6 | 28.0 to 43.7 | 52 44 25 34 14 26 54 34 38 37 |
| icm | 5000 | 25 | 10 | 48.0 | 11.8 | 39.6 to 56.4 | 40.4 to 55.3 | 55 44 45 54 58 31 65 32 38 58 |
| icm | 5000 | 40 | 10 | 60.6 | 9.5 | 53.8 to 67.4 | 54.3 to 66.9 | 64 55 69 49 54 57 77 68 48 65 |
| icm | 20000 | 10 | 10 | 26.9 | 16.8 | 14.9 to 38.9 | 16.7 to 37.0 | 3 29 7 41 9 37 17 40 34 52 |
| icm | 20000 | 25 | 10 | 27.4 | 9.0 | 21.0 to 33.8 | 21.8 to 33.5 | 29 25 21 45 22 18 28 17 30 39 |
| icm | 20000 | 40 | 10 | 38.4 | 9.5 | 31.6 to 45.2 | 32.2 to 44.7 | 38 22 31 31 39 43 44 38 40 58 |
| icmw | 5000 | 10 | 10 | 14.5 | 13.0 | 5.2 to 23.8 | 7.1 to 22.8 | 6 1 2 18 4 34 12 17 12 39 |
| icmw | 5000 | 25 | 10 | 21.5 | 7.5 | 16.1 to 26.9 | 16.4 to 26.5 | 10 22 27 9 31 28 19 19 28 22 |
| icmw | 5000 | 40 | 10 | 24.0 | 10.5 | 16.5 to 31.5 | 17.1 to 30.5 | 19 13 34 29 34 6 34 25 13 33 |
| icmw | 20000 | 10 | 10 | 22.7 | 11.6 | 14.4 to 31.0 | 15.5 to 29.8 | 18 6 12 32 7 32 21 33 38 28 |
| icmw | 20000 | 25 | 10 | 42.8 | 8.7 | 36.6 to 49.0 | 36.8 to 48.7 | 28 43 41 33 55 47 53 35 48 45 |
| icmw | 20000 | 40 | 10 | 40.8 | 11.6 | 32.5 to 49.1 | 33.6 to 48.4 | 37 48 33 35 28 24 52 40 51 60 |
| random | 5000 | 10 | 10 | 36.0 | 11.0 | 28.1 to 43.9 | 28.5 to 42.6 | 36 43 36 43 10 39 43 25 48 37 |
| random | 5000 | 25 | 10 | 33.0 | 15.7 | 21.8 to 44.2 | 24.0 to 43.2 | 21 48 33 60 34 30 19 15 18 52 |
| random | 5000 | 40 | 10 | 39.4 | 9.1 | 32.9 to 45.9 | 33.2 to 45.4 | 42 37 34 51 41 37 54 38 39 21 |
| random | 20000 | 10 | 10 | 34.7 | 15.2 | 23.8 to 45.6 | 25.5 to 44.2 | 14 27 37 50 26 30 41 61 15 46 |
| random | 20000 | 25 | 10 | 49.4 | 10.4 | 42.0 to 56.8 | 42.7 to 56.3 | 35 41 36 48 54 54 61 44 55 66 |
| random | 20000 | 40 | 10 | 48.1 | 7.7 | 42.6 to 53.6 | 42.5 to 53.3 | 52 31 46 50 44 60 54 44 51 49 |

## Each exploration condition vs. demos only at the same demo budget

Rows "icm vs random" compare ICM with random instead (positive: ICM better). Rows with demos/task "all" average the per-budget differences.

| condition | expl. steps | demos/task | seeds | diff (pts) | 95% CI (bootstrap) | P(diff <= 0) | Welch p |
|---|---:|---:|---|---:|---|---:|---:|
| icm | 5000 | 10 | 10 vs 10 | -10.6 | -23.0 to +2.1 | 0.953 | 0.114 |
| icm | 5000 | 25 | 10 vs 10 | +3.0 | -9.5 to +14.5 | 0.309 | 0.627 |
| icm | 5000 | 40 | 10 vs 10 | +2.6 | -9.7 to +15.6 | 0.360 | 0.689 |
| icm | 5000 | all | pooled | -1.7 | -8.9 to +5.7 | 0.683 |  |
| icm | 20000 | 10 | 10 vs 10 | -19.5 | -33.4 to -5.2 | 0.996 | 0.016 |
| icm | 20000 | 25 | 10 vs 10 | -17.6 | -29.0 to -7.3 | 1.000 | 0.007 |
| icm | 20000 | 40 | 10 vs 10 | -19.6 | -31.6 to -6.5 | 0.997 | 0.008 |
| icm | 20000 | all | pooled | -18.9 | -26.2 to -11.6 | 1.000 |  |
| icm vs random | 5000 | 10 | 10 vs 10 | -0.2 | -10.5 to +10.6 | 0.521 | 0.970 |
| icm vs random | 5000 | 25 | 10 vs 10 | +15.0 | +2.4 to +26.8 | 0.010 | 0.027 |
| icm vs random | 5000 | 40 | 10 vs 10 | +21.2 | +12.5 to +29.9 | 0.000 | 0.000 |
| icm vs random | 5000 | all | pooled | +12.0 | +5.9 to +18.1 | 0.000 |  |
| icm vs random | 20000 | 10 | 10 vs 10 | -7.8 | -22.0 to +5.8 | 0.865 | 0.291 |
| icm vs random | 20000 | 25 | 10 vs 10 | -22.0 | -30.9 to -13.1 | 1.000 | 0.000 |
| icm vs random | 20000 | 40 | 10 vs 10 | -9.7 | -17.9 to -1.2 | 0.987 | 0.023 |
| icm vs random | 20000 | all | pooled | -13.2 | -19.5 to -7.0 | 1.000 |  |
| icmw | 5000 | 10 | 10 vs 10 | -31.9 | -44.3 to -19.0 | 1.000 | 0.000 |
| icmw | 5000 | 25 | 10 vs 10 | -23.5 | -34.5 to -13.5 | 1.000 | 0.001 |
| icmw | 5000 | 40 | 10 vs 10 | -34.0 | -46.2 to -21.0 | 1.000 | 0.000 |
| icmw | 5000 | all | pooled | -29.8 | -36.7 to -22.8 | 1.000 |  |
| icmw | 20000 | 10 | 10 vs 10 | -23.7 | -35.9 to -11.5 | 1.000 | 0.001 |
| icmw | 20000 | 25 | 10 vs 10 | -2.2 | -13.9 to +8.2 | 0.649 | 0.696 |
| icmw | 20000 | 40 | 10 vs 10 | -17.2 | -29.9 to -3.3 | 0.993 | 0.021 |
| icmw | 20000 | all | pooled | -14.4 | -21.4 to -7.2 | 1.000 |  |
| random | 5000 | 10 | 10 vs 10 | -10.4 | -22.5 to +1.6 | 0.954 | 0.109 |
| random | 5000 | 25 | 10 vs 10 | -12.0 | -25.6 to +1.4 | 0.961 | 0.099 |
| random | 5000 | 40 | 10 vs 10 | -18.6 | -30.5 to -5.5 | 0.997 | 0.011 |
| random | 5000 | all | pooled | -13.7 | -20.8 to -6.3 | 1.000 |  |
| random | 20000 | 10 | 10 vs 10 | -11.7 | -25.2 to +1.8 | 0.953 | 0.110 |
| random | 20000 | 25 | 10 vs 10 | +4.4 | -7.3 to +15.6 | 0.217 | 0.460 |
| random | 20000 | 40 | 10 vs 10 | -9.9 | -21.6 to +2.8 | 0.941 | 0.132 |
| random | 20000 | all | pooled | -5.7 | -12.8 to +1.4 | 0.938 |  |

## Exploration-data replicates

| condition | expl. steps | demos/task | collection seed | runs | mean % | std |
|---|---:|---:|---:|---:|---:|---:|
| icm | 5000 | 10 | 0 | 10 | 35.8 | 12.3 |
| icm | 5000 | 10 | 1 | 3 | 26.7 | 2.9 |
| icm | 5000 | 10 | 2 | 3 | 30.3 | 13.6 |
| icm | 5000 | 25 | 0 | 10 | 48.0 | 11.8 |
| icm | 5000 | 25 | 1 | 3 | 38.0 | 10.4 |
| icm | 5000 | 25 | 2 | 3 | 38.7 | 17.0 |
| icm | 5000 | 40 | 0 | 10 | 60.6 | 9.5 |
| icm | 5000 | 40 | 1 | 3 | 41.7 | 8.5 |
| icm | 5000 | 40 | 2 | 3 | 35.0 | 4.4 |
| icm | 20000 | 10 | 0 | 10 | 26.9 | 16.8 |
| icm | 20000 | 10 | 1 | 3 | 37.7 | 11.6 |
| icm | 20000 | 10 | 2 | 3 | 39.7 | 15.5 |
| icmw | 5000 | 10 | 0 | 10 | 14.5 | 13.0 |
| icmw | 5000 | 10 | 1 | 3 | 40.7 | 11.5 |
| icmw | 5000 | 10 | 2 | 3 | 21.7 | 13.2 |
| icmw | 5000 | 25 | 0 | 10 | 21.5 | 7.5 |
| icmw | 5000 | 25 | 1 | 3 | 42.3 | 9.5 |
| icmw | 5000 | 25 | 2 | 3 | 41.0 | 14.8 |
| icmw | 5000 | 40 | 0 | 10 | 24.0 | 10.5 |
| icmw | 5000 | 40 | 1 | 3 | 54.0 | 5.0 |
| icmw | 5000 | 40 | 2 | 3 | 42.3 | 4.9 |
| icmw | 20000 | 10 | 0 | 10 | 22.7 | 11.6 |
| icmw | 20000 | 10 | 1 | 3 | 28.7 | 19.7 |
| icmw | 20000 | 10 | 2 | 3 | 30.7 | 8.5 |
| icmw | 20000 | 25 | 0 | 10 | 42.8 | 8.7 |
| icmw | 20000 | 25 | 1 | 3 | 48.7 | 10.1 |
| icmw | 20000 | 25 | 2 | 3 | 36.0 | 10.4 |
| icmw | 20000 | 40 | 0 | 10 | 40.8 | 11.6 |
| icmw | 20000 | 40 | 1 | 3 | 51.7 | 8.5 |
| icmw | 20000 | 40 | 2 | 3 | 50.3 | 6.1 |
| random | 5000 | 10 | 0 | 10 | 36.0 | 11.0 |
| random | 5000 | 10 | 1 | 3 | 35.0 | 6.0 |
| random | 5000 | 10 | 3 | 3 | 10.7 | 4.0 |
| random | 5000 | 25 | 0 | 10 | 33.0 | 15.7 |
| random | 5000 | 25 | 1 | 3 | 49.3 | 5.0 |
| random | 5000 | 25 | 3 | 3 | 33.7 | 19.7 |
| random | 5000 | 40 | 0 | 10 | 39.4 | 9.1 |
| random | 5000 | 40 | 1 | 3 | 39.7 | 22.5 |
| random | 5000 | 40 | 3 | 3 | 27.7 | 10.3 |
| random | 20000 | 10 | 0 | 10 | 34.7 | 15.2 |
| random | 20000 | 10 | 1 | 3 | 36.0 | 7.9 |
| random | 20000 | 10 | 3 | 3 | 30.7 | 4.2 |

## Mixing-ratio ablation (exploration % of training frames)

| condition | expl. steps | demos/task | expl. % | runs | mean % | std | demos only at this budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| icm | 5000 | 10 | 10 | 5 | 40.0 | 17.8 | 46.4 |
| icm | 5000 | 10 | 25 | 5 | 30.4 | 18.1 | 46.4 |
| icm | 5000 | 10 | 50 | 10 | 35.8 | 12.3 | 46.4 |
| icm | 5000 | 25 | 10 | 5 | 46.0 | 18.4 | 45.0 |
| icm | 5000 | 25 | 25 | 5 | 42.8 | 12.1 | 45.0 |
| icm | 5000 | 25 | 50 | 10 | 48.0 | 11.8 | 45.0 |
| icm | 20000 | 10 | 25 | 5 | 25.8 | 22.2 | 46.4 |
| icm | 20000 | 10 | 50 | 10 | 26.9 | 16.8 | 46.4 |
| random | 5000 | 10 | 10 | 5 | 44.6 | 13.1 | 46.4 |
| random | 5000 | 10 | 25 | 5 | 29.2 | 10.4 | 46.4 |
| random | 5000 | 10 | 50 | 10 | 36.0 | 11.0 | 46.4 |
| random | 5000 | 25 | 10 | 5 | 47.0 | 14.2 | 45.0 |
| random | 5000 | 25 | 25 | 5 | 39.4 | 10.4 | 45.0 |
| random | 5000 | 25 | 50 | 10 | 33.0 | 15.7 | 45.0 |
| random | 20000 | 10 | 25 | 5 | 37.2 | 17.6 | 46.4 |
| random | 20000 | 10 | 50 | 10 | 34.7 | 15.2 | 46.4 |

## Paired comparisons (same demo subset, training seed and eval seed)

Each pair is one training seed at one demo budget; diff = A minus B in points. Rows with demos/task "all" average the per-budget mean differences.

| A | B | question | demos/task | pairs | diff (pts) | 95% CI (t) | 95% CI (bootstrap) | paired t p | Wilcoxon p | A wins |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|
| random 5k | demos only | co-training with random data vs demos only | 10 | 10 | -10.4 | -22.8 to +2.0 | -19.8 to +0.6 | 0.090 | 0.068 | 3/10 |
| random 5k | demos only | co-training with random data vs demos only | 25 | 10 | -12.0 | -23.3 to -0.7 | -20.9 to -2.4 | 0.040 | 0.062 | 3/10 |
| random 5k | demos only | co-training with random data vs demos only | 40 | 10 | -18.6 | -30.7 to -6.5 | -27.4 to -7.7 | 0.007 | 0.014 | 1/10 |
| random 5k | demos only | co-training with random data vs demos only | all | 30 | -13.7 | -19.8 to -7.5 | -19.2 to -7.8 | 0.000 | 0.000 | 7/30 |
| random 20k | demos only | co-training with random data vs demos only | 10 | 10 | -11.7 | -24.6 to +1.2 | -22.9 to -1.8 | 0.070 | 0.062 | 2/10 |
| random 20k | demos only | co-training with random data vs demos only | 25 | 10 | +4.4 | -3.3 to +12.1 | -1.8 to +10.9 | 0.231 | 0.193 | 7/10 |
| random 20k | demos only | co-training with random data vs demos only | 40 | 10 | -9.9 | -23.2 to +3.4 | -19.8 to +2.0 | 0.127 | 0.100 | 2/10 |
| random 20k | demos only | co-training with random data vs demos only | all | 30 | -5.7 | -12.2 to +0.7 | -11.1 to -0.1 | 0.079 | 0.057 | 11/30 |
| icm 5k | demos only | co-training with ICM data vs demos only | 10 | 10 | -10.6 | -27.7 to +6.5 | -23.6 to +4.2 | 0.193 | 0.492 | 3/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | 25 | 10 | +3.0 | -9.5 to +15.5 | -7.0 to +13.3 | 0.600 | 0.781 | 4/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | 40 | 10 | +2.6 | -10.6 to +15.8 | -8.5 to +13.3 | 0.667 | 0.609 | 6/10 |
| icm 5k | demos only | co-training with ICM data vs demos only | all | 30 | -1.7 | -9.3 to +6.0 | -8.2 to +5.4 | 0.659 | 0.688 | 13/30 |
| icm 20k | demos only | co-training with ICM data vs demos only | 10 | 10 | -19.5 | -27.7 to -11.3 | -26.6 to -13.0 | 0.000 | 0.002 | 0/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | 25 | 10 | -17.6 | -28.4 to -6.8 | -26.1 to -9.0 | 0.005 | 0.010 | 2/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | 40 | 10 | -19.6 | -35.2 to -4.0 | -31.3 to -6.1 | 0.019 | 0.020 | 2/10 |
| icm 20k | demos only | co-training with ICM data vs demos only | all | 30 | -18.9 | -24.9 to -12.9 | -24.4 to -13.2 | 0.000 | 0.000 | 4/30 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 10 | 10 | -31.9 | -42.4 to -21.4 | -40.5 to -23.3 | 0.000 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 25 | 10 | -23.5 | -33.6 to -13.4 | -32.6 to -16.2 | 0.001 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | 40 | 10 | -34.0 | -46.6 to -21.4 | -44.6 to -23.5 | 0.000 | 0.002 | 0/10 |
| icmw 5k | demos only | co-training with warmed-up ICM data vs demos only | all | 30 | -29.8 | -35.7 to -23.9 | -35.1 to -24.6 | 0.000 | 0.000 | 0/30 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 10 | 10 | -23.7 | -32.0 to -15.4 | -29.8 to -16.3 | 0.000 | 0.002 | 0/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 25 | 10 | -2.2 | -12.0 to +7.6 | -10.8 to +5.3 | 0.623 | 0.609 | 3/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | 40 | 10 | -17.2 | -36.3 to +1.9 | -31.9 to -0.5 | 0.072 | 0.098 | 2/10 |
| icmw 20k | demos only | co-training with warmed-up ICM data vs demos only | all | 30 | -14.4 | -21.9 to -6.9 | -20.6 to -7.8 | 0.001 | 0.001 | 5/30 |
| icm 5k | random 5k | ICM vs random data, same budget | 10 | 10 | -0.2 | -7.5 to +7.1 | -6.1 to +5.9 | 0.952 | 1.000 | 5/10 |
| icm 5k | random 5k | ICM vs random data, same budget | 25 | 10 | +15.0 | +3.0 to +27.0 | +5.5 to +25.0 | 0.020 | 0.021 | 8/10 |
| icm 5k | random 5k | ICM vs random data, same budget | 40 | 10 | +21.2 | +11.8 to +30.6 | +13.5 to +29.0 | 0.001 | 0.004 | 9/10 |
| icm 5k | random 5k | ICM vs random data, same budget | all | 30 | +12.0 | +6.0 to +18.0 | +7.4 to +16.7 | 0.000 | 0.001 | 22/30 |
| icm 20k | random 20k | ICM vs random data, same budget | 10 | 10 | -7.8 | -19.1 to +3.5 | -16.8 to +1.4 | 0.153 | 0.160 | 4/10 |
| icm 20k | random 20k | ICM vs random data, same budget | 25 | 10 | -22.0 | -30.2 to -13.8 | -28.5 to -15.0 | 0.000 | 0.002 | 0/10 |
| icm 20k | random 20k | ICM vs random data, same budget | 40 | 10 | -9.7 | -15.4 to -4.0 | -13.9 to -4.7 | 0.004 | 0.010 | 1/10 |
| icm 20k | random 20k | ICM vs random data, same budget | all | 30 | -13.2 | -18.2 to -8.2 | -17.3 to -9.0 | 0.000 | 0.000 | 5/30 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 10 | 10 | -21.5 | -32.7 to -10.3 | -30.6 to -12.1 | 0.002 | 0.004 | 1/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 25 | 10 | -11.5 | -24.9 to +1.9 | -23.0 to -1.4 | 0.083 | 0.098 | 2/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | 40 | 10 | -15.4 | -25.0 to -5.8 | -22.8 to -7.0 | 0.005 | 0.012 | 1/10 |
| icmw 5k | random 5k | warmed-up ICM vs random data, same budget | all | 30 | -16.1 | -22.1 to -10.1 | -21.6 to -10.7 | 0.000 | 0.000 | 4/30 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 10 | 10 | -12.0 | -23.6 to -0.4 | -20.6 to -1.7 | 0.044 | 0.098 | 3/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 25 | 10 | -6.6 | -12.2 to -1.0 | -11.3 to -2.1 | 0.026 | 0.025 | 3/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | 40 | 10 | -7.3 | -18.1 to +3.5 | -16.1 to +1.4 | 0.162 | 0.195 | 2/10 |
| icmw 20k | random 20k | warmed-up ICM vs random data, same budget | all | 30 | -8.6 | -13.6 to -3.7 | -13.1 to -3.9 | 0.001 | 0.002 | 8/30 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 10 | 10 | -4.2 | -13.0 to +4.6 | -11.4 to +2.8 | 0.310 | 0.338 | 4/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 25 | 10 | +15.4 | +5.5 to +25.3 | +6.7 to +22.9 | 0.007 | 0.014 | 8/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | 40 | 10 | +2.4 | -6.2 to +11.0 | -4.6 to +9.4 | 0.546 | 0.332 | 7/10 |
| icmw 20k | icm 20k | warmed-up ICM vs barely trained ICM | all | 30 | +4.5 | -1.0 to +10.1 | +0.1 to +8.8 | 0.106 | 0.102 | 19/30 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 10 | 10 | -6.1 | -16.8 to +4.6 | -14.9 to +2.5 | 0.231 | 0.375 | 4/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 25 | 10 | -6.8 | -13.5 to -0.1 | -12.8 to -2.1 | 0.048 | 0.023 | 1/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | 40 | 10 | -7.9 | -17.8 to +2.0 | -15.9 to +0.4 | 0.103 | 0.152 | 2/10 |
| demos only 10k | demos only | dilution: half the demo gradient steps | all | 30 | -6.9 | -11.6 to -2.3 | -11.3 to -2.7 | 0.005 | 0.007 | 7/30 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -5.6 | -23.4 to +12.2 | -20.9 to +8.6 | 0.496 | 0.625 | 4/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | +11.2 | +2.5 to +19.9 | +4.3 to +18.5 | 0.018 | 0.021 | 9/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -2.0 | -12.7 to +8.7 | -10.8 to +6.8 | 0.683 | 0.695 | 4/10 |
| random 20k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | +1.2 | -5.9 to +8.3 | -5.0 to +7.4 | 0.733 | 0.544 | 17/30 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -13.4 | -28.0 to +1.2 | -25.9 to -1.9 | 0.068 | 0.094 | 3/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -10.8 | -21.2 to -0.4 | -19.7 to -2.2 | 0.044 | 0.064 | 3/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -11.7 | -24.2 to +0.8 | -21.2 to -1.0 | 0.063 | 0.049 | 2/10 |
| icm 20k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -12.0 | -18.3 to -5.6 | -18.0 to -6.1 | 0.001 | 0.001 | 8/30 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -4.3 | -18.9 to +10.3 | -16.1 to +7.5 | 0.522 | 0.557 | 5/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | -5.2 | -16.8 to +6.4 | -15.0 to +4.1 | 0.337 | 0.391 | 5/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | -10.7 | -21.2 to -0.2 | -18.9 to -1.7 | 0.047 | 0.049 | 3/10 |
| random 5k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | -6.7 | -13.0 to -0.4 | -12.5 to -0.6 | 0.037 | 0.040 | 13/30 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 10 | 10 | -4.5 | -22.3 to +13.3 | -18.6 to +10.5 | 0.582 | 0.695 | 5/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 25 | 10 | +9.8 | -5.1 to +24.7 | -2.5 to +22.1 | 0.172 | 0.193 | 6/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | 40 | 10 | +10.5 | +0.8 to +20.2 | +2.7 to +18.6 | 0.036 | 0.080 | 6/10 |
| icm 5k | demos only 10k | 50% mix vs demos at matched demo exposure | all | 30 | +5.3 | -2.5 to +13.1 | -1.5 to +12.4 | 0.177 | 0.181 | 17/30 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | +13.0 | -2.4 to +28.4 | +0.2 to +25.5 | 0.089 | 0.084 | 7/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | +4.9 | -7.9 to +17.7 | -6.3 to +15.0 | 0.410 | 0.268 | 7/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -6.2 | -19.8 to +7.4 | -17.1 to +5.1 | 0.331 | 0.375 | 4/10 |
| seq-random 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | +3.9 | -3.8 to +11.6 | -2.8 to +10.5 | 0.306 | 0.280 | 18/30 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | -3.8 | -24.4 to +16.8 | -21.7 to +12.2 | 0.686 | 0.770 | 4/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | -7.1 | -23.6 to +9.4 | -21.6 to +5.9 | 0.355 | 0.492 | 4/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -25.4 | -41.1 to -9.7 | -37.4 to -11.9 | 0.005 | 0.014 | 2/10 |
| seq-icm 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | -12.1 | -21.7 to -2.5 | -20.6 to -3.8 | 0.016 | 0.024 | 10/30 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 10 | 10 | +8.3 | -6.2 to +22.8 | -4.2 to +19.5 | 0.229 | 0.193 | 7/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 25 | 10 | +10.7 | -2.8 to +24.2 | -0.5 to +21.5 | 0.106 | 0.154 | 7/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | 40 | 10 | -4.4 | -26.0 to +17.2 | -21.5 to +14.1 | 0.656 | 0.607 | 4/10 |
| seq-icmw 20k | demos only 10k | exploration pretraining vs none, matched demo steps | all | 30 | +4.9 | -4.0 to +13.8 | -3.2 to +13.1 | 0.272 | 0.241 | 18/30 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | +6.9 | -7.0 to +20.8 | -4.6 to +18.4 | 0.290 | 0.242 | 7/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | -1.9 | -16.1 to +12.3 | -13.2 to +10.1 | 0.769 | 0.570 | 3/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -14.1 | -27.8 to -0.4 | -23.9 to -1.8 | 0.044 | 0.045 | 1/10 |
| seq-random 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -3.0 | -10.8 to +4.7 | -9.4 to +3.7 | 0.429 | 0.320 | 11/30 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | -9.9 | -26.8 to +7.0 | -23.6 to +4.1 | 0.217 | 0.225 | 4/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | -13.9 | -28.5 to +0.7 | -26.5 to -2.4 | 0.060 | 0.062 | 3/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -33.3 | -50.0 to -16.6 | -46.2 to -18.6 | 0.001 | 0.006 | 1/10 |
| seq-icm 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -19.0 | -28.0 to -10.0 | -26.7 to -11.4 | 0.000 | 0.000 | 8/30 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 10 | 10 | +2.2 | -10.1 to +14.5 | -8.0 to +12.1 | 0.695 | 0.607 | 7/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 25 | 10 | +3.9 | -9.4 to +17.2 | -6.4 to +15.3 | 0.524 | 0.625 | 6/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | 40 | 10 | -12.3 | -35.3 to +10.7 | -29.8 to +8.2 | 0.257 | 0.193 | 3/10 |
| seq-icmw 20k | demos only | two-stage vs demos only, matched total steps | all | 30 | -2.1 | -11.0 to +6.9 | -9.8 to +6.3 | 0.640 | 0.565 | 16/30 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 10 | 10 | +18.6 | +5.4 to +31.8 | +8.2 to +29.7 | 0.011 | 0.016 | 7/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 25 | 10 | -6.3 | -20.2 to +7.6 | -17.8 to +5.4 | 0.334 | 0.322 | 3/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | 40 | 10 | -4.2 | -12.8 to +4.4 | -11.4 to +2.8 | 0.299 | 0.285 | 3/10 |
| seq-random 20k | random 20k | two-stage vs co-training, same data | all | 30 | +2.7 | -4.8 to +10.2 | -2.9 to +8.5 | 0.466 | 0.657 | 13/30 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 10 | 10 | +9.6 | -10.0 to +29.2 | -7.4 to +24.9 | 0.297 | 0.432 | 5/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 25 | 10 | +3.7 | -7.6 to +15.0 | -5.4 to +12.9 | 0.477 | 0.496 | 6/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | 40 | 10 | -13.7 | -28.6 to +1.2 | -26.1 to -1.1 | 0.068 | 0.125 | 2/10 |
| seq-icm 20k | icm 20k | two-stage vs co-training, same data | all | 30 | -0.1 | -8.9 to +8.6 | -7.7 to +7.3 | 0.975 | 0.957 | 13/30 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 10 | 10 | -16.8 | -33.8 to +0.2 | -31.6 to -4.2 | 0.052 | 0.049 | 2/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 25 | 10 | -12.0 | -27.5 to +3.5 | -25.2 to +0.8 | 0.115 | 0.131 | 4/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | 40 | 10 | -19.2 | -31.2 to -7.2 | -29.2 to -9.6 | 0.005 | 0.010 | 2/10 |
| seq-icm 20k | seq-random 20k | ICM vs random data, two-stage | all | 30 | -16.0 | -23.6 to -8.4 | -23.3 to -9.0 | 0.000 | 0.000 | 8/30 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 10 | 10 | -4.7 | -12.6 to +3.2 | -11.3 to +1.6 | 0.209 | 0.322 | 4/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 25 | 10 | +5.8 | -5.5 to +17.1 | -4.3 to +14.1 | 0.276 | 0.322 | 8/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | 40 | 10 | +1.8 | -12.7 to +16.3 | -10.6 to +13.1 | 0.785 | 0.664 | 6/10 |
| seq-icmw 20k | seq-random 20k | warmed-up ICM vs random data, two-stage | all | 30 | +1.0 | -5.1 to +7.0 | -4.5 to +6.4 | 0.746 | 0.642 | 18/30 |
