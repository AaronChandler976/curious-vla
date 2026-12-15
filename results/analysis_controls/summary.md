# December controls (closed loop, n_action_steps 10)

Success over 100 episodes per run (50 per task). Differences are paired by training seed against demos only at the same demo budget (demos-only seeds 0-9 exist for every budget). CIs are 95%.

## Controls vs demos only

| condition | demos/task | runs | collections | mean % | demos only (same seeds) | diff | 95% CI (t) | 95% CI (bootstrap) | p | diff vs plain random | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| other-task demos (positive control) | 10 | 10 | 3 | 81.1 | 78.2 | +2.9 | -6.0 to +11.8 | -4.0 to +10.4 | 0.482 |  |  |
| other-task demos, labelled 'explore the scene' | 10 | 3 | 3 | 74.0 | 73.0 | +1.0 | -16.4 to +18.4 | -6.0 to +8.0 | 0.828 |  |  |
| perturbed demos-only policy | 10 | 10 | 3 | 72.0 | 78.2 | -6.2 | -15.9 to +3.5 | -14.6 to +1.2 | 0.181 |  |  |
| random, actions rescaled x0.25 | 10 | 6 | 1 | 74.0 | 75.2 | -1.2 | -13.8 to +11.5 | -10.3 to +7.3 | 0.822 | +5.0 | -6.4 to +16.4 |
| random, empty instruction | 10 | 6 | 1 | 56.3 | 75.2 | -18.8 | -27.3 to -10.3 | -25.3 to -13.8 | 0.002 | -12.7 | -21.8 to -3.5 |
| random, labelled with the task instruction | 10 | 3 | 1 | 0.0 | 73.0 | -73.0 | -118.2 to -27.8 | -84.0 to -52.0 | 0.02 | -59.3 | -91.0 to -27.7 |
| random, small actions (x0.25) | 10 | 9 | 3 | 75.2 | 76.7 | -1.4 | -9.8 to +6.9 | -7.4 to +5.8 | 0.7 |  |  |
| other-task demos (positive control) | 25 | 3 | 3 | 85.0 | 82.7 | +2.3 | -7.7 to +12.4 | +0.0 to +7.0 | 0.423 |  |  |
| perturbed demos-only policy | 25 | 3 | 3 | 69.0 | 82.7 | -13.7 | -58.8 to +31.5 | -34.0 to +1.0 | 0.323 |  |  |
| random, small actions (x0.25) | 25 | 3 | 3 | 86.7 | 82.7 | +4.0 | -17.2 to +25.2 | -5.0 to +12.0 | 0.503 |  |  |

## Exploration collection as the unit (5k steps, 10 demos/task)

One paired difference vs demos only per collection (mean over its training seeds).

| source | collections | mean diff vs demos | 95% CI (t over collections) | collections below demos | per-collection diffs |
|---|---:|---:|---|---:|---|
| ICM | 9 | -19.9 | -24.6 to -15.3 | 9 of 9 | -22 -13 -28 -14 -16 -17 -24 -16 -29 |
| perturbed demos-only policy | 3 | -5.3 | -27.7 to +17.1 | 2 of 3 | -14 +4 -6 |
| random | 9 | -13.0 | -21.3 to -4.8 | 8 of 9 | -10 -14 -32 -22 -12 -6 -18 +5 -6 |
| random, small actions (x0.25) | 3 | -1.5 | -20.1 to +17.2 | 2 of 3 | +6 -2 -9 |

**ICM vs random** over collections (9 vs 9): -6.9 points, 95% CI -15.8 to +2.0 (Welch p = 0.117); equivalence within +-5 points: TOST p = 0.675 (not shown).

**perturbed demos-only policy vs random** over collections (3 vs 9): +7.7 points, 95% CI -9.7 to +25.1 (Welch p = 0.289); equivalence within +-5 points: TOST p = 0.654 (not shown).

**random, small actions (x0.25) vs random** over collections (3 vs 9): +11.6 points, 95% CI -2.8 to +26.0 (Welch p = 0.094); equivalence within +-5 points: TOST p = 0.852 (not shown).
