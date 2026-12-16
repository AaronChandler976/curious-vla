# It's the Actions, Not the Explorer: Task-Free Exploration Data Hurts Behavior-Cloning Fine-Tuning of a Small VLA

**Team:** Aaron Chandler (CMPE 249 Intelligent Autonomous Systems, SJSU, Fall 2026)
**Track:** Research (VLA / robotics)
**Report:** [`report/main.pdf`](report/main.pdf) · **Slides:** [`slides/talk.pdf`](slides/talk.pdf) · **Video:** [youtu.be/jtddSRc75LY](https://youtu.be/jtddSRc75LY)

## Abstract

Vision-language-action (VLA) models learn manipulation from teleoperated demonstrations, which are expensive, while a robot can collect task-free exploration data almost for free. World-Env (arXiv:2509.24948) and TAP (ICML 2026, arXiv:2607.02466) show exploration data can help a VLA through reinforcement learning or inverse-dynamics pretraining. This project asks a narrower question: **under matched budgets, does the *source* of the exploration data matter when it is added to ordinary fine-tuning?** We fine-tune SmolVLA (450M parameters) on LIBERO-Object tasks 0 and 1 with 10, 25 or 40 demonstrations per task and compare:

1. **Demos only.**
2. **Demos + random exploration** (uniform actions held for 5 steps).
3. **Demos + ICM exploration** (PPO on the Intrinsic Curiosity Module reward, Pathak et al. 2017).

Exploration is matched by collected environment steps (5k and 20k), training by gradient steps (20k), and every cell has 10 training seeds.

## Results

All 464 fine-tunes are finished. Each is scored on 100 rollouts, replanning every 10 actions (`n_action_steps=10`; see the evaluation note below). Full tables are in [`results/analysis_replan10/summary.md`](results/analysis_replan10/summary.md) (a copy of `runs/analysis_nas10/`), made by `hpc/analyze_results.py --eval-dir eval_nas10`, and the paper is [`report/main.pdf`](report/main.pdf).

- **Every exploration condition lowers success.** Paired change vs demos only, pooled over 10/25/40 demos (30 pairs each), in points:

  | | 5k steps | 20k steps |
  |---|---:|---:|
  | random | −11.9 | −9.3 |
  | ICM | −9.6 | −11.5 |
  | trained ICM | −23.7 | −12.3 |

  All six pooled 95% intervals exclude zero. The harm is concentrated at 10 demos (all six cells exclude zero); at 25 and 40 demos only 5 of 12 do.
- **Value per unit of data:** every mix is worth fewer demos than it contains. At 40 demos/task, + 5k random steps performs like about 26 demos of demos-only training, + 5k trained-ICM steps like about 12 (demonstration-equivalent table in the report).
- **It is active harm, not dilution.** Demos only trained for 10k steps (the demo exposure of a 50% mix) matches 20k steps (+0.1), yet every mix is 9 to 12 points below it.
- **Exploration first, then demos, doesn't help either:** −4.0 (random), −11.3 (ICM) and −7.5 (trained ICM) vs demos at 10k steps.
- **No curiosity explorer beat random.** ICM vs random is +2.3 [−4.4, +8.9] / −2.3 [−7.0, +2.4]: inconclusive by the ±5-point equivalence rule, not a proven null. A trained ICM explorer (265 PPO updates) moves objects in 92–100% of episodes, yet its data is no better than random, and at 5k steps it is worse (−11.8). Independent re-collections of one method differ by up to 29 points.
- **Why:** SmolVLA fine-tunes only its action expert (the VLM is frozen), and exploration actions are not predictable from observations (held-out R² ≤ 0.01 vs 0.42 for demos; `hpc/exploration_stats.py`).
- **Evaluation note:** executing each 50-action chunk open loop (the checkpoint default) scored 18 to 38 points lower, doubled the seed noise, and produced a spurious ICM-vs-random effect (+12 / −13). The official `smolvla_libero` checkpoint goes from 64% to 82% on these tasks when replanning every 10 actions.

| Condition (10 seeds each) | 10 demos | 25 demos | 40 demos |
|---|---:|---:|---:|
| Demos only | 78.2 | 83.3 | 90.1 |
| + random 5k / 20k | 68.6 / 57.3 | 63.7 / 82.6 | 83.6 / 83.9 |
| + ICM 5k / 20k | 56.0 / 53.4 | 79.1 / 79.5 | 87.6 / 84.1 |
| + trained ICM 5k / 20k | 41.6 / 54.9 | 60.1 / 78.1 | 78.8 / 81.7 |

Task success (%), replanning every 10 actions.

### December controls: what carries the harm

80 more fine-tunes (71 on the HPC, 9 on an RTX 5070 Ti desktop), all at 10 demos/task with 5k exploration steps at 50% of frames (a few at 25), paired by seed with demos only. Tables: [`results/analysis_controls/summary.md`](results/analysis_controls/summary.md), made by `hpc/analyze_controls.py`; figure `c6_controls` and Table III in the report.

| Data mixed in (10 demos/task) | runs | Δ vs demos only, points [95% CI] |
|---|---:|---|
| random, 9 independent collections | 28 | −12.8 [−19.1, −6.5] |
| ICM, 9 independent collections | 28 | −20.6 [−28.4, −12.8] |
| random, small actions (×0.25) | 9 | −1.4 [−9.8, +6.9] |
| perturbed demos-only policy (World-Env-style, noise 0.05) | 10 | −6.2 [−15.9, +3.5] |
| real demos of the other 8 LIBERO-Object tasks (positive control) | 10 | +2.9 [−6.0, +11.8] |
| random, empty instruction | 6 | −18.8 [−27.3, −10.3] |
| random, labels rescaled ×0.25 | 6 | −1.2 [−13.8, +11.5] |
| random, labelled with the task instruction | 3 | −73.0 (0% success) |

- **The harm is real at the collection level.** One paired difference per collection: random −13.0 [−21.3, −4.8] (8 of 9 collections below demos only), ICM −19.9 [−24.6, −15.3] (9 of 9).
- **The source effect is still unresolved.** ICM − random over 9 vs 9 collections is −6.9 [−15.8, +2.0] (p = 0.12); equivalence within ±5 points is not shown. Seed SD is about 12 points and collection SD 3–6, so resolving it would take roughly 300–400 more fine-tunes; more seeds alone do not help.
- **Action magnitude carries most of the harm.** Shrinking random actions to demo scale, at collection or by rescaling labels, removes nearly all of it. On-task perturbed-policy data roughly halves it (+7.7 vs random over collections, p = 0.29).
- **The mixing channel itself does not destroy value, but adds little.** Real other-task demos are neutral (+2.9).
- **The instruction routes the harm.** An empty label is worse than "explore the scene", and the task label collapses success to 0%. The frozen SmolVLM2 puts "explore the scene" and the empty prompt equally far from the task prompts (`hpc/prompt_similarity.py`), so text-embedding distance does not predict interference.

## Repository structure

| Path | Contents |
|---|---|
| `hpc/` | The whole experiment pipeline for the SJSU CoE HPC (Slurm, offline nodes); see [`hpc/README.md`](hpc/README.md) |
| `hpc/plan.txt` | Every run in the study, one per line; `hpc/autopilot.sh` keeps it running |
| `hpc/collect_exploration.py` | Random, small-action random, ICM, warmed-up ICM and perturbed-policy explorers, recording in the demo dataset's exact format |
| `hpc/build_dataset.py`, `hpc/verify_training_data.py` | Build each training set from raw rows (demos only, mix, or exploration only) and verify every sampled frame |
| `hpc/02_finetune_demos.sbatch` | One fine-tune (co-training, two-stage, or demos only) followed by the LIBERO evaluation |
| `hpc/analyze_results.py` | Per-cell means, hierarchical-bootstrap CIs, paired comparisons, vector figures |
| `hpc/analyze_controls.py`, `hpc/controls_figures.py`, `hpc/fill_report_table.py` | December controls: paired and per-collection analysis, figure `c6_controls`, and the report's controls table |
| `hpc/prompt_similarity.py` | Where the exploration instruction sits among LIBERO instructions in the frozen SmolVLM2 embedding |
| `hpc/desktop_runner.sh`, `hpc/plan_desktop.txt` | Runs part of the plan on a local GPU with the same job script |
| `hpc/exploration_stats.py`, `hpc/train_profile.py`, `hpc/profile_inference.py` | Exploration-data diagnostics, training cost, inference latency and memory |
| `docs/research-review.md` | Novelty and state-of-the-art check, the proposal feedback, falsification plan |
| `literature-survey.md`, `ai-novelty-feasibility-audit.md` | Proposal-stage survey and AI novelty audit |
| `slides/` | Talk (Beamer); `hpc/talk_figures.py` makes its figures |
| `report/` | Final report (LaTeX, IEEE conference format) |
| `results/` | Experiment logs: per-run eval results for all 544 runs, the analysis tables behind every report figure, training-cost and exploration statistics; see [`results/README.md`](results/README.md) |
| `runs/` | Checkpoints and raw training logs; git-ignored, created on the cluster |

## Environment setup

Pinned: `lerobot[smolvla,libero]==0.7.0`, Python 3.12, torch 2.9.1 (CUDA 12.6 build). HPC3 has no internet, so the environment, models, demos and LIBERO assets are built on a machine that has it and copied over:

```bash
git clone -b hpc-scripts https://github.com/AaronChandler976/curious-vla.git && cd curious-vla
bash hpc/stage_from_desktop.sh                   # packed env, HF cache, LIBERO assets -> HPC3
ssh hpc3 'cd ~/curious-vla && bash hpc/verify_cache.sh && sbatch hpc/dry_run.sbatch'
```

On a machine with internet and a GPU, `bash hpc/setup_env.sh` installs the same environment in place, and every script runs without Slurm.

## Training and evaluation

```bash
# Everything in hpc/plan.txt, unattended (cron every 20 min on the login node):
bash hpc/autopilot.sh
# One run by hand, e.g. 10 demos/task + 5k random exploration steps, seed 0:
EXPLORE_METHOD=random EXPLORE_STEPS=5000 N_DEMOS=10 SEED=0 sbatch hpc/02_finetune_demos.sbatch
# Collect exploration data (random | icm | icmw):
EXPLORE_METHOD=icm sbatch hpc/03_collect.sbatch
# Results and figures:
python hpc/analyze_results.py runs              # -> runs/analysis/
```

## Inference

Any checkpoint can be run in the LIBERO simulator:

```bash
lerobot-eval --policy.path=runs/<run>/checkpoints/last/pretrained_model \
  --env.type=libero --env.task=libero_object --env.task_ids='[0,1]' --eval.n_episodes=50
python hpc/profile_inference.py --policy runs/<run>/checkpoints/last/pretrained_model   # latency and memory
```

## Models and data

- Base model: [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base), given LIBERO's feature format by `hpc/make_base_policy.py`
- Reference checkpoint: [`HuggingFaceVLA/smolvla_libero`](https://huggingface.co/HuggingFaceVLA/smolvla_libero)
- Demonstrations: [`HuggingFaceVLA/libero`](https://huggingface.co/datasets/HuggingFaceVLA/libero); simulator assets: [`lerobot/libero-assets`](https://huggingface.co/datasets/lerobot/libero-assets)
- Our checkpoints: [`ac976/curious-vla-smolvla`](https://huggingface.co/ac976/curious-vla-smolvla) (demos only, + random, + ICM and + trained ICM at 40 demos/task, seed 0, with their eval results)
- Our exploration data: [`ac976/curious-vla-exploration`](https://huggingface.co/datasets/ac976/curious-vla-exploration) (random, ICM and warmed-up ICM, 20k steps each, in the LIBERO demo format)
- All 464 checkpoints and the full `runs/` tree stay on the SJSU HPC; ask for any other run

## Compute

SJSU CoE HPC: A100 40GB and H100 nodes. One 20k-step fine-tune takes 1.0 h on an H100 (1.6 h on an A100) at 7.7 GB peak memory; 20k exploration steps take about 32 minutes.
