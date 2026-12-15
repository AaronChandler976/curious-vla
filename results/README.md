# Experiment results and eval logs

Result tables and per-run evaluation logs behind the final report and talk.
464 fine-tuning runs of SmolVLA on LIBERO-Object (tasks 0-1), 100 eval episodes each
(50 per task). Checkpoints, datasets and rollout videos are not included (see the
top-level README for the released checkpoints and exploration datasets).

## Folders

| Path | What it is |
|---|---|
| `analysis_replan10/` | **Main results.** Closed-loop eval, replanning every 10 actions (`n_action_steps 10`, the `eval_nas10` re-eval). |
| `analysis_controls/` | December controls (80 runs plus the matching 10-demo baselines), closed loop: `runs.csv`, `controls.csv` (paired differences), `collections.csv` (one row per exploration collection), `summary.md`, `controls_table.tex`, `prompt_similarity.{csv,json}`. |
| `analysis_openloop/` | Original open-loop eval (`n_action_steps 50`), plus exploration-data statistics and training-cost profile. |
| `results.csv` | One row per run from the open-loop eval (`hpc/summarize_results.py`). |
| `runs/<run>/eval_nas10/eval_info.json` | Per-run, per-episode results for the replan-every-10 eval. |
| `runs/<run>/eval/eval_info.json` | Per-run, per-episode results for the open-loop eval. |

Run names: `<condition>_libero_object_tasks0-1_n<demos per task>_s<seed>[_suffix]`.
`demos` is the demos-only baseline; `mix-<explorer>-<steps>` co-trains on demos plus
exploration data (explorer `random`, `icm` or warmed-up `icmw`, 5000 or 20000 steps; December controls add
`rsmall` (random ×0.25), `pnoise` (perturbed demos-only policy) and `otherdemos` (real demos of tasks 2–9));
`seq-<explorer>-<steps>` trains on exploration data first, then demos. Suffix `_t10000`
is a 10k-step training variant, `_f10`/`_f25` are mixing-ratio variants, `_e<k>` is
exploration collection k, and `_v<variant>` is an instruction or label variant (`noprompt`,
`taskprompt`, `explprompt`, `ascale`).
Each `eval_info.json` has `per_task` (per-episode rewards and success), `per_group`
and `overall` (`pc_success`, `n_episodes`, 95% CI). Video paths in them point to
rollout videos that are not in the repo.

## Files in each analysis folder

| File | Contents |
|---|---|
| `runs.csv` | One row per run: condition, exploration steps, demos/task, seed, success %. |
| `paired.csv` | Paired (same seed) comparisons between conditions: mean difference, CIs, paired t and Wilcoxon p-values, win counts. |
| `summary.csv`, `summary.md` | Mean, std and 95% CIs (t over seeds, hierarchical bootstrap) per condition. |
| `comparisons.csv` | Each condition vs. demos only: difference, bootstrap CI, p-values (pooled over budgets in the `all` rows). |
| `fig_*.pdf` | Diagnostic figures from `hpc/analyze_results.py`. |
| `exploration_stats.csv` (open-loop folder) | What is in each exploration dataset. |
| `train_profile.csv`, `train_profile.txt` (open-loop folder) | Per-run step time, throughput and peak GPU memory. |

## What feeds the report

`hpc/talk_figures.py` reads `runs.csv`, `paired.csv` and `summary.md` from both folders:

| Report item | Source |
|---|---|
| Fig. `c0_eval` (open loop vs. replan every 10) | `analysis_replan10/runs.csv` + `analysis_openloop/runs.csv` |
| Fig. `c1_main` (main comparison) | `analysis_replan10/runs.csv` |
| Fig. `c2_replicates` (source effect, re-collections) | `analysis_replan10/runs.csv` |
| Fig. `c3_ratio` (mixing ratio) | `analysis_replan10/runs.csv` |
| Fig. `c4_paired` (paired differences) | `analysis_replan10/paired.csv` |
| Table "What is in each exploration dataset" | `analysis_openloop/exploration_stats.csv` |
| Table "Training and inference cost" (training side) | `analysis_openloop/train_profile.txt` |
| Fig. `c6_controls`, Table "Controls" | `analysis_controls/runs.csv`, `controls_table.tex` |
| Numbers quoted in the text | `analysis_replan10/summary.md`, `comparisons.csv` |

## Regenerating

From a checkout with the full `runs/` directory (on the cluster):

```bash
python hpc/summarize_results.py runs                                        # runs/results.csv
python hpc/analyze_results.py runs --eval-dir eval_nas10 --out runs/analysis_nas10
python hpc/analyze_results.py runs --eval-dir eval       --out runs/analysis
python hpc/exploration_stats.py runs --out runs/analysis/exploration_stats.csv
python3 hpc/train_profile.py runs/logs > runs/analysis/train_profile.csv
python hpc/talk_figures.py --an runs/analysis_nas10 --an-open runs/analysis --out report/figures
```

`talk_figures.py` only needs the analysis folders, so the report figures can also be
rebuilt from this folder by passing `--an results/analysis_replan10 --an-open results/analysis_openloop`.

December controls, from the per-run eval files:

```bash
python hpc/analyze_controls.py <eval dir> [<more eval dirs>] --out results/analysis_controls
python hpc/controls_figures.py --an results/analysis_controls --out report/figures
python3 hpc/fill_report_table.py results/analysis_controls/controls_table.tex controls_table
```
