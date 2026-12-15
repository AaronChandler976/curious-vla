#!/bin/bash
# Train the runs in hpc/plan_desktop.txt one after another on the desktop GPU, with the same job
# script as the cluster (hpc/02_finetune_demos.sbatch run by bash, no Slurm). Desktop paths come
# from DESKTOP_ENV (default ~/cvla-desk/env.sh: RUNS_DIR, HF cache, cu128 venv, LIBERO config).
#   nohup bash hpc/desktop_runner.sh > ~/cvla-desk/logs/runner.log 2>&1 &
# A run is done when RUNS_DIR/<run>/eval_nas10/eval_info.json exists. Re-reads the plan after
# every run, so lines can be added while it runs.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source "${DESKTOP_ENV:-$HOME/cvla-desk/env.sh}"
source hpc/config.sh >/dev/null
suffix="${LIBERO_SUITE}_tasks${LIBERO_TASK_IDS//,/-}"
declare -A FAILS
while true; do
  next=""
  while read -r kind m bud n s es pct var; do
    [[ "$kind" == mix ]] || continue
    es=${es:-0}; pct=${pct:-50}; var=${var:--}; esuf=""; fsuf=""; vsuf=""
    (( es > 0 )) && esuf="_e$es"; [[ "$pct" != 50 ]] && fsuf="_f$pct"; [[ "$var" != - ]] && vsuf="_v$var"
    run="mix-$m-${bud}_${suffix}_n${n}_s${s}${esuf}${fsuf}${vsuf}"
    [[ -f "$RUNS_DIR/$run/eval_nas10/eval_info.json" ]] && continue
    (( ${FAILS[$run]:-0} >= 2 )) && continue
    next="$run|$m|$bud|$n|$s|$es|$pct|$var"; break
  done < <(grep -vE '^\s*(#|$)' hpc/plan_desktop.txt)
  [[ -z "$next" ]] && { echo "$(date '+%F %T') desktop plan complete"; break; }
  IFS='|' read -r run m bud n s es pct var <<<"$next"
  echo "$(date '+%F %T') start $run"
  mkdir -p "$RUNS_DIR/logs"
  # Run a copy of the job script, as Slurm does: bash reads a script while it runs, so editing
  # hpc/02_finetune_demos.sbatch during a run would otherwise change the running job.
  job="$RUNS_DIR/logs/$run-desktop.sbatch"; cp hpc/02_finetune_demos.sbatch "$job"
  if env EXPLORE_METHOD=$m EXPLORE_STEPS=$bud N_DEMOS=$n SEED=$s EXPLORE_SEED=$es EXPLORE_PCT=$pct VARIANT=$var \
       bash "$job" > "$RUNS_DIR/logs/$run-desktop.out" 2>&1 &&
     [[ -f "$RUNS_DIR/$run/eval_nas10/eval_info.json" ]]; then
    echo "$(date '+%F %T') done $run"
  else
    FAILS[$run]=$(( ${FAILS[$run]:-0} + 1 )); echo "$(date '+%F %T') FAILED $run (see $RUNS_DIR/logs/$run-desktop.out)"
  fi
done
