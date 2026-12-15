#!/bin/bash
# Fine-tune SmolVLA on N demos per task (optionally mixed with exploration data), then evaluate.
# One job = one point on the "success vs. number of demos / exploration data" curves. Examples:
#   sbatch hpc/02_finetune_demos.sbatch                              # demos only, 10 demos, seed 0
#   N_DEMOS=25 SEED=1 sbatch hpc/02_finetune_demos.sbatch
#   EXPLORE_METHOD=icm EXPLORE_STEPS=5000 N_DEMOS=10 sbatch hpc/02_finetune_demos.sbatch
# The job first builds its training dataset (build_dataset.py) and verifies it; with
# EXPLORE_METHOD set, that dataset is the demos + exploration mix.
# Everything else (base policy, steps, batch size, normalization stats, eval) is identical.
# The variables are passed into the job because Slurm exports your environment by default.
#SBATCH --job-name=cvla-ft-demos
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -euo pipefail
source hpc/config.sh
activate_env
SELF=hpc/02_finetune_demos.sbatch   # Slurm runs a copy of this file, so name it for resubmits
gpu_preflight "$SELF"
# Rendering check (see render_check.py): a node that cannot render would fail the eval at the end.
if ! timeout 600 python hpc/render_check.py --suite "$LIBERO_SUITE" --task-id "${LIBERO_TASK_IDS%%,*}"; then
  echo "render check failed on ${SLURMD_NODENAME:-$(hostname -s)}" >&2
  gpu_resubmit "$SELF"
fi

N_DEMOS="${N_DEMOS:-10}"
SEED="${SEED:-0}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-50}"
EXPLORE_METHOD="${EXPLORE_METHOD:-}"
EXPLORE_STEPS="${EXPLORE_STEPS:-0}"
# Which exploration collection to mix in: seed 0 is the original one (no suffix in any name);
# seeds 1+ are independent re-collections, used to tell the effect of the method from that of
# one particular draw of exploration data. Run names get _e<seed>.
EXPLORE_SEED="${EXPLORE_SEED:-0}"
SUFFIX="${LIBERO_SUITE}_tasks${LIBERO_TASK_IDS//,/-}_n${N_DEMOS}_s${SEED}"
ESUFFIX=""; (( EXPLORE_SEED > 0 )) && ESUFFIX="_e${EXPLORE_SEED}"
# EXPLORE_PCT: the percentage of training frames that are exploration frames (default 50). Other
# values are an ablation of the mixing ratio; their run names get _f<pct>.
EXPLORE_PCT="${EXPLORE_PCT:-50}"
FSUFFIX=""; [[ "$EXPLORE_PCT" != 50 ]] && FSUFFIX="_f${EXPLORE_PCT}"
# STEPS other than 20000 (e.g. the demos-only 10k-step dilution control) add _t<steps> to the name.
TSUFFIX=""; [[ "$STEPS" != 20000 ]] && TSUFFIX="_t${STEPS}"
# TRAIN_MODE=seq is the two-stage condition: PRE_STEPS steps on the exploration data alone, then
# STEPS - PRE_STEPS steps on the demos alone, starting from the stage-1 weights (fresh optimizer and
# LR schedule, as a separate fine-tune would have). Same total steps as every other condition.
TRAIN_MODE="${TRAIN_MODE:-mix}"
# VARIANT (mix only; run names get _v<variant>): noprompt / explprompt / taskprompt relabel the
# exploration frames' instruction ("", "explore the scene", the scene's task instruction);
# ascale scales the exploration actions' six arm dimensions by 0.25 (action-magnitude control).
# EXPLORE_METHOD=otherdemos is the positive control: EXPLORE_STEPS real demos of each of the
# suite's other tasks (OTHER_TASK_IDS) replace the exploration data (selection seed EXPLORE_SEED).
VARIANT="${VARIANT:--}"
VSUFFIX=""; [[ "$VARIANT" != - ]] && VSUFFIX="_v${VARIANT}"
OTHER_TASK_IDS="${OTHER_TASK_IDS:-2,3,4,5,6,7,8,9}"
PRE_STEPS="${PRE_STEPS:-10000}"
if [[ -n "$EXPLORE_METHOD" ]]; then RUN="${TRAIN_MODE}-${EXPLORE_METHOD}-${EXPLORE_STEPS}_${SUFFIX}${ESUFFIX}${FSUFFIX}${TSUFFIX}${VSUFFIX}"; else RUN="demos_${SUFFIX}${TSUFFIX}"; fi
OUT="$RUNS_DIR/$RUN"
# Hugging Face datasets caches an Arrow copy of every dataset it loads (~3.5 GB per run); 464 runs
# left 1.6 TB in ~/.cache/huggingface/datasets and filled the home quota. Keep this run's cache
# in its own folder and delete it at the end.
# Since Dec 13 2026 the home quota is ~500 GB, so per-job scratch (this cache and the built
# training dataset, ~7 GB together) goes to node-local /tmp when it has room.
SCRATCH="$RUNS_DIR/scratch/$RUN"
TMP_FREE_KB=$(df -Pk /tmp 2>/dev/null | awk 'NR==2{print $4}')
if (( ${TMP_FREE_KB:-0} > 40000000 )); then SCRATCH="/tmp/cvla-$USER-${SLURM_JOB_ID:-$$}"; fi
mkdir -p "$SCRATCH"
echo "Scratch: $SCRATCH"
export HF_DATASETS_CACHE="$SCRATCH/hf_datasets"

DATA_ROOT=$(dataset_root)
# smolvla_base with LIBERO's features in its config (see make_base_policy.py).
BASE_DIR="$RUNS_DIR/base_policy/$RUN"
python hpc/make_base_policy.py "$(hf_local_model "$BASE_POLICY")" \
  "$(hf_local_model "$REFERENCE_POLICY")" "$DATA_ROOT" "$BASE_DIR"
echo "Dataset: $DATA_ROOT"
echo "Base policy: $BASE_DIR"

EPISODES=$(python hpc/select_episodes.py --dataset "$DEMO_DATASET" --root "$DATA_ROOT" --suite "$LIBERO_SUITE" \
  --task-ids "$LIBERO_TASK_IDS" --n-demos "$N_DEMOS" --seed "$SEED" --out "$RUNS_DIR/selections/$RUN.json" | tail -n 1)
echo "Training on episodes: $EPISODES"
[[ "$EPISODES" =~ ^\[[0-9,]+\]$ ]] || { echo "ERROR: episode selection did not return a JSON list" >&2; exit 1; }

# Every condition trains on a fresh local dataset written by build_dataset.py (demos only, or
# demos + the first EXPLORE_STEPS of an exploration run), verified frame by frame against the
# raw source rows before training starts.
SELECTION="$RUNS_DIR/selections/$RUN.json"
BUILD_ARGS=()
FRAC=$(awk -v p="$EXPLORE_PCT" 'BEGIN{print p/100}')
if [[ "$EXPLORE_METHOD" == otherdemos ]]; then
  python hpc/select_episodes.py --dataset "$DEMO_DATASET" --root "$DATA_ROOT" --suite "$LIBERO_SUITE" \
    --task-ids "$OTHER_TASK_IDS" --n-demos "$EXPLORE_STEPS" --seed "$((1000 + EXPLORE_SEED))" \
    --out "$RUNS_DIR/selections/$RUN.other.json" | tail -n 1
  BUILD_ARGS=(--other-selection "$RUNS_DIR/selections/$RUN.other.json" --explore-frac "$FRAC")
elif [[ -n "$EXPLORE_METHOD" && "$TRAIN_MODE" == mix ]]; then
  EXPLORE_ROOT="$RUNS_DIR/exploration/${EXPLORE_METHOD}_${LIBERO_SUITE}_tasks${LIBERO_TASK_IDS//,/-}${ESUFFIX}"
  [[ -f "$EXPLORE_ROOT/exploration_log.json" ]] || { echo "ERROR: no exploration data at $EXPLORE_ROOT; run 03_collect.sbatch first" >&2; exit 1; }
  BUILD_ARGS=(--explore-root "$EXPLORE_ROOT" --budget "$EXPLORE_STEPS" --explore-frac "$FRAC")
fi
case "$VARIANT" in
  -) ;;
  noprompt) BUILD_ARGS+=(--explore-task "") ;;
  explprompt) BUILD_ARGS+=(--explore-task "explore the scene") ;;
  taskprompt) BUILD_ARGS+=(--explore-task-from-scene) ;;
  ascale) BUILD_ARGS+=(--explore-action-scale 0.25) ;;
  *) echo "ERROR: unknown VARIANT $VARIANT" >&2; exit 1 ;;
esac
TRAIN_DATA="$SCRATCH/traindata"
if [[ ! -f "$TRAIN_DATA/verified" ]]; then
  python hpc/build_dataset.py --demo-root "$DATA_ROOT" --selection "$SELECTION" "${BUILD_ARGS[@]}" --out "$TRAIN_DATA"
  python hpc/verify_training_data.py --root "$TRAIN_DATA" --selection "$SELECTION" --policy-dir "$BASE_DIR"
  touch "$TRAIN_DATA/verified"
fi
cat "$TRAIN_DATA/mix_info.json"; echo
DATA_ARGS=(--dataset.repo_id="local/$RUN" --dataset.root="$TRAIN_DATA")

# Two-stage condition, stage 1: train on the exploration data alone (same seed), into its own dir.
START_POLICY="$BASE_DIR"
TRAIN_STEPS="$STEPS"
if [[ "$TRAIN_MODE" == seq ]]; then
  [[ -n "$EXPLORE_METHOD" ]] || { echo "ERROR: TRAIN_MODE=seq needs EXPLORE_METHOD" >&2; exit 1; }
  EXPLORE_ROOT="$RUNS_DIR/exploration/${EXPLORE_METHOD}_${LIBERO_SUITE}_tasks${LIBERO_TASK_IDS//,/-}${ESUFFIX}"
  [[ -f "$EXPLORE_ROOT/exploration_log.json" ]] || { echo "ERROR: no exploration data at $EXPLORE_ROOT" >&2; exit 1; }
  PRE_DATA="$SCRATCH/traindata_stage1"
  PRE_OUT="$RUNS_DIR/${RUN}_stage1"
  if [[ ! -f "$PRE_DATA/verified" ]]; then
    python hpc/build_dataset.py --demo-root "$DATA_ROOT" --selection "$SELECTION" --explore-root "$EXPLORE_ROOT" \
      --budget "$EXPLORE_STEPS" --explore-only --out "$PRE_DATA"
    python hpc/verify_training_data.py --root "$PRE_DATA" --selection "$SELECTION" --policy-dir "$BASE_DIR"
    touch "$PRE_DATA/verified"
  fi
  PRE_CKPT="$PRE_OUT/checkpoints/$(printf %06d "$PRE_STEPS")/pretrained_model"
  if [[ ! -d "$PRE_CKPT" ]]; then
    [[ -d "$PRE_OUT" ]] && { mv "$PRE_OUT" "$PRE_OUT.failed-$(date +%Y%m%d-%H%M%S)"; echo "Moved a partial $PRE_OUT aside"; }
    run_gpu "$SELF" lerobot-train --policy.path="$BASE_DIR" --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id="local/${RUN}_stage1" --dataset.root="$PRE_DATA" --batch_size="$BATCH_SIZE" \
      --steps="$PRE_STEPS" --save_freq="$PRE_STEPS" --env_eval_freq=0 --seed="$SEED" \
      --output_dir="$PRE_OUT" --job_name="${RUN}_stage1" ${EXTRA_TRAIN_ARGS:-}
  fi
  START_POLICY="$PRE_CKPT"
  TRAIN_STEPS=$((STEPS - PRE_STEPS))
  echo "Stage 2: $TRAIN_STEPS demo-only steps from $START_POLICY"
fi

# lerobot-train refuses to reuse an existing output dir unless it is resuming, so the
# episode selection above is saved under runs/selections/ instead of inside $OUT.
# Training-time sim eval is off (env_eval_freq=0); we evaluate the final checkpoint below.
if [[ -d "$OUT" && ! -d "$OUT/checkpoints/last" ]]; then
  # A job that died before its first checkpoint: lerobot-train would refuse this dir.
  mv "$OUT" "$OUT.failed-$(date +%Y%m%d-%H%M%S)"; echo "Moved a partial $OUT aside"
fi
if [[ -d "$OUT/checkpoints/$(printf %06d "$TRAIN_STEPS")/pretrained_model" ]]; then
  # Training finished in an earlier job that then died (e.g. in the eval): only evaluate.
  echo "Training already finished in $OUT; evaluating only"
elif [[ -d "$OUT/checkpoints/last" ]]; then
  # A previous job hit the time limit: resume from its last checkpoint with its saved config.
  echo "Resuming $OUT"
  run_gpu "$SELF" lerobot-train --resume=true --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json"
else
run_gpu "$SELF" lerobot-train \
  --policy.path="$START_POLICY" \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  "${DATA_ARGS[@]}" \
  --batch_size="$BATCH_SIZE" \
  --steps="$TRAIN_STEPS" \
  --save_freq="${SAVE_FREQ:-5000}" \
  --env_eval_freq=0 \
  --seed="$SEED" \
  --output_dir="$OUT" \
  --job_name="$RUN" \
  ${EXTRA_TRAIN_ARGS:-}
fi

EVAL_ARGS=(
  --policy.path="$OUT/checkpoints/last/pretrained_model"
  --env.type=libero
  --env.task="$LIBERO_SUITE"
  --env.task_ids="[$LIBERO_TASK_IDS]"
  --eval.n_episodes="$N_EVAL_EPISODES"
  --eval.batch_size=5
  --policy.device=cuda
  --seed="$SEED"
  --output_dir="$OUT/eval"
)
# If a simulator worker process dies, try once more with the simulators in the main process (same
# episodes and seeds). If that fails too, the job is resubmitted to another node, where it only
# evaluates (at most GPU_MAX_RETRIES times).
if ! lerobot-eval "${EVAL_ARGS[@]}"; then
  echo "lerobot-eval failed; retrying with --eval.use_async_envs=false"
  rm -rf "$OUT/eval"
  lerobot-eval "${EVAL_ARGS[@]}" --eval.use_async_envs=false || { gpu_report; gpu_resubmit "$SELF"; }
fi

# The closed-loop score (n_action_steps 10) is the main metric; score it here so that new runs do
# not wait for a separate re-eval job.
NAS_OUT="$OUT/eval_nas10"
if [[ ! -f "$NAS_OUT/eval_info.json" && "${EVAL_NAS10:-1}" == 1 ]]; then
  NAS_ARGS=("${EVAL_ARGS[@]/--output_dir=*/--output_dir=$NAS_OUT}" --policy.n_action_steps=10)
  lerobot-eval "${NAS_ARGS[@]}" || { rm -rf "$NAS_OUT"; lerobot-eval "${NAS_ARGS[@]}" --eval.use_async_envs=false || rm -rf "$NAS_OUT"; }
  rm -rf "$NAS_OUT/videos"
fi

# /home is nearly full: keep only the final weights (and the 10k-step weights, for an
# overfitting check), and drop optimizer states and the training dataset.
KEEP_10K="${KEEP_10K:-1}" bash hpc/cleanup_run.sh "$OUT"
[[ "$TRAIN_MODE" == seq ]] && bash hpc/cleanup_run.sh "$PRE_OUT"
rm -rf "$SCRATCH"
echo "Done: $OUT"
