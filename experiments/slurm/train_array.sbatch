#!/usr/bin/env bash
#SBATCH --job-name=crisp-train
#SBATCH --array=0-4
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
# One array task per seed. Required: CONFIG_NAME (e.g. v2_E06_pranet).
# Optional: SEEDS="2026 2027 2028" (pilot) -- defaults to the five locked seeds.
# Resource flags (account, partition, gres, time, cpus, mem) are passed by
# submit_matrix.py from cluster.env; nothing is hard-coded here.
# Slurm runs a spooled copy of this script, so $0 is not in the repository:
# jobs must be submitted from the repository root (submit_matrix.py does this).
#
# Interruption: last.pt (full state) is written after every epoch. Three minutes
# before the time limit the job requeues itself and continues from last.pt; the
# same happens after a preemption. Data order, augmentation and dropout depend only
# on (seed, epoch), so the continuation is the run that would have happened.
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/experiments/slurm/_env.sh"
mkdir -p logs/slurm
: "${CONFIG_NAME:?CONFIG_NAME is required}"
read -r -a SEED_LIST <<< "${SEEDS:-2026 2027 2028 2029 2030}"
SEED="${SEED_LIST[$SLURM_ARRAY_TASK_ID]}"
RUN_DIR="$CRISP_OUTPUT_ROOT/checkpoints/${CONFIG_NAME}/seed_${SEED}"
STATE="$(python tools/v2/run_state.py --run-dir "$RUN_DIR" --config "$CONFIG_NAME" --seed "$SEED")" || {
  echo "Run state: ${STATE:-error}. $RUN_DIR holds a run of another configuration; not touching it."; exit 4; }
echo "Run state: $STATE ($RUN_DIR)"
case "$STATE" in
  complete) echo "Finished run; skipping."; exit 0 ;;
  restart)  mkdir -p "$CRISP_OUTPUT_ROOT/interrupted/$CONFIG_NAME"
            mv "$RUN_DIR" "$CRISP_OUTPUT_ROOT/interrupted/$CONFIG_NAME/seed_${SEED}.$(date +%s)" ;;
esac
mkdir -p "$CRISP_OUTPUT_ROOT/gpu"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw \
  --format=csv,noheader,nounits -l 60 >> "$CRISP_OUTPUT_ROOT/gpu/${CONFIG_NAME}_seed_${SEED}.csv" 2>/dev/null &
GPU_LOG_PID=$!
trap 'kill "$GPU_LOG_PID" 2>/dev/null || true' EXIT

python -m crisp.scripts.train --config-path ../../../configs --config-name "experiment/v2/${CONFIG_NAME}" \
  seed="$SEED" output_dir="$RUN_DIR" ++resume=auto hydra.run.dir="$CRISP_OUTPUT_ROOT/hydra/${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}" &
TRAIN_PID=$!
requeue() {
  echo "Time limit close: stopping after the last completed epoch and requeueing."
  kill -TERM "$TRAIN_PID" 2>/dev/null || true
  wait "$TRAIN_PID" 2>/dev/null || true
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  sleep 60   # Slurm terminates this shell; do not let the job end as "completed"
  exit 1
}
trap requeue USR1
RC=0; wait "$TRAIN_PID" || RC=$?
exit "$RC"
