#!/usr/bin/env bash
#SBATCH --job-name=crisp-eval
#SBATCH --array=0-4
#SBATCH --output=logs/slurm/%x-%A_%a.out
# Evaluation-only job (projector-on AND projector-off for the same checkpoint).
# Slurm runs a spooled copy of this script, so $0 is not in the repository:
# jobs must be submitted from the repository root (submit_matrix.py does this).
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/experiments/slurm/_env.sh"
mkdir -p logs/slurm
: "${CONFIG_NAME:?CONFIG_NAME is required}"
read -r -a SEED_LIST <<< "${SEEDS:-2026 2027 2028 2029 2030}"
SEED="${SEED_LIST[$SLURM_ARRAY_TASK_ID]}"
RUN_DIR="$CRISP_OUTPUT_ROOT/checkpoints/${CONFIG_NAME}/seed_${SEED}"
[[ -f "$RUN_DIR/run_complete.json" ]] || { echo "Run not complete: $RUN_DIR"; exit 3; }
EVAL_DIR="$CRISP_OUTPUT_ROOT/metrics/${CONFIG_NAME}/seed_${SEED}"
# summary.json is written last. The pilot seeds are evaluated in tier 0 and
# requested again in tier 1; evaluation artifacts are write-once.
[[ -f "$EVAL_DIR/summary.json" ]] && { echo "Evaluated already: $EVAL_DIR"; exit 0; }
if [[ -d "$EVAL_DIR" ]]; then   # interrupted evaluation: keep it, outside the metrics root
  mkdir -p "$CRISP_OUTPUT_ROOT/metrics_interrupted/${CONFIG_NAME}"
  mv "$EVAL_DIR" "$CRISP_OUTPUT_ROOT/metrics_interrupted/${CONFIG_NAME}/seed_${SEED}.$(date +%s)"
fi
python -m crisp.scripts.evaluate --config-path ../../../configs --config-name "experiment/v2/${CONFIG_NAME}" \
  seed="$SEED" ++checkpoint="$RUN_DIR/best.pt" hydra.run.dir="$CRISP_OUTPUT_ROOT/hydra/${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}" \
  eval_output_dir="$EVAL_DIR"
