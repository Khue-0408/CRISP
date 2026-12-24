#!/usr/bin/env bash
#SBATCH --job-name=crisp-posthoc
#SBATCH --array=0-4
#SBATCH --output=logs/slurm/%x-%A_%a.out
# Post-hoc calibration of FROZEN checkpoints (C03 global TS, C04 the CRISP
# projector head trained post hoc). Fitted on source validation only; applied to every test set.
# Required: CONFIG_NAME (the config of the frozen run, e.g. v2_E00_pranet),
#           METHOD (ts | posthoc_projector), TAG (C03 | C04).
# Slurm runs a spooled copy of this script, so $0 is not in the repository:
# jobs must be submitted from the repository root (submit_matrix.py does this).
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/experiments/slurm/_env.sh"
mkdir -p logs/slurm
: "${CONFIG_NAME:?CONFIG_NAME is required}"; : "${METHOD:?METHOD is required}"; : "${TAG:?TAG is required}"
read -r -a SEED_LIST <<< "${SEEDS:-2026 2027 2028 2029 2030}"
SEED="${SEED_LIST[$SLURM_ARRAY_TASK_ID]}"
RUN_DIR="$CRISP_OUTPUT_ROOT/checkpoints/${CONFIG_NAME}/seed_${SEED}"
OUT="$CRISP_OUTPUT_ROOT/metrics/v2_${TAG}_${CONFIG_NAME#v2_E00_}/seed_${SEED}"   # same root as evaluate.py
[[ -f "$RUN_DIR/run_complete.json" && -f "$RUN_DIR/best.pt" ]] || { echo "Run not complete: $RUN_DIR"; exit 3; }
[[ -e "$OUT/posthoc_summary.json" ]] && { echo "Exists: $OUT"; exit 0; }
python -m crisp.scripts.posthoc_calibrate --config-path ../../../configs --config-name "experiment/v2/${CONFIG_NAME}" \
  seed="$SEED" ++checkpoint="$RUN_DIR/best.pt" ++posthoc_output_dir="$OUT" hydra.run.dir="$CRISP_OUTPUT_ROOT/hydra/${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}" \
  "++posthoc_methods=[${METHOD}]" ++posthoc_eval_targets=true
