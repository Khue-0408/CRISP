#!/usr/bin/env bash
#SBATCH --job-name=crisp-smoke-train
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
# Real end-to-end GPU smoke test, run once before the pilot (minutes, not hours):
#  1. memory probe: real steps of T01, T02 and the heaviest arms on THIS GPU;
#  2. 3 epochs of teacher-free CRISP (E07) on PraNet with AMP -- 1 warm-up, 2 with
#     every CRISP term -- evaluation on the five test sets, tools/v2/check_smoke.py.
#     E07 because the default teachers are T01/T02, which do not exist yet; the
#     teacher forward pass under AMP is covered by step 1.
# The output goes to $CRISP_OUTPUT_ROOT/smoke/ and is never a result.
#   sbatch --account=$SLURM_ACCOUNT --partition=$SLURM_PARTITION --gres=$SLURM_GRES \
#          experiments/slurm/smoke_train.sbatch
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/experiments/slurm/_env.sh"
mkdir -p logs/slurm
CONFIG_NAME="${CONFIG_NAME:-v2_E07_pranet}"
STAMP="$(date +%Y%m%d-%H%M%S)-$(git rev-parse --short HEAD)"
RUN_DIR="$CRISP_OUTPUT_ROOT/smoke/$STAMP/checkpoints/$CONFIG_NAME/seed_2026"
EVAL_DIR="$CRISP_OUTPUT_ROOT/smoke/$STAMP/metrics/$CONFIG_NAME/seed_2026"   # evaluate.py requires <experiment>/seed_<s>
python tools/v2/memory_probe.py --out "$CRISP_OUTPUT_ROOT/smoke/$STAMP/memory_probe.json"
python -m crisp.scripts.train --config-path ../../../configs --config-name "experiment/v2/${CONFIG_NAME}" \
  seed=2026 output_dir="$RUN_DIR" hydra.run.dir="$CRISP_OUTPUT_ROOT/smoke/$STAMP/hydra_train" \
  training.total_epochs=3 training.phases.baseline_warmup=1 training.phases.phase2_ramp_epochs=1 \
  training.phases.crisp_full=1 training.phases.finetune=1 training.selection_min_epoch=2
python -m crisp.scripts.evaluate --config-path ../../../configs --config-name "experiment/v2/${CONFIG_NAME}" \
  seed=2026 ++checkpoint="$RUN_DIR/best.pt" eval_output_dir="$EVAL_DIR" hydra.run.dir="$CRISP_OUTPUT_ROOT/smoke/$STAMP/hydra_eval"
python tools/v2/check_smoke.py --run-dir "$RUN_DIR" --eval-dir "$EVAL_DIR"
python tools/v2/profile_complexity.py --out "$CRISP_OUTPUT_ROOT/smoke/$STAMP/complexity.json"
python tools/v2/benchmark_cost.py --out "$CRISP_OUTPUT_ROOT/smoke/$STAMP/cost.json" || \
  echo "benchmark_cost failed (not blocking the smoke verdict)"
