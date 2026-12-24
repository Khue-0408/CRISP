#!/usr/bin/env bash
#SBATCH --job-name=crisp-smoke
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
# Submit with: sbatch --account=$SLURM_ACCOUNT --partition=$SLURM_PARTITION --gres=$SLURM_GRES experiments/slurm/smoke_gpu.sbatch
# Slurm runs a spooled copy of this script, so $0 is not in the repository:
# jobs must be submitted from the repository root (submit_matrix.py does this).
source "${SLURM_SUBMIT_DIR:?submit from the repository root}/experiments/slurm/_env.sh"
mkdir -p logs/slurm
python -m pytest -q tests/test_v2_foundation.py tests/test_solver.py tests/test_matched_beta0.py
python tools/v2/profile_complexity.py --out "$CRISP_OUTPUT_ROOT/complexity/complexity_$(git rev-parse --short HEAD).json"
