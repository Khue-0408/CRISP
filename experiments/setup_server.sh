#!/usr/bin/env bash
# One-shot preparation of a cluster account for CRISP v2, run ONCE on a login
# node that has internet access (compute nodes never download anything).
#
#   cp experiments/slurm/cluster.env.example experiments/slurm/cluster.env   # fill it in
#   bash experiments/setup_server.sh
#
# Steps (each is idempotent; rerunning skips what is already done and verified):
#   1. Python environment (conda env from environment.yml, or the venv in cluster.env) + gdown
#   2. Weights and datasets  -> tools/assets/fetch_assets.py  (lock + assets.env)
#   3. Dataset layout and split manifests -> tools/data/prepare_polyp_data.py
#   4. CPU test suite
#   5. Prints the two commands that remain: the GPU smoke test and the pilot gate.
# Nothing about the cluster (partition, account, GPU type) is assumed here.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
ENV_FILE="experiments/slurm/cluster.env"
[[ -f "$ENV_FILE" ]] || { echo "Create $ENV_FILE from cluster.env.example first."; exit 2; }
set -a; source "$ENV_FILE"; set +a
: "${CRISP_ASSET_ROOT:?}" "${CRISP_DATA_ROOT:?}" "${CRISP_OUTPUT_ROOT:?}"
mkdir -p "$CRISP_ASSET_ROOT" "$CRISP_DATA_ROOT" "$CRISP_OUTPUT_ROOT" logs/slurm

echo "== 1/5 environment"
PY="${CRISP_PYTHON:-python3}"
"$PY" -c 'import sys; v=sys.version_info[:2]; sys.exit(0 if (3,10) <= v <= (3,13) else f"Python {v[0]}.{v[1]} found; 3.10-3.13 needed (set CRISP_PYTHON=/path/to/python)")'
if [[ -n "${CRISP_CONDA_ENV:-}" ]]; then
  eval "$(conda shell.bash hook)"
  conda env list | awk '{print $1}' | grep -qx "$CRISP_CONDA_ENV" || conda env create -n "$CRISP_CONDA_ENV" -f environment.yml
  conda activate "$CRISP_CONDA_ENV"
elif [[ -n "${CRISP_VENV:-}" ]]; then
  [[ -d "$CRISP_VENV" ]] || "$PY" -m venv "$CRISP_VENV"
  source "$CRISP_VENV/bin/activate"
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
fi
pip install -q -e . gdown
python - << 'PY'
import sys, torch
print("torch", torch.__version__, "cuda build", torch.version.cuda)
if torch.version.cuda is None:   # conda resolves to a CPU build on GPU-less login nodes
    sys.exit("CPU-only PyTorch installed; use the pinned versions of requirements.txt.")
archs = torch._C._cuda_getArchFlags().split()   # readable on a login node without a GPU
print("compiled for", *archs)
if "sm_60" not in archs:
    sys.exit("This PyTorch build cannot run on a P100 (no sm_60 kernels); use requirements.txt.")
import cv2, easydict, timm, tqdm  # noqa: F401  needed by the vendored teachers
PY

echo "== 2/5 weights and datasets"
python tools/assets/fetch_assets.py --group backbones datasets || {
  echo "Fetch the failed files by hand into the 'dest' of tools/assets/registry.yaml and rerun;"
  echo "digests are then checked or recorded."
  exit 1; }
# Public teachers serve one reference arm (E10); a dead link does not block the matrix.
python tools/assets/fetch_assets.py --group teachers || \
  echo "NOTE: public teacher checkpoints missing. Everything except E10 can run; fetch them later."

echo "== 3/5 layout and split manifests"
python tools/data/prepare_polyp_data.py --data-root "$CRISP_DATA_ROOT"
git status --short experiments/splits/ || true
echo "   -> commit experiments/splits/current_crisp/ (IDs only, no images) before the first run."

echo "== 4/5 CPU tests"
python -m pytest -q

echo "== 5/5 next"
cat << EOF
Assets lock : $CRISP_ASSET_ROOT/assets.lock.json  (commit a copy as experiments/assets.lock.json)
GPU smoke   : sbatch ${SLURM_ACCOUNT:+--account=$SLURM_ACCOUNT} --partition=\$SLURM_PARTITION --gres=\$SLURM_GRES experiments/slurm/smoke_train.sbatch
              -> must end with 'SMOKE OK'
Tier 0      : python experiments/slurm/submit_matrix.py --tier 0          # dry run
              python experiments/slurm/submit_matrix.py --tier 0 --submit # teachers, then pilot
Monitor     : bash experiments/tmux_monitor.sh
EOF
