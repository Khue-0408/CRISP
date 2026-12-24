#!/usr/bin/env bash
# Shared environment for every CRISP Slurm job. Sourced, never executed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$HERE/cluster.env" ]] || { echo "Missing $HERE/cluster.env (copy cluster.env.example)"; exit 2; }
# shellcheck disable=SC1091
set -a  # export every cluster.env variable: Hydra reads them with oc.env
source "$HERE/cluster.env"
set +a
cd "$CRISP_REPO"
if [[ -n "${CRISP_CONDA_ENV}" ]]; then eval "$(conda shell.bash hook)"; conda activate "$CRISP_CONDA_ENV"; fi
if [[ -n "${CRISP_VENV}" ]]; then source "$CRISP_VENV/bin/activate"; fi
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Weights and data located by tools/assets/fetch_assets.py (run once on a login node).
: "${CRISP_ASSET_ROOT:?set CRISP_ASSET_ROOT in cluster.env}"
[[ -f "$CRISP_ASSET_ROOT/assets.env" ]] || { echo "Missing $CRISP_ASSET_ROOT/assets.env: run tools/assets/fetch_assets.py"; exit 2; }
# shellcheck disable=SC1091
source "$CRISP_ASSET_ROOT/assets.env"
export CRISP_SPLIT_DIR="${CRISP_SPLIT_DIR:-$CRISP_REPO/experiments/splits/current_crisp}"
[[ -f "$CRISP_SPLIT_DIR/SPLITS.json" ]] || { echo "Missing split manifests in $CRISP_SPLIT_DIR: run tools/data/prepare_polyp_data.py"; exit 2; }
export TORCH_HOME="${TORCH_HOME:-$CRISP_ASSET_ROOT/torch_home}"
# Compute nodes must not download anything: verify the lock instead.
python tools/assets/fetch_assets.py --verify > /dev/null
python - << 'PY'
import torch, sys
assert torch.cuda.is_available(), "CUDA not available on this node: refusing to train on CPU."
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0))
# A wheel without kernels for this GPU imports fine and fails later: run one.
try:
    torch.nn.functional.conv2d(torch.randn(1, 3, 32, 32, device="cuda"), torch.randn(4, 3, 3, 3, device="cuda")).sum().item()
except RuntimeError as exc:
    sys.exit(f"PyTorch {torch.__version__} cannot run on {torch.cuda.get_device_name(0)}: {exc}\n"
             "P100 (sm_60) needs the cu126 wheels: pip install torch==2.7.1 torchvision==0.22.1")
PY
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
