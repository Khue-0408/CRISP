#!/usr/bin/env bash
# Monitoring session on the login node; survives a lost SSH connection.
#   bash experiments/tmux_monitor.sh      create or re-attach
#   Ctrl-b d  detach    Ctrl-b <arrow>  change pane    Ctrl-b z  zoom a pane
#   Ctrl-b [  scroll (q to leave)       tmux kill-session -t crisp-mon   stop it
# Panes: run status | live log of the newest training job | free shell
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="crisp-mon"
command -v tmux > /dev/null || { echo "tmux not found; see experiments/README.md, section 1."; exit 2; }
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  INIT="cd '$REPO' && set -a && source experiments/slurm/cluster.env && set +a && source \"\${CRISP_VENV:-/nonexistent}/bin/activate\" 2>/dev/null; clear"
  tmux new-session -d -s "$SESSION" -n crisp -x 200 -y 50
  tmux set-option -t "$SESSION" history-limit 50000
  tmux send-keys -t "$SESSION" "$INIT; python3 tools/v2/monitor.py --active --watch 60" C-m
  tmux split-window -v -t "$SESSION" -l 45%
  tmux send-keys -t "$SESSION" "$INIT; mkdir -p logs/slurm; while true; do f=\$(ls -t logs/slurm/train-*.out 2>/dev/null | head -1); if [ -n \"\$f\" ]; then echo \"== \$f\"; timeout 300 tail -n 20 -F \"\$f\"; else echo 'no training log yet'; sleep 30; fi; done" C-m
  tmux split-window -h -t "$SESSION" -l 40%
  tmux send-keys -t "$SESSION" "$INIT" C-m
fi
if [[ -n "${TMUX:-}" ]]; then tmux switch-client -t "$SESSION"; else tmux attach -t "$SESSION"; fi
