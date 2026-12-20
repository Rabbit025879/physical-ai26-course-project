#!/usr/bin/env bash
# Start the r1 ACT baseline in tmux session "act-r1". Attach: tmux attach -t act-r1 (detach: Ctrl-b d)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BATCH=${BATCH:-32}
tmux has-session -t act-r1 2>/dev/null && { echo "tmux session act-r1 already exists"; exit 1; }
tmux new-session -d -s act-r1 -c "$PWD" \
  "BATCH=$BATCH scripts/act/train_act.sh physical-ai-g3/cup-stacking-r1 act_r1_b${BATCH} 100000 $BATCH 20000; echo DONE; exec bash"
echo "started; tail -f outputs/logs/act_r1_b${BATCH}_*.log"
