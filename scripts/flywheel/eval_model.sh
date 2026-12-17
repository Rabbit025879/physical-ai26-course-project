#!/usr/bin/env bash
# Evaluate one checkpoint on the public eval for one or more seeds, saving frames and
# failure types (scripts/rollout_save_frames.py), and append each run to
# outputs/eval_runs.tsv (label, seed, horizon, rollout log, frames dir) for
# scripts/analysis/eval_summary.py.
#
# Usage (repository root, inside tmux):
#   scripts/flywheel/eval_model.sh <label> <checkpoint_dir> "<seeds>" [episodes=50] [action_horizon=checkpoint default]
# Examples:
#   scripts/flywheel/eval_model.sh improve2 outputs/train/act_r1-improve2_b32/checkpoints/last/pretrained_model "42 7"
#   scripts/flywheel/eval_model.sh improve2_h20 outputs/train/act_r1-improve2_b32/checkpoints/last/pretrained_model "7" 50 20
# Seed 42 = the public eval seed. Choose models and settings on seed 7 only (held out).
set -euo pipefail
cd "$(dirname "$0")/../.."
LABEL=$1; CKPT=$2; SEEDS=$3; EPISODES=${4:-50}; HORIZON=${5:-}
export TMPDIR=$HOME/tmp
mkdir -p outputs/logs "$TMPDIR"
[ -f outputs/eval_runs.tsv ] || printf "label\tseed\thorizon\tepisodes\tcheckpoint\trollout_log\tframes_dir\n" > outputs/eval_runs.tsv
for SEED in $SEEDS; do
  TS=$(date +%Y%m%d_%H%M%S)
  RUN=${LABEL}_s${SEED}
  FRAMES=outputs/rollout_frames/${RUN}_$TS
  LOG=outputs/logs/eval_${RUN}_$TS.log
  ( source scripts/sim_env.sh
    python -u scripts/rollout_save_frames.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
      --policy_checkpoint_path="$CKPT" --device=cuda --enable_cameras --headless \
      --eval_rounds="$EPISODES" --num_envs=5 --seed="$SEED" ${HORIZON:+--policy_action_horizon=$HORIZON} \
      --save_frames_dir "$FRAMES" ) 2>&1 | tee "$LOG"
  ROLLOUT=$(grep -a -o "per-episode log: [^ ]*" "$LOG" | head -1 | cut -d' ' -f3)
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$LABEL" "$SEED" "${HORIZON:-default}" "$EPISODES" "$CKPT" "$ROLLOUT" "$FRAMES" >> outputs/eval_runs.tsv
  echo "[eval_model] $RUN -> $ROLLOUT, frames $FRAMES"
done
