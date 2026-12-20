#!/usr/bin/env bash
# Pre-registered final evaluation of one model (docs/experiments/cup_stacking_experiment_log.md,
# section 9b): horizon 50, last checkpoint, seed 7 and seed 42 with 50 episodes each, then the
# held-out seed 2026 with 100 episodes. Each final model is evaluated on seed 2026 once only;
# do not rerun it to pick a model or a setting.
#
# Usage (repository root, inside tmux; one model at a time, since runs share the GPU):
#   scripts/flywheel/eval_final.sh <label> <checkpoint_dir>
# Example (a model not yet evaluated; the label must be new):
#   scripts/flywheel/eval_final.sh mymodel_h50 outputs/train/<run>/checkpoints/last/pretrained_model
# Results: one row per seed in outputs/eval_runs.tsv (see scripts/flywheel/eval_model.sh).
# Compare two models with scripts/analysis/paired_mcnemar.py.
# DRY_RUN=1 runs only the checks above and starts nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 2 ] || { echo "usage: $0 <label> <checkpoint_dir>" >&2; exit 2; }
LABEL=$1; CKPT=$2
[ -f "$CKPT/config.json" ] && [ -f "$CKPT/model.safetensors" ] || { echo "$CKPT: not a checkpoint folder" >&2; exit 2; }
CK=$(realpath "$CKPT")
USED=""
if [ -f outputs/eval_runs.tsv ]; then
  while IFS=$'\t' read -r l seed _ _ c _; do
    [ "$seed" = 2026 ] || continue
    # same label, same folder, or the same weights in another folder (e.g. an h50 or TE copy)
    if [ "$l" = "$LABEL" ] || [ "$(realpath -m "$c")" = "$CK" ] || cmp -s "$c/model.safetensors" "$CKPT/model.safetensors"; then
      USED="$l"
    fi
  done < outputs/eval_runs.tsv
fi
# A run that crashed or was stopped writes no registry row, but its rollout log header (written at
# the start) already names the seed and the checkpoint: those count as used too.
for log in outputs/rollout/*.jsonl; do
  [ -f "$log" ] || continue
  read -r seed c < <(head -n1 "$log" | python3 -c 'import json,sys
try: h=json.loads(sys.stdin.read() or "{}")
except ValueError: h={}
print(h.get("seed",""), h.get("checkpoint",""))')
  [ "$seed" = 2026 ] || continue
  if [ "$(realpath -m "$c")" = "$CK" ] || cmp -s "$c/model.safetensors" "$CKPT/model.safetensors"; then USED="$log"; fi
done
if [ -n "$USED" ]; then
  echo "seed 2026 was already used for this label or checkpoint ($USED);" \
       "seed 2026 is used once per model" >&2
  exit 2
fi
# One final evaluation at a time: a second launch would pass the checks above before the first
# reached seed 2026.
exec 9>outputs/.eval_final.lock
flock -n 9 || { echo "another eval_final.sh is running (outputs/.eval_final.lock)" >&2; exit 2; }
if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: checks passed, would evaluate $LABEL on seeds 7 42 (50) and 2026 (100)"; exit 0; fi
scripts/flywheel/eval_model.sh "$LABEL" "$CKPT" "7 42" 50 50
scripts/flywheel/eval_model.sh "$LABEL" "$CKPT" 2026 100 50
