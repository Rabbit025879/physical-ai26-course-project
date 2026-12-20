#!/usr/bin/env bash
# ACT training wrapper. Logs to outputs/train/<NAME>/../<NAME>.log
# Usage: scripts/act/train_act.sh <dataset_repo_id> <job_name> <steps> <batch> [save_freq] [extra lerobot-train args...]
#   e.g. scripts/act/train_act.sh physical-ai-g3/cup-stacking-smoke act_smoke 2000 8 1000
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# A conda env (even base) leaks PATH/PYTHONPATH/LD_LIBRARY_PATH into the uv env; refuse to run inside one.
if [ -n "${CONDA_PREFIX:-}" ] || [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
  echo "Conda environment is active (${CONDA_DEFAULT_ENV:-${CONDA_PREFIX:-base}}). Run 'conda deactivate' (repeat until no (env) prefix), then re-run."
  echo "To stop base auto-activating: conda config --set auto_activate_base false"
  exit 1
fi
DS=$1; NAME=$2; STEPS=$3; BATCH=$4; SAVE=${5:-20000}; shift $(( $# >= 5 ? 5 : $# ))
[ -n "${VIRTUAL_ENV:-}" ] || source .venv/bin/activate

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used}" -gt 2000 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "GPU already has ${used} MiB in use:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "Not starting. Re-run with FORCE=1 if this is fine."; exit 1
fi

[ -d "datasets/$DS" ] || hf download "$DS" --repo-type dataset --local-dir "datasets/$DS"
mkdir -p outputs/logs
LOG=outputs/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
lerobot-train \
  --dataset.repo_id="$DS" \
  --dataset.root="datasets/$DS" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.chunk_size=100 \
  --policy.n_action_steps=100 \
  --policy.push_to_hub=false \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --save_freq="$SAVE" \
  --log_freq=100 \
  --num_workers="${NUM_WORKERS:-8}" \
  --wandb.enable="${WANDB:-false}" \
  --output_dir="outputs/train/$NAME" \
  --job_name="$NAME" \
  "$@" 2>&1 | tee "$LOG"
