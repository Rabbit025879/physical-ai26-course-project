#!/usr/bin/env bash
# One data round of the flywheel, g3 cup-stacking task:
#   record -> fill spec coverage gaps -> QC -> store verify -> dataset card (provenance)
#
# Usage (repository root; run inside tmux, it takes hours):
#   scripts/flywheel/record_dataset.sh <dataset_name> <attempts> <seed> [rollout_log] [-- extra generate.py args]
# Examples:
#   scripts/flywheel/record_dataset.sh cup-stacking-r1-improve4 400 7 outputs/rollout/20261217-143712.jsonl
#   scripts/flywheel/record_dataset.sh cup-stacking-dart1 400 7 "" -- --dart_noise_std 0.01 --dart_phases 0,3,4
# rollout_log (optional): failed eval episodes make their cells go first when filling gaps.
# Extra generate.py args are used for the main recording AND the gap filling, so the
# whole dataset is recorded the same way. Logs: outputs/logs/<stage>_<dataset_name>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME=$1; ATTEMPTS=$2; SEED=$3; ROLLOUT_LOG=${4:-}
shift $(( $# < 4 ? $# : 4 ))
[ "${1:-}" = "--" ] && shift
EXTRA="$*"
TASK=HCIS-CupStacking-SingleArm-g3-v0
DS=physical-ai-g3/$NAME
TS=$(date +%Y%m%d_%H%M%S)
COMMIT=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- packages scripts || echo "+uncommitted")
export TMPDIR=$HOME/tmp
mkdir -p outputs/logs outputs/qc "$TMPDIR"
[ -e "datasets/$DS" ] && { echo "datasets/$DS already exists; pick a new name"; exit 1; }
echo "[record_dataset] $DS: $ATTEMPTS attempts, seed $SEED, task $TASK, code $COMMIT, extra: ${EXTRA:-none}"

# 1. main recording (sim environment, in a subshell so the venv does not leak)
( source scripts/sim_env.sh
  python -u scripts/datagen/generate.py --task $TASK --num_demos "$ATTEMPTS" --num_envs 8 --seed "$SEED" \
    --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id "$DS" $EXTRA ) 2>&1 | tee "outputs/logs/datagen_${NAME}_$TS.log"

# 2. fill spec coverage gaps (same generate.py args)
.venv/bin/python scripts/datagen/fill_coverage_gaps.py --dataset "datasets/$DS" --spec my_specs/object_pose.ttl \
  ${ROLLOUT_LOG:+--rollout-log "$ROLLOUT_LOG"} --success-rate 0.3 --generate-args "$EXTRA" \
  2>&1 | tee "outputs/logs/fill_gaps_${NAME}_$TS.log"

# 3. QC, 4. verify against both specs
.venv/bin/python scripts/qc_dataset.py "datasets/$DS" --json "outputs/qc/$NAME.json" 2>&1 | tee "outputs/logs/qc_${NAME}_$TS.log"
rm -rf "stores/$NAME"
.venv/bin/python scripts/store.py ingest --dataset "datasets/$DS"
.venv/bin/python scripts/store.py verify --store "stores/$NAME" --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
  --format text 2>&1 | tee "outputs/logs/verify_${NAME}_$TS.log"

# 5. provenance + dataset card (meta/g3_provenance.json, README.md)
.venv/bin/python scripts/datagen/dataset_card.py "datasets/$DS" --git-commit "$COMMIT" --task-id $TASK \
  --state-machine "tuned (cup_stacking_tuned.py)" --seed "$SEED (main); gap filling uses time-based seeds" \
  --command "scripts/flywheel/record_dataset.sh $NAME $ATTEMPTS $SEED ${ROLLOUT_LOG:-} ${EXTRA:+-- $EXTRA}" \
  --qc-json "outputs/qc/$NAME.json" --spec my_specs/object_pose.ttl
echo "[record_dataset] DONE $DS"
