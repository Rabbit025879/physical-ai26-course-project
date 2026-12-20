#!/usr/bin/env bash
# Perturbation test and stress tests of docs/experiments/cup_stacking_experiment_log.md section 9d
# (pre-registered before any formal run). D1 (submitted) and r1-improve3 (training seed 1000), h50,
# last checkpoints. Seeds 3001 and 3002 were never used before. Results are for the report and for
# deciding whether to record wider data; they are not used to choose the submitted model.
# Usage (repository root, inside tmux): scripts/flywheel/run_stress_tests.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D1=outputs/train/act_r1-improve3-dart_b32/checkpoints/last/pretrained_model
I3=outputs/train/act_r1-improve3_b32/checkpoints/last/pretrained_model
E=scripts/flywheel/eval_model.sh
# A. perturbation: course eval, AR(1) noise std 0.05 rad on the arm targets for the first 240 steps
export ROLLOUT_EXTRA="--perturb_std 0.05 --perturb_steps 240"
$E d1_h50_perturb005 $D1 3002 100 50
$E improve3_h50_perturb005 $I3 3002 100 50
unset ROLLOUT_EXTRA
# B. stress: wider cup ranges, then wider lighting
EVAL_TASK=stress_eval/cup_stacking_eval_wide_pose.py $E d1_h50_widepose $D1 3001 50 50
EVAL_TASK=stress_eval/cup_stacking_eval_wide_pose.py $E improve3_h50_widepose $I3 3001 50 50
EVAL_TASK=stress_eval/cup_stacking_eval_wide_light.py $E d1_h50_widelight $D1 3001 50 50
EVAL_TASK=stress_eval/cup_stacking_eval_wide_light.py $E improve3_h50_widelight $I3 3001 50 50
