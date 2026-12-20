---
tags: [LeRobot, act, cup-stacking]
---
# act-cup-stacking-r1-improve3-dart (D1)

ACT policy for the course cup-stacking task (Franka, Isaac Lab), team g3, trained on demonstrations
recorded with DART noise injection (Laskey et al. 2017). This upload is the **h50 variant**: the
weights are the last checkpoint (100k steps) unchanged; only the config was changed to execute 50 of
the 100 predicted actions per inference (`n_action_steps: 50`, made with
`scripts/flywheel/make_horizon_variant.py`). The trained config had `n_action_steps: 100`.

- Data: `physical-ai-g3/cup-stacking-r1-improve3-dart` (226 episodes); training uses 203 of them, chosen by a
  coverage-only rule before any evaluation (`results/r1-improve3-dart/train_episodes.txt`).
  Recording: same task, state machine and cup/light ranges as r1-improve3; during approach and descent
  (phases 0 and 1) the executed joint targets get AR(1) noise (sigma 0.03 rad, correlation 0.9), switched
  off for the last 100 steps before grasping; the clean expert action is recorded.
- Model and training: identical to `physical-ai-g3/act-cup-stacking-r1-improve3` (ACT, resnet18, chunk 100,
  100k steps, batch 32, lr 1e-5, seed 1000).
- Rollout (uses the stored n_action_steps 50; checked with the unmodified course script):
  `python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=<this folder>`

Eval (`eval/cup_stacking_eval.py`, 50 actions per inference; success / episodes):

| model | seed 7 | seed 42 | seed 2026 (held out, run once) |
|---|---|---|---|
| this model (D1) | 46/50 | 48/50 | 96/100 |
| r1-improve3, training seed 1000 | 41/50 | 42/50 | 81/100 |
| r1-improve3, training seed 2000 | 43/50 | 44/50 | 88/100 |

Pre-registered test (seed 7 + seed 2026, 150 paired episodes, exact McNemar): vs r1-improve3 seed 1000,
28 episodes only D1 succeeded and 8 only r1-improve3, p = 0.0012. Against the seed-2000 retrain on the
same episodes: 19 vs 8, p = 0.052. "Never lifted" failures over 200 episodes: 3 (D1) vs 25 and 20.
D1 differs from r1-improve3 in more than the noise (a new recording and episode selection), so the gain
belongs to the D1 dataset; the drop in "never lifted" failures is what DART is meant to produce.
