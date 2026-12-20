---
tags: [LeRobot, act, cup-stacking]
---
# act-cup-stacking-r1-improve3

ACT policy for the course cup-stacking task (Franka, Isaac Lab), team g3. This upload is the
**h50 variant**: the weights are the last checkpoint (100k steps) unchanged; only the config was
changed to execute 50 of the 100 predicted actions per inference (`n_action_steps: 50`, made with
`scripts/flywheel/make_horizon_variant.py`). The trained config had `n_action_steps: 100`.

- Data: `physical-ai-g3/cup-stacking-r1-improve3`, all 203 episodes, 60 fps, wrist + front RGB 480x640, 9-D state, 8-D action
- Model: ACT, resnet18, d_model 512, 8 heads, 4 encoder / 1 decoder layers, CVAE latent 32, kl_weight 10, chunk 100
- Training: 100k steps, batch 32, lr 1e-5, weight decay 1e-4, dropout 0.1, seed 1000
- Rollout (uses the stored n_action_steps 50; checked with the unmodified course script):
  `python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=<this folder>`

Eval (`eval/cup_stacking_eval.py`, 20 s episodes; success / episodes):

| actions per inference | seed 7 | seed 42 | seed 2026 (held out, run once) |
|---|---|---|---|
| 50 (this config) | 41/50 | 42/50 | 81/100 |
| 100 (trained config) | 34/50 | 31/50 | not run |
| temporal ensembling, coeff 0.01 | 44/50 | 44/50 | not run |

The same eval rerun can change about 16% of episode outcomes (seed 7 h50 rerun: 39/50).
Seed 7 was used to choose settings; seed 42 confirms; seed 2026 is held out.
