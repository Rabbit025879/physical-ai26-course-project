---
tags: [LeRobot, act, cup-stacking]
---
# act-cup-stacking-r1-improve3-seed2000

Same data and settings as `physical-ai-g3/act-cup-stacking-r1-improve3`, trained again with a
different random seed (2000 instead of 1000), to measure how much the success rate varies from
training randomness alone. Last checkpoint (100k steps), config as trained (`n_action_steps: 100`).

- Data: `physical-ai-g3/cup-stacking-r1-improve3`, all 203 episodes
- Training: ACT, 100k steps, batch 32, lr 1e-5, weight decay 1e-4, seed 2000

Eval with 50 actions per inference (`--policy_action_horizon 50`):

| seed 7 | seed 42 | seed 2026 (held out, run once) |
|---|---|---|
| 43/50 | 44/50 | 88/100 |

Paired with the seed-1000 model on the same 200 scenes: 19 episodes only this model succeeded,
8 only the seed-1000 model; exact McNemar p = 0.052.
