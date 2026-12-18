# r1-improve2 eval rollouts (eval/cup_stacking_eval.py, 50 episodes each)

Model: HF physical-ai-g3/act-cup-stacking-r1-improve2 (ACT, 100k steps, last checkpoint)
Data:  HF physical-ai-g3/cup-stacking-r1-improve2 (190 episodes)

| file | seed | steps executed per inference | success |
|---|---|---|---|
| r1-improve2_eval_seed42.jsonl | 42 | 100 (checkpoint default) | 28/50 |
| r1-improve2_eval_seed7.jsonl | 7 | 100 | 28/50 |
| r1-improve2_h50_eval_seed7.jsonl | 7 | 50 (`--policy_action_horizon 50`) | 35/50 |
| r1-improve2_h20_eval_seed7.jsonl | 7 | 20 | 34/50 |

- `*_outcomes.jsonl`: failure type per episode from scripts/rollout_save_frames.py
  (never_lifted / dropped / off_centre_on_pink / held_at_timeout, knocked_pink).
  Seed 42 was run with scripts/rollout.py, so it has no outcomes file.
- num_envs = 5. Scenes depend only on the seed and the episode index, not on num_envs
  (checked against a num_envs=4 run: all 50 scenes equal to within 1e-6).
- Compare: `scripts/store.py compare --rollout-log <file>`, or paired across models:
  `scripts/analysis/eval_summary.py --spec my_specs/object_pose.ttl --run A=<file> --run B=<file>`
