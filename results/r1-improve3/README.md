# r1-improve3 eval rollouts (eval/cup_stacking_eval.py, 50 episodes each)

Model: outputs/train/act_r1-improve3_b32 on Pro6000 (ACT, 100k steps, last checkpoint; same settings as r1-improve2)
Data:  cup-stacking-r1-improve3, 203 episodes, task HCIS-CupStacking-SingleArm-g3-v0 (tuned state machine, coverage 16/16, 16/16, 9/9)

| file | seed | steps per inference | success |
|---|---|---|---|
| r1-improve3_eval_seed7.jsonl | 7 | 100 | 34/50 |

Paired with r1-improve2 on seed 7 (28/50): 9 episodes only r1-improve3 succeeded, 3 only r1-improve2; exact McNemar p = 0.146 (not significant).
Still running: seed 7 with 50 steps, then seed 42.
