# r1-improve3 eval rollouts (eval/cup_stacking_eval.py, 50 episodes each)

Model: outputs/train/act_r1-improve3_b32 on Pro6000 (ACT, 100k steps, last checkpoint; same settings as r1-improve2)
Data:  cup-stacking-r1-improve3, 203 episodes, task HCIS-CupStacking-SingleArm-g3-v0 (tuned state machine, coverage 16/16, 16/16, 9/9)

| file | seed | steps per inference | success |
|---|---|---|---|
| r1-improve3_eval_seed7.jsonl | 7 | 100 | 34/50 |

Paired with r1-improve2 on seed 7 (28/50): 9 episodes only r1-improve3 succeeded, 3 only r1-improve2; exact McNemar p = 0.146 (not significant).
Still running: seed 7 with 50 steps, then seed 42.

## h50 (n_action_steps 50, `--policy_action_horizon 50`), same last checkpoint

| seed | success | file | notes |
|---|---|---|---|
| 7 | 41/50 (82%, Wilson 95% CI 69-90%) | r1-improve3_h50_eval_seed7.jsonl | h50 chosen on seed 7 -> selection bias |
| 42 | 42/50 (84%, CI 71-92%) | r1-improve3_h50_eval_seed42.jsonl | confirmation run, horizon fixed beforehand |

Paired McNemar (exact), same scenes:
- seed 42 vs r1-improve2 h100 (28/50): 15 vs 1, p=0.0005 (data + horizon changed together)
- seed 7 vs r1-improve2 h100: 19 vs 6, p=0.015; vs r1-improve3 h100: 13 vs 6, p=0.17; vs r1-improve2 h50: 13 vs 7, p=0.26
Failures: seed 7 never_lifted 5, dropped 3, held_at_timeout 1; seed 42 never_lifted 8.
Not yet run: r1-improve2 h50 on seed 42 and r1-improve3 h100 on seed 42 (needed to separate data vs horizon on seed 42).
