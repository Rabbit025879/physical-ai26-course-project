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

## Seed 42 ablation: data x horizon (2x2, same 50 scenes)

|               | h100  | h50   |
|---------------|-------|-------|
| r1-improve2   | 28/50 | 33/50 |
| r1-improve3   | 31/50 | 42/50 |

Files: r1-improve3_eval_seed42.jsonl (h100), ../r1-improve2/r1-improve2_h50_eval_seed42.jsonl, plus *_outcomes.jsonl.
Paired exact McNemar (new wins / new losses, p):
- data at h100: 9/6, p=0.61; data at h50: 11/2, p=0.023
- horizon for r1-improve2: 5/0, p=0.063; horizon for r1-improve3: 11/0, p=0.001
- pooled seeds 7+42: data at h50 24/9, p=0.014; horizon for r1-improve3 24/6, p=0.0014; data at h100 18/9, p=0.12
Reading: both changes help, and they help more together than apart (the r1-improve3 data gains
mostly when the policy replans every 50 steps). Caveat: one training run (seed 1000) per dataset,
so the data effect also contains training-seed variance; h50 was picked on seed 7.
Failures: r1-improve2 h50 = 17 never_lifted; r1-improve3 h100 = 17 never_lifted + 2 dropped.

## How strong is each claim (2026-12-19)

- Confirmatory: h50 beats h100 for r1-improve3 (horizon chosen on seed 7, confirmed on seed 42: 11/0, p=0.001);
  "r1-improve3 + h50" beats r1-improve2 h100.
- Pre-registered H1 (seed 7, h100, r1-improve3 > r1-improve2): NOT supported (9/3, p=0.146).
- Exploratory only: the data effect at h50 (pooled p=0.014), the data x horizon interaction, per-cell gains.
- Leakage: 11 of the 203 r1-improve3 episodes were gap-filled using the failed cells of a seed-42 eval
  (outputs/rollout/20261217-143712.jsonl). Seed 42 results slightly favour r1-improve3; seed 7 is clean.
- One training run (seed 1000) per dataset; a seed-2000 retrain of r1-improve3 is running to measure training noise.
Full write-up: docs/experiments/cup_stacking_experiment_log.md sections 3b-3d and 9.

## Eval noise (rerun, 2026-12-19)

Same model, seed 7, h50, rerun: 41/50 -> 39/50; 8/50 episodes flip (3 fail->ok, 5 ok->fail, McNemar p=0.73).
File: r1-improve3_h50_eval_seed7_rerun.jsonl (+ _outcomes). Per-episode outcomes are stochastic (GPU physics),
so only compare totals / paired tests; per-episode or per-cell stories are mostly noise.

## Final evaluations (2026-12-20, pre-registered in the log, section 9b)

All h50, last checkpoint. Seed 2026 is held out and run once per model.

| model | seed 7 | seed 42 | seed 2026 (100 ep) | files |
|---|---|---|---|---|
| r1-improve3, training seed 1000 | 41/50 | 42/50 | 81/100 | r1-improve3_h50_eval_seed{7,42,2026}.jsonl |
| r1-improve3, training seed 2000 | 43/50 | 44/50 | 88/100 | r1-improve3-seed2000_h50_eval_seed{7,42,2026}.jsonl |
| r1-improve3 TE (coeff 0.01) | 44/50 | 44/50 | not run | r1-improve3_te_eval_seed{7,42}.jsonl |

- Training-seed noise: seed 2000 vs seed 1000 over the 200 paired episodes, 19 vs 8, p = 0.052.
  About 5 points of success rate can come from training randomness alone.
- TE vs h50 (seeds 7+42): 12 vs 7, p = 0.36. h50 is used for submission (simpler, faster).
- Blue cup far from the robot (x < 8.85, 58 of 200 episodes): seed 1000 38/58 (66%), seed 2000 45/58 (78%);
  near: 126/142 (89%) and 130/142 (92%). Exploratory.
- Submission check: h50 config stored in the checkpoint (`scripts/flywheel/make_horizon_variant.py`) and run
  with the unmodified course `scripts/rollout.py`: it reports n_action_steps=50; 8/10 on seed 7
  (r1-improve3_h50variant_smoke_seed7_10ep.jsonl).
- HF (private): `physical-ai-g3/act-cup-stacking-r1-improve3` (h50 config), `...-r1-improve3-seed2000`.
- Statistics: `scripts/analysis/paired_mcnemar.py`.
