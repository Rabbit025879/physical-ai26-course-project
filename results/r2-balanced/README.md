# r2-balanced eval rollouts (eval/cup_stacking_eval.py, 50 episodes each)

Model: HF physical-ai-g3/act-cup-stacking-r2, tag `r2` (ACT, 100k steps, checkpoint 100000)
Data:  HF physical-ai-g3/cup-stacking-r2-balanced @ `d5d95f6ff3a817c876d8dcf4f065d42a87b74442` (190 episodes, state machine only)

| file | seed | steps executed per inference | success |
|---|---|---|---|
| r2-balanced_eval_seed42.jsonl | 42 | 100 (checkpoint default) | 23/50 |
| r2-balanced_eval_seed7.jsonl | 7 | 100 | 23/50 |
| r2-balanced_h50_eval_seed42.jsonl | 42 | 50 (`--policy_action_horizon 50`) | 40/50 |
| r2-balanced_h50_eval_seed7.jsonl | 7 | 50 | 44/50 |

Training: LeRobot 0.4.4 ACT, ResNet-18 backbone, chunk_size 100, n_action_steps 100, batch 32,
lr 1e-5, KL weight 10, seed 1000, 100k steps. Same settings as r1-improve2 and r1-improve3,
so the three models differ only in their data. Final training loss 0.021 (`train_loss.csv`, `train_loss.png`).

- num_envs = 4. Scenes depend only on the seed and the episode index, so these runs share their
  50 scenes per seed with the num_envs = 5 runs of r1-improve2 and r1-improve3 (checked: all
  object positions equal to within 1e-6 m, lighting identical).
- `verify.txt` and the three coverage figures: coverage spec met on every axis
  (blue_cup 16/16, pink_cup 16/16, rect_light 9/9 cells).
- `compare_*.txt` and `compare/`: every episode is in distribution, so the failures are not a
  coverage gap. With 100 steps per inference, failures cluster where the blue cup starts at
  x < 8.85 m (8/33 succeeded there, both seeds pooled). With 50 steps, 30/33 succeed there.
- The `checkpoint` field of the jsonl headers is relative to the repository root.

Paired comparison, both seeds pooled (100 scenes, McNemar exact test). "h50" means
`--policy_action_horizon 50`, the other runs use the checkpoint default of 100.

| A | B | only A succeeds | only B succeeds | p |
|---|---|---|---|---|
| r2-balanced | r1-improve2 | 13 | 23 | 0.13 |
| r2-balanced | r1-improve3 | 10 | 29 | 0.003 |
| r2-balanced h50 | r2-balanced | 40 | 2 | < 1e-9 |
| r2-balanced h50 | r1-improve2 h50 | 26 | 10 | 0.011 |
| r2-balanced h50 | r1-improve3 h50 | 14 | 13 | 1.0 |

At 100 steps per inference r1-improve3 is ahead of r2-balanced. At 50 steps the gap closes:
r2-balanced h50 (84/100) and r1-improve3 h50 (83/100) are not distinguishable.

The r1-improve3 logs are on branch `claude/modest-mccarthy-a3hhby`, `results/r1-improve3/`.

## Reproduce

```bash
hf download physical-ai-g3/act-cup-stacking-r2 --revision r2 --local-dir checkpoints/act_r2
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/act_r2 --device=cuda --enable_cameras --headless \
  --eval_rounds=50 --num_envs=4 --seed=42   # add --policy_action_horizon=50 for the h50 runs

uv run python scripts/store.py compare --store stores/cup-stacking-r2-balanced \
  --spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl \
  --rollout-log results/r2-balanced/r2-balanced_eval_seed42.jsonl

python scripts/plot_train_loss.py <lerobot-train console log> results/r2-balanced/train_loss \
  --title "ACT on cup-stacking-r2-balanced (190 episodes, batch 32)"
```
