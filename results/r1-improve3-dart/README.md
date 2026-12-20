# r1-improve3-dart (D1)

Dataset: HF physical-ai-g3/cup-stacking-r1-improve3-dart (226 episodes; DART sigma 0.03 rad on phases 0,1,
clean last 100 steps of each noisy phase; recorded at commit e546743, seed 1219; no eval results used).
Training uses 203 episodes (train_episodes.txt) to match r1-improve3's size, chosen by a coverage-only rule
(docs/experiments/cup_stacking_experiment_log.md, "D1 資料"). Pre-registration: same doc, section 9b.

## Results (2026-12-20; h50, last checkpoint)

| model | seed 7 | seed 42 | seed 2026 (held out, 100 ep) | 200 episodes |
|---|---|---|---|---|
| D1 (this) | 46/50 | 48/50 | 96/100 | 190 (95%, Wilson 91-97%) |
| r1-improve3, training seed 1000 | 41/50 | 42/50 | 81/100 | 164 (82%, 76-87%) |
| r1-improve3, training seed 2000 | 43/50 | 44/50 | 88/100 | 175 (87.5%, 82-91%) |

- Pre-registered test (seeds 7 + 2026, 150 paired episodes, exact McNemar, two-sided): D1 vs r1-improve3 seed 1000,
  28 vs 8, **p = 0.0012**. Rule "beyond training noise" (log section 9c): D1 142 > seed 2000 131 on the same
  episodes; D1 vs seed 2000: 19 vs 8, p = 0.052. Seed 42 (secondary): 7 vs 1 (p = 0.070) and 6 vs 2 (p = 0.29).
- Failure types over 200 episodes: never_lifted 3 (D1) vs 25 (seed 1000) and 20 (seed 2000); dropped 6 vs 9 and 3.
- Blue cup far from the robot (x < 8.85): D1 55/58 (95%), the same as near (135/142, 95%); r1-improve3 66% / 78%.
- What this shows: the D1 dataset gives a better policy, and the failure that DART targets nearly disappears.
  It does not isolate DART: D1 also differs in recording seed and episode selection, and there is no
  noise-free control recording.
- Submission: D1 h50 (log section 9c). HF (private): `physical-ai-g3/act-cup-stacking-r1-improve3-dart`
  (h50 config; course rollout reports n_action_steps=50, 8/10 on seed 7: r1-improve3-dart_h50variant_smoke_seed7_10ep.jsonl).
- Dataset: HF `physical-ai-g3/cup-stacking-r1-improve3-dart`, tag v3.0.
