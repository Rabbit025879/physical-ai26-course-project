# Eval summary

| run | checkpoint | seed | success | 95% CI |
|---|---|---|---|---|
| r1 | `act_r1_b32/checkpoints/last` | 42 | 0/50 (0%) | 0%-7% |
| improve2 | `act_r1-improve2_b32/checkpoints/last` | 42 | 28/50 (56%) | 42%-69% |
| improve2_smoke5 | `act_r1-improve2_b32/checkpoints/last` | 42 | 3/5 (60%) | 23%-88% |

## Success by cell (successes/episodes; i along x, j along y; '.' = no episode)

**r1, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/4 | 0/5 | 0/1 | 0/4 |
| 2 | 0/4 | 0/1 | 0/2 | 0/1 |
| 1 | 0/4 | 0/7 | 0/3 | 0/3 |
| 0 | 0/4 | 0/5 | 0/1 | 0/1 |

**r1, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/6 | 0/3 | 0/2 | 0/1 |
| 2 | 0/2 | 0/6 | 0/5 | 0/3 |
| 1 | 0/3 | 0/3 | 0/1 | 0/2 |
| 0 | 0/1 | 0/6 | 0/5 | 0/1 |

**improve2, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/4 | 0/5 | 0/1 | 2/4 |
| 2 | 0/4 | 0/1 | 2/2 | 1/1 |
| 1 | 3/4 | 7/7 | 2/3 | 3/3 |
| 0 | 2/4 | 4/5 | 1/1 | 1/1 |

**improve2, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 3/6 | 1/3 | 2/2 | 0/1 |
| 2 | 1/2 | 3/6 | 5/5 | 2/3 |
| 1 | 1/3 | 1/3 | 0/1 | 2/2 |
| 0 | 1/1 | 3/6 | 3/5 | 0/1 |

**improve2_smoke5, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | . | . | . | . |
| 2 | . | . | . | . |
| 1 | 1/2 | 1/1 | . | . |
| 0 | . | 1/2 | . | . |

**improve2_smoke5, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 1/1 | . | . | 0/1 |
| 2 | . | . | . | . |
| 1 | 1/1 | . | . | . |
| 0 | . | 1/1 | . | 0/1 |

## Paired comparisons (same episodes)

| pair | episodes | both succeed | only first | only second | neither | McNemar p |
|---|---|---|---|---|---|---|
| r1 vs improve2 | 50 | 0 | 0 | 28 | 22 | 0.000 |
| r1 vs improve2_smoke5 | 5 | 0 | 0 | 3 | 2 | 0.250 |
| improve2 vs improve2_smoke5 | 5 | 3 | 0 | 0 | 2 | 1.000 |

p < 0.05: the difference is unlikely to be chance. Only discordant episodes count.
