# Eval summary

| run | checkpoint | seed | success | 95% CI |
|---|---|---|---|---|
| improve2 | `act_r1-improve2_b32/checkpoints/last` | 7 | 28/50 (56%) | 42%-69% |
| improve2_h50 | `act_r1-improve2_b32/checkpoints/last` | 7 | 35/50 (70%) | 56%-81% |
| improve3 | `act_r1-improve3_b32/checkpoints/last` | 7 | 34/50 (68%) | 54%-79% |

## Success by cell (successes/episodes; i along x, j along y; '.' = no episode)

**improve2, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/5 | 0/3 | 0/2 | 2/3 |
| 2 | 1/4 | 0/4 | 1/1 | 2/2 |
| 1 | 4/5 | . | 3/3 | . |
| 0 | 0/3 | 7/7 | 3/3 | 5/5 |

**improve2, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/3 | 1/1 | 2/4 | 1/2 |
| 2 | 0/2 | 3/5 | 7/9 | 2/4 |
| 1 | 2/3 | 2/5 | 1/1 | 1/1 |
| 0 | 0/1 | 1/3 | 3/3 | 2/3 |

**improve2_h50, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/5 | 2/3 | 1/2 | 2/3 |
| 2 | 1/4 | 3/4 | 1/1 | 2/2 |
| 1 | 4/5 | . | 3/3 | . |
| 0 | 1/3 | 7/7 | 3/3 | 5/5 |

**improve2_h50, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 0/3 | 1/1 | 3/4 | 2/2 |
| 2 | 1/2 | 4/5 | 7/9 | 3/4 |
| 1 | 3/3 | 2/5 | 1/1 | 1/1 |
| 0 | 0/1 | 2/3 | 3/3 | 2/3 |

**improve3, blue_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 2/5 | 2/3 | 0/2 | 3/3 |
| 2 | 1/4 | 2/4 | 1/1 | 2/2 |
| 1 | 3/5 | . | 3/3 | . |
| 0 | 1/3 | 6/7 | 3/3 | 5/5 |

**improve3, pink_cup**

| j \ i | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 3 | 1/3 | 1/1 | 2/4 | 2/2 |
| 2 | 0/2 | 4/5 | 8/9 | 3/4 |
| 1 | 2/3 | 3/5 | 1/1 | 1/1 |
| 0 | 1/1 | 1/3 | 2/3 | 2/3 |

## Failure types

| run | failures | never_lifted | dropped | off_centre_on_pink | held_at_timeout | knocked pink |
|---|---|---|---|---|---|---|
| improve2 | 22 | 22 | 0 | 0 | 0 | 0 |
| improve2_h50 | 15 | 14 | 1 | 0 | 0 | 0 |
| improve3 | 16 | 13 | 2 | 0 | 1 | 0 |

## Paired comparisons (same episodes)

| pair | episodes | both succeed | only first | only second | neither | McNemar p |
|---|---|---|---|---|---|---|
| improve2 vs improve2_h50 | 50 | 26 | 2 | 9 | 13 | 0.065 |
| improve2 vs improve3 | 50 | 25 | 3 | 9 | 13 | 0.146 |
| improve2_h50 vs improve3 | 50 | 29 | 6 | 5 | 10 | 1.000 |

p < 0.05: the difference is unlikely to be chance. Only discordant episodes count.
