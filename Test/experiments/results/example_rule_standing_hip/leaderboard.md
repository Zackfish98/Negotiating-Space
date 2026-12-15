# Leaderboard: example_rule_standing_hip

Made 2026-12-13 19:40 by `Test/experiments/run_study.py`. Kind **rule**, cam01c 2026-12-02. Varied: `Standing.hip_angle_window.value` in [130, 140, 150, 160] (now 130).

Nothing here changed the live pipeline: every variant ran on a scratch copy. A winner is promoted by hand (README.md, *Promote a winner*).

## Tune stage

Samples: sitters_01ae_0000-0200; review batches: 2026-12-13_batch01. Each cell: baseline -> variant. Ranked among eligible variants (rank 1 = best).

| rank | variant | settings | errors (Standing) | Standing wrong | Standing missed | Standing right | Sitting errors | Traveling_Through errors | posture flickers | posture agreement | eligible | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | baseline | current settings | 13 | 8 | 5 | 20 | 14 | 6 | 15 | 1 | yes | 2.36 |
| 1 | v03 | Standing.hip_angle_window.value 130 -> 150 | 13 -> 7 | 8 -> 1 | 5 -> 6 | 20 -> 26 | 14 -> 14 | 6 -> 6 | 15 -> 12 | 1 -> 0.99 | yes | 2.24 |
| 2 | v04 | Standing.hip_angle_window.value 130 -> 160 | 13 -> 7 | 8 -> 1 | 5 -> 6 | 20 -> 26 | 14 -> 14 | 6 -> 6 | 15 -> 12 | 1 -> 0.99 | yes | 2.35 |
| 3 | v02 | Standing.hip_angle_window.value 130 -> 140 | 13 -> 8 | 8 -> 3 | 5 -> 5 | 20 -> 25 | 14 -> 14 | 6 -> 6 | 15 -> 15 | 1 -> 0.99 | yes | 2.26 |
| 5 | v01 | Standing.hip_angle_window.value 130 -> 130 | 13 -> 13 | 8 -> 8 | 5 -> 5 | 20 -> 20 | 14 -> 14 | 6 -> 6 | 15 -> 15 | 1 -> 1 | yes | 2.31 |

### Minutes per step

| variant | 7.1 | 7.2 | 7.3 | 8.0 | score | total |
|---|---|---|---|---|---|---|
| baseline | 1.52 | 0.14 | 0.28 | 0.39 | 0.02 | 2.36 |
| v03 | 1.43 | 0.13 | 0.28 | 0.38 | 0.02 | 2.24 |
| v04 | 1.50 | 0.14 | 0.30 | 0.39 | 0.02 | 2.35 |
| v02 | 1.45 | 0.13 | 0.27 | 0.38 | 0.02 | 2.26 |
| v01 | 1.47 | 0.14 | 0.28 | 0.40 | 0.02 | 2.31 |

## Settings to promote (rank 1 in the tune stage)

Variant `v03`. Bring this to a Describing Behavior revision (a new rule version):

- `Standing.hip_angle_window.value`: 130 -> 150

