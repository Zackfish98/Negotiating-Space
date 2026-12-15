# Leaderboard: example_tracker_same_spot

Made 2026-12-13 19:28 by `Test/experiments/run_study.py`. Kind **tracker**, cam01c 2026-12-02. Varied: `SAME_SPOT_MAX_M` in [0.6, 0.8, 1.0] (now 0.60); `HELD_IOU_MARGIN` in [0.1, 0.15, 0.2] (now 0.15).

Nothing here changed the live pipeline: every variant ran on a scratch copy. A winner is promoted by hand (README.md, *Promote a winner*).

## Tune stage

Samples: sitters_01ae_0000-0200. Each cell: baseline -> variant. Ranked among eligible variants (rank 1 = best).

| rank | variant | settings | id switches + merged ids (strict) | id switches strict / fair | merged ids strict / fair | missed people (fair) | missed people (strict) | missed boxes (strict) | false boxes | group test person_ids | eligible | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | current settings | 77 | 72 / 72 | 5 / 7 | 9 | 11 | 1582 | - | 27 | yes | 6.09 |
| 2 | v01 | SAME_SPOT_MAX_M 0.60 -> 0.60, HELD_IOU_MARGIN 0.15 -> 0.10 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.96 |
| 3 | v02 | SAME_SPOT_MAX_M 0.60 -> 0.60, HELD_IOU_MARGIN 0.15 -> 0.15 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.92 |
| 4 | v03 | SAME_SPOT_MAX_M 0.60 -> 0.60, HELD_IOU_MARGIN 0.15 -> 0.20 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 6.03 |
| 5 | v04 | SAME_SPOT_MAX_M 0.60 -> 0.80, HELD_IOU_MARGIN 0.15 -> 0.10 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 6.30 |
| 6 | v05 | SAME_SPOT_MAX_M 0.60 -> 0.80, HELD_IOU_MARGIN 0.15 -> 0.15 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.74 |
| 7 | v06 | SAME_SPOT_MAX_M 0.60 -> 0.80, HELD_IOU_MARGIN 0.15 -> 0.20 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.83 |
| 8 | v07 | SAME_SPOT_MAX_M 0.60 -> 1, HELD_IOU_MARGIN 0.15 -> 0.10 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.94 |
| 9 | v08 | SAME_SPOT_MAX_M 0.60 -> 1, HELD_IOU_MARGIN 0.15 -> 0.15 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 5.89 |
| 10 | v09 | SAME_SPOT_MAX_M 0.60 -> 1, HELD_IOU_MARGIN 0.15 -> 0.20 | 77 -> 77 | 72 / 72 | 5 / 7 | 9 -> 9 | 11 -> 11 | 1582 -> 1582 | - | 27 -> 27 | yes | 6.09 |

### Minutes per step

| variant | 4.0 | 4.1 | 5.0 | 7.0 | 7.1 | 7.2 | 7.3 | 8.0 | score | total |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.78 | 0.39 | 0.69 | 0.67 | 1.64 | 0.16 | 0.30 | 0.39 | 0.06 | 6.09 |
| v01 | 1.64 | 0.41 | 0.69 | 0.72 | 1.63 | 0.14 | 0.28 | 0.38 | 0.05 | 5.96 |
| v02 | 1.60 | 0.39 | 0.71 | 0.68 | 1.64 | 0.14 | 0.28 | 0.40 | 0.06 | 5.92 |
| v03 | 1.64 | 0.42 | 0.71 | 0.71 | 1.67 | 0.14 | 0.29 | 0.38 | 0.05 | 6.03 |
| v04 | 1.85 | 0.39 | 0.69 | 0.80 | 1.64 | 0.17 | 0.30 | 0.38 | 0.06 | 6.30 |
| v05 | 1.58 | 0.38 | 0.68 | 0.64 | 1.59 | 0.13 | 0.27 | 0.38 | 0.05 | 5.74 |
| v06 | 1.62 | 0.40 | 0.68 | 0.65 | 1.59 | 0.14 | 0.28 | 0.39 | 0.05 | 5.83 |
| v07 | 1.65 | 0.40 | 0.73 | 0.68 | 1.56 | 0.15 | 0.30 | 0.39 | 0.07 | 5.94 |
| v08 | 1.64 | 0.39 | 0.71 | 0.69 | 1.61 | 0.13 | 0.28 | 0.39 | 0.05 | 5.89 |
| v09 | 1.62 | 0.40 | 0.75 | 0.77 | 1.62 | 0.15 | 0.31 | 0.39 | 0.06 | 6.09 |

## Settings to promote (rank 1 in the tune stage)

Rank 1 is the current settings: nothing to promote.

