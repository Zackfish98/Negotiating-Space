# Behavioral map: cam01a vs cam01c (nycmancolumbuspark)

Run 2026-12-14 from 8.0's tables built 2026-12-14. Notebook: `Asking Questions/notebooks/behavioral_map_cam01a_vs_cam01c/behavioral_map_cam01a_vs_cam01c.ipynb`.

**Question.** Where do people sit, stand and travel through at Columbus Park, and does the map look the same from cam01a and cam01c?

## Caveats

- **Different days**: cam01a (2026-11-23, 50 recorded min) and cam01c (2026-12-02, 64 recorded min)
  weren't filmed at the same time; differences mix camera position, lens and day. A pattern comparison; people can't be matched
  across cameras (`cam02a` is the camera for that later).
- **Sit counts are provisional**: long sitters are still split into several `person_id`s. Sitting is reported as where and how
  long people sit; people who sat is a secondary, provisional number. Splits also cut sits short, so durations lean short.
- **cam01c 01aa 14–19 s**: probably a camera bump; calibration provisional.
- Route maps are built only from confident travelers on their own day (variant A = that day's built routes; not cut by CLOCK).

## Settings

```
SITE = 'nycmancolumbuspark'
CAMERAS = ['cam01a', 'cam01c']
BEHAVIORS = ['sitting', 'standing', 'traveling_through']
STATUSES = ['evaluated']
MIN_CONFIDENCE = 0.5
COUNTED_ONLY = True
INCLUDE_IMAGE_ONLY = False
INCLUDE_CENSORED = True
RULE_VERSIONS = 'latest'
TT_PATH_MIN_CONF = 0.8
PATH_ALPHA = 0.1
PATH_BREAK_S = 5
HEX_M = 1.0
NORMALISE = 'per_recorded_minute'
DOMINANT_RATIO = 3
SHOW_GATHERING = False
CLOCK = None
OVERLAP_ONLY = False
SPLIT_DIST_M = 0.6
SPLIT_GAP_S = 30
```

## Camera × behavior, whole study area

| where | camera | behavior | behavior-min per recorded hour | median_s | p75_s | longest | censored_share | people per recorded hour | instances | people | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| whole study area | cam01a | sitting | 323.9 | 15.0 | 27.5 | 1142 s | 0.01 |  | 575.0 | 301 | people: provisional (split sitters) |
| whole study area | cam01a | standing | 60.3 | 10.0 | 15.0 | 695 s | 0.022 |  | 135.0 | 99 |  |
| whole study area | cam01a | traveling_through |  |  |  |  |  | 376.5 | 313.0 | 313 |  |
| whole study area | cam01a | other movement | 313.5 |  |  |  |  |  |  | 1283 | person-minutes of movement not in any layer above |
| whole study area | cam01c | sitting | 253.5 | 12.5 | 23.1 | 858 s | 0.014 |  | 552.0 | 311 | people: provisional (split sitters) |
| whole study area | cam01c | standing | 364.2 | 12.5 | 25.0 | 1408 s | 0.035 |  | 576.0 | 391 |  |
| whole study area | cam01c | traveling_through |  |  |  |  |  | 433.2 | 462.0 | 462 |  |
| whole study area | cam01c | other movement | 659.4 |  |  |  |  |  |  | 2739 | person-minutes of movement not in any layer above |

## Camera × behavior, inside the overlap only (229 m²; the fair comparison)

| where | camera | behavior | behavior-min per recorded hour | median_s | p75_s | longest | censored_share | people per recorded hour | instances | people | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overlap only | cam01a | sitting | 323.9 | 15.0 | 27.5 | 1142 s | 0.01 |  | 575.0 | 301 | people: provisional (split sitters) |
| overlap only | cam01a | standing | 58.1 | 10.0 | 15.0 | 695 s | 0.023 |  | 131.0 | 95 |  |
| overlap only | cam01a | traveling_through |  |  |  |  |  | 374.1 | 311.0 | 311 |  |
| overlap only | cam01a | other movement | 308.2 |  |  |  |  |  |  | 1236 | person-minutes of movement not in any layer above |
| overlap only | cam01c | sitting | 203.0 | 12.5 | 22.5 | 858 s | 0.014 |  | 483.0 | 277 | people: provisional (split sitters) |
| overlap only | cam01c | standing | 347.4 | 12.5 | 27.5 | 1408 s | 0.036 |  | 507.0 | 343 |  |
| overlap only | cam01c | traveling_through |  |  |  |  |  | 357.2 | 381.0 | 381 |  |
| overlap only | cam01c | other movement | 592.5 |  |  |  |  |  |  | 2066 | person-minutes of movement not in any layer above |

## Difference maps (overlap, 1 m cells, cam01c − cam01a)

| layer | cam01a total in overlap | cam01c total in overlap | cells used by both | cells only cam01a | cells only cam01c | correlation across cells |
|---|---|---|---|---|---|---|
| sitting | 322.6 | 202.1 | 31 | 23 | 19 | 0.43 |
| standing | 56.2 | 343.4 | 25 | 18 | 55 | 0.19 |
| other movement | 300.8 | 580.3 | 213 | 14 | 3 | 0.48 |

| index | value |
|---|---|
| cells in overlap | 230.0 |
| cells established in both | 157.0 |
| established only in cam01a | 55.0 |
| established only in cam01c | 1.0 |
| median |cos| | 1.0 |
| share |cos| >= 0.87 (within 30°) | 0.98 |
| share |cos| < 0.5 (crossing, > 60°) | 0.01 |
| median magnitude ratio cam01c/cam01a | 0.83 |

## How sure

| index | cam01a | cam01c |
|---|---|---|
| sitting: cannot_evaluate share | 0.042 | 0.058 |
| sitting: below_min_duration share | 0.106 | 0.096 |
| sitting: hidden_legs fired share (selected) | 0.694 | 0.784 |
| standing: cannot_evaluate share | 0.02 | 0.024 |
| standing: below_min_duration share | 0.094 | 0.093 |
| standing: hidden_legs fired share (selected) | 0.519 | 0.509 |
| people who sat (provisional: split sitters) | 301 | 311 |
| sitters 'can't tell' (no foot point over the episode) | 26 | 41 |
| sitting episodes restarting ≤ 0.6 m, ≤ 30 s after another (likely split) | 370 | 312 |
| ... of which a different person_id | 176 | 146 |
| ... share of selected sitting episodes | 0.643 | 0.565 |
| image-only people left out (presence) | 732 | 2508 |
| counted people with no ground position (movement) | 600 | 506 |
| counted people with movement rows | 1622 | 3284 |
| traveling_through: too_short left out (people) | 982 | 2979 |
| traveling_through: too_short share of instances | 0.494 | 0.605 |
| traveling_through: selected / at conf ≥ path threshold | 313 / 269 | 462 / 370 |
| route map: travelers built from / cells ≥ MIN_TRACKS | 284 / 271 | 389 / 294 |

## What changes between the variants

Other movement, Standing and Sitting are identical in both. **A** draws each camera's route map (7.2) as undirected flow
lines: per 1 m cell the dominant axis of traveler flow (both directions folded together), width = metres of traveler path
per recorded minute on one scale for both cameras, arrowheads where one way carries ≥ 3:1, only cells with
≥ 5 tracks. **B** draws every selected traveler path with confidence ≥ 0.8 thin and faint
(alpha 0.1), so worn routes darken where they overlap; nothing is smoothed or thresholded by track counts.

## Numbers in short

- **sitting** (behavior-min per recorded hour): whole study area cam01a 323.9 vs cam01c 253.5; inside the overlap cam01a 323.9 vs cam01c 203.0.
- **standing** (behavior-min per recorded hour): whole study area cam01a 60.3 vs cam01c 364.2; inside the overlap cam01a 58.1 vs cam01c 347.4.
- **traveling_through** (people per recorded hour): whole study area cam01a 376.5 vs cam01c 433.2; inside the overlap cam01a 374.1 vs cam01c 357.2.
- **other movement** (behavior-min per recorded hour): whole study area cam01a 313.5 vs cam01c 659.4; inside the overlap cam01a 308.2 vs cam01c 592.5.
- **sitting durations** (overlap): median 15.0 s vs 12.5 s; longest 1142 s vs 858 s.
- **standing durations** (overlap): median 10.0 s vs 12.5 s; longest 695 s vs 1408 s.
- **sitting** per 1 m cell in the overlap: 31 cells used from both cameras, 23 only from cam01a, 19 only from cam01c; correlation across cells 0.43.
- **standing** per 1 m cell in the overlap: 25 cells used from both cameras, 18 only from cam01a, 55 only from cam01c; correlation across cells 0.19.
- **other movement** per 1 m cell in the overlap: 213 cells used from both cameras, 14 only from cam01a, 3 only from cam01c; correlation across cells 0.48.
- **pathways**: 157 overlap cells established in both route maps; median |cos| 1.0, 98% within 30°, 1% crossing; median magnitude ratio cam01c/cam01a 0.83.

## Reading

*Written by Claude Code after the run of 2026-12-14 (tables of 2026-12-14). Re-read the maps before reusing it with new tables.*

- **cam01a (2026-11-23, 50 min).** Sitting sits in four or five tight clusters: the west edge (x −5…−3, y 6–9), around (1–3, 0–2), (7–9, 0–1), (1–3, 8–10) and (8–10, 7–8). Travel is a strong north–south grain across x −2…8. Standing is light (about 60 stand-min per recorded hour) and scattered.
- **cam01c (2026-12-02, 64 min).** The same north–south grain, plus routes continuing into the extra northern area (y 10–20) and curving north-east. Standing is much heavier (about 364 stand-min per recorded hour), massed around (−3…−1, 4–7) and (0–3, −1…2). The largest sitting clusters are at (7–9, 0) and the west edge (−6, 4).
- **Variants.** A (route-map flow lines) fills every established cell with smooth parallel lines, so it reads as a uniform north–south field and hides where the lanes concentrate. Its strength is direction and the cross-camera agreement measure. B (bundled paths) shows the worn lanes themselves (around x ≈ −1 and x ≈ 4–6) and the diagonal wandering between them. B reads better as the map; A is the better instrument.
- **Inside the overlap.** Pathways agree almost exactly: 98% of the 157 cells established in both route maps are within 30°, and cam01c carries about 0.83× cam01a's traveler path per minute. Sitting places partly agree (cell correlation 0.43; 31 cells used from both, 23 only cam01a, 19 only cam01c), and cam01a shows more sit-minutes per hour (324 vs 203). Standing differs most (correlation 0.19; about 6× more from cam01c), as does other movement (about 2×). These differences mix day, time of day (cam01c is early afternoon, cam01a late afternoon) and lens; they can't be put on the camera alone.
- **How sure.** Pathways: firm (confident travelers only; the axes agree across days). Other movement: fair (counted people only; image-only and positionless people are left out, many more for cam01c). Standing: fair (about half of the selected episodes have hidden legs). Sitting places: fair. Sitting durations and counts: weak. 69% / 78% of sits have hidden legs, and 64% / 57% of sitting episodes restart within 0.6 m and 30 s of another (about half of them under the same person_id), so durations lean short (medians 12–15 s) and people-who-sat counts are provisional.

