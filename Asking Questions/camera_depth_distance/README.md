# Camera depth and distance

**Question:** how *deep* (L0 presence → L1 movement → L2 posture → L3 grouping) and how *far* (meters
from the camera on the ground) can each camera at Columbus Park (`nycmancolumbuspark`) see, and how sure
is each finding?

Two cameras are processed: `cam01c` (GoPro HERO5, 2026-12-02, 13:32–14:58; nothing recorded 14:35:21–14:57:28)
and `cam02c` (Rachel's ESP32 camera, same day, 13:35–14:48). Rachel's camera filmed the same place at the same
time, from about 0.2 m from the GoPro's spot and about 0.75 m lower (1.78 m vs 2.51 m). Both are listed in every
notebook's `CAMERAS`.

**Caveat: cam02c counts are clip-tracks, not people.** The ESP32 records about 10 s clips, one every 32.2 s, and
its tracks reset every clip. A person who stays is counted again in every clip, and no cam02c duration can be
longer than about 10 s. Compare places and shares across the two cameras, not counts or durations.

Everything lives in this folder, and no shared pipeline code is changed (the shared
`homography_utils.apply_homography` is only imported, so pixels reach the ground the way the pipeline does
it). The notebooks read processed outputs only. No footage, and no images of people.

## Files

| file | what it does |
|---|---|
| `cdd_common.py` | shared helpers: camera geometry, footprints, the detections table, binning, reach, hex maps, cross-camera matching |
| `00_setup.ipynb` | Step 0 column mapping (and a check that stops if a field is missing), camera geometry, footprints, writes `detections.parquet` |
| `01_L0_presence.ipynb` | conf_L0 bands by distance and by on-screen height, count map |
| `02_L1_movement.ipynb` | "how well can the camera follow people": feet seen (position-source mix), breaks (repaired / lost), moving↔still flips and the conf_L1 bands by distance; moving map; feet-hidden map |
| `03_L2_posture.ipynb` | people staying only: decided postures by confidence band, and the share left unsure, by distance; sitting/standing map |
| `04_L3_grouping.ipynb` | stub: same schema; says what the Level 3 layer must provide |
| `05_synthesis.ipynb` | confidence-band stacks per level (reach marked), reach table, one map per level |
| `06_cross_camera.ipynb` | stub until a second camera exists: time-align, match people, agreement per level vs distance |
| `results/<site>/<camera>/` | `detections.parquet`, `breaks.csv`, `break_rates_by_dist.csv`, `settings.json`, `build_report.json`, per-camera CSVs and figures |
| `results/<site>/_compare/` | all-camera figures, reach table, camera geometry, the settings 00 ran with |

Run 00 first, then 01-06 in any order. Clear outputs before committing.

## Settings (each notebook's first code cell)

| setting | default | where | meaning |
|---|---|---|---|
| `SITE` | `nycmancolumbuspark` | all | |
| `CAMERAS` | `["cam01c", "cam02c"]` | all | an unprocessed camera stays an empty column |
| `BASE_CAMERA` | `cam01c` | all | base map = its footprint + its 7.1 traveler paths (thin outlines) |
| `SAMPLE_FPS` | 1 | 00 | rows per person per second (so people standing still don't swamp the data) |
| `SOURCE_WEIGHT` | ankle 1.0, proportion 0.8, held 0.6, box 0.5, none 0 | 00 | `held_back` is folded into `held` |
| `DIST_BIN_M` | 2 m | 00-06 | distance bin width (00: the bin the lost-track rate is measured in) |
| `LOST_SCALE` | 5 | 00 | lost_q = 1 / (1 + lost tracks per person-minute in the bin / LOST_SCALE) |
| `CONF_BANDS` | High 0.80–1.00, Good 0.60–0.80, Fair 0.40–0.60, Low 0.25–0.40, Very low 0.10–0.25 | 00-05 | lower bound inclusive, upper exclusive (High includes 1.0); below 0.10 = Not usable |
| `ZERO_SHARE_MAX` | 0.10 | 00 | check: warn if more than this share of decided postures has conf_L2 = 0 |
| `EDGE_BUFFER_M` / `LOST_END_S` | 1 m / 2 s | 00 | a track that ends further than this inside the footprint, and more than this before the clip's usable end, was lost |
| `WINDOW_TOL_S` | 2.5 s | 00 | a row takes the 5 s posture window whose centre is within this |
| `COUNTED_ONLY` / `INCLUDE_IMAGE_ONLY` | True / False | 00 | strict, as in the other teammate questions |
| `CAMERA_OVERRIDES` | `{}` | 00 | `{cam: {"x":..,"y":..,"h":..}}` replaces the solved camera position |
| `N_MIN` | 30 | 01-06 | rows a bin needs; a map hex with fewer rows is drawn as an outline only |
| `N_MIN_MAP` | 100 | 01-05 | rows at which a map hex is fully solid |
| `HEX_M` | 1 m | 01-05 | hex spacing |
| `X_MAX_M` | 28 m | 01-06 | distance axis 0 to this |
| `MIN_VISIBLE_S` | 60 s | 02 | moving↔still flips are counted only for people visible at least this long |
| `REACH_MIN_BAND` | L0 Good, L1 Fair, L2 Fair, L3 Low | 05 | the band a level must reach ... |
| `REACH_SHARE` | 0.5 | 05 | ... for at least this share of rows in a bin |
| `OFFSETS_S`, `MATCH_RADIUS_M` | `{"cam02c": 0}`, 1 m | 06 | clock offset added to a camera; matching radius |

00 writes the settings it ran with to `results/<site>/<camera>/settings.json` and `_compare/settings_00_setup.json`.

"Strict" here means counted people only, image-only people out, and the latest rule version. The usual
`confidence ≥ 0.5` filter is **not** applied, because confidence is what this question measures.
The confidence bands and the reach rule play that role.

## Confidence chain (each level multiplies in every level below it)

```
conf_L0 = detection box confidence                                  (detections/<clip>_tracks.csv: conf)
lost_q  = 1 / (1 + lost tracks per person-minute in the row's distance bin / LOST_SCALE)
track_q = SOURCE_WEIGHT[position_source] × lost_q
conf_L1 = conf_L0 × track_q                     val_L1 = moving / stationary   (features_frames: moving)
standing_c = max(standing, leaning)             leaning: not available yet, so standing_c = standing
val_L2 = argmax(sitting, standing_c)            conf_L2 = conf_L1 × that winning score
                                                L2 is judged on stationary rows only (moving = not applicable)
conf_L3 = conf_L2 × group_conf                  NaN until the Gathering (7.4) output has rows
```

- **Breaks** are found at full frame rate, before the 1 fps sampling, per clip, for counted people:
  - *repaired break*: a raw tracker fragment (`track_id_raw`) ends inside the study area while its stitched
    `track_id` carries on;
  - *lost track*: a stitched `track_id` ends more than `EDGE_BUFFER_M` inside the footprint and more than
    `LOST_END_S` before the clip's usable end (the person vanished, they didn't leave).

  Each break is placed at the last position of that fragment or track. Only **lost tracks** enter confidence
  (rate per distance bin = lost tracks / person-minutes seen in that bin, a soft penalty through `lost_q`).
  Repaired breaks were reconnected by the stitcher, so they are a diagnostic in 02 only. Track length doesn't
  count either, because it rewarded people who sit still (`frag_s` and `frag_raw_s` are kept in the table and in
  02's CSV). Rows with no ground position (`none`) have source weight 0, so their conf_L1 and conf_L2 are 0.
- **L2 applies to people staying** (`val_L1 == "stationary"`); moving rows are "posture not applicable". It is
  shown as two rows per distance bin: the decided postures (`val_L2` sitting or standing) by `conf_L2` band,
  and the share of staying people left unsure.
- **Confidence bands** replace every median: each row gets `conf_band_L0 … conf_band_L3` (High, Good, Fair,
  Low, Very low; below 0.10 = Not usable, kept in the counts so totals stay visible, drawn light neutral).
  Curves are 100% stacked bars per 2 m bin, High at the bottom in the darkest colour, Not usable on top, with
  rows per bin printed along the top; bins with fewer than `N_MIN` rows are faint.
- **Reach** = the far edge of the last bin, walking out from the camera before the first failure (bins with
  n < N_MIN skipped), where at least `REACH_SHARE` of rows are at `REACH_MIN_BAND` or better. For L2 the rows
  are the decided postures of people staying. The reach table also says where the level stops and which
  farther bins pass again.
- The posture scores come from the 7.1 rule windows (`sitting_v3`, `standing_v2`; 5 s windows every 2.5 s).
  These are keyed by `person_id` and the window span; their `track_id` is 7.0's day-level id, not 4.0's.
  A score only counts when the window's status is `met` or `not_met`.
- `val_L2 = unsure` with a score of 0 in any of these cases:
  - both scores are 0;
  - the window was `sparse` or `cannot_evaluate`;
  - the row has no window.

  `l2_status` records which of these applied.
- Leaning switches on by itself: once a `..._leaning_v<N>_windows.csv` exists in `rule_results/`, 00
  uses `max(standing, leaning)` with no code change.
- Clock time = `start_s − usable_start_s + t_s` (coverage.csv plus the footage manifest). This is the same clock
  as the rule windows; for 01aa it is 20 s earlier than coverage `start_s` + `t_s`. Rows outside the processed
  coverage spans are dropped.

## Maps: three channels, one job each

- **Hue** = the value: L0 people-seconds per recorded minute; L1 share of time moving; feet-hidden share; L2
  sitting share. Each is a single-hue ramp that starts at a mid-light step, never white.
- **Grey** = the band of the hex's mean confidence, in five steps: High = full colour, then mixed toward
  `#8a8a8a` by 20 / 40 / 60 / 80% for Good / Fair / Low / Very low. A Not usable hex is an outline only. An
  unsure hex is grey, never white, so "unsure" never looks like "few people". (L2: the mean is over everyone
  staying, so a hex where the rules mostly leave people unsure greys out.)
- **Paleness** = rows: alpha = 0.15 + 0.85 × min(1, n / `N_MIN_MAP`). A hex with fewer than `N_MIN` rows is an
  outline only.
- Each map's legend lists the five bands by name with their % ranges, the row steps, and a colour bar for the
  value. Caption: "grey = the camera is unsure · pale = few people".
- Nothing is drawn outside a camera's footprint. A camera with no data shows only its footprint outline (if it
  has one) and "not processed yet".
- Files: `<site>_allcams_L<n>_map.png`, plus `<site>_allcams_L1_feet_hidden_map.png`.

## Detections table columns

`site, camera, date, clip_id, t, track_id, track_id_raw, person_id, x_m, y_m, dist_m, px_height, pos_source,
in_study_area, frag_s, frag_raw_s, n_repaired_breaks, ended_lost, lost_per_min_bin, lost_q, track_q,
conf_L0, conf_L1, conf_L2, conf_L3, conf_band_L0, conf_band_L1, conf_band_L2, conf_band_L3, val_L1, val_L2, val_L3,
l2_status, sit_conf, stand_conf, lean_conf`

`breaks.csv` has one row per break: `camera, date, clip_id, track_id, track_id_raw, person_id, kind, t, x_m, y_m,
dist_m`, plus that track's `n_repaired_breaks` and `ended_lost`.

## Camera geometry

- `camera_ground_xy` runs `cv2.solvePnP` (IPPE, then LM refinement) on the calibration's image↔ground pairs,
  in the undistorted `new_K` pixel space the homography was fitted in.
- It tries two sets of intrinsics and keeps the one with the lower reprojection error:
  - the published lens profile;
  - the profile with the calibration's fitted focal correction (×1.157 for cam01c).
- For cam01c the fitted-focal solution reproduces the calibration's own `camera_xyz_m` exactly: (−2.67, −3.63),
  2.51 m high, with 0 px reprojection error.
  - That makes it a consistency check, not an independent measurement, because the pick points came from the
    same fit.
  - With the published profile as is, the camera moves 0.46 m and the reprojection error is 20 px RMS.
- `footprint` pushes the study-area polygon through the homography, with its edges densified. For cam01c it
  matches the pipeline's `study_area_ground.geojson` (IoU 0.99999).

## Adding cam02c

1. Process it through the pipeline like cam01c:
   - a `site.json` camera entry and `footage_manifest.csv` rows;
   - 3.0 calibration (`calibration_master.json`, `study_area_px.json`);
   - 4.0 and 5.0 features;
   - 7.1 rules;
   - an 8.0 rerun, so it appears in `coverage.csv` and `presence.csv`.
2. It is already in `CAMERAS`. Run 00, then 01-05. 00 reports its solved position and height.
3. 06 can be run as is: both clocks are on cam01c's time (1.2 placed cam02c from 3 hand-picked anchors), so
   `OFFSETS_S["cam02c"]` stays 0. Set it only to test a correction (seconds added to cam02c's clock).
   - The matching and agreement code works on a synthetic test: an 80% resample of cam01c, jittered 0.2 m, gave
     L0 ≈ 0.80, L1 ≈ 1.0.
   - It hasn't been run on two real cameras yet.

## First results (cam01c alone, 2026-12-13, default settings)

Rules used: sitting v3, standing v3, leaning v1. Every leaning v1 window is `cannot_evaluate` or `sparse`, because
its features `balance_offset` and `person_support` aren't in the feature registry yet, so it adds nothing yet.

| level | reach | rule | where it stops |
|---|---|---|---|
| L0 presence | 22 m | ≥50% Good or better | 22–24 m (28%) |
| L1 movement | 16 m | ≥50% Fair or better | 16–18 m (0%), where lost tracks jump to 8 per person-minute |
| L2 posture | 2 m | ≥50% of decided postures (people staying) Fair or better | 2–4 m (36%); passes again at 4–6, 8–10 and 10–12 m |
| L3 grouping | – | ≥50% Low or better | no Gathering output yet |

- **Check:** 7.9% of decided postures have conf_L2 = 0, under the 10% limit. All of them are frames with no
  ground position (`none`).
- **L2 has gaps.** Posture confidence collapses at 6–8 m, where 35% of positions come from the box: the feet are
  hidden, so `SOURCE_WEIGHT` pulls conf_L1 and conf_L2 down. The feet-hidden map puts this mostly in front of
  the camera, around x 1–5 m, y 0–2 m. Between 49% and 71% of staying people are left unsure out to 16 m, and
  more than 80% beyond.
- **Tracking:** 1,536 repaired breaks (diagnostic only) and 2,241 lost tracks. Lost tracks climb sharply past
  15 m, which is where L1 stops.
- **Moving↔still flips** (people visible ≥ 60 s) rise from about 0–4 per person-minute within 10 m to 5–9
  beyond 12 m.
