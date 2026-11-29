# Tracking in depth (4.0 and 4.1)

The README gives the short version. This file explains how 4.0 follows people, how broken
tracks are re-joined, every setting, and the video checks behind the defaults.

## What 4.0 does, per clip

1. **Detects** people with YOLOv8-pose on every n-th frame (`PROCESS_FPS`): a box and a
   17-point skeleton per person.
2. **Projects to the ground.** The foot point (`foot_x`, `foot_y`, the bottom-centre of the
   box) is mapped into site meters through the calibration bundle (`ground_x`, `ground_y`)
   and tagged inside or outside the study area (`in_study_area`). Whether to use the tag is
   decided later, in 4.1 and 5.0, so changing your mind never means re-running 4.0.
3. **Tracks** people on the ground plane with the **GroundBased** tracker (a Kalman filter in
   meters, with each detection's uncertainty growing with distance from the camera).
4. **Stitches** broken tracks back together by clothing colour (below), so each person keeps
   one `track_id`. `track_id_raw` keeps the tracker's own pieces, so any join can be undone.

## Stitching: where a track broke decides what it can join

Clothing colour is a coarse histogram per body part (torso, upper legs, lower legs; 16 hue
bins plus dark / mid / light), measured inside the skeleton and kept as numbers only. No
pixels are stored, and there is no re-identification model: identity is removed from the
start.

| Track ends | Likely | Re-joined with |
|---|---|---|
| in open ground | hidden by another person, or a detector miss | someone who starts within `STITCH_MAX_GAP_S` (5 s), within walking reach (`STITCH_MAX_SPEED_MS` × gap + `STITCH_SLACK_M`), and not at an exit. The nearest good colour match wins (`STITCH_DIST_PER_M`) |
| at an **exit**: the frame edge, or the back while walking | left | only someone who comes in at an exit, under the same reach rule |
| at an **obstruction** (3.2) | hidden behind a tree or pole | only someone who comes out of the **same** obstruction within `OBSTRUCTION_MAX_GAP_S` (30 s), both positions within `OBSTRUCTION_REACH_M` |

- **The back** is learned from each clip, so there is nothing to draw. For each vertical
  slice of the frame, it is the farthest line where feet are ever detected. A track ending
  within half a body height of it *while walking* has walked out of detection range. Seated
  and standing people at the back are not moving, so they do not count as leaving.
- **In front of an obstruction is not behind it.** The lowest corners of each outline mark
  where the object meets the ground. Someone whose feet are lower in the image than that base
  is closer to the camera, so the object cannot hide them.
- **Long hides are not joined.** A colour match between someone going behind an obstruction
  and someone coming out 30 s to 10 min later (`OBSTRUCTION_LOOK_S`) goes to
  `<clip_id>_possible_links.csv` with a confidence. The confidence is colour match ×
  closeness, divided among competing candidates. These are leads for behaviors such as
  Sitting (someone sat behind a tree and stood up later). `track_id` never merges them.
- **When unsure, don't join.** A missed join splits one person into two tracks and costs
  little. A wrong join merges two people and corrupts every feature after it.

### Evidence behind the defaults (Columbus Park, labelled clips checked by eye)

| Check | Rule at the time | Result | Change |
|---|---|---|---|
| 11 longest joins, 02aa / 02ab | colour only, 2.5 m/s + 2 m reach | 10 wrong: the person was hidden by a tree or another person and reappeared nearby under a new ID, while someone farther away in similar clothes was joined instead | distance penalty, 1.8 m/s + 1 m, obstructions, frame edges |
| 11 joins after obstructions | as above, hides up to 10 min | hidden 22 s: right; all 6 hidden 248–394 s: wrong. Open-ground joins of 5–8 m: 2 right, 2 wrong | longest hide 60 s; walking reach 1.5 m/s (keeps exactly the right ones; small sample) |
| 6 joins hidden 44–57 s + 2 questions | 60 s | 52 s right; 53 s, 57 s and the three 02aa joins wrong. In 02aa, people leaving at the back were joined to newcomers there | longest hide 30 s, longer hides kept only as possible links; the back counts as an exit |

Result on the six Columbus clips (about 50 min): 754 joins (473 open ground, 228 behind an
obstruction, 53 at exits) and 72 possible links. Every obstruction join is under 30 s.

## 4.0 settings

| Setting | Default | What it does |
|---|---|---|
| `SITE`, `CAMERA` | | which camera position |
| `CLIPS` | `"all"` | every manifest clip of this camera not yet `tracked`, or a list of clip ids |
| `PROCESS_FPS` | `10` | frames analysed per second of footage; confirmed by ID scoring on the labelled clip |
| `IMGSZ` | `None` (native) | detector input size; native (1520p) keeps small, far-away people |
| `MODEL`, `CONF` | `yolov8m-pose.pt`, `0.20` | detector and minimum confidence |
| `HUE_STITCH`, `STITCH_TAU` | `True`, `0.20` | re-join by clothing colour; how close the colours must be |
| `STITCH_MAX_GAP_S` | `5` | open ground / exits: longest break that can be re-joined |
| `STITCH_MAX_SPEED_MS`, `STITCH_SLACK_M` | `1.5`, `1.0` | walking reach for open-ground and exit joins |
| `STITCH_DIST_PER_M` | `0.02` | distance penalty added to the colour distance (10 m adds 0.2) |
| `OBSTRUCTION_MAX_GAP_S` | `30` | longest hide behind an obstruction that is joined |
| `OBSTRUCTION_LOOK_S` | `600` | longer hides up to this are listed as possible links |
| `OBSTRUCTION_REACH_M` | `6` | last and first positions at most this far apart |
| `REUSE_DETECTIONS` | `False` | `True`: redo ground points, tracking and stitching from saved detections, without the detector (seconds to minutes per clip; works without the footage drive once `_hue.csv.gz` exists). Use after drawing obstructions, changing these settings, or a new calibration |
| `REDO` | `False` | detect again on clips already `tracked` |
| `CHECK_EVERY_S`, `MIN_DURATION_S` | `30`, `5` | check image interval; skip clips shorter than this |

Constants for exits and obstructions (`EDGE_FRAC`, `BACK_*`, `OBST_REACH`, `IN_FRONT_TOL`)
are at the top of the stitching section in `tracking_utils.py`.

## 4.0 outputs (`<camera>/detections/`, git-ignored)

- `<clip_id>_tracks.csv`: one row per person per processed frame: frame, time, box, foot
  pixel, 17 keypoints, `ground_x/y`, `in_study_area`, `track_id`, `track_id_raw`, `process_fps`
- `<clip_id>_hue.csv.gz`: clothing colour per detection, for re-stitching without the detector
- `<clip_id>_joins.csv`: one row per join: pieces (`from_raw`, `to_raw`), final `track_id`,
  hidden from `t_end` to `t_start`, distance, colour distance, `reason` (`open` / `exit` /
  `obstruction`), obstruction name
- `<clip_id>_possible_links.csv`: long hides not joined: `from_track` → `to_track`, gap,
  distance, colour distance, `n_competing`, `confidence`
- `<clip_id>_report.txt`, plus check images in `<camera>/checks/<clip_id>/`

## 4.1: why speed is smoothed

At 10 fps, the box-bottom foot point wobbles 1–2 m along the camera's line of sight for a
single frame when feet are hidden. Raw frame-to-frame steps flagged about 4% of all steps as
jumps (1,700–5,900 per clip), almost all of them this wobble. 4.1 now measures speed over
`SPEED_WINDOW_S` (0.5 s) on positions median-smoothed over the same window. A wobble
disappears, but an ID handed to another person is a lasting offset and stays: 0–11 jumps per
clip. A run of fast measurements counts as one jump. `SPEED_WINDOW_S = 0` gives the raw steps.

## Checking joins by eye

The video check above was done with short labelled clips around chosen joins: piece A in
orange, piece B in cyan, obstructions outlined, everyone else in grey with their track ID.
Long hides were cut to two segments with a card in between. These clips show identifiable
people, so they stay in `checks/` (git-ignored).
