# Tracking in depth (4.0 and 4.1)

The README gives the short version. This file explains how 4.0 follows people, how broken
tracks are re-joined, every setting, and the video checks behind the defaults.

## What 4.0 does, per clip

1. **Detects** people with YOLOv8-pose on every n-th frame (`PROCESS_FPS`): a box and a
   17-point skeleton per person.
2. **Projects to the ground** with the one foot-point definition shared with 5.0
   (`body_geometry.foot_point`): the confident ankle midpoint plus the camera's ankle-to-ground
   gap (learned from the clip's detections), else the box bottom, **unless the pose shows the body
   cut off** (a confident shoulder or hip but no confident knee or ankle: legs behind a bench back,
   a table, a planter, or another person). Then the box ends at whatever hides the legs, its bottom
   is not the floor, and the detection is **untrusted**: no ground point. `ground_source` records
   ankle / box / untrusted / estimated (below). Far people whose pose fails entirely keep the box. The point is mapped
   into site meters (`ground_x`, `ground_y`) and tagged inside or outside the study area
   (`in_study_area`; untrusted rows are tagged by their held point, else their box bottom).
3. **Tracks** people on the ground plane with the **GroundBased** tracker (a Kalman filter in
   meters, with each detection's uncertainty growing with distance from the camera). Where distance
   fails, **multi-cue matching**: an untrusted detection never moves a track; it can only continue a
   track whose last box it overlaps (`HELD_IOU_MIN`, or `HELD_IOU_NO_HUE` when colours can't be
   compared) with matching clothing hue (`HELD_HUE_MAX`). The track then **holds its last trusted
   position** (`position_held = True`) and stays alive while it keeps matching, so a seated person
   isn't dropped after `max_age`. When the person walks on and their legs reappear away from the
   held point, overlap re-finds them and the track restarts at the new trusted point. Someone hidden
   from the start gets an image-only track (no ground position) that takes a position from the first
   trusted detection overlapping it (`START_UNTRUSTED_TRACKS`). **Holds stick to one person**: a
   held track continues only with a detection it clearly owns, whose overlap with the track's last
   box beats its overlap with every other live track's box by `HELD_IOU_MARGIN`, and whose hue is
   closer to this track than to that neighbour's. Otherwise the held track waits, and can end; it
   never jumps to the person sitting next to it.
4. **Estimates** a ground point for untrusted detections (`ESTIMATE_GROUND`), below. Written
   to `est_x` / `est_y` / `est_sigma_m` only, never `ground_x/y`: too rough to place anyone, but
   used to re-join two pieces of one person (below). Not used for tracking or counting.
5. **Stitches** broken tracks back together by clothing colour (below), so each person keeps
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
| moving, and the next piece starts **still** (or still, and the next starts moving) | sat down or got up, and the tracker lost them at that moment | a **stop** join: within `STITCH_MAX_GAP_S`, walking reach measured between the pieces' last / first **trusted** ground points (not the jumped box point), clothing hue; neither end at an exit |
| **stationary** (held, or slower than 0.2 m/s over its last 5 s), and the next piece starts stationary on the **same spot** | a sitter fully covered by passers-by for longer than 5 s | a **same_spot** join: last and first trusted-or-held points within `SAME_SPOT_MAX_M` (0.6 m, Sitting's "a couple of feet") and `SAME_SPOT_MAX_GAP_S` (30 s, as obstructions), clothing hue; neither at an exit. If either piece has two such candidates, neither is joined: they go to the possible links as `same_spot (ambiguous)` |
| still **in the image** with no ground position, and the next piece starts still in the same place in the image | someone hidden behind people the whole time (only head and shoulders seen), covered for a moment | a **same_spot_image** join (`SAME_SPOT_IMAGE`): end and start boxes overlapping ≥ `SAME_SPOT_IMAGE_IOU` (0.5), within 30 s, clothing hue, neither at an exit; each piece takes its nearest candidate in time and only mutual pairs join; a second candidate within 2 s = ambiguous, not joined |
| in open ground, either end placed only by an **estimated** point | hidden behind people | an open / exit join on the estimated points with the plain reach rule (`ESTIMATED_WIDEN_SIGMA` 0), never more than `ESTIMATED_MAX_M` (2.5 m) apart; marked `estimated` in the joins |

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
- **Estimated points (people hidden behind people).** About a quarter of detections are untrusted,
  most of them with another person's box over their lower body: the camera, 2.5 m up and 24–30°
  down, sees their head and shoulders over the person in front. Their distance comes from their
  apparent size: per clip, the shoulder width (front-on only) and ear-to-ear width in pixels are
  fitted against the range of the detections whose ankles are seen
  (`body_geometry.SizeDistanceFit`; swappable for a 3D-skeleton estimator). The ground point lies
  on the line of sight through the shoulders at that range, at least 0.3 m behind any trusted
  person whose box covers their lower body (clamped there, or dropped if that is more than 3 σ
  away), with an uncertainty from the fit's residuals that grows with distance. **Validation
  2026-12-12** (ankle detections with the legs hidden on purpose, fit and test on alternate 30-s
  blocks, all of cam01c): median error 2.2–3.0 m, p90 5.3–9.7 m per clip; within 10 m of the
  camera median ~1.9–2.4 m. Shoulder width mostly measures which way someone faces from this
  height; combining cues (torso length, all head points), 5-s medians and the 3D skeleton (check G
  in `Test/pose3d_test/`, best p90 3.6 m within 10 m) did not help. So they never place anyone.
  But their error is mostly per person, so two pieces of one person seconds apart agree: in Zach's
  checks every join on estimated points up to 2.1 m apart was right (16), every one from 4.1 m wrong
  (4), all of the wrong ones allowed only by widening the reach or by the reach of a 3.5-s gap. Hence
  the plain reach rule with a 2.5 m cap (`ESTIMATED_IN_STITCHING`, `ESTIMATED_WIDEN_SIGMA = 0`,
  `ESTIMATED_MAX_M`). With it off, 4.0 lists the joins it would add in
  `<clip_id>_joins_if_estimated.csv` for checking by eye (4.3).
- **When unsure, don't join.** A missed join splits one person into two tracks and costs
  little. A wrong join merges two people and corrupts every feature after it.

### Evidence behind the defaults (Columbus Park, labelled clips checked by eye)

| Check | Rule at the time | Result | Change |
|---|---|---|---|
| 11 longest joins, 02aa / 02ab | colour only, 2.5 m/s + 2 m reach | 10 wrong: the person was hidden by a tree or another person and reappeared nearby under a new ID, while someone farther away in similar clothes was joined instead | distance penalty, 1.8 m/s + 1 m, obstructions, frame edges |
| 11 joins after obstructions | as above, hides up to 10 min | hidden 22 s: right; all 6 hidden 248–394 s: wrong. Open-ground joins of 5–8 m: 2 right, 2 wrong | longest hide 60 s; walking reach 1.5 m/s (keeps exactly the right ones; small sample) |
| 6 joins hidden 44–57 s + 2 questions | 60 s | 52 s right; 53 s, 57 s and the three 02aa joins wrong. In 02aa, people leaving at the back were joined to newcomers there | longest hide 30 s, longer hides kept only as possible links; the back counts as an exit |
| Zach, by eye: 10 longest stop joins, 10 longest held stretches, 30 weakest chapter links (cam01c, 2026-12-12) | shared foot point, multi-cue matching, stop join, chapter links | stop joins 9/10 right (01ad track 380 joined the sitter beside it instead of 393, 3.1 m); held stretches 10/10 right as holds, but one (01ag track 1038) switched between two people sitting side by side; chapter links 30/30 right, including the 22 overlap links with no distance. People seen in several clips were split into several people inside chapters (the all-day sitter: 8), because long sitters are fully covered by passers-by for more than 5 s | same-spot rejoin (`SAME_SPOT_MAX_M`, `SAME_SPOT_MAX_GAP_S`); held exclusivity (`HELD_IOU_MARGIN`); estimated points written but not used (validation above) |
| Zach, by eye: 10 longest same-spot joins, 10 what-if joins on estimated points (widened reach), the re-held 01ag track (2026-12-12) | same-spot rejoin, held exclusivity 0.15 | same-spot 10/10 right (one "person" was a piece of rubbish); the held track stayed on one person; estimated: 7 right (0–1.7 m apart), 3 wrong (4.1–9.2 m, allowed only by the widening) | estimated points kept, plain reach rule |
| Zach, by eye: 10 longest image same-spot joins, 10 joins made on estimated points (plain reach), trial run (2026-12-12) | + image same-spot, estimated points in stitching | image same-spot 9/10 right (wrong: a standing person leaned over the sitter; one hard to tell); estimated 9/10 right (wrong: 6.0 m apart, a different person beside them) | image same-spot on; estimated joins capped at 2.5 m |
| Zach, by eye: hue clips, box-height guard refusals, dropped duplicates, the swap regressions under a box-only gate (join_check_2026-12-12_hue / _swap / _boxgate) | swap gate (`SWAP_HUE_MAX` 0.35, head continuity), same-spot hue 0.35, box-height guard, duplicate dropping | hue clips 20/20 right; box-height guard 1.7: 8/8 refusals were the same person (ratios 1.30–1.66); dropped duplicates 2/3 wrong (a seated person inside a standing person's box); the box-only gate fixed the bench swaps (regressions 01–04, 06), no wrong joins seen | same-spot hue 0.35, guard 1.7, `DROP_DUPLICATES` off, `GATE_BOX_ONLY` on, `GATE_WAIT_HOLDS` on |

Result on the six Columbus clips (about 50 min): 754 joins (473 open ground, 228 behind an
obstruction, 53 at exits) and 72 possible links. Every obstruction join is under 30 s.

## Across chapters: 7.0 assembles the day

GoPro chapters split one continuous recording into files, and 4.0 tracks each file on its own.
7.0 links people across each boundary of a recording with these same rules
(`tracking_utils.link_chapters`): pieces present in the last 2 s of chapter N and the first 2 s of
chapter N+1, walking reach between their trusted ground points (or, where either has none, the
tracker's box-overlap rule) and clothing hue, one-to-one. Separate recordings on the same day are
not bridged. The day table gives every (clip, track) a `person_id`; `track_id` stays per clip, and
any link can be undone (`_chapter_links_rejected.csv`). 7.1-7.3 score per person per day.

**Keep but don't count.** Every person stays in the day table, with `counted` (True if they ever
had a trusted or held ground position; estimated-only people count only with 7.0's
`COUNT_ESTIMATED`), `image_only` (never a trusted or held position: mostly pieces of people hidden
behind people that could not be stitched), and `position_quality_trusted / _held / _estimated` (the
share of their detections of each kind). 7.1 / 7.3 still score everyone; every result row carries
`counted`, and 8.0 counts counted people only, so fragments don't inflate headcounts.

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
| `HELD_IOU_MIN`, `HELD_HUE_MAX`, `HELD_IOU_NO_HUE` | `0.5`, `0.20`, `0.7` | multi-cue matching of untrusted detections: box overlap with the track's last box, and clothing hue; err toward not matching |
| `START_UNTRUSTED_TRACKS` | `True` | someone hidden from the start still gets an (image-only) track |
| `HELD_IOU_MARGIN` | `0.15` | held exclusivity: a held track's overlap with a detection must beat every other live track's by this much (and its hue be closer than that neighbour's). `None` = off. 0.05–0.15 and off changed Zach's 11 test groups by at most 2 person ids; most refusals are near-ties of overlap |
| `SWAP_HUE_MAX`, `GATE_BOX_ONLY`, `GATE_WAIT_HOLDS` | `0.35`, `True`, `True` | swap gate: a track doesn't take a box-bottom detection whose clothing is farther than 0.35 from its own when a nearby track fits it better; it waits instead, and those waits don't age it |
| `DROP_DUPLICATES` | `False` | drop a smaller second detection on the same person (off: 2 of 3 checked were different people) |
| `SAME_SPOT_IMAGE_TAU`, `SAME_SPOT_BOX_RATIO` | `0.35`, `1.7` | same-spot joins: looser hue limit (a sitter's torso is covered differently in each piece), and box heights within this ratio |
| `SAME_SPOT_MAX_M`, `SAME_SPOT_MAX_GAP_S` | `0.6`, `30` | same-spot rejoin of stationary pieces: Sitting's "a couple of feet", and the obstruction limit |
| `ESTIMATE_GROUND` | `True` | write estimated ground points for untrusted detections (`est_x` / `est_y` / `est_sigma_m`), with the size-distance fit and its validation in the report |
| `SAME_SPOT_IMAGE`, `SAME_SPOT_IMAGE_IOU` | `True`, `0.5` | same-spot rejoin in the image, for pieces with no ground position |
| `ESTIMATED_IN_STITCHING`, `ESTIMATED_WIDEN_SIGMA`, `ESTIMATED_MAX_M` | `True`, `0`, `2.5` | open / exit joins may use estimated points: plain reach rule, at most 2.5 m apart |
| `REUSE_DETECTIONS` | `False` | `True`: redo ground points, tracking and stitching from saved detections, without the detector (seconds to minutes per clip; works without the footage drive once `_hue.csv.gz` exists). Use after drawing obstructions, changing these settings, or a new calibration |
| `REDO` | `False` | detect again on clips already `tracked` |
| `CHECK_EVERY_S`, `MIN_DURATION_S` | `30`, `5` | check image interval; skip clips shorter than this |

Constants for exits and obstructions (`EDGE_FRAC`, `BACK_*`, `OBST_REACH`, `IN_FRONT_TOL`)
are at the top of the stitching section in `tracking_utils.py`.

## 4.0 outputs (`<camera>/detections/`, git-ignored)

- `<clip_id>_tracks.csv`: one row per person per processed frame: frame, time, box, foot
  pixel, 17 keypoints, `ground_x/y` (trusted or held points only), `ground_source` (ankle / box /
  untrusted / estimated), `est_x/y` and `est_sigma_m` (estimated points, kept apart), `position_held`,
  `in_study_area`, `track_id`, `track_id_raw`, `process_fps`
- `<clip_id>_hue.csv.gz`: clothing colour per detection, for re-stitching without the detector
- `<clip_id>_joins.csv`: one row per join: pieces (`from_raw`, `to_raw`), final `track_id`,
  hidden from `t_end` to `t_start`, distance, colour distance, `reason` (`open` / `exit` /
  `obstruction` / `stop` / `same_spot`), obstruction name, `estimated` (an estimated point was used)
- `<clip_id>_joins_if_estimated.csv`: joins the estimated points would add while
  `ESTIMATED_IN_STITCHING = False` (not made; for checking by eye)
- `<clip_id>_possible_links.csv`: long hides and ambiguous same-spot pairs, not joined:
  `from_track` → `to_track`, gap, distance, colour distance, `n_competing`, `confidence`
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
people, so they stay in `checks/` (git-ignored). `4.3_join_check_clips.py` remakes them for one
day (stop joins, held stretches, chapter links) with a `checklist.csv` to fill in.
