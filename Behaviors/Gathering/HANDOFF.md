# Gathering: handoff

You're building **Gathering** (`type: multi_person_rule`): finding groups of people who stay
together for a while. This page covers what data you have, what each column means, and where
your code goes. You don't need the footage drive. All figures below come from the exported data
(`handoff.json`, `export_report.txt`, and the CSVs themselves).

What Gathering means: [description.md](description.md). Clustering within 2.1 m, at a similar
speed, "for a period of time", with body or head orientation toward each other at some point. The
rule itself (`rules.json`) and the full behavioral profile (Obsidian `BP) Gathering`) are written
with Zach through the **Describing Behavior** skill. Thresholds such as how long a group must last
are decided there, not in code.

## Where things are

| What | Where |
|---|---|
| Positions per person per frame, one file per clip | `Data/Sites/nycmancolumbuspark/cam01c/handoff/gathering/<clip_id>_frames.csv.gz` |
| Sitting and standing episodes (7.1), optional | same folder: `…_sitting_v3_episodes.csv`, `…_standing_v2_episodes.csv` |
| Clip list, frame rate, column list | same folder: `handoff.json`, `export_report.txt` |
| Study area (ground, metres): use it for zones | `Data/Sites/nycmancolumbuspark/cam01c/study_area_ground.geojson` |
| Map of the site, with reference points A, B, … and the camera | `Data/Sites/nycmancolumbuspark/cam01c/homography/plan.png` |
| **Your code** | `Naming_Behaviors/7.4_group_behaviors.py`, function `find_groups()` |

**7.4** is a skeleton. It already loads the frame table and episodes, and writes the output files
from what `find_groups()` returns. `find_groups()` is a placeholder that returns no groups, and
nothing in it is decided yet: DBSCAN, zones, or anything else. Its docstring gives the input and
the return format. The output contract (`…_group_frames.csv`, `…_groups.csv` in
`Data/Sites/nycmancolumbuspark/rule_results/`) is in the script's top docstring.

7.4 runs the same on your machine and on Zach's. With `SOURCE = "auto"` it reads the 5.0
feature tables when the `features/` folder exists (Zach's machine). Otherwise it reads this
export (yours). Both produce the same frame table: 857,889 rows and 5,120 people either way.
Set `SITE`, `CAMERA`, `DATE` in SETTINGS and press Run. You need `pandas`
(`pyenv_requirements.txt`); `scikit-learn` too if you use its DBSCAN.

## The data

- **One day:** 2026-12-02, camera position `cam01c`, Columbus Park.
- **Frame rate:** 9.5904 processed frames per second, so one frame is about 0.104 s. The video is
  47.952 fps and every 5th frame was processed.
- **Clock range:** 13:32:20.12 to 14:58:26.29 (about 86 minutes, with the gap before 02aa). 857,889 rows over 36,822 frame
  instants.

| Clip | Clock start | Clock end | Rows | People |
|---|---|---|---|---|
| 01aa | 13:32:20.12 | 13:40:52.51 | 108,906 | 714 |
| 01ab | 13:40:52.60 | 13:49:45.01 | 121,586 | 805 |
| 01ac | 13:49:45.10 | 13:58:37.51 | 118,228 | 808 |
| 01ad | 13:58:37.60 | 14:07:30.01 | 116,565 | 696 |
| 01ae | 14:07:30.10 | 14:16:22.51 | 115,475 | 683 |
| 01af | 14:16:22.60 | 14:25:15.01 | 119,099 | 682 |
| 01ag | 14:25:15.10 | 14:34:07.51 | 127,229 | 594 |
| 01ah | 14:34:07.60 | 14:35:21.11 | 17,757 | 170 |
| 02aa | 14:57:28.10 | 14:58:26.29 | 13,044 | 108 |

01aa to 01ah are chapters of one continuous recording; the camera splits files every ~9 min.
02aa is a separate recording, 22 minutes later. People are linked across chapters, but not across
that gap.

**People per frame** (rows with a position): median 19, mean 19.2, range 5 to 28. With
`uncertainty_m` ≤ 1 m: median 18, range 5 to 26.

**The space is crowded at 2.1 m.** In a sample of frames (every 50th frame, positions with
`uncertainty_m` ≤ 1 m), the median distance to the nearest other person is 1.11 m. 84% of
people have someone within 2.1 m, and 10.7% of all pairs are within 2.1 m. Distance alone will
put most people in a group. Persistence over time, similar speed and facing have to separate
real groups from people who just happen to be near each other.

## Columns

One row per person per processed frame inside the study area. Rows where the person has no
ground position are kept (see below).

| Column | Meaning |
|---|---|
| `person_id` | One person across the day (7.0's day table), e.g. `20261202_cam01c_p00000`. **Use this.** |
| `clip_id` | Which clip (file) the row comes from |
| `track_id` | The tracker's id, unique only **within one clip** (1,596 values recur in other clips). Don't group by it |
| `frame` | Processed frame number within the clip (`round(t_s × 9.5904)`). Same `clip_id` + `frame` means the same instant |
| `t_s` | Seconds from the start of the clip |
| `clock_s` | Seconds since midnight; runs across clips. Use it for time |
| `clock` | `clock_s` as HH:MM:SS.ss |
| `position_x`, `position_y` | **The ground position to use** (metres): 5.0's best point for the person's feet. Blank when `position_source` is `none` |
| `ground_x`, `ground_y` | 4.0's raw box-bottom point, used for tracking; kept for comparison. Same as `position_x/y` for `ankle` and `box` rows; differs (median 0.5 to 0.9 m) for `held`, `held_back` and `proportion` rows. Sometimes filled where `position_x/y` is blank (legs hidden): don't trust it there |
| `sx`, `sy` | `position_x/y` smoothed: centred rolling median over 3 frames |
| `speed` | m/s from the smoothed positions, measured over at least 2 s. Median 0.03, 90th percentile 0.32 |
| `in_stop` | Part of a stop: speed < 0.2 m/s for at least 2 s. 79.3% of positioned rows |
| `moving` | Speed ≥ 0.2 m/s outside a stop. 12.9% of positioned rows. Slow frames too short to be a stop are neither |
| `facing_x`, `facing_y` | Unit vector on the ground (same axes as positions): the way the torso faces, from shoulders and hips. Blank in 13.6% of rows: keypoints missing, or the person side-on or far away (shoulders under 10 px wide) |
| `position_source` | How `position_x/y` was found: `ankle` 73.1%, `box` 5.2%, `held` 2.3%, `proportion` 1.6%, `held_back` 0.4%, `none` 17.4% |
| `uncertainty_m` | Typical placement error in metres for that source at that distance from the camera. Median 0.15. Blank exactly when the position is blank |
| `in_study_area` | Always true: only people inside the study area are exported |
| `legs_hidden` | Legs not visible (e.g. behind a bench or table). 18.8% of rows |
| `cut_off` | The person's box touches the image's bottom edge. 0.1% of rows |
| `kp0` to `kp6` `_x`, `_y`, `_c` | Pose keypoints in **image pixels** (2704 × 1520, raw frame): 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear, 5 left shoulder, 6 right shoulder. `_c` is confidence 0 to 1; 5.0 ignores keypoints below 0.5. Useful for head orientation, which `facing_x/y` doesn't give |

Position sources, from best to worst: `ankle` is the ankle keypoints projected to the ground.
`proportion` is the feet estimated from body proportions. `held` repeats the last measured point
while the person stays still, and `held_back` fills backward the same way. `box` is the bottom
of the bounding box. `none` means no position at all.

### The episode files (optional)

These are 7.1's sitting (v3, 885 episodes) and standing (v2, 1,443 episodes) results. Join them on
`person_id`. `window_start_s` and `window_end_s` are seconds since midnight, the same scale as
`clock_s`. Use rows with `status == "evaluated"` (sitting 740, standing 1,274) and look at
`confidence`. The other statuses are `below_min_duration` and `cannot_evaluate`. These rule
versions are drafts.

## Coordinates

- **Ground positions** are in **local metres** with origin at reference point **A**. +x points
  toward point **B**, and +y is 90° counterclockwise from +x (right-handed, z up). Not
  georeferenced yet. Range in the data: x −7.8 to 14.8, y −4.1 to 20.1.
- **`study_area_ground.geojson`** uses the same frame (its `crs_note` says so), so use it for zones.
- **`obstructions_px.json`** (trees, posts, etc.) is in **image pixels** of the raw frame, not
  ground metres. Don't mix it with positions without projecting it.
- The calibration is version 2 and **provisional**: the lens profile comes from another camera
  of the same model. Positions may shift slightly when it's redone.

## Things to watch for

1. **Use `person_id`, never `track_id`.** `track_id` restarts in every clip. 7.0 joined each
   person's tracks across chapter boundaries into one `person_id` (122 people span two clips or
   more). Within a clip, 4.0 already stitched broken tracks.
2. **A real person can still become several `person_id`s.** Tracking has no re-identification,
   so when someone is lost for long enough they come back as a new id. `person_id`s are short:
   median 1.9 s, 75th percentile 10 s, and only 12.4% last 30 s or more. Some short ones are
   false detections. 1,644 `person_id`s never get a ground position at all. A group's membership
   should tolerate ids ending and new ones starting in the same spot.
3. **Drop rows with blank `position_x/y` before clustering** (17.4% of rows, `position_source ==
   "none"`). Keep them in mind as "person present but not placed". A person dropping out of
   view or behind something shows up as a run of blank rows.
4. **Filter on `uncertainty_m`.** Against a 2.1 m distance, an error of 1 m matters. A cutoff of
   about 1 m keeps 93.7% of positioned rows. Every row above 1 m is a `box` position (median
   1.08 m, up to 3.01 m); `ankle`, `held`, `held_back` and `proportion` stay at 0.53 m or less
   (medians 0.15 to 0.34 m).
5. **`facing_x/y` is often blank** (13.6% of rows). Treat "facing toward each other" as something
   that happens "at some point" during the group (the definition says so), not every frame.
6. **Grouping single frames flickers.** People pass each other all the time (see the 2.1 m
   numbers above). Gathering is defined "for a period of time", so link groups across frames and
   keep only those that last. How long counts is a rule threshold to decide through the
   Describing Behavior skill.

## Output

`find_groups()` returns one row per person per frame they are in a group: `frame` (7.4's
`day_frame`, `round(clock_s × 9.5904)`), `clock`, `group_id`, `person_id`, and optionally
`confidence`. 7.4 checks the columns and writes `…_gathering_v<n>_group_frames.csv`. From
that it builds `…_groups.csv` (start and end clock, duration, members, centroid, confidence),
and also writes a short report. 8.0 (the report tables) doesn't read these files yet.
