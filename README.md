# Negotiating Space

A computer-vision pipeline that measures **where, and how much, behaviors happen in public
space**: traveling through, sitting, standing, gathering. It turns fixed-camera footage of a
plaza into measurements in meters (where each person is, how fast they move, in what
posture), then reads those measurements through **behavior rules** that give each person a
graded confidence for each behavior.

It is the computational skeleton of *Affective Vision*, part of the Emotional Urbanism
research at Columbia GSAPP (Computational Design Practices).

**What it is not.** It does not identify anyone: no faces, no names, no re-identification.
People are anonymous tracks, described only by position, movement, posture and coarse
clothing colour. It also does not decide what a behavior *means*. The people using it define
behaviors (step 6.0), and the pipeline measures and applies those definitions.

> **Worked example:** Columbus Park, Manhattan (site id `nycmancolumbuspark`), filmed on a
> GoPro HERO5 Black from about the same spot on three days. The camera could not be put back
> exactly, so each day is its own camera position with its own calibration:
>
> | Position | Filmed | Footage | Recorded at |
> |---|---|---|---|
> | `cam01a` | 2026-11-23 | 6 clips, about 50 min | 2704×1520, 59.94 fps, Wide |
> | `cam01b` | 2026-11-19 | 3 clips, about 52 min | 1920×1080, 29.97 fps, Linear |
> | `cam01c` | 2026-12-02 | 9 clips, about 64 min | 2704×1520, 47.95 fps, Wide |

---

## The chain

```
 CAMERA                     FOOTAGE                         BEHAVIORS
 once per position          every clip                      every time a rule changes
┌───────────────────┐    ┌──────────────────────────┐    ┌────────────────────────────┐
│ 2.0 pick points   │    │ 1.0 ingest               │    │ 7.0–7.4 references, rules, │
│   + field tape    │───▶│ 4.0 detect → ground →    │───▶│   layered, group behaviors │
│ 8.0 report → confidence    │
│ 3.0 calibrate     │    │       track              │    │ 9.0 flags → review         │
│ 3.1 study area    │    │ 5.0 features             │    └─────────────▲──────────────┘
│ 3.2 obstructions  │    └────────────▲─────────────┘                  │
└───────────────────┘                 │      6.0 define a behavior ────┘
                                      └──── new features needed ◀──────┘
```

**Steps 1–5 measure. Steps 7–9 interpret.** Step 6 connects them: a behavior definition says
which features it needs (which drives 5.0) and how to read them (which drives 7.1).
Whole numbers are main steps; decimals are smaller scripts that belong to the step before.

| # | Step | Script | How often |
|---|---|---|---|
| 0.0 | Set up | | once per computer |
| 1.0 | **Ingest footage** | `Detection/ingest/1.0_ingest_footage.py` | each recording session |
| 2.0 | **Pick points + field sheet** | `Detection/calibration/2.0_homo_pick_points.py` | once per camera position |
| 3.0 | **Build calibration** | `Detection/calibration/3.0_build_homography.py` | once per camera position |
| 3.1 | Draw study area | `Detection/calibration/3.1_draw_study_area.py` | once per camera position |
| 3.2 | Draw obstructions | `Detection/calibration/3.2_draw_obstructions.py` | once per camera position |
| 3.3 | Draw site elements (benches, tables, paths, zones) | `Detection/calibration/3.3_draw_site_elements.py` | once per site; each camera adds what it sees |
| 4.0 | **Process footage** | `Detection/processing/4.0_process_footage.py` | every clip |
| 4.1 | Check tracks | `Detection/processing/4.1_check_tracks.py` | every clip |
| 4.2 | Lift pose to 3D | `Detection/processing/4.2_lift_pose3d.py` | every clip, and after 4.0 re-tracks it |
| 4.3 | Join check clips (by eye) | `Detection/processing/4.3_join_check_clips.py` | after a tracking change |
| 5.0 | **Features** | `Detection/features/5.0_features.py` | every clip, and when a feature is added |
| 5.1 | Check features | `Detection/features/5.1_check_features.py` | when a feature is added |
| 6.0 | **Define a behavior** | a `Behaviors/<Name>/` folder | once per behavior and revision |
| 7.0 | Assemble the day (people across chapters) + build references from features (height map) | `Naming_Behaviors/7.0_assemble_day_and_references.py` | after 4.0 / 5.0, again when clips are added |
| 7.1 | **Apply single rules** | `Naming_Behaviors/7.1_apply_rules.py` | every rule change |
| 7.2 | Build references from behavior results (route map) | `Naming_Behaviors/7.2_build_route_map.py` | once per camera position, after 7.1 on its clips |
| 7.3 | Layered behaviors (behaviors built on behaviors) | `Naming_Behaviors/7.3_layered_behaviors.py` | every rule change |
| 7.4 | Group behaviors (`multi_person_rule`: Gathering) *(skeleton: method to build)* | `Naming_Behaviors/7.4_group_behaviors.py` | every rule change |
| 8.0 | **Build report tables** (every instance, no decisions) | `Naming_Behaviors/8.0_build_report_tables.py` | after 7.1 / 7.3 |
| 8.1 | Behavioral map: where and when, and how much the numbers depend on each choice | `Naming_Behaviors/8.1_behavioral_map.ipynb` | when reviewing |
| 8.2 | Quality: where the pipeline is uncertain, and which step each problem points at | `Naming_Behaviors/8.2_quality.ipynb` | when reviewing |
| 9.0 | **Flag** | `Naming_Behaviors/9.0_flags.py` *(to build)* | every rule change |
| all | Run everything overnight (4.0 → 8.0, camera by camera) | `Naming_Behaviors/run_overnight.py` | after a change that touches many steps |

### Principles

- **Measure once, interpret many times.** Footage is processed once. Changing a rule never
  means re-processing video.
- **Rules are never absolute.** Every result is a graded confidence. Missing features lower
  confidence instead of stopping a rule; unclear cases are flagged for a person to review.
- **Behaviors are defined bottom up**, in the words of whoever uses the pipeline, then
  translated into features and thresholds. There is no fixed vocabulary.
- **When unsure, don't join two people.** A track split in two costs little; two people
  merged into one corrupts every measurement after it.
- **Footage stays off the repo.** The repo holds code, configuration, calibration and
  knowledge *about* footage. Pixels live on drives.

### How every script works

No Terminal needed:

1. Open the script. Its docstring says what it does, what it **reads** and what it **writes**.
2. Edit the **SETTINGS** block below the imports (at least `SITE` and `CAMERA`).
3. Press **Run** (the play button in VS Code).
4. It writes one main file for the next step, a `*_report.txt`, and check images to look at
   before moving on. Earlier outputs are moved to an `archive/` folder, never overwritten (4.0 and 5.0: only with `ARCHIVE_PREVIOUS = True`; off while debugging, re-runs overwrite).
   The long runs (4.0, 5.0) keep the Mac awake until they finish (`KEEP_AWAKE = True`); keep
   it plugged in. 5.0 also takes a list of cameras, e.g. `CAMERA = ["cam01b", "cam01c"]`.
5. If an input is missing, it stops and names the step to run first.

Shared code lives in unnumbered helpers (`homography_utils.py`, `tracking_utils.py`,
`feature_registry.py`, …), which are imported, never run.

---

## 0.0 Set up

Fork the repo and clone your fork; you work in your own fork.

1. Python 3.11+ in a conda or venv environment, then `pip install -r pyenv_requirements.txt`.
2. ffmpeg (for `ffprobe`): `brew install ffmpeg`.
3. Connect the footage drive and set its location in `Data/Data_Config/paths.yaml`
   (`working_root`, `footage_root`, and `ingest_root`, the folder new footage is dropped into). That file only says where the drives are; each
   script's SETTINGS say which site and camera to work on.
   `footage_root` is the folder that **holds** `raw_video/`, not `raw_video` itself: 1.0 files
   clips under `<footage_root>/raw_video/` and `project_config.clip_path` looks for them there, so
   a `footage_root` ending in `/raw_video` points both at `raw_video/raw_video/`.
4. YOLO weights download automatically the first time 4.0 runs.

Without the drive you can still run everything from 4.1 on, and re-stitch with 4.0's
`REUSE_DETECTIONS`, as long as the generated files are on your machine.
`project_config.load_config` only prints a warning when the drive is missing, so 7.x, 8.x and
the notebooks run without it.

---

## 1. Camera: once per camera position

### Joining a site someone already filmed

For teammates who filmed Columbus Park on the same days as `cam01a`–`c`:

- **Reuse the site id `nycmancolumbuspark`**; don't create a new site. Before 1.0, add each
  of your camera positions to `site.json` `cameras` under a new id numbered apart from
  `cam01a`–`c` (`cam02a`, `cam03a`, …), with a `lens_profile` or `lens_mode`.
- **From the day of filming you need:** the real start of each recording (1.0's `START`); the
  camera model, resolution, fps and lens mode, with a matching profile in `Data/Lens_Profiles/`
  (there now: `gopro_hero5black_1080p169_linear`, `gopro_hero5black_2p7k169_medium_60fps`,
  `gopro_hero5black_2p7k169_wide_48fps`, `gopro_hero5black_2p7k169_wide_60fps`); and whether
  the camera moved (each spot is its own id).
- **Calibrate with the same letters on the same ground features as `cam01a`** (its
  `homography/homo_pick_points.json` and the descriptions in its `field_measurements.yaml`), so
  positions share the site frame. Check 3.0's `crs_note` in your bundle: the origin is the first
  picked point and +x points toward the second (`origin = A, +x toward B` for `cam01a`–`c`). If
  that point isn't in your view, your origin differs: check with Zach. Distances that aren't tape
  measurements can be borrowed, as `cam01b` / `cam01c` did (3.0, *a nearby position*).
- **Same dates**, so 7.0 / 8.0 put your results beside `cam01*`. Where views overlap, the same
  person is in both cameras and 8.0 doesn't merge people across cameras: **don't add counts
  across overlapping cameras.**

### Filming: lessons from Columbus Park

- **Mount the camera 4–6 m up and aim it more steeply.** From about 2.5 m at 24–30°, about a
  third of detections in crowds had their legs hidden.
- **Record at native resolution.** In the capture-settings test, 1080p reached a recall of only 0.67.
- **Don't touch the camera while it records** (each move is a new position and a cut).
- **Write down the real start time** of every recording.
- **Plan the tape points** before you go (2.0).

### 1.0 Ingest footage

Renames new clips to the project convention, files them on the drive, and adds one row per
clip to `Data/footage_manifest.csv`.

- New site: create `Data/Sites/<site>/site.json` (copy Columbus Park's) and name the camera
  position (`cam01a`, …). **If the camera moves, or can't be put back exactly, it is a new
  position id** (Columbus Park: `cam01a`, `cam01b`, `cam01c`). Ids are lowercase letters and
  digits only.
- Give the position its lens in `site.json`, before ingesting: a `lens_profile` from
  `Data/Lens_Profiles/` or, until one is chosen, a plain `"lens_mode": "linear"`. 1.0 writes it
  into every manifest row. Resolution, frame rate and device are read from the files.
- Not sure what the camera was set to? A HERO5 doesn't label its lens mode, but its settings
  block does: the last digit is 0 Wide, 1 Medium, 4 Linear (`45 90` = Wide, checked against
  test clips). Record a 2 s clip in each mode to confirm on another camera.
- Copy the camera's files into `ingest_root` (`AffordanceVideos/_incoming`), run with
  `DRY_RUN = True`, read the plan, then run with `DRY_RUN = False`. Clips are filed under
  `<footage_root>/raw_video/` and the incoming folder is left empty. If the camera clock was
  never set, set `START` to the real start of the first recording.
- Then fill in by hand what only you know: `weather`, `light`, `holiday_or_event`,
  `intervention_state`, `special_note`, and `split` (`train` / `validation` / `test`, by
  whole clip or day, never by frame).

**Before 4.0, check the footage for camera movement.** 4.0 assumes the camera never moves
within a clip. Scrub the start and end of each session for the camera being set up, bumped,
re-aimed or taken down, and cut those stretches with the clip's `usable_start_s` /
`usable_end_s` (seconds; blank = whole clip). Note what you cut in `special_note`.

> Columbus Park: camera adjusted during the first 12 s of `02aa` (`usable_start_s = 12`),
> taken down from 343 s of `02af` (`usable_end_s = 342`).
> cam01c: lens covered by a hand 13–19 s into `01aa` and the view ~7 px off before it
> (`usable_start_s = 20`).

### 2.0 Pick points + field sheet

Choose 8–20 points **on the ground** that you can see in the camera view (curb corners,
paving joints, drain corners), spread near and far, left and right, in pairs you can
tape-measure. The script grabs a reference frame and lets you click the points (click,
drag to move, `i j k l` to nudge, `u` undo, `q` save). If people stand on a point, `f` / `b`
step to a frame 30 s later / earlier (`F` / `B`: 5 min) without losing the points; the frame
on screen when you save becomes the reference frame. It writes `field_sheet.pdf` to print
and take to the site, and `field_measurements.yaml`, where you enter the tape distances:

```yaml
measurements:
  - {from: A, to: B, m: 1.75}
```

### 3.0 Build calibration

Fits the camera (height, tilt, roll, lens correction) so the picked points reproduce every
tape measurement. The result is one **calibration bundle**, `<camera>/calibration_master.json`,
that every clip from this camera position reuses.

**Check** `homography/build_report.txt` (held-out error well under 0.5 m, no FLAG lines) and
`homography/scene.png` (the 1 m grid lies flat on the paving). The bundle stays
`provisional` while anything is assumed; the report says what.

**A nearby position without its own tape measurements** can reuse another position's: same
letters on the same ground features, plus the distances that position's calibration gives
between features no tape linked (marked in the yaml as *not tape*).

> Columbus Park:
>
> | Position | Calibration | Points / distances | Camera | Held-out error |
> |---|---|---|---|---|
> | `cam01a` | v8 | 17 / 11 tape | 2.74 m high, tilted 23.9° | **7.1 cm** |
> | `cam01b` | v2 | 10 / 5 tape + 4 from `cam01a` | 2.80 m, 23.1° | **6.4 cm** |
> | `cam01c` | v2 | 15 / 10 tape + 4 from `cam01a` | 2.51 m, 29.8° | **9.8 cm** |
>
> All provisional: the lens profiles come from other HERO5s (Gyroflow's library), and camera
> height was fitted rather than measured. `cam01a` was shot in Wide but fits best with the
> Medium profile; a checkerboard calibration of this camera would replace all three.

In code, always map pixels through the bundle:

```python
from project_config import load_calibration
from homography_utils import apply_homography
calib = load_calibration("cam01a", site="nycmancolumbuspark")
ground_xy = apply_homography(points_px, calib, frame_size=(w, h))
```

### 3.1 Draw study area

The patch of ground being studied. **A person counts when their feet are inside it**, so
trace ground-level edges (curbs, fence bases, paving edges). Writes `study_area_px.json` and
the same outline in meters (`study_area_ground.geojson`).

### 3.2 Draw obstructions

Trace fixed things that hide people (tree trunks, poles, kiosks) as they appear in the image,
from where they meet the ground to above head height. 4.0 uses them to tell *hidden* from
*gone*. Press `h` to show where tracks end and start: clusters on one object are the
obstructions that matter. Writes `obstructions_px.json`.

### 3.3 Draw site elements

The fixed things in the site, as named shapes in meters, so questions can say "near the tables" or
"on the north path". Trace each one where it **meets the ground**, as with the study area: a bench's
footprint, not its seat. Press `n` to close an outline or `l` to finish a line (a path's centre line, an
entrance threshold), type its name, then press the number of its type (`bench`, `table`, `planter`,
`path`, `entrance`, `zone`, `other`: the `TYPES` list in SETTINGS). `Tab` selects a shape, `e` renames
it, `q` saves.

There is **one file per site**, `Data/Sites/<site>/site_elements.geojson`, in the shared site frame.
Every camera position adds to it; a name that is already there asks, in the window, whether to replace
it (a camera that sees it better) or skip. Each element records the camera it was drawn from and the
date. Every plan map draws them (map 1 is redrawn on save), and `report_utils.in_elements` /
`nearest_element` select by them (*The report tables*). The file is committed (no people in it); the
check image, `<camera>/checks/site_elements_<camera>.png`, shows people and is not.

---

## 2. Footage: every clip

### 4.0 Process footage

The heavy step, run once per clip:

1. **Detects** people with YOLOv8-pose (a box and a 17-point skeleton) at 10 frames per second.
2. **Projects** each person's feet into site meters through the calibration bundle, and tags
   them inside or outside the study area.
3. **Tracks** people on the ground plane, then **re-joins broken tracks** by clothing colour,
   using *where* a track broke: in open ground (short gaps, within walking reach), at an
   exit (the frame edge, or walking out of range at the back), or behind an obstruction (only
   with someone coming out of the same one, within 30 s). Longer hides are not joined; they are
   listed as possible links with a confidence.

Full detail, every setting and the video checks behind the defaults are in
[`Detection/processing/TRACKING.md`](Detection/processing/TRACKING.md).

**Writes** to `<camera>/detections/`: `<clip_id>_tracks.csv` (one row per person per frame),
plus a colour file, the list of joins, possible links and a report. After drawing
obstructions or changing a stitching setting, set `REUSE_DETECTIONS = True` to redo tracking
in minutes without the detector.

### 4.1 Check tracks

Confirms tracks are believable before features are computed. Writes a report and two maps
to `checks/<clip_id>/`: **map 2** (where people were) and **map 3** (every track, then
problems only: jumps faster than 3 m/s, joins, short tracks).

**Check** map 3 panel B. Few red jumps; look up the worst ones in the footage at the times
the report lists.

*Optional, once per site (CVAT review):* hand-correct a short sample in CVAT to measure how well
detection and tracking work there. Instructions are written to `<camera>/review/<sample>/README.md`.

### 4.2 Lift pose to 3D

Turns each tracked person's 2D keypoints into a 3D skeleton standing upright on the ground
(MotionBERT-Lite, Apache-2.0), so body angles no longer depend on which way someone faces the
camera. Writes `detections/<clip_id>_pose3d.csv.gz` (17 joints per tracked detection, pelvis at
0, z up, no absolute scale: use angles and ratios) and a report. About 3 minutes per 9-minute
clip on an M2. Tested in `Test/pose3d_test/` (report 2026-12-12): orientation is right, but
single frames scatter ~10°, so features read window or episode medians. 5.0 does not read
these files yet (step 3 of the 3D work: features "3D when available").

**Once per computer:** the model is not in git. Put the MotionBERT code
(github.com/Walter0807/MotionBERT, commit 705d3a9) in `models/motionbert/MotionBERT/` and its
in-the-wild lite checkpoint `FT_MB_lite_MB_ft_h36m_global_lite_best_epoch.bin` (64 MB,
huggingface.co/walterzhu/MotionBERT) in `models/motionbert/`.

**Re-run** a clip (`REDO = True`) whenever 4.0 re-tracks it: track ids change.

### 4.3 Join check clips

Short labelled videos of the riskiest joins of one day, to check by eye after a tracking
change: the longest "stop" joins, the longest held stretches (cut to first and last 10 s), and
the weakest chapter links (lowest confidence, and every link with no distance). Writes
`checks/join_check_<date>/` with one clip per item and `checklist.csv` (fill in `correct`
y/n and `note`). Needs the footage drive; git-ignored (identifiable people).

### 5.0 Features

Computes every registered feature for every person: speed, path straightness, stops,
dwell time, hip angle, folded legs, height ratio, entering and leaving the study area, and
more. Rules (7.1) choose which to read.

Two ground positions:

| Columns | Made by | What it is | Used for |
|---|---|---|---|
| `ground_x/y` | 4.0 | box bottom, on the ground | tracking |
| `position_x/y` | 5.0 | best point: ankles → body proportions → held → box (`position_source`) | every feature |

**Writes** to `<camera>/features/`: `<clip_id>_features_frames.csv` (per person per frame)
and `<clip_id>_features_tracks.csv` (one row per person). Tracks shorter than 4 s keep
empty features.

The **feature registry**, `Detection/features/features.csv`, lists every feature with its
unit, definition and status. A feature is added as `planned` when a behavior needs it,
implemented in `feature_registry.py`, checked with 5.1, then marked `computed`.

### 5.1 Check features

A spot check that the numbers match what people were doing. For each clip it picks extreme
tracks (the slowest mover, the longest stop, the lowest hip angle, …) and draws each with its
path, its values over time and small images of the person. Each stop is also previewed as a
possible Standing or Sitting episode. Output in `checks/<clip_id>/feature_checks/`.

> **Columbus Park, all three positions:**
>
> | | `cam01a` | `cam01b` | `cam01c` |
> |---|---|---|---|
> | Tracks inside the study area / at least 4 s | 1,783 / 934 | 831 / 337 | 4,319 / 1,973 |
> | Track joins / possible links | 754 / 72 | 592 / 91 | 1,111 / 141 |
> | Jumps per clip (4.1) | 0–11 | 1–69 | 6–69 |
> | Typical speed / fastest 5% | 0.40 / 1.24 m/s | 0.56 / 1.50 m/s | 0.33 / 1.29 m/s |
> | Tracks entering / leaving the study area | 48% / 49% | 55% / 59% | 28% / 31% |
>
> `cam01b` was mostly people walking through; `cam01c` twice as busy and mostly people
> staying. Speeds are realistic everywhere. `cam01b` and `cam01c` have 3–4× `cam01a`'s jump
> rate (crowding, borrowed lens profiles, 1080p); their worst jumps haven't been checked in
> the footage yet.

---

## 3. Behaviors: every time a rule changes

### 6.0 Define a behavior

A behavior is defined in plain words first, then translated into a rule that reads features.
Each behavior has a folder:

```
Behaviors/<Name>/
├── config.json       type, status, features_needed, builds_on
├── description.md    the definition in words, version, links
├── rules.json        the rule (rule-based behaviors)
├── annotations.csv   hand-labelled examples (learned behaviors)
└── map.py            optional: how to draw this behavior on the plan
```

- **Types:** `rule` (thresholds on features), `learned` (a trained model),
  `multi_person_rule` (e.g. a group), `composite` (built on other behaviors).
- **Status:** `not_deliberated` → `draft` → `calibrated`.
- **A rule:** each condition names a feature, an operator, a threshold and a `tolerance`, so
  confidence fades near the edge instead of switching off. Conditions are `required` or
  `supporting`. `exclusions` veto a match; `confusions` name look-alike behaviors to flag.
  Features not computed yet go in `needs_features`, and the rule still runs, with capped
  confidence.

Current behaviors: Traveling_Through, Sitting and Standing have draft rules; Strolling,
Running and Gathering are not yet deliberated.

To add one: create the folder with `config.json` and `description.md`; add any missing
feature to `features.csv` and `feature_registry.py`, then re-run 5.0 and 5.1; write
`rules.json`. Steps 7.1–9.0 pick up every behavior folder automatically.

### 7 Behavior layering · 8.0 Report · 9.0 Flags

No footage is touched.

Step 7 runs in order, each script one job:

- **7.0** assembles the day, then builds the references that need only features. GoPro
  chapters split one recording into files and 4.0 tracks each on its own, so 7.0 links people
  across each chapter boundary with 4.0's own rules (`Detection/processing/TRACKING.md`) and
  writes a day table to `Data/Sites/<site>/rule_results/day/` (`person_id` per clip and track,
  clock times, and the chapter links, any of which can be undone). Separate recordings on a day
  are not bridged. Then the **height map**: how tall upright people's shoulders are at each spot
  (the yardstick when someone's legs are hidden). Once per camera position, again when clips are added.
- **7.1** evaluates each `rules.json` against the feature tables: which conditions each person
  meets, in which time windows, and how strongly, **per person per day** (7.0's day table; track
  features recomputed on each person). Writes `<site>_<date>_<camera>_…` files to
  `Data/Sites/<site>/rule_results/`. Layered behaviors (7.3's) and `multi_person_rule` behaviors
  (7.4's) are skipped and listed in the report. Stops with
  "run 7.0 first" if a rule needs the height map and there isn't one.
- **7.2** builds references that need behavior results: the **route map** of
  traveler paths.
- **7.3** layered behaviors: behaviors built on other behaviors' results (BehaviorSwitch: a
  traveler-like approach that switches to Standing or Sitting). Also re-scores Traveling Through
  with the route map.
- **7.4** group behaviors: every behavior whose `config.json` type is `multi_person_rule`
  (Gathering) is about several people together, not one person, so 7.1 skips it. 7.4 loads the
  day's frame table (5.0 positions joined to `person_id` through 7.0's day table, or the committed
  export in `Data/Sites/<site>/<camera>/handoff/gathering/` when the features folder is absent) and
  optionally 7.1's sitting / standing episodes, then calls `find_groups()`, a placeholder: the
  grouping method (DBSCAN, zones, …) is not chosen yet. It writes `…_<behavior>_v<n>_group_frames.csv`
  (frame, clock, group_id, person_id) and `…_groups.csv` (one row per group) to `rule_results/`;
  the contract is in the script's docstring. 8.0 does not read them yet.
  `Naming_Behaviors/export_gathering_handoff.py` writes that export (numbers only; see
  `Behaviors/Gathering/HANDOFF.md`).
- **8.0** builds report tables and makes no decisions: every instance of every behavior (all
  statuses and confidences, counted or not, every flag as fired / unknown / not fired), people
  present, recorded coverage, traveler paths and everyone's movement, in `Data/Sites/<site>/reports/tables/`
  (what each column means: *The report tables*, below).
  **8.1** (behavioral map, map 4) and **8.2** (quality) are notebooks that read only those tables;
  every filter, threshold and time interval is a setting there, counted through
  `Naming_Behaviors/report_utils.py`. Dry run 2026-12-02: no defaults chosen yet
  (`reports/section8_dry_run_<date>.md`).

  **Sharing results and asking your own questions.** The tables are committed: teammates get
  `Data/Sites/<site>/reports/tables/` (with `build_report.txt` and `movement.csv.gz`) and each
  camera's `<camera>/route_map/` by syncing the repo, with no copying. That is all 8.1 / 8.2 need:
  the plan base comes from the committed
  calibration, study area and site elements. Every question lives in `Asking Questions/`, one
  folder per question (not per person): ask it with Claude Code through `ASK_A_QUESTION.md` (a card
  is filed in `question_cards/`), or copy 8.1 into `notebooks/<question>/` and set it to strict first
  (see that folder's `README.md`). Results change when a new set of tables arrives; the `rule_version` column says
  which rule scored each row.
- **9.0** collects what needs a person's judgement: low confidence, look-alikes, rules that
  disagree. Reviewing them produces a revised rule version (back to 6.0), not a silent fix.

### The report tables

One folder, `Data/Sites/<site>/reports/tables/`, rebuilt by every 8.0 run. Throughout: **times** are
seconds since midnight of `date` (`start_s`, `end_s`, `t_s`), with clock strings beside them;
**positions** (`x`, `y`) are meters in the site frame (the calibration's `crs_note`: origin at point A,
+x toward B, for Columbus Park). `counted` = 7.0 counts the person: they had a trusted or held ground
position at least once. `image_only` = never placed on the ground, only seen in the image (often a
fragment of someone hidden behind someone else). In these tables one is the opposite of the other.

**`instances.csv`**: one row per instance of a behavior, all of them (every status and confidence).
What an instance is, and where its `x`, `y` comes from:

| Behavior | Instance | `x`, `y` |
|---|---|---|
| Sitting, Standing (and any episode rule) | `episode`: a run of windows that meet the rule | median of the person's ground position over the episode |
| Traveling Through | `person`: the whole person | median over the whole person, roughly the middle of the path (`paths.csv.gz` has all of it) |
| BehaviorSwitch | `stop`: one stop, possibly several postures | median of the stop's sitting / standing episodes |

| Column | Meaning |
|---|---|
| `instance_id` | `<yyyymmdd>_<camera>_<behavior>_v<version>_<n>`: a running number after sorting (see below) |
| `site`, `date`, `camera` | where and which day |
| `recording_id`, `clip_id` | the recording, and the clip the instance starts in |
| `behavior`, `rule_version`, `instance_type` | which rule scored it; `episode`, `person` or `stop` |
| `person_id` | 7.0's person, `<yyyymmdd>_<camera>_p<n>`, unique within one date and camera |
| `track_id` | 7.1's number for that person on that day (not 4.0's track: that is in `presence.csv`) |
| `counted`, `image_only` | as above |
| `start_s`, `end_s`, `start_clock`, `end_clock`, `duration_s` | when (s since midnight; clock; length in s) |
| `x`, `y` | m, site frame (table above) |
| `confidence` | 0–1; empty when the rule could not score it |
| `status` | `evaluated` (scored), `excluded` (an exclusion fired: confidence 0), `cannot_evaluate` (a required feature unknown), `below_min_duration` (shorter than the rule's minimum), `too_short` (a person shorter than the rule's `min_track_s`: not scored), `too_short_to_measure` (BehaviorSwitch: approach too short to measure) |
| `route` | `primary`, or `fallback:<feature>` when a condition's fallback stood in |
| `partial`, `missing_features` | a feature was unknown (counted as 0.5 if supporting); which ones, `;`-separated |
| `excluded_by` | the exclusion that fired |
| `censored_start`, `censored_end` | the instance starts / ends within 1 s (`CENSOR_TOL_S`) of the edge of recorded coverage (recording start or end, a usable-range cut, a clip not processed), so it may have begun earlier or gone on later; chapter joins are not edges |
| `edge_before_s`, `edge_after_s` | s from the instance to those edges, to choose another tolerance |
| `posture_sequence`, `switched_to`, `outcome`, `stop_duration`, `approach_s` | BehaviorSwitch only: e.g. `sitting>standing`; first posture; `paused` / `ended` / `unclear`; stop length (s); approach length (s) |
| `routed_source` | Traveling Through: `routed_tracks` (re-scored with the route map) or `tracks` |
| `value__route_similarity`, `value__speed_median` | 0–1; m/s (Traveling Through, BehaviorSwitch) |
| `source_file` | the 7.1 / 7.3 file it came from |

**`flags.csv`**: one row per instance × flag or confusion named in that behavior's `rules.json`:
`instance_id`, `behavior`, `name`, `type` (`flag` / `confusion`), `state` (`fired`, `not_fired`, or
`unknown`: the rule couldn't check it, because a feature is missing, the text didn't parse, or the
instance is `too_short`), `kind` (`finding`, `check`, `quality` from `report_flag_kinds.csv`, else `unsorted`).

**`presence.csv`**: one row per person span, i.e. one 4.0 track of a person in one clip: `person_id`,
`date`, `camera`, `clip_id`, `track_id` (4.0's track in that clip), `start_s`, `end_s`, `counted`,
`image_only`, `position_quality_trusted` / `_held` / `_estimated` (share of the person's detections
with that kind of ground position, 0–1).

**`coverage.csv`**: one row per clip in the manifest: `date`, `camera`, `recording_id`, `clip_id`,
`chapter`, `start_s` / `end_s` and clocks (the usable range), `duration_s` (usable length, s),
`processed` (tracked by 4.0). Use it for minutes recorded per interval.

**`paths.csv.gz`**: Traveling Through instances only, one row per instance per second: `instance_id`,
`person_id`, `t_s` (the second), `x`, `y` (median that second), `position_source` (most common 5.0 source:
`ankle`, `proportion`, `held`, `held_back`, `box`, or `none` when there was no point that second).

**`movement.csv.gz`**: everyone, not only travelers: one row per person per second (`PATH_STEP_S`):
`date`, `camera`, `person_id`, `clip_id`, `track_id` (4.0's), `t_s`, `clock`, `x`, `y` (median that
second), `position_source`, `counted`, `image_only`, `in_study_area`. Only seconds with a ground
position: people never placed on the ground have no rows, nor do people 5.0 never saw inside the study
area (5.0 keeps only frames inside it, so `in_study_area` is always True here). `build_report.txt`
counts both per camera-day, with each camera-day's size (flagged over 50 MB, never shrunk).

**`instance_id` and `person_id` are not stable from one set of tables to the next.** `instance_id` is a
running number after sorting; `person_id` changes whenever tracking changes (a re-run of 4.0 or 7.0).
Analyses compare counts and maps, never ids.

**Selecting by site element** (3.3): `report_utils.in_elements(df, site, names=…, types=…, buffer_m=…)`
keeps the rows of `instances` or `movement` inside (or within `buffer_m` of) the chosen elements, e.g.
`types=["bench"], buffer_m=0.5`; `report_utils.nearest_element(df, site)` adds each row's nearest
element and its distance in meters.

**Adding clip context.** Weather, light, events and interventions are per clip in
`Data/footage_manifest.csv` (committed), so join them by `clip_id`:

```python
import pandas as pd
I = pd.read_csv("Data/Sites/nycmancolumbuspark/reports/tables/instances.csv")
M = pd.read_csv("Data/footage_manifest.csv", usecols=["clip_id", "weather", "light", "holiday_or_event", "intervention_state", "special_note"])
I = I.merge(M, on="clip_id", how="left")
```

> Columbus Park: `weather`, `light`, `holiday_or_event`, `intervention_state` and `split` are blank for
> all 21 clips; `special_note` is filled for the 3 clips with a cut (`usable_start_s` / `usable_end_s`).
> Filled from the files and ingest: `date`, `start_time`, `duration_s`, `fps`, `resolution`, `lens_mode`,
> `recording_id`, `chapter`. Fill the blanks by hand (1.0) before relying on them.

### Running everything overnight

`Naming_Behaviors/run_overnight.py` runs the chain camera by camera, unattended: 4.0 (new clips,
then re-tracking every tracked clip), 4.1, 4.2, 5.0, 5.1, 7.0–7.3, then 8.0 over every camera.
Each step is the script itself, run in its own process with its SETTINGS set from here; a clip that
fails is logged and the next one runs. Connect the drive, plug the Mac in, then:

1. Set `SITE`, and list the positions in `CAMERAS`, in the order to run them. Each entry is a dict:
   - `camera`: the position id
   - `date`: the recording day (for 9.0 / 9.2)
   - `FILL_START_TIMES`: fill the manifest's missing `start_time` from each MP4's creation time
     (the manifest is backed up first)
   - `DETECT_UNTRACKED`: run 4.0's detector on clips not yet tracked (needs the footage drive)
   - `REVIEW_BATCH`: write a 9.0 review batch on that camera's final tracking
   - `CVAT_SAMPLES`: write 9.2 CVAT samples (needs the footage drive)
2. Run once with `DRY_RUN = True`: it prints the plan, start-time estimates and counts and runs
   nothing. Then set `DRY_RUN = False` and run. (`START_AT_7 = True` skips 4.0–5.1 when tracks and
   features are current.)
3. In the morning open `Data/Sites/<site>/reports/overnight_<date>.md`: the checklist at its top
   says what to do next. Everything every step printed is in `overnight_<date>.log` beside it.

`FILL_START_TIMES` and `ANCHOR_CLIP` are Columbus Park-specific (the GoPro clock was never set, so
`cam01a`'s start times are estimated from `cam01c`'s). Teammates set `START` at ingest (1.0) and
keep `FILL_START_TIMES` False.

---

## Maps

All maps of a camera position share one base (`Detection/calibration/plan_maps.py`): the same
extent, 1 m grid, camera view, study area and site elements (3.3), so they line up side by side.

| Map | Made by | Shows | File |
|---|---|---|---|
| 1 Scene | 3.0, 3.1 | the frame with the ground grid, next to the plan with points and tape measurements | `homography/scene.png` |
| 2 People | 4.1 | every detected foot point, plus density | `checks/<clip_id>/people_plan.png` |
| 3 Movement | 4.1 | all tracks; problems only | `checks/<clip_id>/tracks_plan.png` |
| 4 Behavior | 8.1 (from 8.0's tables) | each instance coloured by confidence (or hexbin), per behavior and per time interval; everyone's movement per interval (`movement.csv.gz`) and a sample of whole paths; traveler paths over the route map | `Naming_Behaviors/8.1_behavioral_map.ipynb` |

---

## Data and privacy

| What | Where | In git? |
|---|---|---|
| Code, behavior definitions, feature registry | `Detection/`, `Behaviors/`, `Naming_Behaviors/` | yes |
| Manifest, site and camera configs, calibration bundles, study areas, obstructions | `Data/` | yes |
| Raw footage | drives (`paths.yaml`) | no |
| Reference frames, field sheets, scene maps, check images | `Data/Sites/<site>/<camera>/…` | **no: people are identifiable** |
| Detections, features, review files, behavior results | `Data/Sites/<site>/<camera>/…`, `Naming_Behaviors/Outputs/` | no (regenerable) |
| Handoff exports: positions per person per frame, numbers only (no images, no appearance) | `Data/Sites/<site>/<camera>/handoff/` | yes, each file under 50 MB |
| Report tables (8.0) and route maps (7.2): numbers only | `Data/Sites/<site>/reports/tables/`, `Data/Sites/<site>/<camera>/route_map/` | yes, each file under 50 MB (the rest of `reports/` stays local) |
| YOLO weights (`*.pt`) | repo root | no (downloaded by name) |

`.gitignore` enforces this; `COMMIT_NOTES.md` has the full list. Notebook outputs can
contain images of people: clear them before committing.

## Repo map

```
Negotiating-Space/
├── project_config.py          load_config(site, camera), load_calibration(), clip_path()
├── pyenv_requirements.txt
├── Data/
│   ├── README.md              drives, manifest fields, calibration in depth
│   ├── footage_manifest.csv   one row per clip
│   ├── Data_Config/paths.yaml where the drives are
│   ├── Lens_Profiles/         per device + lens mode + resolution
│   └── Sites/<site>/          site.json, site_elements.geojson (3.3); <camera>/: calibration bundle, study area, obstructions, homography inputs
├── Detection/                 steps 1–5: measure
│   ├── ingest/                1.0
│   ├── calibration/           2.0–3.3, homography_utils.py, plan_maps.py
│   ├── processing/            4.0–4.3, tracking_utils.py, groundbased_tracker.py, pose3d_lift.py, TRACKING.md
│   ├── features/              5.0, 5.1, feature_registry.py, body_geometry.py, features.csv
│   └── legacy_wildtrack/      WILDTRACK test-dataset scripts (not in the main flow)
├── Behaviors/<Name>/          6.0: one folder per behavior
├── Naming_Behaviors/          7.0–9.0: interpret (7.0 day + height map, 7.1 rules, 7.2 route map, 7.3 layered, 7.4 groups; rule_engine.py, day_assembly.py)
│   └── run_overnight.py       the whole chain, camera by camera, with a morning report
├── Asking Questions/          one folder per question: ASK_A_QUESTION.md, question_cards/, notebooks/<question>/
├── models/motionbert/         4.2's 3D lifter (git-ignored; README 4.2)
└── Test/                      experiment notebooks (capture settings, tracker comparison, 3D pose lift)
```

## Status

| Step | State |
|---|---|
| 1.0–3.2 | built; Columbus Park `cam01a`, `cam01b`, `cam01c` calibrated (provisional) |
| 3.3 | built; Columbus Park's elements not drawn yet |
| 4.0–5.1 | built; all Columbus Park footage processed (18 clips, about 2 h 45 min) |
| 6.0 | behavior folders and rule schema in place; three draft rules |
| 7.0–7.3 | built; run on all of `cam01c` |
| 7.4 | skeleton (loading and output contract); Gathering's method to build |
| 8.0–8.2 | built (dry run, no defaults chosen); run on `cam01c` 2026-12-02 |
| 9.0 | to build |
| `run_overnight.py` | built; runs 4.0 → 8.0 for `cam01a`, `cam01b`, `cam01c` |
| `Asking Questions/` | folder, rules and `ASK_A_QUESTION.md` in place; no questions yet |

Detection, tracking and features were first tested against ground truth on WILDTRACK (a
public ETH Zurich plaza dataset); the settings were then chosen on hand-labelled Columbus
Park footage (`Test/capture_settings_test/`).
