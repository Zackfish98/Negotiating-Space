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

> **Worked example:** Columbus Park, Manhattan. Site id `nycmancolumbuspark`, camera position
> `cam01`, filmed 2026-11-23 on a GoPro HERO5 Black (2704×1520, 59.94 fps).

---

## The chain

```
 CAMERA                     FOOTAGE                         BEHAVIORS
 once per position          every clip                      every time a rule changes
┌───────────────────┐    ┌──────────────────────────┐    ┌────────────────────────────┐
│ 2.0 pick points   │    │ 1.0 ingest               │    │ 7.0 apply rules            │
│   + field tape    │───▶│ 4.0 detect → ground →    │───▶│ 8.0 combine → confidence   │
│ 3.0 calibrate     │    │       track              │    │ 9.0 flags → review         │
│ 3.1 study area    │    │ 5.0 features             │    └─────────────▲──────────────┘
│ 3.2 obstructions  │    └────────────▲─────────────┘                  │
└───────────────────┘                 │      6.0 define a behavior ────┘
                                      └──── new features needed ◀──────┘
```

**Steps 1–5 measure. Steps 7–9 interpret.** Step 6 connects them: a behavior definition says
which features it needs (which drives 5.0) and how to read them (which drives 7.0).
Whole numbers are main steps; decimals are smaller scripts that belong to the step before.

| # | Step | Script | How often |
|---|---|---|---|
| 0.0 | Set up | | once per computer |
| 1.0 | **Ingest footage** | `Detection/ingest/1.0_ingest_footage.py` | each recording session |
| 2.0 | **Pick points + field sheet** | `Detection/calibration/2.0_homo_pick_points.py` | once per camera position |
| 3.0 | **Build calibration** | `Detection/calibration/3.0_build_homography.py` | once per camera position |
| 3.1 | Draw study area | `Detection/calibration/3.1_draw_study_area.py` | once per camera position |
| 3.2 | Draw obstructions | `Detection/calibration/3.2_draw_obstructions.py` | once per camera position |
| 4.0 | **Process footage** | `Detection/processing/4.0_process_footage.py` | every clip |
| 4.1 | Check tracks | `Detection/processing/4.1_check_tracks.py` | every clip |
| 5.0 | **Features** | `Detection/features/5.0_features.py` | every clip, and when a feature is added |
| 5.1 | Check features | `Detection/features/5.1_check_features.py` | when a feature is added |
| 6.0 | **Define a behavior** | a `Behaviors/<Name>/` folder | once per behavior and revision |
| 7.0–9.0 | **Apply rules, combine, flag** | `Naming_Behaviors/` *(to build)* | every rule change |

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
   before moving on. Earlier outputs are moved to an `archive/` folder, never overwritten.
5. If an input is missing, it stops and names the step to run first.

Shared code lives in unnumbered helpers (`homography_utils.py`, `tracking_utils.py`,
`feature_registry.py`, …), which are imported, never run.

---

## 0.0 Set up

1. Python 3.11+ in a conda or venv environment, then `pip install -r pyenv_requirements.txt`.
2. ffmpeg (for `ffprobe`): `brew install ffmpeg`.
3. Connect the footage drive and set its location in `Data/Data_Config/paths.yaml`
   (`working_root`, `footage_root`). That file only says where the drives are; each
   script's SETTINGS say which site and camera to work on.
4. YOLO weights download automatically the first time 4.0 runs.

Without the drive you can still run everything from 4.1 on, and re-stitch with 4.0's
`REUSE_DETECTIONS`, as long as the generated files are on your machine.

---

## 1. Camera: once per camera position

### 1.0 Ingest footage

Renames new clips to the project convention, files them on the drive, and adds one row per
clip to `Data/footage_manifest.csv`.

- New site: create `Data/Sites/<site>/site.json` (copy Columbus Park's) and name the camera
  position (`cam01`, …). **If the camera moves, it is a new position id.**
- Copy the camera's files into `<footage_root>/_incoming/`, run with `DRY_RUN = True`, read
  the plan, then run with `DRY_RUN = False`.
- Then fill in by hand what only you know: `weather`, `light`, `holiday_or_event`,
  `intervention_state`, `special_note`, and `split` (`train` / `validation` / `test`, by
  whole clip or day, never by frame).

**Before 4.0, check the footage for camera movement.** 4.0 assumes the camera never moves
within a clip. Scrub the start and end of each session for the camera being set up, bumped,
re-aimed or taken down, and cut those stretches with the clip's `usable_start_s` /
`usable_end_s` (seconds; blank = whole clip). Note what you cut in `special_note`.

> Columbus Park: camera adjusted during the first 12 s of `02aa` (`usable_start_s = 12`),
> taken down from 343 s of `02af` (`usable_end_s = 342`).

### 2.0 Pick points + field sheet

Choose 8–20 points **on the ground** that you can see in the camera view (curb corners,
paving joints, drain corners), spread near and far, left and right, in pairs you can
tape-measure. The script grabs a reference frame and lets you click the points (click,
drag to move, `i j k l` to nudge, `u` undo, `q` save). It writes `field_sheet.pdf` to print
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

> Columbus Park (v8): 17 points, 11 tape measurements, camera 2.74 m high and tilted 23.9°
> down, held-out error **7.1 cm**. Provisional: the lens profile comes from another HERO5,
> and the camera height was fitted rather than measured.

In code, always map pixels through the bundle:

```python
from project_config import load_calibration
from homography_utils import apply_homography
calib = load_calibration("cam01", site="nycmancolumbuspark")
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

*Optional, once per site (4.2):* hand-correct a short sample in CVAT to measure how well
detection and tracking work there. Instructions are written to `<camera>/review/<sample>/README.md`.

### 5.0 Features

Computes every registered feature for every person: speed, path straightness, stops,
dwell time, hip angle, folded legs, height ratio, entering and leaving the study area, and
more. Rules (7.0) choose which to read.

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

> **Columbus Park, `cam01`, clips `02aa`–`02af` (about 50 min):** 1,783 tracks inside the
> study area, 934 of them at least 4 s long; 754 track joins and 72 possible links. 4.1
> finds 0–11 jumps per clip.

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
`rules.json`. Steps 7.0–9.0 pick up every behavior folder automatically.

### 7.0 Apply rules · 8.0 Run behaviors · 9.0 Flags *(to build)*

No footage is touched.

- **7.0** evaluates each `rules.json` against the feature tables: which conditions each person
  meets, in which time windows, and how strongly.
- **8.0** combines rules (and trained models) into one **confidence per behavior, per person,
  per time window**, written to `Naming_Behaviors/Outputs/`. It also draws **map 4**, each
  person coloured by confidence on the shared plan.
- **9.0** collects what needs a person's judgement: low confidence, look-alikes, rules that
  disagree. Reviewing them produces a revised rule version (back to 6.0), not a silent fix.

---

## Maps

All maps of a camera position share one base (`Detection/calibration/plan_maps.py`): the same
extent, 1 m grid, camera view and study area, so they line up side by side.

| Map | Made by | Shows | File |
|---|---|---|---|
| 1 Scene | 3.0, 3.1 | the frame with the ground grid, next to the plan with points and tape measurements | `homography/scene.png` |
| 2 People | 4.1 | every detected foot point, plus density | `checks/<clip_id>/people_plan.png` |
| 3 Movement | 4.1 | all tracks; problems only | `checks/<clip_id>/tracks_plan.png` |
| 4 Behavior | 8.0 *(to build)* | each person coloured by a behavior's confidence | |

---

## Data and privacy

| What | Where | In git? |
|---|---|---|
| Code, behavior definitions, feature registry | `Detection/`, `Behaviors/`, `Naming_Behaviors/` | yes |
| Manifest, site and camera configs, calibration bundles, study areas, obstructions | `Data/` | yes |
| Raw footage | drives (`paths.yaml`) | no |
| Reference frames, field sheets, scene maps, check images | `Data/Sites/<site>/<camera>/…` | **no: people are identifiable** |
| Detections, features, review files, behavior results | `Data/Sites/<site>/<camera>/…`, `Naming_Behaviors/Outputs/` | no (regenerable) |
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
│   └── Sites/<site>/<camera>/ calibration bundle, study area, obstructions, homography inputs
├── Detection/                 steps 1–5: measure
│   ├── ingest/                1.0
│   ├── calibration/           2.0–3.2, homography_utils.py, plan_maps.py
│   ├── processing/            4.0, 4.1, tracking_utils.py, groundbased_tracker.py, TRACKING.md
│   ├── features/              5.0, 5.1, feature_registry.py, body_geometry.py, features.csv
│   └── legacy_wildtrack/      WILDTRACK test-dataset scripts (not in the main flow)
├── Behaviors/<Name>/          6.0: one folder per behavior
├── Naming_Behaviors/          7.0–9.0: interpret
└── Test/                      experiment notebooks (capture settings, tracker comparison)
```

## Status

| Step | State |
|---|---|
| 1.0–3.2 | built; Columbus Park `cam01` calibrated (provisional) |
| 4.0–5.1 | built; Columbus Park `02aa`–`02af` processed |
| 6.0 | behavior folders and rule schema in place; three draft rules |
| 7.0–9.0 | to build |

Detection, tracking and features were first tested against ground truth on WILDTRACK (a
public ETH Zurich plaza dataset); the settings were then chosen on hand-labelled Columbus
Park footage (`Test/capture_settings_test/`).
