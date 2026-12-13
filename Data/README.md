# Data & Calibration — Negotiating Space

How footage is stored, described and calibrated before any detection runs.
This README covers **prep work only**: drives, paths, the footage manifest, and
turning a camera view into site-plan meters (homography + camera position).

See the top-level `README.md` for the whole pipeline (steps 0.0 to 9.0). This file goes
deeper on steps 1.0 (ingest), 2.0 / 3.0 / 3.1 (calibration and study area).

---

## 1. Where things live

| What | Where | In git? |
|---|---|---|
| Raw footage (all of it) | **Master SSD**, stays at home, backed up to cloud | No |
| Footage being worked on now | **Working SSD / flash drive**, copies only | No |
| Code, configs, manifest, calibration points | This repo | Yes |
| Calibration bundle and study area (`calibration_master.json`, `study_area_px.json`, `study_area_ground.geojson`) | `Data/Sites/<site>/<camera>/` | Yes |
| Calibration inputs and reports (`homography/`: picked points, `field_measurements.yaml`, `build_report.txt`, `plan.png`) | `Data/Sites/<site>/<camera>/homography/` | Yes (frames and images showing people: no) |
| Detection data and check images, per camera | `Data/Sites/<site>/<camera>/detections/` and `checks/` | No (regenerated) |
| Final outputs (behavior results) | `Naming_Behaviors/Outputs/` | No (regenerated) |
| YOLO weights (`*.pt`) | Repo root, ignored | No (Ultralytics downloads by name) |

**Rules**
- The working drive only ever holds **copies**. If it dies, nothing is lost.
- Never edit or rename footage on the working drive. Rename on the master, then re-copy.
- Anything *about* footage (metadata, which clips trained a model) lives in **this repo**,
  not on either drive. The drives hold pixels; the repo holds knowledge.

### Paths: `Data/Data_Config/paths.yaml`
This file only says **where the drives are**. Which site and camera a script works on is
set in that script's SETTINGS block (`SITE`, `CAMERA`), and `project_config.py` resolves the
rest (`load_config(site, camera)`).

```yaml
archive_root: ""                                                    # master copy of all footage
working_root: "/Volumes/Backup Drive/GSAPP Flash"                   # the drive site.json paths are relative to
footage_root: "/Volumes/Backup Drive/GSAPP Flash/AffordanceVideos"  # where ingested footage is filed (raw_video/)
```

Site settings (CRS, footage folder, cameras and their lens profiles) live in
`Data/Sites/<site>/site.json`:

```json
{
  "site": "nycmancolumbuspark",
  "crs": "local",
  "dataset_root": "AffordanceVideos/raw_video/nycmancolumbuspark",
  "cameras": {
    "cam01a": {"lens_profile": "gopro_hero5black_2p7k169_medium_60fps.json"}
  }
}
```
`crs` stays `local` (origin at the first picked point) until the site is georeferenced.
WILDTRACK's `site.json` also has `frames_subdir`, `calib_name` and `view_num` for its image sequences.

---

## 2. Naming footage (done by 1.0 ingest)

`Detection/ingest/1.0_ingest_footage.py` renames and files every clip:

```
raw_video/{site}/{YYYYMMDD}/{camera}/{site}_{YYYYMMDD}_{camera}_{NN}{cc}.mp4
raw_video/nycmancolumbuspark/20261123/cam01a/nycmancolumbuspark_20261123_cam01a_02aa.mp4
```
- `site`: short lowercase id, matches a folder in `Data/Sites/`
- `camera`: camera position id. **Move the camera → new id.**
- `NN`: recording number that day (start-time order); `cc`: GoPro chapter `aa`, `ab`, …
- Lowercase letters and digits only, no spaces or underscores inside `site` / `camera`.
- If the camera clock is unset, ingest stops: set `START` (the real date) in its SETTINGS.

Image-sequence datasets (e.g. WILDTRACK) keep their own frame names; the manifest points
at the folder instead of a file. WILDTRACK's cameras are named `C1`–`C7`.

---

## 3. The footage manifest: `Data/footage_manifest.csv`

One row per clip, filled in **when footage comes in**, before any processing. The
pipeline reads it to know what each clip is. Opens in Excel/Numbers; git tracks every edit.

| Field | Example | Why |
|---|---|---|
| `clip_id` | `nycmancolumbuspark_20261123_cam01a_02aa` | Key every output is tagged with |
| `filename` | `nycmancolumbuspark/20261123/cam01a/…_02aa.mp4` | File under `raw_video/` (or folder for image sequences) |
| `site_id` | `nycmancolumbuspark` | Links to `Data/Sites/nycmancolumbuspark/` |
| `camera_position_id` | `cam01a` | Links to that camera's calibration |
| `date`, `start_time`, `end_time` | `2026-11-08`, `14:00`, `15:00` | Include timezone if not NYC |
| `day_of_week`, `holiday_or_event` | `Sat`, ` ` | Weekday vs weekend behaves differently |
| `device`, `lens`, `lens_mode` | `GoPro HERO5 Black`, , `medium` | From the camera's `lens_profile` in `site.json`, or its plain `lens_mode` until a profile is chosen |
| `camera_height_m`, `camera_angle` | `3.2`, `30°` | From calibration; affects pose reliability |
| `mount` | `tripod` / `window` / `tree` | Diversity of viewpoints for training |
| `fps`, `resolution` | `30`, `1920x1080` | |
| `weather`, `temp`, `light` | `clear`, `12°C`, `daylight` | Rain empties benches, which isn't a design effect |
| `intervention_state` | `before` / `during` / `after` | Core comparison for activations |
| `intervention_notes` | `6 movable chairs added, NE corner` | |
| `source` | `self` / `partner:StreetPlans` / `public:WILDTRACK` | Plus permission notes |
| `signage_posted`, `anonymized` | `yes`, `no` | |
| `retain_until` | `2027-01-31` | When raw video is deleted, keeping only tracks |
| `homography_error_m` | `0.04` | From calibration check points |
| `split` | `train` / `validation` / `test` | **Clip-level.** Never let one clip feed both training and testing |
| `tracked`, `features_done` | `yes`, `no` | Set by 4.0 and 5.0; finished clips are skipped |
| `process_fps` | `10` | Frames per second 4.0 analysed (set by 4.0) |
| `notes` | `bus blocked view 14:20–14:25` | Anything odd |

**On `split`:** split by whole clips (better: whole days), not frames. Neighboring
frames are near-identical, so frame-level splits leak. Findings you report should come
from `test` clips; otherwise they're partly circular.

---

## 4. Calibration: camera view → site-plan meters

### Concepts
- **The calibration bundle** (`<camera>/calibration_master.json`) maps the *ground* in the
  image to the *ground* on the plan, in meters. Everything downstream reads only the bundle.
- A calibration belongs to a **camera position**, not a site. Move the tripod → new position id,
  recalibrate.
- People are placed by their **feet** (`foot_x, foot_y` = bottom-centre of the box).
  Heads and hips drift away from the camera. The ground mapping is 2D: no heights.
- The fit is a **camera model**: from the picked points and tape measurements, 3.0 finds the
  camera's height, tilt, roll and a focal correction to the lens profile, so every measurement
  is reproduced. Measurements don't all need to connect: a bench or a paver also tells the fit
  how big things are at that distance.
- **Lens distortion.** GoPro Wide / Medium / SuperView footage is undistorted with the lens
  profile named in `site.json` (`Data/Lens_Profiles/`); `apply_homography` does it from the
  bundle. Record future sessions in **Linear** mode. **TODO:** checkerboard calibration of our
  own GoPro per lens mode (the current profiles are published ones from another HERO5 Black).
- **Heights above the ground** (head height, hip projection) need the full camera model;
  WILDTRACK ships one (`Detection/features/body_geometry.py`). For own sites, the bundle's lens +
  fitted camera should feed `body_geometry` next (TODO).
- Work in meters: a projected CRS for georeferenced sites (UTM 18N `EPSG:32618` for NYC), or
  `local` (origin at the first picked point) until then.

### Folder per camera position
```
Data/Sites/<site>/
├── site.json                          crs, footage folder, cameras + lens profiles
└── <camera>/
    ├── calibration_master.json        the bundle (3.0)
    ├── study_area_px.json             study area in raw pixels (3.1): the source of truth
    ├── study_area_ground.geojson      the same in meters (3.1, rewritten by 3.0)
    ├── homography/                    everything to build + check the calibration
    │   ├── reference_frame_raw.png    frame as recorded           (git-ignored: people)
    │   ├── reference_frame.png        undistorted frame            (git-ignored)
    │   ├── homo_pick_points.json      picked letters A-Z (2.0)
    │   ├── picked_points.jpg          the letters on the frame     (git-ignored)
    │   ├── field_sheet.pdf            print for the field          (git-ignored)
    │   ├── field_measurements.yaml    what the letters are + tape measurements (you)
    │   ├── build_report.txt           misses, held-out checks, noise test (3.0)
    │   ├── build_frame.jpg            1 m grid on the frame        (git-ignored)
    │   ├── plan.png                   camera, view, study area, points (no people)
    │   └── archive/                   earlier bundles
    ├── detections/, checks/, features/, review/   per-clip outputs (git-ignored)
```

### Routes (`METHOD` in 3.0)
| Route | When | Inputs |
|---|---|---|
| **`.yamlMeasure`** (normal) | own footage | `homography/homo_pick_points.json` + `homography/field_measurements.yaml` + lens profile |
| `laser` (legacy) | older measurements with slant distances to the camera | `field_measurements.json` |
| `imported` | a dataset that ships its own calibration (WILDTRACK) | `H_<cam>_master.npy` |

Using the bundle in code:
```python
from project_config import load_calibration      # Detection/calibration on sys.path for the next line
from homography_utils import apply_homography
calib = load_calibration("cam01a", site="nycmancolumbuspark")
ground_xy = apply_homography(points_px, calib, frame_size=(w, h))
```
`apply_homography` rescales pixels from the frame's resolution to the bundle's, undistorts
them, then maps them. Never apply `H` any other way.

### Route B: points + tape (`.yamlMeasure`)
Every script: set `SITE` / `CAMERA` in its SETTINGS block, press Run.

1. **Pick points (2.0)** `Detection/calibration/2.0_homo_pick_points.py`
   - First run grabs a reference frame (longest clip, 60 s in) and undistorts it.
   - Click ground points A–Z: curb corners, paving joints, drain corners, bench feet on the
     pavement; nothing raised. Spread them near/far, left/right; 8–20 points. Plan pairs you
     can tape-measure.
   - Keys: click = next letter, drag = move, i j k l = nudge 1 px, x = delete, s = skip a
     letter, u = undo, q = save. `EDIT_POINTS = True` (default) reloads saved points to fix them.
   - Writes `homography/homo_pick_points.json`, `picked_points.jpg`, **`field_sheet.pdf`**,
     and a `field_measurements.yaml` template.
2. **Field work:** print `field_sheet.pdf`, tape- or laser-measure the planned pairs. Measure
   the **camera height** (lens straight down) if you can, and link groups of points with a few
   measurements between them.
3. **Fill `homography/field_measurements.yaml`:**
   ```yaml
   points:
     A: "bench corner, left-front bench, left foot"
   measurements:
     - {from: A, to: B, m: 1.75}
   ```
   Re-export the sheet after editing (2.0 with `EXPORT_ONLY = True`).
4. **Build (3.0)** `Detection/calibration/3.0_build_homography.py` with `METHOD = ".yamlMeasure"`.
   It refuses letters that weren't picked. Writes `calibration_master.json` (previous one to
   `homography/archive/`), `build_report.txt`, `build_frame.jpg`, `plan.png`, and rewrites
   `study_area_ground.geojson`.
5. **Study area (3.1)** `Detection/calibration/3.1_draw_study_area.py`: trace ground-level edges;
   the outline is the pixels a person's feet can be in. Writes `study_area_px.json` and
   `study_area_ground.geojson`.
6. **Check:** misses of a few cm; held-out RMS well under 0.5 m; `build_frame.jpg` grid flat on
   the ground; `plan.png` camera and points where you expect. Copy the held-out RMS into the
   manifest (`homography_error_m`). The bundle stays `provisional` while anything is assumed
   (published lens profile, camera height not measured); the report lists why.

### Legacy: laser route
The first Columbus Park calibration (A1–B3) used laser slant distances from each ground point
to the camera, in `field_measurements.json` (kept in `homography/archive_v3_A1-B3/`). 3.0 still
builds it with `METHOD = "laser"`. New sites use the points + tape route above.

### Re-using a calibration between sessions
1. Put the camera back on its marked spot.
2. Compare a new frame with `homography/reference_frame.png` (the picked points should line up).
3. Within a few pixels → same `camera_position_id`, reuse the bundle.
4. Off → new id: pick, measure and build again.

### Route A: Imported calibration (WILDTRACK)
`Detection/legacy_wildtrack/homography_calibration_imported.py` builds the homography and
camera height from the dataset's calibration files and aligns it to UTM with the Google Earth
points; 3.0 with `METHOD = "imported"` wraps the result in a bundle.

---

## 5. Checklist for a new site

- [ ] Footage ingested with `1.0_ingest_footage.py` (named and filed, manifest rows added)
- [ ] Manifest columns only you know filled in (incl. `lens_mode`, `split`)
- [ ] `Data/Sites/<site>/site.json` with CRS, footage folder and the camera's `lens_profile`
- [ ] Points picked (2.0), field sheet printed, measurements taken, `field_measurements.yaml` filled
- [ ] Calibration built (3.0): errors acceptable, check images look right
- [ ] Study area drawn (3.1)
- [ ] Ready for `Detection/processing/4.0_process_footage.py`
