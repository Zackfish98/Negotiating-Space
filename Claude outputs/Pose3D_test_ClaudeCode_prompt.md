# Claude Code prompt: 3D pose lift test (step 1 of 3)

Paste everything below the line into Claude Code, run from the Negotiating-Space repo root.

---

Set up a **test** of lifting our 2D pose keypoints to 3D, the same way `Test/capture_settings_test/` tested tracking. This is step 1 of 3: test → `4.2_lift_pose3d.py` pipeline step → 5.0 features refined to "3D when available". **Only step 1 now.**

## Ground rules

- Work only inside a new folder `Test/pose3d_test/` (notebook + `Outputs/`). Don't edit pipeline scripts, `features.csv`, any `rules.json`, or anything in `Behaviors/`.
- **Ask me before installing anything** or downloading model weights: tell me the package or repo, the weight file and its size, and the license.
- Don't commit or push.
- Notebook style like `capture_settings_test.ipynb`: a SETTINGS cell at the top (site, camera, clip_id, fps options), then cells I run top to bottom. No Terminal input.

## 0. Check the model first, then report to me before building

Look up MotionBERT's current repository (its 2D-to-3D pose lifting model) and report back:
- license, and the pretrained 3D-pose weights available (lite vs full), with sizes
- its expected input: joint layout (Human3.6M 17-joint), how it normalizes 2D coordinates, clip length (243 frames?), and how it handles missing or low-confidence joints
- whether there is an existing COCO-17 → H36M-17 conversion (pelvis = mid-hip, thorax = mid-shoulder, spine and head estimated, etc.) we can reuse, or we write one
- whether it runs on this Mac (MPS or CPU) and roughly how fast
- what frame of reference its output is in (camera-relative, root-relative, scale)

If MotionBERT doesn't fit (license, Mac support, input format), name the closest alternative lifter that takes COCO keypoint sequences, with the same facts. **Stop and wait for my go-ahead after this report.**

## 1. Data

- Clip: `nycmancolumbuspark_20261202_cam01c_01aa`. Tracks from `Data/Sites/nycmancolumbuspark/cam01c/detections/<clip_id>_tracks.csv` (columns `kp0_x … kp16_c` are COCO-17 keypoints in raw pixels; `track_id`, `frame`, `t_s`, `process_fps` = 9.5904).
- Camera: `project_config.load_calibration(...)` + `Detection/features/body_geometry.bundle_camera(calib, frame_size)`. Use the BundleCamera's own undistortion (`_undistort`, which rescales to the fitted size and removes the GoPro wide-lens distortion) on the keypoints **before** lifting. Don't write a second undistortion.
- Split each track into contiguous segments (gaps up to ~1 s interpolated, longer gaps split). Pass keypoint confidences through as the model expects.

## 2. Make the 3D skeleton upright to the ground

The lifter's output is oriented to the camera. Rotate it into the site's world frame with the BundleCamera's `R` so world z is up (normal to the ground plane). Check the sign/handedness on a few people and note how you verified it. Keep the skeleton root-relative (hip midpoint at the origin) unless the model gives a reliable absolute scale; record which.

## 3. Checks (each writes CSV + plot to `Outputs/`)

**A. Upright check.** Use the Standing v2 episodes in `Data/Sites/nycmancolumbuspark/rule_results/nycmancolumbuspark_20261202_cam01c_01aa_standing_v2_episodes.csv` if present (otherwise any track with 2D hip angle ≥ 160° and low speed). For those frames, measure the angle of the 3D hip→shoulder line and ankle→hip line from world vertical. Upright people should sit within a few degrees. Report median and spread, and by distance from the camera.

**B. Hip angle, 2D vs 3D.** For Sitting v3 and Standing v2 episodes, compute the shoulder–hip–knee angle (window median, as `hip_angle_window` is defined in `Detection/features/features.csv`) from 2D and from 3D. Split by facing relative to the camera (toward / away / side, from the 3D torso facing). Expectation: the biggest 2D-vs-3D gap is for people facing toward or away from the camera.

**C. Frame-rate sensitivity.** From the existing tracks, subsample 9.6 fps → ~4.8 and ~2.4 fps, lift again, and compare joint positions and the B-angles against the 9.6 fps lift. **Optional C2, ask me first:** re-detect a ~60 s stretch at the native 48 fps (needs the footage drive and YOLO) to compare against 9.6 fps.

**D. Bone-length stability.** Per track, the coefficient of variation of 3D bone lengths (thigh, shin, upper arm, torso) across frames, against the same proportions measured in 2D. It's a candidate identity cue for the tracker's later "body proportions".

**E. Leaning preview (exploratory).** For a handful of people with clear torso or leg tilt, compute tilt from vertical and a rough `balance_offset` (weight point vs ankles plus foot allowance, segment-weighted as defined in `features.csv` once Leaning v1 is shipped) in 3D vs 2D. Just plots and a table, no thresholds.

**F. Visual check.** For ~8 people (standing, sitting, one walking, any leaning), plot the 3D skeleton from the camera view and from the side (world x–z), a few frames each, saved as PNGs.

## 4. Report

Write `Outputs/pose3d_test_report_<date>.md` in the style of `Test/capture_settings_test/Outputs/tracker_appearance/tracker_appearance_report_*.md`:
- model and settings used, runtime per clip on this Mac
- results of A–F with the key numbers
- where 3D is clearly better than 2D, where it's worse or unreliable (occlusion, far people, low fps)
- a go / no-go for step 2 (`Detection/processing/4.2_lift_pose3d.py` writing `<clip_id>_pose3d.csv.gz`) with recommended settings
- which registry features would be refined to "3D when available" (e.g. `hip_angle_window`, `hip_angle_median`, `torso_heading_alignment`, `folded_leg_count`, `leg_tilt_window`, `torso_tilt_window`, `balance_offset`), so I can take those through the Describing Behavior skill as revisions
