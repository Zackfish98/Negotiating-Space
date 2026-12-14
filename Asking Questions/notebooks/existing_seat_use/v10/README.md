# Existing seat use: all non-testing ESP32 videos (v10)

Two tasks are separate: (1) process every included video; (2) answer the research question with supported evidence. GoPro and ESP32 are reported separately.

Scope: 267 videos — cam02b_1123 (97), cam02_a1127 (35), cam02_c1202 (135). Only testing (23) is excluded. No pilot substitution. Original videos, shared repository code and previous versions are unchanged.

`process_all_esp32.py` sequentially decodes all source frames and runs the repository's 10 Hz target-stride pose inference at native size, YOLOv8m-pose, conf .20, GPU batching. Image association is explicitly an uncalibrated adapter, not the calibrated ground tracker. Shared measure_frames and Sitting/Standing windowed_rule are used unchanged. Per-clip status/checkpoints allow resume. All metric coordinates stay missing without calibration.

`analyze_all_esp32.py` processes furniture candidates for every included clip at 1 media Hz with YOLOv8m conf .25; saves candidate associations, image trajectories and clip summaries. Furniture detections are not physical seat inventory, occupancy or vacancy truth.

Run commands require --repo/--videos/--model/--out for processing, and --repo/--run/--model for research. See script arguments. Python dependencies: ultralytics, torch, scipy, opencv-python, numpy, pandas, shapely, matplotlib, nbformat, nbclient; ffprobe is required. Model hashes and settings are recorded.

The notebook refuses to execute conclusions until all 267 inference and research records exist. Each notebook run writes a fresh timestamped directory. It uses the Asking Questions strict defaults and report_utils for GoPro, and audits ESP32 rule eligibility separately. Official ESP32 Section 8 report tables are not fabricated without valid calibration, day linkage and clock inputs.

No commit or push is performed. Existing files are preserved.

## Shared tracking refinement

`shared_tracking_all.py` additionally applies the original repository GroundBasedTracker image-only branch with original multi-cue thresholds and shared hue features to all 267 clips, then recomputes shared features and rules. The preliminary IoU adapter results are retained only as an audit trail. The final notebook uses shared-tracker episode tables and refuses completion until all shared-tracking records exist. Raw detection/pose denominators include unconfirmed detections; confirmed-track features are reported separately. Metric tracking, cross-clip day linkage and official Section 8 export remain blocked rather than fabricated.

## Published repository contents

The repository includes the source notebook with cleared outputs, scripts, question card, all-267 processing ledger, shared-tracker summary, research summaries and chart/table snapshots. Regenerable per-frame detections, boxes, keypoints, hue features, logs and the executed notebook remain local under the v10 .gitignore, following COMMIT_NOTES.md. No source video or model weights are published.

When per-clip intermediates are absent, the notebook reads the committed episode/window audit snapshots. Plots and comparisons can be rebuilt from the published summary tables without raw footage. Full inference still requires the local videos and model weights.

## Ground run with the ESP32 calibration (2026-12-14)

ESP32 positions now have provisional calibration bundles: `Data/Sites/nycmancolumbuspark/cam02a` (cam02_a1127), `cam02b` (cam02b_1123), `cam02c` (cam02_c1202). They were built with 3.0 from A, B (rear feet of the front bench of bench-left1, the centre chess-table set), paver-row spans (n × 0.208 m, not tape) and an assumed OV2640 stock-lens profile. The fitted ESP32 sits about 7 m east of the GoPro spot, (4.3–4.7, −3.6) m, 1.6–1.8 m high, consistently on all three days.

1. `align_clips_v10.py --folder <folder>`: per-clip similarity transform to the position's reference frame (the mounts sagged/turned within each day). Output `full_run/ground/clip_alignment.csv`.
2. `ground_tracking_v10.py --clips <ids>`: v10's cached detections + hue → alignment → the repository's 4.0 foot point, ground point/covariance, estimated points, `run_groundbased` and hue stitching (settings read from 4.0's module) → 5.0 position cascade and `measure_frames` with the bundle camera → unchanged Sitting v3 / Standing v2 `windowed_rule`. Output per clip in `full_run/clips/<clip>/ground_tracking/`, summaries in `full_run/ground/`.

No study area is drawn for ESP32 (everyone in view). Tracks are clip-local (10–20 s clips), so episode durations are capped by clip length and counts are episodes, not people. Shared code is unchanged.

## Claim analyses for the report (2026-12-14)

- `copresence_v10.py`: people sitting / standing in the bench-left1 zone at the same moment → `full_run/ground/copresence_*`.
- `groups_dbscan_v10.py`: Scenario 1 L2 group status, DBSCAN per frame (eps 2.1 m and 1.5 m) → `full_run/ground/groups_*`.
- `pedestrians_v10.py`: passers-by around the set (closest approach vs crowd) and the anatomy plan → `full_run/ground/pedestrians_*`, `anatomy_bench_left1.png`.
- `vlm/`: hand labels (70) and Qwen3-VL-4B comparison (agreement 30–47%: not used as results).
- `gopro_compare_v10.py`: the same analyses on the GoPro Section 8 tables (report_utils, strict) → `full_run/gopro/gopro_summary.csv`, `groups_*`, `passers_*`.
- `camera_depth_v10.py`: camera depth measures side by side (placed share, evaluated share, how long a person can be followed, time at the set) → `full_run/gopro/camera_depth.csv`.
