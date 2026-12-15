# Columbus Park, cam01c vs cam02c: hero maps handoff

**Site:** `nycmancolumbuspark` · **Cameras:** `cam01c` (GoPro HERO5 Black) and `cam02c` (Rachel's ESP32), both filmed
2026-12-02 from almost the same spot · **Prepared:** 2026-12-14

Use this sheet to find, read and rebuild the hero maps, so they can be redrawn in the project's own theme. **The file
paths below don't change.** When the pipeline is re-run (the overnight batch), the same files are overwritten with new
data, so this sheet stays valid. Only §8 (the snapshot numbers) is refreshed on each run.

All maps use the coordinate frame on the **cam01c calibration sheet** (`cam01c_site_plan_calibration_points.md`):
metres, origin = bench foot A, +x toward B, not georeferenced. A site plan aligned to that sheet overlays every map
here. Positions only: no camera frames, no images of people.

---

## 1. The hero images

Paths are from the repo root. `BM/` = `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/` and
`TAG` = `nycmancolumbuspark_cam01c_cam02c`.

| # | Section | File | What it shows |
|---|---|---|---|
| 1 | Naked image | `Asking Questions/camera_depth_distance/results/nycmancolumbuspark/_compare/nycmancolumbuspark_allcams_footprints.png` | The ground each camera covers (solid outlines), distance rings every 5 m, both camera positions with height. Thin grey = cam01c's route map (edge of the cells ≥ 5 travelers crossed); its gaps are ground nobody walked, **not** blind spots. No people data. |
| 2 | Sequence of levels | `BM/TAG_levels_session_detect.png` | A 3 × 2 grid: L0 → L1 → L2 (rows) × cam01c / cam02c (columns), over the span both cameras recorded. |
| 3 | Level 0 GIF | `BM/TAG_levels_L0_morph_detect.gif` | L0 over time: 30-min windows stepping 2 min. |
| 4 | Level 1 GIF | `BM/TAG_levels_L1_morph_detect.gif` | L1 over time, same windows. |
| 5 | Level 2 GIF | `BM/TAG_levels_L2_morph_detect.gif` | L2 over time, same windows. |
| 6 | Behavioral map, total | `BM/TAG_levels_L2_session_detect.png` | **The behavioral map = L2**, over the span both cameras recorded. |
| 7 | Behavioral map, sequences | `BM/TAG_levels_L2_blocks_detect.png` | L2 in 3 equal blocks (rows) × the 2 cameras. |
| 8 | Behavioral map, GIF | `BM/TAG_levels_L2_morph_detect.gif` | The same file as #5. |
| 9 | Paths + all behaviors | `BM/TAG_paths_all_behaviors_morph_detect.gif` | Walking and Traveling Through lines (the newest 2 min darker), with the L2 stationary dots and behavior switches on top. |

Every map except #1 uses the **detect view**. Both cameras are drawn on cam01c's study area (orange outline). Each
camera's grey band is the part of that area it can detect, and the dashed black line is where both cameras detect.

Not on this list on purpose: the older `TAG_behavioral_map_*` and `TAG_behavioral_morph_*` files. They're the
previous behavioral map style, before L2 became the behavioral map.

---

## 2. How to read them: the visual language

The values are defined in code, so a re-theme only needs to change them in one place.

| Element | Look | Defined in |
|---|---|---|
| Study area | orange outline `#eb6834`, 2 pt | `Detection/calibration/plan_maps.py` `STYLE["area"]` |
| Camera view (≤ 30 m) | blue `#2a78d6` fill at alpha 0.07, **each panel its own camera's** | `plan_maps.py` `STYLE["view"]`; drawn by `bmap_time.own_camera_view` |
| Ground hidden behind a traced obstruction | left unshaded, dotted edge `#5b8fd0` | `bmap_time.hidden_ground` / `own_camera_view` |
| Part of the study area a camera can detect | grey band `#c4c4c4` | `bmap_time.panel_base` |
| Both cameras detect | dashed black outline | `bmap_time.panel_base` |
| Camera | black triangle, arrow = facing | `plan_maps.draw_base` |
| L0 foot point | near-black dot, alpha 0.25 (1 per person per second) | `levels_lib.NEAR_BLACK`, `POINT_S/POINT_ALPHA` |
| L0 stay | near-black `#222222` dot, area = time | `levels_lib.KIND_COLOR["stay"]` |
| L1 stationary run / L2 posture not decided | orange `#d95f02` dot, area = time | `levels_lib.STATIONARY` |
| L2 sitting | green `#1b9e77` dot, area = time | `levels_lib.SIT` (= `bmap_time.COLOR["sitting"]`) |
| L2 standing | purple `#7570b3` dot, area = time | `levels_lib.STAND` (= `bmap_time.COLOR["standing"]`) |
| Moving (L1) / moving, not Traveling Through (L2) | sand `#b59b6e` line, 0.35 pt, alpha 0.5 | `bmap_time.DRAW["OTHER_*"]` |
| Traveling Through (L2) | blue `#2166ac` line, 1.1 pt, alpha 0.5, round caps | `bmap_time.DRAW["TT_*"]` |
| Newest 2 min (#9 only) | sand `#7d6540` / blue `#08306b`, ×1.4 width, alpha 0.9 | `bmap_time.DRAW["*_RECENT"]` |
| Behavior switch (#9 only) | yellow `#e6ab02` diamond, dark edge | `paths_all_behaviors.py` `DOT_STYLE` |

**Dot size.** Area grows linearly from 4 to 520 pt² with the seconds inside the window, and stops growing at 15 min
(`DOT_CAP_S`) (`levels_lib.dot_area`). Legend keys: 10 s, 1 min, 5 min, 15+ min.
**Ring** (outline only) = cut by the window, a clip or a coverage edge, so "at least this long".
**Dark dashed edge** = a cam02c dot chained across clips (an estimate; see §6).
**Line alpha** is multiplied by (cam01c's recorded minutes ÷ this camera's), capped at 0.9, so cam02c (which records
about a third of the time) isn't drawn fainter.

---

## 3. Where each image comes from

| # | Made by | Function |
|---|---|---|
| 1 | `Asking Questions/camera_depth_distance/00_setup.ipynb`, the "What ground does each camera cover?" cell | `cdd_common.draw_base`, `draw_camera` |
| 2 | `BM/regen_detect_outputs.py` (levels part) | `levels_lib.levels_figure` |
| 3–5, 8 | `BM/regen_detect_outputs.py` (levels part) | `levels_lib.make_level_gif` |
| 6 | `BM/regen_detect_outputs.py` (levels part) | `levels_lib.render_level("L2", …)` |
| 7 | `BM/regen_detect_outputs.py` (levels part) | `levels_lib.level_blocks_figure("L2", …)` |
| 9 | `BM/paths_all_behaviors.py` | wraps `bmap_time.draw_paths_panel`; dots from `levels_lib.draw_dots` |

GIF frames are kept as PNGs: `BM/frames/levels_L0_HHMM.png`, `levels_L1_…`, `levels_L2_…` and
`BM/frames/paths_all_behaviors/paths_all_TAG_HHMM.png` (one per window start).

---

## 4. The data behind them (to redraw in another tool)

Everything is in metres in the frame above. `BM/results/data/`:

| File | One row per | Key columns |
|---|---|---|
| `levels_rows.parquet` | person per second (L0 points, L1 moving / stationary) | `camera, person_id, t, x, y, val_L1` (`moving`/`stationary`), `stay` / `run` (index of the L0 stay / L1 run it belongs to, −1 = none), `tt` (on a Traveling Through path), `in_overlap` |
| `levels_dots.parquet` | dot drawn on a map | `level` (`L0`/`L1`/`L2`), `kind` (`stay`, `stationary`, `sitting`, `standing`, `undecided`), `camera, x, y, start, end, duration_s`, `censored_start/end` (ring), `chained` (dashed edge), `l2_match` (how an L2 dot was decided, §6), `in_overlap` |
| `levels_tt.parquet` | second on a Traveling Through path (conf ≥ 0.8) | `camera, instance_id, person_id, t_s, x, y` |
| `move_rows.parquet` | second of movement for the paths lines | `camera, kind` (`other` / `tt`), `key, t_s, x, y, in_detect` |
| `clips.csv` | recorded clip | `camera, start_s, end_s, status` (cam02c: `anchor` / `interpolated` / `extrapolated`) |
| `settings.json`, `levels_settings.json` | — | every setting used, the windows, blocks and span |

Times are seconds of the day (`t`, `start`, `end`). A window [a, b) selects rows with `a ≤ t < b`, and dots with
`end > a` and `start < b`.

Geometry:
- Study areas: `Data/Sites/nycmancolumbuspark/<camera>/study_area_ground.geojson`.
- Calibration (camera position, lens): `…/<camera>/calibration_master.json`.
- Traced obstructions: `…/cam01c/obstructions_px.json`, in raw-frame pixels. The hidden ground is these outlines sent
  through the pipeline's own homography (`bmap_time.hidden_ground`).
- Camera view: `plan_maps.view_polygon` (≤ 30 m in front of the camera).

---

## 5. Rebuild order

From the repo root, after the pipeline's 7.0 → 8.0 (the overnight run) has written new tables to
`Data/Sites/nycmancolumbuspark/reports/tables/`:

1. `Asking Questions/camera_depth_distance/00_setup.ipynb` writes `detections.parquet` for both cameras and image #1.
2. `BM/behavioral_map_cam01c_vs_cam02c.ipynb`, run all. It writes `BM/results/data/` (`settings.json` sets the
   windows, blocks and span for everything after it).
3. `python3 "BM/rebuild_levels.py"` writes the levels data and the agreement table.
4. `python3 "BM/regen_detect_outputs.py"` writes images #2–#8 and every other detect-view figure.
5. `python3 "BM/paths_all_behaviors.py"` writes image #9.

Steps 3–5 take about a minute in total. Requirements: pandas, pyarrow, matplotlib, shapely, scipy, Pillow,
opencv-python.

---

## 6. Definitions

**Selection (8.0 behaviors):** evaluated only, confidence ≥ 0.5, counted people only, no image-only people, latest
rule versions.

**Detect view:** cam01c on its whole study area; cam02c on the part of cam01c's study area it can see.

**Time:** windows of 30 min every 2 min over the span both cameras recorded; 3 equal blocks of that span. Values are
per *recorded* minute of each camera.

**L0 spatial presence:** every foot point (camera_depth_distance's rows, 1 per person per second). A **stay** is a
person within 0.6 m of the stay's running centre (`DWELL_RADIUS_M`) for at least 5 s (`MIN_STAY_S`), drawn as one dot.

**L1 movement:** the same rows split by `val_L1`. Moving = trajectories. **Stationary run** = consecutive stationary
seconds (gaps under 3 s, `GAP_S`) lasting at least 5 s, drawn as one dot.

**L2 postural behavior = the behavioral map:**
- **Stationary:** every L1 stationary run is drawn **once**, recoloured. It's **sitting** or **standing** when one
  matching 8.0 episode type covers at least half of it (`L2_MATCH_SHARE` 0.5), else **posture not decided**. A run
  matches an episode in one of three ways (column `l2_match`):
  - **`same person`:** the episode has the run's `person_id`.
  - **`same spot & time`:** the episode is within 0.6 m of the run, any `person_id`. The L1 positions and the 8.0
    episodes come from two different trackers, which don't always agree on IDs.
  - **`same person, split`:** the person's stay was cut into several runs. A piece with no episode takes the label of
    the same person's decided piece within 0.6 m and 60 s.
- **Moving:** seconds on a Traveling Through path (confidence ≥ 0.8) are blue; the rest are sand.
- L2 is a partition of L1's stationary time: nothing is drawn twice. 8.0 episodes that lie mostly outside every L1 run
  are not drawn (counted in §8).

**cam02c chaining:** cam02c records ~10 s clips, one every 32.2 s, and its tracks restart every clip. A stay, run or
L2 dot that ends at its clip's end is joined to one starting at the next clip's start within 0.6 m. The chain counts
the ~22 s gaps in between (dashed edge).

**Behavior switch (#9):** 8.0's posture-change episodes that pass the selection.

---

## 7. Caveats

- **The calibration is provisional** (see the calibration sheet). If it's rebuilt, every map moves a little.
- **cam02c:** most of its clip times are extrapolated from 3 hand-picked anchors (each frame says the share). Its
  counts are clip-tracks, not people, and its durations are chained estimates. Compare places and shares, not counts.
- **Hidden ground** is subtracted only where obstructions were traced. cam01c has 2 (the central plane tree and the
  sign board); cam02c has none yet (trace them with `Detection/calibration/3.2_draw_obstructions.py`).
- **Leaning** isn't on any map. Its features (`balance_offset`, `person_support`) aren't in the feature registry, so
  every leaning episode is "cannot evaluate" or excluded.
- **Posture not decided** (orange) means stationary with no posture verdict. Orange beside purple or green in the
  stills is mostly a different person at the same spot at another time (the stills stack the whole span).
- `levels_morph.ipynb`'s text still describes the L2 rule from before 2026-12-14 (every episode plus the undecided
  runs). The code is current; follow §6.

---

## 8. Snapshot (refreshed on every rebuild)

**Last rebuilt:** 2026-12-15, from the 8.0 tables in `Data/Sites/nycmancolumbuspark/reports/tables/` built
2026-12-15 03:59 (after the stage 3 overnight run, 2026-12-14 21:56 → 2026-12-15 03:59; see
`Test/detection_stitching_test/Outputs/stage3_overnight_report.md`). Both cameras re-detected with C2 (conf 0.15) and
re-run through 7.0–7.3; cam02c from the aligned + flipped footage, not linked across its recording pauses.

| | cam01c | cam02c |
|---|---|---|
| Span both recorded | 13:36–14:35 | 13:36–14:35 |
| Recorded minutes in the span | 59.0 | 19.4 |
| Blocks | 13:36–13:56, 13:56–14:15, 14:15–14:35 | same |
| L2 stationary time: sit / stand / not decided | 26% / 36% / 38% | 20% / 66% / 15% |
| L1 stationary runs (whole session) | 1,895 | 763 |
| … decided: same person / same spot & time / split / not decided | 923 / 94 / 150 / 728 | 600 / 18 / 2 / 143 |
| 8.0 episodes mostly outside every L1 run (not drawn) | 398 | 161 |
| Traveling Through paths (conf ≥ 0.8) in the span | 338 | 17 |
| Behavior switches passing the selection | 11 | 0 |
| Leaning passing the selection | 0 | 0 |

Sources: span, minutes and blocks from the main notebook's printout; L2 shares and traveler paths from image #6's
panel subtitles; runs, decisions and episodes from `rebuild_levels.py`'s printout; switches and leaning from
`paths_all_behaviors.py`'s printout (whole session).
