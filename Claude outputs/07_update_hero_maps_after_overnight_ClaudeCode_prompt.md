# Claude Code prompt: update the hero maps from the overnight batch

Paste everything below the line into Claude Code, run from the Negotiating-Space repo root, **after** the overnight
run has finished.

---

Re-make the 9 hero maps listed in `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/HANDOFF_hero_maps.md`
(§1) from tonight's tables, **writing over the same files**, then refresh that sheet's §8 snapshot. Read the whole
handoff sheet first: §5 is the run order, §6 the rules, §1 the file list.

**Don't change how anything is drawn or decided.** The style, the L2 rule and the detect view were settled on
2026-12-14; this is a re-run on new data. If something can't run as written, stop and say what; don't work around it
by editing the drawing or the rules.

`BM/` below = `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/`.

## 1. Check the overnight run first

Open the newest `Data/Sites/nycmancolumbuspark/reports/overnight_<date>.md`.

- Go on only if **7.0–7.3 and 8.0 succeeded** in that run: its "Failures" section, and 8.0's tables in
  `Data/Sites/nycmancolumbuspark/reports/tables/` (`instances.csv`, `build_report.txt`, …) are newer than the
  report's start time. If 8.0 failed or didn't run, stop and tell me: the maps would be rebuilt from stale tables.
- Note: cam02c is **not** in `run_overnight.py`'s `CAMERAS`, so its 7.x isn't re-run; 8.0 still carries its earlier
  rows. Say so in the summary.
- Run `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/behavioral_map_cam01c_vs_cam02c.ipynb`'s cell 1
  check: it stops if 8.0's tables have no cam02c rows.

## 2. Re-run, in this order (§5 of the sheet)

1. `Asking Questions/camera_depth_distance/00_setup.ipynb`, all cells. It writes `detections.parquet` for both cameras
   and hero image #1 (`…/_compare/nycmancolumbuspark_allcams_footprints.png`). Run headless, e.g.
   `jupyter nbconvert --to notebook --execute --inplace`, then clear its outputs.
2. `BM/behavioral_map_cam01c_vs_cam02c.ipynb`, all cells (same way). This rebuilds `BM/results/data/`;
   its `settings.json` sets the windows, blocks and span for everything after it. If the span both cameras recorded
   changed, the windows and blocks change with it: that's expected.
3. `python3 "BM/rebuild_levels.py"`, then the levels data and agreement table. Keep its printed report (the
   `L2 runs by how they were decided` line and the counts).
4. `python3 "BM/regen_detect_outputs.py"`: hero images #2–#8 and every other detect-view figure.
5. `python3 "BM/paths_all_behaviors.py"`: hero image #9.

## 3. Check before reporting

- All 9 hero files (§1) have a modified time from this run. List any that didn't change.
- Open and look at #1, #2, #6 and #7, and one middle frame each of #5 and #9 (`BM/frames/levels_L2_<HHMM>.png`,
  `BM/frames/paths_all_behaviors/…`). Check:
  - each panel's blue camera view is its **own** camera's, and the cam01c panels leave the central tree's strip
    behind the trunk (and the sign board's) unshaded;
  - L2 shows each stationary run once: the L2 dots sit exactly where L1's orange dots are, recoloured;
  - the camera labels on #1 don't overlap;
  - nothing in a legend or footnote overlaps another element.
- Compare with the previous snapshot (§8 of the sheet, before you change it) and say what moved, and by how much: the
  span and recorded minutes, the L2 sit / stand / not-decided shares, the run counts by `l2_match`, episodes outside
  every L1 run, Traveling Through paths, behavior switches, leaning. Flag any change over about 10 percentage points
  or 25% and give the likely cause from the overnight report (e.g. a rule change, re-tracking, a new camera).

## 4. Update the handoff sheet

In `BM/HANDOFF_hero_maps.md`, change **only §8**: the "Last rebuilt" line (today's date, and the 8.0 tables' build
time from `reports/tables/build_report.txt` or the files' modified time, plus which overnight report they came from)
and every number in the table, from steps 2–3. Take each number from the run's output, not by hand-editing old
values; leave a cell blank with a note if a number isn't printed anywhere. If something elsewhere in the sheet is no
longer true (a file path, a setting value in §6, a caveat in §7), don't silently change it: list it for me.

## Finish

Show me #2, #6 and #7, and a middle frame of #9. Give the snapshot comparison as a short table (before → after), the
files re-written, and anything that failed or looked wrong. Clear notebook outputs. Don't commit or push.
