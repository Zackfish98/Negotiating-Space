"""8.0 Run behaviors (to build).

HOW TO USE (once built): set SITE and CAMERA in SETTINGS below, then press Run (play button).
No Terminal input.

Combines rule results (7.0) and trained models (learned behaviors) into one confidence per
behavior, per person, per time window. Separate from 7.0 on purpose: 7.0 reads single rules,
8.0 combines them.

READS   7.0's rule results, Behaviors/<Name>/model.pt (learned behaviors)
WRITES  Naming_Behaviors/Outputs/: behavior confidences per person per window

Map 4 (Behavior), to draw once built: Detection/calibration/plan_maps.py,
    draw_behavior(ax, behavior_name, results, behavior_dir, calib, study_area_ground, extent)
draws the shared plan base (same extent as maps 1-3), then
  - if Behaviors/<Name>/map.py exists and defines draw(ax, results), calls it on top
    (each behavior can draw itself its own way: e.g. a path, a dwell circle);
  - otherwise each person's position (results: position_x, position_y, confidence 0-1)
    coloured by confidence.
"""

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01"
# ===========================================================================

if __name__ == "__main__":
    raise SystemExit("Not built yet: step 8.0 (Run behaviors) is a placeholder. See README.md.")
