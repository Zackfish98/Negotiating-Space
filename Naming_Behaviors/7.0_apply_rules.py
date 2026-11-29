"""7.0 Apply rules (to build).

HOW TO USE (once built): set SITE and CAMERA in SETTINGS below, then press Run (play button).
No Terminal input.

Evaluates each behavior's rules.json against the feature tables: which conditions each
person meets, in which time windows, and how strongly (graded confidence, with tolerance near
thresholds; missing features cap confidence instead of stopping a rule). No footage is touched.
Runs every time a rule changes.

READS   Behaviors/<Name>/rules.json + config.json, <CAMERA>/features/<clip_id>_features_frames.csv
        and _features_tracks.csv (5.0)
WRITES  per-rule condition results per person per time window (for 8.0)
"""

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01"
# ===========================================================================

if __name__ == "__main__":
    raise SystemExit("Not built yet: step 7.0 (Apply rules) is a placeholder. See README.md.")
