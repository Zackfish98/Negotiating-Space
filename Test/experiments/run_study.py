"""Run an experiment study: try variations of tracker settings or rule thresholds on scratch copies, score them
against your answers (CVAT answer keys + review answers), rank them against today's pipeline.

HOW TO USE: write or copy a study file in Test/experiments/studies/ (README.md in this folder), set STUDY and
STAGE below, then press Run (play button). No Terminal input. Long studies can go in run_overnight.py's
EXPERIMENTS instead. Read the result in Test/experiments/results/<STUDY>/leaderboard.md.

Never changes the live pipeline (Data/Sites/, Behaviors/, the footage manifest): every variant runs on its own
scratch copy (Test/experiments/scratch/, safe to delete), and the bench stops with a list if any live file
changed. Winners are promoted by hand (README.md, "Promote a winner").

WRITES  Test/experiments/results/<STUDY>/results.csv   one row per variant x sample x stage: every measure, the
                                                       settings, minutes per step
        Test/experiments/results/<STUDY>/leaderboard.md baseline vs the variants, the confirm stage, what to promote
        Test/experiments/results/<STUDY>/summary_tune.csv, logs/ (every step's output), boxes/ (rebuilt pipeline
        boxes per sample)
        Test/experiments/scratch/<STUDY>/ (deleted after each variant unless the study says keep_scratch: true)
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import bench  # noqa: E402
from project_config import keep_awake  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
STUDY = "example_tracker_same_spot"  # a file name in Test/experiments/studies/ (without .yaml)
STAGE = "tune"  # "tune" (rank the variants), "confirm" (re-run baseline + the top ones on held-out samples), "both"
VARIANTS = None  # None = every variant; or a list of names, e.g. ["baseline"] (variant names: see results.csv)
KEEP_AWAKE = True  # keep the Mac awake until the study finishes (plugged in)
IGNORE_LIVE = []  # live files another program writes meanwhile (set by run_overnight.py for its own log)
# ===========================================================================


def main():
    return str(bench.run(STUDY, STAGE, site=SITE, only=VARIANTS, ignore=IGNORE_LIVE))


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
