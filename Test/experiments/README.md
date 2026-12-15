# Experiment bench: how to carry out a test

## 1. What the bench is

The bench tries **variations** of tracker settings (4.0) or rule thresholds (`Behaviors/<Name>/rules.json`)
and scores each one against **your answers**:
- the CVAT answer keys you corrected (9.2 samples, `annotations_gt.zip`);
- the review answers you gave in 9.0 batches and imported with 9.1.

It ranks the variations against **today's pipeline** (the *baseline*: the current settings, always run first).
Then it re-checks the best ones on samples it never ranked on (the *confirm* stage).

**It never touches the live pipeline.**
- Each variation runs on its own scratch copy of the site in `Test/experiments/scratch/`.
- It never edits `Data/Sites/`, `Behaviors/`, the footage manifest, your `review/` answer keys or any
  `annotations.csv`.
- After every step it checks that no live file changed. If one did, it stops at once with the list.
- It never promotes anything. You decide what changes (section 6).

## 2. Before a study: the answers it needs

- **Tracker studies** need CVAT samples with an answer key.
  - 9.2 makes the samples (`Data/Sites/<site>/<camera>/review/<sample>/`).
  - You correct them in CVAT and export `annotations_gt.zip` into the sample folder. Use format
    **CVAT for video 1.1**, not "CVAT for images 1.1" (images have no track ids).
  - A sample without `annotations_gt.zip` is skipped and marked "not labelled yet".
- **Rule studies** need review batches.
  - 9.0 makes a batch (`Data/Sites/<site>/reports/review/<batch>/`).
  - You fill in `checklist.csv`, then run `Naming_Behaviors/9.1_import_review.py`.
  - Optional: CVAT samples for posture per frame, which also breaks ties (fewer posture flickers).
- **Keep some answers back for the confirm stage**: samples or batches you don't list under `tune_`. A
  variation that only wins on the answers it was ranked on may just fit those answers.

## 3. Write a study file

Copy one of the examples in `Test/experiments/studies/` and give it a new name:
- `example_tracker_same_spot.yaml`
- `example_rule_standing_hip.yaml`

Then change these fields:

| Field | What it is |
|---|---|
| `kind` | `tracker` or `rule` (`detector` is not built yet) |
| `camera`, `date` | the camera position and recording day, e.g. `cam01c`, `2026-12-02` |
| `vary` | each setting and the values to try. Every combination is one variation (full grid); the current value is the baseline |
| `tune_samples` | CVAT sample folder names to rank on |
| `confirm_samples` | CVAT samples held back for the confirm stage |
| `review_batches` / `confirm_batches` | (rule studies) review batches to rank on / to confirm on |
| `top_n` | how many of the best go to the confirm stage (default 3) |
| `max_variants`, `seed` | a random subset of a large grid (the same subset every time for the same seed) |
| `retrack` | (tracker) which clips are re-run: `samples+group_test` (default: the samples' clips, plus cam01c 01aa-01ah for the group test), `samples`, or a list like `[01ae, 01ab]` |
| `run_pose3d` | (tracker) run 4.2 too. It takes about 3 min per clip and nothing downstream reads it yet, so the example turns it off |
| `keep_scratch` | `true` keeps each variation's scratch site for a look (about 2 GB each for tracker studies); `false` deletes it once scored |

**Tracker settings** are 4.0's SETTINGS names
(`Detection/processing/4.0_process_footage.py`; why each is set as it is: `Detection/processing/TRACKING.md`).
The ones worth varying, with their defaults:

| Setting | Default | What it decides |
|---|---|---|
| `SAME_SPOT_MAX_M` | 0.6 | how far apart a sitter's two pieces may be and still be joined on the spot |
| `SAME_SPOT_MAX_GAP_S` | 30 | how long a sitter may be fully covered and still be joined on the spot |
| `SAME_SPOT_IMAGE_IOU` | 0.5 | same-spot joins in the image: how much the two boxes must overlap |
| `SAME_SPOT_IMAGE_TAU` | 0.35 | same-spot joins: how close the clothing colour must be |
| `SAME_SPOT_BOX_RATIO` | 1.7 | same-spot joins: how different the two box heights may be |
| `HELD_IOU_MARGIN` | 0.15 | a held track continues only with a detection it clearly owns (`None` = off) |
| `HELD_IOU_MIN`, `HELD_HUE_MAX`, `HELD_IOU_NO_HUE` | 0.5, 0.20, 0.7 | continuing a track on detections with no trusted ground point |
| `SWAP_HUE_MAX` | 0.35 | swap gate: how different the clothing may be before a track waits instead |
| `GATE_BOX_ONLY`, `GATE_WAIT_HOLDS`, `NO_RIVAL_WAIT` | True, True, False | swap gate switches |
| `STITCH_TAU` | 0.20 | stitching: how close the colours must be |
| `STITCH_MAX_GAP_S` | 5 | stitching: the longest open-ground break joined |
| `STITCH_MAX_SPEED_MS`, `STITCH_SLACK_M` | 1.5, 1.0 | stitching: walking reach |
| `STITCH_DIST_PER_M` | 0.02 | stitching: distance penalty added to the colour distance |
| `OBSTRUCTION_MAX_GAP_S`, `OBSTRUCTION_REACH_M` | 30, 6 | joins behind trees and poles |
| `ESTIMATED_MAX_M` | 2.5 | joins on estimated (legs hidden) ground points |

7.0 links chapters using 4.0's stitch settings, and the bench passes a variation's values to 7.0 too.

**Rule settings** are written `<Behavior folder>.<condition feature>.<value | tolerance | role>`. For example:
- `Standing.hip_angle_window.value: [130, 140, 150, 160]`
- `Sitting.posture_hold_ratio.tolerance: [0.05, 0.1, 0.15]`
- `Standing.folded_leg_count.role: [supporting, required]`

The feature is a condition in that behavior's `rules.json`, at the top level or inside an `any_of` / `all_of`
group. The rule version is not changed: these are trials, not new versions.

## 4. Run it

1. Open `Test/experiments/run_study.py`.
2. Set `STUDY` (the study file's name, without `.yaml`) and `STAGE`:
   - `tune` ranks every variation;
   - `confirm` re-runs the baseline and the top ones on the held-back answers;
   - `both` does one after the other.
3. Press Run. No Terminal input. `VARIANTS = ["baseline"]` runs only the baseline (a quick first check).

For long studies, add the study's name to `EXPERIMENTS` in `Naming_Behaviors/run_overnight.py`. It runs after
the normal steps with `STAGE` "both", and the morning report links its leaderboard.

Typical run times per variation (Columbus Park cam01c, from the first runs on 2026-12-13):

| Kind | Steps run per variation | Minutes per variation |
|---|---|---|
| tracker (8 clips re-run, 4.2 off) | 4.0 (REUSE) → 4.1 → 5.0 → 7.0 → 7.1 → 7.2 → 7.3 → 8.0, then scoring | about 6 (4.0 and 5.0 run 4 clips at a time) |
| tracker, 4.2 on | as above + 4.2 | about 24 more (3 min a clip) |
| rule | 7.1 → 7.2 → 7.3 → 8.0, then scoring | about 2.3 |

A 3 × 3 tracker grid is ten runs with the baseline, so allow about an hour (the first run took 60 min). The study writes its results as it
goes: a study stopped halfway keeps the variations it finished.

## 5. Read the leaderboard

`Test/experiments/results/<study>/leaderboard.md`. Each cell shows *baseline → variation*.
- `results.csv` next to it has every measure, per sample and stage.
- `logs/` has every step's output.

Tracker measures, from the CVAT samples:

| Column | Means | Better |
|---|---|---|
| **id switches** | along each real person's frames, how often the pipeline's person_id changes, summed over people (frames with no pipeline box skipped) | lower |
| **merged ids** | pipeline person_ids that cover two or more real people | lower |
| id switches + merged ids | the first ranking key: no switching matters most | lower |
| **missed people** (strict / fair) | real people never matched to any pipeline box | lower |
| missed boxes (strict) | hand boxes with no pipeline box on that frame | lower |
| **false boxes** | pipeline boxes with no hand box (samples of *everyone* only; sitters samples can't tell) | lower |
| **group test person_ids** | your groups 1-8 (each one person) traced to the variation's person_ids, summed; 8 is perfect | lower |

*Strict* matching: a hand box and a pipeline box overlap by IoU ≥ 0.5 (the count check's numbers).
*Fair* matching also accepts IoU ≥ 0.2 when each box's centre lies inside the other. This is for small or
half-hidden seated people, where your box covers the visible body and the detector's box does not. The
leaderboard shows both.

**Eligible** (tracker): no more false boxes than the baseline and no worse group test. Among eligible
variations the order is:
1. fewest id switches + merged ids (strict);
2. then fewest missed people (fair);
3. then fewest missed boxes.

Variations that fail a guardrail are still listed, marked with why.

Rule measures, from the review answers. They are the same counts as `calibrate_rules.ipynb` section 2, scored
on each variation's results:

| Column | Means |
|---|---|
| **right** | the rule passes a real one (confidence ≥ 0.5 and you said yes), or doesn't pass a wrong one |
| **wrong** | passes, but you said no (wrongly counted) |
| **missed** | doesn't pass, but you said yes (a real one missed) |
| errors | wrong + missed, weighted equally: the ranking key, summed over the behaviors the study varies |
| posture flickers / agreement | from the CVAT samples: how often the pipeline's posture changes along a real person's frames (the tie-break), and how often it agrees with yours |

Each answer is matched to the variation's own results the way 9.1 does it (clip, time overlap, position; never
person_id). An answer with no matching instance in a variation counts as "rule does not pass". The other
behaviors' error counts are shown as well, so a change that helps Standing but hurts Sitting is visible.

**Why the confirm stage matters:** with a few dozen answers, the best of ten variations often wins by chance.
The confirm stage asks whether it still beats the baseline on answers it was never ranked on. Promote only
what still wins there. If the confirm samples aren't labelled yet, the leaderboard says so.

## 6. Promote a winner

The bench never changes the pipeline: you do, by hand.
- **Rule:** open a Describing Behavior revision with the leaderboard (the *Settings to promote* section lists
  the exact change). The rule changes there, as a new version.
- **Tracker setting:** change the default in `Detection/processing/4.0_process_footage.py` SETTINGS, with a
  comment saying why (the study and its numbers). Then re-run the pipeline (4.0 with
  `REUSE_DETECTIONS = True` → 8.0, or the overnight runner), re-make the CVAT samples if needed, and run
  `Test/count_check/count_check.ipynb`.

## 7. Clean up

Deleting `Test/experiments/scratch/` is always safe. `Test/experiments/results/<study>/` can be deleted too;
only its `leaderboard.md` is committed.
