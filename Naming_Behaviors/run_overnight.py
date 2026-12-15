"""Overnight runner: the whole pipeline for Columbus Park, camera by camera, unattended, with a morning report.

HOW TO USE: connect the footage drive, plug the Mac in, check SETTINGS below, then press Run (play button).
No Terminal input. It runs for hours. In the morning open Data/Sites/<SITE>/reports/overnight_<date>.md:
the checklist at its top says what to do next.

What it runs (each step is the script itself, imported in its own process with its SETTINGS set from here,
so the scripts are not changed):
    per camera position in CAMERAS, in order:
      start times (FILL_START_TIMES) fill the manifest's missing start_time from each MP4's creation time
                  (ffprobe), see START_TIME_SOURCE; listed in the report. The manifest is backed up first.
      4.0 detect  (DETECT_UNTRACKED) clips not yet tracked: needs the footage drive (skipped, and said so,
                  when it isn't mounted); clips shorter than 4.0's MIN_DURATION_S are false starts, not run
      4.0 REUSE   every tracked clip, one at a time (REUSE_DETECTIONS: re-ground, re-track, re-stitch)
      4.1         the camera's clips (one at a time if the whole run fails)
      4.2         one clip at a time, REDO = True (the tracks changed)
      5.0         one clip at a time
      5.1         the camera's clips (one at a time if the whole run fails)
      7.0, 7.1, 7.2, 7.3 (the camera), 8.0 (every camera, so the tables hold all of them)
      group test  (cam01c only, after its 7.0) Zach's groups 1-8 traced to tonight's person_ids (G9 / G10
                  left out: built from pieces that already contained swaps). The CVAT hand count is the
                  measure from now on; the group test stays as a regression check
      9.0 review batch (REVIEW_BATCH; footage needed for the clips, else checklist only) and
      9.2 CVAT samples (CVAT_SAMPLES; footage needed), on that camera's final tracking
    then each study in EXPERIMENTS (Test/experiments/run_study.py, STAGE "both": scratch copies only; the
    report points to each study's leaderboard.md)
A clip that fails is logged and the next one runs; a later per-clip step skips the clips that failed before
it. Camera steps (7.x) run when at least one clip got through 5.0; 9.0 / 9.2 only when 7.0-7.3 and 8.0
succeeded tonight (never on stale tables). Never touches SITES_NEVER (nycbklynmetropolitan).

WRITES  Data/Sites/<SITE>/reports/overnight_<date>.log (everything every step printed, with times)
        Data/Sites/<SITE>/reports/overnight_<date>.md  (morning checklist; what ran, run times, failures;
            instances and people wide open per camera and behavior before and after, from 8.0's
            instances.csv; the review batch and samples written; cam01a start times)
        Data/Sites/<SITE>/reports/footage_manifest_before_overnight_<date>.csv (backup, when start times are filled)
        and whatever each step writes
"""
from pathlib import Path
import csv
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from project_config import load_config, keep_awake  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERAS = [  # in this order; date = the recording day (for 9.0 / 9.2)
    {"camera": "cam01c", "date": "2026-12-02", "FILL_START_TIMES": False, "DETECT_UNTRACKED": False,
     "REVIEW_BATCH": True, "CVAT_SAMPLES": True},
    {"camera": "cam01b", "date": "2026-11-19", "FILL_START_TIMES": False, "DETECT_UNTRACKED": True,
     "REVIEW_BATCH": False, "CVAT_SAMPLES": False},
    {"camera": "cam01a", "date": "2026-11-23", "FILL_START_TIMES": True, "DETECT_UNTRACKED": True,
     "REVIEW_BATCH": False, "CVAT_SAMPLES": False},
]
SITES_NEVER = ["nycbklynmetropolitan"]
# Missing start_time from the MP4 creation time. The GoPro clock was never set (creation times read
# January 2015), so the raw time of day is wrong. "anchored": creation time + the offset (real - camera
# clock) of ANCHOR_CLIP, whose start_time is known (assumes the camera clock ran on uninterrupted between the
# two recordings); "raw": the creation time as it is. The report lists both, and every other anchor.
START_TIME_SOURCE = "anchored"
ANCHOR_CLIP = "nycmancolumbuspark_20261202_cam01c_01aa"  # start 13:32 typed at ingest (1.0's START)
STEP_TIMEOUT_H = 6.0  # a step running longer than this is stopped (logged as failed)
KEEP_AWAKE = True  # keep the Mac awake until the runner finishes (plugged in)
START_AT_7 = True  # True: skip 4.0-5.1 (re-track, 4.2, features) and start each camera at 7.0, when tracks and
#                    features from an earlier run are current (2026-12-13: re-run after the 7.1 fix)
DRY_RUN = False  # True: plan, start-time estimates and counts only; runs no step, changes nothing
EXPERIMENTS = []  # experiment studies to run after the normal steps (Test/experiments/studies/<name>.yaml), each with
#                   STAGE "both"; they work on scratch copies and never change the live pipeline. [] = none
REPORT_DIR = None  # None = Data/Sites/<SITE>/reports
# ===========================================================================

STARTED = datetime.datetime.now()
STAMP = STARTED.date().isoformat()
MANIFEST = ROOT / "Data" / "footage_manifest.csv"
STEPS = {
    "4.0": ROOT / "Detection" / "processing" / "4.0_process_footage.py",
    "4.1": ROOT / "Detection" / "processing" / "4.1_check_tracks.py",
    "4.2": ROOT / "Detection" / "processing" / "4.2_lift_pose3d.py",
    "5.0": ROOT / "Detection" / "features" / "5.0_features.py",
    "5.1": ROOT / "Detection" / "features" / "5.1_check_features.py",
    "7.0": HERE / "7.0_assemble_day_and_references.py",
    "7.1": HERE / "7.1_apply_rules.py",
    "7.2": HERE / "7.2_build_route_map.py",
    "7.3": HERE / "7.3_layered_behaviors.py",
    "8.0": HERE / "8.0_build_report_tables.py",
    "9.0": HERE / "9.0_flags.py",
    "9.2": HERE / "9.2_cvat_samples.py",
    "experiment": ROOT / "Test" / "experiments" / "run_study.py",
}
# runs one script in its own process: imports it (not as __main__), sets its SETTINGS, calls main()
LAUNCHER = r"""
import importlib.util, json, sys
path, over = sys.argv[1], json.loads(sys.argv[2])
sys.argv = [path]
spec = importlib.util.spec_from_file_location("overnight_step", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for k, v in over.items():
    if not hasattr(m, k):
        raise SystemExit(f"{path}: no setting {k} (the script changed?)")
    setattr(m, k, v)
r = m.main()
if r is not None:
    print(f"__RESULT__ {r}")
"""

RUNS = []  # one dict per step run
EXPERIMENT_RESULTS = []  # (study, ok, leaderboard path)
NOTES = []  # things to say in the report


class Log:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")


def run_step(log, key, camera, settings, clip=None):
    """One script run. Returns (ok, result line or None)."""
    label = f"{key} {camera or ''}" + (f" {clip.rsplit('_', 1)[-1]}" if clip else "")
    rec = {"step": key, "camera": camera or "all", "clip": clip.rsplit("_", 1)[-1] if clip else "", "status": "",
           "minutes": 0.0, "error": ""}
    RUNS.append(rec)
    over = {"SITE": SITE, **settings}
    log(f"---- {label}: start  {json.dumps(settings)}")
    if DRY_RUN:
        rec["status"] = "dry run"
        return True, None
    t0 = time.time()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, "-c", LAUNCHER, str(STEPS[key]), json.dumps(over)], cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    killed = []
    timer = threading.Timer(STEP_TIMEOUT_H * 3600, lambda: (killed.append(True), proc.kill()))
    timer.start()
    result, tail = None, []
    for line in proc.stdout:
        line = line.rstrip("\n")
        for part in line.split("\r")[-1:]:  # progress bars: keep the last state
            log.fh.write(f"    {part}\n")
            tail = (tail + [part])[-15:]
            if part.startswith("__RESULT__ "):
                result = part[len("__RESULT__ "):]
    code = proc.wait()
    timer.cancel()
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    rec["status"] = "ok" if code == 0 else ("timed out" if killed else "FAILED")
    if killed:
        rec["error"] = f"stopped after STEP_TIMEOUT_H = {STEP_TIMEOUT_H:g} h"
    elif code != 0:
        rec["error"] = " / ".join(x.strip() for x in tail[-4:] if x.strip())[:400]
    log(f"---- {label}: {rec['status']} ({rec['minutes']} min)" + (f": {rec['error']}" if rec["error"] else ""))
    return code == 0, result


# ------------------------------------------------------------------ manifest
def manifest_rows():
    with open(MANIFEST, newline="") as fh:
        r = csv.DictReader(fh)
        return r.fieldnames, list(r)


def camera_rows(camera):
    return [r for r in manifest_rows()[1] if r["site_id"] == SITE and r["camera_position_id"] == camera]


def creation_time(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, timeout=60).stdout.strip()
    if not out:
        return None
    return datetime.datetime.fromisoformat(out.replace("Z", "").split(".")[0])


def footage_file(cfg, row):
    base = cfg["footage_root"] / "raw_video" if cfg["footage_root"] else None
    p = base / row["filename"] if base else None
    return p if p and p.exists() else None


def anchors(log):
    """{clip_id: offset (real - camera clock)} for the first clip of every recording on this site that has a
    start_time and a readable MP4."""
    _, rows = manifest_rows()
    out = {}
    by_rec = {}
    for r in rows:
        if r["site_id"] == SITE and r["start_time"]:
            by_rec.setdefault(r["recording_id"] or r["clip_id"], []).append(r)
    for rec, rs in by_rec.items():
        r = sorted(rs, key=lambda r: r["chapter"] or r["clip_id"])[0]
        cfg = load_config(SITE, r["camera_position_id"])
        f = footage_file(cfg, r)
        ct = creation_time(f) if f else None
        if ct:
            real = datetime.datetime.fromisoformat(f"{r['date']} {r['start_time']}")
            out[r["clip_id"]] = (real - ct, r)
    return out


def fill_start_times(log, camera, mounted):
    """Fill blank start_time for this camera from creation time (+ anchor offset). Returns report rows."""
    rows_cam = camera_rows(camera)
    todo = [r for r in rows_cam if not r["start_time"].strip()]
    if not todo:
        NOTES.append(f"{camera}: every clip already has a start_time")
        return []
    if not mounted:
        NOTES.append(f"{camera}: start times NOT filled: the footage drive is not mounted ({len(todo)} clips blank); "
                     f"7.0 / 8.0 can't place {camera} in time")
        return []
    cfg = load_config(SITE, camera)
    anc = anchors(log)
    if START_TIME_SOURCE == "anchored" and ANCHOR_CLIP not in anc:
        NOTES.append(f"{camera}: anchor {ANCHOR_CLIP} has no start_time or MP4: start times NOT filled")
        return []
    table, new = [], {}
    for r in todo:
        f = footage_file(cfg, r)
        ct = creation_time(f) if f else None
        row = {"clip_id": r["clip_id"], "date_in_manifest": r["date"], "duration_s": r["duration_s"],
               "creation_time_raw": ct.isoformat(sep=" ") if ct else "no MP4 / no tag"}
        for a, (off, ar) in anc.items():
            row[f"via {ar['camera_position_id']} {a.rsplit('_', 1)[-1]} ({ar['start_time']})"] = (ct + off).isoformat(sep=" ") if ct else ""
        if ct:
            est = ct + anc[ANCHOR_CLIP][0] if START_TIME_SOURCE == "anchored" else ct
            row["written"] = est.strftime("%H:%M:%S")
            row["date_check"] = "date matches" if est.date().isoformat() == r["date"] else f"DATE DIFFERS ({est.date()})"
            new[r["clip_id"]] = (row["written"], row["date_check"])
        table.append(row)
    if new and not DRY_RUN:
        fields, rows = manifest_rows()
        backup = report_dir() / f"footage_manifest_before_overnight_{STAMP}.csv"
        if not backup.exists():
            shutil.copy2(MANIFEST, backup)
        how = (f"creation time + {ANCHOR_CLIP.rsplit('_', 2)[-2]} {ANCHOR_CLIP.rsplit('_', 1)[-1]} offset"
               if START_TIME_SOURCE == "anchored" else "raw creation time")
        for r in rows:
            if r["clip_id"] in new:
                r["start_time"] = new[r["clip_id"]][0]
                r["notes"] = (r["notes"] + "; " if r["notes"] else "") + f"start_time estimated {STAMP} by run_overnight ({how}): check"
        with open(MANIFEST, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        log(f"{camera}: start_time written for {len(new)} clips ({how}); manifest backed up to {backup.name}")
    return table


# ------------------------------------------------------------------ counts
def counts(tables_csv):
    if not tables_csv.exists():
        return pd.DataFrame()
    i = pd.read_csv(tables_csv, low_memory=False, usecols=["camera", "behavior", "person_id", "status", "counted"])
    g = i.groupby(["camera", "behavior"])
    return pd.DataFrame({"instances": g.size(), "people": g.person_id.nunique(),
                         "evaluated": g.status.apply(lambda s: int((s == "evaluated").sum()))})


def report_dir():
    return Path(REPORT_DIR) if REPORT_DIR else ROOT / "Data" / "Sites" / SITE / "reports"


def min_duration_s():
    m = re.search(r"^MIN_DURATION_S = ([\d.]+)", STEPS["4.0"].read_text(), re.M)
    return float(m.group(1)) if m else 5.0


# ------------------------------------------------------------------ group test (cam01c, Zach's groups 1-8)
# Zach's groups 1-8 (people he marked as one person each), as detections (frame, det) of the run they were
# defined on; a tracking-only re-run keeps (frame, det), so each group can be traced to tonight's person_ids.
# G9-G11 are left out: they were built from pieces that already contained swaps, so they no longer measure anything.
GROUP_TEST_CAMERA = "cam01c"
GROUP_TEST_REF = "group_test_groups1-8_reference.csv"  # in that camera's checks/
GROUP_TEST_EARLIER = {  # person_ids per group in group tests 2 / 3 / 4 (checks/group_test_2026-12-12*.md)
    "all-day sitter": (7, 7, 7), "g2": (3, 3, 3), "g3": (3, 3, 3), "g4": (4, 4, 5),
    "g5": (2, 2, 2), "g6": (3, 3, 3), "g7": (2, 2, 2), "g8": (2, 2, 2)}


def group_test_table(cfg):
    """(table: person_ids per group now, with the earlier tests, and a total row; detail lines). Also called by the
    experiment bench (Test/experiments/) on a scratch cfg."""
    ref = pd.read_csv(cfg["checks_dir"] / GROUP_TEST_REF)
    day = pd.read_csv(_day_csv(cfg), usecols=["clip_id", "track_id", "person_id"])
    pm = {(c, int(t)): p for c, t, p in zip(day.clip_id, day.track_id, day.person_id)}
    rows, detail = [], []
    tracks = {}
    for g, gref in ref.groupby("group", sort=False):
        persons, pieces = set(), []
        for (clip, piece), pr in gref.groupby(["clip_id", "piece"], sort=False):
            if clip not in tracks:
                tracks[clip] = pd.read_csv(cfg["detections_dir"] / f"{clip}_tracks.csv", usecols=["frame", "det", "track_id"])
            m = pr.merge(tracks[clip], on=["frame", "det"])
            m = m[m.track_id >= 0]
            ts = m.track_id.value_counts().index.tolist()
            ps = [pm.get((clip, int(t))) for t in ts]
            persons |= {p for p in ps if isinstance(p, str)}
            pieces.append(f"{piece} -> " + (", ".join(f"track {t} ({p[-6:] if isinstance(p, str) else '?'})"
                                                      for t, p in zip(ts, ps)) or "not tracked"))
        e = GROUP_TEST_EARLIER.get(g, ("?", "?", "?"))
        rows.append({"group": g, "when defined": int(gref.person_ids_when_defined.iloc[0]), "test 2": e[0], "test 3": e[1],
                     "test 4": e[2], "tonight": len(persons)})
        detail.append(f"- **{g}** ({len(persons)}): " + "; ".join(pieces))
    t = pd.DataFrame(rows)
    tot = {"group": "**total**"} | {k: f"**{pd.to_numeric(t[k], errors='coerce').sum():.0f}**" for k in t.columns[1:]}
    t = pd.concat([t, pd.DataFrame([tot])], ignore_index=True)
    return t, detail


def group_test(cfg):
    """Markdown lines: person_ids per group now (one per group is the target)."""
    t, detail = group_test_table(cfg)
    return ["## Group test (cam01c, groups 1-8)", "",
            "person_ids per group of Zach's groups 1-8 (each is one person: 8 is perfect). Groups G9 and G10 are left "
            "out: they were built from pieces that already contained swaps, so they no longer measure anything.", "",
            md_table(t), "", "Your pieces -> tonight's tracks (person ids shortened):", ""] + detail + [""]


def _day_csv(cfg):
    d = cfg["site_dir"] / "rule_results" / "day"
    found = sorted(d.glob(f"*_{GROUP_TEST_CAMERA}_day.csv"))
    if not found:
        raise FileNotFoundError(f"no *_{GROUP_TEST_CAMERA}_day.csv in {d}")
    return found[-1]


# ------------------------------------------------------------------ one camera
def run_camera(log, spec, mounted, out):
    cam, date = spec["camera"], spec["date"]
    log(f"======== {cam} ({date}) ========")
    cfg = load_config(SITE, cam)
    res = {"camera": cam, "start_times": [], "batch": None, "samples": [], "failed_clips": set()}
    out[cam] = res
    if spec.get("FILL_START_TIMES"):
        res["start_times"] = fill_start_times(log, cam, mounted)
    rows = camera_rows(cam)
    if spec.get("DETECT_UNTRACKED"):
        untracked = [r for r in rows if r["tracked"].strip().lower() != "yes"]
        short = [r for r in untracked if float(r["duration_s"] or 0) < min_duration_s()]
        for r in short:
            NOTES.append(f"{cam} {r['clip_id'].rsplit('_', 1)[-1]}: not detected: {r['duration_s']} s long, under 4.0's "
                         f"MIN_DURATION_S ({min_duration_s():g} s): a false start")
        todo = [r for r in untracked if r not in short]
        if todo and not mounted:
            NOTES.append(f"{cam}: {len(todo)} untracked clips NOT detected: the footage drive is not mounted")
        elif todo:
            for r in todo:
                run_step(log, "4.0", cam, {"CAMERA": cam, "CLIPS": [r["clip_id"]], "REUSE_DETECTIONS": False,
                                           "REDO": False, "KEEP_AWAKE": False}, r["clip_id"])
    tracked = [r["clip_id"] for r in camera_rows(cam) if r["tracked"].strip().lower() == "yes"
               and (cfg["detections_dir"] / f"{r['clip_id']}_tracks.csv").exists()]
    detected_now = {x["clip"] for x in RUNS if x["step"] == "4.0" and x["camera"] == cam and x["status"] == "ok"}
    if not tracked:
        NOTES.append(f"{cam}: no tracked clips: nothing else run")
        return res
    failed = res["failed_clips"]

    def per_clip(key, settings):
        for c in tracked:
            if c in failed:
                continue
            ok, _ = run_step(log, key, cam, {"CAMERA": cam, "CLIPS": [c], **settings}, c)
            if not ok:
                failed.add(c)

    def whole_or_per_clip(key, settings):
        ok, _ = run_step(log, key, cam, {"CAMERA": cam, "CLIPS": [c for c in tracked if c not in failed], **settings})
        if not ok:
            log(f"{key} {cam}: the whole run failed; one clip at a time")
            for c in tracked:
                if c not in failed:
                    run_step(log, key, cam, {"CAMERA": cam, "CLIPS": [c], **settings}, c)  # checks: a failure here doesn't stop a clip

    if START_AT_7:
        NOTES.append(f"{cam}: 4.0-5.1 skipped (START_AT_7): tracks and features from the earlier run are used")
    else:
        for c in tracked:
            if c.rsplit("_", 1)[-1] in detected_now:
                continue  # just detected: 4.0 already tracked it
            ok, _ = run_step(log, "4.0", cam, {"CAMERA": cam, "CLIPS": [c], "REUSE_DETECTIONS": True, "REDO": False,
                                               "KEEP_AWAKE": False}, c)
            if not ok:
                failed.add(c)
        whole_or_per_clip("4.1", {})
        per_clip("4.2", {"REDO": True, "KEEP_AWAKE": False})
        per_clip("5.0", {"KEEP_AWAKE": False})
        whole_or_per_clip("5.1", {})
    if len(failed) == len(tracked):
        NOTES.append(f"{cam}: every clip failed before 7.0: camera steps not run")
        return res
    cam_ok = True
    for key, st in (("7.0", {"CAMERA": cam}), ("7.1", {"CAMERA": cam, "DATES": "all"}), ("7.2", {"CAMERA": cam}),
                    ("7.3", {"CAMERA": cam, "DATES": "all"})):
        ok, r = run_step(log, key, cam, st)
        cam_ok &= ok
        if key == "7.1" and ok and r:  # 7.1 scores each behavior on its own: say which failed or were skipped
            NOTES.append(f"{cam}: 7.1 {r}")
        if key == "7.0" and cam == GROUP_TEST_CAMERA and not DRY_RUN:
            if not ok:
                NOTES.append(f"{cam}: group test NOT run: 7.0 failed (person_ids would be stale)")
            else:
                try:
                    res["group_test"] = group_test(cfg)
                except Exception as e:
                    NOTES.append(f"{cam}: group test failed: {type(e).__name__}: {e}")
    ok80, _ = run_step(log, "8.0", None, {"DATES": None, "CAMERAS": None})
    fresh = cam_ok and ok80 and not DRY_RUN
    if spec.get("REVIEW_BATCH"):
        if not fresh and not DRY_RUN:
            NOTES.append(f"{cam}: 9.0 review batch NOT made: 7.0-7.3 or 8.0 failed tonight (it would use stale tables)")
        else:
            st = {"CAMERAS": [cam], "DATES": [date], "KEEP_AWAKE": False, "RENDER": bool(mounted)}
            if not mounted:
                NOTES.append(f"{cam}: 9.0 batch made WITHOUT clips (checklist only): the footage drive is not mounted")
            ok, r = run_step(log, "9.0", cam, st)
            res["batch"] = r if ok else None
    if spec.get("CVAT_SAMPLES"):
        if not mounted:
            NOTES.append(f"{cam}: 9.2 CVAT samples NOT written: the footage drive is not mounted")
        elif not fresh and not DRY_RUN:
            NOTES.append(f"{cam}: 9.2 CVAT samples NOT written: 7.0-7.3 or 8.0 failed tonight")
        else:
            ok, r = run_step(log, "9.2", cam, {"CAMERA": cam, "DATE": date, "KEEP_AWAKE": False})
            if ok and r:
                res["samples"] = r.split("; ")
    return res


# ------------------------------------------------------------------ report
def md_table(df):
    if df is None or not len(df):
        return "(none)"
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    L = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    L += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(L)


def write_report(log, out, before, after, mounted, crashed):
    ended = datetime.datetime.now()
    R = pd.DataFrame(RUNS)
    batch = next((r["batch"] for r in out.values() if r.get("batch")), None)
    samples = [s for r in out.values() for s in r.get("samples", [])]
    st_rows = [x for r in out.values() for x in r.get("start_times", [])]
    L = [f"# Overnight run: {SITE} ({STAMP})", "",
         f"{STARTED:%Y-%m-%d %H:%M} to {ended:%Y-%m-%d %H:%M} ({(ended - STARTED).total_seconds() / 3600:.1f} h)"
         + ("  **DRY RUN: nothing was run or changed**" if DRY_RUN else "") + f". Log: `{log.path.name}`.", "",
         "## Morning checklist", "",
         "1. **Review the batch**: " + (f"`{batch}`" if batch else "**no batch was made tonight** (see failures)")
         + ": watch the clips, fill in `checklist.csv` (answer yes / no / unsure / tracking_wrong), then run "
           "`Naming_Behaviors/9.1_import_review.py`, then open `Naming_Behaviors/Train_Behaviors/calibrate_rules.ipynb`.",
         "2. **CVAT samples**: " + (", ".join(f"`{s}`" for s in samples) if samples else "**none written tonight**")
         + ": follow each folder's README.md, export `annotations_gt.zip` into it, then run "
           "`Test/count_check/count_check.ipynb`.",
         "3. **Check cam01a's start times** (table below): the GoPro clock was never set, so they are estimates. "
         "If one is wrong, correct `start_time` in `Data/footage_manifest.csv` and re-run 7.0 -> 8.0 for cam01a.", ""]
    if crashed:
        L += [f"**The runner itself stopped early:** `{crashed}`", ""]
    fails = R[R.status.isin(["FAILED", "timed out"])] if len(R) else R
    L += ["## Failures", "", md_table(fails[["step", "camera", "clip", "status", "minutes", "error"]]) if len(fails) else "None.", ""]
    if NOTES:
        L += ["## Notes", ""] + [f"- {n}" for n in NOTES] + [""]
    for r in out.values():
        L += r.get("group_test", [])
    L += ["## Tracking measure from now on", "",
          "The CVAT hand count is the measure of tracking from now on (`Test/count_check/count_check.ipynb` on the "
          "9.2 samples): people counted by hand in sample frames against the pipeline's boxes. The group test above "
          "is kept only as a regression check on groups 1-8.", ""]
    if EXPERIMENT_RESULTS:
        L += ["## Experiments", ""]
        for name, ok, r in EXPERIMENT_RESULTS:
            L.append(f"- `{name}`: " + (f"leaderboard `{r}`" if ok and r else "**FAILED** (see Failures and the log); "
                                        f"partial results in `Test/experiments/results/{name}/`"))
        L.append("")
    L += ["## Footage drive", "", "mounted" if mounted else "**NOT mounted**: detection, review clips and CVAT samples skipped", ""]
    L += ["## Counts, wide open (8.0 instances.csv): before -> after", ""]
    if len(before) or len(after):
        idx = before.index.union(after.index)
        b, a = before.reindex(idx), after.reindex(idx)
        num = lambda v: "-" if pd.isna(v) else str(int(v))
        c = pd.DataFrame({k: [f"{num(x)} -> {num(y)}" for x, y in zip(b[k], a[k])] for k in ("instances", "people", "evaluated")},
                         index=idx)
        L += [md_table(c), "",
              "people = distinct person_ids with an instance of that behavior (any status, any confidence).", ""]
    L += ["## Written", "", f"- review batch: {batch or 'none'}", f"- CVAT samples: {', '.join(samples) or 'none'}", ""]
    if st_rows:
        L += ["## cam01a start times", "",
              f"Written: **{START_TIME_SOURCE}**" + (f" on `{ANCHOR_CLIP}`" if START_TIME_SOURCE == "anchored" else "")
              + ". The GoPro clock reads January 2015; within one camera it keeps time (chapter starts are a chapter's "
                "length apart), so a clip whose start is known gives the offset. Anchors disagree with each other when a "
                "typed start was rounded or the clock was reset between recordings: compare the columns.", "",
              md_table(pd.DataFrame(st_rows)), ""]
    L += ["## What ran", ""]
    if len(R):
        t = R.groupby(["camera", "step"], sort=False).agg(runs=("status", "size"), ok=("status", lambda s: int((s == "ok").sum())),
                                                        minutes=("minutes", "sum")).reset_index()
        L += [md_table(t), ""]
    path = report_dir() / f"overnight_{STAMP}.md"
    path.write_text("\n".join(L) + "\n")
    log(f"report: {path}")
    return path


def main():
    if SITE in SITES_NEVER:
        raise SystemExit(f"{SITE} is in SITES_NEVER: not run")
    log = Log(report_dir() / f"overnight_{STAMP}.log")
    log(f"==== overnight run {SITE} {'(DRY RUN) ' if DRY_RUN else ''}started; python {sys.executable}")
    cfg0 = load_config(SITE, CAMERAS[0]["camera"])
    mounted = bool(cfg0["footage_root"]) and (cfg0["footage_root"] / "raw_video").exists()
    log(f"footage drive: {'mounted' if mounted else 'NOT mounted'} ({cfg0['footage_root']})")
    tables_csv = ROOT / "Data" / "Sites" / SITE / "reports" / "tables" / "instances.csv"
    before = counts(tables_csv)
    out, crashed = {}, None
    try:
        for spec in CAMERAS:
            try:
                run_camera(log, spec, mounted, out)
            except Exception as e:  # the runner's own error: log it, go on with the next camera
                err = f"{type(e).__name__}: {e}"
                log(f"RUNNER ERROR {spec['camera']}: {err}\n" + traceback.format_exc())
                NOTES.append(f"{spec['camera']}: the runner hit an error and moved on to the next camera: {err}")
    except KeyboardInterrupt:
        crashed = "stopped by hand"
    if EXPERIMENTS and not crashed:
        for name in EXPERIMENTS:
            # the bench checks that nothing live changed while it ran; this runner's own log is written meanwhile
            ok, r = run_step(log, "experiment", None, {"STUDY": name, "STAGE": "both", "KEEP_AWAKE": False,
                                                      "IGNORE_LIVE": [f"reports/overnight_{STAMP}.*"]})
            EXPERIMENT_RESULTS.append((name, ok, r))
    after = counts(tables_csv)
    return write_report(log, out, before, after, mounted, crashed)


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE and not DRY_RUN)
    main()
