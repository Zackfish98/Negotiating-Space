"""9.2 CVAT samples: short stretches of footage, pre-filled from OUR pipeline, to correct by hand in CVAT and
score with Test/count_check/count_check.ipynb (how well tracking counts people, and how well the rules call
posture).

HOW TO USE: run the pipeline through 8.0 first (the samples must show the final tracking), set SITE, CAMERA,
DATE and SAMPLES in SETTINGS below, connect the footage drive, then press Run (play button). No Terminal
input. Then follow the README.md written into each sample folder (CVAT in the browser), export into that
folder as annotations_gt.zip, and run Test/count_check/count_check.ipynb.

Each sample (as Data/Sites/nycmancolumbuspark/cam01a/review/label_S1_2fps/, the capture-settings test):
    frames      the clip's frames every 1 / fps seconds from start to end, each snapped to the nearest frame
                4.0 processed (so every pre-filled box was really measured on that frame)
    pre-fill    one CVAT track per person: person_id from 7.0's day table (one id across 4.0's track pieces
                and chapters), boxes from 4.0 (inside the study area: 4.0's in_study_area), and a mutable
                posture attribute: sitting / standing / walking / leaning / other / unknown, pre-filled from
                the rule results (8.0's instances.csv): sitting / standing where that behavior passes
                (status evaluated, confidence >= PASS_CONFIDENCE; both: the more confident), else walking
                where Traveling Through passes or the 5.0 speed >= WALK_SPEED_MS, else unknown
    who         "all": every person (identity + posture); "sitters": only people with a Sitting instance
                (any status or confidence) overlapping the stretch; the README asks to add sitters the
                pipeline missed
WRITES  <CAMERA>/review/<name>/ (git-ignored: the frames show people)
        images/ + images.zip         the frames (frame_<clip frame>.jpg)
        annotations_prefill.xml/.zip CVAT for video 1.1
        pipeline_boxes.csv           what the pipeline said on each frame (person_id, track_id, box, posture
                                     and why): the scoring compares the hand labels with this, not with the
                                     pre-fill (which the hand labels replace)
        label_manifest.json          task frame <-> clip frame, settings, and the date of every input
        README.md                    the CVAT steps
        A folder with an annotations_gt.zip (hand work) is never touched; one with images.zip is rebuilt only
        with FORCE = True.
READS   <CAMERA>/detections/<clip_id>_tracks.csv (4.0), rule_results/day/<site>_<date>_<camera>_day.csv (7.0),
        reports/tables/instances.csv (8.0), <CAMERA>/features/<clip_id>_features_frames.csv (5.0: speed),
        Data/footage_manifest.csv, the footage
"""
from pathlib import Path
import sys
import csv
import json
import shutil
import zipfile
import datetime
import importlib.util

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from project_config import load_config, clip_path, keep_awake  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
DATE = "2026-12-02"
SAMPLES = [  # name, clip (chapter suffix), start / end (m:ss in the clip), fps labelled, who ("all" / "sitters")
    {"name": "full_01ad_0200-0400_1fps", "clip": "01ad", "start": "2:00", "end": "4:00", "fps": 1, "who": "all"},
    {"name": "sitters_01ae_0000-0200", "clip": "01ae", "start": "0:00", "end": "2:00", "fps": 1, "who": "sitters"},
    {"name": "sitters_01ab_0600-0800", "clip": "01ab", "start": "6:00", "end": "8:00", "fps": 1, "who": "sitters"},
]
PASS_CONFIDENCE = 0.5  # a behavior "passes" at this confidence (status evaluated)
WALK_SPEED_MS = 0.5  # pre-fill walking at or above this 5.0 speed when Traveling Through doesn't pass
POSTURES = ["sitting", "standing", "walking", "leaning", "other", "unknown"]
JPEG_QUALITY = 95
FORCE = False  # True: rebuild samples that already have images.zip (never ones with annotations_gt.zip)
KEEP_AWAKE = True
OUT_ROOT = None  # None = Data/Sites/<SITE>/<CAMERA>/review
TABLES_DIR = None  # None = Data/Sites/<SITE>/reports/tables
# ===========================================================================

TODAY = datetime.date.today().isoformat()
TRACK_COLS = ["frame", "t_s", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "track_id", "in_study_area"]


def secs(mss):
    m, s = str(mss).split(":")
    return int(m) * 60 + float(s)


def mtime(p):
    return datetime.datetime.fromtimestamp(Path(p).stat().st_mtime).isoformat(timespec="minutes") if Path(p).exists() else None


def labels_json():
    return [{"name": "person", "attributes": [{"name": "posture", "mutable": True, "input_type": "select",
                                               "default_value": "unknown", "values": POSTURES}]}]


def clip_starts():
    spec = importlib.util.spec_from_file_location("report_tables_80", HERE / "8.0_build_report_tables.py")
    m80 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m80)
    cov = m80.manifest_clips(SITE, [])
    return dict(zip(cov.clip_id, cov.clip_start_s))


def posture_table(boxes, inst, speed, clip_start):
    """posture + why, per pipeline box (person_id, clock t)."""
    ev = inst[(inst.status == "evaluated") & (inst.confidence >= PASS_CONFIDENCE)]
    by = {b: g.groupby("person_id") for b, g in ev.groupby("behavior")}
    out_p, out_w = [], []
    for r in boxes.itertuples():
        t = clip_start + r.t_s
        best = None
        for b in ("sitting", "standing"):
            g = by.get(b)
            if g is None or r.person_id not in g.groups:
                continue
            x = g.get_group(r.person_id)
            x = x[(x.start_s <= t) & (x.end_s >= t)]
            if len(x) and (best is None or x.confidence.max() > best[1]):
                best = (b, float(x.confidence.max()))
        if best:
            out_p.append(best[0]), out_w.append(f"{best[0]} {best[1]:.2f}")
            continue
        g = by.get("traveling_through")
        if g is not None and r.person_id in g.groups:
            x = g.get_group(r.person_id)
            x = x[(x.start_s <= t) & (x.end_s >= t)]
            if len(x):
                out_p.append("walking"), out_w.append(f"traveling_through {x.confidence.max():.2f}")
                continue
        v = speed.get((int(r.track_id), int(r.frame)), np.nan)
        if np.isfinite(v) and v >= WALK_SPEED_MS:
            out_p.append("walking"), out_w.append(f"speed {v:.2f} m/s")
        else:
            out_p.append("unknown"), out_w.append("" if not np.isfinite(v) else f"speed {v:.2f} m/s")
    return out_p, out_w


def build(cfg, s, clip_start_of, inst_all, day, out_root, log):
    out = out_root / s["name"]
    if (out / "annotations_gt.zip").exists():
        log.append(f"{s['name']}: has annotations_gt.zip (hand work): not touched")
        return None
    if (out / "images.zip").exists() and not FORCE:
        log.append(f"{s['name']}: already built (FORCE = True to rebuild)")
        return None
    tag = DATE.replace("-", "")
    clip_id = f"{SITE}_{tag}_{CAMERA}_{s['clip']}"
    tp = cfg["detections_dir"] / f"{clip_id}_tracks.csv"
    if not tp.exists():
        raise SystemExit(f"No 4.0 tracks for {clip_id}")
    _, vpath = clip_path(cfg, clip_id)
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    df = pd.read_csv(tp, usecols=TRACK_COLS)
    grid = np.sort(df.frame.unique())
    t0, t1 = secs(s["start"]), secs(s["end"])
    want = [round((t0 + k / s["fps"]) * fps) for k in range(int(round((t1 - t0) * s["fps"])))]
    frames = sorted({int(grid[np.abs(grid - f).argmin()]) for f in want if f < n_total})
    snap = max(abs(int(grid[np.abs(grid - f).argmin()]) - f) for f in want if f < n_total)
    task_idx = {f: k for k, f in enumerate(frames)}

    # pipeline boxes on those frames
    b = df[df.frame.isin(frames) & (df.track_id >= 0) & df.in_study_area.astype(str).eq("True")].copy()
    d = day[day.clip_id == clip_id]
    pid = {int(t): p for t, p in zip(d.track_id, d.person_id)}
    b["person_id"] = [pid.get(int(t), f"{CAMERA}_{s['clip']}_track{int(t)}_not_in_day_table") for t in b.track_id]
    cs = clip_start_of[clip_id]
    inst = inst_all[(inst_all.camera == CAMERA) & (inst_all.date == DATE)]
    if s["who"] == "sitters":
        sit = inst[(inst.behavior == "sitting") & (inst.start_s <= cs + t1) & (inst.end_s >= cs + t0)]
        b = b[b.person_id.isin(set(sit.person_id))]
    fp = cfg["features_dir"] / f"{clip_id}_features_frames.csv"
    speed = {}
    if fp.exists():
        f = pd.read_csv(fp, usecols=["track_id", "clip_frame", "speed"])  # 5.0's clip_frame = 4.0's frame
        f = f[f.clip_frame.isin(frames)]
        speed = {(int(t), int(fr)): v for t, fr, v in zip(f.track_id, f.clip_frame, f.speed)}
    else:
        log.append(f"{s['name']}: no 5.0 features (speed) for {clip_id}: walking only from Traveling Through")
    b["posture"], b["posture_from"] = posture_table(b, inst, speed, cs)
    persons = sorted(b.person_id.unique())
    cvat_id = {p: k for k, p in enumerate(persons)}
    b["cvat_track_id"] = b.person_id.map(cvat_id)
    b["task_frame"] = b.frame.map(task_idx)

    if out.exists() and FORCE:
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    # frames (named by clip frame; CVAT orders them by name)
    names, wanted, i = [], set(frames), frames[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    while i <= frames[-1]:
        if not cap.grab():
            break
        if i in wanted:
            ok, img = cap.retrieve()
            if ok:
                names.append(f"frame_{i:06d}.jpg")
                cv2.imwrite(str(out / "images" / names[-1]), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        i += 1
    cap.release()
    if len(names) != len(frames):
        raise SystemExit(f"{s['name']}: read {len(names)} of {len(frames)} frames from {vpath}")
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:
        for n in names:
            z.write(out / "images" / n, n)

    # CVAT for video 1.1: one track per person; outside="1" where they are absent
    L = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
    for p in persons:
        g = b[b.person_id == p].sort_values("task_frame")
        ks = list(g.task_frame)
        L.append(f'  <track id="{cvat_id[p]}" label="person" source="auto">')
        for k, r in zip(ks, g.itertuples()):
            box = f'xtl="{r.x1:.1f}" ytl="{r.y1:.1f}" xbr="{r.x2:.1f}" ybr="{r.y2:.1f}" z_order="0"'
            L.append(f'    <box frame="{k}" outside="0" occluded="0" keyframe="1" {box}>'
                     f'<attribute name="posture">{r.posture}</attribute></box>')
            if k + 1 not in ks and k + 1 < len(frames):
                L.append(f'    <box frame="{k + 1}" outside="1" occluded="0" keyframe="1" {box}>'
                         f'<attribute name="posture">{r.posture}</attribute></box>')
        L.append("  </track>")
    L.append("</annotations>")
    (out / "annotations_prefill.xml").write_text("\n".join(L) + "\n")
    with zipfile.ZipFile(out / "annotations_prefill.zip", "w") as z:
        z.write(out / "annotations_prefill.xml", "annotations.xml")
    b.sort_values(["task_frame", "cvat_track_id"])[
        ["task_frame", "frame", "t_s", "cvat_track_id", "person_id", "track_id", "x1", "y1", "x2", "y2", "foot_x",
         "foot_y", "posture", "posture_from"]].rename(columns={"frame": "clip_frame"}).to_csv(out / "pipeline_boxes.csv", index=False)

    tables = Path(TABLES_DIR) if TABLES_DIR else ROOT / "Data" / "Sites" / SITE / "reports" / "tables"
    day_p = cfg["site_dir"] / "rule_results" / "day" / f"{SITE}_{tag}_{CAMERA}_day.csv"
    stale = [n for n, p in (("7.0 day table", day_p), ("8.0 instances.csv", tables / "instances.csv"))
             if mtime(p) and mtime(p) < mtime(tp)]
    if stale:
        log.append(f"{s['name']}: WARNING: 4.0 tracks are newer than the {' and '.join(stale)}: person ids and postures "
                   f"may not match the boxes (re-run 7.0 -> 8.0 first)")
    man = {"sample": s["name"], "who": s["who"], "site": SITE, "camera": CAMERA, "date": DATE, "clip_id": clip_id,
           "start": s["start"], "end": s["end"], "fps_labelled": s["fps"], "clip_fps": fps, "frames": frames,
           "max_snap_frames": int(snap), "task_frame_to_clip_frame": {k: f for f, k in task_idx.items()},
           "clip_clock_start_s": cs, "labels": labels_json(),
           "prefill": f"9.2: 4.0 boxes inside the study area, person_id from 7.0's day table, posture from rule results "
                      f"(pass = evaluated and confidence >= {PASS_CONFIDENCE}; walking also from speed >= {WALK_SPEED_MS} m/s)"
                      + ("; only people with a Sitting instance overlapping the stretch" if s["who"] == "sitters" else ""),
           "prefill_tracks": len(persons), "prefill_boxes": int(len(b)),
           "prefill_postures": b.posture.value_counts().to_dict(),
           "inputs": {"tracks_4.0": mtime(tp), "day_table_7.0": mtime(day_p), "instances_8.0": mtime(tables / "instances.csv"),
                      "features_5.0": mtime(fp)}, "stale_inputs": stale, "made": TODAY}
    json.dump(man, open(out / "label_manifest.json", "w"), indent=1, default=str)
    (out / "README.md").write_text(readme(s, clip_id, len(frames), len(persons), len(b)))
    log.append(f"{s['name']}: {len(frames)} frames, {len(persons)} people pre-filled ({len(b)} boxes; postures "
               f"{man['prefill_postures']}) -> {out}")
    return out


def readme(s, clip_id, n_frames, n_people, n_boxes):
    sitters = s["who"] == "sitters"
    task = f"{CAMERA}_{s['name']}_gt"
    what = ("**only people who sit at some point** (pre-filled: everyone the pipeline has a Sitting instance for in "
            "this stretch)" if sitters else "**every person**")
    L = [f"# CVAT sample: {CAMERA} {s['name']}", "",
         f"{n_frames} raw frames from `{clip_id}`, {s['start']}-{s['end']} at {s['fps']} fps (frame names are the clip's "
         f"frame numbers). Pre-filled from our pipeline: {n_people} people ({n_boxes} boxes), one track per person_id "
         f"(7.0), boxes from 4.0, and a `posture` on every box from the rule results. Your job is to **correct**, not "
         f"to draw from scratch. Label {what}, feet inside the study area.", "",
         "## 1. Create the task (CVAT in the browser, e.g. app.cvat.ai)",
         f"1. **Tasks -> + -> Create a new task.** Name: `{task}`.",
         "2. **Labels -> Raw**, paste this, then **Done**:", "   ```json", "   " + json.dumps(labels_json()), "   ```",
         "3. **Select files -> My computer ->** `images.zip` (this folder).",
         "4. **Advanced configuration:** Image quality **95**. Leave sorting as lexicographical.",
         "5. **Submit & Open**, then open the job.", "",
         "## 2. Load the pre-fill",
         "**Menu -> Upload annotations ->** format **CVAT 1.1** -> `annotations_prefill.zip` -> OK (replace).", "",
         "## 3. Correct it", "",
         "| Task | How (CVAT keys) |", "|---|---|"]
    if sitters:
        L += ["| **Delete people who never sit** in this stretch | select the track, **Delete** |",
              "| **Add sitters the pipeline missed** | **N** to draw a new track box, correct it on later frames |"]
    L += ["| **One ID per real person** across all frames. Pieces of the same person -> join them | select a track, "
          "**M** (merge), click the other pieces, **M** again |",
          "| Two people sharing one ID -> split | on the frame where it jumps: **Split** (track menu), merge the pieces "
          "into the right people |",
          "| Wrong box (not a person) | select, **Delete** |"]
    if not sitters:
        L += ["| Person missing | **N** to draw a new track box, then correct it on later frames |"]
    L += ["| Person fully hidden on a frame | that frame: **O** (outside); don't delete the track |",
          "| Partly hidden but visible | keep the box, **Q** (occluded) |",
          "| Box fit | tight around the **visible** body, feet included when visible |",
          "| **posture** on every box | sitting / standing (still, upright) / walking / leaning (on something) / "
          "other (squatting, lying, cycling, ...) / **unknown = can't tell** from the frame. Correct it where the "
          "pre-fill is wrong (it changes from that frame on; check the next frames) |", "",
          "ID numbers don't need to mean anything; they only need to stay the same for the same person.", "",
          "## 4. Export",
          "**Menu -> Export job dataset ->** format **CVAT for video 1.1** (images **off**) -> save the zip into **this "
          "folder** as `annotations_gt.zip`.", "",
          "Then run `Test/count_check/count_check.ipynb`: tracking (pieces per real person, merges, misses, study area "
          "only) and behavior (posture per frame, people who sat).", "",
          "Files: `images/` + `images.zip` (frames), `annotations_prefill.zip` / `.xml` (the pre-fill), "
          "`pipeline_boxes.csv` (what the pipeline said, for the scoring), `label_manifest.json` (task frame <-> clip "
          "frame, inputs). Everything in `review/` is git-ignored (frames show people).", ""]
    return "\n".join(L)


def main():
    cfg = load_config(SITE, CAMERA)
    out_root = Path(OUT_ROOT) if OUT_ROOT else cfg["review_dir"]
    tables = Path(TABLES_DIR) if TABLES_DIR else ROOT / "Data" / "Sites" / SITE / "reports" / "tables"
    if not (tables / "instances.csv").exists():
        raise SystemExit(f"No {tables / 'instances.csv'}: run 8.0 first")
    inst = pd.read_csv(tables / "instances.csv", low_memory=False)
    day_p = cfg["site_dir"] / "rule_results" / "day" / f"{SITE}_{DATE.replace('-', '')}_{CAMERA}_day.csv"
    if not day_p.exists():
        raise SystemExit(f"No {day_p}: run 7.0 first")
    day = pd.read_csv(day_p)
    starts = clip_starts()
    log, written = [], []
    for s in SAMPLES:
        try:
            p = build(cfg, s, starts, inst, day, out_root, log)
            if p:
                written.append(str(p))
        except SystemExit as e:
            log.append(f"{s['name']}: FAILED: {e}")
        print(log[-1] if log else "")
    print("\n" + "\n".join(log))
    if any("FAILED" in x for x in log):
        raise SystemExit("some samples failed (above)")
    return "; ".join(written) or None


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
