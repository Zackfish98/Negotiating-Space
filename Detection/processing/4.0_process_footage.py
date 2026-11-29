"""4.0 Process footage: detect people, put their feet on the ground plan, track them.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
The heavy step: run once per clip; every later step reuses its output.

For each clip it:
  1. reads every n-th frame (PROCESS_FPS frames per second of footage),
  2. detects people with YOLOv8-pose on the raw frame (box + 17-point skeleton),
  3. maps each person's foot point (bottom-centre of the box) into site meters through the
     calibration bundle, and tags it inside / outside the study area (in_study_area: feet inside
     the outline; always measured when study_area_px.json exists, empty if it doesn't). Whether
     to use the tag is decided later (USE_STUDY_AREA in 4.1 / 5.0), so changing your mind never
     means re-running 4.0,
  4. tracks people with the GroundBased tracker (on the ground plane, in meters), then re-joins
     broken tracks by clothing hue (HUE_STITCH), so each person keeps one track_id.
     Tracker = GroundBased + Hue: the choice from the capture-settings test.
     Stitching knows WHERE a track broke (tracking_utils.stitch):
       open ground  (hidden by another person): short gaps only (STITCH_MAX_GAP_S), within walking
                    reach, nearest good colour match wins (STITCH_DIST_PER_M);
       exit         (left the frame at an edge, or walked out of detection range at the back, learned
                    from the clip): only re-joined with someone who comes in at an exit;
       obstruction  (behind a tree / pole drawn in 3.2): joined only if they come back out of the same
                    obstruction within OBSTRUCTION_MAX_GAP_S. Longer hides, up to OBSTRUCTION_LOOK_S,
                    are not joined: each colour match goes to <clip_id>_possible_links.csv with a
                    confidence (e.g. sat down behind a tree, stood up later), for the behaviors.
     When unsure, don't join: a split track costs little; two people merged corrupts every feature.
     Every join is listed in <clip_id>_joins.csv with its reason and the hidden gap.
REUSE_DETECTIONS = True redoes steps 3-4 only (no detector; minutes per clip) from the saved
detections, e.g. after drawing obstructions (3.2), changing stitch settings, or a new calibration.
Assumes the camera is still for the whole clip: stretches where it moved are cut before processing
(README 1.0) by the manifest's usable_start_s / usable_end_s; see the clip's special_note.

READS   the clips (manifest row -> file under footage_root), Data/footage_manifest.csv (fps),
        <CAMERA>/calibration_master.json (3.0), <CAMERA>/study_area_px.json (3.1; if missing, in_study_area is left empty),
        <CAMERA>/obstructions_px.json (3.2; if missing, every break is treated as open ground),
        manifest usable_start_s / usable_end_s (blank = whole clip)
WRITES  <CAMERA>/detections/<clip_id>_tracks.csv    one row per person per processed frame;
                                                    ground_x/y = box-bottom foot point on the ground
                                                    (used for tracking; 5.0 adds position_x/y)
        <CAMERA>/detections/<clip_id>_hue.csv.gz    clothing hue per detection (frame, det): lets
                                                    REUSE_DETECTIONS re-stitch without the detector
        <CAMERA>/detections/<clip_id>_joins.csv     one row per stitch join: pieces (track_id_raw),
                                                    hidden from t_end to t_start, distance, hue, reason
        <CAMERA>/detections/<clip_id>_possible_links.csv   long hides behind an obstruction NOT joined:
                                                    from_track -> to_track, gap, distance, hue,
                                                    competing candidates, confidence (0-1)
        <CAMERA>/detections/<clip_id>_report.txt    frames, people per frame, tracks, joins, run time
        <CAMERA>/checks/<clip_id>/                  check images (boxes, skeletons, track ids, study area)
        manifest: tracked = yes, process_fps
        Earlier outputs for the same clip are moved to detections/archive/ (the hue file is kept
        and reused).

Defaults come from the capture-settings test (Test/capture_settings_test/,
tracker_appearance_report_*.md): native resolution keeps small, far-away people; 5-10 fps
keeps IDs as well as higher rates on this footage; ground-plane tracking + hue keeps IDs best.
"""

import csv
import datetime
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
from project_config import clip_path, load_calibration, load_config  # noqa: E402
import homography_utils as hu  # noqa: E402
import tracking_utils as tu  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01"
CLIPS = "all"  # "all" = every manifest clip of this camera not yet tracked = yes; or a list of clip_ids
PROCESS_FPS = 10  # frames analysed per second of footage (every round(clip_fps / PROCESS_FPS)-th frame);
#                   10: confirmed by ID scoring on the labelled clip (capture-settings test, C11)
IMGSZ = None  # detector input size; None = native (1520p for the GoPro: keeps the farthest people)
MODEL = "yolov8m-pose.pt"  # detector (downloads by name the first time)
CONF = 0.20  # minimum detection confidence
HUE_STITCH = True  # GroundBased + Hue: re-join broken tracks by clothing hue, as in the capture-settings test
STITCH_TAU = (
    0.20  # hue distance under which two track pieces are joined (tuned on WILDTRACK)
)
STITCH_MAX_GAP_S = 5.0  # open ground / frame edge: longest break that can be re-joined
STITCH_MAX_SPEED_MS = (
    1.5  # ... and only if reachable at this speed (brisk walk ~1.5 m/s) ...
)
STITCH_SLACK_M = 1.0  # ... plus this much (ground-position error)
STITCH_DIST_PER_M = 0.02  # distance penalty added to the hue distance: 10 m costs as much as 0.2 of hue,
#                           so the near candidate wins over a slightly better-coloured far one
OBSTRUCTION_MAX_GAP_S = (
    30  # behind an obstruction (3.2): longest hidden stretch that is re-joined
)
OBSTRUCTION_LOOK_S = 600  # ... longer hides up to this are listed as possible links (not joined)
OBSTRUCTION_REACH_M = (
    6.0  # ... where the person was last and first seen, at most this far apart
)
#   These replaced 2.5 m/s + 2 m and hue alone (2026-11-25): in the video check of the 11 longest
#   joins (7-14 m) of 02aa / 02ab, 10 were wrong: the person was hidden by a tree or another person,
#   reappeared nearby under a new id, and a far person in similar clothes was joined instead.
#   Second video check (2026-11-28, after obstructions): hidden 22 s behind a tree = right; all 6
#   hidden 248-394 s = wrong -> OBSTRUCTION_MAX_GAP_S 600 -> 60. Open joins 5-8 m: 2 right, 2 wrong;
#   1.5 m/s keeps exactly the right ones (small sample) -> STITCH_MAX_SPEED_MS 1.8 -> 1.5.
#   Third check (2026-11-29): hidden 52 s right, 53 and 57 s wrong -> 60 -> 30 s, longer = possible links.
#   Also seen: people walking out at the back were joined to newcomers there -> the back is an exit.
REUSE_DETECTIONS = (
    True  # True: redo ground points, tracking and stitching for clips already tracked,
)
#                           from the saved detections (no detector; colour from <clip>_hue.csv.gz, or
#                           re-measured from the video with the saved boxes if that file is missing)
REDO = False  # re-process (detect again) clips already marked tracked = yes
CHECK_EVERY_S = 30  # save a check image every N seconds of footage
MIN_DURATION_S = 5  # skip clips shorter than this (false starts)
# ===========================================================================

MANIFEST = ROOT / "Data" / "footage_manifest.csv"
TODAY = datetime.date.today().isoformat()


def read_manifest():
    with open(MANIFEST, newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def write_manifest(fields, rows):
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mark_tracked(clip_id, process_fps):
    fields, rows = read_manifest()
    if "process_fps" not in fields:
        fields.append("process_fps")
    for r in rows:
        r.setdefault("process_fps", "")
        if r["clip_id"] == clip_id:
            r["tracked"] = "yes"
            r["process_fps"] = f"{process_fps:g}"
    write_manifest(fields, rows)


def pick_clips(cfg):
    _, rows = read_manifest()
    rows = [
        r
        for r in rows
        if r["site_id"] == cfg["site"] and r["camera_position_id"] == cfg["camera"]
    ]
    if CLIPS != "all":
        want = set(CLIPS)
        rows = [r for r in rows if r["clip_id"] in want]
        missing = want - {r["clip_id"] for r in rows}
        if missing:
            raise SystemExit(
                f"Not in the manifest for {cfg['site']} / {cfg['camera']}: {sorted(missing)}"
            )
    done = lambda r: r.get("tracked", "").strip().lower() == "yes"
    if REUSE_DETECTIONS:
        rows = [
            r
            for r in rows
            if done(r)
            and (cfg["detections_dir"] / f"{r['clip_id']}_tracks.csv").exists()
        ]
    elif not REDO:
        rows = [r for r in rows if not done(r)]
    return [r for r in rows if float(r.get("duration_s") or 0) >= MIN_DURATION_S]


def draw_check(img, dets, study_area, title, out):
    vis = img.copy()
    if study_area:
        cv2.polylines(
            vis, [np.array(study_area["polygon"], np.int32)], True, (0, 255, 255), 3
        )
    for r in dets.itertuples():
        col = (
            (150, 150, 150)
            if r.in_study_area is False or r.in_study_area == 0
            else (0, 200, 0)
        )
        cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 2)
        kp = np.array(
            [
                [getattr(r, f"kp{k}_x"), getattr(r, f"kp{k}_y"), getattr(r, f"kp{k}_c")]
                for k in range(17)
            ]
        )
        for a, b in tu.SKELETON:
            if kp[a, 2] >= tu.KP_MIN and kp[b, 2] >= tu.KP_MIN:
                cv2.line(
                    vis,
                    tuple(kp[a, :2].astype(int)),
                    tuple(kp[b, :2].astype(int)),
                    col,
                    2,
                )
        cv2.circle(vis, (int(r.foot_x), int(r.foot_y)), 6, col, -1)
        if r.track_id >= 0:
            cv2.putText(
                vis,
                str(int(r.track_id)),
                (int(r.x1), int(r.y1) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 0),
                5,
            )
            cv2.putText(
                vis,
                str(int(r.track_id)),
                (int(r.x1), int(r.y1) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                col,
                2,
            )
    cv2.putText(vis, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
    cv2.putText(vis, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
    cv2.imwrite(str(out), vis)


def clip_frames(row, n_total, clip_fps, step):
    """Processed frame numbers: multiples of step inside the usable stretch (manifest)."""
    use_from = float(
        row.get("usable_start_s") or 0
    )  # camera-movement cuts (README 1.0)
    use_to = (
        float(row["usable_end_s"]) if (row.get("usable_end_s") or "").strip() else None
    )
    i0 = int(np.ceil(use_from * clip_fps / step) * step)
    last = (
        n_total - 1
        if use_to is None
        else min(n_total - 1, int(np.floor(use_to * clip_fps)))
    )
    return use_from, use_to, i0, last


def detect_clip(path, clip_id, clip_fps, step, i0, last, model, device):
    """Detector + hue on every step-th frame from i0 to last. Returns (detections, hue, frame_size)."""
    cap = cv2.VideoCapture(str(path))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if i0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        i0 = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    t_start = time.perf_counter()
    rows, hues, frame_size, i = [], [], None, i0
    while i <= last and cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            frame_size = (img.shape[1], img.shape[0])
            boxes, conf, kps = tu.detect(
                model, img, tu.imgsz_for(img.shape, IMGSZ), CONF, device
            )
            hue = tu.hue_features(img, boxes, kps) if HUE_STITCH else [{}] * len(boxes)
            for d, (b, c, kp, h) in enumerate(zip(boxes, conf, kps, hue)):
                r = {
                    "clip_id": clip_id,
                    "frame": i,
                    "t_s": i / clip_fps,
                    "det": d,
                    "conf": float(c),
                    "x1": b[0],
                    "y1": b[1],
                    "x2": b[2],
                    "y2": b[3],
                    "foot_x": (b[0] + b[2]) / 2,
                    "foot_y": b[3],
                }
                r.update(
                    {
                        f"kp{k}_{a}": kp[k, j]
                        for k in range(17)
                        for j, a in enumerate("xyc")
                    }
                )
                rows.append(r)
                hues.append({"frame": i, "det": d, **h})
            if (i // step) % 500 == 0:
                print(
                    f"  frame {i}/{n_total}  ({(time.perf_counter() - t_start) / 60:.1f} min)",
                    end="\r",
                )
        i += 1
    cap.release()
    return pd.DataFrame(rows), pd.DataFrame(hues), frame_size


def measure_hue(path, det):
    """Clothing hue for saved detections (boxes + keypoints from the tracks file): reads only the
    frames that have detections, no detector."""
    cap = cv2.VideoCapture(str(path))
    by_frame = det.groupby("frame").indices
    frames = sorted(by_frame)
    out, i, t0 = [], frames[0], time.perf_counter()
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i:
        raise SystemExit(
            f"Could not seek to frame {i} in {path.name}: colour not measured"
        )
    want = iter(frames)
    f = next(want, None)
    while f is not None and cap.grab():
        if i == f:
            ok, img = cap.retrieve()
            if not ok:
                break
            g = det.iloc[by_frame[f]]
            kps = g[tu.KP_COLS].to_numpy(float).reshape(-1, 17, 3)
            for d, h in zip(
                g.det,
                tu.hue_features(img, g[["x1", "y1", "x2", "y2"]].to_numpy(float), kps),
            ):
                out.append({"frame": f, "det": d, **h})
            if len(out) % 2000 < len(g):
                print(
                    f"  colour: frame {f}/{frames[-1]}  ({(time.perf_counter() - t0) / 60:.1f} min)",
                    end="\r",
                )
            f = next(want, None)
        i += 1
    cap.release()
    return pd.DataFrame(out)


def process_clip(cfg, row, calib, study_area, obstructions, model, device):
    clip_id = row["clip_id"]
    if not row.get("fps", "").strip():
        raise SystemExit(
            f"{clip_id}: fps is blank in the manifest. Fill it in (or re-run 1.0_ingest_footage.py)."
        )
    clip_fps = float(row["fps"])
    out_dir = cfg["detections_dir"]
    try:
        _, path = clip_path(cfg, clip_id)
    except SystemExit as e:
        # re-stitching needs no video once the colour file exists (drive unplugged is fine)
        if not (REUSE_DETECTIONS and study_area and (out_dir / f"{clip_id}_hue.csv.gz").exists()):
            raise
        print(f"  {e}: re-stitching from the saved files; check images are not redrawn")
        path = None
    if path is not None:
        cap = cv2.VideoCapture(str(path))
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        cap.release()
    else:
        video_size = tuple(study_area["frame_size"])  # same raw pixels as the detections
        n_total = int(pd.read_csv(out_dir / f"{clip_id}_tracks.csv", usecols=["frame"]).frame.max()) + 1
    step = max(1, round(clip_fps / PROCESS_FPS))
    eff_fps = clip_fps / step
    use_from, use_to, i0, last = clip_frames(row, n_total, clip_fps, step)
    print(
        f"\n{clip_id}: {n_total} frames at {clip_fps:g} fps -> every {step}th frame ({eff_fps:.2f} fps)"
        + (
            f", usable {use_from:g}-{use_to if use_to is not None else 'end'} s"
            if use_from or use_to is not None
            else ""
        )
        + ("  [reusing saved detections]" if REUSE_DETECTIONS else "")
    )
    chk_dir = cfg["checks_dir"] / clip_id
    out_csv, out_rep = (
        out_dir / f"{clip_id}_tracks.csv",
        out_dir / f"{clip_id}_report.txt",
    )
    out_possible = out_dir / f"{clip_id}_possible_links.csv"
    out_hue, out_joins = (
        out_dir / f"{clip_id}_hue.csv.gz",
        out_dir / f"{clip_id}_joins.csv",
    )

    t_start = time.perf_counter()
    if REUSE_DETECTIONS:
        old = pd.read_csv(out_csv)
        det_cols = [
            "clip_id",
            "frame",
            "t_s",
            "det",
            "conf",
            "x1",
            "y1",
            "x2",
            "y2",
            "foot_x",
            "foot_y",
        ] + tu.KP_COLS
        df = old[det_cols].copy()
        if out_hue.exists():
            hue = pd.read_csv(out_hue)
        elif HUE_STITCH and len(df):
            print(
                "  no saved colour file: measuring clothing hue from the video with the saved boxes"
            )
            hue = measure_hue(path, df)
        else:
            hue = pd.DataFrame(columns=["frame", "det"])
        frame_size = video_size
        n_proc = len(range(i0, last + 1, step))
    else:
        df, hue, frame_size = detect_clip(
            path, clip_id, clip_fps, step, i0, last, model, device
        )
        n_proc = len(range(i0, last + 1, step))
    det_s = time.perf_counter() - t_start
    cols = (
        [
            "clip_id",
            "frame",
            "t_s",
            "det",
            "conf",
            "x1",
            "y1",
            "x2",
            "y2",
            "foot_x",
            "foot_y",
        ]
        + tu.KP_COLS
        + ["ground_x", "ground_y", "in_study_area", "track_id", "process_fps"]
    )
    joins = pd.DataFrame(columns=tu.STITCH_COLS)
    possible = pd.DataFrame(columns=tu.POSSIBLE_COLS)
    if df.empty:
        print(f"  no people detected in {clip_id}")
        df = pd.DataFrame(columns=cols)
        tracks_n = 0
    else:
        foot = df[["foot_x", "foot_y"]].to_numpy(float)
        g, R = tu.ground_and_cov(foot, (df.y2 - df.y1).to_numpy(), calib, frame_size)
        df["ground_x"], df["ground_y"] = g[:, 0], g[:, 1]
        df["in_study_area"] = (
            hu.in_study_area_px(foot, study_area, frame_size) if study_area else np.nan
        )
        df["track_id"] = tu.run_groundbased(df, g, R, eff_fps)
        df["track_id_raw"] = df["track_id"]
        if HUE_STITCH and len(hue):
            dh = df.merge(hue, on=["frame", "det"], how="left")
            tracks = tu.track_table(
                dh, frame_size=frame_size, obstructions=obstructions
            )
            joins, mapping, possible = tu.stitch(
                tracks,
                STITCH_SLACK_M,
                STITCH_TAU,
                max_speed=STITCH_MAX_SPEED_MS,
                max_gap_s=STITCH_MAX_GAP_S,
                dist_per_m=STITCH_DIST_PER_M,
                obst_max_gap_s=OBSTRUCTION_MAX_GAP_S,
                obst_reach_m=OBSTRUCTION_REACH_M,
                obst_look_s=OBSTRUCTION_LOOK_S,
            )
            df["track_id"] = [
                mapping.get(t, t) if t >= 0 else -1 for t in df.track_id_raw
            ]
            joins.insert(0, "track_id", [mapping.get(t, t) for t in joins.from_id])
            joins = joins.rename(columns={"from_id": "from_raw", "to_id": "to_raw"})
            possible.insert(0, "to_track", [mapping.get(t, t) for t in possible.to_id])
            possible.insert(0, "from_track", [mapping.get(t, t) for t in possible.from_id])
            possible = possible.rename(columns={"from_id": "from_raw", "to_id": "to_raw"})
        df["process_fps"] = eff_fps
        tracks_n = df[df.track_id >= 0].track_id.nunique()
    run_s = time.perf_counter() - t_start

    chk_dir.mkdir(parents=True, exist_ok=True)
    for f in (out_csv, out_rep, out_joins, out_possible) + (
        () if REUSE_DETECTIONS else (out_hue,)
    ):  # keep the previous run
        if f.exists():
            (out_dir / "archive").mkdir(exist_ok=True)
            shutil.move(
                str(f),
                str(
                    out_dir
                    / "archive"
                    / f"{f.name.split('.')[0]}_{TODAY}_{int(time.time())}.{f.name.split('.', 1)[1]}"
                ),
            )
    df[cols + (["track_id_raw"] if "track_id_raw" in df else [])].to_csv(
        out_csv, index=False
    )
    if len(hue) and not out_hue.exists():
        hue.to_csv(out_hue, index=False, compression="gzip")
    joins.to_csv(out_joins, index=False)
    possible.to_csv(out_possible, index=False)

    # ---- check images (re-read the chosen frames, draw with the final track ids) ----
    check_every = max(1, round(CHECK_EVERY_S * clip_fps))
    check_frames = (
        [f for f in range(i0, last + 1, step) if f % check_every == 0] if path is not None else []
    )
    cap = cv2.VideoCapture(str(path)) if path is not None else None
    for f in check_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            draw_check(
                img,
                df[df.frame == f],
                study_area,
                f"{clip_id}  t={f / clip_fps:.0f}s  frame {f}",
                chk_dir / f"frame_{f:07d}.jpg",
            )
    if cap is not None:
        cap.release()

    # ---- report ----
    trk = df[df.track_id >= 0]
    dur = (
        trk.groupby("track_id").t_s.agg(lambda x: x.max() - x.min())
        if len(trk)
        else pd.Series(dtype=float)
    )
    n_frames = df.frame.nunique() if len(df) else 0
    by_reason = (
        ", ".join(f"{k} {v}" for k, v in joins.reason.value_counts().items())
        if len(joins)
        else "none"
    )
    obst_j = joins[joins.reason == "obstruction"] if len(joins) else joins
    L = [
        f"4.0 process footage: {clip_id}  ({TODAY})",
        "",
        f"Clip: {path.name if path is not None else clip_id + ' (video not connected: check images not redrawn)'}, {n_total} frames at {clip_fps:g} fps; processed every {step}th frame ({eff_fps:.2f} fps), "
        f"detector {MODEL} at {'native' if IMGSZ is None else IMGSZ}, conf >= {CONF}"
        + (
            "  [this run: saved detections reused, tracking + stitching redone]"
            if REUSE_DETECTIONS
            else ""
        ),
        f"Calibration: v{calib.get('version')} ({calib.get('status')}); "
        + (
            f"study area: {len(study_area['polygon'])} corners"
            if study_area
            else "no study area (in_study_area left empty; run 3.1)"
        )
        + f"; obstructions: {len(obstructions) if obstructions else 'none drawn (3.2)'}",
        f"Usable stretch: {use_from:g} s to {f'{use_to:g} s' if use_to is not None else 'end'} (manifest usable_start_s / usable_end_s)",
        "Tracker: GroundBased" + (" + Hue stitching" if HUE_STITCH else ""),
        f"Frames with people: {n_frames};  people per processed frame: {len(df) / max(1, n_proc):.1f} ({n_proc} frames processed)",
        (
            f"Detections inside the study area: {df.in_study_area.astype(float).mean():.0%}"
            if len(df) and study_area
            else "Detections inside the study area: -"
        ),
        f"Tracks: {tracks_n}"
        + (
            f" (after hue stitching joined {len(joins)} pieces: {by_reason}; tau {STITCH_TAU}, "
            f"open reach {STITCH_MAX_SPEED_MS:g} m/s + {STITCH_SLACK_M:g} m within {STITCH_MAX_GAP_S:g} s)"
            if HUE_STITCH
            else ""
        ),
        (
            f"Hidden behind obstructions: {len(obst_j)} joins, gaps median {obst_j.gap_s.median():.0f} s, max {obst_j.gap_s.max():.0f} s"
            if len(obst_j)
            else "Hidden behind obstructions: no joins"
        ),
        f"Possible links (hidden {OBSTRUCTION_MAX_GAP_S:g}-{OBSTRUCTION_LOOK_S:g} s behind an obstruction, not joined): "
        f"{len(possible)}, of which {int((possible.confidence >= 0.5).sum()) if len(possible) else 0} with confidence >= 0.5",
        (
            f"Track length: median {dur.median():.1f} s, max {dur.max():.1f} s"
            if len(dur)
            else "Track length: -"
        ),
        (
            f"Run time: {run_s / 60:.1f} min (reused detections; {det_s / 60:.1f} min loading / measuring colour)"
            if REUSE_DETECTIONS
            else f"Run time: {run_s / 60:.1f} min ({det_s / max(1, n_proc):.2f} s per processed frame for detection)"
        ),
        f"Check images: {len(check_frames)} in checks/{clip_id}/",
    ]
    out_rep.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    mark_tracked(clip_id, eff_fps)


def main():
    cfg = load_config(SITE, CAMERA)
    calib = load_calibration(CAMERA, SITE)  # stops with a message naming 3.0 if missing
    import json

    sa_path = cfg["calib_dir"] / "study_area_px.json"
    study_area = json.load(open(sa_path)) if sa_path.exists() else None
    if study_area is None:
        print(
            f"[warning] no {sa_path}: in_study_area is left empty. Draw it with 3.1_draw_study_area.py "
            "(then re-run 4.0, or 4.1 / 5.0 with USE_STUDY_AREA = False)."
        )
    if calib.get("status") == "provisional":
        print(
            f"[warning] calibration v{calib.get('version')} is provisional: "
            f"{'; '.join(calib.get('status_reasons', []))}. Ground positions are usable for tracking; "
            "movement features stay provisional."
        )
    obstructions = tu.load_obstructions(cfg["calib_dir"])
    print(
        f"Obstructions: {len(obstructions)} (3.2)"
        if obstructions
        else "[note] no obstructions_px.json: every track break is treated as open ground. Draw trees / poles "
        "with 3.2_draw_obstructions.py, then re-stitch (REUSE_DETECTIONS = True)."
    )
    clips = pick_clips(cfg)
    if not clips:
        print(
            "Nothing to do: "
            + (
                "no tracked clips with a saved _tracks.csv to reuse."
                if REUSE_DETECTIONS
                else "every selected clip is already tracked (set REDO = True to re-process, "
                "or REUSE_DETECTIONS = True to redo tracking + stitching only)."
            )
        )
        return
    print(
        f"{cfg['site']} / {cfg['camera']}: {len(clips)} clip(s) to process at {PROCESS_FPS} fps"
        + (" (reusing saved detections)" if REUSE_DETECTIONS else "")
    )
    model = device = None
    if not REUSE_DETECTIONS:
        from ultralytics import YOLO

        model, device = YOLO(MODEL), tu.pick_device()
    for row in clips:
        process_clip(cfg, row, calib, study_area, obstructions, model, device)


if __name__ == "__main__":
    main()
