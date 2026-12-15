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
        With ARCHIVE_PREVIOUS, earlier outputs for the same clip are moved to detections/archive/ (the hue file is kept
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
sys.path.insert(0, str(ROOT / "Detection" / "features"))
import body_geometry as bg  # noqa: E402  (the shared foot point: bg.foot_point)
from project_config import (
    clip_path,
    load_calibration,
    load_config,
    keep_awake,
)  # noqa: E402
import homography_utils as hu  # noqa: E402
import tracking_utils as tu  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
CLIPS = "all"  # "all" = every manifest clip of this camera not yet tracked = yes; or a list of clip_ids
PROCESS_FPS = 10  # frames analysed per second of footage (every round(clip_fps / PROCESS_FPS)-th frame);
#                   10: confirmed by ID scoring on the labelled clip (capture-settings test, C11)
IMGSZ = None  # detector input size; None = native (1520p for the GoPro: keeps the farthest people)
MODEL = "yolov8m-pose.pt"  # detector (downloads by name the first time)
CONF = 0.20  # minimum detection confidence (0.15 = config C2 of the detection + stitching test, 2026-12-14:
#              +2 points of recall, -4 of precision; set by the stage 3 run)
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
OBSTRUCTION_LOOK_S = (
    600  # ... longer hides up to this are listed as possible links (not joined)
)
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
# Detections with no trusted ground point (the pose shows the body cut off: legs behind a bench or
# table, so the box ends at the object and its bottom is not the floor). They never move a track's
# position; they can only continue an existing track by image overlap + clothing hue, and the track
# holds its last trusted position (position_held). Err toward not matching:
HELD_IOU_MIN = 0.5  # box overlap (IoU) with the track's last box needed to continue it ...
HELD_HUE_MAX = 0.20  # ... and clothing hue distance at most this (= STITCH_TAU)
HELD_IOU_NO_HUE = 0.7  # when the colours can't be compared (no clean body part), a higher overlap instead
START_UNTRUSTED_TRACKS = True  # someone hidden from the start (never a trusted point) still gets a track,
#                                 with no ground position until a trusted detection overlaps it
SWAP_HUE_MAX = 0.35  # swap gating (groundbased_tracker._swap_gate): a track can't take a detection whose clothing hue is
#                      farther than this from its running hue when another live track nearby (1.5 m, or overlapping the
#                      box) fits it better; held / still tracks also keep the head continuous in the image. Zach's check
#                      2026-12-12 (01aa 16 / 17 / 159 / 553 / 1047 / 1100): tracks swapped between people sitting side by
#                      side; diagnosed as the ground-distance matching taking a neighbour's detection when it got a
#                      box-bottom ground point. When unsure the track waits. None = off
DROP_DUPLICATES = False  # drop a second, smaller detection on a person already detected (tracking_utils.find_duplicates:
#                          inner box >= 80% inside, the same skeleton, the same clothing, >= 3 s as two tracks). OFF: Zach's
#                          check 2026-12-12 of 3 dropped duplicates: 2 were DIFFERENT people (a seated person inside a standing
#                          person's box), and dropping 10,437 detections split sitters (his groups 36 -> 62). When True: two
#                          tracking passes; the dropped detections stay in the file (duplicate = True, no track)
GATE_BOX_ONLY = True  # the swap gate (and its head / no-rival rules) applies only to detections whose ground point is
#                       the box bottom: the diagnosed swaps were all neighbours' box-bottom detections taken by ground
#                       distance; gating every detection split long sitters (five-clip trial: G9 carried by 19 tracks
#                       with the gate, 5 without). ON after Zach's check join_check_2026-12-12_boxgate (variant F): the
#                       bench swaps of regressions 01-04 and 06 fixed, no wrong joins seen (05, 10, 12: one track on
#                       the spot; 07-09, 11: the same person, split)
NO_RIVAL_WAIT = False  # trial: a held / still track also waits (no rival needed) when the detection's hue is over SWAP_HUE_MAX
#                        and a detection overlapping its own last box is in the same frame (its own person is still there).
#                        Zach's check: regression05 (01aa 1047 / 1074) swapped because nobody else was tracked on the person
#                        beside them, so the gate had no rival to prefer
GATE_WAIT_HOLDS = True  # frames a track waits because of the swap gate don't count toward max_age when its person is
#                         right there (it waited, it didn't lose them; up to 300 frames)
HELD_IOU_MARGIN = 0.15  # a held track continues only with a detection it clearly owns: overlap at least this
#                        much above the detection's overlap with any other live track, and hue closer than that
#                        neighbour's. Zach's check 2026-12-12: held06 (01ag track 1038) switched between two
#                        people sitting side by side. Otherwise the held track waits (and can end).
# Same-spot rejoin (stitching reason "same_spot"): a stationary piece ends (held, or slower than 0.2 m/s
# over its last 5 s) and a stationary piece starts on the same spot. Long sitters get fully covered by
# passers-by for more than STITCH_MAX_GAP_S (Zach's check: 01ac track 593 held to 397 s, track 1750 starts
# 6 s later where it was). Two candidates on the spot = not joined (listed as possible links).
SAME_SPOT_MAX_M = 0.6  # Sitting's "a couple of feet" (its episode_displacement limit)
SAME_SPOT_MAX_GAP_S = 30.0  # = OBSTRUCTION_MAX_GAP_S: hidden longer has been wrong in the video checks
SAME_SPOT_IMAGE = True  # also the same spot in the IMAGE (reason "same_spot_image"), for pieces with no
#                         ground position: still boxes overlapping >= SAME_SPOT_IMAGE_IOU, within
#                         SAME_SPOT_MAX_GAP_S, nearest in time and mutual, hue match. Zach's check 2026-12-12
#                         of the 10 longest (28-30 s hidden): 9 right, 1 wrong (a standing person leaned over
#                         the sitter); your groups 42 -> 38 person ids
SAME_SPOT_IMAGE_IOU = 0.5
SAME_SPOT_IMAGE_REGION = "box"  # trial "upper": stillness and overlap on the head and shoulders, not the whole box. Zach's
#                                 check: 01ab 1574 -> 1593 -> 1657 -> 1703 -> 1802 -> 1826 is one seated person, refused
#                                 because the box bottom moves as the legs are covered and uncovered (overlap 0.39-0.49,
#                                 "not still")
SAME_SPOT_IMAGE_TAU = 0.35  # hue limit for same-spot joins only (same_spot_image and same_spot; every other join keeps
#                             STITCH_TAU). Group test 2026-12-12: colour refused most breaks of long sitters (77), hue
#                             just over 0.20 (0.21-0.33) because their torso is covered differently in each piece
#                             (01ab 21 -> 1489: 1.3 s, hue 0.21). Joins passing only this limit are marked loose_hue
SAME_SPOT_BOX_RATIO = 1.7  # ... and both same-spot joins need the two pieces' box heights within this ratio. Was 1.25 (the
#                            one wrong same_spot_image join in Zach's third check was a standing person leaning over a seated
#                            one: 1 of ~33 same-spot joins checked). Zach's check of the hue clips 2026-12-12: all 8 guard
#                            refusals seen were the same person (ratios 1.30-1.66: a seated person's box grows and shrinks as
#                            their legs are covered and uncovered), and loose-hue joins 12/12, long-gap ground 5/5 and retry
#                            joins 3/3 were right -> 1.7
# Estimated ground points (ground_source "estimated"): people hidden behind people show only their upper
# body; their distance from the camera comes from their apparent shoulder / head width, fitted per clip on
# the detections whose ankles are seen (body_geometry.SizeDistanceFit). Written as est_x / est_y /
# est_sigma_m, never into ground_x / ground_y. Validation 2026-12-12 (01aa, legs hidden on purpose):
# median 2.4 m, p90 5.3 m: not usable as positions (tracking, counting). But an estimate's error is mostly per
# person, so two pieces of ONE person agree: Zach's checks 2026-12-12 of 20 joins on estimated points, all 16
# up to 2.1 m apart right, all 4 from 4.1 m wrong -> used for open / exit joins with the plain reach rule,
# capped at ESTIMATED_MAX_M.
ESTIMATED_WIDEN_SIGMA = 0.0  # 0 = the plain reach rule. Zach's check 2026-12-12 of 10 what-if joins: the 7 right
#                              ones were 0-1.7 m apart, the 3 wrong ones 4.1-9.2 m (allowed only by the widening):
#                              an estimate's error is mostly per person, so two pieces of one person agree
ESTIMATED_MAX_M = 2.5  # ... and never joined farther apart than this (right up to 2.1 m, wrong from 4.1 m)
ESTIMATE_GROUND = True  # write the estimates (and the fit + validation in the report)
ESTIMATED_IN_STITCHING = True  # True: open / exit joins may use estimated points, reach widened by
#                                 ESTIMATED_WIDEN_SIGMA x their uncertainty. While False, 4.0 still lists the joins they would
#                                 add in <clip>_joins_if_estimated.csv (for checking by eye, 4.3)
CHECK_EVERY_S = 30  # save a check image every N seconds of footage
MIN_DURATION_S = 5  # skip clips shorter than this (false starts)
KEEP_AWAKE = True  # True: keep the Mac from sleeping until this finishes (like `caffeinate`); keep it plugged in
ENDS_FILE = False  # True: also write <clip_id>_ends.csv.gz, colour signatures (shoulder/R, mask/R) at each
#                   track's first / last end for 7.0's linking (track_ends.py; needs the footage; runs yolov8m-seg
#                   on one crop per end). False = today's outputs only
ARCHIVE_PREVIOUS = False  # True: move the clip's previous outputs to detections/archive/ before writing (about
#                           900 MB per camera per re-run); False: overwrite them (while debugging, 2026-12-12)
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


def estimate_points(df, g, calib, frame_size, clip_fps):
    """Estimated ground points for untrusted detections (legs hidden), in place: est_x, est_y,
    est_sigma_m and ground_source "estimated". Fit on this clip's ankle detections, then checked on
    them with the legs hidden on purpose (body_geometry.validate_estimates). Returns the fit and the
    validation for the report."""
    cam = bg.bundle_camera(calib, frame_size)
    src = df["ground_source"].to_numpy()
    trusted = src == "ankle"
    df["est_x"] = df["est_y"] = df["est_sigma_m"] = np.nan
    est = bg.SizeDistanceFit()
    fit = est.fit(df[trusted], cam, g[trusted])
    info = {"fit": fit, "n_untrusted": int((src == "untrusted").sum()), "n_est": 0, "n_clamped": 0, "n_dropped": 0, "val": None}
    if not fit:
        return info
    unt = src == "untrusted"
    xy = np.full((len(df), 2), np.nan)
    sig = np.full(len(df), np.nan)
    xy[unt], _, sig[unt] = bg.estimate_ground(df[unt], cam, est)
    in_front = np.where(np.isin(src, ["ankle", "box"])[:, None], g, np.nan)
    xy, info["n_clamped"], info["n_dropped"] = bg.behind_occluders(
        xy, sig, in_front, df[["x1", "y1", "x2", "y2"]].to_numpy(float), df["frame"].to_numpy(), cam)
    ok = np.isfinite(xy).all(axis=1)
    df.loc[ok, "est_x"], df.loc[ok, "est_y"], df.loc[ok, "est_sigma_m"] = xy[ok, 0], xy[ok, 1], sig[ok]
    df.loc[ok, "ground_source"] = "estimated"
    info["n_est"] = int(ok.sum())
    if trusted.sum() >= 2 * bg.EST_MIN_FIT:
        val, _ = bg.validate_estimates(df[trusted].reset_index(drop=True), cam, g[trusted], df["frame"].to_numpy()[trusted], clip_fps)
        info["val"] = val[np.isfinite(val.err_m)]
    return info


def estimate_lines(info):
    """Report lines for the estimated ground points."""
    if info is None:
        return ["Estimated ground points: off (ESTIMATE_GROUND = False)"]
    L = [f"Estimated ground points (legs hidden; est_x / est_y, not used for tracking"
         + ("" if ESTIMATED_IN_STITCHING else " or stitching") + f"): {info['n_est']} of {info['n_untrusted']} untrusted detections; "
         f"pushed behind the person in front {info['n_clamped']}, dropped {info['n_dropped']}"]
    for cue, f in info["fit"].items():
        L.append(f"  size-distance fit, {cue}: log width_px = {f['a']:.2f} - {f['b']:.2f} log range_m; "
                 f"residual {f['sigma_log']:.2f} (log; robust), {f['n']} of {f['n_offered']} ankle detections")
    v = info["val"]
    if v is not None and len(v):
        q = lambda e: f"median {e.median():.2f} m, p90 {e.quantile(.9):.2f} m (n {len(e)})"  # noqa: E731
        L.append(f"  validation (ankle detections, legs hidden on purpose, fit on the other 30-s blocks): {q(v.err_m)}")
        bands = pd.cut(v.dist_m, [0, 10, 20, np.inf], labels=["0-10 m", "10-20 m", "20+ m"])
        for b, e in v.err_m.groupby(bands, observed=True):
            L.append(f"    {b} from the camera: {q(e)}")
        for fc, e in v.err_m.groupby(v.facing):
            L.append(f"    {fc}: {q(e)}")
    return L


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
        if not (
            REUSE_DETECTIONS
            and study_area
            and (out_dir / f"{clip_id}_hue.csv.gz").exists()
        ):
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
        video_size = tuple(
            study_area["frame_size"]
        )  # same raw pixels as the detections
        n_total = (
            int(
                pd.read_csv(
                    out_dir / f"{clip_id}_tracks.csv", usecols=["frame"]
                ).frame.max()
            )
            + 1
        )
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
        # the saved detections may predate a manifest cut: keep only the usable stretch
        keep = (df["frame"] >= i0) & (df["frame"] <= last)
        if not keep.all():
            print(f"  usable stretch: dropping {int((~keep).sum())} saved detections outside frames {i0}-{last}")
            df = df[keep].reset_index(drop=True)
            if len(hue) and "frame" in hue:
                hue = hue[(hue["frame"] >= i0) & (hue["frame"] <= last)].reset_index(drop=True)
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
        + ["ground_x", "ground_y", "ground_source", "est_x", "est_y", "est_sigma_m", "position_held", "duplicate",
           "in_study_area", "track_id", "process_fps"]
    )
    joins = pd.DataFrame(columns=tu.STITCH_COLS)
    possible = pd.DataFrame(columns=tu.POSSIBLE_COLS)
    if df.empty:
        print(f"  no people detected in {clip_id}")
        df = pd.DataFrame(columns=cols)
        tracks_n = 0
    else:
        # the shared foot point (body_geometry.foot_point): ankle, else box bottom unless the pose
        # shows the body cut off ("untrusted": no ground point)
        offset, _ = bg.ankle_offset_frac(df)
        foot, df["ground_source"] = bg.foot_point(df, offset)
        g, R = tu.ground_and_cov(foot, (df.y2 - df.y1).to_numpy(), calib, frame_size)
        est_info = estimate_points(df, g, calib, frame_size, clip_fps) if ESTIMATE_GROUND else None
        if est_info is None:
            df["est_x"] = df["est_y"] = df["est_sigma_m"] = np.nan
        dh = df.merge(hue, on=["frame", "det"], how="left") if len(hue) else df.copy()
        sigs = tu.det_signatures(dh)
        trk_stats, stitch_stats = {}, {}
        multi = {"held_iou": HELD_IOU_MIN, "held_hue": HELD_HUE_MAX, "held_iou_no_hue": HELD_IOU_NO_HUE,
                 "start_untrusted": START_UNTRUSTED_TRACKS, "held_iou_margin": HELD_IOU_MARGIN, "swap_hue_max": SWAP_HUE_MAX,
                 "gate_wait_holds": GATE_WAIT_HOLDS, "no_rival_wait": NO_RIVAL_WAIT}
        gate_mask = (df["ground_source"] == "box").to_numpy() if GATE_BOX_ONLY else None
        df["track_id"], df["position_held"] = tu.run_groundbased(df, g, R, eff_fps, sigs=sigs, stats=trk_stats, multi=multi,
                                                                 gate_mask=gate_mask)
        df["duplicate"] = False
        dup_pairs = pd.DataFrame()
        if DROP_DUPLICATES:
            drop, dup_pairs = tu.find_duplicates(df, df["track_id"].to_numpy(), sigs)
            if drop.any():  # second pass without the inner detections
                keep = np.flatnonzero(~drop)
                trk_stats = {}
                ids2, held2 = tu.run_groundbased(df.iloc[keep], g[keep], R[keep], eff_fps, sigs=[sigs[i] for i in keep],
                                                 stats=trk_stats, multi=multi,
                                                 gate_mask=None if gate_mask is None else gate_mask[keep])
                ids, held = np.full(len(df), -1), np.zeros(len(df), bool)
                ids[keep], held[keep] = ids2, held2
                trk_stats["gate_events"] = [(int(keep[r]), tid, why) for r, tid, why in trk_stats.get("gate_events", [])]
                df["track_id"], df["position_held"], df["duplicate"] = ids, held, drop
        gate = pd.DataFrame(trk_stats.get("gate_events", []), columns=["row", "track_raw", "why"])
        gate = gate.assign(frame=df["frame"].to_numpy()[gate.row], det=df["det"].to_numpy()[gate.row],
                           t_s=df["t_s"].to_numpy()[gate.row]).drop(columns="row")
        gate.to_csv(out_dir / f"{clip_id}_swap_gate.csv", index=False)
        dup_pairs.to_csv(out_dir / f"{clip_id}_duplicates.csv", index=False)
        # held rows take their track's last trusted ground point (and its pixel for the study-area tag)
        g, tag_px = g.copy(), foot.copy()
        box_px = df[["foot_x", "foot_y"]].to_numpy(float)
        order = np.lexsort((df["frame"].to_numpy(), df["track_id"].to_numpy()))
        last_trusted = {}
        for i in order:
            tid = df["track_id"].iat[i]
            if tid < 0:
                continue
            if np.isfinite(g[i]).all():
                last_trusted[tid] = (g[i].copy(), foot[i].copy())
            elif df["position_held"].iat[i] and tid in last_trusted:
                g[i], tag_px[i] = last_trusted[tid]
        untagged = ~np.isfinite(tag_px).all(axis=1)
        tag_px[untagged] = box_px[untagged]  # untrusted and not held: tagged by the box bottom (tag only, no ground point)
        df["ground_x"], df["ground_y"] = g[:, 0], g[:, 1]
        df["in_study_area"] = (
            hu.in_study_area_px(tag_px, study_area, frame_size) if study_area else np.nan
        )
        df["track_id_raw"] = df["track_id"]
        if HUE_STITCH and len(hue):
            dh = df.merge(hue, on=["frame", "det"], how="left")
            tracks = tu.track_table(
                dh, frame_size=frame_size, obstructions=obstructions
            )
            stitch_kw = dict(
                max_speed=STITCH_MAX_SPEED_MS,
                max_gap_s=STITCH_MAX_GAP_S,
                dist_per_m=STITCH_DIST_PER_M,
                obst_max_gap_s=OBSTRUCTION_MAX_GAP_S,
                obst_reach_m=OBSTRUCTION_REACH_M,
                obst_look_s=OBSTRUCTION_LOOK_S,
                same_spot_max_m=SAME_SPOT_MAX_M,
                same_spot_max_gap_s=SAME_SPOT_MAX_GAP_S,
                same_spot_image=SAME_SPOT_IMAGE,
                image_iou_min=SAME_SPOT_IMAGE_IOU,
                same_spot_tau=SAME_SPOT_IMAGE_TAU,
                same_spot_box_ratio=SAME_SPOT_BOX_RATIO,
                image_region=SAME_SPOT_IMAGE_REGION,
            )
            joins, mapping, possible = tu.stitch(
                tracks, STITCH_SLACK_M, STITCH_TAU, use_estimated=ESTIMATED_IN_STITCHING,
                estimated_widen=ESTIMATED_WIDEN_SIGMA, estimated_max_m=ESTIMATED_MAX_M, stats=stitch_stats, **stitch_kw
            )
            if ESTIMATE_GROUND and not ESTIMATED_IN_STITCHING:  # what the estimates would add, for checking by eye
                j_est = tu.stitch(tracks, STITCH_SLACK_M, STITCH_TAU, use_estimated=True,
                                  estimated_widen=ESTIMATED_WIDEN_SIGMA, estimated_max_m=ESTIMATED_MAX_M, **stitch_kw)[0]
                j_est = j_est[j_est.estimated].rename(columns={"from_id": "from_raw", "to_id": "to_raw"})
                j_est.to_csv(out_dir / f"{clip_id}_joins_if_estimated.csv", index=False)
            df["track_id"] = [
                mapping.get(t, t) if t >= 0 else -1 for t in df.track_id_raw
            ]
            joins.insert(0, "track_id", [mapping.get(t, t) for t in joins.from_id])
            joins = joins.rename(columns={"from_id": "from_raw", "to_id": "to_raw"})
            possible.insert(0, "to_track", [mapping.get(t, t) for t in possible.to_id])
            possible.insert(
                0, "from_track", [mapping.get(t, t) for t in possible.from_id]
            )
            possible = possible.rename(
                columns={"from_id": "from_raw", "to_id": "to_raw"}
            )
        df["process_fps"] = eff_fps
        tracks_n = df[df.track_id >= 0].track_id.nunique()
    run_s = time.perf_counter() - t_start

    chk_dir.mkdir(parents=True, exist_ok=True)
    for f in (out_csv, out_rep, out_joins, out_possible) + (
        () if REUSE_DETECTIONS else (out_hue,)
    ):  # keep the previous run (ARCHIVE_PREVIOUS)
        if f.exists() and ARCHIVE_PREVIOUS:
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
    if ENDS_FILE:  # per-track-end colour for 7.0's linking (off by default: today's outputs unchanged)
        import track_ends

        if path is not None and Path(path).exists() and len(df):
            track_ends.write_ends(path, clip_id, df[list(dict.fromkeys(cols + ["track_id"]))], out_dir / f"{clip_id}_ends.csv.gz",
                                 device=device)
        else:
            print("  [note] ENDS_FILE: no footage for this clip: no ends file")

    # ---- check images (re-read the chosen frames, draw with the final track ids) ----
    check_every = max(1, round(CHECK_EVERY_S * clip_fps))
    check_frames = (
        [f for f in range(i0, last + 1, step) if f % check_every == 0]
        if path is not None
        else []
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
    n_amb = int(possible.obstruction.astype(str).str.startswith("same_spot").sum()) if len(possible) else 0
    p_if = out_dir / f"{clip_id}_joins_if_estimated.csv"
    n_if = len(pd.read_csv(p_if)) if (p_if.exists() and not ESTIMATED_IN_STITCHING and len(df)) else None
    src_n = df["ground_source"].value_counts() if len(df) else pd.Series(dtype=int)
    held_n = int(df["position_held"].astype(bool).sum()) if len(df) else 0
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
        f"Possible links (hidden {OBSTRUCTION_MAX_GAP_S:g}-{OBSTRUCTION_LOOK_S:g} s behind an obstruction, or two pieces on one spot; not joined): "
        f"{len(possible)}, of which {int((possible.confidence >= 0.5).sum()) if len(possible) else 0} with confidence >= 0.5; "
        f"same_spot ambiguous: {n_amb}",
        f"Same-spot rejoins (stationary, within {SAME_SPOT_MAX_M:g} m and {SAME_SPOT_MAX_GAP_S:g} s): "
        f"{int((joins.reason == 'same_spot').sum()) if len(joins) else 0}"
        + (f"; in the image (boxes overlapping >= {SAME_SPOT_IMAGE_IOU:g}): {int((joins.reason == 'same_spot_image').sum()) if len(joins) else 0}"
           if SAME_SPOT_IMAGE else "")
        + (f"; passing only the same-spot hue limit {SAME_SPOT_IMAGE_TAU:g}: {int(joins.loose_hue.sum()) if len(joins) else 0}; "
           f"refused by the box-height guard {SAME_SPOT_BOX_RATIO:g}: {stitch_stats.get('box_guard_refused', 0) if len(df) else 0}"),
        (f"Held exclusivity: {trk_stats.get('n_held_refused', 0) if len(df) else 0} held continuations refused "
         f"(a neighbour's box overlapped the detection within {HELD_IOU_MARGIN:g}: "
         f"{trk_stats.get('n_held_refused_why', {}).get('margin', 0) if len(df) else 0}; "
         f"its hue was closer: {trk_stats.get('n_held_refused_why', {}).get('hue', 0) if len(df) else 0})"
         if HELD_IOU_MARGIN is not None else "Held exclusivity: off"),
        (f"Swap gating: tracks waited instead of taking their best detection {len(gate)} times; tracks ended by the gate "
         f"(removed within max_age of a wait): {trk_stats.get('n_gate_ended', 0)}; "
         f"({', '.join(f'{k} {v}' for k, v in gate.why.value_counts().items()) or 'none'}); duplicates dropped: "
         f"{int(df['duplicate'].sum())} detections in {len(dup_pairs)} track pairs" if len(df) else "Swap gating: -"),
        "Ground source: " + ", ".join(f"{k} {v} ({v / max(1, len(df)):.0%})" for k, v in src_n.items())
        + f"; held {held_n} ({held_n / max(1, len(df)):.0%})",
        *(estimate_lines(est_info) if len(df) else []),
        *([f"Joins the estimated points would add (not made; {p_if.name}): {n_if}"] if n_if is not None else []),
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
    keep_awake(KEEP_AWAKE)
    main()
