"""4.2 Lift pose to 3D: every tracked person's 2D keypoints -> a 3D skeleton upright on the ground.

HOW TO USE: set SITE and CAMERA (and CLIPS) in SETTINGS below, then press Run (play button).
No Terminal input. Run after 4.0 (and again whenever 4.0 re-tracks a clip: REDO = True, or delete
the clip's _pose3d file). About 3 minutes per 9-minute clip on an M2 (Apple GPU).

Lifts 4.0's COCO-17 keypoints with MotionBERT-Lite (in-the-wild checkpoint, Apache-2.0) and rotates
each skeleton into the site's ground frame with the calibration bundle's camera, so z is up and x, y
are the site's ground axes. Settled in Test/pose3d_test/ (report 2026-12-12): orientation right (100%
thorax above pelvis when upright, walkers face their travel direction 99%), per-frame tilt scatter
~10 deg, so features should read window or episode medians, never single frames. How: pose3d_lift.py.

The skeleton is root-relative (pelvis at 0) and has no absolute scale (MotionBERT works in the 2D
crop's units): use angles and ratios. A track's frames are lifted in segments; gaps up to
MAX_GAP_S are interpolated for the model but only frames 4.0 actually measured are written.

READS   <CAMERA>/detections/<clip_id>_tracks.csv (4.0), <CAMERA>/calibration_master.json (3.0),
        <CAMERA>/study_area_px.json (frame size), models/motionbert/ (git-ignored; README 4.2)
WRITES  <CAMERA>/detections/<clip_id>_pose3d.csv.gz   one row per tracked detection that was lifted:
            clip_id, track_id, frame, t_s
            segment        the track's lifted stretch (0, 1, ...): the model saw each one whole
            legs_inferred  4.0's ground_source is untrusted or estimated (legs hidden or cut off): the legs are
                           the model's guess, not measured
            handed         +1 / -1, the sign of the ground frame (for cross products such as facing)
            <joint>_x/_y/_z  17 Human3.6M joints: pelvis, r_hip, r_knee, r_ankle, l_hip, l_knee,
                           l_ankle, spine, thorax, nose, head, l_shoulder, l_elbow, l_wrist,
                           r_shoulder, r_elbow, r_wrist
        <CAMERA>/detections/<clip_id>_pose3d_report.txt
"""
from pathlib import Path
import sys
import json
import time
import datetime
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
for p in (ROOT, ROOT / "Detection" / "features", HERE):
    sys.path.insert(0, str(p))
from project_config import load_calibration, load_config, keep_awake
import body_geometry as bg
import pose3d_lift as pl

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"  # one camera position id, or a list to run several in one go
CLIPS = "all"  # "all" = every clip of this camera with a 4.0 tracks file; or a list of clip_ids
REDO = False  # False: skip clips that already have a _pose3d file; True: lift them again
DEVICE = "mps"  # Apple GPU; falls back to CPU (much slower)
FLIP = True  # test-time flip averaging, as MotionBERT's own config
MAX_GAP_S = 1.0  # gaps in a track up to this are interpolated for the model; longer gaps split it
MIN_SEG_FRAMES = 10  # stretches shorter than this (~1 s at 9.6 fps) are not lifted
DECIMALS = 4  # rounding of the joint coordinates in the file
KEEP_AWAKE = True  # True: keep the Mac from sleeping until this finishes (like `caffeinate`); keep it plugged in
# ===========================================================================

TODAY = datetime.date.today().isoformat()
JOINT_COLS = [f"{j}_{a}" for j in pl.H36M for a in "xyz"]


def lift_clip(cfg, clip_id, cam, model, device):
    out_csv = cfg["detections_dir"] / f"{clip_id}_pose3d.csv.gz"
    out_rep = cfg["detections_dir"] / f"{clip_id}_pose3d_report.txt"
    det = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv")
    n_det = len(det)
    det = det[det.track_id >= 0].sort_values(["track_id", "frame"]).reset_index(drop=True)
    if not len(det):
        print(f"{clip_id}: no tracked detections, nothing to lift")
        return
    fps = float(det.process_fps.iloc[0])
    untrusted = det["ground_source"].isin(["untrusted", "estimated"]) if "ground_source" in det else pd.Series(False, index=det.index)
    handed = pl.handedness(cam)
    t0, model_s = time.perf_counter(), 0.0
    parts, n_seg, n_short, n_interp = [], 0, 0, 0
    for tid, g in det.groupby("track_id"):
        t = g.t_s.to_numpy()
        segs = pl.segments(t, fps, MAX_GAP_S, MIN_SEG_FRAMES)
        n_short += len(g) - sum(len(s) for s in segs)
        for k, idx in enumerate(segs):
            s = g.iloc[idx]
            h = pl.coco_to_h36m(pl.track_keypoints(s, cam))
            _, hk, measured = pl.fill_gaps(t[idx], h, fps)
            ts = time.perf_counter()
            P = pl.lift(model, device, pl.crop_scale(hk), FLIP)
            model_s += time.perf_counter() - ts
            W = pl.to_ground(cam, P, hk[:, 0, :2])[measured]
            if len(W) != len(s):  # two detections of a track in one frame would misalign rows
                raise SystemExit(f"{clip_id} track {tid}: {len(s)} detections but {len(W)} lifted frames")
            n_seg += 1
            n_interp += int((~measured).sum())
            p = pd.DataFrame(np.round(W.reshape(len(W), -1), DECIMALS), columns=JOINT_COLS)
            p.insert(0, "handed", int(handed))
            p.insert(0, "legs_inferred", untrusted.loc[s.index].to_numpy())
            p.insert(0, "segment", k)
            p.insert(0, "t_s", s.t_s.to_numpy())
            p.insert(0, "frame", s.frame.to_numpy())
            p.insert(0, "track_id", tid)
            p.insert(0, "clip_id", clip_id)
            parts.append(p)
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["clip_id", "track_id", "frame", "t_s", "segment", "legs_inferred", "handed"] + JOINT_COLS)
    res.to_csv(out_csv, index=False, compression="gzip")
    total_s = time.perf_counter() - t0

    up_frac = float((res["thorax_z"] > res["pelvis_z"]).mean()) if len(res) else float("nan")
    L = [
        f"4.2 lift pose to 3D: {clip_id}  ({TODAY})",
        "",
        f"Model: MotionBERT-Lite, in-the-wild checkpoint ({pl.CHECKPOINT.name}), on {device}, flip averaging {FLIP}",
        f"Input: 4.0's keypoints at {fps:.2f} fps, undistorted with the calibration bundle's camera, COCO-17 -> H36M-17; "
        f"gaps <= {MAX_GAP_S:g} s interpolated, stretches >= {MIN_SEG_FRAMES} frames",
        f"Output: root-relative (pelvis at 0), no absolute scale; ground frame, z up, handedness {int(handed):+d}",
        "",
        f"Detections: {n_det}, tracked {len(det)} in {det.track_id.nunique()} tracks",
        f"Lifted: {len(res)} ({len(res) / len(det):.0%} of tracked) in {n_seg} stretches of {res.track_id.nunique()} tracks; "
        f"{n_short} detections in stretches too short to lift; {n_interp} missing frames interpolated for the model (not written)",
        f"Legs inferred (4.0 ground_source untrusted / estimated): {res['legs_inferred'].mean():.0%} of lifted rows",
        f"Sanity: thorax above pelvis in {up_frac:.1%} of lifted rows (everyone, any posture)",
        f"Run time: {total_s / 60:.1f} min ({model_s / 60:.1f} min in the model)",
    ]
    out_rep.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


def run_camera(cam_id, model, device):
    cfg = load_config(SITE, cam_id)
    have = sorted(p.name[: -len("_tracks.csv")] for p in cfg["detections_dir"].glob("*_tracks.csv"))
    clips = have if CLIPS == "all" else list(CLIPS)
    missing = [c for c in clips if c not in have]
    if not clips or missing:
        raise SystemExit(f"No 4.0 tracks for {missing or 'any clip'}: run 4.0_process_footage.py first (step 4.0)")
    todo = [c for c in clips if REDO or not (cfg["detections_dir"] / f"{c}_pose3d.csv.gz").exists()]
    print(f"{SITE} / {cam_id}: {len(todo)} of {len(clips)} clip(s) to lift"
          + ("" if REDO else " (others already have a _pose3d file; REDO = True to lift them again)"))
    if not todo:
        return
    calib = load_calibration(cam_id, SITE)
    frame_size = tuple(json.load(open(cfg["calib_dir"] / "study_area_px.json"))["frame_size"])
    cam = bg.bundle_camera(calib, frame_size)  # 4.0's keypoints are raw pixels of this size
    for clip_id in todo:
        lift_clip(cfg, clip_id, cam, model, device)


def main():
    model, device = pl.load_model(DEVICE)
    for cam_id in [CAMERA] if isinstance(CAMERA, str) else CAMERA:
        print(f"===== {SITE} / {cam_id} =====")
        run_camera(cam_id, model, device)


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
