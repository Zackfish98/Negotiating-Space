"""5.0 Features: every registered feature for every person in every processed clip.

HOW TO USE: set SITE and CAMERA (and CLIPS) in SETTINGS below, then press Run (play button).
No Terminal input. Run again whenever a feature is added to the registry.

Computes speed, path straightness, stops, hip angle, posture and the rest of the registry
(feature_registry.py, listed in features.csv) from 4.0's tracks: inside the study area
(USE_STUDY_AREA = True, the default) or everyone the camera captured (False).
Rules (7.1) choose which features to read.

READS   <CAMERA>/detections/<clip_id>_tracks.csv (4.0), <CAMERA>/calibration_master.json (3.0:
        the fitted camera, for body measurements), <CAMERA>/study_area_ground.geojson
        (enters/exits boundary; 3.1 / 3.0), Detection/features/features.csv (the registry)
WRITES  <CAMERA>/features/<clip_id>_features_frames.csv   per person per processed frame
                                                          (position_x/y + position_source; 4.0's
                                                          ground_x/y kept for comparison)
        <CAMERA>/features/<clip_id>_features_tracks.csv   per track (one row per person)
        <CAMERA>/features/<clip_id>_features_report.txt   coverage of every feature
        manifest: features_done = yes. With ARCHIVE_PREVIOUS, earlier outputs go to features/archive/.

Time between processed frames comes from the tracks file's process_fps (not the clip's
recording fps).

Body measurements in meters (torso facing, head height, hip projection) use the camera fitted
in the calibration bundle (body_geometry.bundle_camera: lens + height, tilt, roll).
Two ground positions, two names:
    ground_x/y     4.0: box-bottom foot point on the ground (used for tracking); kept as is
    position_x/y   5.0: best available point, cascade ankle -> proportion -> held -> box
                   (body_geometry.ground_points), method in position_source; every feature uses it
"""
from pathlib import Path
import sys
import csv
import json
import math
import shutil
import time
import datetime
import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import load_calibration, load_config, keep_awake
from feature_registry import REGISTRY, measure_frames
import body_geometry as bg

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = ["cam01b", "cam01c"]  # one camera position id, or a list to run several in one go
CLIPS = "all"  # "all" = every clip of this camera with a 4.0 tracks file; or a list of clip_ids
MIN_TRACK_S = 4.0  # shorter tracks keep NaN features, too_short = True (Traveling_Through's min_track_s)
PREVIEW_WINDOW_S = 5.0  # window features are previewed on windows this long; 7.1 uses each rule's window_s
USE_STUDY_AREA = True  # True: only people whose feet are inside the study area; False: everyone the camera
#                        captured (e.g. to test how far the camera reaches)
KEEP_AWAKE = True  # True: keep the Mac from sleeping until this finishes (like `caffeinate`); keep it plugged in
ARCHIVE_PREVIOUS = False  # True: move the clip's previous feature tables to features/archive/ before writing;
#                           False: overwrite them (while debugging, 2026-12-12)
# ===========================================================================

MANIFEST = ROOT / "Data" / "footage_manifest.csv"
TODAY = datetime.date.today().isoformat()


def coverage(table, names, scale, n_total):
    out = []
    for name in names:
        v = pd.to_numeric(table[name], errors="coerce").dropna()
        line = f"  {name:<26} {scale:<7} {len(v):>5} of {n_total:<5}"
        if (
            len(v)
            and set(v.unique()) <= {0, 1}
            and table[name].dropna().map(type).eq(bool).all()
        ):
            line += f" true for {v.mean():.0%}"
        elif len(v):
            line += f" median {v.median():>7.2f}  p5 {v.quantile(.05):>7.2f}  p95 {v.quantile(.95):>7.2f}"
        if REGISTRY[name]["experimental"]:
            line += "  (experimental)"
        out.append(line)
    return out




def mark_features_done(clip_id):
    with open(MANIFEST, newline="") as f:
        r = csv.DictReader(f)
        fields, rows = list(r.fieldnames), list(r)
    for row in rows:
        if row["clip_id"] == clip_id:
            row["features_done"] = "yes"
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def check_registry():
    spec = pd.read_csv(Path(__file__).resolve().parent / "features.csv")
    for name in spec["name"]:
        if name not in REGISTRY:
            print(f"[warn] features.csv row with no registered function: {name}")
    for name in REGISTRY:
        if name not in set(spec["name"]):
            print(f"[warn] registered function with no features.csv row: {name}")
    for r in spec.itertuples():
        if r.name in REGISTRY and REGISTRY[r.name]["scale"] != r.scale:
            print(f"[warn] {r.name}: features.csv scale '{r.scale}' vs registered '{REGISTRY[r.name]['scale']}'")


def clip_features(cfg, clip_id, boundary, camera, image_h):
    track_features = [n for n, f in REGISTRY.items() if f["scale"] == "track"]
    window_features = [n for n, f in REGISTRY.items() if f["scale"] == "window"]
    df = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv")
    out_dir = cfg["features_dir"]
    L = [f"5.0 features: {clip_id}  ({TODAY})"]
    where = "inside the study area" if USE_STUDY_AREA else "anywhere in view (USE_STUDY_AREA = False)"
    if USE_STUDY_AREA:
        if df["in_study_area"].isna().all():
            raise SystemExit(f"{clip_id}: in_study_area is empty (no study area when 4.0 ran). Draw it with "
                             "3.1_draw_study_area.py and re-run 4.0, or set USE_STUDY_AREA = False")
        df = df[(df["track_id"] >= 0) & df["in_study_area"].eq(True)].copy()
    else:
        df = df[df["track_id"] >= 0].copy()
        # the registry's _inside() filters on in_study_area: hide the tag from it, restore it in the output
        df = df.rename(columns={"in_study_area": "study_area_tag"})
        L.append("[warning] USE_STUDY_AREA = False: enters_site / exits_site are NaN (no boundary to cross)")
    if df.empty:
        L.append(f"No tracked detections {where}: nothing to compute.")
        (out_dir / f"{clip_id}_features_report.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return
    pfps = float(df["process_fps"].iloc[0])
    # the registry turns frame numbers into time as frame / fps and uses 1/fps as the step between
    # frames: give it processed-frame numbers with the processing rate; keep the clip's frame number
    df["clip_frame"] = df["frame"]
    df["frame"] = np.round(df["t_s"] * pfps).astype(int)
    ctx = {"fps": pfps, "boundary": boundary}
    L.append(f"{len(df)} detections, {df['track_id'].nunique()} tracks {where}, processed at {pfps:g} fps")
    # position_x/y: cascade ankle -> proportion -> held -> box (needs the camera). 4.0's ground_x/y stays as is.
    offset, n_off = bg.ankle_offset_frac(df)
    df = pd.concat([bg.ground_points(t, camera, pfps, offset, image_h) for _, t in df.groupby("track_id")])
    L.append(f"Positions: ankle offset {offset:.3f} of box height ({n_off} detections); sources "
             + ", ".join(f"{k} {v:.0%}" for k, v in df["position_source"].value_counts(normalize=True).items()))
    L.append(f"Camera: {camera.height:.2f} m high (calibration v{camera.calib.get('version')}, {camera.calib.get('status')})")

    frames = pd.concat([measure_frames(t, pfps, camera) for _, t in df.groupby("track_id")], ignore_index=True)
    if "study_area_tag" in frames:
        frames = frames.rename(columns={"study_area_tag": "in_study_area"})
    keep = ["track_id", "clip_frame", "frame", "t_s", "position_x", "position_y", "position_source",
            "ground_x", "ground_y", "in_study_area", "sx", "sy", "speed", "in_stop", "moving",
            "hip_angle", "knee_angle_l", "knee_angle_r", "torso_offset", "facing_x", "facing_y", "head_h", "shoulder_h",
            "standing_ref", "hip_gx_stand", "hip_gy_stand", "hip_gx_seat", "hip_gy_seat", "leg_tilt", "torso_tilt",
            "foot_x", "foot_y", "x1", "y1", "x2", "y2",
            "box_x", "box_y", "ankle_x", "ankle_y", "proportion_x", "proportion_y",
            "uncertainty_m", "uncertainty_provisional", "cut_off", "legs_hidden",
            "body_scale_distance_m", "body_scale_shoulder_h", "body_scale_x", "body_scale_y"]
    keep = [c for c in keep if c in frames] + [c for c in frames.columns if c.startswith("kp")]

    rows = []
    for tid, f in frames.groupby("track_id"):
        duration = f["t_s"].iloc[-1] - f["t_s"].iloc[0]
        row = {"track_id": tid, "n_frames": len(f), "duration_s": duration, "too_short": duration < MIN_TRACK_S}
        for name in track_features:
            no_boundary = name in ("enters_site", "exits_site") and not USE_STUDY_AREA
            row[name] = math.nan if row["too_short"] or no_boundary else REGISTRY[name]["fn"](f, ctx)
        rows.append(row)
    tracks = pd.DataFrame(rows)

    step = PREVIEW_WINDOW_S / 2  # window preview (reported, not saved)
    win_rows = []
    for tid, f in frames.groupby("track_id"):
        t = f["t_s"].to_numpy()
        for start in np.arange(t[0], t[-1] - PREVIEW_WINDOW_S + 1e-9, step):
            w = f[(t >= start) & (t < start + PREVIEW_WINDOW_S)]
            win_rows.append({name: REGISTRY[name]["fn"](w, ctx) for name in window_features})
    windows = pd.DataFrame(win_rows)

    frames_out = out_dir / f"{clip_id}_features_frames.csv"
    tracks_out = out_dir / f"{clip_id}_features_tracks.csv"
    rep_out = out_dir / f"{clip_id}_features_report.txt"
    for f in (frames_out, tracks_out, rep_out):  # keep the previous run (ARCHIVE_PREVIOUS)
        if f.exists() and ARCHIVE_PREVIOUS:
            (out_dir / "archive").mkdir(exist_ok=True)
            shutil.move(str(f), str(out_dir / "archive" / f"{f.stem}_{TODAY}_{int(time.time())}{f.suffix}"))
    frames[keep].to_csv(frames_out, index=False)
    tracks.to_csv(tracks_out, index=False)

    eligible = int((~tracks["too_short"]).sum())
    L.append(f"Tracks: {len(tracks)}; {eligible} at least {MIN_TRACK_S:g} s, {int(tracks['too_short'].sum())} too short")
    L.append(f"Coverage (track features over {eligible} tracks; window features over {len(windows)} {PREVIEW_WINDOW_S:g} s preview windows):")
    L += coverage(tracks, track_features, "track", eligible)
    if len(windows):
        L += coverage(windows, window_features, "window", len(windows))
    other = [n for n, f in REGISTRY.items() if f["scale"] not in ("track", "window")]
    L.append(f"  computed in 7.1 from each rule (episode / segment): {', '.join(other)}")
    L.append(f"Saved {frames_out.name} ({len(frames)} rows) and {tracks_out.name} ({len(tracks)} rows)")
    rep_out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    mark_features_done(clip_id)


def main():
    for cam in [CAMERA] if isinstance(CAMERA, str) else CAMERA:
        print(f"===== {SITE} / {cam} =====")
        run_camera(cam)


def run_camera(cam):
    cfg = load_config(SITE, cam)
    b_path = cfg["calib_dir"] / "study_area_ground.geojson"
    if USE_STUDY_AREA and not b_path.exists():
        raise SystemExit(f"No {b_path}: draw the study area (3.1_draw_study_area.py) after building the "
                         "calibration (3.0), or set USE_STUDY_AREA = False")
    boundary = shape(json.load(open(b_path))["features"][0]["geometry"]) if USE_STUDY_AREA else None
    have = sorted(p.name[: -len("_tracks.csv")] for p in cfg["detections_dir"].glob("*_tracks.csv"))
    clips = have if CLIPS == "all" else list(CLIPS)
    missing = [c for c in clips if c not in have]
    if not clips or missing:
        raise SystemExit(f"No 4.0 tracks for {missing or 'any clip'}: run 4.0_process_footage.py first (step 4.0)")
    calib = load_calibration(cam, SITE)
    camera = bg.bundle_camera(calib)  # 4.0 detects on raw native frames = the bundle's fitted size
    if calib.get("status") == "provisional":
        print(f"[warning] calibration v{calib.get('version')} is provisional: body measurements and speeds are provisional too")
    check_registry()
    for clip_id in clips:
        clip_features(cfg, clip_id, boundary, camera, int(calib["fitted_image_size"][1]))


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
