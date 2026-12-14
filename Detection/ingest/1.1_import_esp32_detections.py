"""1.1 Import ESP32 detections (Rachel's v10 run) into the pipeline, so 4.0 can re-track them.

The ESP32-CAM picture is MIRRORED left-to-right: the camera is built that way from the moment it
is switched on. Rachel's v10 run detected people on the mirrored frames, and each clip's view was
aligned to the position's reference view (align_clips_v10.py, also in mirrored pixels). This script:

  1. reads each clip's detections.csv.gz + shared_tracking/hue_features.csv.gz from her run
     (YOLOv8m-pose, conf 0.20, every frame: the same detector and threshold as 4.0);
  2. applies her per-clip alignment (clip_alignment.csv), in the mirrored pixels it was measured in;
  3. flips every box and keypoint back (x -> W - 1 - x) and swaps the left/right keypoint names
     (COCO 1<->2, 3<->4 ... 15<->16), so pixels and body sides are the real ones;
  4. writes <CAMERA>/detections/<clip_id>_tracks.csv (4.0's detection columns) and _hue.csv.gz,
     the manifest rows, and a whole-view study area clipped at MAX_RANGE_M (3.1 equivalent).

Then run 4.0 with REUSE_DETECTIONS = True (no footage, no detector) and 5.0 as usual.
The calibration (3.0) must be built from flipped pick points: pick points flipped the same way,
and A / B swapped (in the mirrored picture the bench's right foot appeared on the left).

Clip start times are NOT known (the ESP32 has no clock; file dates are copy times). start_time is
left blank here and filled from the clock sync (esp32_clock_sync.py) before 7.0.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
sys.path.insert(0, str(ROOT / "Detection" / "processing"))

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam02c"
DATE = "2026-12-02"
FOLDER = "cam02_c1202"  # Rachel's footage folder name
RUN = ROOT / "Asking Questions" / "notebooks" / "existing_seat_use" / "v10" / "full_run"  # her run (clips/ is git-ignored)
ALIGNMENT = RUN / "ground" / "clip_alignment.csv"  # committed with PR #3
MAX_RANGE_M = 20.0  # study area = the whole view out to this ground distance from the camera
DEVICE = "ESP32-CAM (Hosyond, OV2640 stock lens)"
# ===========================================================================

SWAP = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def clip_id_for(n):
    return f"{SITE}_{DATE.replace('-', '')}_{CAMERA}_{n}"


def align(df, r):
    """Rachel's align_clips_v10 similarity transform (mirrored pixels)."""
    M = np.array([[r.a, r.b, r.tx], [r.c, r.d, r.ty]])
    f = lambda x, y: (M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2])
    xs, ys = [], []
    for cx, cy in [("x1", "y1"), ("x2", "y1"), ("x1", "y2"), ("x2", "y2")]:
        X, Y = f(df[cx].to_numpy(float), df[cy].to_numpy(float))
        xs.append(X), ys.append(Y)
    xs, ys = np.array(xs), np.array(ys)
    out = df.copy()
    out["x1"], out["x2"], out["y1"], out["y2"] = xs.min(0), xs.max(0), ys.min(0), ys.max(0)
    for k in range(17):
        X, Y = f(df[f"kp{k}_x"].to_numpy(float), df[f"kp{k}_y"].to_numpy(float))
        out[f"kp{k}_x"], out[f"kp{k}_y"] = X, Y
    return out


def unmirror(df, W):
    out = df.copy()
    out["x1"], out["x2"] = W - 1 - df["x2"], W - 1 - df["x1"]
    for k in range(17):
        out[f"kp{k}_x"] = W - 1 - df[f"kp{k}_x"]
    for a, b in SWAP:
        for s in ("x", "y", "c"):
            out[f"kp{a}_{s}"], out[f"kp{b}_{s}"] = out[f"kp{b}_{s}"].to_numpy(), out[f"kp{a}_{s}"].to_numpy()
    return out


def study_area(calib, W, H):
    """Whole view, cut where the ground is farther than MAX_RANGE_M from the camera (or above the horizon)."""
    import homography_utils as hu

    cam = np.array(calib["camera_xyz_m"][:2])
    poly_top = []
    for x in np.linspace(0, W - 1, 33):
        ys = np.arange(H - 1, -1, -2, dtype=float)
        g = hu.apply_homography(np.column_stack([np.full_like(ys, x), ys]), calib, (W, H))
        d = np.hypot(g[:, 0] - cam[0], g[:, 1] - cam[1])
        ok = np.isfinite(d) & (d <= MAX_RANGE_M)
        # walk up from the bottom row while the ground stays near and keeps receding
        bad = np.where(~ok | (np.r_[0, np.diff(d)] < -1e-6))[0]
        top = ys[bad[0] - 1] if len(bad) and bad[0] > 0 else (ys[-1] if not len(bad) else H - 1)
        poly_top.append([int(round(x)), int(round(top))])
    return [[0, H - 1]] + poly_top + [[W - 1, H - 1]]


def main():
    from project_config import load_calibration, load_config

    cfg = load_config(SITE, CAMERA)
    calib = load_calibration(CAMERA, site=SITE)
    W, H = calib["fitted_image_size"]
    det_dir = cfg["detections_dir"]
    det_dir.mkdir(parents=True, exist_ok=True)
    ledger = pd.read_csv(RUN / "processing_ledger.csv").set_index("clip_id")
    AL = pd.read_csv(ALIGNMENT).set_index("clip_id")
    kp_cols = [f"kp{k}_{s}" for k in range(17) for s in ("x", "y", "c")]
    rows, report = [], []
    for d in sorted((RUN / "clips").glob(f"{FOLDER}__clip*")):
        src_id = d.name
        n = src_id.split("__clip")[1]
        cid = clip_id_for(n)
        L = ledger.loc[src_id]
        fps = float(L.source_fps)
        try:
            raw = pd.read_csv(d / "detections.csv.gz")
        except pd.errors.EmptyDataError:
            raw = pd.DataFrame(columns=["frame", "confidence", "x1", "y1", "x2", "y2"] + kp_cols)
        hue = pd.read_csv(d / "shared_tracking" / "hue_features.csv.gz") if len(raw) else pd.DataFrame()
        assert len(hue) == len(raw), f"{src_id}: hue rows {len(hue)} != detections {len(raw)}"
        raw["det"] = raw.groupby("frame").cumcount()
        df = unmirror(align(raw, AL.loc[src_id]), W) if len(raw) else raw
        out = pd.DataFrame({"clip_id": cid, "frame": df["frame"].astype(int), "t_s": df["frame"] / fps,
                            "det": df["det"].astype(int), "conf": df["confidence"],
                            "x1": df.x1, "y1": df.y1, "x2": df.x2, "y2": df.y2,
                            "foot_x": (df.x1 + df.x2) / 2, "foot_y": df.y2})
        out = pd.concat([out, df[kp_cols].reset_index(drop=True)], axis=1)
        out.to_csv(det_dir / f"{cid}_tracks.csv", index=False)
        if len(hue):
            hue = hue.drop(columns=[c for c in ("source_frame",) if c in hue]).assign(det=raw["det"].to_numpy())
            hue.to_csv(det_dir / f"{cid}_hue.csv.gz", index=False, compression="gzip")
        dur = float(L.encoded_duration_s)
        rows.append(dict(clip_id=cid, filename=f"{SITE}/{DATE.replace('-', '')}/{CAMERA}/{FOLDER}/clip{n}.mp4",
                         site_id=SITE, camera_position_id=CAMERA, date=DATE, start_time="", end_time="",
                         day_of_week=pd.Timestamp(DATE).day_name()[:3], device=DEVICE,
                         lens_mode="stock (assumed rectilinear)", camera_height_m="", mount="about 30 in below the GoPro",
                         fps=f"{fps:.5f}", resolution=f"{H}p", tracked="yes", features_done="no",
                         notes=f"ESP32 clip{n}; picture mirrored by the camera (flipped in 1.1); detections from Rachel's v10 run; no clock",
                         recording_id=cid, chapter="", original_filename=f"clip{n}.mp4", duration_s=f"{dur:.3f}",
                         season="winter", process_fps=f"{fps:.5f}"))
        report.append((cid, len(out)))
    sa = {"camera_position_id": CAMERA, "frame": "whole view (1.1_import_esp32_detections.py)", "frame_size": [W, H],
          "pixel_space": "raw frame, flipped back to the real orientation; same pixels as the detections",
          "polygon": study_area(calib, W, H), "date": pd.Timestamp.today().date().isoformat(),
          "note": f"No drawn study area: everyone in view out to {MAX_RANGE_M:g} m from the camera."}
    json.dump(sa, open(cfg["calib_dir"] / "study_area_px.json", "w"), indent=1)
    # manifest: replace this camera's rows
    man = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", dtype=str, keep_default_na=False)
    man = man[man.camera_position_id != CAMERA]
    new = pd.DataFrame(rows).reindex(columns=man.columns, fill_value="")
    pd.concat([man, new], ignore_index=True).to_csv(ROOT / "Data" / "footage_manifest.csv", index=False)
    print(f"{CAMERA}: {len(rows)} clips, {sum(n for _, n in report):,} detections; manifest rows written; study area {len(sa['polygon'])} corners")


if __name__ == "__main__":
    main()
