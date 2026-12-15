"""Per-track-end colour signatures for linking people across chapter boundaries and recording gaps (7.0).

Called by 4.0 when ENDS_FILE = True. For each track's FIRST and LAST end: the frame within WINDOW_S of that end with
the largest box; on that frame
  shoulder/R  cross_clip_links.torso_hist: shoulder line (keypoints 5-6, conf > 0.3) down 1.3 x shoulder width,
              padded 10% each side; 12x6x6 HSV histogram, L1-normalised (432 numbers)
  mask/R      the same 12x6x6 histogram on the seg mask's torso band (20-50% of the box height); yolov8m-seg runs
              on a crop around this one box only (box padded by its own size each side, at least 256 px)
Distances: Bhattacharyya (0 same, 1 different). The crops, masks and R come from
Test/detection_stitching_test/dst_lib.py (stage 2 / 2b of the detection + stitching test, 2026-12-14).

WRITES  <detections_dir>/<clip_id>_ends.csv.gz: clip_id, track_id, end (first / last), frame, t_s, x1..y2,
        has_shoulder, has_mask, sh_0..sh_431, mk_0..mk_431 (blank when missing). Numbers only, no pixels.
"""
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WINDOW_S = 3.0  # an end's frame: the largest box within this many seconds of the end
SEG_MODEL = "yolov8m-seg.pt"
SEG_CONF = 0.25
SEG_MATCH_IOU = 0.5  # a seg instance belongs to the box when their boxes overlap this much (best one wins)
N_BINS = 432
_DST = None


def dst():
    """Test/detection_stitching_test/dst_lib.py (crops, masks, R), imported once."""
    global _DST
    if _DST is None:
        p = ROOT / "Test" / "detection_stitching_test" / "dst_lib.py"
        spec = importlib.util.spec_from_file_location("dst_lib", p)
        _DST = importlib.util.module_from_spec(spec)
        sys.modules["dst_lib"] = _DST
        spec.loader.exec_module(_DST)
    return _DST


def pick_end_frames(df, window_s=WINDOW_S):
    """One row per (track, end): the detection with the largest box within window_s of the track's first / last
    time. df: 4.0's tracks rows (track_id >= 0)."""
    d = df[df["track_id"] >= 0].copy()
    d["area"] = (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
    out = []
    for tid, g in d.groupby("track_id"):
        t0, t1 = g["t_s"].min(), g["t_s"].max()
        for end, sel in (("first", g["t_s"] <= t0 + window_s), ("last", g["t_s"] >= t1 - window_s)):
            r = g[sel].sort_values("area", ascending=False).iloc[0]
            out.append({**r.to_dict(), "end": end})
    return pd.DataFrame(out)


def mask_r(img, box, model, device, L):
    """mask/R of one box: seg on a crop around it (fixed input size), the instance matching the box, its torso band."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = max(w, (256 - w) / 2), max(h, (256 - h) / 2)
    cx0, cy0 = int(max(0, x1 - px)), int(max(0, y1 - py))
    cx1, cy1 = int(min(W, x2 + px)), int(min(H, y2 + py))
    crop = img[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return None
    need = max(crop.shape[:2])
    sz = next((c for c in L.CROP_SIZES if c >= need), L.CROP_SIZES[-1])
    r = model(crop, imgsz=sz, conf=SEG_CONF, device=device, verbose=False, max_det=100)[0]
    d = L._unpack(r, "seg", (cx0, cy0))
    if not len(d["conf"]):
        return None
    iou = L.tu.iou_matrix(np.asarray(box, float)[None], d["boxes"])[0]
    j = int(np.argmax(iou))
    if iou[j] < SEG_MATCH_IOU:
        return None
    bx0, by0 = int(max(0, x1)), int(max(0, y1))
    bx1, by1 = int(min(W, x2 + 1)), int(min(H, y2 + 1))
    if bx1 <= bx0 or by1 <= by0:
        return None
    pm = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    cv2.fillPoly(pm, [np.round(d["polys"][j] - [bx0, by0]).astype(np.int32)], 1)
    a = int(round(y1 + L.BAND_ROWS["torso"][0] * h - by0))
    b = int(round(y1 + L.BAND_ROWS["torso"][1] * h - by0))
    tm = np.zeros_like(pm, bool)
    tm[max(0, a):max(0, b), :] = True
    tm &= pm.astype(bool)
    hsv = cv2.cvtColor(img[by0:by1, bx0:bx1], cv2.COLOR_BGR2HSV)
    return L.r_mask_hist(hsv, tm)


def write_ends(video_path, clip_id, df, out_path, device=None, log=print):
    """Measure every track end of a clip and write <clip_id>_ends.csv.gz (temporary name, then renamed).
    Frames are read in one sequential pass. Returns (n ends, seconds)."""
    t_start = time.perf_counter()
    L = dst()
    ends = pick_end_frames(df)
    cols = ["clip_id", "track_id", "end", "frame", "t_s", "x1", "y1", "x2", "y2", "has_shoulder", "has_mask"]
    sh_cols, mk_cols = [f"sh_{i}" for i in range(N_BINS)], [f"mk_{i}" for i in range(N_BINS)]
    if ends.empty:
        pd.DataFrame(columns=cols + sh_cols + mk_cols).to_csv(out_path, index=False, compression="gzip")
        return 0, 0.0
    if device is None:
        device = L.tu.pick_device()
    model = L.get_model(str(ROOT / SEG_MODEL))
    need = {}
    for i, f in enumerate(ends["frame"].astype(int)):
        need.setdefault(f, []).append(i)
    SH = np.full((len(ends), N_BINS), np.nan, np.float32)
    MK = np.full((len(ends), N_BINS), np.nan, np.float32)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    last, i = max(need), -1
    while i < last:
        if not cap.grab():
            break
        i += 1
        if i not in need:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        for k in need[i]:
            r = ends.iloc[k]
            kp = np.array([[r[f"kp{j}_x"], r[f"kp{j}_y"], r[f"kp{j}_c"]] for j in range(17)], float)
            h = L.r_hist(img, kp)
            if h is not None:
                SH[k] = h
            m = mask_r(img, (r.x1, r.y1, r.x2, r.y2), model, device, L)
            if m is not None:
                MK[k] = m
    cap.release()
    out = ends[["clip_id", "track_id", "end", "frame", "t_s", "x1", "y1", "x2", "y2"]].copy()
    out["clip_id"] = clip_id
    out["has_shoulder"] = ~np.isnan(SH[:, 0])
    out["has_mask"] = ~np.isnan(MK[:, 0])
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(np.round(SH, 5), columns=sh_cols),
                     pd.DataFrame(np.round(MK, 5), columns=mk_cols)], axis=1)
    tmp = Path(str(out_path) + ".tmp")
    out.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(out_path)
    s = time.perf_counter() - t_start
    log(f"Track ends: {len(out)} ends ({int(out.has_mask.sum())} with mask/R, {int(out.has_shoulder.sum())} with "
        f"shoulder/R) in {s:.0f} s ({s / max(1, len(out)):.2f} s per end) -> {Path(out_path).name}")
    return len(out), s


def read_ends(path):
    """{(track_id, end): {"mask": hist or None, "shoulder": hist or None}} from an ends file."""
    if not Path(path).exists():
        return {}
    e = pd.read_csv(path)
    sh_cols, mk_cols = [f"sh_{i}" for i in range(N_BINS)], [f"mk_{i}" for i in range(N_BINS)]
    SH, MK = e[sh_cols].to_numpy(np.float32), e[mk_cols].to_numpy(np.float32)
    out = {}
    for i, r in enumerate(e[["track_id", "end"]].itertuples(index=False)):
        out[(int(r.track_id), r.end)] = {"mask": None if np.isnan(MK[i, 0]) else MK[i],
                                         "shoulder": None if np.isnan(SH[i, 0]) else SH[i]}
    return out
