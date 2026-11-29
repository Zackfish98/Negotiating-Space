from pathlib import Path
import sys
import json
import itertools
import numpy as np
import pandas as pd
import motmetrics as mm

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
sys.path.insert(0, str(ROOT / "Detection" / "processing"))
from project_config import load_config, clip_fps
import body_geometry as bg
from groundbased_tracker import UCMCTracker  # = GroundBasedTracker

# ---------- settings ----------
# WILDTRACK only: UCMCTrack-style ground-plane tracking vs ByteTrack, scored against the
# annotations. Parameters are picked on the first half of the frames and reported on the
# second half, so the comparison isn't tuned on the frames it's scored on.
MODEL_NAME = "yolov8m-pose"
IMGSZ, CONF = 1920, 0.20  # as in 01_detect.py
MAX_IOU = 0.5
UV_ERR = {"u": (2, 13), "v": (2, 10)}  # pixel error = 5% of box height, clamped (UCMCTrack's values)
GRID = {"a1": [-2, 0, 1, 2, 3, 5], "wx": [0.1, 0.25, 0.5], "max_age": [2, 4, 10]}  # cost = D² + log det S, so it can go below 0
UCMC_DEFAULTS = {"a1": 100, "wx": 5, "vmax": 10, "max_age": 10}  # the repo's MOT17 settings
METRICS = ["num_switches", "idf1", "mota", "num_fragmentations", "mostly_tracked", "mostly_lost"]

# ---------- paths ----------
cfg = load_config("wildtrack", "C1")  # WILDTRACK test dataset
cam_id, view = cfg["camera"], cfg["view_num"]
fps = clip_fps(cfg)
det_dir = cfg["detections_dir"]
raw_csv = det_dir / f"detections_{cam_id}_{MODEL_NAME}_raw.csv"
gt_files = sorted((cfg["dataset_root"] / "annotations_positions").glob("*.json"))
if not gt_files:
    raise SystemExit("No WILDTRACK annotations found. Is the working drive mounted?")

# ---------- raw detections (no tracker), cached ----------
# The ByteTrack file only keeps the boxes ByteTrack kept, so the tracker under test starts
# from every detection YOLO makes instead.
if not raw_csv.exists():
    from ultralytics import YOLO

    weights = ROOT / f"{MODEL_NAME}.pt"
    model = YOLO(str(weights) if weights.exists() else f"{MODEL_NAME}.pt")
    images = sorted(cfg["frames_dir"].glob("*.png")) or sorted(cfg["frames_dir"].glob("*.jpg"))
    rows = []
    for i, img in enumerate(images):
        r = model(str(img), imgsz=IMGSZ, conf=CONF, device="mps", verbose=False)[0]
        for d, (box, c, kp) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.keypoints.data.tolist())):
            row = {"frame": i, "file": img.name, "det": d, "conf": c, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
            for k, (x, y, kc) in enumerate(kp):
                row[f"kp{k}_x"], row[f"kp{k}_y"], row[f"kp{k}_c"] = x, y, kc
            rows.append(row)
        if i % 50 == 0:
            print(f"  detected frame {i}/{len(images)}")
    pd.DataFrame(rows).to_csv(raw_csv, index=False)
raw = pd.read_csv(raw_csv)
print(f"{cam_id}: {len(raw)} raw detections in {raw['frame'].nunique()} frames at {fps:g} fps")

# ---------- ground points + their uncertainty ----------
cam = bg.wildtrack_camera(cfg)
offset, _ = bg.ankle_offset_frac(raw)
px = bg.method_pixels(raw, offset)
h = (raw["y2"] - raw["y1"]).to_numpy()
su, sv = np.clip(0.05 * h, *UV_ERR["u"]), np.clip(0.05 * h, *UV_ERR["v"])


def mapped(points):
    """Ground points (m) and their covariance R = J diag(su², sv²) Jᵀ, J = d(ground)/d(pixel)."""
    g = cam.to_ground(points)
    Ju = (cam.to_ground(points + [1, 0]) - cam.to_ground(points - [1, 0])) / 2
    Jv = (cam.to_ground(points + [0, 1]) - cam.to_ground(points - [0, 1])) / 2
    J = np.stack([Ju, Jv], axis=2)  # (N, 2, 2): columns = d/du, d/dv
    return g, np.einsum("nik,nk,njk->nij", J, np.column_stack([su ** 2, sv ** 2]), J)


ankle_or_box = np.where(np.isnan(px["ankle"]), px["box"], px["ankle"])
points = {"box bottom": mapped(px["box"]), "ankle → box": mapped(ankle_or_box)}

# ---------- ground truth per frame ----------
gt = {}
for f in gt_files:
    ids, boxes = [], []
    for p in json.load(open(f)):
        v = next(v for v in p["views"] if v["viewNum"] == view)
        if v["xmin"] != -1:
            ids.append(p["personID"])
            boxes.append([v["xmin"], v["ymin"], v["xmax"], v["ymax"]])
    gt[f.stem] = (ids, np.array(boxes, float).reshape(-1, 4))
stems = sorted(gt)
halves = {"tune (1st half)": set(stems[: len(stems) // 2]), "test (2nd half)": set(stems[len(stems) // 2:])}


def iou_distance(a, b):
    """1 - IoU, NaN below MAX_IOU (as in eval_tracking_wildtrack.py)."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    iou = inter / (area(a)[:, None] + area(b)[None, :] - inter)
    return np.where(iou >= MAX_IOU, 1 - iou, np.nan)


def evaluate(tracked, frames):
    """motmetrics over the given frame stems; tracked needs file, track_id, x1..y2."""
    acc = mm.MOTAccumulator(auto_id=True)
    by = dict(tuple(tracked[tracked["track_id"] >= 0].assign(stem=lambda d: d["file"].str[:-4]).groupby("stem")))
    for s in sorted(frames):
        ids, boxes = gt[s]
        hyp = by.get(s, tracked.iloc[:0])
        acc.update(ids, hyp["track_id"].tolist(), iou_distance(boxes, hyp[["x1", "y1", "x2", "y2"]].to_numpy(float)))
    return mm.metrics.create().compute(acc, metrics=METRICS).iloc[0]


def run(xy, R, **params):
    trk = UCMCTracker(fps, a2=params.get("a1", 30), **params)
    ids = np.full(len(raw), -1)
    for _, idx in raw.groupby("frame").indices.items():
        ids[idx] = trk.update(xy[idx], R[idx], raw["conf"].to_numpy()[idx])
    return raw.assign(track_id=ids)


# ---------- baseline: ByteTrack ----------
byte = pd.read_csv(det_dir / f"detections_{cam_id}_{MODEL_NAME}.csv", usecols=["file", "track_id", "x1", "y1", "x2", "y2"])
rows = [{"tracker": "ByteTrack (current)", "points": "image boxes", "params": "", "half": hn, **evaluate(byte, hs)} for hn, hs in halves.items()]

# ---------- UCMC: grid on the first half, best reported on the second ----------
for name, (xy, R) in points.items():
    rows += [{"tracker": "UCMC, repo defaults", "points": name, "params": str(UCMC_DEFAULTS), "half": hn,
              **evaluate(run(xy, R, **UCMC_DEFAULTS), hs)} for hn, hs in halves.items()]
    tuned = []
    for a1, wx, age in itertools.product(*GRID.values()):
        p = {"a1": a1, "wx": wx, "wy": wx, "max_age": age}
        tuned.append((evaluate(run(xy, R, **p), halves["tune (1st half)"])["idf1"], p))
    best = max(tuned, key=lambda x: x[0])[1]
    out = run(xy, R, **best)
    rows += [{"tracker": "UCMC, tuned", "points": name, "params": str(best), "half": hn, **evaluate(out, hs)} for hn, hs in halves.items()]
    print(f"  {name}: best on 1st half {best}")
    if name == "ankle → box":
        out[out["track_id"] >= 0].to_csv(det_dir / f"detections_{cam_id}_{MODEL_NAME}_ucmc.csv", index=False)

# ---------- report ----------
res = pd.DataFrame(rows)
res.to_csv(cfg["checks_dir"] / f"tracking_eval_ucmc_{cam_id}.csv", index=False)
for hn in halves:
    print(f"\n{hn}  ({len(halves[hn])} frames, IoU ≥ {MAX_IOU})")
    print(f"  {'tracker':<22}{'points':<14}{'switches':>9}{'IDF1':>7}{'MOTA':>7}{'frag':>6}{'MT':>5}{'ML':>5}")
    for _, r in res[res["half"] == hn].iterrows():
        print(f"  {r['tracker']:<22}{r['points']:<14}{int(r['num_switches']):>9}{r['idf1']:>7.3f}{r['mota']:>7.3f}"
              f"{int(r['num_fragmentations']):>6}{int(r['mostly_tracked']):>5}{int(r['mostly_lost']):>5}")
print(f"\nSaved tracking_eval_ucmc_{cam_id}.csv to {cfg['checks_dir']} and the tuned ankle run's tracks to {det_dir}")
