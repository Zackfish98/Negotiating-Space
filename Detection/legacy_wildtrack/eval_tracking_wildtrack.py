from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import motmetrics as mm

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
from project_config import load_config

# ---------- settings ----------
# WILDTRACK only: scores ByteTrack's IDs against the dataset's ground truth.
MODEL_NAME = "yolov8m-pose"
MAX_IOU = 0.5  # pairs with IoU below 0.5 can't match
METRICS = ["num_unique_objects", "num_switches", "idf1", "mota", "num_fragmentations", "mostly_tracked", "mostly_lost"]

# ---------- paths ----------
cfg = load_config("wildtrack", "C1")  # WILDTRACK test dataset
cam, view = cfg["camera"], cfg["view_num"]
if view is None:
    raise SystemExit(f"Set view_num for camera {cam} in {cfg['site_dir'] / 'site.json'}")
gt_dir = cfg["dataset_root"] / "annotations_positions"
gt_files = sorted(gt_dir.glob("*.json"))
if not gt_files:
    raise SystemExit(f"No ground truth found in {gt_dir}. Is the working drive mounted?")

det = pd.read_csv(cfg["detections_dir"] / f"detections_{cam}_{MODEL_NAME}.csv", usecols=["file", "track_id", "x1", "y1", "x2", "y2"])
det = det[det["track_id"] >= 0]
det["stem"] = det["file"].map(lambda f: Path(f).stem)
by_frame = dict(tuple(det.groupby("stem")))
print(f"{cam}: {len(gt_files)} ground-truth frames, {det['stem'].nunique()} frames with tracked detections")


def iou_distance(a, b):
    """1 - IoU between xyxy boxes, NaN where IoU < MAX_IOU (no match).
    Same as mm.distances.iou_matrix, which breaks on NumPy 2 (np.asfarray)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    iou = inter / (area(a)[:, None] + area(b)[None, :] - inter)
    return np.where(iou >= MAX_IOU, 1 - iou, np.nan)


# ---------- accumulate frame by frame ----------
acc = mm.MOTAccumulator(auto_id=True)
unmatched_files = 0
for f in gt_files:
    gt_ids, gt_boxes = [], []
    for person in json.load(open(f)):
        v = next(v for v in person["views"] if v["viewNum"] == view)
        if v["xmin"] == -1:
            continue  # not visible in this camera
        gt_ids.append(person["personID"])
        gt_boxes.append([v["xmin"], v["ymin"], v["xmax"], v["ymax"]])
    gt_boxes = np.array(gt_boxes, dtype=float).reshape(-1, 4)

    h = by_frame.get(f.stem)
    if h is None:
        unmatched_files += 1
        h = det.iloc[:0]
    hyp_ids = h["track_id"].tolist()
    dist = iou_distance(gt_boxes, h[["x1", "y1", "x2", "y2"]].values)
    acc.update(gt_ids, hyp_ids, dist)

if unmatched_files:
    print(f"{unmatched_files} ground-truth frames have no detections (counted as all misses)")

# ---------- report ----------
summary = mm.metrics.create().compute(acc, metrics=METRICS, name=cam)
r = summary.iloc[0]
print(f"\nTracking vs WILDTRACK ground truth ({cam}, IoU ≥ {MAX_IOU}):")
print(f"  ground-truth people:  {int(r.num_unique_objects)}")
print(f"  ID switches:          {int(r.num_switches)}")
print(f"  fragmentations:       {int(r.num_fragmentations)}")
print(f"  IDF1:                 {r.idf1:.3f}")
print(f"  MOTA:                 {r.mota:.3f}")
print(f"  mostly tracked:       {int(r.mostly_tracked)}")
print(f"  mostly lost:          {int(r.mostly_lost)}")

out = cfg["checks_dir"] / f"tracking_eval_{cam}.csv"
summary.to_csv(out, index_label="camera")
print(f"\nSaved {out.name} to {cfg['checks_dir']}")
