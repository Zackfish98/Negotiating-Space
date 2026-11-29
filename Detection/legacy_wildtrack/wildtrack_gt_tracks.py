from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import cv2
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon, mapping, shape

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
from project_config import load_config

# ---------- settings ----------
# WILDTRACK only. ByteTrack's IDs on the 2 fps subsets switch too often to build
# track features on (see eval_tracking_wildtrack.py), so for this test the tracks
# come from WILDTRACK's annotations: personID = track_id, positionID = ground point
# (triangulated from all 7 cameras). The annotations have no keypoints, so each
# annotated box takes the keypoints of the YOLO detection it overlaps best.
# Output has the same columns as detections_<cam>_ground_all_master.csv.
TAG = "master"  # calibration (H, study area) to use
OUT_TAG = "gt"
MODEL_NAME = "yolov8m-pose"
MIN_IOU = 0.5  # annotated box ↔ YOLO box; below this the person gets no keypoints

# ---------- paths ----------
cfg = load_config("wildtrack", "C1")  # WILDTRACK test dataset
cam, view, calib_name = cfg["camera"], cfg["view_num"], cfg["calib_name"]
root, calib_dir, out_dir = cfg["dataset_root"], cfg["calib_dir"], cfg["detections_dir"]
gt_files = sorted((root / "annotations_positions").glob("*.json"))
if not gt_files:
    raise SystemExit(f"No annotations in {root / 'annotations_positions'}. Is the working drive mounted?")

# same frame numbering as 01_detect.py: index into the sorted image list
images = sorted(cfg["frames_dir"].glob("*.png")) or sorted(cfg["frames_dir"].glob("*.jpg"))
frame_of = {img.stem: i for i, img in enumerate(images)}

yolo = pd.read_csv(out_dir / f"detections_{cam}_{MODEL_NAME}.csv")
yolo["stem"] = yolo["file"].map(lambda f: Path(f).stem)
yolo_by_frame = dict(tuple(yolo.groupby("stem")))
kp_cols = [c for c in yolo.columns if c.startswith("kp")]

# ---------- WILDTRACK ground (m) → site CRS ----------
# H_master = S @ H_calib, where H_calib maps pixels to WILDTRACK's ground frame (m)
# and S aligns that frame to the site CRS (homography_calibration_imported.py).
# So S = H_master @ inv(H_calib) takes positionID ground points straight to the CRS.
def read_numbers(path, tag):
    node = ET.parse(path).getroot().find(tag)
    data = node.find("data") if node.find("data") is not None else node
    return np.array([float(v) for v in data.text.split()])


K = read_numbers(root / "calibrations/intrinsic_zero" / f"intr_{calib_name}.xml", "camera_matrix").reshape(3, 3)
rvec = read_numbers(root / "calibrations/extrinsic" / f"extr_{calib_name}.xml", "rvec")
tvec = read_numbers(root / "calibrations/extrinsic" / f"extr_{calib_name}.xml", "tvec")
R, _ = cv2.Rodrigues(rvec)
H_calib = np.diag([0.01, 0.01, 1.0]) @ np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], tvec]))
H = np.load(calib_dir / f"H_{cam}_{TAG}.npy")
S = H @ np.linalg.inv(H_calib)
S /= S[2, 2]
if np.abs(S[2, :2]).max() > 1e-6:
    print(f"[warn] alignment isn't affine (last row {S[2]}); check H_{cam}_{TAG}.npy")


def position_to_ground(pid):
    """WILDTRACK positionID → (x, y) in the site CRS. Grid: 480 wide, 2.5 cm cells, origin (-3, -9) m."""
    local = np.array([-3.0 + 0.025 * (pid % 480), -9.0 + 0.025 * (pid // 480), 1.0])
    g = S @ local
    return g[0] / g[2], g[1] / g[2]


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


# ---------- observed area: study area ∩ WILDTRACK's annotated ground grid ----------
# People outside the grid aren't annotated, so tracks end at its edge. in_study_area and
# the edge features (03) use this overlap; otherwise every grid-edge end looks like an exit.
study_area = shape(json.load(open(calib_dir / f"study_area_{TAG}.geojson"))["features"][0]["geometry"])
grid = Polygon([position_to_ground(0), position_to_ground(479), position_to_ground(480 * 1440 - 1), position_to_ground(480 * 1439)])
observed = study_area.intersection(grid)
epsg = cfg["crs"].split(":")[-1]
with open(out_dir / f"observed_area_{OUT_TAG}.geojson", "w") as f:
    json.dump(
        {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::" + epsg}},
            "features": [{"type": "Feature", "geometry": mapping(observed), "properties": {"name": "study area ∩ annotated grid"}}],
        },
        f,
    )
print(f"Observed area: {observed.area:.0f} of {study_area.area:.0f} m² of the study area is inside the annotated grid")

# ---------- annotated people, one row per person per frame ----------
rows = []
for f in gt_files:
    if f.stem not in frame_of:
        continue
    people = []
    for person in json.load(open(f)):
        v = next(v for v in person["views"] if v["viewNum"] == view)
        if v["xmin"] == -1:
            continue  # not visible in this camera
        people.append((person, [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]))
    if not people:
        continue

    # one-to-one match to YOLO boxes by IoU
    gt_boxes = np.array([b for _, b in people], dtype=float)
    y = yolo_by_frame.get(f.stem, yolo.iloc[:0])
    match = {}
    if len(y):
        m = iou(gt_boxes, y[["x1", "y1", "x2", "y2"]].values)
        for gi, yi in zip(*linear_sum_assignment(-m)):
            if m[gi, yi] >= MIN_IOU:
                match[gi] = (y.iloc[yi], m[gi, yi])

    for det, (person, (x1, y1, x2, y2)) in enumerate(people):
        gx, gy = position_to_ground(person["positionID"])
        row = {
            "frame": frame_of[f.stem], "file": images[frame_of[f.stem]].name, "det": det,
            "track_id": person["personID"], "conf": np.nan,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2, "foot_x": (x1 + x2) / 2, "foot_y": y2,
        }
        row.update({c: np.nan for c in kp_cols})
        if det in match:
            yrow, m_iou = match[det]
            row["conf"] = yrow["conf"]
            row.update(yrow[kp_cols].to_dict())
            row["yolo_det"], row["match_iou"] = int(yrow["det"]), m_iou
        else:
            row["yolo_det"], row["match_iou"] = -1, np.nan
        row["ground_x"], row["ground_y"] = gx, gy
        row["in_study_area"] = observed.contains(Point(gx, gy))
        rows.append(row)

df = pd.DataFrame(rows)
out = out_dir / f"detections_{cam}_ground_all_{OUT_TAG}.csv"
df.to_csv(out, index=False)

# ---------- summary ----------
inside = df[df["in_study_area"]]
matched = inside["yolo_det"] >= 0
print(f"{cam}: {len(gt_files)} annotated frames, {df['track_id'].nunique()} people visible in this camera")
print(f"{len(df)} person-frames, {len(inside)} inside the observed area ({inside['track_id'].nunique()} people)")
print(
    f"Keypoints attached (YOLO box IoU ≥ {MIN_IOU}): {matched.sum()} of {len(inside)} "
    f"inside the observed area ({matched.mean():.0%}); median IoU {inside.loc[matched, 'match_iou'].median():.2f}"
)
per_person = inside.groupby("track_id")["yolo_det"].apply(lambda s: (s >= 0).mean())
print(f"Share of each person's frames with keypoints: median {per_person.median():.0%}, {(per_person == 0).sum()} people with none")
print(f"Saved {out.name} to {out_dir}")
