"""Helpers for the detection + stitching test (detection_stitching_test.ipynb). A test only: nothing here is imported by
the pipeline and nothing in the pipeline changes. The pipeline's own functions and constants are imported
(tracking_utils, 4.0's process_clip, project_config) and Test/appearance_cues_test/appearance_lib.py for the colour
signatures and pair building.

Stage 1  who gets found?          detector variants + voters (seg, head) + cascades, scored on CVAT ground truth
Stage 2  who is who?              colour regions (poly / poly+bands / mask) x signatures (V0 / V1) on matched detections
Stage 3  one track per person?    4.0's own detect -> track -> stitch over the labelled windows, with a variant swapped in

Only numbers are kept on disk (Outputs/, git-ignored by Test/*/Outputs/), apart from the missed-people sheet. Seg masks
are cached as polygons in Outputs/cache/ (also git-ignored)."""
import contextlib
import hashlib
import importlib.util
import json
import math
import pickle
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT, ROOT / "Detection" / "processing", ROOT / "Detection" / "features", ROOT / "Detection" / "calibration",
           ROOT / "Test" / "appearance_cues_test"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tracking_utils as tu  # noqa: E402
import appearance_lib as al  # noqa: E402
import body_geometry as bgeo  # noqa: E402
from height_map import HeightMap  # noqa: E402
from project_config import load_config, load_calibration  # noqa: E402

KP_MIN = tu.KP_MIN
IMG_BANDS = (0.35, 0.60)  # the earlier tests' near / middle / far edges (foot y / frame height), turned into metres below


# ====================================================================== samples and ground truth
class Sample:
    """One labelled review folder: frames (JPEG), the task -> clip frame map, GT boxes (if annotations_gt.zip exists)."""

    def __init__(self, site, camera, name, who, min_frame=None):
        self.site, self.camera, self.name, self.who = site, camera, name, who
        self.cfg = load_config(site, camera)
        self.dir = self.cfg["calib_dir"] / "review" / name
        self.man = json.load(open(self.dir / "label_manifest.json"))
        self.clip_id = self.man["clip_id"]
        self.clip_fps = float(self.man["clip_fps"])
        t2c = self.man["task_frame_to_clip_frame"]
        self.task_to_clip = {int(k): int(v) for k, v in t2c.items()}
        self.min_frame = min_frame
        frames = sorted(self.task_to_clip.values())
        if min_frame is not None:
            frames = [f for f in frames if f > min_frame]
        self.frames = frames
        self.gt_zip = self.dir / "annotations_gt.zip"
        self.has_gt = self.gt_zip.exists()
        self.gt = read_gt(self.gt_zip, self.task_to_clip) if self.has_gt else None
        if self.gt is not None and min_frame is not None:
            self.gt = self.gt[self.gt.clip_frame > min_frame].reset_index(drop=True)
        if self.gt is not None:
            self.gt["label_src"] = label_source(self.gt, self.dir / "annotations_prefill.xml")

    @property
    def key(self):
        return self.name.split("_")[0] + "_" + self.name.split("_")[1]

    def image_path(self, f):
        return self.dir / "images" / f"frame_{int(f):06d}.jpg"

    def image(self, f):
        img = cv2.imread(str(self.image_path(f)))
        if img is None:
            raise FileNotFoundError(self.image_path(f))
        return img


def read_gt(path, task_to_clip):
    """CVAT for video 1.1 -> one row per visible box, with keyframe, occluded and posture (the `posture` select, or the
    older `sitting` checkbox: true -> sitting, false -> 'not sitting')."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("annotations.xml"))
    rows = []
    for t in root.findall("track"):
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            tf = int(b.get("frame"))
            if tf not in task_to_clip:
                continue
            att = {a.get("name"): (a.text or "").strip() for a in b.findall("attribute")}
            if "posture" in att:
                posture = att["posture"] or "unknown"
            elif "sitting" in att:
                posture = "sitting" if att["sitting"].lower() == "true" else "not sitting"
            else:
                posture = "unknown"
            rows.append({"task_frame": tf, "clip_frame": task_to_clip[tf], "gt_id": int(t.get("id")),
                         "keyframe": b.get("keyframe") == "1", "occluded": b.get("occluded") == "1", "posture": posture,
                         "x1": float(b.get("xtl")), "y1": float(b.get("ytl")), "x2": float(b.get("xbr")),
                         "y2": float(b.get("ybr"))})
    return pd.DataFrame(rows)


def label_source(gt, prefill_xml, same_iou=0.97):
    """Where each GT box came from: 'interpolated' (CVAT, not a keyframe), 'prefill kept' (a keyframe equal to a pre-fill
    box at that frame: the pre-fill came from the pipeline's own detections, so these favour the detector) or 'edited /
    drawn' (a keyframe Zach moved or added)."""
    out = np.where(gt.keyframe, "edited / drawn", "interpolated").astype(object)
    if not Path(prefill_xml).exists():
        return out
    root = ET.parse(prefill_xml).getroot()
    pf = {}
    for t in root.findall("track"):
        for b in t.findall("box"):
            if b.get("outside") != "1":
                pf.setdefault(int(b.get("frame")), []).append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
    B = gt[["x1", "y1", "x2", "y2"]].to_numpy(float)
    for i in np.flatnonzero(gt.keyframe.to_numpy()):
        P = pf.get(int(gt.task_frame.iloc[i]))
        if P and tu.iou_matrix(B[i][None], np.array(P))[0].max() >= same_iou:
            out[i] = "prefill kept"
    return out


class Position:
    """A camera position: frame size, study-area polygon, calibrated camera, height map and the distance bands in metres
    (the earlier tests' image bands, foot y at 0.35 / 0.60 of the frame height down the image centre, measured as ground
    distance from the point below the camera)."""

    def __init__(self, site, camera):
        cfg = load_config(site, camera)
        sa = json.load(open(cfg["calib_dir"] / "study_area_px.json"))
        self.frame_size = tuple(sa["frame_size"])
        self.area = MPath(np.array(sa["polygon"], float))
        self.cam = bgeo.bundle_camera(load_calibration(camera, site), self.frame_size)
        self.hmap = HeightMap.load(cfg)
        W, H = self.frame_size
        e = self.dist_m(np.array([[W / 2, IMG_BANDS[0] * H], [W / 2, IMG_BANDS[1] * H]]))
        self.band_edges_m = (float(e[1]), float(e[0]))  # near < e1 <= middle < e0 <= far

    def ground(self, px):
        px = np.asarray(px, float).reshape(-1, 2)
        return self.cam.to_ground(px) if len(px) else np.zeros((0, 2))

    def dist_m(self, px):
        g = self.ground(px)
        return np.hypot(g[:, 0] - self.cam.nadir[0], g[:, 1] - self.cam.nadir[1])

    def band(self, px):
        d = self.dist_m(px)
        a, b = self.band_edges_m
        return np.where(~np.isfinite(d), "unknown", np.where(d < a, "near", np.where(d < b, "middle", "far")))

    def inside(self, px):
        px = np.asarray(px, float).reshape(-1, 2)
        return self.area.contains_points(px) if len(px) else np.zeros(0, bool)


def feet(boxes):
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]


# ====================================================================== detections container
def empty_det(with_kp=True):
    d = {"boxes": np.zeros((0, 4)), "conf": np.zeros(0)}
    if with_kp:
        d["kps"] = np.zeros((0, 17, 3))
    return d


def take(d, idx):
    """Subset of a detection dict (boxes, conf, kps, polys, edge... all per-detection)."""
    idx = np.asarray(idx, int) if not (isinstance(idx, np.ndarray) and idx.dtype == bool) else np.flatnonzero(idx)
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and len(v) == len(d["conf"]):
            out[k] = v[idx]
        elif isinstance(v, list) and len(v) == len(d["conf"]):
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    return out


def concat(ds):
    ds = [d for d in ds if len(d["conf"])]
    if not ds:
        return None
    out = {}
    for k in ds[0]:
        v = ds[0][k]
        if isinstance(v, np.ndarray):
            out[k] = np.concatenate([d[k] for d in ds])
        elif isinstance(v, list):
            out[k] = sum((d[k] for d in ds), [])
    return out


def nms(boxes, scores, iou, edge=None, ios=None):
    """Greedy NMS (class-agnostic). With `edge` (bool per box: touches an inner tile edge) and `ios`, a pair where either
    box is cut by a tile edge is also merged when the smaller box lies `ios` inside the larger one (a person cut by a
    tile border), and cut boxes rank below whole ones. Returns kept indices, best first."""
    n = len(scores)
    if not n:
        return np.zeros(0, int)
    rank = np.asarray(scores, float) * (np.where(edge, 0.5, 1.0) if edge is not None else 1.0)
    order = np.argsort(-rank, kind="stable")
    B = np.asarray(boxes, float)[order]
    M = tu.iou_matrix(B, B)
    if edge is not None and ios is not None:
        area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        x1 = np.maximum(B[:, None, 0], B[None, :, 0])
        y1 = np.maximum(B[:, None, 1], B[None, :, 1])
        x2 = np.minimum(B[:, None, 2], B[None, :, 2])
        y2 = np.minimum(B[:, None, 3], B[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        IOS = inter / (np.minimum(area[:, None], area[None, :]) + 1e-9)
        E = np.asarray(edge, bool)[order]
        cut = E[:, None] | E[None, :]
    keep = []
    dead = np.zeros(n, bool)
    for i in range(n):
        if dead[i]:
            continue
        keep.append(i)
        sup = M[i] > iou
        if edge is not None and ios is not None:
            sup |= cut[i] & (IOS[i] > ios)
        sup[: i + 1] = False
        dead |= sup
    return order[np.array(keep, int)]


# ====================================================================== running a model on the review frames
MODELS = {}


def get_model(name):
    """Weights by path; a bare Ultralytics name (e.g. yolov8m-seg.pt) is looked for, and downloaded, in the repo root."""
    if name not in MODELS:
        import os
        from ultralytics import YOLO

        p = Path(name)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            cwd = os.getcwd()
            try:
                os.chdir(ROOT)
                YOLO(p.name)  # Ultralytics downloads its own weights by name into the current folder
            finally:
                os.chdir(cwd)
        MODELS[name] = YOLO(str(p), task="detect") if p.suffix == ".torchscript" else YOLO(str(p))
    return MODELS[name]


def round32(x):
    return max(320, int(math.ceil(x / 32) * 32))


def spec_key(spec):
    s = json.dumps(spec, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:10]


def _unpack(r, kind, off=(0, 0)):
    """Ultralytics result -> detection dict (person class only for seg / plain detectors), shifted by off."""
    ox, oy = off
    if r.boxes is None or len(r.boxes) == 0:
        return empty_det(kind == "pose")
    B = r.boxes.xyxy.cpu().numpy().astype(float)
    C = r.boxes.conf.cpu().numpy().astype(float)
    cls = r.boxes.cls.cpu().numpy().astype(int)
    keep = np.ones(len(C), bool) if kind in ("pose", "head") else (cls == 0)
    B, C = B[keep], C[keep]
    B[:, [0, 2]] += ox
    B[:, [1, 3]] += oy
    d = {"boxes": B, "conf": C}
    if kind == "pose":
        K = r.keypoints.data.cpu().numpy().astype(float)[keep]
        K[..., 0] += ox
        K[..., 1] += oy
        d["kps"] = K
    if kind == "seg":
        xy = r.masks.xy if r.masks is not None else [np.zeros((0, 2))] * len(keep)
        d["polys"] = [np.asarray(p, np.float32) + [ox, oy] for p, k in zip(xy, keep) if k]
    return d


def tiles(W, H, nx, ny, overlap):
    tw = W / (nx - (nx - 1) * overlap)
    th = H / (ny - (ny - 1) * overlap)
    out = []
    for j in range(ny):
        for i in range(nx):
            x0 = int(round(i * tw * (1 - overlap)))
            y0 = int(round(j * th * (1 - overlap)))
            out.append((x0, y0, min(W, int(round(x0 + tw))), min(H, int(round(y0 + th)))))
    return out


def infer(spec, img, device):
    device = spec.get("device") or device  # a spec may pin its device (the head TorchScript needs float64: CPU only)
    """One frame through one model spec. spec keys: model, kind (pose / seg / head), imgsz (None = native), iou, conf,
    tiles (None or [nx, ny]), tile_imgsz (None = the tile's own size, 1:1), augment."""
    if spec.get("augment") == "flip":  # Ultralytics ignores augment=True for pose: our own TTA = image + its mirror
        return flip_tta(spec, img, device)
    m = get_model(spec["model"])
    kw = dict(conf=spec["conf"], iou=spec["iou"], device=device, verbose=False, max_det=1000)
    if spec.get("augment"):
        kw["augment"] = True
    H, W = img.shape[:2]
    if not spec.get("tiles"):
        r = m(img, imgsz=tu.imgsz_for(img.shape, spec.get("imgsz")), **kw)[0]
        return _unpack(r, spec["kind"])
    T = tiles(W, H, spec["tiles"][0], spec["tiles"][1], spec.get("overlap", 0.2))
    crops = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in T]
    sz = spec.get("tile_imgsz") or round32(max(max(c.shape[:2]) for c in crops))
    parts = []
    rs = [m(c, imgsz=sz, **kw)[0] for c in crops] if spec.get("batch1") else m(crops, imgsz=sz, **kw)
    for (x0, y0, x1, y1), r in zip(T, rs):
        d = _unpack(r, spec["kind"], (x0, y0))
        b = d["boxes"]
        e = np.zeros(len(b), bool)
        if len(b):  # touches a tile border that is not a frame border
            e |= (x0 > 0) & (b[:, 0] <= x0 + 3)
            e |= (y0 > 0) & (b[:, 1] <= y0 + 3)
            e |= (x1 < W) & (b[:, 2] >= x1 - 3)
            e |= (y1 < H) & (b[:, 3] >= y1 - 3)
        d["edge"] = e
        parts.append(d)
    d = concat(parts)
    if d is None:
        d = empty_det(spec["kind"] == "pose")
        d["edge"] = np.zeros(0, bool)
        return d
    k = nms(d["boxes"], d["conf"], spec["iou"], d["edge"], spec.get("tile_ios", 0.6))
    return take(d, k)


COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # left <-> right keypoints


def flip_tta(spec, img, device):
    """Test-time augmentation for pose by hand: the frame and its horizontal mirror, mirrored back (keypoints swapped
    left/right), merged by NMS at the spec's IoU. Two model calls per frame."""
    base = {k: v for k, v in spec.items() if k != "augment"}
    W = img.shape[1]
    a = infer(base, img, device)
    b = infer(base, np.ascontiguousarray(img[:, ::-1]), device)
    if len(b["boxes"]):
        bx = b["boxes"].copy()
        b["boxes"] = np.stack([W - bx[:, 2], bx[:, 1], W - bx[:, 0], bx[:, 3]], 1)
        if "kps" in b and len(b["kps"]):
            K = b["kps"][:, COCO_FLIP].copy()
            K[..., 0] = W - K[..., 0]
            b["kps"] = K
    for d in (a, b):
        d.pop("edge", None)
    d = concat([a, b])
    if d is None:
        return a
    return take(d, nms(d["boxes"], d["conf"], spec["iou"]))


def run_spec(spec, samples, device, cache_dir, frames_per_sample=None, log=print):
    device = spec.get("device") or device
    """Run a spec on every frame of every sample (or the first n). Cached in cache_dir by spec + frames.
    Returns (dets {(sample, frame): dict}, timing dict)."""
    sel = {s.name: (s.frames if frames_per_sample is None else s.frames[:frames_per_sample]) for s in samples}
    key = spec_key({**spec, "frames": {k: [v[0], v[-1], len(v)] for k, v in sel.items()}, "device": device})
    p = Path(cache_dir) / f"{spec.get('name', 'run')}_{key}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    out, ms = {}, []
    m = get_model(spec["model"])  # load before timing
    warm = samples[0].image(sel[samples[0].name][0])
    try:
        infer(spec, warm, device)
    except Exception as e:  # e.g. TTA not supported for this task
        log(f"  {spec.get('name')}: failed on warm-up ({type(e).__name__}: {e})")
        return None, {"error": f"{type(e).__name__}: {e}"}
    t_all = time.perf_counter()
    for s in samples:
        for f in sel[s.name]:
            img = s.image(f)
            t0 = time.perf_counter()
            out[(s.name, f)] = infer(spec, img, device)
            ms.append(1000 * (time.perf_counter() - t0))
    timing = {"ms_per_frame": float(np.median(ms)), "ms_mean": float(np.mean(ms)), "n_frames": len(ms),
              "wall_s": time.perf_counter() - t_all, "device": device}
    res = (out, timing)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(res, f)
    log(f"  {spec.get('name')}: {len(ms)} frames, {timing['ms_per_frame']:.0f} ms/frame ({device})")
    return res


def filter_conf(dets, conf):
    return {k: take(d, d["conf"] >= conf) for k, d in dets.items()}


# ====================================================================== voters and cascades
def head_point(kp):
    """Head point from the pose's face keypoints (nose, eyes, ears >= KP_MIN; needs 2), or None."""
    ok = kp[:5, 2] >= KP_MIN
    if ok.sum() < 2:
        return None
    return kp[:5][ok, :2].mean(0)


def heads_in_top(box, heads, top=0.35):
    """Indices of head boxes whose centre lies in the top `top` of the box (and inside it horizontally)."""
    if heads is None or not len(heads["conf"]):
        return np.zeros(0, int)
    hb = heads["boxes"]
    cx, cy = (hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2
    ok = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[1] + top * (box[3] - box[1]))
    return np.flatnonzero(ok)


def poly_box_overlap(poly, box):
    """(share of the mask inside the box, share of the box the mask fills) for a polygon mask."""
    if poly is None or len(poly) < 3:
        return 0.0, 0.0
    x0 = int(math.floor(min(poly[:, 0].min(), box[0])))
    y0 = int(math.floor(min(poly[:, 1].min(), box[1])))
    x1 = int(math.ceil(max(poly[:, 0].max(), box[2]))) + 1
    y1 = int(math.ceil(max(poly[:, 1].max(), box[3]))) + 1
    s = max(1.0, max(x1 - x0, y1 - y0) / 400.0)  # rasterize at most ~400 px across
    w, h = int(math.ceil((x1 - x0) / s)) + 1, int(math.ceil((y1 - y0) / s)) + 1
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round((poly - [x0, y0]) / s).astype(np.int32)], 1)
    n = m.sum()
    if not n:
        return 0.0, 0.0
    a, b = int((box[0] - x0) / s), int((box[1] - y0) / s)
    c, d = int(math.ceil((box[2] - x0) / s)), int(math.ceil((box[3] - y0) / s))
    inside = m[b:d, a:c].sum()
    return float(inside / n), float(inside / max(1, (c - a) * (d - b)))


def seg_agrees(box, seg, seg_conf, agree, min_fill):
    """A segmentation instance (conf >= seg_conf) mostly inside the pose box (share >= agree) and filling enough of it."""
    if seg is None or not len(seg["conf"]):
        return False
    iou = tu.iou_matrix(box[None], seg["boxes"])[0]
    for j in np.flatnonzero((iou > 0.2) & (seg["conf"] >= seg_conf)):
        a, fill = poly_box_overlap(seg["polys"][j], box)
        if a >= agree and fill >= min_fill:
            return True
    return False


def cascade_gate(pose, t_low, t_high, heads=None, seg=None, seg_conf=0.25, seg_agree=0.6, seg_min_fill=0.2, top=0.35):
    """Cascade 1: keep conf >= t_high; keep t_low <= conf < t_high only if a head (centre in the top `top` of the box)
    or a segmentation instance agrees. Returns (dets, n_low_checked, n_low_kept)."""
    out = {}
    n_chk = n_keep = 0
    for k, d in pose.items():
        c = d["conf"]
        keep = c >= t_high
        low = np.flatnonzero((c >= t_low) & (c < t_high))
        for i in low:
            n_chk += 1
            b = d["boxes"][i]
            h = heads.get(k) if heads is not None else None
            s = seg.get(k) if seg is not None else None
            if len(heads_in_top(b, h, top)) or seg_agrees(b, s, seg_conf, seg_agree, seg_min_fill):
                keep[i] = True
                n_keep += 1
        out[k] = take(d, keep)
    return out, n_chk, n_keep


def head_aware_nms(pose_loose, conf, base_iou, heads=None, sep=0.25, top=0.35):
    """Cascade 2: pose run with loose NMS (0.9). Greedy by confidence: a box overlapping a kept one above base_iou is
    kept only if both have a head and the heads are distinct (head detector: different head boxes in their top `top`;
    without one: pose face-keypoint head points more than `sep` x the narrower box width apart)."""
    out = {}
    for k, d in pose_loose.items():
        d = take(d, d["conf"] >= conf)
        n = len(d["conf"])
        if not n:
            out[k] = d
            continue
        order = np.argsort(-d["conf"], kind="stable")
        B = d["boxes"]
        M = tu.iou_matrix(B, B)
        h = heads.get(k) if heads is not None else None
        hid, hpt = {}, {}
        for i in range(n):
            if h is not None:
                idx = heads_in_top(B[i], h, top)
                if len(idx):  # the head nearest the box's top centre
                    hb = h["boxes"][idx]
                    c = np.c_[(hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2]
                    hid[i] = int(idx[np.argmin(np.hypot(c[:, 0] - (B[i, 0] + B[i, 2]) / 2, c[:, 1] - B[i, 1]))])
            else:
                hpt[i] = head_point(d["kps"][i])
        kept = []
        for i in order:
            ok = True
            for j in kept:
                if M[i, j] <= base_iou:
                    continue
                if h is not None:
                    distinct = i in hid and j in hid and hid[i] != hid[j]
                else:
                    a, b = hpt.get(i), hpt.get(j)
                    w = min(B[i, 2] - B[i, 0], B[j, 2] - B[j, 0])
                    distinct = a is not None and b is not None and np.hypot(*(a - b)) > sep * w
                if not distinct:
                    ok = False
                    break
            if ok:
                kept.append(i)
        out[k] = take(d, np.array(sorted(kept), int))
    return out


def expected_box(pos, head_box, n_iter=3):
    """A person box hanging from a head box: height from the height map at the (iterated) foot point; width 0.4 x height."""
    cx = (head_box[0] + head_box[2]) / 2
    hh = head_box[3] - head_box[1]
    H = 7.5 * hh
    for _ in range(n_iter):
        foot = (cx, head_box[1] + H)
        eh, _ = al.expected_height_px(pos.cam, pos.hmap, foot, pos.frame_size[1])
        if not np.isfinite(eh) or eh <= 0:
            break
        H = eh
    return np.array([cx - 0.2 * H, head_box[1], cx + 0.2 * H, head_box[1] + H])


def possible_people(kept, voters, pos_of, kind, conf_min, iou_max=0.3, top=0.35):
    """Cascade 3: voter instances (heads, or seg) with no kept pose box -> 'possible people' (never detections).
    Heads: covered = centre in some kept box's top `top`; placed on the ground with the height map. Seg: covered = IoU
    with a kept box > iou_max. Returns {key: dict(boxes, conf)}."""
    out = {}
    for k, v in voters.items():
        kb = kept[k]["boxes"] if k in kept else np.zeros((0, 4))
        if v is None or not len(v["conf"]):
            out[k] = empty_det(False)
            continue
        sel = np.flatnonzero(v["conf"] >= conf_min)
        boxes, conf = [], []
        for j in sel:
            b = v["boxes"][j]
            if kind == "head":
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                cov = ((cx >= kb[:, 0]) & (cx <= kb[:, 2]) & (cy >= kb[:, 1]) & (cy <= kb[:, 1] + top * (kb[:, 3] - kb[:, 1]))).any()
                if cov:
                    continue
                boxes.append(expected_box(pos_of(k), b))
            else:
                if len(kb) and tu.iou_matrix(b[None], kb)[0].max() > iou_max:
                    continue
                boxes.append(b)
            conf.append(v["conf"][j])
        out[k] = {"boxes": np.array(boxes, float).reshape(-1, 4), "conf": np.array(conf, float)}
    return out


CROP_SIZES = (320, 640, 1280)  # fixed input sizes: on MPS every new input shape keeps its own buffers (memory grows)


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def seg_on_regions(pose, get_img, t_low, t_high, seg_spec, device, pad=1.0, min_side=256, max_imgsz=1280, kind="seg",
                   cache_path=None):
    """Cascade 4 (cost): segmentation only on crops around low-confidence pose boxes (box padded by `pad` x its size each
    side, at least min_side; overlapping crops merged), run at the smallest of CROP_SIZES that holds the crop (capped at
    max_imgsz). Returns ({key: seg dict}, ms per frame, crops per frame); cached to cache_path when given."""
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)
    m = get_model(seg_spec["model"])
    device = seg_spec.get("device") or device
    out, ms, n_crops = {}, [], []
    for n_frame, (k, d) in enumerate(pose.items()):
        if n_frame % 25 == 0:
            _free_gpu()
        img = get_img(k)
        H, W = img.shape[:2]
        c = d["conf"]
        low = np.flatnonzero((c >= t_low) & (c < t_high))
        t0 = time.perf_counter()
        regs = []
        for i in low:
            b = d["boxes"][i]
            w, h = b[2] - b[0], b[3] - b[1]
            px, py = max(pad * w, (min_side - w) / 2), max(pad * h, (min_side - h) / 2)
            regs.append([max(0, b[0] - px), max(0, b[1] - py), min(W, b[2] + px), min(H, b[3] + py)])
        regs = _merge_regions(regs)
        parts = []
        if regs:
            crops = [img[int(y0):int(y1), int(x0):int(x1)] for x0, y0, x1, y1 in regs]
            kw = dict(conf=seg_spec["conf"], iou=seg_spec["iou"], device=device, verbose=False, max_det=300)
            if seg_spec.get("batch1"):  # fixed-size, batch-1 model (the head detector): one crop at a time at its size
                rs = [m(cc, imgsz=seg_spec.get("imgsz") or 640, **kw)[0] for cc in crops]
            else:
                need = max(max(cc.shape[:2]) for cc in crops)
                sz = next((c for c in CROP_SIZES if c >= need and c <= max_imgsz), min(max_imgsz, CROP_SIZES[-1]))
                rs = []
                for cc in crops:  # one crop per call at a fixed size: bounded memory, comparable timing
                    rs.append(m(cc, imgsz=sz, **kw)[0])
            parts = [_unpack(r, kind, (int(x0), int(y0))) for (x0, y0, _, _), r in zip(regs, rs)]
        dd = concat(parts) if parts else None
        out[k] = dd if dd is not None else ({"boxes": np.zeros((0, 4)), "conf": np.zeros(0), "polys": []} if kind == "seg"
                                            else {"boxes": np.zeros((0, 4)), "conf": np.zeros(0)})
        ms.append(1000 * (time.perf_counter() - t0))
        n_crops.append(len(regs))
    res = (out, float(np.mean(ms)) if ms else 0.0, float(np.mean(n_crops)) if n_crops else 0.0)
    _free_gpu()
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(res, fh)
    return res


def _merge_regions(regs):
    regs = [list(r) for r in regs]
    changed = True
    while changed and len(regs) > 1:
        changed = False
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                a, b = regs[i], regs[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    regs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    regs.pop(j)
                    changed = True
                    break
            if changed:
                break
    return regs


# ====================================================================== scoring
def kp_usable(kp):
    """(torso usable, a leg usable) as tracking_utils.part_polys needs them (all corner keypoints >= KP_MIN)."""
    if kp is None:
        return False, False
    ok = kp[:, 2] >= KP_MIN
    torso = bool(ok[[5, 6, 11, 12]].all())
    leg = bool((ok[11] and ok[13]) or (ok[12] and ok[14]))
    return torso, leg


def score(dets, samples, positions, iou_levels=(0.5, 0.3)):
    """Per GT box and per detection, for every sample with GT. Hungarian matching on IoU over all GT and detections of a
    frame; then GT counts for recall when its feet are in the study area, detections count for precision when theirs are.
    Returns (G per GT box, D per detection)."""
    G, D = [], []
    for s in samples:
        if s.gt is None:
            continue
        pos = positions[s.camera]
        gt = s.gt
        gtf = gt.groupby("clip_frame").indices
        for f in s.frames:
            k = (s.name, f)
            if k not in dets:
                continue
            d = dets[k]
            g = gt.iloc[gtf.get(f, [])]
            gb = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
            db = d["boxes"]
            M = tu.iou_matrix(gb, db) if len(gb) and len(db) else np.zeros((len(gb), len(db)))
            gin = pos.inside(feet(gb)) if len(gb) else np.zeros(0, bool)
            din = pos.inside(feet(db)) if len(db) else np.zeros(0, bool)
            gband = pos.band(feet(gb)) if len(gb) else np.zeros(0, str)
            matched = {}
            for lv in iou_levels:
                mg, md = np.full(len(gb), -1), np.full(len(db), -1)
                if len(gb) and len(db):
                    r, c = linear_sum_assignment(-M)
                    for i, j in zip(r, c):
                        if M[i, j] >= lv:
                            mg[i], md[j] = j, i
                matched[lv] = (mg, md)
            mg5, md5 = matched[iou_levels[0]]
            for i in range(len(gb)):
                row = g.iloc[i]
                j = mg5[i]
                extra = int(((M[i] >= 0.5) & (md5 == -1)).sum()) if len(db) else 0  # unmatched detections on this person
                tor, leg = kp_usable(d["kps"][j]) if (j >= 0 and "kps" in d) else (False, False)
                rec = {"sample": s.name, "camera": s.camera, "who": s.who, "frame": f, "gt_id": int(row.gt_id),
                       "keyframe": bool(row.keyframe), "label_src": row.label_src, "occluded": bool(row.occluded), "posture": row.posture,
                       "band": gband[i], "in_area": bool(gin[i]), "h_px": gb[i, 3] - gb[i, 1],
                       "height": hbin(gb[i, 3] - gb[i, 1]),
                       "best_iou": float(M[i].max()) if len(db) else 0.0, "conf": float(d["conf"][j]) if j >= 0 else np.nan,
                       "extra_dets": extra, "torso_kp": tor, "leg_kp": leg}
                for lv in iou_levels:
                    rec[f"hit{lv:g}"] = bool(matched[lv][0][i] >= 0)
                G.append(rec)
            for j in range(len(db)):
                D.append({"sample": s.name, "who": s.who, "frame": f, "in_area": bool(din[j]), "conf": float(d["conf"][j]),
                          **{f"tp{lv:g}": bool(matched[lv][1][j] >= 0) for lv in iou_levels}})
    return pd.DataFrame(G), pd.DataFrame(D)


def hbin(h):
    return "<80 px" if h < 80 else ("80-150 px" if h < 150 else ">=150 px")


def summarize(G, D, name):
    """One row of the stage 1 table."""
    Gi = G[G.in_area]
    r = {"variant": name}
    for smp, g in Gi.groupby("sample"):
        tag = "sit01ae" if smp.startswith("sitters_01ae") else ("a_S1" if smp.startswith("label_S1") else smp.split("_")[0] + smp.split("_")[1][:4])
        r[f"rec_{tag}"] = g["hit0.5"].mean()
        r[f"rec03_{tag}"] = g["hit0.3"].mean()
        r[f"rec_kf_{tag}"] = g[g.keyframe]["hit0.5"].mean() if g.keyframe.any() else np.nan
        ed = g.label_src == "edited / drawn"
        r[f"rec_edited_{tag}"] = g[ed]["hit0.5"].mean() if ed.any() else np.nan
    allw = Gi[Gi.who != "sitters"]
    Da = D[(D.who != "sitters") & D.in_area]
    for smp, dd in Da.groupby("sample"):
        tag = "a_S1" if smp.startswith("label_S1") else smp.split("_")[0] + smp.split("_")[1][:4]
        r[f"prec_{tag}"] = dd["tp0.5"].mean() if len(dd) else np.nan
    hit = Gi[Gi["hit0.5"]]
    r["dup_per100"] = 100 * (hit.extra_dets > 0).mean() if len(hit) else np.nan
    r["torso_kp"] = hit.torso_kp.mean() if len(hit) else np.nan
    r["leg_kp"] = hit.leg_kp.mean() if len(hit) else np.nan
    r["n_gt"] = len(Gi)
    r["n_people_everyone"] = len(allw)
    return r


def breakdown(G, name):
    """Recall at 0.5 by band, posture, occluded, keyframe, per sample (study area only)."""
    Gi = G[G.in_area]
    rows = []
    for col in ("band", "height", "posture", "occluded", "keyframe", "label_src"):
        for (smp, v), g in Gi.groupby(["sample", col]):
            rows.append({"variant": name, "sample": smp, "by": col, "value": str(v), "n": len(g),
                         "recall": g["hit0.5"].mean(), "recall_iou0.3": g["hit0.3"].mean()})
    return pd.DataFrame(rows)


def device_class(n_models, imgsz, model, tiles=False, augment=False):
    """Rough guide (prompt): light = one model at <= 1920; medium = two models or native size; heavy = tiling, the x
    model at native, 3 models, upscaling beyond native, or TTA."""
    big = model is not None and "x" in Path(str(model)).stem.split("-")[0][-1:]
    native = imgsz is None or imgsz >= 2700
    if tiles or augment or n_models >= 3 or (big and native) or (imgsz is not None and imgsz > 2720):
        return "heavy"
    if n_models == 2 or native:
        return "medium"
    return "light"


# ====================================================================== the missed-people sheet
def missed_sheet(G, dets, samples_by_name, out_png, n_max=40, cell=220, cols=8):
    """Up to n_max GT boxes (study area) still missed at IoU 0.5: crop around the GT box, GT green, detections of the
    config red (thin orange where conf < 0.2), with sample, frame, band, best IoU."""
    miss = G[G.in_area & ~G["hit0.5"]].copy()
    if not len(miss):
        return 0
    miss = miss.sample(min(n_max, len(miss)), random_state=0).sort_values(["sample", "frame"])
    tiles_ = []
    for _, r in miss.iterrows():
        s = samples_by_name[r["sample"]]
        img = s.image(r.frame)
        g = s.gt[(s.gt.clip_frame == r.frame) & (s.gt.gt_id == r.gt_id)].iloc[0]
        b = np.array([g.x1, g.y1, g.x2, g.y2])
        h = max(b[3] - b[1], b[2] - b[0])
        x0, y0 = int(max(0, b[0] - 0.6 * h)), int(max(0, b[1] - 0.4 * h))
        x1, y1 = int(min(img.shape[1], b[2] + 0.6 * h)), int(min(img.shape[0], b[3] + 0.4 * h))
        crop = img[y0:y1, x0:x1].copy()
        t = max(1, int(crop.shape[0] / 150))
        d = dets.get((r["sample"], r.frame))
        if d is not None:
            for db, c in zip(d["boxes"], d["conf"]):
                col = (0, 0, 255) if c >= 0.2 else (0, 165, 255)
                cv2.rectangle(crop, (int(db[0] - x0), int(db[1] - y0)), (int(db[2] - x0), int(db[3] - y0)), col, t)
        cv2.rectangle(crop, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), (0, 255, 0), t)
        sc = cell / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        canvas = np.full((cell + 34, cell, 3), 255, np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        lab1 = f"{r['sample'][:12]} f{r.frame}"
        lab2 = f"{r.band} {r.posture[:8]} iou{r.best_iou:.2f}{' occ' if r.occluded else ''}"
        cv2.putText(canvas, lab1, (3, cell + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, lab2, (3, cell + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles_.append(canvas)
    while len(tiles_) % cols:
        tiles_.append(np.full_like(tiles_[0], 255))
    rows = [np.hstack(tiles_[i:i + cols]) for i in range(0, len(tiles_), cols)]
    cv2.imwrite(str(out_png), np.vstack(rows))
    return len(miss)


# ====================================================================== stage 2: colour regions
BAND_ROWS = {"torso": (0.20, 0.50), "upper_legs": (0.50, 0.72), "lower_legs": (0.72, 1.00)}
REGIONS = ("poly", "poly+bands", "mask")
SIG_VARIANTS = ("V0", "V1")


def region_masks(box, kp, poly_mask, region, crop_shape, x0, y0):
    """{part: bool mask over the crop} for one detection and region kind.
    poly        today's keypoint polygons (tracking_utils.part_polys)
    poly+bands  polygons; a part whose keypoints fail falls back to its height band of the box (full width)
    mask        the segmentation mask, split into the same height bands (no mask = nothing)"""
    h, w = crop_shape
    out = {}
    polys = tu.part_polys(kp, box) if kp is not None else {}
    bh = box[3] - box[1]

    def band(p):
        m = np.zeros((h, w), bool)
        a, b = int(round(box[1] + BAND_ROWS[p][0] * bh - y0)), int(round(box[1] + BAND_ROWS[p][1] * bh - y0))
        m[max(0, a):max(0, b), :] = True
        return m

    for p in al.BODY:
        if region in ("poly", "poly+bands") and p in polys:
            m = np.zeros((h, w), np.uint8)
            for poly in polys[p]:
                cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
            out[p] = m.astype(bool)
        elif region == "poly+bands":
            out[p] = band(p)
        elif region == "mask" and poly_mask is not None:
            out[p] = band(p) & poly_mask
    return out


# ---- signature R: cross_clip_links.torso_hist (Rachel, 2ddf051), imported, not edited
R_KP_CONF = 0.3          # cross_clip_links.KP_MIN_CONF: both shoulder keypoints above this
R_MIN_PX = 50            # its "crop.size < 150" rule = fewer than 50 pixels (3 channels) -> no colour
R_COMBOS = (("shoulder", "R"), ("shoulder", "R+ov"), ("mask", "R"))  # R+ov: R with 4.0's overlap rule (fairness check)
_CCL = None


def ccl():
    """cross_clip_links (repo root), imported once; MIRRORED False for cam01 (set on the module object, file untouched)."""
    global _CCL
    if _CCL is None:
        spec = importlib.util.spec_from_file_location("cross_clip_links", ROOT / "cross_clip_links.py")
        _CCL = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CCL)
        _CCL.MIRRORED = False
    return _CCL


def r_hist(img, kp):
    """Signature R on one detection: shoulder line down 1.3 x shoulder width, padded 10% each side; 12x6x6 HSV, L1.
    None when a shoulder keypoint is <= 0.3, the shoulders are < 8 px apart, or the crop is too small."""
    if kp is None or kp[5, 2] <= R_KP_CONF or kp[6, 2] <= R_KP_CONF:
        return None
    from types import SimpleNamespace
    row = SimpleNamespace(kp5_x=kp[5, 0], kp5_y=kp[5, 1], kp6_x=kp[6, 0], kp6_y=kp[6, 1])
    h, _ = ccl().torso_hist(img, row, img.shape[1])
    return None if h is None else h.reshape(-1).astype(np.float32)


def r_mask_hist(hsv_crop, mask):
    """R's 12x6x6 histogram on the seg mask's torso band (BAND_ROWS torso) instead of the shoulder crop."""
    if mask is None or mask.sum() < R_MIN_PX:
        return None
    h = cv2.calcHist([hsv_crop], [0, 1, 2], mask.astype(np.uint8), [12, 6, 6], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h, 1, 0, cv2.NORM_L1)
    return h.reshape(-1).astype(np.float32)


def measure_regions(img, dets_frame, seg_frame, regions=REGIONS, variants=SIG_VARIANTS, seg_iou=0.5, with_r=True):
    """Per detection of a frame: for each region x variant x part, the histogram (or None) and the pixel count.
    With with_r, also signature R: (shoulder, R, torso) from the shoulder crop and (mask, R, torso) from the seg mask's
    torso band. Only numbers come out. Returns list of ({(region, variant, part): hist}, {(region, part): n_px})."""
    H, W = img.shape[:2]
    out = []
    B = dets_frame["boxes"]
    seg_idx = np.full(len(B), -1)
    if seg_frame is not None and len(seg_frame["conf"]) and len(B):
        M = tu.iou_matrix(B, seg_frame["boxes"])
        r, c = linear_sum_assignment(-M)
        for i, j in zip(r, c):
            if M[i, j] >= seg_iou:
                seg_idx[i] = j
    for i, box in enumerate(B):
        kp = dets_frame["kps"][i] if "kps" in dets_frame else None
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(W, box[2] + 1)), int(min(H, box[3] + 1))
        hist, npx = {}, {}
        if x1 <= x0 or y1 <= y0:
            out.append((hist, npx))
            continue
        crop = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pm = None
        if seg_idx[i] >= 0:
            pm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(pm, [np.round(seg_frame["polys"][seg_idx[i]] - [x0, y0]).astype(np.int32)], 1)
            pm = pm.astype(bool)
        if with_r:
            rh = r_hist(img, kp)
            if rh is not None:
                hist[("shoulder", "R", "torso")] = rh
                npx[("shoulder", "torso")] = R_MIN_PX
            if pm is not None:
                bh = box[3] - box[1]
                a, b = int(round(box[1] + BAND_ROWS["torso"][0] * bh - y0)), int(round(box[1] + BAND_ROWS["torso"][1] * bh - y0))
                tm = np.zeros_like(pm)
                tm[max(0, a):max(0, b), :] = True
                tm &= pm
                mh = r_mask_hist(hsv, tm)
                npx[("mask", "torso_R")] = int(tm.sum())
                if mh is not None:
                    hist[("mask", "R", "torso")] = mh
        for reg in regions:
            for p, m in region_masks(box, kp, pm, reg, (y1 - y0, x1 - x0), x0, y0).items():
                px = hsv[m]
                npx[(reg, p)] = len(px)
                if not len(px):
                    continue
                for v in variants:
                    hh = al.body_hist(px[:, 0], px[:, 1], px[:, 2], v)
                    if hh is not None:
                        hist[(reg, v, p)] = hh
        out.append((hist, npx))
    return out


def pairs_auc_table(M, hists, npx, overlap, stitch_tau, same_dt, diff_dt, diff_m, n_boot):
    """M: one row per matched GT box (gt_id, t, gx, gy, foot_y, band, posture); hists / npx aligned with M.
    Single-frame signatures (no tracks on the review frames). Returns (summary rows, by-band rows, pairs)."""
    M = M.reset_index(drop=True).copy()
    M["win"] = [frozenset([i]) for i in range(len(M))]
    P = al.build_pairs(M, same_dt, diff_dt, diff_m)
    people = sorted(set(M.gt_id))
    ok_ov = np.asarray(overlap) < tu.OVERLAP_IOU
    rows, by_rows, dists = [], [], {}
    for reg, v in R_COMBOS:  # R: one torso histogram, Bhattacharyya distance; no pixel / overlap rule unless R+ov
        key = (reg, "R", "torso")
        A = np.full((len(M), 432), np.nan, np.float32)
        for i, h in enumerate(hists):
            if key in h and (v != "R+ov" or ok_ov[i]):
                A[i] = h[key]
        ok = ~np.isnan(A[:, 0])
        d = al.pair_dist({"torso": A}, {"torso": A}, P.i.to_numpy(), P.j.to_numpy())
        dists[(reg, v)] = d
        rows.append({"region": reg, "signature": v, "coverage": ok.mean(), "_d": d})
    for reg in REGIONS:
        for v in SIG_VARIANTS:
            S = {}
            any_ok = np.zeros(len(M), bool)
            for p in al.BODY:
                A = np.full((len(M), al.body_len(v)), np.nan, np.float32)
                for i, (h, n) in enumerate(zip(hists, npx)):
                    if (reg, v, p) in h and n.get((reg, p), 0) >= tu.PART_MIN_PX and ok_ov[i]:
                        A[i] = h[(reg, v, p)]
                S[p] = A
                any_ok |= ~np.isnan(A[:, 0])
            d = al.pair_dist(S, S, P.i.to_numpy(), P.j.to_numpy())
            dists[(reg, v)] = d
            rows.append({"region": reg, "signature": v, "coverage": any_ok.mean(), "_d": d})
    # today's operating point: V0 / poly at STITCH_TAU -> its same-pair recall; other configs at that same recall
    s = P.same.to_numpy()
    d0 = dists[("poly", "V0")]
    rec_today = np.mean(d0[s & np.isfinite(d0)] <= stitch_tau) if (s & np.isfinite(d0)).any() else np.nan
    out = []
    for r in rows:
        d = r.pop("_d")
        fs, fd = s & np.isfinite(d), ~s & np.isfinite(d)
        lim = np.nanquantile(d[fs], rec_today) if fs.any() and np.isfinite(rec_today) else np.nan
        lo, hi = al.boot_auc(P[np.isfinite(d)].reset_index(drop=True), d[np.isfinite(d)], people, n_boot)
        r.update({"auc": al.auc(d[fs], d[fd]), "auc_lo": lo, "auc_hi": hi, "n_same": int(fs.sum()), "n_diff": int(fd.sum()),
                  "pairs_scored": np.isfinite(d).mean(), "limit_at_today_recall": lim,
                  "false_join_rate": np.mean(d[fd] <= lim) if fd.any() and np.isfinite(lim) else np.nan,
                  "same_recall_at_0.35": np.mean(d[fs] <= 0.35) if fs.any() else np.nan,
                  "false_join_at_0.35": np.mean(d[fd] <= 0.35) if fd.any() else np.nan})
        out.append(r)
        for bnd in ("near", "middle", "far"):
            bm = (M.band.to_numpy()[P.i] == bnd) & (M.band.to_numpy()[P.j] == bnd)
            by_rows.append({"region": r["region"], "signature": r["signature"], "band": bnd,
                            "auc": al.auc(d[fs & bm], d[fd & bm]), "n_same": int((fs & bm).sum()), "n_diff": int((fd & bm).sum())})
        for post in sorted(set(M.posture)):
            pm = (M.posture.to_numpy()[P.i] == post) & (M.posture.to_numpy()[P.j] == post)
            by_rows.append({"region": r["region"], "signature": r["signature"], "posture": post,
                            "auc": al.auc(d[fs & pm], d[fd & pm]), "n_same": int((fs & pm).sum()), "n_diff": int((fd & pm).sum())})
    return pd.DataFrame(out), pd.DataFrame(by_rows), P, rec_today, dists


# ====================================================================== stage 2b: linking across recording gaps
LR_SETTINGS = {"window_s": 2.0, "min_rows": 3, "max_unc_m": 1.0, "max_dist_m": 1.0, "likely": 0.35, "no_colour": 0.6,
               "slow_ms": 0.3}  # cross_clip_links.py SETTINGS (2ddf051)


def load_track_frames(cfg, clip_id):
    """4.0's <clip>_tracks.csv + its hue file (track_table needs it) + 5.0's positions (position_x/y, uncertainty_m,
    speed: what cross_clip_links reads) on (track_id, frame)."""
    d = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv")
    hp = cfg["detections_dir"] / f"{clip_id}_hue.csv.gz"
    if hp.exists():
        d = d.merge(pd.read_csv(hp), on=["frame", "det"], how="left")
    fp = cfg["features_dir"] / f"{clip_id}_features_frames.csv"
    if fp.exists():
        f = pd.read_csv(fp, usecols=["track_id", "clip_frame", "position_x", "position_y", "uncertainty_m", "speed"])
        d = d.merge(f.rename(columns={"clip_frame": "frame"}), on=["track_id", "frame"], how="left")
    else:
        d["position_x"], d["position_y"], d["uncertainty_m"], d["speed"] = d["ground_x"], d["ground_y"], 0.5, np.nan
    return d


def _snap(frames_avail, f, snap):
    i = np.searchsorted(frames_avail, f)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(frames_avail) and abs(frames_avail[j] - f) <= snap and (best is None or abs(frames_avail[j] - f) < abs(best - f)):
            best = frames_avail[j]
    return best


def label_frame_signatures(d, sample, seg_frames, sig_keys, snap=3, iou_min=0.5):
    """Per labelled frame: 4.0's detections at the nearest processed frame, their GT person (Hungarian IoU >= iou_min)
    and their signatures. Returns DataFrame (lf, t, track_id, gt_id) and {(lf, track_id): {sig_key: {part: hist}}}."""
    tf_all = np.sort(d["frame"].unique())
    rows, sigs = [], {}
    kpc = [f"kp{k}_{c}" for k in range(17) for c in "xyc"]
    for lf in sample.frames:
        tf = _snap(tf_all, lf, snap)
        if tf is None:
            continue
        x = d[d["frame"] == tf].reset_index(drop=True)
        if not len(x):
            continue
        B = x[["x1", "y1", "x2", "y2"]].to_numpy(float)
        dets = {"boxes": B, "conf": x["conf"].to_numpy(float), "kps": x[kpc].to_numpy(float).reshape(-1, 17, 3)}
        g = sample.gt[sample.gt.clip_frame == lf]
        gid = np.full(len(x), -1)
        if len(g):
            for i, j in al.match_boxes(g[["x1", "y1", "x2", "y2"]].to_numpy(float), B, iou_min):
                gid[j] = int(g.gt_id.iloc[i])
        img = sample.image(lf)
        meas = measure_regions(img, dets, seg_frames.get((sample.name, lf)))
        ov = tu.iou_matrix(B, B)
        np.fill_diagonal(ov, 0)
        ovmax = ov.max(1) if len(B) > 1 else np.zeros(len(B))
        for j in range(len(x)):
            tid = int(x["track_id"].iloc[j])
            if tid < 0:
                continue
            rows.append({"lf": lf, "t": lf / sample.clip_fps, "track_id": tid, "gt_id": int(gid[j])})
            h, n = meas[j]
            sigs[(lf, tid)] = {k: sig_of(h, n, ovmax[j], k) for k in sig_keys}
    return pd.DataFrame(rows), sigs


def sig_of(h, n, ov, key):
    """One detection's signature for key (region, variant) as {part: hist}: V0 / V1 with 4.0's pixel + overlap rules,
    R as cross_clip_links (torso only, no overlap rule), R+ov with the overlap rule."""
    reg, v = key
    if v in ("R", "R+ov"):
        hh = h.get((reg, "R", "torso"))
        return {} if hh is None or (v == "R+ov" and ov >= tu.OVERLAP_IOU) else {"torso": hh}
    out = {}
    for p in al.BODY:
        if (reg, v, p) in h and n.get((reg, p), 0) >= tu.PART_MIN_PX and ov < tu.OVERLAP_IOU:
            out[p] = h[(reg, v, p)]
    return out


def mean_sig(sig_list):
    out = {}
    for p in {p for s in sig_list for p in s}:
        hs = [s[p] for s in sig_list if p in s]
        m = np.mean(hs, 0)
        out[p] = m / m.sum() if m.sum() else m
    return out


def sig_dist(a, b):
    """Mean Bhattacharyya distance over the parts both have (4.0 / link_chapters); NaN when none."""
    common = [p for p in a if p in b]
    return float(np.mean([tu.bhatt(a[p], b[p]) for p in common])) if common else np.nan


def link_l7(tracks_a, tracks_b, t_last_a, fps, gap_s, sig_key, tau, slack_m, max_speed, dist_per_m, edge_s, held_iou):
    """tracking_utils.link_chapters, copied, with one change: the recording gap gap_s is added to the time between A's
    end and B's start (link_chapters assumes chapters touch). gap_s = 0 reproduces it exactly (checked in the notebook).
    Colour from sig1[sig_key] / sig0[sig_key] (any signature) at limit tau."""
    cand = []
    for i, a in enumerate(tracks_a):
        if a["t1"] < t_last_a - edge_s:
            continue
        for k, b in enumerate(tracks_b):
            if b["t0"] > edge_s:
                continue
            gap = (t_last_a - a["t1"]) + b["t0"] + 1.0 / fps + gap_s
            if a.get("pT1") is not None and b.get("pT0") is not None:
                d = float(np.linalg.norm(b["pT0"] - a["pT1"]))
                gap_t = (t_last_a - a["tT1"]) + b["tT0"] + 1.0 / fps + gap_s
                if d > max_speed * gap_t + slack_m:
                    continue
                by = "reach"
            else:
                if tu.iou_matrix(np.asarray(a["box1"], float)[None], np.asarray(b["box0"], float)[None])[0, 0] < held_iou:
                    continue
                d, by = np.nan, "overlap"
            hue = sig_dist(a["sig1"][sig_key], b["sig0"][sig_key])
            if not np.isfinite(hue) or hue > tau:
                continue
            cost = hue + (dist_per_m * d if np.isfinite(d) else 0.0)
            cand.append((i, k, cost, by, d, hue))
    out = []
    if cand:
        ia = {v: n for n, v in enumerate(sorted({c[0] for c in cand}))}
        ib = {v: n for n, v in enumerate(sorted({c[1] for c in cand}))}
        M = np.full((len(ia), len(ib)), 1e6)
        info = {}
        for c in cand:
            if c[2] < M[ia[c[0]], ib[c[1]]]:
                M[ia[c[0]], ib[c[1]]] = c[2]
                info[(ia[c[0]], ib[c[1]])] = c
        for x, y in zip(*linear_sum_assignment(M)):
            if M[x, y] < 1e6:
                c = info[(x, y)]
                out.append((c[0], c[1], c[3], c[4], c[5]))
    return out  # (index in A, index in B, by, dist, colour)


def lr_side(sub, side, S=LR_SETTINGS):
    """cross_clip_links.clip_features (position part): per track in the clip's last / first window_s, median position
    over rows with uncertainty <= max_unc_m, >= min_rows rows, share of slow rows."""
    t = sub["t_s"]
    x = sub[(sub["track_id"] >= 0) & ((t >= t.max() - S["window_s"]) if side == "end" else (t <= t.min() + S["window_s"]))]
    x = x[x["position_x"].notna() & (x["uncertainty_m"] <= S["max_unc_m"])]
    g = x.groupby("track_id").agg(px=("position_x", "median"), py=("position_y", "median"),
                                  slow=("speed", lambda v: (v.fillna(0) < S["slow_ms"]).mean()), n=("frame", "size"))
    return g[g["n"] >= S["min_rows"]]


def link_lr(A, B, colA, colB, limit, S=LR_SETTINGS):
    """cross_clip_links.match + label, copied: Hungarian on dist_m + 2 x colour (no_colour when missing) within
    max_dist_m; a pair is linked only if 'likely' (colour <= limit). A / B: lr_side tables; colA / colB: {track_id: sig}."""
    if not len(A) or not len(B):
        return []
    D = np.hypot(A["px"].values[:, None] - B["px"].values[None], A["py"].values[:, None] - B["py"].values[None])
    C = np.full(D.shape, np.nan)
    for i, ta in enumerate(A.index):
        for j, tb in enumerate(B.index):
            if D[i, j] <= S["max_dist_m"] and ta in colA and tb in colB:
                C[i, j] = sig_dist(colA[ta], colB[tb])
    cost = np.where(D <= S["max_dist_m"], D + 2 * np.nan_to_num(C, nan=S["no_colour"]), 99)
    out = []
    for i, j in zip(*linear_sum_assignment(cost)):
        if cost[i, j] < 99 and np.isfinite(C[i, j]) and C[i, j] <= limit:
            out.append((A.index[i], B.index[j], "likely", float(D[i, j]), float(C[i, j])))
    return out


def simulate_clips(d, t_lo, t_hi, clip_s, gap_s, offset, min_last_s=4.0):
    """Cut [t_lo, t_hi] into clips of clip_s with gaps of gap_s, starting at t_lo + offset; everything inside a gap is
    dropped. Returns [(clip start s, rows of the clip with t_s relative to its start)]."""
    out, s = [], t_lo + offset
    while s + min_last_s <= t_hi:
        e = min(s + clip_s, t_hi)
        sub = d[(d["t_s"] >= s) & (d["t_s"] < e)].copy()
        sub["t_s"] -= s
        out.append((s, sub))
        s = e + gap_s
    return out


def piece_ends(sub, s0, ident, fsigs, sig_keys, edge_s=2.0, widen_s=3.0):
    """track_table rows of one simulated clip (4.0's own end points), each with its GT person (majority over labelled
    frames inside the piece) and start / end signatures per sig_key from the labelled frames nearest each end."""
    tt = tu.track_table(sub)
    rows = tt.to_dict("records") if isinstance(tt, pd.DataFrame) else list(tt)
    idt = ident.assign(tr=ident["t"] - s0)
    for r in rows:
        tid = r["track_id"]
        mine = idt[(idt["track_id"] == tid) & (idt["tr"] >= r["t0"] - 0.6) & (idt["tr"] <= r["t1"] + 0.6)]
        lab = mine[mine["gt_id"] >= 0]["gt_id"]
        r["gt"] = int(lab.mode().iloc[0]) if len(lab) and (lab == lab.mode().iloc[0]).mean() >= 0.5 else -1
        r["n_lab"] = len(mine)
        r["sig0"], r["sig1"] = {}, {}
        for end, lo, hi in (("sig0", r["t0"], r["t0"] + edge_s), ("sig1", r["t1"] - edge_s, r["t1"])):
            w = mine[(mine["tr"] >= lo - 0.6) & (mine["tr"] <= hi + 0.6)]
            if not len(w):
                lo2, hi2 = (r["t0"], r["t0"] + widen_s) if end == "sig0" else (r["t1"] - widen_s, r["t1"])
                w = mine[(mine["tr"] >= lo2 - 0.6) & (mine["tr"] <= hi2 + 0.6)]
            for k in sig_keys:
                r[end][k] = mean_sig([fsigs[(lf, tid)][k] for lf in w["lf"] if (lf, tid) in fsigs and fsigs[(lf, tid)][k]])
    return rows


def person_motion(sub_a, sub_b, gid_rows_a, gid_rows_b, window_s, slow_ms):
    """Speed (median over the window rows) and displacement of one GT person across a boundary."""
    a = sub_a[sub_a["track_id"].isin(gid_rows_a) & (sub_a["t_s"] >= sub_a["t_s"].max() - window_s)]
    b = sub_b[sub_b["track_id"].isin(gid_rows_b) & (sub_b["t_s"] <= sub_b["t_s"].min() + window_s)]
    va, vb = a["speed"].median(), b["speed"].median()
    pa = a[["position_x", "position_y"]].median().to_numpy(float)
    pb = b[["position_x", "position_y"]].median().to_numpy(float)
    disp = float(np.hypot(*(pb - pa))) if np.isfinite(pa).all() and np.isfinite(pb).all() else np.nan
    v = [x for x in (va, vb) if np.isfinite(x)]
    still = None if not v else bool(max(v) < slow_ms)  # no speed on either side = unknown (not counted as still)
    return still, disp


def run_linkers(clips, ident, fsigs, sig_keys, limits, s40, fps, gap_s, edge_s=2.0):
    """Every linker x signature on one simulated cut. limits: {(linker, sig_key): colour limit}; a linker name is
    "L7" or "LR", optionally followed by a tag (e.g. "L7 @LR limits": same method, other limits). Returns (per-boundary
    person rows, per-link rows, IDs counted per linker x signature, GT people, pieces, ms per boundary)."""
    P = [piece_ends(sub, s0, ident, fsigs, sig_keys, edge_s) for s0, sub in clips]
    persons, links, ms = [], [], {}
    linkers = sorted({lk for lk, _ in limits})
    parent = {(lk, k): {} for lk in linkers for k in sig_keys}
    for ci in range(len(clips) - 1):
        (sa, A_df), (sb, B_df) = clips[ci], clips[ci + 1]
        if not len(A_df) or not len(B_df):
            continue
        A, B = P[ci], P[ci + 1]
        t_last_a = float(A_df["t_s"].max())
        # GT persons linkable at this boundary: a labelled piece ending in A's last edge_s and one starting in B's first
        ga = {}
        for r in A:
            if r["gt"] >= 0 and r["t1"] >= t_last_a - edge_s:
                ga.setdefault(r["gt"], []).append(r["track_id"])
        gb = {}
        for r in B:
            if r["gt"] >= 0 and r["t0"] <= edge_s:
                gb.setdefault(r["gt"], []).append(r["track_id"])
        mot = {}
        LA, LB = lr_side(A_df, "end"), lr_side(B_df, "start")
        ida = {r["track_id"]: r for r in A}
        idb = {r["track_id"]: r for r in B}
        for g in set(ga) & set(gb):
            mot[g] = person_motion(A_df, B_df, ga[g], gb[g], LR_SETTINGS["window_s"], LR_SETTINGS["slow_ms"])
            # why a linker can't link this person (before colour): LR needs a position on both sides within 1 m;
            # L7 needs trusted ground points within reach (or overlapping boxes when either has none)
            pa = [t for t in ga[g] if t in LA.index]
            pb = [t for t in gb[g] if t in LB.index]
            dmin = min((float(np.hypot(LA.loc[a, "px"] - LB.loc[b, "px"], LA.loc[a, "py"] - LB.loc[b, "py"]))
                        for a in pa for b in pb), default=np.nan)
            l7ok = False
            for a in ga[g]:
                for b in gb[g]:
                    ra, rb = ida[a], idb[b]
                    if ra.get("pT1") is not None and rb.get("pT0") is not None:
                        gt_ = (t_last_a - ra["tT1"]) + rb["tT0"] + 1.0 / fps + gap_s
                        l7ok |= float(np.linalg.norm(rb["pT0"] - ra["pT1"])) <= s40.STITCH_MAX_SPEED_MS * gt_ + s40.STITCH_SLACK_M
                    else:
                        l7ok |= tu.iou_matrix(np.asarray(ra["box1"], float)[None], np.asarray(rb["box0"], float)[None])[0, 0] >= s40.HELD_IOU_MIN
            persons.append({"boundary": ci, "gt": g, "still": mot[g][0], "disp_m": mot[g][1],
                            "lr_pos_a": bool(pa), "lr_pos_b": bool(pb), "lr_dist_m": dmin, "l7_geom_ok": bool(l7ok)})
        for k in sig_keys:
            for lk in linkers:
                t0 = time.perf_counter()
                if lk.startswith("L7"):
                    res = [(A[i]["track_id"], B[j]["track_id"], by, dd, cc) for i, j, by, dd, cc in
                           link_l7(A, B, t_last_a, fps, gap_s, k, limits[(lk, k)], s40.STITCH_SLACK_M, s40.STITCH_MAX_SPEED_MS,
                                   s40.STITCH_DIST_PER_M, edge_s, s40.HELD_IOU_MIN)]
                else:
                    res = link_lr(LA, LB, {t: ida[t]["sig1"][k] for t in LA.index if t in ida and ida[t]["sig1"][k]},
                                  {t: idb[t]["sig0"][k] for t in LB.index if t in idb and idb[t]["sig0"][k]}, limits[(lk, k)])
                ms.setdefault((lk, k), []).append(1000 * (time.perf_counter() - t0))
                for ta, tb, by, dd, cc in res:
                    g1, g2 = ida[ta]["gt"] if ta in ida else -1, idb[tb]["gt"] if tb in idb else -1
                    verdict = "unverifiable" if g1 < 0 or g2 < 0 else ("right" if g1 == g2 else "wrong")
                    still = mot[g1][0] if g1 in mot else (ida[ta].get("end_motion") != "moving" if ta in ida else None)
                    links.append({"boundary": ci, "linker": lk, "sig": "/".join(k), "verdict": verdict, "gt": g1,
                                  "still": still, "dist_m": dd, "colour": cc, "by": by})
                    parent[(lk, k)][(ci + 1, tb)] = (ci, ta)
    # people counted: chain the links; each chain of labelled pieces counts once
    counted = {}
    lab = [(ci, r["track_id"]) for ci, rows in enumerate(P) for r in rows if r["gt"] >= 0]
    for key, par in parent.items():
        def root(x):
            while x in par:
                x = par[x]
            return x
        counted["/".join(key[1]) + "|" + key[0]] = len({root(x) for x in lab})
    gt_people = len({r["gt"] for rows in P for r in rows if r["gt"] >= 0})
    return (pd.DataFrame(persons), pd.DataFrame(links), counted, gt_people, len(lab),
            {f"{lk}|{'/'.join(k)}": float(np.mean(v)) for (lk, k), v in ms.items()})


def score_links(persons, links, linker, sig):
    """Right / wrong / missed per boundary person, split still / moving."""
    Lk = links[(links["linker"] == linker) & (links["sig"] == sig)] if len(links) else links
    out = {}
    right = set(zip(Lk.loc[Lk["verdict"] == "right", "boundary"], Lk.loc[Lk["verdict"] == "right", "gt"])) if len(Lk) else set()
    for grp, sel in (("all", None), ("still", True), ("moving", False)):
        pp = persons if sel is None else persons[persons["still"].map(lambda x: x is sel or x == sel if x is not None and x == x else False)]
        n = len(pp)
        r = sum((b, g) in right for b, g in zip(pp["boundary"], pp["gt"])) if n else 0
        wl = Lk[Lk["verdict"] == "wrong"] if len(Lk) else Lk
        if sel is not None and len(wl):
            wl = wl[wl["still"].map(lambda x: x is not None and x == x and bool(x) == sel)]
        out.update({f"linkable_{grp}": n, f"right_{grp}": r, f"missed_{grp}": n - r, f"wrong_{grp}": len(wl),
                    f"recall_{grp}": r / n if n else np.nan})
    out["unverifiable"] = int((Lk["verdict"] == "unverifiable").sum()) if len(Lk) else 0
    mv = persons[persons["still"].map(lambda x: x is not None and x == x and not bool(x))] if len(persons) else persons
    out["moving_within_1m"] = float((mv["disp_m"] <= 1.0).mean()) if len(mv) else np.nan
    return out


class BatteryLow(SystemExit):
    pass


def battery_check(limit=10, log=print):
    """The unattended-run battery guard inside long loops: on battery at <= limit %, stop (finished units are cached)."""
    import subprocess
    try:
        b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
        import re as _re
        pct = int(_re.search(r"(\d+)%", b).group(1))
    except Exception:
        log("battery guard: could not read the battery; carrying on")
        return
    if "discharging" in b and pct <= limit:
        raise BatteryLow(f"battery {pct}% (discharging): stopped; finished units are cached, rerun to resume")


def calibrate_limits(dists, P, ref_key, ref_limit, keys):
    """Colour limits per signature at the same-person recall of ref_key at ref_limit (stage 2 pairs)."""
    s = P.same.to_numpy()
    d0 = dists[ref_key]
    rec = np.mean(d0[s & np.isfinite(d0)] <= ref_limit)
    out = {}
    for k in keys:
        d = dists[k]
        fs = s & np.isfinite(d)
        out[k] = float(np.nanquantile(d[fs], rec)) if fs.any() else np.nan
    return out, float(rec)


# ====================================================================== stage 3: 4.0's own pipeline with a variant swapped in
def load_40():
    """4.0_process_footage.py as a module (its main() only runs as a script)."""
    p = ROOT / "Detection" / "processing" / "4.0_process_footage.py"
    spec = importlib.util.spec_from_file_location("process_footage_40", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grey5_hue_features(img_bgr, boxes, kps, fallback_bands=False):
    """tracking_utils.hue_features with V1's 5 grey bands (and optionally the box-band fallback): same row layout,
    HUE_BINS + 5 bins per part. Used only inside patched_40()."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    nb = tu.HUE_BINS + 5
    rows = []
    for box, kp in zip(boxes, kps):
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(W, box[2] + 1)), int(min(H, box[3] + 1))
        row = {}
        masks = region_masks(box, kp, None, "poly+bands" if fallback_bands else "poly", (y1 - y0, x1 - x0), x0, y0) \
            if x1 > x0 and y1 > y0 else {}
        for part in tu.PARTS:
            row[f"{part}_kpok"] = part in masks
            row[f"{part}_n"] = 0
            hist = np.full(nb, np.nan)
            if part in masks:
                px = hsv[y0:y1, x0:x1][masks[part]]
                row[f"{part}_n"] = len(px)
                if len(px):
                    hh = al.body_hist(px[:, 0], px[:, 1], px[:, 2], "V1")
                    if hh is not None:
                        hist = hh
            for b in range(nb):
                row[f"{part}_h{b}"] = hist[b]
        rows.append(row)
    return rows


@contextlib.contextmanager
def patched_40(mod, detect_fn=None, hue_fn=None, n_bins=None):
    """Temporarily swap the detector and / or the colour measure that 4.0 calls (tracking_utils.detect /
    hue_features / HUE_COLS), and make mark_tracked a no-op so the manifest is never touched. Restored on exit."""
    saved = (tu.detect, tu.hue_features, tu.HUE_COLS, mod.mark_tracked)
    try:
        if detect_fn is not None:
            tu.detect = detect_fn
        if hue_fn is not None:
            tu.hue_features = hue_fn
        if n_bins is not None:
            tu.HUE_COLS = {p: [f"{p}_h{b}" for b in range(n_bins)] for p in tu.PARTS}
        mod.mark_tracked = lambda *a, **k: None
        yield mod
    finally:
        tu.detect, tu.hue_features, tu.HUE_COLS, mod.mark_tracked = saved


def run_40_window(mod, cfg, row, t0_s, t1_s, out_dir, model, device, model_name, conf, imgsz):
    """4.0's process_clip on one window of one clip, writing only into out_dir (detections + checks), never the
    manifest. Detection on, REUSE off, archive off."""
    out_dir = Path(out_dir)
    (out_dir / "checks").mkdir(parents=True, exist_ok=True)
    c = dict(cfg)
    c["detections_dir"] = out_dir
    c["checks_dir"] = out_dir / "checks"
    r = dict(row)
    r["usable_start_s"], r["usable_end_s"] = str(t0_s), str(t1_s)
    saved = {k: getattr(mod, k) for k in ("REUSE_DETECTIONS", "ARCHIVE_PREVIOUS", "MODEL", "CONF", "IMGSZ")}
    try:
        mod.REUSE_DETECTIONS, mod.ARCHIVE_PREVIOUS = False, False
        mod.MODEL, mod.CONF, mod.IMGSZ = model_name, conf, imgsz
        calib = load_calibration(cfg["camera"], cfg["site"])
        sa = json.load(open(cfg["calib_dir"] / "study_area_px.json"))
        obstructions = tu.load_obstructions(cfg["calib_dir"])
        t = time.perf_counter()
        mod.process_clip(c, r, calib, sa, obstructions, model, device)
        return time.perf_counter() - t
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def score_tracks(tr, sample, pos, iou_min=0.5, crowd_n=3, crowd_m=2.0, sit_groups=None):
    """Per real GT person, on the labelled frames (study area only): pieces, merges, coverage, ID switches, ID recall,
    longest single-track stretch while sitting (seconds) vs GT sitting seconds. tr: a tracks.csv (4.0 layout).
    sit_groups: optional callable(gt rows of a person) -> 'chess tables' / 'elsewhere'."""
    gt = sample.gt
    gt = gt[pos.inside(feet(gt[["x1", "y1", "x2", "y2"]].to_numpy(float)))].reset_index(drop=True)
    by = tr[tr.track_id >= 0].groupby("frame").indices
    proc = np.array(sorted(by))
    snap = int(sample.man.get("max_snap_frames", 2))
    M = []
    for f, g in gt.groupby("clip_frame"):
        near = proc[np.abs(proc - f) <= snap] if len(proc) else []
        if not len(near):
            for _, r in g.iterrows():
                M.append({"gt_id": r.gt_id, "frame": f, "track": -1, "posture": r.posture})
            continue
        ff = near[np.argmin(np.abs(near - f))]
        d = tr.iloc[by[ff]]
        pairs = dict(al.match_boxes(g[["x1", "y1", "x2", "y2"]].to_numpy(float), d[["x1", "y1", "x2", "y2"]].to_numpy(float), iou_min))
        for i, (_, r) in enumerate(g.iterrows()):
            M.append({"gt_id": r.gt_id, "frame": f, "track": int(d.track_id.iloc[pairs[i]]) if i in pairs else -1,
                      "posture": r.posture})
    M = pd.DataFrame(M)
    gp = pos.ground(feet(gt[["x1", "y1", "x2", "y2"]].to_numpy(float)))
    gt = gt.assign(gx=gp[:, 0], gy=gp[:, 1])
    # crowded frames: >= crowd_n GT people within crowd_m of each other (on the ground)
    crowded = set()
    for (f), g in gt.groupby("clip_frame"):
        P = g[["gx", "gy"]].to_numpy(float)
        if len(P) >= crowd_n:
            D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            if ((D <= crowd_m).sum(1) >= crowd_n).any():
                crowded.add(f)
    dt = 1.0 / float(sample.man.get("fps_labelled", 1))
    owners = M[M.track >= 0].groupby("track").gt_id.nunique()
    merged_tracks = set(owners[owners > 1].index)
    rows = []
    for pid, g in M.groupby("gt_id"):
        g = g.sort_values("frame")
        tr_ids = g.track.to_numpy()
        hit = tr_ids >= 0
        seq = tr_ids[hit]
        sw = int((seq[1:] != seq[:-1]).sum()) if len(seq) > 1 else 0
        main = pd.Series(seq).value_counts()
        sit = g.posture.to_numpy() == "sitting"
        run = best = 0
        prev = None
        for t_, s_ in zip(tr_ids, sit):
            if s_ and t_ >= 0 and t_ == prev:
                run += 1
            elif s_ and t_ >= 0:
                run = 1
            else:
                run = 0
            prev = t_ if s_ else None
            best = max(best, run)
        rows.append({"gt_id": pid, "frames": len(g), "pieces": len(set(seq)), "covered": hit.mean(), "id_switches": sw,
                     "id_recall": (main.iloc[0] / len(g)) if len(main) else 0.0,
                     "in_merged_track": bool(set(seq) & merged_tracks), "sitting_s_gt": sit.sum() * dt,
                     "sitting_s_one_track": best * dt, "crowded_share": np.mean([f in crowded for f in g.frame]),
                     "group": (sit_groups(gt[gt.gt_id == pid]) if sit_groups is not None and sit.any()
                               else ("sitter" if sit.any() else "walker / other"))})
    return pd.DataFrame(rows), M, crowded


# ====================================================================== recipes: one detector configuration, end to end
def apply_recipe(rc, pose, seg=None, heads=None, pos_of=None):
    """rc (a stage 1 configuration):
    {"kind": "plain", "conf"}                                       pose run, confidence filter
    {"kind": "gate", "t_low", "t_high", "voters": [seg / head]}      cascade 1 (seg, heads: dicts by frame key)
    {"kind": "head_nms", "conf", "base_iou", "heads": "kp" / "head"} cascade 2 on a loose-NMS pose run
    Returns {key: dets}."""
    k = rc["kind"]
    if k == "plain":
        return filter_conf(pose, rc["conf"])
    if k == "gate":
        v = rc.get("voters", [])
        return cascade_gate(pose, rc["t_low"], rc["t_high"], heads=heads if any(x.startswith("head") for x in v) else None,
                            seg=seg if any(x.startswith("seg") for x in v) else None, seg_conf=rc.get("seg_conf", 0.25),
                            seg_agree=rc.get("seg_agree", 0.6), seg_min_fill=rc.get("seg_min_fill", 0.2))[0]
    if k == "head_nms":
        return head_aware_nms(pose, rc["conf"], rc["base_iou"], heads=heads if rc.get("heads") == "head" else None,
                              sep=rc.get("sep", 0.25))
    raise ValueError(k)


def recipe_detector(rc, device):
    """A drop-in for tracking_utils.detect(model, img, imgsz, conf, device) running a whole recipe on one frame (stage 3).
    Ignores 4.0's model / imgsz / conf: the recipe carries its own."""
    timing = {"ms": []}

    def detect(_model, img, _imgsz, _conf, _device):
        t0 = time.perf_counter()
        key = ("frame", 0)
        pose = {key: infer(rc["pose"], img, device)}
        seg = heads = None
        v = rc.get("voters", [])
        if "seg_crops" in v:
            seg = seg_on_regions(pose, lambda k: img, rc["t_low"], rc["t_high"], rc["seg"], device)[0]
        elif any(x.startswith("seg") for x in v):
            seg = {key: infer(rc["seg"], img, device)}
        if "head_crops" in v:
            heads = seg_on_regions(pose, lambda k: img, rc["t_low"], rc["t_high"], rc["head"], device, kind="head")[0]
        elif "head" in v or rc.get("heads") == "head":
            heads = {key: infer(rc["head"], img, device)}
        d = apply_recipe(rc, pose, seg, heads)[key]
        timing["ms"].append(1000 * (time.perf_counter() - t0))
        kps = d.get("kps", np.zeros((len(d["conf"]), 17, 3)))
        return d["boxes"], d["conf"], kps

    detect.timing = timing
    return detect
