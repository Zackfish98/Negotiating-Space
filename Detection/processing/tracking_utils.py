"""Shared helpers for 4.0_process_footage.py (and anything else that tracks people):
detection, pose-guided clothing hue, ground points with their uncertainty, the GroundBased
tracker run (ground plane, meters), and hue stitching of broken tracks.

Ported from the capture-settings test notebook (Test/capture_settings_test/, "Tracker
appearance test" sections), where these settings were chosen; see
Outputs/tracker_appearance/tracker_appearance_report_*.md.
Not numbered: it is imported, never run.
"""
import math
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ---------- pose-guided hue (numbers only; pixels are discarded immediately) ----------
HUE_BINS = 16
SAT_MIN, VAL_MIN, VAL_MAX = 60, 40, 225  # OpenCV HSV (0-255): outside = no meaningful hue
GRAY_EDGES = (85, 170)  # achromatic pixels binned dark / mid / light
KP_MIN = 0.5  # keypoint confidence for a body part's corners
PART_MIN_PX = 150  # a part needs at least this many pixels to count
OVERLAP_IOU = 0.3  # skip a person whose box overlaps another person's this much
PARTS = ("torso", "upper_legs", "lower_legs")
HUE_COLS = {p: [f"{p}_h{b}" for b in range(HUE_BINS + 3)] for p in PARTS}

# ---------- GroundBased tracker (tuned on WILDTRACK, legacy_wildtrack/test_ucmc_wildtrack.py) ----------
GROUNDBASED_PARAMS = {"a1": 3, "wx": 0.25, "wy": 0.25, "max_age": 10}
UV_ERR = {"u": (2, 13), "v": (2, 10)}  # pixel error = 5% of box height, clamped

KP_COLS = [f"kp{k}_{c}" for k in range(17) for c in "xyc"]
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def pick_device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def imgsz_for(shape, imgsz=None):
    """Processing size: None = native (longest side rounded up to a multiple of 32)."""
    if imgsz:
        return int(imgsz)
    h, w = shape[:2]
    return max(320, int(math.ceil(max(h, w) / 32) * 32))


def detect(model, img, imgsz, conf, device):
    """YOLOv8-pose on one frame: boxes (n,4), conf (n,), keypoints (n,17,3)."""
    r = model(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    if len(r.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3))
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def part_polys(kp, box):
    """Body-part polygons from keypoints: torso (shoulders -> hips) and each leg segment as a
    band around the bone. A part counts only if all its keypoints pass KP_MIN."""
    ok = lambda *ks: all(kp[k, 2] >= KP_MIN for k in ks)
    width = max(3.0, 0.12 * (box[2] - box[0]))
    out = {}
    if ok(5, 6, 12, 11):
        out["torso"] = [kp[[5, 6, 12, 11], :2]]
    for part, pairs in (("upper_legs", ((11, 13), (12, 14))), ("lower_legs", ((13, 15), (14, 16)))):
        bands = []
        for a, b in pairs:
            if ok(a, b):
                p, q = kp[a, :2], kp[b, :2]
                d = q - p
                n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * width / 2
                bands.append(np.array([p + n, q + n, q - n, p - n]))
        if bands:
            out[part] = bands
    return out


def hue_features(img_bgr, boxes, kps):
    """Per detection and body part: pixel count and a normalized hue histogram
    (HUE_BINS hue bins + dark / mid / light). Only the numbers are kept."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    rows = []
    for box, kp in zip(boxes, kps):
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(W, box[2] + 1)), int(min(H, box[3] + 1))
        row = {}
        polys = part_polys(kp, box) if x1 > x0 and y1 > y0 else {}
        for part in PARTS:
            row[f"{part}_kpok"] = part in polys
            row[f"{part}_n"] = 0
            hist = np.full(HUE_BINS + 3, np.nan)
            if part in polys:
                mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                for poly in polys[part]:
                    cv2.fillPoly(mask, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
                px = hsv[y0:y1, x0:x1][mask.astype(bool)]
                row[f"{part}_n"] = len(px)
                if len(px):
                    h, s, v = px[:, 0].astype(int), px[:, 1], px[:, 2]
                    chroma = (s >= SAT_MIN) & (v >= VAL_MIN) & (v <= VAL_MAX)
                    hist = np.zeros(HUE_BINS + 3)
                    np.add.at(hist, (h[chroma] * HUE_BINS) // 180, 1)
                    np.add.at(hist, HUE_BINS + np.digitize(v[~chroma], GRAY_EDGES), 1)
                    hist /= hist.sum()
            for b in range(HUE_BINS + 3):
                row[f"{part}_h{b}"] = hist[b]
        rows.append(row)
    return rows


def overlaps(df, frame_col="frame"):
    """Per detection: max IoU with another detection in the same frame."""
    out = np.zeros(len(df))
    for _, idx in df.groupby(frame_col).indices.items():
        b = df[["x1", "y1", "x2", "y2"]].values[idx]
        m = iou_matrix(b, b)
        np.fill_diagonal(m, 0)
        out[idx] = m.max(axis=1) if len(idx) > 1 else 0
    return out


def ground_and_cov(foot_px, box_h, calib, frame_size):
    """Ground points (m) and their covariance R = J diag(su², sv²) Jᵀ, J = d(ground)/d(pixel)
    by ±1 px through apply_homography, so far-away detections get the large, stretched
    uncertainty they really have."""
    from homography_utils import apply_homography

    to_g = lambda p: apply_homography(p, calib, frame_size)
    g = to_g(foot_px)
    J = np.stack([(to_g(foot_px + [1, 0]) - to_g(foot_px - [1, 0])) / 2,
                  (to_g(foot_px + [0, 1]) - to_g(foot_px - [0, 1])) / 2], axis=2)
    su, sv = np.clip(0.05 * box_h, *UV_ERR["u"]), np.clip(0.05 * box_h, *UV_ERR["v"])
    R = np.einsum("nik,nk,njk->nij", J, np.column_stack([su ** 2, sv ** 2]), J)
    return g, R


def det_signatures(dh, frame_col="frame"):
    """Per detection: {body part: normalized hue histogram} for its clean parts (clean_parts), or {}.
    dh = detections merged with the hue file (frame, det)."""
    if not len(dh) or HUE_COLS[PARTS[0]][0] not in dh:
        return [{} for _ in range(len(dh))]
    clean = clean_parts(dh, frame_col)
    H = {p: dh[HUE_COLS[p]].to_numpy(float) for p in PARTS}
    out = []
    for i in range(len(dh)):
        s = {}
        for p in PARTS:
            if clean[p][i]:
                h = H[p][i]
                s[p] = h / h.sum()
        out.append(s)
    return out


def run_groundbased(det, g, R, fps, params=GROUNDBASED_PARAMS, frame_col="frame", sigs=None, multi=None, stats=None,
                    gate_mask=None):
    """GroundBased tracker over all processed frames. Returns (track id per detection (-1 = none),
    position_held per detection). Without multi, only detections with a ground point are tracked
    (as before). With multi = {held_iou, held_hue, held_iou_no_hue, start_untrusted}, detections
    with no trusted ground point (g NaN) are matched by box overlap + hue (sigs, det_signatures)
    and hold their track's last trusted position (groundbased_tracker docstring). stats (dict), if
    given, receives n_held_refused: held continuations refused by held exclusivity. gate_mask (per detection): where the
    swap gate applies (None = everywhere)."""
    from groundbased_tracker import GroundBasedTracker

    trk = GroundBasedTracker(fps, a2=params.get("a1", 30), **params, **(multi or {}))
    ids, held = np.full(len(det), -1), np.zeros(len(det), bool)
    ok = np.isfinite(g).all(axis=1) & np.isfinite(R).all(axis=(1, 2))
    boxes = det[["x1", "y1", "x2", "y2"]].to_numpy(float)
    conf = det["conf"].to_numpy()
    for _, idx in det.groupby(frame_col).indices.items():
        if not multi:
            idx = idx[ok[idx]]
            if len(idx):
                ids[idx] = trk.update(g[idx], R[idx], conf[idx])
            continue
        gi = np.where(ok[idx][:, None], g[idx], np.nan)
        Ri = np.where(ok[idx][:, None, None], R[idx], np.eye(2))
        ids[idx], held[idx] = trk.update(gi, Ri, conf[idx], boxes=boxes[idx],
                                         sigs=[sigs[i] for i in idx] if sigs is not None else None, return_held=True,
                                         gated=None if gate_mask is None else gate_mask[idx])
    if stats is not None:
        stats["n_held_refused"] = trk.n_refused
        stats["n_held_refused_why"] = dict(trk.n_refused_why)
        stats["n_gate_ended"] = trk.n_gate_ended
        frame_idx = list(det.groupby(frame_col).indices.values())
        stats["gate_events"] = [(int(frame_idx[u][j]), tid, why) for u, tid, j, why in trk.gate_events]  # (row, raw track, why)
    return ids, held


DUP_INSIDE = 0.8  # duplicates: the inner box at least this much inside the outer one ...
DUP_KP_FRAC = 0.15  # ... sharing at least DUP_MIN_KP keypoints within this x the outer box height (1352 / 1106: its knees and
#                     ankles were ~100 px off, its shoulders and hips 24-60 px) ...
DUP_MIN_KP = 3
DUP_HUE = 0.20  # ... the same clothing (when it can be compared) ...
DUP_MIN_S = 3.0  # ... for at least this long, as two tracks


def find_duplicates(det, ids, sigs, frame_col="frame", t_col="t_s", inside=DUP_INSIDE, kp_frac=DUP_KP_FRAC,
                    min_kp=DUP_MIN_KP, hue_max=DUP_HUE, min_s=DUP_MIN_S):
    """A second, smaller detection on a person already detected (Zach's check 2026-12-12: 01aa 1352 inside 1106).
    Returns (mask of inner detections to drop, table of (inner track, outer track, span, rows)). Two tracks are a
    duplicate pair when, frame after frame for >= min_s, one's box is >= inside within the other's, they share >=
    min_kp confident keypoints within kp_frac x the outer box height (the same skeleton),
    and their clothing hue matches (or can't be compared)."""
    from groundbased_tracker import _hue_dist
    B = det[["x1", "y1", "x2", "y2"]].to_numpy(float)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    K = np.stack([det[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(float) for k in range(17)], axis=1)
    Kc = np.stack([det[f"kp{k}_c"].to_numpy(float) for k in range(17)], axis=1) >= KP_MIN
    t = det[t_col].to_numpy(float)
    hits = {}
    for _, idx in det.groupby(frame_col).indices.items():
        idx = idx[ids[idx] >= 0]
        if len(idx) < 2:
            continue
        b = B[idx]
        ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        frac = ix * iy / area[idx][:, None]  # share of row box inside column box
        for i, j in zip(*np.nonzero((frac >= inside) & (area[idx][:, None] < area[idx][None, :]))):
            a_, o_ = idx[i], idx[j]
            if ids[a_] == ids[o_]:
                continue
            shared = Kc[a_] & Kc[o_]
            if shared.sum() < min_kp:
                continue
            dist = np.linalg.norm(K[a_][shared] - K[o_][shared], axis=1)
            if (dist <= kp_frac * (B[o_, 3] - B[o_, 1])).sum() < min_kp:  # >= min_kp keypoints on the same body points
                continue
            h = _hue_dist(sigs[a_], sigs[o_]) if sigs is not None else None
            if h is not None and h > hue_max:
                continue
            hits.setdefault((int(ids[a_]), int(ids[o_])), []).append(a_)
    drop = np.zeros(len(det), bool)
    rows = []
    for (ti, to), r in hits.items():
        r = np.array(r)
        span = t[r].max() - t[r].min()
        if span >= min_s:
            drop[r] = True
            rows.append({"inner_track": ti, "outer_track": to, "t0": t[r].min(), "t1": t[r].max(), "span_s": round(span, 1), "detections": len(r)})
    return drop, pd.DataFrame(rows, columns=["inner_track", "outer_track", "t0", "t1", "span_s", "detections"])


# ---------------------------- hue stitching ----------------------------
def bhatt(p, q):
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def clean_parts(df, frame_col="frame"):
    """Which body parts give a usable hue signature (keypoints, enough pixels, no overlap)."""
    ov = overlaps(df, frame_col)
    out = {}
    for p in PARTS:
        out[p] = (df[f"{p}_kpok"].fillna(False).astype(bool) & (df[f"{p}_n"].fillna(0) >= PART_MIN_PX)
                  & (ov < OVERLAP_IOU) & df[HUE_COLS[p][0]].notna()).to_numpy()
    return out


def _sig(g, sel, clean):
    out = {}
    for p in PARTS:
        m = sel & clean[p]
        if m.any():
            h = g[HUE_COLS[p]].values[m].mean(axis=0)
            out[p] = h / h.sum()
    return out


# ---- where a track ends / starts: frame edge, the back, behind an obstruction (3.2), or open ground ----
EDGE_FRAC = 0.02  # a box this close (fraction of frame width) to the left / right / bottom edge = leaving / entering the frame
OBST_SCALE = 0.25  # obstruction mask resolution (fraction of the frame)
OBST_REACH = 0.5  # a box counts as at an obstruction if it overlaps the outline after widening by this x box width each side
IN_FRONT_TOL = 0.1  # ... and only if the person stands BEHIND it: feet no lower in the image than the obstruction's base
#                     (its lowest outline point) + this x box height. Feet lower = closer to the camera = in front of it,
#                     so it cannot hide them (flat ground: farther away = higher in the image)
SAME_SPOT_STILL_S = 5.0  # same_spot: "stationary" = held, or slower than SAME_SPOT_STILL_MS over this long ...
SAME_SPOT_STILL_MS = 0.2  # ... (m/s; as body_geometry.STOP_SPEED)
IMG_STILL_FRAC = 0.25  # same_spot_image: "still in the image" = box bottom-centre moved less than this x box width
#                        over the piece's last (first) SAME_SPOT_STILL_S
IMG_SPOT_TIE_S = 2.0  # ... and a second candidate starting (ending) within this of the nearest one = ambiguous
MOTION_S = 2.0  # "stop" joins / chapter links: motion at a piece's end (start) from its last (first) trusted points over this long
MOVING_MS, STILL_MS = 0.5, 0.2  # ... moving at or above this speed (walking), stationary below this
BACK_BINS = 16  # the back = farthest feet ever detected, per vertical slice of the frame (this many slices) ...
BACK_Q = 0.02  # ... as this quantile of foot y (robust to a few odd detections)
BACK_MARGIN = 0.5  # a track ending within this x body height of the back ...
BACK_WALK = 0.5  # ... while its feet moved more than this x body height over its last BACK_WALK_S has walked out of range
BACK_WALK_S = 1.5  #   (seated / standing people at the back are not moving, so they are not exits)


def load_obstructions(calib_dir):
    """Obstruction outlines (raw px) from 3.2_draw_obstructions.py, or [] if not drawn."""
    import json
    from pathlib import Path

    p = Path(calib_dir) / "obstructions_px.json"
    if not p.exists():
        return []
    return [{"name": o["name"], "polygon": np.asarray(o["polygon"], float)} for o in json.load(open(p))["obstructions"]]


def obstruction_mask(obstructions, frame_size):
    """Label image at OBST_SCALE: 0 = nothing, k = obstruction k (1-based)."""
    W, H = frame_size
    m = np.zeros((int(H * OBST_SCALE) + 1, int(W * OBST_SCALE) + 1), np.uint8)
    for k, o in enumerate(obstructions, 1):
        cv2.fillPoly(m, [np.round(o["polygon"] * OBST_SCALE).astype(np.int32)], k)
    return m


def back_line(df, frame_size):
    """Foot y of the farthest detections per vertical slice (the back of what the camera can detect),
    learned from the clip itself: no drawing, any camera."""
    W = frame_size[0]
    b = np.clip((df.foot_x.to_numpy() / W * BACK_BINS).astype(int), 0, BACK_BINS - 1)
    return pd.Series(df.foot_y.to_numpy()).groupby(b).quantile(BACK_Q).reindex(range(BACK_BINS)).to_numpy()


def at_back(seg, frame_size, line, end=True):
    """True if this end (or start) of a track is at the back and walking: leaving (or arriving) out of
    detection range. seg = the track's detections in its last (first) BACK_WALK_S, time-ordered."""
    if line is None or len(seg) < 5:
        return False
    xy = seg[["foot_x", "foot_y"]].to_numpy(float)
    h = float(np.median(seg.y2.to_numpy() - seg.y1.to_numpy()))
    k = max(1, len(seg) // 3)
    moved = np.linalg.norm(np.median(xy[-k:], axis=0) - np.median(xy[:k], axis=0)) / max(h, 1.0)
    x, y = xy[-1] if end else xy[0]
    ref = line[min(BACK_BINS - 1, max(0, int(x / frame_size[0] * BACK_BINS)))]
    return bool(np.isfinite(ref) and y <= ref + BACK_MARGIN * h and moved > BACK_WALK)


def box_context(box, frame_size, mask=None, names=(), bases=()):
    """('edge', None) | ('obstruction', name) | ('open', None) for one box (x1, y1, x2, y2), raw px.
    An obstruction only counts if the box touches it AND the feet are behind its base (bases: lowest
    outline y per obstruction): someone walking in front of a tree is not hidden by it."""
    W, H = frame_size
    x1, y1, x2, y2 = box
    e = EDGE_FRAC * W
    if x1 <= e or x2 >= W - e or y2 >= H - e:
        return "edge", None
    if mask is not None and len(names):
        w = (x2 - x1) * OBST_REACH
        sub = mask[max(0, int(y1 * OBST_SCALE)):int(y2 * OBST_SCALE) + 1,
                   max(0, int((x1 - w) * OBST_SCALE)):int((x2 + w) * OBST_SCALE) + 1]
        lab = sub[sub > 0]
        if len(bases):
            lab = lab[y2 <= np.asarray(bases)[lab - 1] + IN_FRONT_TOL * (y2 - y1)]
        if lab.size:
            return "obstruction", names[np.bincount(lab).argmax() - 1]
    return "open", None


def _trusted_ends(g, t, P, end_k):
    """First / last TRUSTED ground point of a piece (ground_source ankle / box, not held) and its
    motion there: pT0, tT0, pT1, tT1, start_motion, end_motion ("moving" / "still" / None).
    Pieces without ground_source columns (older runs) treat every ground point as trusted."""
    ok = np.isfinite(P).all(axis=1)
    if "ground_source" in g:
        ok &= g["ground_source"].isin(["ankle", "box"]).to_numpy()
    if "position_held" in g:
        ok &= ~g["position_held"].fillna(False).astype(bool).to_numpy()
    out = {"pT0": None, "tT0": np.nan, "pT1": None, "tT1": np.nan, "start_motion": None, "end_motion": None}
    if not ok.any():
        return out
    tt, pp = t[ok], P[ok]
    out.update(pT0=np.median(pp[:end_k], axis=0), tT0=tt[0], pT1=np.median(pp[-end_k:], axis=0), tT1=tt[-1])

    def motion(sel):
        if sel.sum() < 3 or tt[sel][-1] - tt[sel][0] < MOTION_S / 2:
            return None
        v = np.linalg.norm(pp[sel][-1] - pp[sel][0]) / (tt[sel][-1] - tt[sel][0])
        return "moving" if v >= MOVING_MS else ("still" if v < STILL_MS else None)

    out["start_motion"] = motion(tt <= tt[0] + MOTION_S)
    out["end_motion"] = motion(tt >= tt[-1] - MOTION_S)
    return out


def _positioned_ends(g, t, P, end_k):
    """same_spot: first / last point that is trusted OR held (estimates are kept in their own columns,
    so a finite ground_x/y is exactly that), and whether the piece is stationary there: ends held, or
    moved slower than SAME_SPOT_STILL_MS over its last (first) SAME_SPOT_STILL_S of such points.
    qP0, qT0, qP1, qT1, still0, still1."""
    ok = np.isfinite(P).all(axis=1)
    out = {"qP0": None, "qT0": np.nan, "qP1": None, "qT1": np.nan, "still0": False, "still1": False}
    if not ok.any():
        return out
    tt, pp = t[ok], P[ok]
    out.update(qP0=np.median(pp[:end_k], axis=0), qT0=tt[0], qP1=np.median(pp[-end_k:], axis=0), qT1=tt[-1])

    def slow(sel):
        if sel.sum() < 3 or tt[sel][-1] - tt[sel][0] < SAME_SPOT_STILL_S / 2:
            return False
        return np.linalg.norm(pp[sel][-1] - pp[sel][0]) / (tt[sel][-1] - tt[sel][0]) < SAME_SPOT_STILL_MS

    held_end = "position_held" in g and bool(g["position_held"].fillna(False).astype(bool).iloc[-1])
    out["still1"] = held_end or slow(tt >= tt[-1] - SAME_SPOT_STILL_S)
    out["still0"] = slow(tt <= tt[0] + SAME_SPOT_STILL_S)
    return out


def _upper(B):
    """Head-and-shoulders region of each box: its top, as tall as the box is wide (or the whole box if shorter)."""
    B = np.asarray(B, float)
    w = B[:, 2] - B[:, 0]
    return np.column_stack([B[:, 0], B[:, 1], B[:, 2], np.minimum(B[:, 3], B[:, 1] + w)])


def _image_ends(t, B, k=5):
    """same_spot_image: median box of the first / last k detections and whether the piece is still in
    the image there (box bottom-centre moved < IMG_STILL_FRAC x box width over SAME_SPOT_STILL_S):
    iB0, iB1, istill0, istill1. Needs no ground position (people hidden behind people)."""
    def still(sel, top=False):
        b = B[sel]
        if len(b) < 3:
            return False
        c = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 1] if top else b[:, 3]])
        return float(np.linalg.norm(c[-1] - c[0])) < IMG_STILL_FRAC * float(np.median(b[:, 2] - b[:, 0]))
    U = _upper(B)
    return {"iB0": np.median(B[:k], axis=0), "iB1": np.median(B[-k:], axis=0),
            "uB0": np.median(U[:k], axis=0), "uB1": np.median(U[-k:], axis=0),
            "ustill0": still(t <= t[0] + SAME_SPOT_STILL_S, True), "ustill1": still(t >= t[-1] - SAME_SPOT_STILL_S, True),
            "iH0": float(np.median(B[:k, 3] - B[:k, 1])), "iH1": float(np.median(B[-k:, 3] - B[-k:, 1])),
            "istill0": still(t <= t[0] + SAME_SPOT_STILL_S), "istill1": still(t >= t[-1] - SAME_SPOT_STILL_S)}


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _estimated_ends(g, t, end_k):
    """Estimated ground points at a piece's ends (4.0's est_x / est_y / est_sigma_m, people hidden behind
    people), for stitching only when it is switched on: eP0, eS0 (m), eP1, eS1."""
    out = {"eP0": None, "eS0": np.nan, "eP1": None, "eS1": np.nan}
    if "est_x" not in g:
        return out
    E = g[["est_x", "est_y"]].to_numpy(float)
    S = g["est_sigma_m"].to_numpy(float)
    ok = np.isfinite(E).all(axis=1) & np.isfinite(S)
    if not ok.any():
        return out
    e, sg = E[ok], S[ok]
    out.update(eP0=np.median(e[:end_k], axis=0), eS0=float(np.median(sg[:end_k])),
               eP1=np.median(e[-end_k:], axis=0), eS1=float(np.median(sg[-end_k:])))
    return out


def track_table(df, t_col="t_s", sig_s=3.0, end_k=3, frame_size=None, obstructions=()):
    """One row per track: start/end time and ground position, start/end hue signatures, and where
    it starts / ends (frame edge, the back while walking, behind an obstruction, open ground;
    needs frame_size)."""
    clean = clean_parts(df)  # on every detection (overlaps need the untracked ones too)
    tracked = (df.track_id >= 0).to_numpy()
    dt = df[tracked]
    clean = {p: clean[p][tracked] for p in PARTS}  # aligned with dt
    mask = obstruction_mask(obstructions, frame_size) if (frame_size and len(obstructions)) else None
    names = [o["name"] for o in obstructions]
    bases = [float(o["polygon"][:, 1].max()) for o in obstructions]
    line = back_line(dt, frame_size) if (frame_size and len(dt) and "foot_x" in dt) else None
    rows = []
    # idx are row positions within dt (the tracked rows), so everything below indexes dt, not df
    for tid, idx in dt.groupby("track_id").indices.items():
        g = dt.iloc[idx].sort_values(t_col, kind="stable")
        order = np.argsort(dt[t_col].values[idx], kind="stable")
        cl = {p: clean[p][idx][order] for p in PARTS}
        t = g[t_col].values
        P = g[["ground_x", "ground_y"]].values
        B = g[["x1", "y1", "x2", "y2"]].values
        with warnings.catch_warnings():  # pieces with no ground point at an end (image-only) -> NaN, quietly
            warnings.simplefilter("ignore", RuntimeWarning)
            row = {"track_id": tid, "t0": t[0], "t1": t[-1],
                   "p0": np.nanmedian(P[:end_k], axis=0), "p1": np.nanmedian(P[-end_k:], axis=0),
                   "sig0": _sig(g, t <= t[0] + sig_s, cl), "sig1": _sig(g, t >= t[-1] - sig_s, cl),
                   "start": ("open", None), "end": ("open", None), "box0": B[0], "box1": B[-1]}
        row.update(_trusted_ends(g, t, P, end_k))
        row.update(_positioned_ends(g, t, P, end_k))
        row.update(_estimated_ends(g, t, end_k))
        row.update(_image_ends(t, B))
        if frame_size:
            row["start"] = box_context(B[0], frame_size, mask, names, bases)
            row["end"] = box_context(B[-1], frame_size, mask, names, bases)
            if row["end"][0] == "open" and at_back(g[t >= t[-1] - BACK_WALK_S], frame_size, line, end=True):
                row["end"] = ("back", None)
            if row["start"][0] == "open" and at_back(g[t <= t[0] + BACK_WALK_S], frame_size, line, end=False):
                row["start"] = ("back", None)
        rows.append(row)
    return rows


STITCH_COLS = ["from_id", "to_id", "t_end", "t_start", "gap_s", "dist_m", "hue_distance", "cost", "reason",
               "obstruction", "confidence", "estimated", "loose_hue"]
POSSIBLE_COLS = ["from_id", "to_id", "obstruction", "t_end", "t_start", "gap_s", "dist_m", "hue_distance",
                 "n_competing", "confidence"]
EXITS = ("edge", "back")


def stitch(tracks, slack_m, tau, max_speed=1.5, max_gap_s=5.0, dist_per_m=0.02,
           obst_max_gap_s=30.0, obst_reach_m=6.0, obst_look_s=600.0,
           same_spot_max_m=0.6, same_spot_max_gap_s=30.0, use_estimated=False,
           same_spot_image=False, image_iou_min=0.5, estimated_widen=2.0, estimated_max_m=np.inf,
           same_spot_tau=None, same_spot_box_ratio=None, stats=None, image_region="box"):
    """Join track A (ends) to track B (starts later), one-to-one, by clothing hue (Bhattacharyya
    distance, averaged over shared body parts; must be <= tau) plus a distance penalty, so a near
    candidate beats a slightly better-coloured far one. When unsure, don't join: a split track costs
    little downstream, two people merged into one corrupts every feature. Kinds of join:
      open         A ended in open ground (hidden by another person, detector miss): B starts within
                   max_gap_s, reachable at max_speed + slack_m, and not at an exit.
      exit         A left (frame edge, or walked out of range at the back) and B came in at an exit:
                   same reach rule. Someone appearing at an exit is a new person unless A just left.
      stop         A ended moving and B started still (sitting down), or A ended still and B started
                   moving (getting up), within max_gap_s, neither at an exit: reach measured between
                   their TRUSTED ground points (pT1 -> pT0; the box-bottom point jumps when the legs
                   are hidden), at max_speed + slack_m over the time between those points.
      obstruction  A ended at an obstruction (3.2) and B starts at the SAME one within obst_max_gap_s,
                   both ground points within obst_reach_m. A track that ends at an obstruction joins
                   ONLY this way (02aa track 971).
      same_spot    A ended stationary (held, or slower than 0.2 m/s over its last 5 s) and B starts
                   stationary within same_spot_max_m of it, from A's last to B's first trusted-or-held
                   point within same_spot_max_gap_s, neither at an exit (nor A at an obstruction): a
                   sitter fully covered by passers-by for longer than max_gap_s (Zach's check
                   2026-12-12: 01ac track 593 held to 397 s, track 1750 starts 6 s later on the spot).
                   If A or B has two such candidates, none is joined: they are listed as possible links
                   (obstruction = "same_spot (ambiguous)").
      same_spot_image  (with same_spot_image) the same in the IMAGE, for pieces with no ground position
                   (people hidden behind people): A ends still in the image, B starts still in the
                   image, their end / start boxes overlap >= image_iou_min, within same_spot_max_gap_s,
                   clothing hue; neither at an exit (nor A at an obstruction). Each piece takes its
                   nearest candidate in time and only mutual pairs join; a second candidate within
                   IMG_SPOT_TIE_S of the nearest = ambiguous (possible link, not joined).
    same_spot_tau: hue limit for same_spot and same_spot_image joins (None = tau); a pair that fails an
    open / exit / stop join on colour alone is then tried as a same-spot join. same_spot_box_ratio: both
    same-spot joins need the two pieces' box heights (median of the last / first 5) to agree within this
    ratio (None = no guard): a standing person leaning over a seated one is not the seated one. Joins whose
    hue passes only the looser limit are marked loose_hue. stats (dict) receives box_guard_refused.
    image_region: "box" = same_spot_image measures stillness (box bottom-centre) and overlap on the whole box; "upper" = on
    the head and shoulders (the top of the box, as tall as it is wide; stillness of its top-centre), so a seated person
    whose legs are covered and uncovered doesn't look like moving.
    use_estimated: pieces without a trusted / held point at an end may use their estimated points
    (est_x / est_y, 4.0) for open / exit joins, with the reach widened by estimated_widen x their
    combined uncertainty (0 = the plain reach rule), and never farther apart than estimated_max_m;
    such joins are marked estimated = True.
    Longer hides (obst_max_gap_s to obst_look_s) are NOT joined: each colour match is returned as a
    possible link with a confidence (e.g. sat down behind a tree, stood up minutes later), for the
    behaviors to weigh. Video check 2026-11-28/29: hidden 22 and 52 s right; 53, 57 and 248-394 s wrong.
    Returns (joins DataFrame, {old track id: stitched id}, possible links DataFrame)."""
    order = np.argsort([t["t0"] for t in tracks])
    t0s = np.array([tracks[k]["t0"] for k in order])
    cand, maybe = [], []
    for i, a in enumerate(tracks):
        a_kind, a_obst = a.get("end", ("open", None))
        horizon = obst_look_s if a_kind == "obstruction" else max(max_gap_s, same_spot_max_gap_s)
        lo, hi = np.searchsorted(t0s, a["t1"], side="right"), np.searchsorted(t0s, a["t1"] + horizon, side="right")
        for k in order[lo:hi]:
            b = tracks[k]
            b_kind, b_obst = b.get("start", ("open", None))
            gap = b["t0"] - a["t1"]
            d = float(np.linalg.norm(b["p0"] - a["p1"]))
            est, widen = False, 0.0
            if use_estimated and not np.isfinite(d):
                pa = a["p1"] if np.isfinite(a["p1"]).all() else a.get("eP1")
                pb = b["p0"] if np.isfinite(b["p0"]).all() else b.get("eP0")
                if pa is not None and pb is not None and np.isfinite(pa).all() and np.isfinite(pb).all():
                    sa = 0.0 if np.isfinite(a["p1"]).all() else a["eS1"]
                    sb = 0.0 if np.isfinite(b["p0"]).all() else b["eS0"]
                    d, est, widen = float(np.linalg.norm(pb - pa)), True, estimated_widen * float(np.hypot(sa, sb))
                    if d > estimated_max_m:
                        d, est, widen = np.nan, False, 0.0  # too far apart to trust the estimates
            up = image_region == "upper"
            img_spot = (same_spot_image and a_kind not in EXITS and a_kind != "obstruction" and b_kind not in EXITS
                        and a.get("ustill1" if up else "istill1") and b.get("ustill0" if up else "istill0")
                        and 0 < gap <= same_spot_max_gap_s
                        and _box_iou(a["uB1" if up else "iB1"], b["uB0" if up else "iB0"]) >= image_iou_min)
            same_spot = (a_kind not in EXITS and a_kind != "obstruction" and b_kind not in EXITS
                         and a.get("still1") and b.get("still0") and a.get("qP1") is not None
                         and b.get("qP0") is not None and 0 < b["qT0"] - a["qT1"] <= same_spot_max_gap_s
                         and float(np.linalg.norm(b["qP0"] - a["qP1"])) <= same_spot_max_m)
            stop_pair = (a_kind == "open" and b_kind not in EXITS and gap <= max_gap_s
                         and a.get("pT1") is not None and b.get("pT0") is not None
                         and ((a.get("end_motion") == "moving" and b.get("start_motion") == "still")
                              or (a.get("end_motion") == "still" and b.get("start_motion") == "moving")))
            if not stop_pair and not same_spot and not img_spot and not np.isfinite(d):
                continue
            if stop_pair:  # sitting down / getting up: reach from the last TRUSTED point, not the jumped one
                d = float(np.linalg.norm(b["pT0"] - a["pT1"]))
                if d > max_speed * max(b["tT0"] - a["tT1"], 0.0) + slack_m:
                    continue
                reason = "stop"
            elif a_kind == "obstruction" and b_kind == "obstruction" and a_obst == b_obst and d <= obst_reach_m:
                reason = "obstruction" if gap <= obst_max_gap_s else "possible"
            elif (a_kind != "obstruction" and gap <= max_gap_s and d <= max_speed * gap + slack_m + widen
                  and (a_kind in EXITS) == (b_kind in EXITS)):
                reason = "exit" if a_kind in EXITS else "open"
            elif same_spot:
                d, est = float(np.linalg.norm(b["qP0"] - a["qP1"])), False
                reason = "same_spot"
            elif img_spot:
                d, est = np.nan, False
                reason = "same_spot_image"
            else:
                continue
            common = [p for p in PARTS if p in a["sig1"] and p in b["sig0"]]
            if not common:
                continue
            hue = float(np.mean([bhatt(a["sig1"][p], b["sig0"][p]) for p in common]))
            ss_tau = tau if same_spot_tau is None else same_spot_tau

            def heights_agree():
                if same_spot_box_ratio is None:
                    return True
                ha, hb = a.get("iH1"), b.get("iH0")
                ok_ = bool(ha and hb and max(ha, hb) / min(ha, hb) <= same_spot_box_ratio)
                if not ok_ and stats is not None:
                    stats["box_guard_refused"] = stats.get("box_guard_refused", 0) + 1
                return ok_
            if reason not in ("same_spot", "same_spot_image") and hue > tau:
                # failed on colour alone: still a same-spot join if it is one, under the same-spot limit
                if same_spot and hue <= ss_tau:
                    d, est, reason = float(np.linalg.norm(b["qP0"] - a["qP1"])), False, "same_spot"
                elif img_spot and hue <= ss_tau:
                    d, est, reason = np.nan, False, "same_spot_image"
                else:
                    continue
            if reason in ("same_spot", "same_spot_image"):
                if hue > ss_tau or not heights_agree():
                    continue
            elif hue > tau:
                continue
            if reason == "possible":
                maybe.append((i, int(k), hue, gap, d, a_obst))
            else:
                cost = hue + (dist_per_m * d if np.isfinite(d) else 0.0)  # image same spot: no distance
                cand.append((i, int(k), hue, cost, gap, d, reason, a_obst if reason == "obstruction" else None,
                             est and reason in ("open", "exit"), hue > tau))
    # same_spot_image: nearest in time, mutual, no tie within IMG_SPOT_TIE_S
    im = [c for c in cand if c[6] == "same_spot_image"]
    cand = [c for c in cand if c[6] != "same_spot_image"]
    if im:
        t_end = lambda c: tracks[c[0]]["t1"]  # noqa: E731
        t_start = lambda c: tracks[c[1]]["t0"]  # noqa: E731
        byA, byB = {}, {}
        for c in im:
            byA.setdefault(c[0], []).append(c)
            byB.setdefault(c[1], []).append(c)
        for c in im:
            na_ = min(byA[c[0]], key=t_start)
            nb_ = max(byB[c[1]], key=t_end)
            if na_ is not c or nb_ is not c:
                continue  # not each other's nearest in time
            tie = (any(o is not c and t_start(o) - t_start(c) < IMG_SPOT_TIE_S for o in byA[c[0]])
                   or any(o is not c and t_end(c) - t_end(o) < IMG_SPOT_TIE_S for o in byB[c[1]]))
            if tie:
                maybe.append((c[0], c[1], c[2], c[4], np.nan, "same_spot_image (ambiguous)"))
            else:
                cand.append(c)
    # same_spot: when unsure, don't join. A piece with two candidates on the spot joins neither.
    ss = [c for c in cand if c[6] == "same_spot"]
    na = pd.Series([c[0] for c in ss], dtype=int).value_counts().to_dict()
    nb = pd.Series([c[1] for c in ss], dtype=int).value_counts().to_dict()
    ambiguous = [c for c in ss if na[c[0]] > 1 or nb[c[1]] > 1]
    cand = [c for c in cand if not (c[6] == "same_spot" and (na[c[0]] > 1 or nb[c[1]] > 1))]
    for c in ambiguous:
        maybe.append((c[0], c[1], c[2], c[4], c[5], "same_spot (ambiguous)"))
    joins = []
    if cand:
        ia = {a: n for n, a in enumerate(sorted({c[0] for c in cand}))}
        ib = {b: n for n, b in enumerate(sorted({c[1] for c in cand}))}
        M = np.full((len(ia), len(ib)), 1e6)
        info = {}
        for c in cand:
            x, y = ia[c[0]], ib[c[1]]
            if c[3] < M[x, y]:
                M[x, y] = c[3]
                info[(c[0], c[1])] = c
        ra, rb = {v: k for k, v in ia.items()}, {v: k for k, v in ib.items()}
        for x, y in zip(*linear_sum_assignment(M)):
            if M[x, y] < 1e6:
                a, b = ra[x], rb[y]
                _, _, hue, cost, gap, d, reason, obst, est, loose = info[(a, b)]
                joins.append({"from_id": tracks[a]["track_id"], "to_id": tracks[b]["track_id"],
                              "t_end": tracks[a]["t1"], "t_start": tracks[b]["t0"], "gap_s": gap, "dist_m": d,
                              "hue_distance": hue, "cost": cost, "reason": reason, "obstruction": obst,
                              "confidence": 1 - hue / (same_spot_tau if loose else tau), "estimated": bool(est),
                              "loose_hue": bool(loose)})  # loose: against the limit it passed
    joins = pd.DataFrame(joins, columns=STITCH_COLS)
    parent = {t["track_id"]: t["track_id"] for t in tracks}
    for a_id, b_id in zip(joins.from_id, joins.to_id):
        parent[b_id] = a_id

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    # possible links: only between a piece that was not continued and one that was not preceded
    ended = set(joins.from_id)
    started = set(joins.to_id)
    maybe = [m for m in maybe if tracks[m[0]]["track_id"] not in ended and tracks[m[1]]["track_id"] not in started]
    nA = pd.Series([m[0] for m in maybe]).value_counts().to_dict()
    nB = pd.Series([m[1] for m in maybe]).value_counts().to_dict()
    possible = []
    for i, k, hue, gap, d, obst in maybe:
        n = max(nA[i], nB[k])  # other candidates for either side
        reach = same_spot_max_m if str(obst).startswith("same_spot") else obst_reach_m
        place = 1.0 if not np.isfinite(d) else max(0.0, 1 - d / reach)  # image same spot: no distance
        conf = (1 - hue / tau) * place / n  # colour x place, shared among competitors
        possible.append({"from_id": tracks[i]["track_id"], "to_id": tracks[k]["track_id"], "obstruction": obst,
                         "t_end": tracks[i]["t1"], "t_start": tracks[k]["t0"], "gap_s": gap, "dist_m": d,
                         "hue_distance": hue, "n_competing": n - 1, "confidence": conf})
    possible = pd.DataFrame(possible, columns=POSSIBLE_COLS).sort_values("confidence", ascending=False)
    return joins, {tid: root(tid) for tid in parent}, possible


LINK_COLS = ["track_a", "track_b", "t_end_a", "t_start_b", "gap_s", "dist_m", "hue_distance", "cost", "by", "confidence"]


def link_chapters(tracks_a, tracks_b, t_last_a, fps, slack_m, tau, max_speed=1.5, dist_per_m=0.02,
                  edge_s=2.0, held_iou=0.5):
    """Link people across a chapter boundary of one continuous recording (GoPro chapters split one
    recording into files; 4.0 tracks each file on its own). tracks_a / tracks_b: track_table rows of
    chapter N and N+1; t_last_a: chapter N's last processed time. Candidates: pieces present in the
    last edge_s of N and the first edge_s of N+1. 4.0's rules, "when unsure, don't join":
      reach   both have trusted ground points: distance between A's last and B's first trusted point
              <= max_speed x the time between them + slack_m
      overlap either has none (hidden the whole time, e.g. seated behind a bench): A's last box and
              B's first box overlap by IoU >= held_iou (the tracker's rule for untrusted detections)
    and clothing hue <= tau. One-to-one by hue + distance penalty (Hungarian)."""
    cand = []
    for i, a in enumerate(tracks_a):
        if a["t1"] < t_last_a - edge_s:
            continue
        for k, b in enumerate(tracks_b):
            if b["t0"] > edge_s:
                continue
            gap = (t_last_a - a["t1"]) + b["t0"] + 1.0 / fps
            if a.get("pT1") is not None and b.get("pT0") is not None:
                d = float(np.linalg.norm(b["pT0"] - a["pT1"]))
                gap_t = (t_last_a - a["tT1"]) + b["tT0"] + 1.0 / fps
                if d > max_speed * gap_t + slack_m:
                    continue
                by = "reach"
            else:
                a_box, b_box = np.asarray(a["box1"], float), np.asarray(b["box0"], float)
                if iou_matrix(a_box[None], b_box[None])[0, 0] < held_iou:
                    continue
                d, by = np.nan, "overlap"
            common = [p for p in PARTS if p in a["sig1"] and p in b["sig0"]]
            if not common:
                continue
            hue = float(np.mean([bhatt(a["sig1"][p], b["sig0"][p]) for p in common]))
            if hue > tau:
                continue
            cost = hue + (dist_per_m * d if np.isfinite(d) else 0.0)
            cand.append((i, k, a["track_id"], b["track_id"], a["t1"], b["t0"], gap, d, hue, cost, by))
    rows = []
    if cand:
        ia = {v: n for n, v in enumerate(sorted({c[0] for c in cand}))}
        ib = {v: n for n, v in enumerate(sorted({c[1] for c in cand}))}
        M = np.full((len(ia), len(ib)), 1e6)
        info = {}
        for c in cand:
            if c[9] < M[ia[c[0]], ib[c[1]]]:
                M[ia[c[0]], ib[c[1]]] = c[9]
                info[(ia[c[0]], ib[c[1]])] = c
        for x, y in zip(*linear_sum_assignment(M)):
            if M[x, y] < 1e6:
                c = info[(x, y)]
                rows.append(dict(zip(LINK_COLS, list(c[2:10]) + [c[10], 1 - c[8] / tau])))
    return pd.DataFrame(rows, columns=LINK_COLS)
