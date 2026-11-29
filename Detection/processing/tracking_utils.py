"""Shared helpers for 4.0_process_footage.py (and anything else that tracks people):
detection, pose-guided clothing hue, ground points with their uncertainty, the GroundBased
tracker run (ground plane, meters), and hue stitching of broken tracks.

Ported from the capture-settings test notebook (Test/capture_settings_test/, "Tracker
appearance test" sections), where these settings were chosen; see
Outputs/tracker_appearance/tracker_appearance_report_*.md.
Not numbered: it is imported, never run.
"""
import math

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


def run_groundbased(det, g, R, fps, params=GROUNDBASED_PARAMS, frame_col="frame"):
    """GroundBased tracker over all processed frames; returns a track id per detection (-1 = none)."""
    from groundbased_tracker import GroundBasedTracker

    trk = GroundBasedTracker(fps, a2=params.get("a1", 30), **params)
    ids = np.full(len(det), -1)
    ok = np.isfinite(g).all(axis=1) & np.isfinite(R).all(axis=(1, 2))
    for _, idx in det.groupby(frame_col).indices.items():
        idx = idx[ok[idx]]
        if len(idx):
            ids[idx] = trk.update(g[idx], R[idx], det["conf"].to_numpy()[idx])
    return ids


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
        row = {"track_id": tid, "t0": t[0], "t1": t[-1],
               "p0": np.nanmedian(P[:end_k], axis=0), "p1": np.nanmedian(P[-end_k:], axis=0),
               "sig0": _sig(g, t <= t[0] + sig_s, cl), "sig1": _sig(g, t >= t[-1] - sig_s, cl),
               "start": ("open", None), "end": ("open", None)}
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
               "obstruction", "confidence"]
POSSIBLE_COLS = ["from_id", "to_id", "obstruction", "t_end", "t_start", "gap_s", "dist_m", "hue_distance",
                 "n_competing", "confidence"]
EXITS = ("edge", "back")


def stitch(tracks, slack_m, tau, max_speed=1.5, max_gap_s=5.0, dist_per_m=0.02,
           obst_max_gap_s=30.0, obst_reach_m=6.0, obst_look_s=600.0):
    """Join track A (ends) to track B (starts later), one-to-one, by clothing hue (Bhattacharyya
    distance, averaged over shared body parts; must be <= tau) plus a distance penalty, so a near
    candidate beats a slightly better-coloured far one. When unsure, don't join: a split track costs
    little downstream, two people merged into one corrupts every feature. Kinds of join:
      open         A ended in open ground (hidden by another person, detector miss): B starts within
                   max_gap_s, reachable at max_speed + slack_m, and not at an exit.
      exit         A left (frame edge, or walked out of range at the back) and B came in at an exit:
                   same reach rule. Someone appearing at an exit is a new person unless A just left.
      obstruction  A ended at an obstruction (3.2) and B starts at the SAME one within obst_max_gap_s,
                   both ground points within obst_reach_m. A track that ends at an obstruction joins
                   ONLY this way (02aa track 971).
    Longer hides (obst_max_gap_s to obst_look_s) are NOT joined: each colour match is returned as a
    possible link with a confidence (e.g. sat down behind a tree, stood up minutes later), for the
    behaviors to weigh. Video check 2026-11-28/29: hidden 22 and 52 s right; 53, 57 and 248-394 s wrong.
    Returns (joins DataFrame, {old track id: stitched id}, possible links DataFrame)."""
    order = np.argsort([t["t0"] for t in tracks])
    t0s = np.array([tracks[k]["t0"] for k in order])
    cand, maybe = [], []
    for i, a in enumerate(tracks):
        a_kind, a_obst = a.get("end", ("open", None))
        horizon = obst_look_s if a_kind == "obstruction" else max_gap_s
        lo, hi = np.searchsorted(t0s, a["t1"], side="right"), np.searchsorted(t0s, a["t1"] + horizon, side="right")
        for k in order[lo:hi]:
            b = tracks[k]
            b_kind, b_obst = b.get("start", ("open", None))
            gap = b["t0"] - a["t1"]
            d = float(np.linalg.norm(b["p0"] - a["p1"]))
            if not np.isfinite(d):
                continue
            if a_kind == "obstruction" and b_kind == "obstruction" and a_obst == b_obst and d <= obst_reach_m:
                reason = "obstruction" if gap <= obst_max_gap_s else "possible"
            elif (a_kind != "obstruction" and gap <= max_gap_s and d <= max_speed * gap + slack_m
                  and (a_kind in EXITS) == (b_kind in EXITS)):
                reason = "exit" if a_kind in EXITS else "open"
            else:
                continue
            common = [p for p in PARTS if p in a["sig1"] and p in b["sig0"]]
            if not common:
                continue
            hue = float(np.mean([bhatt(a["sig1"][p], b["sig0"][p]) for p in common]))
            if hue > tau:
                continue
            if reason == "possible":
                maybe.append((i, int(k), hue, gap, d, a_obst))
            else:
                cand.append((i, int(k), hue, hue + dist_per_m * d, gap, d, reason, a_obst if reason == "obstruction" else None))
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
                _, _, hue, cost, gap, d, reason, obst = info[(a, b)]
                joins.append({"from_id": tracks[a]["track_id"], "to_id": tracks[b]["track_id"],
                              "t_end": tracks[a]["t1"], "t_start": tracks[b]["t0"], "gap_s": gap, "dist_m": d,
                              "hue_distance": hue, "cost": cost, "reason": reason, "obstruction": obst,
                              "confidence": 1 - hue / tau})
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
        conf = (1 - hue / tau) * (1 - d / obst_reach_m) / n  # colour x place, shared among competitors
        possible.append({"from_id": tracks[i]["track_id"], "to_id": tracks[k]["track_id"], "obstruction": obst,
                         "t_end": tracks[i]["t1"], "t_start": tracks[k]["t0"], "gap_s": gap, "dist_m": d,
                         "hue_distance": hue, "n_competing": n - 1, "confidence": conf})
    possible = pd.DataFrame(possible, columns=POSSIBLE_COLS).sort_values("confidence", ascending=False)
    return joins, {tid: root(tid) for tid in parent}, possible
