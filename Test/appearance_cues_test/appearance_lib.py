"""Helpers for the appearance cues test (appearance_cues_test.ipynb). A test only: nothing here is imported by the
pipeline, and nothing in the pipeline is changed. The pipeline's own constants and functions are imported
(tracking_utils, groundbased_tracker) and the variants are re-implemented here.

Design rules (decided by Zach, 2026-12-14):
1. The detector leads: the background only cleans a person's pixels, adds evidence to a join, or raises a flag.
2. One background reference per camera position, built from every clip filmed there.
3. Masked by track: each track's box is carried over every frame between its first and last appearance
   (interpolated over gaps), dilated, image-only and low-confidence tracks included.
4. Weighted median: each sampled frame counts at a pixel with weight 1 - coverage; too little clean weight =
   "background unknown" (people there fall back to the unmasked signature, flagged).
5. Head colour = crown only: above the eyes and ears, inside the box, chromatic pixels outside the skin hue band.
6. Shadows aren't foreground (darker than the background with nearly the same hue and saturation).
7. Only numbers are kept, apart from the background images, their maps and review sheets in Outputs/.
"""
import math
import re
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "Detection" / "processing", ROOT / "Detection" / "features"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tracking_utils as tu  # noqa: E402
from tracking_utils import (  # noqa: E402
    HUE_BINS, SAT_MIN, VAL_MIN, VAL_MAX, GRAY_EDGES, PART_MIN_PX, KP_MIN, part_polys, hue_features,
)
from groundbased_tracker import _hue_dist  # noqa: E402

BODY = ("torso", "upper_legs", "lower_legs")
PARTS = BODY + ("head_crown",)
VARIANTS = ("V0", "V1", "V2", "V3")
GREY5_EDGES = (51, 102, 153, 204)  # 5 grey bands (V1-V3)
LIGHT_SPLIT = 128  # V2 / V3: hue x light / dark, split at V = 128
V3_SAT_MIN, V3_VAL_MIN = 35, 70  # V3: muted colours kept where V >= 70
CROWN_UP = 0.8  # crown height above the eye / ear line, x head width
SHOULDER_SHARE = 0.82  # shoulder height / stature (the height map is a shoulder yardstick)
BANDS = {"far": (0.0, 0.35), "middle": (0.35, 0.60), "near": (0.60, 1.0)}  # foot y / frame height (capture-settings test)
KP = [f"kp{k}_{c}" for k in range(17) for c in "xyc"]
FG_SENS = (10, 15, 20)  # part C: share of person pixels that stay foreground at these lower Delta E thresholds


def band_of(foot_y, frame_h):
    r = np.asarray(foot_y, float) / frame_h
    return np.where(r < BANDS["far"][1], "far", np.where(r < BANDS["middle"][1], "middle", "near"))


# ------------------------------------------------------------------ frames (decode only what is needed)
class Decoder:
    """Reads only the asked-for frames of a clip: seeks when the next frame is far ahead, else reads through.
    Counts the frames decoded and the time spent decoding."""

    SEEK_GAP = 150  # frames: further ahead than this = seek (a seek costs about as much as ~60 sequential frames)
    SEEK_BACK = 3  # seek this many frames early, then read forward to the exact frame

    def __init__(self):
        self.n_read = self.n_grab = self.n_seek = self.n_unsure = 0
        self.s = 0.0

    def frames(self, path, wanted):
        """Yields (frame, image) for each wanted frame, frame-exact. OpenCV's seek on these GoPro files lands one
        frame late (asked f, got f + 1; found 2026-12-14), so after a seek the frame actually decoded is read from its
        timestamp and the reader steps forward (or seeks earlier) until it is exact."""
        wanted = sorted({int(f) for f in wanted})
        if not wanted:
            return
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SystemExit(f"Can't open {path}: is the footage drive mounted?")
        fps = cap.get(cv2.CAP_PROP_FPS)
        pos = 0  # index of the next frame grab() will decode
        try:
            for f in wanted:
                t0 = time.perf_counter()
                if f < pos or f - pos > self.SEEK_GAP:
                    back = self.SEEK_BACK
                    for _ in range(4):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - back))
                        self.n_seek += 1
                        if not cap.grab():
                            break
                        got = int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000.0))
                        if got <= f:
                            pos = got + 1
                            break
                        back += got - f + self.SEEK_BACK
                    else:
                        pos = f + 1  # could not get before f: counted as unsure
                        self.n_unsure += 1
                    if pos == f + 1:  # the grabbed frame is f itself
                        ok, img = cap.retrieve()
                        self.s += time.perf_counter() - t0
                        if ok:
                            self.n_read += 1
                            yield f, img
                        continue
                while pos < f:
                    cap.grab()
                    pos += 1
                    self.n_grab += 1
                ok = cap.grab()
                pos += 1
                if ok and pos - 1 != int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000.0)):
                    self.n_unsure += 1
                ok, img = cap.retrieve() if ok else (False, None)
                self.s += time.perf_counter() - t0
                if not ok:
                    continue
                self.n_read += 1
                yield f, img
        finally:
            cap.release()

    def summary(self):
        n = self.n_read + self.n_grab
        return (f"{self.n_read} frames decoded and used, {self.n_grab} read through, {self.n_seek} seeks, "
                f"{self.n_unsure} frames whose index could not be confirmed; "
                f"{self.s:.0f} s decoding ({1000 * self.s / max(1, self.n_read):.1f} ms per used frame, "
                f"{1000 * self.s / max(1, n):.1f} ms per decoded frame)")


# ------------------------------------------------------------------ tracks, manifest, clock
def load_tracks(cfg, clip_id):
    df = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv", low_memory=False)
    df["track_id"] = df.track_id.fillna(-1).astype(int)
    df["track_id_raw"] = df.track_id_raw.fillna(-1).astype(int)
    return df


def manifest_rows(site, camera):
    m = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", dtype=str).fillna("")
    m = m[(m.site_id == site) & (m.camera_position_id == camera) & (m.tracked.str.lower() == "yes")]
    return m.reset_index(drop=True)


def clock_s(hms):
    h, m, s = (hms or "0:0:0").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# ------------------------------------------------------------------ background: masks by track (rules 3-4)
def track_boxes_at(tr, frames, dilate, cover_full):
    """{frame: array (k, 5) of x1, y1, x2, y2, coverage} at each asked frame: every track (stitched track_id and raw
    track_id_raw) carried over every frame between its first and last detection (box interpolated over gaps), plus
    every detection at that frame (untracked ones too). Boxes dilated by `dilate` x box height on each side.
    Coverage = the track's median detection confidence / cover_full, capped at 1 (a weak track covers partly)."""
    frames = np.asarray(sorted(set(int(f) for f in frames)))
    out = {int(f): [] for f in frames}
    cols = ["x1", "y1", "x2", "y2"]
    for key in ("track_id", "track_id_raw"):
        for tid, g in tr[tr[key] >= 0].groupby(key):
            fr = g.frame.to_numpy()
            o = np.argsort(fr, kind="stable")
            fr = fr[o]
            sel = frames[(frames >= fr[0]) & (frames <= fr[-1])]
            if not len(sel):
                continue
            B = g[cols].to_numpy(float)[o]
            cov = min(1.0, float(np.median(g.conf)) / cover_full)
            ib = np.c_[[np.interp(sel, fr, B[:, k]) for k in range(4)]].T
            for f, b in zip(sel, ib):
                out[int(f)].append((*b, cov))
    for f, g in tr[tr.frame.isin(frames)].groupby("frame"):
        for b, c in zip(g[cols].to_numpy(float), g.conf.to_numpy(float)):
            out[int(f)].append((*b, min(1.0, c / cover_full)))
    res = {}
    for f, L in out.items():
        a = np.array(L, float).reshape(-1, 5)
        if len(a):
            h = a[:, 3] - a[:, 1]
            a[:, 0] -= dilate * h
            a[:, 2] += dilate * h
            a[:, 1] -= dilate * h
            a[:, 3] += dilate * h
        res[f] = a
    return res


def coverage_map(boxes, shape, scale):
    """Coverage (0-1) per pixel of a (scaled) frame: the largest coverage of the boxes over it."""
    H, W = shape
    m = np.zeros((H, W), np.float32)
    for x1, y1, x2, y2, c in boxes:
        a, b = max(0, int(math.floor(x1 * scale))), max(0, int(math.floor(y1 * scale)))
        cc, d = min(W, int(math.ceil(x2 * scale))), min(H, int(math.ceil(y2 * scale)))
        if cc > a and d > b:
            np.maximum(m[b:d, a:cc], c, out=m[b:d, a:cc])
    return m


def weighted_median(stack, w8, sels, strip=24):
    """Per pixel and channel: the weighted median over frames, for each frame selection in sels (bool N arrays; one
    sort serves them all). stack N x H x W x C uint8; weights w8 N x H x W uint8 (255 = weight 1).
    Returns [(median uint8 H x W x C, summed clean weight H x W, in frames)] per selection."""
    N, H, W, C = stack.shape
    sels = [np.asarray(s, bool) for s in sels]
    out = [(np.zeros((H, W, C), np.uint8), np.zeros((H, W), np.float32)) for _ in sels]
    for r0 in range(0, H, strip):
        r1 = min(H, r0 + strip)
        ww_all = w8[:, r0:r1].astype(np.float32) / 255.0
        effs = []
        for k, sel in enumerate(sels):
            ww = ww_all * sel[:, None, None]
            tot = ww.sum(0)
            out[k][1][r0:r1] = tot
            # nothing clean at all: plain median of the selected frames (flagged unknown anyway)
            effs.append(np.where(tot[None] > 0, ww, np.broadcast_to(sel[:, None, None], ww.shape).astype(np.float32)))
        for c in range(C):
            v = stack[:, r0:r1, :, c]
            o = np.argsort(v, axis=0, kind="stable")
            vs = np.take_along_axis(v, o, 0)
            for k, eff in enumerate(effs):
                cw = np.cumsum(np.take_along_axis(eff, o, 0), 0)
                half = cw[-1] / 2
                idx = np.minimum((cw < half[None]).sum(0), N - 1)
                out[k][0][r0:r1, :, c] = np.take_along_axis(vs, idx[None], 0)[0]
    return out


# ------------------------------------------------------------------ foreground (rules 4, 6)
def lab_delta_e(a_bgr, b_bgr):
    """CIE76 colour distance (Lab, true units: L 0-100, a / b -128..127) between two BGR uint8 images."""
    A = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    B = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    d = A - B
    d[..., 0] *= 100.0 / 255.0
    return np.sqrt((d * d).sum(-1))


def shadow_mask(img_bgr, bg_bgr, shadow_v, shadow_h, shadow_s):
    """Cucchiara-style shadow test (as MOG2): darker than the background by a ratio in shadow_v, with nearly the
    same hue (OpenCV units, circular) and saturation."""
    A = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    B = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    ratio = A[..., 2] / np.maximum(B[..., 2], 1)
    dh = np.abs(A[..., 0] - B[..., 0])
    dh = np.minimum(dh, 180 - dh)
    ds = np.abs(A[..., 1] - B[..., 1])
    return (ratio >= shadow_v[0]) & (ratio <= shadow_v[1]) & (dh <= shadow_h) & (ds <= shadow_s)


class Background:
    """One background reference (a camera position, one time bin): the image at BG scale, the clean weight per pixel
    and the unknown mask. fg_crop() gives the foreground of a full-resolution crop."""

    def __init__(self, img, wsum, min_weight, scale, frame_size, fg_thresh, shadow_v, shadow_h, shadow_s, name=""):
        self.img, self.wsum, self.scale, self.name = img, wsum, scale, name
        self.unknown = wsum < min_weight
        self.W, self.H = frame_size
        self.fg_thresh, self.shadow_v, self.shadow_h, self.shadow_s = fg_thresh, shadow_v, shadow_h, shadow_s

    def crop(self, x0, y0, x1, y1):
        """Background (BGR) and unknown mask for a full-resolution crop, resized up from the BG scale."""
        s = self.scale
        a, b = int(math.floor(x0 * s)), int(math.floor(y0 * s))
        c, d = max(a + 1, int(math.ceil(x1 * s))), max(b + 1, int(math.ceil(y1 * s)))
        sub = self.img[b:d, a:c]
        bg = cv2.resize(sub, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_LINEAR)
        unk = cv2.resize(self.unknown[b:d, a:c].astype(np.uint8), None, fx=1 / s, fy=1 / s,
                         interpolation=cv2.INTER_NEAREST).astype(bool)
        ox, oy = int(round(x0 - a / s)), int(round(y0 - b / s))
        h, w = y1 - y0, x1 - x0
        bg = _fit(bg[oy:oy + h, ox:ox + w], h, w)
        unk = _fit(unk[oy:oy + h, ox:ox + w], h, w)
        return bg, unk

    def fg_crop(self, img_crop, x0, y0):
        """(foreground bool, shadow test bool, unknown bool, Delta E) for a full-resolution crop at (x0, y0)."""
        h, w = img_crop.shape[:2]
        bg, unk = self.crop(x0, y0, x0 + w, y0 + h)
        de = lab_delta_e(img_crop, bg)
        sh = shadow_mask(img_crop, bg, self.shadow_v, self.shadow_h, self.shadow_s)
        fg = (de > self.fg_thresh) & ~sh
        return fg, sh, unk, de

    def fg_small(self, img_bgr):
        """Foreground of a whole frame at the BG scale (for blob flags): (fg, unknown)."""
        small = cv2.resize(img_bgr, (self.img.shape[1], self.img.shape[0]), interpolation=cv2.INTER_AREA)
        de = lab_delta_e(small, self.img)
        sh = shadow_mask(small, self.img, self.shadow_v, self.shadow_h, self.shadow_s)
        return (de > self.fg_thresh) & ~sh, self.unknown


def _fit(a, h, w):
    """Pad / cut a crop to h x w (edge pixels repeated)."""
    if a.shape[0] == h and a.shape[1] == w:
        return a
    pad = [(0, max(0, h - a.shape[0])), (0, max(0, w - a.shape[1]))] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad, mode="edge")[:h, :w]


# ------------------------------------------------------------------ signatures (variants V0-V3, + crown)
def crown_box(kp, box):
    """Crown region (x0, y0, x1, y1) above the eyes and ears (kp1-kp4) and inside the box, and the head width in
    pixels. None when fewer than two of kp1-kp4 pass KP_MIN. Never the face."""
    ks = [k for k in (1, 2, 3, 4) if kp[k, 2] >= KP_MIN]
    if len(ks) < 2:
        return None, np.nan
    xs, ys = kp[ks, 0], kp[ks, 1]
    span = xs.max() - xs.min()
    ears = [k for k in (3, 4) if kp[k, 2] >= KP_MIN]
    eyes = [k for k in (1, 2) if kp[k, 2] >= KP_MIN]
    hw = span
    if len(ears) < 2 and len(eyes) == 2:
        hw = max(span, 2.0 * abs(kp[1, 0] - kp[2, 0]))
    hw = max(hw, 2.0)
    cx = (xs.min() + xs.max()) / 2
    top = ys.min()
    x0, x1 = max(box[0], cx - hw / 2), min(box[2], cx + hw / 2)
    y0, y1 = max(box[1], top - CROWN_UP * hw), top
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None, hw
    return (x0, y0, x1, y1), hw


def _chroma(s, v, variant):
    c = (s >= SAT_MIN) & (v >= VAL_MIN) & (v <= VAL_MAX)
    if variant == "V3":
        c |= (s >= V3_SAT_MIN) & (v >= V3_VAL_MIN) & (v <= VAL_MAX)
    return c


def body_len(variant):
    return {"V0": HUE_BINS + 3, "V1": HUE_BINS + 5, "V2": 2 * HUE_BINS + 5, "V3": 2 * HUE_BINS + 5}[variant]


def crown_len(variant):
    return HUE_BINS if variant in ("V0", "V1") else 2 * HUE_BINS


def body_hist(h, s, v, variant):
    c = _chroma(s, v, variant)
    hb = (h[c].astype(int) * HUE_BINS) // 180
    if variant in ("V0", "V1"):
        hh = np.bincount(hb, minlength=HUE_BINS)
    else:
        hh = np.bincount(hb + HUE_BINS * (v[c] >= LIGHT_SPLIT), minlength=2 * HUE_BINS)
    edges = GRAY_EDGES if variant == "V0" else GREY5_EDGES
    gg = np.bincount(np.digitize(v[~c], edges), minlength=len(edges) + 1)
    out = np.r_[hh, gg].astype(np.float32)
    return out / out.sum() if out.sum() else None


def crown_hist(h, s, v, variant, skin_hue):
    """Chromatic pixels outside the skin hue band only. Returns (hist or None, chromatic pixel count)."""
    c = _chroma(s, v, variant) & ~((h >= skin_hue[0]) & (h <= skin_hue[1]))
    n = int(c.sum())
    if not n:
        return None, 0
    hb = (h[c].astype(int) * HUE_BINS) // 180
    if variant in ("V0", "V1"):
        hh = np.bincount(hb, minlength=HUE_BINS)
    else:
        hh = np.bincount(hb + HUE_BINS * (v[c] >= LIGHT_SPLIT), minlength=2 * HUE_BINS)
    hh = hh.astype(np.float32)
    return hh / hh.sum(), n


class SigStore:
    """Per-detection signatures of every variant, unmasked ("raw") and background-masked ("fg"), with the pixel counts
    needed for coverage. Rows are appended per frame; arrays come out with .table() / .hists()."""

    def __init__(self, skin_hue, unknown_fallback):
        self.skin_hue, self.unknown_fallback = skin_hue, unknown_fallback
        self.rows = []
        self.H = {(m, v, p): [] for m in ("raw", "fg") for v in VARIANTS for p in PARTS}
        self.t_sig = 0.0
        self.t_fg = 0.0

    def add_frame(self, img, dets, bgs, key_cols):
        """img: full frame; dets: this frame's detections to measure (rows of tracks.csv); bgs: {name: Background}
        (the first one masks the stored "fg" signature; all of them are compared in mask_diff_*)."""
        H_, W_ = img.shape[:2]
        hsv_full = None
        for _, r in dets.iterrows():
            box = r[["x1", "y1", "x2", "y2"]].to_numpy(float)
            kp = r[KP].to_numpy(float).reshape(17, 3)
            x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
            x1, y1 = int(min(W_, box[2] + 1)), int(min(H_, box[3] + 1))
            row = {c: r[c] for c in key_cols}
            row.update({"box_w": box[2] - box[0], "box_h": box[3] - box[1]})
            hist = {}
            if x1 <= x0 or y1 <= y0:
                self._push(row, hist)
                continue
            t0 = time.perf_counter()
            crop = img[y0:y1, x0:x1]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            t1 = time.perf_counter()
            fgm = {}
            for i, (name, bg) in enumerate(bgs.items()):
                fg, sh, unk, de = bg.fg_crop(crop, x0, y0)
                fgm[name] = (fg, unk)
                if i == 0:
                    row["shadow_px"] = int((sh & (de > bg.fg_thresh)).sum())
                    de0, sh0 = de, sh
            t2 = time.perf_counter()
            self.t_fg += t2 - t1
            polys = part_polys(kp, box)
            masks = {}
            for p in BODY:
                row[f"{p}_kpok"] = p in polys
                if p in polys:
                    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    for poly in polys[p]:
                        cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
                    masks[p] = m.astype(bool)
            cb, hw = crown_box(kp, box)
            row["head_w"] = hw
            row["head_crown_kpok"] = cb is not None
            if cb is not None:
                m = np.zeros((y1 - y0, x1 - x0), bool)
                a, b = int(round(cb[0])) - x0, int(round(cb[1])) - y0
                c, d = int(round(cb[2])) - x0, int(round(cb[3])) - y0
                m[max(0, b):max(0, d), max(0, a):max(0, c)] = True
                masks["head_crown"] = m
            first = next(iter(fgm)) if fgm else None
            for p, m in masks.items():
                px = hsv[m]
                row[f"{p}_n_raw"] = len(px)
                if first is not None:
                    fg, unk = fgm[first]
                    row[f"{p}_n_unknown"] = int((unk & m).sum())
                    keep = fg[m]
                    row[f"{p}_n_fg"] = int(keep.sum())
                    for t in FG_SENS:  # how much would stay foreground at a lower threshold
                        row[f"{p}_n_de{t}"] = int(((de0 > t) & ~sh0)[m].sum())
                    for name, (fg2, _) in list(fgm.items())[1:]:
                        row[f"{p}_mask_diff_{name}"] = int((fg2[m] != keep).sum())
                    fallback = row[f"{p}_n_unknown"] > self.unknown_fallback * max(1, len(px))
                    row[f"{p}_fallback"] = bool(fallback)
                    px_fg = px if fallback else px[keep]
                else:
                    px_fg = None
                for mode, P in (("raw", px), ("fg", px_fg)):
                    if P is None:
                        continue
                    h, s, v = P[:, 0], P[:, 1], P[:, 2]
                    for var in VARIANTS:
                        if p == "head_crown":
                            hh, n = crown_hist(h, s, v, var, self.skin_hue)
                            row[f"crown_chroma_{mode}_{var}"] = n
                        else:
                            hh = body_hist(h, s, v, var)
                        if hh is not None:
                            hist[(mode, var, p)] = hh
                    if p != "head_crown":
                        row[f"{p}_n_{mode}_used"] = len(P)
            self.t_sig += time.perf_counter() - t2 + (t1 - t0)
            self._push(row, hist)

    def _push(self, row, hist):
        self.rows.append(row)
        for k in self.H:
            self.H[k].append(hist.get(k))

    def table(self):
        return pd.DataFrame(self.rows)

    def hists(self):
        """{(mode, variant, part): float32 array (n, L), NaN where missing}."""
        out = {}
        for (m, v, p), L in self.H.items():
            n = crown_len(v) if p == "head_crown" else body_len(v)
            a = np.full((len(L), n), np.nan, np.float32)
            for i, h in enumerate(L):
                if h is not None:
                    a[i] = h
            out[(m, v, p)] = a
        return out


def usable(T, overlap, mode, head_min_px, variant):
    """{part: bool array}: body parts as clean_parts (keypoints, >= PART_MIN_PX pixels, overlap < OVERLAP_IOU) with
    the pixels of this mode; the crown when its chromatic pixels (this variant's rule) >= head_min_px."""
    out = {}
    ok_ov = overlap < tu.OVERLAP_IOU
    for p in BODY:
        n = T.get(f"{p}_n_{mode}_used", pd.Series(0, index=T.index)).fillna(0).to_numpy()
        out[p] = T.get(f"{p}_kpok", pd.Series(False, index=T.index)).fillna(False).astype(bool).to_numpy() & (n >= PART_MIN_PX) & ok_ov
    if head_min_px is not None:
        n = T.get(f"crown_chroma_{mode}_{variant}", pd.Series(0, index=T.index)).fillna(0).to_numpy()
        out["head_crown"] = (n >= head_min_px) & ok_ov
    return out


CONFIGS = [(m, v, hm) for m in ("raw", "fg") for v in VARIANTS for hm in (None, 30, 50, 150)]


def config_name(m, v, hm):
    return f"{v}{'' if hm is None else f'+H{hm}'} {'masked' if m == 'fg' else 'unmasked'}"


def window_sigs(Hs, U, groups, mode, variant, parts):
    """Track-window signatures like tracking_utils._sig: per group (list of detection row indices), per part, the
    mean of the usable detections' histograms, renormalized. Returns {part: array (G, L) with NaN rows}."""
    out = {}
    for p in parts:
        A = Hs[(mode, variant, p)]
        u = U[p]
        G = np.full((len(groups), A.shape[1]), np.nan, np.float32)
        for gi, idx in enumerate(groups):
            idx = np.asarray(idx, int)
            if not len(idx):
                continue
            sel = idx[u[idx]]
            sel = sel[~np.isnan(A[sel, 0])] if len(sel) else sel
            if len(sel):
                h = A[sel].mean(0)
                G[gi] = h / h.sum()
        out[p] = G
    return out


def pair_dist(Sa, Sb, ia, ib):
    """Mean Bhattacharyya distance over the parts both have (as groundbased_tracker._hue_dist), vectorized over
    pairs (ia, ib index rows of Sa / Sb). NaN where no part is shared."""
    D = []
    for p in Sa:
        a, b = Sa[p][ia], Sb[p][ib]
        bc = np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None)).sum(1)
        d = np.sqrt(np.clip(1.0 - bc, 0, None))
        d[np.isnan(a[:, 0]) | np.isnan(b[:, 0])] = np.nan
        D.append(d)
    D = np.vstack(D)
    with np.errstate(all="ignore"):
        n = (~np.isnan(D)).sum(0)
        return np.where(n > 0, np.nansum(D, 0) / np.maximum(n, 1), np.nan)


def auc(same, diff):
    """Chance that a different-person pair is farther apart than a same-person pair (0.5 = no separation)."""
    same, diff = np.asarray(same, float), np.asarray(diff, float)
    same, diff = same[np.isfinite(same)], diff[np.isfinite(diff)]
    if not len(same) or not len(diff):
        return np.nan
    r = pd.Series(np.r_[same, diff]).rank().to_numpy()
    return (r[len(same):].sum() - len(diff) * (len(diff) + 1) / 2) / (len(same) * len(diff))


# ------------------------------------------------------------------ ground truth
def read_cvat(path, frames):
    """CVAT for video 1.1 -> one row per visible box: task frame, clip frame, gt_id, box."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("annotations.xml"))
    rows = []
    for t in root.findall("track"):
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            rows.append({"task_frame": int(b.get("frame")), "clip_frame": int(frames[int(b.get("frame"))]),
                         "gt_id": int(t.get("id")), "occluded": b.get("occluded") == "1",
                         "x1": float(b.get("xtl")), "y1": float(b.get("ytl")), "x2": float(b.get("xbr")),
                         "y2": float(b.get("ybr"))})
    return pd.DataFrame(rows)


def match_boxes(A, B, iou_min):
    """One-to-one (largest total IoU), IoU >= iou_min. Returns list of (i, j)."""
    if not len(A) or not len(B):
        return []
    m = tu.iou_matrix(np.asarray(A, float), np.asarray(B, float))
    r, c = linear_sum_assignment(-m)
    return [(i, j) for i, j in zip(r, c) if m[i, j] >= iou_min]


# ------------------------------------------------------------------ join checklists: find each case again
def parse_at(s):
    s = str(s).strip()
    m = re.match(r"(\d+):(\d+(?:\.\d+)?)", s)
    return int(m.group(1)) * 60 + float(m.group(2)) if m else np.nan


def parse_detail(d):
    d = str(d)
    out = {}
    m = re.search(r"(?:gap|hidden) (\d+(?:\.\d+)?) s", d)
    out["gap"] = float(m.group(1)) if m else np.nan
    m = re.search(r"(?:s, |hidden [\d.]+ s, )(\d+(?:\.\d+)?) m\b", d)
    out["dist"] = float(m.group(1)) if m else np.nan
    m = re.search(r"heights? (\d+) vs (\d+) px", d)
    out["h_a"], out["h_b"] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"sitter spot \(([-\d.]+), ([-\d.]+)\)", d)
    out["spot"] = (float(m.group(1)), float(m.group(2))) if m else None
    return out


def raw_track_table(tr, fps):
    """One row per raw track: first / last time, box, box height (median of first / last 5), ground point (trusted,
    held or estimated), and the detection row indices."""
    rows = []
    t = tr[tr.track_id_raw >= 0].sort_values(["track_id_raw", "frame"])
    for tid, g in t.groupby("track_id_raw"):
        gx = g.ground_x.where(g.ground_x.notna(), g.est_x).to_numpy(float)
        gy = g.ground_y.where(g.ground_y.notna(), g.est_y).to_numpy(float)
        B = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        h = B[:, 3] - B[:, 1]

        def first_ok(a, b, rev=False):
            idx = np.flatnonzero(np.isfinite(a))
            if not len(idx):
                return (np.nan, np.nan)
            i = idx[-1] if rev else idx[0]
            return (a[i], b[i])

        rows.append({"raw": tid, "track_id": int(g.track_id.iloc[-1]), "t0": g.t_s.iloc[0], "t1": g.t_s.iloc[-1],
                     "box0": B[0], "box1": B[-1], "h0": float(np.median(h[:5])), "h1": float(np.median(h[-5:])),
                     "p0": first_ok(gx, gy), "p1": first_ok(gx, gy, rev=True), "n": len(g)})
    return pd.DataFrame(rows).set_index("raw")


MAX_FIT_ERROR = 3.0  # locate_join: largest accepted fit error (about 3 tolerances off in all)
MIN_FIT_MARGIN = 0.3  # ... and the runner-up must fit at least this much worse


def locate_join(row, RT, joins, possible):
    """Find a checklist join (A ends at `at`, B starts gap later) in the current run: first among the made joins, then
    the possible links, then any raw-track pair, by end time, gap, distance and box heights. Returns a dict or None."""
    at, d = parse_at(row["at"]), parse_detail(row["detail"])
    if not np.isfinite(at) or not np.isfinite(d["gap"]):
        return None

    def score(t_end, t_start, dist=np.nan, ha=np.nan, hb=np.nan):
        e = abs(t_end - at) / 0.15 + abs((t_start - t_end) - d["gap"]) / 0.3
        if np.isfinite(d["dist"]) and np.isfinite(dist):
            e += abs(dist - d["dist"]) / 0.15
        if np.isfinite(d["h_a"]) and np.isfinite(ha):
            e += abs(ha - d["h_a"]) / 8 + abs(hb - d["h_b"]) / 8
        return e

    cands = []
    for src, J, a_col, b_col in (("join", joins, "from_raw", "to_raw"), ("possible", possible, "from_raw", "to_raw")):
        if J is None or not len(J):
            continue
        near = J[(J.t_end - at).abs() <= 0.3]
        for _, j in near.iterrows():
            a, b = int(j[a_col]), int(j[b_col])
            ha = RT.h1.get(a, np.nan)
            hb = RT.h0.get(b, np.nan)
            e = score(j.t_end, j.t_start, j.get("dist_m", np.nan), ha, hb)
            cands.append((e, src, a, b, j.t_end, j.t_start, j.get("reason", j.get("obstruction", "")), j.get("hue_distance", np.nan)))
    A = RT[(RT.t1 - at).abs() <= 0.3]
    for a, ra in A.iterrows():
        B = RT[((RT.t0 - ra.t1) - d["gap"]).abs() <= 0.45]
        for b, rb in B.iterrows():
            if b == a:
                continue
            dist = np.hypot(ra.p1[0] - rb.p0[0], ra.p1[1] - rb.p0[1])
            e = score(ra.t1, rb.t0, dist, ra.h1, rb.h0)
            if not np.isfinite(d["dist"]) and not np.isfinite(d["h_a"]):  # image-only: the boxes must overlap
                if tu.iou_matrix(ra.box1[None], rb.box0[None])[0, 0] < 0.2:
                    continue
                e += (1 - tu.iou_matrix(ra.box1[None], rb.box0[None])[0, 0])
            cands.append((e + 0.5, "raw pair", a, b, ra.t1, rb.t0, "", np.nan))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    e, src, a, b, t_end, t_start, reason, hue = cands[0]
    second = next((c[0] for c in cands[1:] if (c[2], c[3]) != (a, b)), np.inf)
    if e > MAX_FIT_ERROR or second - e < MIN_FIT_MARGIN:  # a poor fit, or two candidates fit about as well: not used
        return {"found_in": "not found" if e > MAX_FIT_ERROR else "ambiguous", "fit_error": round(e, 2),
                "runner_up_error": round(second, 2) if np.isfinite(second) else np.nan}
    return {"a_raw": a, "b_raw": b, "t_end": float(t_end), "t_start": float(t_start), "found_in": src,
            "now": reason if isinstance(reason, str) else "", "hue_now": hue, "fit_error": round(e, 2),
            "runner_up_error": round(second, 2) if np.isfinite(second) else np.nan}


def locate_unresolved(row, RT, spot, reach_m=1.5, look_s=30.0):
    """Unresolved sitter-spot cases (old track ids only): A = the raw track nearest the spot that ends nearest `at`;
    B = the next raw track starting near the spot within look_s (refused), or the other raw track there at `at`
    (overlap)."""
    at = parse_at(row["at"])
    sx, sy = spot

    def near(p):
        return np.isfinite(p[0]) and math.hypot(p[0] - sx, p[1] - sy) <= reach_m

    if "overlap" in row["kind"]:
        alive = RT[(RT.t0 <= at + 0.3) & (RT.t1 >= at - 0.3)]
        alive = alive[np.array([near(p0) or near(p1) for p0, p1 in zip(alive.p0, alive.p1)], bool)]
        if len(alive) < 2:
            return None
        two = alive.sort_values("n", ascending=False).index[:2]
        return {"a_raw": int(two[0]), "b_raw": int(two[1]), "t_end": at, "t_start": at, "found_in": "spot (overlap)",
                "now": "", "hue_now": np.nan, "fit_error": np.nan, "runner_up_error": np.nan}
    A = RT[((RT.t1 - at).abs() <= 1.0).to_numpy() & np.array([near(p) for p in RT.p1], bool)]
    if not len(A):
        return None
    a = (A.t1 - at).abs().idxmin()
    B = RT[((RT.t0 > RT.t1[a]) & (RT.t0 <= RT.t1[a] + look_s)).to_numpy() & np.array([near(p) for p in RT.p0], bool)]
    if not len(B):
        return None
    b = B.t0.idxmin()
    return {"a_raw": int(a), "b_raw": int(b), "t_end": float(RT.t1[a]), "t_start": float(RT.t0[b]),
            "found_in": "spot (refused)", "now": "", "hue_now": np.nan, "fit_error": np.nan, "runner_up_error": np.nan}


# ------------------------------------------------------------------ expected person height (miss flags)
def expected_height_px(cam, hmap, foot_px, frame_h):
    """Standing height in pixels of a person whose feet are at foot_px: the height map's shoulder height there
    (camera-wide median if none) / SHOULDER_SHARE, found by walking up the image column until the camera ray passes
    that height above the ground point."""
    g = cam.to_ground(np.asarray(foot_px, float)[None])[0]
    if not np.isfinite(g).all():
        return np.nan, np.nan
    ref = hmap.lookup(g[0], g[1])[0] if hmap is not None else 1.39
    stature = ref / SHOULDER_SHARE
    ys = np.arange(foot_px[1], max(0, foot_px[1] - frame_h), -2.0)
    px = np.c_[np.full(len(ys), foot_px[0]), ys]
    z = cam.point_height(px, np.repeat(g[None], len(ys), 0))
    hit = np.flatnonzero(z >= stature)
    return (float(foot_px[1] - ys[hit[0]]) if len(hit) else np.nan), stature


def md_table(df, floatfmt=3):
    if df is None or not len(df):
        return "(none)"
    cols = list(df.columns)

    def f(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            return f"{v:.{floatfmt}g}" if abs(v) < 1000 else f"{v:.0f}"
        return str(v)

    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ one pass over a clip's needed frames
def process_frames(dec, path, tr, jobs, bgs_for, store, key_cols, dilate=0.10, flagger=None, occ_free_min=0.2):
    """Decode each frame in jobs once and do everything that needs its pixels:
    jobs = {frame: {"sig": tr row indices to measure, "occ": [(case key, box, own raw id)], "flag": bool}}.
    bgs_for(frame) -> {name: Background} (the first one is the mask). Returns (occupancy rows, flag rows)."""
    occ, flags = [], []
    by_frame = tr.groupby("frame").indices
    for f, img in dec.frames(path, sorted(jobs)):
        job = jobs[f]
        bgs = bgs_for(f)
        here = tr.iloc[by_frame.get(f, [])]
        if len(job.get("sig", [])):
            store.add_frame(img, tr.loc[job["sig"]], bgs, key_cols)
        bg = next(iter(bgs.values()))
        for key, box, own in job.get("occ", []):
            occ.append({"case": key, "frame": f, **occupancy(img, box, here[here.track_id_raw != own], bg, occ_free_min)})
        if job.get("flag") and flagger is not None:
            flags.extend(flagger(f, img, here, bg))
    return occ, flags


def occupancy(img, box, others, bg, free_min=0.2):
    """Foreground share inside a box: of all its pixels (occ_raw) and of the pixels no other detection covers
    (occ_free; NaN when less than free_min of the box is uncovered = 'covered', no evidence)."""
    H, W = img.shape[:2]
    x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
    x1, y1 = int(min(W, box[2] + 1)), int(min(H, box[3] + 1))
    if x1 <= x0 or y1 <= y0:
        return {"occ_raw": np.nan, "occ_free": np.nan, "free_share": 0.0, "unknown_share": np.nan}
    fg, _, unk, _ = bg.fg_crop(img[y0:y1, x0:x1], x0, y0)
    cov = np.zeros(fg.shape, bool)
    for b in others[["x1", "y1", "x2", "y2"]].to_numpy(float):
        a, c = int(max(0, b[0] - x0)), int(min(x1 - x0, b[2] - x0 + 1))
        d, e = int(max(0, b[1] - y0)), int(min(y1 - y0, b[3] - y0 + 1))
        if c > a and e > d:
            cov[d:e, a:c] = True
    free = ~cov & ~unk
    fs = free.mean()
    return {"occ_raw": float(fg[~unk].mean()) if (~unk).any() else np.nan,
            "occ_free": float(fg[free].mean()) if fs >= free_min else np.nan,
            "free_share": float(fs), "unknown_share": float(unk.mean())}


class MissFlagger:
    """Possible misses (flags only, rule 1): foreground blobs in the study area that no detection box covers and whose
    size fits a person at that spot (height map). Keeps a small thumbnail of each for the review sheet."""

    def __init__(self, cam, hmap, area, frame_size, dilate, blob_h, blob_w, min_px, thumb=160, clip_id=""):
        self.cam, self.hmap, self.area, self.dilate = cam, hmap, area, dilate
        self.W, self.H = frame_size
        self.blob_h, self.blob_w, self.min_px, self.thumb, self.clip_id = blob_h, blob_w, min_px, thumb, clip_id
        self.thumbs = {}
        self.n = 0
        self.t = 0.0

    def __call__(self, f, img, here, bg):
        t0 = time.perf_counter()
        fg, unk = bg.fg_small(img)
        s = bg.scale
        keep = fg & ~unk
        for b in here[["x1", "y1", "x2", "y2"]].to_numpy(float):
            h = b[3] - b[1]
            a, c = int(max(0, (b[0] - self.dilate * h) * s)), int(min(keep.shape[1], (b[2] + self.dilate * h) * s + 1))
            d, e = int(max(0, (b[1] - self.dilate * h) * s)), int(min(keep.shape[0], (b[3] + self.dilate * h) * s + 1))
            keep[d:e, a:c] = False
        m = keep.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        out = []
        for k in range(1, n):
            x, y, w, h, area = st[k]
            X0, Y0, X1, Y1 = x / s, y / s, (x + w) / s, (y + h) / s
            if area / (s * s) < self.min_px:
                continue
            foot = ((X0 + X1) / 2, Y1)
            if not self.area.contains_point(foot):
                continue
            eh, stature = expected_height_px(self.cam, self.hmap, foot, self.H)
            if not np.isfinite(eh) or eh <= 0:
                continue
            bh, bw = Y1 - Y0, X1 - X0
            fill = area / max(1, w * h)
            if not (self.blob_h[0] * eh <= bh <= self.blob_h[1] * eh and self.blob_w[0] * eh <= bw <= self.blob_w[1] * eh
                    and fill >= 0.25):
                continue
            self.n += 1
            fid = f"{self.clip_id[-4:]}_{f}_{k}"
            out.append({"flag_id": fid, "clip_id": self.clip_id, "frame": f, "x1": X0, "y1": Y0, "x2": X1, "y2": Y1,
                        "blob_px": int(area / (s * s)), "fill": round(float(fill), 2), "expected_h_px": round(eh, 1),
                        "h_ratio": round(bh / eh, 2), "band": str(band_of(Y1, self.H))})
            # thumbnail with the blob outline (review sheet only)
            pad = 0.4 * bh
            a, b_ = int(max(0, X0 - pad)), int(max(0, Y0 - pad))
            c, d = int(min(self.W, X1 + pad)), int(min(self.H, Y1 + pad))
            crop = img[b_:d, a:c].copy()
            cm = cv2.resize((lab == k).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)[b_:d, a:c]
            cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, cnts, -1, (0, 0, 255), max(1, int(crop.shape[0] / 120)))
            sc = self.thumb / max(crop.shape[:2])
            self.thumbs[fid] = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        self.t += time.perf_counter() - t0
        return out


# ------------------------------------------------------------------ part A: same / different person pairs
def gt_detection_matches(gt, tr, iou_min):
    """GT boxes matched one-to-one to 4.0 detections at the same frame. Returns rows: gt_id, frame, tr_idx."""
    rows = []
    by = tr.groupby("frame").indices
    for f, g in gt.groupby("clip_frame"):
        if f not in by:
            continue
        d = tr.iloc[by[f]]
        for i, j in match_boxes(g[["x1", "y1", "x2", "y2"]].to_numpy(float), d[["x1", "y1", "x2", "y2"]].to_numpy(float), iou_min):
            rows.append({"gt_id": int(g.gt_id.iloc[i]), "frame": int(f), "tr_idx": d.index[j]})
    return pd.DataFrame(rows)


def build_pairs(M, same_dt, diff_dt, diff_m, max_same=40000, seed=0):
    """Same-person pairs (one GT person, same_dt[0]-same_dt[1] s apart) and hard different-person pairs (two GT
    people within diff_m on the ground, within diff_dt s). M: one row per matched GT box with t, gx, gy, foot_y,
    win (set of signature rows). Pairs whose windows share a detection are dropped."""
    t = M.t.to_numpy()
    g = M.gt_id.to_numpy()
    gx, gy = M.gx.to_numpy(), M.gy.to_numpy()
    I, J = np.triu_indices(len(M), 1)
    dt = np.abs(t[I] - t[J])
    same = (g[I] == g[J]) & (dt >= same_dt[0]) & (dt <= same_dt[1])
    dd = np.hypot(gx[I] - gx[J], gy[I] - gy[J])
    diff = (g[I] != g[J]) & (dt <= diff_dt) & (dd <= diff_m)
    rng = np.random.default_rng(seed)
    si = np.flatnonzero(same)
    if len(si) > max_same:
        si = np.sort(rng.choice(si, max_same, replace=False))
    di = np.flatnonzero(diff)
    P = pd.DataFrame({"i": np.r_[I[si], I[di]], "j": np.r_[J[si], J[di]], "same": np.r_[np.ones(len(si), bool), np.zeros(len(di), bool)]})
    W = M.win.to_numpy()
    shared = np.array([bool(W[a] & W[b]) for a, b in zip(P.i, P.j)], bool)
    P = P[~shared].reset_index(drop=True)
    P["dt"] = np.abs(t[P.i] - t[P.j])
    P["dist_m"] = np.hypot(gx[P.i] - gx[P.j], gy[P.i] - gy[P.j])
    P["gt_a"], P["gt_b"] = g[P.i], g[P.j]
    P["foot_y"] = (M.foot_y.to_numpy()[P.i] + M.foot_y.to_numpy()[P.j]) / 2
    return P


def wauc(same, ws, diff, wd):
    """Weighted AUC (different farther than same; ties half)."""
    ok_s, ok_d = np.isfinite(same), np.isfinite(diff)
    same, ws, diff, wd = same[ok_s], ws[ok_s], diff[ok_d], wd[ok_d]
    if not len(same) or not len(diff) or ws.sum() == 0 or wd.sum() == 0:
        return np.nan
    v = np.r_[same, diff]
    w = np.r_[ws, wd]
    is_d = np.r_[np.zeros(len(same), bool), np.ones(len(diff), bool)]
    o = np.argsort(v, kind="stable")
    v, w, is_d = v[o], w[o], is_d[o]
    # for each diff value: weight of same values below it + half the tied ones
    cs = np.cumsum(np.where(~is_d, w, 0.0))
    uniq, first = np.unique(v, return_index=True)
    last = np.r_[first[1:], len(v)] - 1
    below = np.r_[0.0, cs][first]  # same weight strictly below each unique value
    tie_same = cs[last] - below
    pos = np.searchsorted(uniq, v[is_d])
    num = (w[is_d] * (below[pos] + 0.5 * tie_same[pos])).sum()
    return num / (ws.sum() * wd.sum())


def boot_auc(P, d, people, n_boot, seed=0):
    """95% range of the AUC with GT people resampled (pairs of the same people are not independent)."""
    rng = np.random.default_rng(seed)
    a, b = P.gt_a.to_numpy(), P.gt_b.to_numpy()
    s = P.same.to_numpy()
    idx = {p: k for k, p in enumerate(people)}
    ia, ib = np.array([idx[x] for x in a]), np.array([idx[x] for x in b])
    out = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float)
        w = np.where(s, c[ia], c[ia] * c[ib])
        out.append(wauc(d[s], w[s], d[~s], w[~s]))
    return tuple(np.nanpercentile(out, [2.5, 97.5])) if np.isfinite(out).any() else (np.nan, np.nan)


# ------------------------------------------------------------------ part B: the join checklists
PAIR_KINDS = ("stop", "same_spot", "estimated", "loose_hue", "guard", "passes only")


def verdict(v):
    v = str(v).strip().lower()
    if v.startswith("correct") or v in ("same person", "same people"):
        return "same"
    if v.startswith(("wrong", "incorrect", "different")):
        return "different"
    return ""


def load_checklists(checks_dir):
    rows = []
    for p in sorted(Path(checks_dir).glob("join_check_*/checklist.csv")):
        c = pd.read_csv(p, dtype=str).fillna("")
        if "correct" not in c.columns:
            continue
        c["check"] = p.parent.name
        rows.append(c)
    C = pd.concat(rows, ignore_index=True)
    C["kind"] = C.kind.str.strip()
    C["verdict"] = C.correct.map(verdict)
    return C


def case_role(kind):
    k = kind.lower()
    if k.startswith("unresolved"):
        return "unresolved"
    if k in ("held", "heldtrack"):
        return "held"
    if k.startswith(("regression", "link", "swap gate", "suppressed", "g9", "g10")):
        return "not re-scored"
    if any(x in k for x in PAIR_KINDS):
        return "join"
    return "not re-scored"


def same_spot_kind(kind, now):
    s = f"{kind} {now}".lower()
    return "same_spot" in s or "same spot" in s


def held_runs(tr, raw, merge_s=3.0):
    """position_held stretches of one raw track, joined over breaks up to merge_s: list of (t0, t1, n held)."""
    g = tr[tr.track_id_raw == raw].sort_values("t_s")
    t = g.t_s.to_numpy()[g.position_held.fillna(False).astype(bool).to_numpy()]
    if not len(t):
        return []
    cut = np.flatnonzero(np.diff(t) > merge_s)
    starts, ends = np.r_[0, cut + 1], np.r_[cut, len(t) - 1]
    return [(t[a], t[b], b - a + 1) for a, b in zip(starts, ends)]


def locate_held(row, tr, RT):
    """A held case (`at` = where the hold starts, 'held N s'): the raw track with a held stretch starting nearest `at`
    whose length is nearest N."""
    at = parse_at(row["at"])
    m = re.search(r"held (\d+) s", str(row["detail"]))
    want = float(m.group(1)) if m else np.nan
    best = None
    for raw in RT[(RT.t0 <= at + 2) & (RT.t1 >= at - 2)].index:
        for t0, t1, n in held_runs(tr, raw):
            e = abs(t0 - at) + (abs((t1 - t0) - want) / 10 if np.isfinite(want) else 0)
            if abs(t0 - at) <= 3 and (best is None or e < best[0]):
                best = (e, raw, t0, t1)
    if best is None:
        return None
    return {"a_raw": int(best[1]), "b_raw": -1, "t_end": float(best[2]), "t_start": float(best[3]),
            "found_in": "held stretch", "now": "held", "hue_now": np.nan, "fit_error": round(best[0], 2),
            "runner_up_error": np.nan}
