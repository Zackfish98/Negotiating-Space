"""Helpers for Asking Questions/notebooks/what_the_pipeline_keeps/what_the_pipeline_keeps.ipynb:
a side-by-side before/after of what 4.0 keeps of a person (camera footage | keypoints + 3 colour summaries).

An exception to Asking Questions' rules (stated in the notebook and its card): this question is about the step
before 8.0's tables, so it reads 4.0's <clip>_tracks.csv / _hue.csv.gz and the footage.

Privacy: camera frames are only ever held in memory. Heads are blurred (HEAD_BLUR) right after a frame is read,
before anything is drawn, shown or saved. The right ("kept") panel is drawn from 4.0's numbers alone.

Reuses, never re-derives: tracking_utils (HUE_BINS, GRAY_EDGES, PARTS, HUE_COLS, KP_COLS, SKELETON, part_polys,
KP_MIN, PART_MIN_PX), homography_utils (distort_points, transform), project_config (load_config, clip_path,
load_calibration). Edits none of them.
"""
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "project_config.py").exists())
for p in (ROOT, ROOT / "Detection" / "processing", ROOT / "Detection" / "calibration"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import tracking_utils as tu  # noqa: E402
import homography_utils as hu  # noqa: E402
from project_config import load_calibration, load_config, clip_path  # noqa: E402

COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle"]
LEG_PART = {(11, 13): "upper_legs", (12, 14): "upper_legs", (13, 15): "lower_legs", (14, 16): "lower_legs"}
TORSO = (5, 6, 12, 11)
BG = (16, 16, 16)  # right panel background (RGB)
WHITE = (235, 235, 235)


# ------------------------------------------------------------------ inputs
def manifest_row(clip_id):
    for r in csv.DictReader(open(ROOT / "Data" / "footage_manifest.csv")):
        if r["clip_id"] == clip_id:
            return r
    raise SystemExit(f"{clip_id} not in Data/footage_manifest.csv")


def usable_range(row):
    a = float(row["usable_start_s"]) if row.get("usable_start_s") else 0.0
    b = float(row["usable_end_s"]) if row.get("usable_end_s") else float(row["duration_s"])
    return a, b


def load_4_0(cfg, clip_id):
    """4.0's tracks.csv and _hue.csv.gz for one clip (paths from load_config's detections_dir)."""
    d = cfg["detections_dir"]
    tr = pd.read_csv(d / f"{clip_id}_tracks.csv", low_memory=False)
    hue = pd.read_csv(d / f"{clip_id}_hue.csv.gz")
    return tr, hue, d / f"{clip_id}_tracks.csv", d / f"{clip_id}_hue.csv.gz"


def find_clip(cfg, clip_id):
    """(path or None, message). None when the footage drive isn't connected: the right panel still works."""
    try:
        _, p = clip_path(cfg, clip_id)
        return p, f"footage: {p}"
    except SystemExit as e:
        return None, f"footage not found ({e}): building the right panel from the CSVs alone; the left panel is skipped"


# ------------------------------------------------------------------ focus: the A-B bench
def ground_to_raw(xy, calib):
    """Ground meters -> raw video pixels (inverse of homography_utils.apply_homography at the fitted size)."""
    und = hu.transform(np.asarray(xy, float).reshape(-1, 2), np.linalg.inv(calib["H"]))
    lens = calib.get("lens") or {}
    return hu.distort_points(und, lens) if lens.get("D") is not None else und


def seg_dist(P, a, b):
    """Distance (m) from points P (n, 2) to segment a-b."""
    P, a, b = np.asarray(P, float), np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.hypot(*(P - (a + t[:, None] * d)).T)


def pick_window(tr, focus_ab, radius_m, duration_s, t_from, t_to, n_range=(3, 8), step_s=0.5,
                walk_ms=0.6, still_m=0.3, still_share=0.7):
    """Auto-pick a duration_s window inside [t_from, t_to] with n_range tracked people (median per frame) within
    radius_m of the focus segment, at least one walking (net speed >= walk_ms over >= 1.5 s near it) and at least
    one nearly still (net displacement <= still_m, present >= still_share of the window). Prefers ~5 people and
    the fastest walker. Returns (start_s, info dict) or (None, reason)."""
    t = tr[(tr.track_id >= 0) & tr.ground_x.notna()].copy()
    t["near"] = seg_dist(t[["ground_x", "ground_y"]].to_numpy(), *focus_ab) <= radius_m
    t = t[t.near & (t.t_s >= t_from) & (t.t_s <= t_to)]
    best = None
    for s in np.arange(t_from, t_to - duration_s, step_s):
        w = t[(t.t_s >= s) & (t.t_s < s + duration_s)]
        if not len(w):
            continue
        nf = w.frame.nunique()
        n = float(w.groupby("frame").track_id.nunique().median())
        if not (n_range[0] <= n <= n_range[1]):
            continue
        walkers, still = [], []
        for tid, g in w.groupby("track_id"):
            g = g.sort_values("t_s")
            span = g.t_s.iloc[-1] - g.t_s.iloc[0]
            disp = float(np.hypot(g.ground_x.iloc[-1] - g.ground_x.iloc[0], g.ground_y.iloc[-1] - g.ground_y.iloc[0]))
            if span >= 1.5 and disp / span >= walk_ms:
                walkers.append((tid, disp / span))
            if g.frame.nunique() >= still_share * nf and disp <= still_m:
                still.append(tid)
        if walkers and still:
            score = -abs(n - 5) + 0.5 * max(v for _, v in walkers)
            if best is None or score > best[0]:
                best = (score, s, {"people_near_bench_median": n, "walking": [int(i) for i, _ in walkers],
                                   "still": [int(i) for i in still], "tracks_near_bench": sorted(map(int, w.track_id.unique()))})
    if best is None:
        return None, "no window meets the rule"
    return float(best[1]), best[2]


def pick_crop(tr, calib, focus_ab, radius_m, start_s, duration_s, frame_size, aspect, pad=0.08, bench_pad_m=0.5):
    """Crop (x0, y0, x1, y1) in raw pixels around the focus: the bench itself (A-B + bench_pad_m on the ground) and
    the boxes of the tracked people within radius_m of it in the window, padded, widened to aspect (w / h), kept
    inside the frame. (The radius only picks who counts as at the bench: near the camera a 2 m ground margin
    would reach the bottom of the frame.)"""
    a, b = np.asarray(focus_ab[0], float), np.asarray(focus_ab[1], float)
    lo, hi = np.minimum(a, b) - bench_pad_m, np.maximum(a, b) + bench_pad_m
    corners = ground_to_raw([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], calib)
    w = tr[(tr.track_id >= 0) & tr.ground_x.notna() & (tr.t_s >= start_s) & (tr.t_s < start_s + duration_s)]
    w = w[seg_dist(w[["ground_x", "ground_y"]].to_numpy(), a, b) <= radius_m]
    xs = np.r_[corners[:, 0], w.x1, w.x2]
    ys = np.r_[corners[:, 1], w.y1, w.y2]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    W, H = frame_size
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
    cw, ch = x1 - x0, y1 - y0
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    cw, ch = min(cw, W), min(ch, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(round(min(max(0, cx - cw / 2), W - cw)))
    y0 = int(round(min(max(0, cy - ch / 2), H - ch)))
    return (x0, y0, int(round(x0 + cw)), int(round(y0 + ch)))


# ------------------------------------------------------------------ frames
def processed_frames(tr, start_s, duration_s, gif_fps):
    """4.0's processed frame numbers in the window, subsampled to about gif_fps. Returns (frames, step, proc_fps)."""
    fr = np.sort(tr.loc[(tr.t_s >= start_s) & (tr.t_s < start_s + duration_s), "frame"].unique())
    proc_fps = float(tr.process_fps.dropna().iloc[0])
    step = max(1, int(round(proc_fps / gif_fps)))
    return fr[::step], step, proc_fps


def read_frames(path, frames):
    """{frame: BGR image} for exactly these video frame numbers (sequential grab, retrieve only those)."""
    frames = sorted(int(f) for f in frames)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    i = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if i != frames[0]:
        raise RuntimeError(f"seek landed on frame {i}, not {frames[0]}")
    want, out = set(frames), {}
    while i <= frames[-1] and cap.grab():
        if i in want:
            ok, img = cap.retrieve()
            if ok:
                out[i] = img
        i += 1
    cap.release()
    return out


def kp_array(row):
    return row[tu.KP_COLS].to_numpy(float).reshape(17, 3)


def head_region(kp, box, kp_min, pad_frac):
    """Head rectangles to blur, and whether the box fallback stood alone ("only": no head keypoint at c >= kp_min)
    or was added to the keypoint regions ("added"). Regions, all blurred together (over-blurring is the safe side
    for a published camera panel):
      - head keypoints kp0-4 with c >= kp_min, padded by pad_frac x shoulder width (kp5-kp6; else 0.35 x box width);
      - the top 18% of the box (always: head keypoints can pass the cut and still be wrong, e.g. seen from behind);
      - around the shoulders when both pass: 1.2 x shoulder width above to 0.6 x below their midpoint, 0.9 x either
        side (a person bending toward the camera shows the head at or below the shoulder line, where YOLO's face
        keypoints and the box top both miss it)."""
    k = kp[:5][kp[:5, 2] >= kp_min]
    h, w = box[3] - box[1], box[2] - box[0]
    out = [(box[0], box[1], box[2], box[1] + 0.18 * h)]
    shoulders = min(kp[5, 2], kp[6, 2]) >= kp_min
    sh = max(np.hypot(*(kp[5, :2] - kp[6, :2])), 0.25 * w) if shoulders else 0.35 * w
    if shoulders:
        cx, cy = (kp[5, :2] + kp[6, :2]) / 2
        out.append((cx - 0.9 * sh, cy - 1.2 * sh, cx + 0.9 * sh, cy + 0.6 * sh))
    if not len(k):
        return out, "only"
    p = max(pad_frac * sh, 0.15 * w, 4)
    out.append((k[:, 0].min() - p, k[:, 1].min() - p, k[:, 0].max() + p, k[:, 1].max() + p))
    return out, "added"


def blur_heads(img, dets, kp_min, pad_frac):
    """Mosaic + blur every detected head, in place, before the frame is used for anything.
    Returns {"added": n, "only": n}: keypoint region + box top, or box top alone."""
    H, W = img.shape[:2]
    used = {"added": 0, "only": 0}
    for _, r in dets.iterrows():
        box = r[["x1", "y1", "x2", "y2"]].to_numpy(float)
        regions, how = head_region(kp_array(r), box, kp_min, pad_frac)
        used[how] += 1
        for x0, y0, x1, y1 in regions:
            x0, y0 = int(max(0, math.floor(x0))), int(max(0, math.floor(y0)))
            x1, y1 = int(min(W, math.ceil(x1))), int(min(H, math.ceil(y1)))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            roi = img[y0:y1, x0:x1]
            small = cv2.resize(roi, (max(1, (x1 - x0) // 10), max(1, (y1 - y0) // 10)), interpolation=cv2.INTER_AREA)
            mos = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            img[y0:y1, x0:x1] = cv2.GaussianBlur(mos, (0, 0), max(2, (x1 - x0) / 8))
    return used


# ------------------------------------------------------------------ hue -> colour
def bin_rgb(b):
    """RGB of hue-histogram bin b: bins 0..HUE_BINS-1 = OpenCV hue at the bin centre, full saturation, mid value;
    the 3 grey bins (tracking_utils.GRAY_EDGES: dark / mid / light) = their value range's middle grey."""
    if b < tu.HUE_BINS:
        h = (b + 0.5) * 180 / tu.HUE_BINS
        bgr = cv2.cvtColor(np.uint8([[[h, 255, 190]]]), cv2.COLOR_HSV2BGR)[0, 0]
        return tuple(int(v) for v in bgr[::-1])
    edges = (0,) + tuple(tu.GRAY_EDGES) + (255,)
    k = b - tu.HUE_BINS
    g = int((edges[k] + edges[k + 1]) / 2)
    return (max(g, 95),) * 3  # the dark bin lifted a little so it shows on the dark background


def bin_label(b):
    return f"{b}" if b < tu.HUE_BINS else ["dark", "mid", "light"][b - tu.HUE_BINS]


def part_colour(hrow, part):
    """Dominant-bin colour of a part's stored histogram, or None (plain white) when kpok is False / no row."""
    if hrow is None or not bool(hrow.get(f"{part}_kpok", False)):
        return None
    h = np.asarray([hrow[c] for c in tu.HUE_COLS[part]], float)
    if not np.isfinite(h).any() or np.nansum(h) <= 0:
        return None
    return bin_rgb(int(np.nanargmax(h)))


def track_colour(tid):
    rng = np.random.default_rng(int(tid) * 7919 + 13)
    hsv = np.uint8([[[rng.integers(0, 180), 200, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


# ------------------------------------------------------------------ drawing (RGB images)
def to_panel(xy, crop, scale):
    return (np.asarray(xy, float) - [crop[0], crop[1]]) * scale


def draw_kept(dets, hue_by_det, crop, size, kp_min, colour_by_hue, show_ids, font=None):
    """The right panel: 4.0's numbers only, on a plain dark background, in the crop's pixel coordinates."""
    W, H = size
    scale = W / (crop[2] - crop[0])
    img = np.full((H, W, 3), BG, np.uint8)
    over = img.copy()
    tags = []
    for _, r in dets.iterrows():
        kp = kp_array(r)
        box = r[["x1", "y1", "x2", "y2"]].to_numpy(float)
        if box[2] < crop[0] or box[0] > crop[2] or box[3] < crop[1] or box[1] > crop[3]:
            continue
        P = to_panel(kp[:, :2], crop, scale)
        ok = kp[:, 2] >= kp_min
        th = int(max(2, round(0.022 * (box[3] - box[1]) * scale)))
        hrow = hue_by_det.get(int(r.det))
        tid = int(r.track_id)
        base = WHITE if colour_by_hue or tid < 0 else track_colour(tid)
        col = {p: (part_colour(hrow, p) if colour_by_hue else None) or base for p in tu.PARTS}
        if all(ok[list(TORSO)]):
            poly = np.round(P[list(TORSO)] * 16).astype(np.int32)
            cv2.fillPoly(over, [poly], col["torso"], cv2.LINE_AA, shift=4)
            cv2.polylines(img, [poly], True, col["torso"], max(1, th // 2), cv2.LINE_AA, shift=4)
        for a, b in tu.SKELETON:
            if ok[a] and ok[b]:
                c = col[LEG_PART[(a, b)]] if (a, b) in LEG_PART else base
                w = th + 2 if (a, b) in LEG_PART else th
                cv2.line(img, tuple(np.round(P[a] * 16).astype(int)), tuple(np.round(P[b] * 16).astype(int)), c, w,
                         cv2.LINE_AA, shift=4)
        for k in np.flatnonzero(ok):
            r_ = max(2, th) if k >= 5 else max(1, th - 1)
            cv2.circle(img, tuple(np.round(P[k] * 16).astype(int)), r_ * 16, base, -1, cv2.LINE_AA, shift=4)
        fx, fy = to_panel([r.foot_x, r.foot_y], crop, scale)
        cv2.circle(img, (int(round(fx)), int(round(fy))), max(3, th + 1), (255, 214, 0), -1, cv2.LINE_AA)
        if show_ids and tid >= 0:
            tags.append((int(round(to_panel([box[0], box[1]], crop, scale)[0])),
                         int(round(to_panel([box[0], box[1]], crop, scale)[1])) - 2, str(tid)))
    return _blend_fill(img, over), tags


def _blend_fill(img, over, alpha=0.55):
    """Blend the filled torsos (over) into img where over differs from the background."""
    m = np.any(over != np.array(BG, np.uint8), axis=2)
    out = img.copy()
    out[m] = (alpha * over[m] + (1 - alpha) * img[m]).astype(np.uint8)
    lines = np.any(img != np.array(BG, np.uint8), axis=2)
    out[lines] = img[lines]
    return out


def camera_panel(img_bgr, crop, size):
    x0, y0, x1, y1 = crop
    return cv2.cvtColor(cv2.resize(img_bgr[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def load_font(px):
    """A TrueType font that has the arrow glyph (→); PIL's default otherwise."""
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/SFNS.ttf",
              "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "DejaVuSans.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(f, px)
        except OSError:
            continue
        if font.getmask("→").getbbox() != font.getmask("\uffff").getbbox():
            return font
    return ImageFont.load_default()


def compose(left, right, tags, t_s, caption_h, labels, divider=2):
    """[left | divider | right] over a caption strip. left may be None (no footage): then only the right panel.
    Returns a PIL image."""
    from PIL import Image, ImageDraw
    H, W = right.shape[:2]
    panels = [p for p in (left, right) if p is not None]
    total_w = W * len(panels) + divider * (len(panels) - 1)
    canvas = Image.new("RGB", (total_w, H + caption_h), (250, 250, 250))
    x = 0
    for k, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (x, 0))
        x += W + divider
    d = ImageDraw.Draw(canvas)
    if len(panels) == 2:
        d.rectangle([W, 0, W + divider - 1, H], fill=(250, 250, 250))
    f_lab, f_tag, f_cap = load_font(max(11, H // 34)), load_font(max(10, H // 42)), load_font(max(11, caption_h // 3))
    xr = (W + divider) if len(panels) == 2 else 0
    for tx, ty, s in tags:
        d.text((xr + tx, ty), s, fill=(255, 214, 0), font=f_tag, anchor="ld")
    for k, lab in enumerate(labels[-len(panels):]):
        x0 = k * (W + divider)
        bb = d.textbbox((x0 + 8, 8), lab, font=f_lab)
        d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
        d.text((x0 + 8, 8), lab, fill=(255, 255, 255), font=f_lab)
    cy = H + caption_h // 2
    d.text((10, cy), f"t = {t_s:.1f} s", fill=(20, 20, 20), font=f_cap, anchor="lm")
    if len(panels) == 2:
        txt = "4.0 detect: pixels → numbers"
        tw = d.textlength(txt, font=f_cap)
        mid = W + divider // 2
        d.text((mid - tw / 2, cy - 1), txt, fill=(20, 20, 20), font=f_cap, anchor="lm")
        ay = cy + caption_h // 3
        d.line([mid - tw / 2, ay, mid + tw / 2, ay], fill=(20, 20, 20), width=2)
        d.polygon([(mid + tw / 2 + 8, ay), (mid + tw / 2 - 2, ay - 5), (mid + tw / 2 - 2, ay + 5)], fill=(20, 20, 20))
    else:
        d.text((total_w - 10, cy), "4.0's numbers only: no camera pixels", fill=(20, 20, 20), font=f_cap, anchor="rm")
    return canvas


# ------------------------------------------------------------------ saving
def save_gif(frames_pil, path, frame_ms):
    """Looping GIF, one adaptive palette per frame."""
    q = [f.convert("RGB").quantize(colors=256, method=2, dither=0) for f in frames_pil]
    q[0].save(path, save_all=True, append_images=q[1:], duration=frame_ms, loop=0, optimize=True, disposal=1)
    return Path(path).stat().st_size


def save_mp4(frames_pil, path, fps):
    """MP4 for slides: H.264 (avc1) if this OpenCV build can write it, else mp4v. Returns the codec used."""
    W, H = frames_pil[0].size
    W2, H2 = W - W % 2, H - H % 2
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (W2, H2))
        if vw.isOpened():
            for f in frames_pil:
                vw.write(cv2.cvtColor(np.asarray(f)[:H2, :W2], cv2.COLOR_RGB2BGR))
            vw.release()
            if Path(path).exists() and Path(path).stat().st_size > 0:
                return codec
    raise RuntimeError("OpenCV could not write an MP4 here")


# ------------------------------------------------------------------ where camera pixels are read
PIXEL_RE = re.compile(r"cv2\.VideoCapture|cv2\.imread|VideoWriter")
SKIP = ("legacy_wildtrack", "_to_delete", "/vendor/", ".ipynb_checkpoints", "/checkpoint/")
# (path regex, enclosing function regex or None, line-context regex or None) -> group, what it reads. First match wins.
RULES = [
    (r"4\.0_process_footage\.py", r"process_clip", r"check_frames|for f in check", "visual review", "4.0's check images (re-opens frames to draw on)"),
    (r"4\.0_process_footage\.py", r"process_clip", None, "measurement", "4.0: frame count and size of the clip"),
    (r"4\.0_process_footage\.py", r"detect_clip|measure_hue", None, "measurement", "4.0: the detector and the clothing hue (pixels -> numbers)"),
    (r"Detection/calibration/(2\.|3\.)", None, None, "calibration", "a frame of the empty site for picking points / drawing"),
    (r"Detection/calibration/plan_maps\.py", None, None, "calibration", "the calibration reference frame (scene map)"),
    (r"Detection/features/body_geometry\.py", r"image_height", None, "calibration", "one WILDTRACK frame file's height only"),
    (r"4\.3_|5\.1_|9\.2_|4\.1_", None, None, "visual review", "re-opens the footage so a person can look"),
    (r"^Test/", None, None, "tests (not the pipeline)", "test notebooks"),
    (r"^Asking Questions/notebooks/what_the_pipeline_keeps/", None, None, "this question", "this notebook's before/after"),
]


def pixel_readers(root=ROOT):
    """Every line calling cv2.VideoCapture / cv2.imread / VideoWriter in .py / .ipynb files outside legacy_wildtrack/
    and _to_delete/, grouped by RULES (unknown = 'unclassified: look at it')."""
    import json
    rows = []
    for p in sorted(list(root.rglob("*.py")) + list(root.rglob("*.ipynb"))):
        rel = p.relative_to(root).as_posix()
        if any(s in "/" + rel for s in SKIP):
            continue
        try:
            if p.suffix == ".ipynb":
                nb = json.load(open(p))
                lines = [l for c in nb.get("cells", []) if c.get("cell_type") == "code" for l in "".join(c["source"]).splitlines()]
            else:
                lines = p.read_text(errors="ignore").splitlines()
        except Exception:
            continue
        func = None
        for i, line in enumerate(lines, 1):
            m = re.match(r"\s*def (\w+)", line)
            if m and not line.startswith(" " * 8):
                func = m.group(1)
            if not PIXEL_RE.search(line) or line.strip().startswith(("#", '"', "'")) or "PIXEL_RE" in line or "re.compile" in line:
                continue
            ctx = "\n".join(lines[max(0, i - 8):i + 2])
            group, what = "unclassified: look at it", ""
            for pr, fr, cr, g, w in RULES:
                if re.search(pr, rel) and (fr is None or (func and re.search(fr, func))) and (cr is None or re.search(cr, ctx)):
                    group, what = g, w
                    break
            rows.append({"group": group, "file": rel, "line": i if p.suffix == ".py" else "", "function": func or "",
                         "call": PIXEL_RE.search(line).group(0), "what it reads": what})
    order = ["measurement", "calibration", "visual review", "tests (not the pipeline)", "this question", "unclassified: look at it"]
    df = pd.DataFrame(rows)
    df["_o"] = df.group.map({g: k for k, g in enumerate(order)})
    return df.sort_values(["_o", "file", "line"]).drop(columns="_o").reset_index(drop=True)


def step_of(rel):
    m = re.search(r"/(\d+)\.(\d+)_", "/" + rel)
    return float(f"{m.group(1)}.{m.group(2)}") if m else None
