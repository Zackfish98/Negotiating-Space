"""Helpers for 01_ground_underlay.ipynb: a camera-derived ground image of the site plan, used as
a base map under the behavioral map (02). Not pipeline step 8.x.

Unlike the rest of Asking Questions, this reads footage and calibration (the drive must be
connected), and every image it makes comes from footage: they all go in the question folder's
local/ (git-ignored). Only numbers (coverage CSV, dated report) are committed.

Pixel spaces:
  raw          frame as recorded (detections, obstructions_px.json)
  undistorted  calib["lens"]["new_K"] space at fitted_image_size; calib["H"] maps these to ground meters
  plan         the shared plan raster: pixel (c, r) centre = S @ (c, r, 1), y flipped (north up)

Changes no shared code: reads homography_utils / plan_maps / project_config only.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "project_config.py").exists())


# ================================================================== 1. median background
def day_clips(site, camera, detections_dir):
    """Manifest rows of this camera's one recording day that were processed (tracked == yes).
    If tracked clips span several dates, the date with the most recorded seconds is used."""
    rows = [r for r in csv.DictReader(open(ROOT / "Data" / "footage_manifest.csv"))
            if r["site_id"] == site and r["camera_position_id"] == camera]
    tracked = [r for r in rows if r["tracked"].strip().lower() == "yes"]
    if not tracked:
        raise SystemExit(f"{camera}: no tracked clips in the manifest")
    by_day = {}
    for r in tracked:
        by_day[r["date"]] = by_day.get(r["date"], 0) + float(r["duration_s"] or 0)
    day = max(by_day, key=by_day.get)
    skipped = [(r["clip_id"], "not tracked") for r in rows if r not in tracked]
    skipped += [(r["clip_id"], f"other day {r['date']}") for r in tracked if r["date"] != day]
    keep = []
    for r in tracked:
        if r["date"] != day:
            continue
        if not (Path(detections_dir) / f"{r['clip_id']}_tracks.csv").exists():
            skipped.append((r["clip_id"], "no _tracks.csv"))
            continue
        keep.append(r)
    return day, keep, skipped


_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*s\b")
_FROM = re.compile(r"from\s+(\d+(?:\.\d+)?)\s*s\b")


def note_spans(note, pad_s=1.0):
    """Time spans named in a manifest special_note ('13-19 s', 'from 343 s'), padded by pad_s."""
    spans = [(float(a) - pad_s, float(b) + pad_s) for a, b in _SPAN.findall(note or "")]
    spans += [(float(a) - pad_s, np.inf) for a in _FROM.findall(note or "")]
    return spans


def sample_times(row, every_s):
    """Sample times (s from clip start) inside usable_start_s..usable_end_s, outside special_note spans.
    Returns (times, n_dropped_by_note)."""
    dur = float(row["duration_s"] or 0)
    s0 = float(row["usable_start_s"]) if row["usable_start_s"].strip() else 0.0
    s1 = float(row["usable_end_s"]) if row["usable_end_s"].strip() else dur
    s1 = min(s1, dur - 0.5)
    t = np.arange(s0 + every_s / 2, s1, every_s)
    spans = note_spans(row["special_note"])
    bad = np.zeros(len(t), bool)
    for a, b in spans:
        bad |= (t >= a) & (t <= b)
    return t[~bad], int(bad.sum())


def undistort_maps(lens, size):
    """The same remap homography_utils.undistort_image uses (OpenCV fisheye, lens K, D -> new_K)."""
    return cv2.fisheye.initUndistortRectifyMap(np.asarray(lens["K"]), np.asarray(lens["D"]), np.eye(3),
                                               np.asarray(lens["new_K"]), tuple(size), cv2.CV_16SC2)


def valid_region(maps, size):
    """Undistorted pixels that come from inside the raw frame (the rest is the black border)."""
    ones = np.full((size[1], size[0]), 255, np.uint8)
    return cv2.remap(ones, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0


def load_boxes(tracks_csv):
    """(sorted unique t_s, {t_s: (n, 4) boxes x1 y1 x2 y2 in raw pixels}) from a _tracks.csv."""
    d = pd.read_csv(tracks_csv, usecols=["t_s", "x1", "y1", "x2", "y2"]).dropna()
    groups = {t: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for t, g in d.groupby("t_s")}
    return np.array(sorted(groups)), groups


def boxes_near(times, groups, t, max_dt):
    """Boxes of the tracks.csv frame nearest t, or None when none is within max_dt seconds."""
    if not len(times):
        return None
    i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    j = i - 1 if abs(times[i - 1] - t) <= abs(times[i] - t) else i
    return groups[times[j]] if abs(times[j] - t) <= max_dt else None


def people_mask_raw(boxes, size, pad):
    """Raw-pixel mask (uint8 0/1) of the person boxes, each padded by pad x its width/height per side."""
    m = np.zeros((size[1], size[0]), np.uint8)
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        a = (int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)))
        b = (int(min(size[0] - 1, x2 + pad * w)), int(min(size[1] - 1, y2 + pad * h)))
        cv2.rectangle(m, a, b, 1, thickness=-1)
    return m


def read_frame(cap, t, fps):
    """Seek to t (s) and read one frame. Returns (frame or None, actual t)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, f = cap.read()
    if not ok:
        return None, t
    return f, (cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps


def build_sample_stack(cfg, calib, clips, cache_dir, every_s, box_match_s, box_pad, clip_path_fn, log=print):
    """Step 1a: sample frames, mask people, undistort both with the same remap, and store them in
    uint8 memmaps in cache_dir (frames, plus a bit-packed 'valid' = not a person and inside the frame).
    Returns (stack dict, per-clip stats DataFrame)."""
    size = tuple(calib["fitted_image_size"])
    W, H = size
    maps = undistort_maps(calib["lens"], size)
    region = valid_region(maps, size)
    plan = []
    for r in clips:
        ts, n_note = sample_times(r, every_s)
        plan.append((r, ts, n_note))
    n_max = sum(len(ts) for _, ts, _ in plan)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cam = cfg["camera"]
    f_img = cache_dir / f"{cam}_frames_u8.mmap"
    f_val = cache_dir / f"{cam}_valid_bits.mmap"
    img = np.memmap(f_img, np.uint8, "w+", shape=(n_max, H, W, 3))
    val = np.memmap(f_val, np.uint8, "w+", shape=(n_max, H, (W + 7) // 8))
    stats, n = [], 0
    checked_remap = False
    for r, ts, n_note in plan:
        cid = r["clip_id"]
        t0 = time.time()
        times, groups = load_boxes(cfg["detections_dir"] / f"{cid}_tracks.csv")
        _, path = clip_path_fn(cfg, cid)
        cap = cv2.VideoCapture(str(path))
        fps = float(r["fps"])
        used = no_boxes = unread = 0
        person_px = []
        for t in ts:
            f, ta = read_frame(cap, t, fps)
            if f is None:
                unread += 1
                continue
            if (f.shape[1], f.shape[0]) != size:
                raise SystemExit(f"{cid}: frame {f.shape[1]}x{f.shape[0]} is not the calibration's {W}x{H}")
            bx = boxes_near(times, groups, ta, box_match_s)
            if bx is None:  # no processed frame close enough: we can't tell where people are
                no_boxes += 1
                continue
            und = cv2.remap(f, maps[0], maps[1], cv2.INTER_LINEAR)
            if not checked_remap:  # same remap as the pipeline's undistort_image
                import homography_utils as hu
                assert np.array_equal(und, hu.undistort_image(f, calib["lens"])), "remap differs from undistort_image"
                checked_remap = True
            pm = cv2.remap(people_mask_raw(bx, size, box_pad), maps[0], maps[1], cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            ok = region & ~pm
            img[n] = und
            val[n] = np.packbits(ok, axis=-1)
            person_px.append(pm[region].mean())
            n += 1
            used += 1
        cap.release()
        stats.append(dict(camera=cam, clip_id=cid, sampled=len(ts) + n_note, used=used,
                          skipped_special_note=n_note, skipped_no_boxes_within=no_boxes, skipped_unreadable=unread,
                          mean_person_share=float(np.mean(person_px)) if person_px else np.nan))
        log(f"  {cid}: {used} frames used; skipped {n_note} (special_note), {no_boxes} (no boxes within "
            f"{box_match_s} s), {unread} (unreadable)  [{time.time() - t0:.0f} s]")
    img.flush()
    val.flush()
    return dict(img=img, val=val, n=n, size=size, region=region, files=[f_img, f_val]), pd.DataFrame(stats)


def masked_median(stack, min_samples, band_rows=24, log=print):
    """Step 1b: per-pixel median over the samples, ignoring masked (person / outside-frame) samples.
    Exact: masked values are pushed to the top by a sort, then the middle valid value(s) are taken.
    Where fewer than min_samples valid samples remain, the plain median of all samples is used and
    the pixel is marked in 'fallback'. Returns (background uint8 BGR, valid count, fallback mask)."""
    img, val, n = stack["img"], stack["val"], stack["n"]
    W, H = stack["size"]
    bg = np.zeros((H, W, 3), np.uint8)
    cnt = np.zeros((H, W), np.int32)
    BIG = np.int16(32767)
    t0 = time.time()
    for r0 in range(0, H, band_rows):
        r1 = min(H, r0 + band_rows)
        v = np.asarray(img[:n, r0:r1])  # (n, b, W, 3)
        ok = np.unpackbits(np.asarray(val[:n, r0:r1]), axis=-1, count=W).astype(bool)  # (n, b, W)
        k = ok.sum(0)
        x = v.astype(np.int16)
        x[~ok] = BIG
        x.sort(axis=0)
        lo = np.clip((k - 1) // 2, 0, n - 1)[None, ..., None].repeat(3, -1)
        hi = np.clip(k // 2, 0, n - 1)[None, ..., None].repeat(3, -1)
        med = (np.take_along_axis(x, lo, 0)[0].astype(np.float32) + np.take_along_axis(x, hi, 0)[0]) / 2
        plain = np.median(v, axis=0)
        fb = k < min_samples
        med[fb] = plain[fb]
        bg[r0:r1] = np.clip(np.round(med), 0, 255).astype(np.uint8)
        cnt[r0:r1] = k
    log(f"  median of {n} frames in {time.time() - t0:.0f} s")
    fallback = (cnt < min_samples) & stack["region"]
    return bg, cnt, fallback


def drop_stack(stack):
    for k in ("img", "val"):
        stack.pop(k, None)
    for f in stack["files"]:
        Path(f).unlink(missing_ok=True)


# ================================================================== 2. ground mask
def segment(img_bgr, model_name, short_side=768, tile=768, device=None, log=print):
    """ADE20K semantic segmentation of a BGR image with a transformers model, in overlapping square
    tiles on a copy resized so its short side is short_side. Returns class probabilities (C, h, w)
    at that resized size (float32), and the model's id2label."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
    H0, W0 = img_bgr.shape[:2]
    s = short_side / min(H0, W0)
    h, w = int(round(H0 * s)), int(round(W0 * s))
    rgb = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
    mean, std = np.array(proc.image_mean, np.float32), np.array(proc.image_std, np.float32)
    x = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1).copy())[None]
    C = model.config.num_labels
    acc = torch.zeros((C, h, w))
    hits = torch.zeros((1, h, w))
    t = min(tile, h, w)
    stride = max(1, int(t * 2 / 3))
    ys = sorted({*range(0, max(1, h - t + 1), stride), h - t})
    xs = sorted({*range(0, max(1, w - t + 1), stride), w - t})
    t0 = time.time()
    with torch.no_grad():
        for y in ys:
            for x0 in xs:
                crop = x[:, :, y:y + t, x0:x0 + t].to(device)
                logits = model(pixel_values=crop).logits
                logits = F.interpolate(logits, size=(t, t), mode="bilinear", align_corners=False)
                acc[:, y:y + t, x0:x0 + t] += logits.softmax(1)[0].float().cpu()
                hits[:, y:y + t, x0:x0 + t] += 1
    log(f"  {model_name}: {len(ys) * len(xs)} tiles of {t} px at {w}x{h} on {device} [{time.time() - t0:.0f} s]")
    return (acc / hits).numpy(), {int(k): v for k, v in model.config.id2label.items()}


def obstruction_mask(calib, obstructions_json, size):
    """Undistorted-pixel mask of the hand-drawn obstruction polygons (raw pixels -> undistort_points)."""
    import homography_utils as hu

    m = np.zeros((size[1], size[0]), np.uint8)
    p = Path(obstructions_json)
    if not p.exists():
        return m > 0, 0
    d = json.load(open(p))
    fw, fh = d.get("frame_size", size)
    polys = d.get("obstructions", [])
    for o in polys:
        poly = np.array(o["polygon"], float) * [size[0] / fw, size[1] / fh]
        dense = np.vstack([np.linspace(poly[k], poly[(k + 1) % len(poly)], 30, endpoint=False) for k in range(len(poly))])
        und = hu.undistort_points(dense, calib["lens"])
        cv2.fillPoly(m, [np.round(und).astype(np.int32)], 1)
    return m > 0, len(polys)


def ground_mask(probs, ground_ids, size, region, obstr, clean_px, erode_px, drop=None, drop_dilate_px=0):
    """Keep pixels whose summed ground-class probability is > 0.5 (computed at the segmentation size,
    upsampled bilinearly), inside the frame, outside obstructions and outside `drop` (e.g. the fallback
    pixels, dilated by drop_dilate_px); open + close by clean_px; erode by erode_px.
    Returns (mask, raw label map at full size)."""
    pg = probs[list(ground_ids)].sum(0)
    pg = cv2.resize(pg, tuple(size), interpolation=cv2.INTER_LINEAR)
    labels = cv2.resize(probs.argmax(0).astype(np.uint8), tuple(size), interpolation=cv2.INTER_NEAREST)
    if drop is not None and drop.any():
        if drop_dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * drop_dilate_px + 1, 2 * drop_dilate_px + 1))
            drop = cv2.dilate(drop.astype(np.uint8), k) > 0
        obstr = obstr | drop
    m = ((pg > 0.5) & region & ~obstr).astype(np.uint8)
    if clean_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * clean_px + 1, 2 * clean_px + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m &= (region & ~obstr).astype(np.uint8)  # closing must not re-enter obstructions or the border
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    return m > 0, labels


def class_shares(labels, region, ground_ids, id2label, top=12):
    """Share of the in-frame image per predicted class, kept (ground class) or dropped."""
    v, c = np.unique(labels[region], return_counts=True)
    d = pd.DataFrame({"class_id": v, "class": [id2label[int(i)] for i in v], "share": c / c.sum()})
    d["kept_as_ground"] = d.class_id.isin(ground_ids)
    return d.sort_values("share", ascending=False).head(top).reset_index(drop=True)


def mask_check_image(bg, mask, region, obstr, fallback):
    """Background with kept ground tinted green, dropped areas greyed, obstruction outlines red,
    fallback pixels (someone stayed there all day) outlined magenta. BGR uint8."""
    grey = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = (grey * 0.45 + 140).astype(np.uint8)
    tint = (bg * 0.65 + np.array([60, 170, 40]) * 0.35).astype(np.uint8)
    out[mask] = tint[mask]
    out[~region] = 0
    for m, col in ((obstr, (40, 40, 220)), (fallback, (200, 40, 200))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, col, 3)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (40, 150, 20), 2)
    return out


# ================================================================== 3. warp to the plan
def plan_raster(extent, m_per_px):
    """Plan raster covering extent (xmin, xmax, ymin, ymax). Returns (W, H, S, imshow extent), with
    S: plan pixel (c, r, 1) -> ground (x, y, 1), pixel centres, y flipped."""
    x0, x1, y0, y1 = extent
    W, H = int(np.ceil((x1 - x0) / m_per_px)), int(np.ceil((y1 - y0) / m_per_px))
    S = np.array([[m_per_px, 0, x0 + m_per_px / 2], [0, -m_per_px, y1 - m_per_px / 2], [0, 0, 1.0]])
    return W, H, S, (x0, x0 + W * m_per_px, y1 - H * m_per_px, y1)


def to_plan_px(xy, S):
    p = np.column_stack([np.asarray(xy, float).reshape(-1, 2), np.ones(len(np.asarray(xy).reshape(-1, 2)))])
    q = p @ np.linalg.inv(S).T
    return q[:, :2] / q[:, 2:3]


def front_and_sharpness(calib, S, W, H):
    """Per plan pixel: in front of the camera (the inverse projection's w has the sign of a ground
    point the camera sees), and ground m² per undistorted image pixel = |det H| / |w|³ (Jacobian of H
    at the image point that plan pixel comes from). NaN behind the horizon."""
    import plan_maps as pm

    Hm = np.asarray(calib["H"], float)
    Hinv = np.linalg.inv(Hm)
    cam, fwd = pm._cam_fwd(calib)
    ref = cam + fwd  # the ground under the frame's bottom centre
    s_ref = np.sign((Hinv @ np.r_[ref, 1])[2])
    cc, rr = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    P = np.stack([cc.ravel(), rr.ravel(), np.ones(W * H)])
    Q = Hinv @ (S @ P)
    front = (np.sign(Q[2]) == s_ref)
    uv1 = Q / Q[2]
    w = Hm[2] @ uv1
    area = np.abs(np.linalg.det(Hm)) / np.abs(w) ** 3
    area[~front] = np.nan
    return front.reshape(H, W), area.reshape(H, W)


def warp_check(calib, S, W, H, names=None):
    """Warp a one-pixel dot at each picked point's (undistorted) pixel to the plan and compare where
    it lands with the point's surveyed ground position. Returns a DataFrame (error in m)."""
    M = np.linalg.inv(S) @ np.asarray(calib["H"], float)
    rows = []
    for n, p in (calib.get("points") or {}).items():
        if names and n not in names or p.get("pixel") is None:
            continue
        u, v = p["pixel"]
        img = np.zeros((int(calib["fitted_image_size"][1]), int(calib["fitted_image_size"][0])), np.float32)
        ui, vi = int(round(u)), int(round(v))
        img[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3] = 1.0  # a 5 px dot (survives the warp's sampling)
        wp = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)
        if wp.sum() <= 0:
            continue
        rr, cc = np.nonzero(wp)
        wgt = wp[rr, cc]
        c_, r_ = (cc * wgt).sum() / wgt.sum(), (rr * wgt).sum() / wgt.sum()
        gx, gy = (S @ np.array([c_, r_, 1.0]))[:2]
        hx, hy = to_ground(calib, [ui, vi])  # where H itself sends that pixel
        sx, sy = p["ground_xy_m"]
        rows.append(dict(point=n, warped_x=gx, warped_y=gy, surveyed_x=sx, surveyed_y=sy,
                         err_vs_H_m=float(np.hypot(gx - hx, gy - hy)),
                         err_vs_survey_m=float(np.hypot(gx - sx, gy - sy))))
    return pd.DataFrame(rows)


def to_ground(calib, uv):
    q = np.asarray(calib["H"], float) @ np.r_[np.asarray(uv, float), 1]
    return q[:2] / q[2]


def poly_mask(geom, S, W, H):
    """Plan-raster mask of a shapely (Multi)Polygon in ground meters."""
    m = np.zeros((H, W), np.uint8)
    if geom is None or geom.is_empty:
        return m > 0
    for g in getattr(geom, "geoms", [geom]):
        cv2.fillPoly(m, [np.round(to_plan_px(np.array(g.exterior.coords), S)).astype(np.int32)], 1)
        for hole in g.interiors:
            cv2.fillPoly(m, [np.round(to_plan_px(np.array(hole.coords), S)).astype(np.int32)], 0)
    return m > 0


def warp_layer(calib, bg, gmask, fallback, S, W, H, max_range_m):
    """One camera on the plan raster. Returns dict(rgb, ground, view, cov, sharp, fallback, dist):
    cov = ground (warped mask) & in view (view_polygon <= max_range_m) & within range & in front."""
    import plan_maps as pm

    M = np.linalg.inv(S) @ np.asarray(calib["H"], float)  # undistorted image pixel -> plan pixel
    rgb = cv2.warpPerspective(bg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    g = cv2.warpPerspective(gmask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    fb = cv2.warpPerspective(fallback.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    front, sharp = front_and_sharpness(calib, S, W, H)
    cc, rr = np.meshgrid(np.arange(W), np.arange(H))
    gx, gy = S[0, 0] * cc + S[0, 2], S[1, 1] * rr + S[1, 2]
    cam = np.asarray(calib["camera_xyz_m"][:2], float)
    dist = np.hypot(gx - cam[0], gy - cam[1])
    view = poly_mask(pm.view_polygon(calib, max_range=max_range_m), S, W, H) & front & (dist <= max_range_m)
    cov = g & view
    return dict(rgb=rgb, ground=g & front, view=view, cov=cov, sharp=sharp, fallback=fb & cov, dist=dist)


# ================================================================== 4. combine
def combine(layers, primary, mode, feather_px):
    """Combine two camera layers. mode 'primary_fill': the primary wherever it has ground, the other
    only where the primary has none; 'sharpest': per pixel the camera with fewer m² per image pixel.
    The other camera's region is feathered into the primary's over feather_px (on the primary's side).
    Returns dict(rgba uint8, use_primary, use_other)."""
    other = next(c for c in layers if c != primary)
    P, O = layers[primary], layers[other]
    if mode == "primary_fill":
        use_o = O["cov"] & ~P["cov"]
    elif mode == "sharpest":
        so = np.where(np.isnan(O["sharp"]), np.inf, O["sharp"])
        sp = np.where(np.isnan(P["sharp"]), np.inf, P["sharp"])
        use_o = O["cov"] & (~P["cov"] | (so < sp))
    else:
        raise ValueError(f"COMBINE must be 'primary_fill' or 'sharpest', not {mode!r}")
    use_p = P["cov"] & ~use_o
    d = cv2.distanceTransform((~use_o).astype(np.uint8), cv2.DIST_L2, 5)  # px to the nearest use_o pixel
    a = np.clip(d / max(feather_px, 1e-6), 0, 1)
    wp = use_p * np.where(O["cov"], a, 1.0)
    wo = use_o + use_p * O["cov"] * (1 - a)
    tot = wp + wo
    rgb = (wp[..., None] * P["rgb"] + wo[..., None] * O["rgb"]) / np.maximum(tot, 1e-9)[..., None]
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), ((tot > 0) * 255).astype(np.uint8)])
    return dict(rgba=rgba, use_primary=use_p, use_other=use_o, primary=primary, other=other)


def single_rgba(layer):
    return np.dstack([layer["rgb"], (layer["cov"] * 255).astype(np.uint8)])


def area_m2(mask, m_per_px):
    return float(mask.sum() * m_per_px ** 2)


def readable_range(layer, m_per_px, sides_cm=(1, 2, 5), bin_m=1.0):
    """Ground footprint of one image pixel (side = sqrt(m² per px), in cm) by distance from the camera,
    over the plan pixels the camera keeps. Returns (table by distance bin, {side_cm: first distance where
    the median footprint exceeds it})."""
    cov = layer["cov"]
    side = np.sqrt(layer["sharp"][cov]) * 100
    dist = layer["dist"][cov]
    b = np.floor(dist / bin_m) * bin_m
    t = pd.DataFrame({"dist_m": b, "side_cm": side}).groupby("dist_m").side_cm.agg(["median", "size"]).reset_index()
    t["area_m2"] = t["size"] * m_per_px ** 2
    first = {}
    for s in sides_cm:
        over = t[t["median"] > s]
        first[s] = float(over.dist_m.min()) if len(over) else np.nan
    return t.drop(columns="size"), first


# ================================================================== 5. figures
def draw_plan(ax, rgba, extent, study_areas, style, title=None, outline=None, grid=1.0, outline_color="#d6336c",
              outline_label="filled from cam01a"):
    """Underlay image on the plan with a light grid, study areas outlined, axes in meters."""
    ax.set_facecolor(style["bg"])
    if rgba is not None:
        ax.imshow(rgba, extent=extent, origin="upper", interpolation="bilinear", zorder=1)
    x0, x1, y0, y1 = extent
    for x in np.arange(np.ceil(x0), x1, grid):
        ax.axvline(x, color=style["grid"], lw=0.4, alpha=0.6, zorder=2)
    for y in np.arange(np.ceil(y0), y1, grid):
        ax.axhline(y, color=style["grid"], lw=0.4, alpha=0.6, zorder=2)
    ls = {0: "-", 1: "--"}
    for k, (cam, g) in enumerate(study_areas.items()):
        for part in getattr(g, "geoms", [g]) if g is not None else []:
            xy = np.array(part.exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color=style["area"], lw=1.6, ls=ls.get(k, ":"), zorder=4)
        ax.plot([], [], color=style["area"], lw=1.6, ls=ls.get(k, ":"), label=f"study area {cam}")
    if outline is not None and outline.any():
        cs, _ = cv2.findContours(outline.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        Hh, Ww = outline.shape
        sx, sy = (x1 - x0) / Ww, (y1 - y0) / Hh
        for c in cs:
            if len(c) < 20:
                continue
            p = c[:, 0, :].astype(float)
            ax.plot(x0 + (p[:, 0] + 0.5) * sx, y1 - (p[:, 1] + 0.5) * sy, color=outline_color, lw=0.7, zorder=5)
        ax.plot([], [], color=outline_color, lw=0.7, label=outline_label)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)  [origin = bench corner A, +x toward B]", fontsize=8, color=style["ink2"])
    ax.set_ylabel("y (m)", fontsize=8, color=style["ink2"])
    ax.tick_params(colors=style["ink2"], labelsize=8)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=style["ink"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=7, frameon=False)


def footprint_along_view(calib, dists=(4, 6, 8, 10, 12, 15, 20)):
    """Ground footprint of one undistorted image pixel at points straight ahead of the camera:
    (along the line of sight, across it) in cm, from the singular values of H's Jacobian. The along-sight
    stretch is what makes far ground streak radially; the area (m² per pixel) hides it."""
    import plan_maps as pm

    Hm = np.asarray(calib["H"], float)
    cam, f = pm._cam_fwd(calib)
    f = f / np.linalg.norm(f)
    g = lambda u, v: (lambda r: r[:2] / r[2])(Hm @ [u, v, 1.0])
    rows = []
    for d in dists:
        q = np.linalg.inv(Hm) @ np.r_[cam + f * d, 1]
        u, v = q[:2] / q[2]
        J = np.column_stack([(g(u + .5, v) - g(u - .5, v)), (g(u, v + .5) - g(u, v - .5))])
        s = np.linalg.svd(J, compute_uv=False) * 100
        rows.append(dict(dist_m=d, along_sight_cm=round(s[0], 1), across_cm=round(s[1], 1)))
    return pd.DataFrame(rows)
