"""Check G: distance from the 3D skeleton vs from 2D widths, for people whose legs are hidden.

HOW TO USE: set SETTINGS, press Run. No Terminal input. Needs 4.0 tracks and 4.2 _pose3d files made
from the SAME tracks (run 4.2 after 4.0).

Why: 4.0's estimated ground points (body_geometry.SizeDistanceFit) take distance from shoulder and
ear-to-ear width in pixels; from a camera 2.5 m up, those widths mostly measure which way someone faces
(validation 2026-12-12: median 2.4 m, p90 5.3 m). The 3D skeleton's upper body (pelvis -> thorax -> head)
does not shrink when someone turns. MotionBERT works in the 2D crop's units (the segment's box -> [-1, 1]),
so its length x half the crop size is a pixel size that ignores facing. Same fit, same test:
    size_px = U3 x s / 2     U3 = |thorax - pelvis| + |head - thorax| (3D, crop units), s = the
                             segment's crop size in undistorted pixels (as 4.2's crop_scale)
    log size_px = a - b log range_m, fitted per clip on detections whose ankles are seen, tested on the
    other 30-s blocks with the legs hidden on purpose: ground point on the line of sight at that range.
Also with a 5-s median per track (sitters keep their distance), and a third way: the 3D skeleton
only for DIRECTION (it faces the right way 99% of the time), the size from 2D pixels: shoulder width
and torso length in pixels, each divided by the share of that bone square to the line of sight
(sqrt(1 - cos^2) between the 3D bone and the camera ray), fitted and combined as 4.0's estimator.

WRITES  Outputs/G_distance_errors.csv, Outputs/G_distance_report_<date>.md
"""
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "Detection" / "features", ROOT / "Detection" / "calibration", ROOT / "Detection" / "processing"):
    sys.path.insert(0, str(p))
import json  # noqa: E402
import body_geometry as bg  # noqa: E402
import pose3d_lift as pl  # noqa: E402
from project_config import load_config, load_calibration  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
CLIPS = ["01aa", "01ab", "01ac", "01ad"]  # clip suffixes with 4.2 files made from the current tracks
MAX_GAP_S, MIN_SEG_FRAMES = 1.0, 10  # as 4.2 (to rebuild its segments)
BLOCK_S = 30.0  # fit / test folds
SMOOTH_S = 5.0  # per-track median window
OUT = HERE / "Outputs"
# ===========================================================================
TODAY = datetime.date.today().isoformat()
J = {n: i for i, n in enumerate(pl.H36M)}


def crop_sizes(tr, cam, fps):
    """(track_id, frame) -> s: the segment's crop size in undistorted pixels, rebuilt as 4.2 does."""
    out = []
    for tid, g in tr[tr.track_id >= 0].sort_values(["track_id", "frame"]).groupby("track_id"):
        t = g.t_s.to_numpy()
        for idx in pl.segments(t, fps, MAX_GAP_S, MIN_SEG_FRAMES):
            s = g.iloc[idx]
            h = pl.coco_to_h36m(pl.track_keypoints(s, cam))
            v = h[h[..., 2] > 0][:, :2]
            if len(v) < 4:
                continue
            out.append(pd.DataFrame({"track_id": tid, "frame": s.frame.to_numpy(), "crop_s": float(max(v.max(0) - v.min(0)))}))
    return pd.concat(out, ignore_index=True)


def fit_line(x, y):
    coef, s, n = bg.SizeDistanceFit._robust_line(x, y)
    return coef[0], -coef[1], s


def run_clip(cfg, cam, suffix):
    cid = f"{SITE}_20261202_{CAMERA}_{suffix}"
    tr = pd.read_csv(cfg["detections_dir"] / f"{cid}_tracks.csv")
    fps = float(tr.process_fps.iloc[0])
    p3 = pd.read_csv(cfg["detections_dir"] / f"{cid}_pose3d.csv.gz")
    d = tr[(tr.ground_source == "ankle") & ~tr.position_held.astype(bool) & (tr.track_id >= 0)]
    d = d.merge(p3, on=["track_id", "frame"], suffixes=("", "_3d")).merge(crop_sizes(tr, cam, fps), on=["track_id", "frame"])
    d = d.reset_index(drop=True)
    P = lambda n: d[[f"{n}_x", f"{n}_y", f"{n}_z"]].to_numpy(float)  # noqa: E731
    u3 = np.linalg.norm(P("thorax") - P("pelvis"), axis=1) + np.linalg.norm(P("head") - P("thorax"), axis=1)
    size3 = u3 * d.crop_s.to_numpy() / 2
    G = d[["ground_x", "ground_y"]].to_numpy(float)
    ub = bg.upper_body(d, cam)
    r = bg.range_above(cam, ub["sh_mid"], G)
    fold = (d.frame.to_numpy() / (fps * 5) // BLOCK_S).astype(int) % 2  # frame / clip fps (5th frames)
    # facing-corrected 2D lengths: 2D pixel length / share of the 3D bone square to the camera ray
    ray = bg._rays(cam, ub["sh_mid"]) * np.array([1.0, 1.0, float(cam.up)])  # world -> the z-up pose frame
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    def corrected(a3, b3, a2, b2, min_share=0.35):
        v = P(b3) - P(a3)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        share = np.sqrt(np.clip(1 - (v * ray).sum(1) ** 2, 0, 1))
        px = np.linalg.norm(a2 - b2, axis=1)
        return np.where(share >= min_share, px / share, np.nan)
    und = cam._undistort
    hip2 = und(bg.mid(bg.kp(d, bg.L_HIP), bg.kp(d, bg.R_HIP)))
    cues = {"shoulder": corrected("r_shoulder", "l_shoulder", und(bg.kp(d, bg.R_SHOULDER)), und(bg.kp(d, bg.L_SHOULDER))),
            "torso": corrected("pelvis", "thorax", hip2, ub["sh_mid"])}
    res = []
    for k in (0, 1):
        trn, tst = fold != k, fold == k
        ok = trn & np.isfinite(size3) & (size3 > 0) & np.isfinite(r) & (r > 0)
        a, b, s = fit_line(np.log(r[ok]), np.log(size3[ok]))
        lr = (a - np.log(size3[tst])) / b
        xy, _, _ = bg.point_at_range(cam, ub["sh_mid"][tst], np.exp(lr))
        # 2D estimator on the same rows
        est = bg.SizeDistanceFit()
        est.fit(d[trn], cam, G[trn])
        sub = {kk: (v[tst] if hasattr(v, "__len__") and len(v) == len(d) else v) for kk, v in ub.items()}
        xy2, _, _ = bg.estimate_ground(d[tst], cam, est, sub)
        num, den = np.zeros(tst.sum()), np.zeros(tst.sum())
        for w in cues.values():
            okc = trn & np.isfinite(w) & (w > 2) & np.isfinite(r) & (r > 0)
            ca, cb, cs = fit_line(np.log(r[okc]), np.log(w[okc]))
            lrc = (ca - np.log(w[tst])) / cb
            use = np.isfinite(lrc)
            num[use] += lrc[use] / (cs / cb) ** 2
            den[use] += 1 / (cs / cb) ** 2
        lrc = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        xyc, _, _ = bg.point_at_range(cam, ub["sh_mid"][tst], np.exp(lrc))
        res.append(pd.DataFrame({"clip": suffix, "track_id": d.track_id[tst].to_numpy(), "t_s": d.t_s[tst].to_numpy(),
                                 "lr3": lr, "sh_x": ub["sh_mid"][tst][:, 0], "sh_y": ub["sh_mid"][tst][:, 1],
                                 "gx": G[tst][:, 0], "gy": G[tst][:, 1],
                                 "err_3d": np.hypot(*(xy - G[tst]).T), "err_2d": np.hypot(*(xy2 - G[tst]).T),
                                 "err_corr": np.hypot(*(xyc - G[tst]).T),
                                 "dist_m": cam.dist_from_nadir(G[tst]), "facing": sub["facing"],
                                 "fit_b": b, "fit_sigma_log": s}))
    out = pd.concat(res, ignore_index=True)
    # 5-s per-track median of the 3D log range
    out["blk"] = (out.t_s // SMOOTH_S).astype(int)
    out["lr3_s"] = out.groupby(["track_id", "blk"]).lr3.transform("median")
    xy, _, _ = bg.point_at_range(cam, out[["sh_x", "sh_y"]].to_numpy(), np.exp(out.lr3_s.to_numpy()))
    out["err_3d_smooth"] = np.hypot(*(xy - out[["gx", "gy"]].to_numpy()).T)
    return out


def q(e):
    e = e[np.isfinite(e)]
    return f"{np.median(e):.2f} / {np.quantile(e, .9):.2f}" if len(e) else "-"


def main():
    cfg = load_config(SITE, CAMERA)
    calib = load_calibration(CAMERA, SITE)
    cam = bg.bundle_camera(calib, tuple(json.load(open(cfg["calib_dir"] / "study_area_px.json"))["frame_size"]))
    v = pd.concat([run_clip(cfg, cam, c) for c in CLIPS], ignore_index=True)
    OUT.mkdir(exist_ok=True)
    v.drop(columns=["sh_x", "sh_y", "gx", "gy", "blk"]).to_csv(OUT / "G_distance_errors.csv", index=False)
    v["band"] = pd.cut(v.dist_m, [0, 10, 20, np.inf], labels=["0-10 m", "10-20 m", "20+ m"])
    cols = [("2D widths (4.0 now)", "err_2d"), ("3D upper body", "err_3d"), ("3D, 5-s track median", "err_3d_smooth"),
            ("2D lengths, facing-corrected by 3D", "err_corr")]
    L = [f"# Check G: distance for hidden legs, 3D skeleton vs 2D widths ({TODAY})", "",
         f"Clips {', '.join(CLIPS)} ({CAMERA}); ankle detections with the legs hidden on purpose, fit and test on alternate "
         f"{BLOCK_S:g}-s blocks; error = distance (m) from the true foot point. Cells: median / p90.", "",
         "| Rows | n | " + " | ".join(c for c, _ in cols) + " |", "|---|---|" + "---|" * len(cols)]
    def row(name, s):
        L.append(f"| {name} | {len(s)} | " + " | ".join(q(s[c].to_numpy()) for _, c in cols) + " |")
    row("all", v)
    for b, s in v.groupby("band", observed=True):
        row(b, s)
    for f, s in v.groupby("facing"):
        row(f"facing {f}", s)
    for c, s in v.groupby("clip"):
        row(f"clip {c}", s)
    L += ["", f"3D fit: slope b {v.fit_b.median():.2f} (1 = perfect perspective), log residual {v.fit_sigma_log.median():.2f} "
          "(2D shoulder fit on 01aa: 0.45)"]
    (OUT / f"G_distance_report_{TODAY}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
