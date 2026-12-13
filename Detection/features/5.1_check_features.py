"""5.1 Check features: a few sample tracks drawn with their computed values and person crops,
so a new feature can be confirmed by eye before it is marked computed in features.csv.

HOW TO USE: set SITE and CAMERA (and CLIPS) in SETTINGS below, then press Run (play button).
No Terminal input.

READS   <CAMERA>/features/<clip_id>_features_frames.csv and _features_tracks.csv (5.0),
        <CAMERA>/detections/<clip_id>_tracks.csv (processing fps), the clip itself (for crops),
        <CAMERA>/study_area_ground.geojson (USE_STUDY_AREA), Behaviors/Standing|Sitting/rules.json (hip thresholds)
WRITES  <CAMERA>/checks/<clip_id>/feature_checks/: track_*.png, sample_tracks.csv,
        sample_stop_episodes.csv, check_features_report.txt
"""

from pathlib import Path
import sys
import json
import math
import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import clip_path, load_config
from feature_registry import REGISTRY, STOP_SPEED, MIN_TRAVEL_M, _runs

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
CLIPS = (
    "all"  # "all" = every clip of this camera with 5.0 features; or a list of clip_ids
)
WINDOW_S = (
    5.0  # window features (height ratio) shown on windows this long, as in the rules
)
N_CROPS = 6  # person crops per track
CROP_H = 220  # px
KP_CONF_MIN = 0.5  # keypoint confidence for drawing the skeleton
USE_STUDY_AREA = True  # True: only people whose feet are inside the study area; False: everyone the camera
#                        captured (e.g. to test how far the camera reaches)
# ===========================================================================

SKELETON = [
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"


def check_clip(cfg, clip_id, boundary, hip_cond):
    frames = pd.read_csv(cfg["features_dir"] / f"{clip_id}_features_frames.csv")
    tracks = pd.read_csv(cfg["features_dir"] / f"{clip_id}_features_tracks.csv")
    if USE_STUDY_AREA:
        if "in_study_area" not in frames or frames["in_study_area"].isna().all():
            raise SystemExit(
                f"{clip_id}: in_study_area is empty. Draw the study area (3.1_draw_study_area.py), "
                "re-run 4.0 and 5.0, or set USE_STUDY_AREA = False"
            )
        frames = frames[
            frames["in_study_area"].astype(str).str.lower().isin(["true", "1", "1.0"])
        ]
        tracks = tracks[tracks["track_id"].isin(frames["track_id"])]
    fps = float(
        pd.read_csv(
            cfg["detections_dir"] / f"{clip_id}_tracks.csv",
            usecols=["process_fps"],
            nrows=1,
        )["process_fps"].iloc[0]
    )
    out_dir = cfg["checks_dir"] / clip_id / "feature_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    # map origin, so axes read in meters (study area corner, or the people's own extent without one)
    ox, oy = (
        boundary.bounds[:2]
        if boundary is not None
        else (np.floor(frames["sx"].min()), np.floor(frames["sy"].min()))
    )
    _, path = clip_path(cfg, clip_id)
    cap = cv2.VideoCapture(str(path))
    picks = {}

    # ---------- window feature per track (height ratio on WINDOW_S windows) ----------
    def windows(f):
        t = f["t_s"].to_numpy()
        for start in np.arange(t[0], t[-1] - WINDOW_S + 1e-9, WINDOW_S / 2):
            yield start, f[(t >= start) & (t < start + WINDOW_S)]

    hr = {
        tid: [
            (s, REGISTRY["height_ratio_to_standing"]["fn"](w, {}))
            for s, w in windows(f)
        ]
        for tid, f in frames.groupby("track_id")
    }
    tracks["height_ratio_min"] = tracks["track_id"].map(
        lambda t: np.nanmin([v for _, v in hr[t]] + [np.inf])
    )
    tracks.loc[np.isinf(tracks["height_ratio_min"]), "height_ratio_min"] = np.nan

    # ---------- pick sample tracks ----------
    ok = tracks[~tracks["too_short"]]

    def pick(reason, order):
        for tid in order:
            if tid not in picks:
                picks[tid] = reason
                return

    full = ok[ok["enters_site"].eq(True) & ok["exits_site"].eq(True)]
    if full.empty:  # USE_STUDY_AREA = False (no boundary) or nobody crosses it
        full = ok
    pick(
        "typical walker (speed nearest the median, enters and exits)",
        full.iloc[(full["speed_median"] - ok["speed_median"].median()).abs().argsort()][
            "track_id"
        ],
    )
    pick(
        "slowest moving track",
        ok[ok["speed_median"] > 0].sort_values("speed_median")["track_id"],
    )
    pick(
        "longest stop",
        ok.sort_values("stationary_time_max", ascending=False)["track_id"],
    )
    pick("least straight path", ok.sort_values("path_straightness")["track_id"])
    pick(
        "torso least aligned with travel",
        ok.sort_values("torso_heading_alignment", ascending=False)["track_id"],
    )
    pick("lowest height ratio window", ok.sort_values("height_ratio_min")["track_id"])
    pick("lowest hip angle", ok.sort_values("hip_angle_median")["track_id"])

    value_cols = [
        "duration_s",
        "speed_median",
        "speed_cv",
        "path_straightness",
        "stop_count",
        "stationary_time_max",
        "enters_site",
        "exits_site",
        "hip_angle_median",
        "torso_heading_alignment",
        "height_ratio_min",
    ]
    sample = tracks.set_index("track_id").loc[list(picks), value_cols]
    sample.insert(0, "why", [picks[t] for t in sample.index])
    sample.to_csv(out_dir / "sample_tracks.csv")

    # ---------- episode preview: each stop treated as an episode ----------
    def episode_rows(tid, f):
        rows = []
        t = f["t_s"].to_numpy()
        for idx in _runs(f["in_stop"].to_numpy(), t):
            ep = f.iloc[idx]
            row = {
                "track_id": tid,
                "start_s": t[idx[0]],
                "end_s": t[idx[-1]],
                "posture_duration": REGISTRY["posture_duration"]["fn"](
                    ep, {"fps": fps}
                ),
            }
            for b, c in hip_cond.items():
                ctx = {"fps": fps, "hip_condition": c}
                row[f"hold_ratio {b}"] = REGISTRY["posture_hold_ratio"]["fn"](ep, ctx)
                row[f"displacement {b}"] = REGISTRY["episode_displacement"]["fn"](
                    ep, ctx
                )
            rows.append(row)
        return rows

    episodes = pd.DataFrame(
        [
            r
            for tid in picks
            for r in episode_rows(tid, frames[frames["track_id"] == tid])
        ]
    )
    episodes.to_csv(out_dir / "sample_stop_episodes.csv", index=False)

    # ---------- person crops ----------
    def crop(r):
        cap.set(
            cv2.CAP_PROP_POS_FRAMES, int(r["clip_frame"])
        )  # frame number in the original clip
        ok_, img = cap.read()
        if not ok_:
            return None
        for a, b in SKELETON:
            if r[f"kp{a}_c"] >= KP_CONF_MIN and r[f"kp{b}_c"] >= KP_CONF_MIN:
                cv2.line(
                    img,
                    (int(r[f"kp{a}_x"]), int(r[f"kp{a}_y"])),
                    (int(r[f"kp{b}_x"]), int(r[f"kp{b}_y"])),
                    (52, 104, 235),
                    2,
                )
        for k in range(17):
            if r[f"kp{k}_c"] >= KP_CONF_MIN:
                cv2.circle(
                    img, (int(r[f"kp{k}_x"]), int(r[f"kp{k}_y"])), 3, (122, 175, 27), -1
                )
        h, w = img.shape[:2]
        bh = r["y2"] - r["y1"]
        x1, x2 = int(max(r["x1"] - 0.3 * bh, 0)), int(min(r["x2"] + 0.3 * bh, w))
        y1, y2 = int(max(r["y1"] - 0.1 * bh, 0)), int(min(r["y2"] + 0.1 * bh, h))
        if x2 <= x1 or y2 <= y1:
            return None
        c = img[y1:y2, x1:x2]
        return cv2.cvtColor(
            cv2.resize(c, (max(int(c.shape[1] * CROP_H / c.shape[0]), 1), CROP_H)),
            cv2.COLOR_BGR2RGB,
        )

    def style(ax):
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)

    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        return "NaN" if pd.isna(v) else f"{v:.2f}"

    # ---------- one figure per sample track ----------
    for n, (tid, why) in enumerate(picks.items(), 1):
        f = frames[frames["track_id"] == tid].sort_values("frame")
        t = f["t_s"].to_numpy()
        fig = plt.figure(figsize=(16, 11))
        gs = GridSpec(
            5,
            2,
            figure=fig,
            width_ratios=[1, 1.4],
            height_ratios=[1, 1, 1, 1, 1.3],
            hspace=0.55,
            wspace=0.18,
        )

        # map: smoothed path, stops, torso facing
        ax = fig.add_subplot(gs[0:4, 0])
        if boundary is not None:
            bx, by = boundary.exterior.xy
            ax.plot(np.array(bx) - ox, np.array(by) - oy, color=MUTED, lw=1)
        x, y = f["sx"].to_numpy() - ox, f["sy"].to_numpy() - oy
        ax.plot(x, y, color=GRID, lw=1.5, zorder=1)
        st = f["in_stop"].to_numpy()
        ax.scatter(x[~st], y[~st], s=14, color=BLUE, zorder=3, label="moving")
        ax.scatter(x[st], y[st], s=14, color=ORANGE, zorder=3, label="in a stop")
        fx, fy = f["facing_x"].to_numpy(), f["facing_y"].to_numpy()
        used = f["torso_offset"].notna().to_numpy()
        ax.quiver(
            x[used],
            y[used],
            fx[used],
            fy[used],
            color=AQUA,
            angles="xy",
            scale_units="xy",
            scale=1.6,
            width=0.004,
            zorder=4,
            label="torso facing (frames used)",
        )
        ax.annotate(
            "start",
            (x[0], y[0]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
        ax.annotate(
            "end",
            (x[-1], y[-1]),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
        ax.set_aspect("equal")
        ax.set_title(
            "Ground path (smoothed position_x/y)"
            + (" inside the study area" if USE_STUDY_AREA else ", everyone in view"),
            loc="left",
            fontsize=10,
            color=INK,
        )
        ax.set_xlabel("m", color=MUTED)
        ax.legend(loc="lower left", fontsize=8, frameon=False)
        style(ax)

        # time series
        def series(row, title):
            a = fig.add_subplot(gs[row, 1])
            for idx in _runs(st, t):
                a.axvspan(
                    t[idx[0]], t[idx[-1]] + 1 / fps, color=ORANGE, alpha=0.12, lw=0
                )
            a.set_title(title, loc="left", fontsize=9, color=INK)
            a.set_xlim(t[0], t[-1] + 1 / fps)
            style(a)
            return a

        a = series(0, f"Speed (m/s)  ·  stop = under {STOP_SPEED} m/s for 2 s (shaded)")
        a.plot(t, f["speed"], color=BLUE, lw=2)
        a.axhline(STOP_SPEED, color=MUTED, lw=1, ls="--")
        a = series(1, "Hip angle (deg, image pixels)  ·  160 = upright line")
        a.plot(t, f["hip_angle"], color=BLUE, lw=2, marker="o", ms=3)
        a.axhline(160, color=MUTED, lw=1, ls="--")
        a = series(
            2,
            f"Torso facing vs travel (deg)  ·  only where shoulders ≥ 10 px and travel ≥ {MIN_TRAVEL_M:g} m over 2 s",
        )
        a.plot(t, f["torso_offset"], color=AQUA, lw=0, marker="o", ms=4)
        a.axhline(30, color=MUTED, lw=1, ls="--")
        a.set_ylim(0, 180)
        a = series(
            3,
            "Head height (m, blue) vs standing height from earlier frames (dashed); height ratio per 5 s window (yellow, right)",
        )
        a.plot(t, f["head_h"], color=BLUE, lw=0, marker="o", ms=3)
        a.plot(t, f["standing_ref"], color=INK, lw=1, ls="--")
        a.set_ylim(0.8, 2.2)
        a2 = a.twinx()
        w = [(s + WINDOW_S / 2, v) for s, v in hr[tid] if not math.isnan(v)]
        if w:
            a2.plot(*zip(*w), color=YELLOW, lw=2)
        a2.set_ylim(0.4, 1.2)
        a2.tick_params(colors=MUTED, labelsize=8)
        for s in a2.spines.values():
            s.set_color(GRID)
        a.set_xlabel("time (s)", color=MUTED)

        # crops: frames spread over the track, preferring ones with keypoints
        has_kp = f[f["kp5_c"].notna()]
        pool = has_kp if len(has_kp) >= N_CROPS else f
        chosen = pool.iloc[
            np.linspace(0, len(pool) - 1, min(N_CROPS, len(pool))).round().astype(int)
        ]
        sub = gs[4, :].subgridspec(1, N_CROPS, wspace=0.05)
        for i, (_, r) in enumerate(chosen.iterrows()):
            ca = fig.add_subplot(sub[0, i])
            im = crop(r)
            if im is not None:
                ca.imshow(im)
            ca.set_axis_off()
            ca.set_title(
                f"t {r['t_s']:.1f} s · hip {fmt(r['hip_angle'])}°\nhead {fmt(r['head_h'])} m · {r.get('position_source', '')}",
                fontsize=8,
                color=INK,
            )

        v = sample.loc[tid]
        vals = "   ".join(f"{c} {fmt(v[c])}" for c in value_cols)
        fig.suptitle(
            f"Track {tid}: {why}\n{vals}", x=0.04, ha="left", fontsize=10, color=INK
        )
        fig.savefig(
            out_dir / f"track_{n}_{tid}.png",
            dpi=110,
            facecolor="white",
            bbox_inches="tight",
        )
        plt.close(fig)

    # ---------- report ----------
    pd.set_option("display.width", 200)
    L = [
        f"5.1 check features: {clip_id}",
        f"{len(picks)} sample tracks from {len(ok)} tracks ≥ 4 s ({fps:g} fps)",
        "",
        sample.drop(columns="why").round(2).to_string(),
        "",
    ]
    L += [f"  {tid}: {why}" for tid, why in picks.items()]
    L += [
        "",
        f"Stops in the sample tracks, each previewed as an episode (Standing hip ≥ {hip_cond['Standing']['value']}, "
        f"Sitting hip {hip_cond['Sitting']['value']}):",
        episodes.round(2).to_string(index=False) if len(episodes) else "  none",
    ]
    (out_dir / "check_features_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(
        f"\nSaved track_*.png, sample_tracks.csv, sample_stop_episodes.csv and check_features_report.txt to {out_dir}"
    )
    cap.release()


def main():
    cfg = load_config(SITE, CAMERA)
    b_path = cfg["calib_dir"] / "study_area_ground.geojson"
    if USE_STUDY_AREA and not b_path.exists():
        raise SystemExit(
            f"No {b_path}: draw the study area (3.1_draw_study_area.py) after building the "
            "calibration (3.0), or set USE_STUDY_AREA = False"
        )
    # without USE_STUDY_AREA the outline is still drawn when it exists
    boundary = (
        shape(json.load(open(b_path))["features"][0]["geometry"])
        if b_path.exists()
        else None
    )
    hip_cond = {
        b: next(
            c
            for c in json.load(open(ROOT / "Behaviors" / b / "rules.json"))[
                "conditions"
            ]
            if c["feature"] == "hip_angle_window"
        )
        for b in ("Standing", "Sitting")
    }
    have = sorted(
        p.name[: -len("_features_tracks.csv")]
        for p in cfg["features_dir"].glob("*_features_tracks.csv")
    )
    clips = have if CLIPS == "all" else list(CLIPS)
    missing = [c for c in clips if c not in have]
    if not clips or missing:
        raise SystemExit(
            f"No 5.0 features for {missing or 'any clip'}: run 5.0_features.py first (step 5.0)"
        )
    for clip_id in clips:
        check_clip(cfg, clip_id, boundary, hip_cond)


if __name__ == "__main__":
    main()
