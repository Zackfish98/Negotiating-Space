"""Shared helpers for Asking Questions/camera_depth_distance/.

Depth = analysis level (L0 presence, L1 movement, L2 posture, L3 grouping).
Distance = meters on the ground from the camera's nadir.
Every finding carries a confidence that multiplies up the levels (see README.md).

Reads processed outputs only (Sections 4-8): features_frames / features_tracks, detections tracks
(box conf + raw fragment id), rule_results windows, reports/tables (coverage, presence),
calibration_master.json, study_area_px.json, route_map. No footage, no images of people.

Never edits shared pipeline code. homography_utils.apply_homography is imported read-only so pixels
reach the ground exactly the way the pipeline does it.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "project_config.py").exists())
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
from homography_utils import apply_homography  # noqa: E402  (read-only use of the shared function)

LEVELS = ["L0", "L1", "L2", "L3"]
LEVEL_NAMES = {"L0": "presence", "L1": "movement", "L2": "posture", "L3": "grouping"}

# Every default lives here AND is restated in each notebook's SETTINGS cell. The notebooks pass
# their SETTINGS in; these are only the fallback for anything a notebook leaves out.
DEFAULTS = {
    "SAMPLE_FPS": 1,  # rows per person per second kept in the detections table
    # position_source weight. held_back is folded into held (same point, carried backward instead of
    # forward; same uncertainty table in body_geometry.py). none = no ground point that frame.
    "SOURCE_WEIGHT": {"ankle": 1.0, "proportion": 0.8, "held": 0.6, "box": 0.5, "none": 0.0},
    "DIST_BIN_M": 2.0,  # distance bin the lost-track rate is measured in
    "LOST_SCALE": 5.0,  # lost_q = 1 / (1 + lost tracks per person-minute in the bin / LOST_SCALE)
    "EDGE_BUFFER_M": 1.0,  # a track ending further than this inside the footprint (and > 2 s before clip end) was lost
    "LOST_END_S": 2.0,  # ... and more than this before the clip's usable end
    "WINDOW_TOL_S": 2.5,  # a detection takes the posture window whose centre is within this (half the 5 s window)
    "COUNTED_ONLY": True,  # strict: presence.counted only
    "INCLUDE_IMAGE_ONLY": False,  # strict: people never placed on the ground are out
    "CAMERA_OVERRIDES": {},  # {cam: {"x":..,"y":..,"h":..}} replaces the solved camera position
    # confidence bands: lower bound inclusive, upper exclusive (the top band includes 1.0); below the lowest = Not usable
    "CONF_BANDS": [["High", 0.80, 1.00], ["Good", 0.60, 0.80], ["Fair", 0.40, 0.60], ["Low", 0.25, 0.40],
                   ["Very low", 0.10, 0.25]],
}
NOT_USABLE = "Not usable"
NOT_USABLE_COLOR = "#e6e6e6"  # light neutral, never a band colour
# 5 band colours per level, High (darkest) -> Very low (lightest): single-hue steps of the reference palette
BAND_COLORS = {
    "L0": ["#0f4a96", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
    "L1": ["#86330c", "#d95a1a", "#f47230", "#f89a66", "#fcd3bb"],
    "L2": ["#005848", "#009a7c", "#00b894", "#4fcfb0", "#b5ecdf"],
    "L3": ["#734e00", "#cc8b00", "#f2a600", "#f8c64a", "#fde6ae"],
}
# map GREY channel: how far a hex's colour is mixed toward UNSURE_GREY, per band (High = full colour)
BAND_GREY_MIX = [0.0, 0.2, 0.4, 0.6, 0.8]

# Reference palette (dataviz skill, light mode): categorical slots 1-4 for levels; map ramps are
# sequential single-hue and start at a mid-light step, so a low value never looks like white / empty.
LEVEL_COLORS = {"L0": "#257de0", "L1": "#f47230", "L2": "#00b894", "L3": "#f2a600"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
UNSURE_GREY = "#8a8a8a"  # the map's confidence channel: a hex fades toward this as confidence falls
BLUE_RAMP = ["#84b9f3", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
ORANGE_RAMP = ["#fbbf9c", "#f89a66", "#f47230", "#d95a1a", "#b34512", "#86330c"]
AQUA_RAMP = ["#8fe2cd", "#4fcfb0", "#00b894", "#009a7c", "#007a62", "#005848"]
YELLOW_RAMP = ["#fbdb8a", "#f8c64a", "#f2a600", "#cc8b00", "#a06d00", "#734e00"]
VIOLET_RAMP = ["#c9bff6", "#a796ef", "#8a72e8", "#6a4ce2", "#5236c0", "#3c2694"]


# ================================ paths & tables ================================
def site_dir(site):
    return ROOT / "Data" / "Sites" / site


def cam_dir(site, camera):
    return site_dir(site) / camera


def results_dir(site, camera):
    p = RESULTS / site / camera
    p.mkdir(parents=True, exist_ok=True)
    return p


def settings_with_defaults(settings):
    s = json.loads(json.dumps(DEFAULTS))
    s.update(settings or {})
    return s


def coverage(site, camera=None):
    """reports/tables/coverage.csv, processed clips only. Anything outside these spans was not recorded.
    Adds clip_start_s (clock at the clip's t_s = 0) = start_s - the manifest's usable_start_s, as 8.0
    and day_assembly.clip_clock compute it; clock = clip_start_s + t_s, the same clock as the rule windows."""
    c = pd.read_csv(site_dir(site) / "reports" / "tables" / "coverage.csv")
    c = c[c["processed"].astype(bool)]
    man = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", usecols=["clip_id", "usable_start_s"])
    c = c.merge(man, on="clip_id", how="left")
    c["clip_start_s"] = c["start_s"] - c["usable_start_s"].fillna(0.0)
    if camera is not None:
        c = c[c["camera"] == camera]
    return c.reset_index(drop=True)


def recorded_minutes(site, camera):
    return float(coverage(site, camera)["duration_s"].sum() / 60.0)


def clock(t):
    t = float(t)
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def _clock_to_s(s):
    h, m, sec = str(s).split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def camera_status(site, camera):
    """'ready' when the camera has processed clips with features; otherwise a plain reason."""
    if not cam_dir(site, camera).exists():
        return "no folder in Data/Sites yet"
    if coverage(site, camera).empty:
        return "no processed clips in coverage.csv yet"
    if not (cam_dir(site, camera) / "calibration_master.json").exists():
        return "no calibration_master.json yet"
    return "ready"


def latest_rule_file(site, date_compact, camera, behavior, kind="windows"):
    """Highest rule version present for this behavior, or None."""
    pat = re.compile(rf"{site}_{date_compact}_{camera}_{behavior}_v(\d+)_{kind}\.csv$")
    found = [(int(m.group(1)), p) for p in (site_dir(site) / "rule_results").glob(f"*_{camera}_{behavior}_v*_{kind}.csv")
             if (m := pat.search(p.name))]
    return max(found)[1] if found else None


# ================================ camera geometry ================================
def load_calibration(site, camera):
    p = cam_dir(site, camera) / "calibration_master.json"
    return json.load(open(p)) if p.exists() else None


def _pick_points_undistorted(site, camera, calib):
    """The calibration's image<->ground pairs, pixels in the undistorted new_K space H was fitted in."""
    names = sorted(calib["points"])
    ground = np.array([calib["points"][n]["ground_xy_m"] for n in names], float)
    px = np.array([calib["points"][n]["pixel"] for n in names], float)
    pick = cam_dir(site, camera) / "homography" / "homo_pick_points.json"
    undistorted = json.load(open(pick)).get("undistorted", True) if pick.exists() else True
    if not undistorted:  # raw picks: undistort them the pipeline's way
        lens = calib["lens"]
        px = cv2.fisheye.undistortPoints(px.reshape(-1, 1, 2), np.asarray(lens["K"]), np.asarray(lens["D"]),
                                         R=np.eye(3), P=np.asarray(lens["new_K"])).reshape(-1, 2)
    return names, ground, px


def _solve_pnp(ground, px, K):
    obj = np.column_stack([ground, np.zeros(len(ground))]).astype(np.float64)
    img = px.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    return {"x": float(C[0]), "y": float(C[1]), "h": float(abs(C[2])),
            "reproj_rms_px": float(np.sqrt(np.mean(err ** 2))), "reproj_max_px": float(err.max())}


def camera_ground_xy(site, camera, overrides=None):
    """Camera ground position (site meters) and height, from cv2.solvePnP on the calibration's
    image<->ground pairs (pixels undistorted into new_K space, ground at z = 0).

    Two intrinsics are tried: the lens profile's new_K as published, and new_K with the focal
    correction the calibration fitted (lens.focal_scale_fitted). The lower reprojection error wins.
    CAMERA_OVERRIDES[camera] = {"x":..,"y":..,"h":..} replaces whatever it names.
    Returns a dict with the chosen x, y, h, how it was got, every solution, and the calibration's own
    fitted camera_xyz_m for comparison. None when the camera has no calibration yet."""
    calib = load_calibration(site, camera)
    if calib is None:
        return None
    names, ground, px = _pick_points_undistorted(site, camera, calib)
    lens = calib["lens"]
    K0 = np.asarray(lens["new_K"], float)
    tries = {"profile new_K": K0}
    f = lens.get("focal_scale_fitted")
    if f:
        Kf = K0.copy()
        Kf[0, 0] *= f
        Kf[1, 1] *= f
        tries[f"new_K x fitted focal {f:.3f}"] = Kf
    sols = {k: s for k, K in tries.items() if (s := _solve_pnp(ground, px, K)) is not None}
    if not sols:
        raise RuntimeError(f"{camera}: solvePnP found no pose")
    best = min(sols, key=lambda k: sols[k]["reproj_rms_px"])
    out = {"camera": camera, **{k: sols[best][k] for k in ("x", "y", "h")},
           "source": f"solvePnP ({best})", "reproj_rms_px": sols[best]["reproj_rms_px"],
           "n_points": len(names), "solutions": sols,
           "calibration_camera_xyz_m": calib.get("camera_xyz_m")}
    cxyz = calib.get("camera_xyz_m")
    if cxyz:
        out["vs_calibration_m"] = {"dxy": float(math.hypot(out["x"] - cxyz[0], out["y"] - cxyz[1])),
                                   "dh": float(out["h"] - cxyz[2])}
    ov = (overrides or {}).get(camera)
    if ov:
        out.update({k: float(v) for k, v in ov.items() if k in ("x", "y", "h")})
        out["source"] = f"CAMERA_OVERRIDES (solved: {best})"
    return out


def to_ground(site, camera, pixels_raw):
    """Raw-frame pixels -> ground meters through shared apply_homography."""
    calib = load_calibration(site, camera)
    w, h = calib["fitted_image_size"]
    return apply_homography(np.asarray(pixels_raw, float), calib, (w, h))


def footprint(site, camera, step_px=8):
    """The study area (raw pixels) pushed through the homography as a ground polygon. Edges are
    densified first because straight pixel edges bend once undistorted. None if not available."""
    from shapely.geometry import Polygon

    p = cam_dir(site, camera) / "study_area_px.json"
    if not p.exists() or load_calibration(site, camera) is None:
        return None
    poly = np.array(json.load(open(p))["polygon"], float)
    dense = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_px)))
        dense.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    g = to_ground(site, camera, np.vstack(dense))
    g = g[np.isfinite(g).all(axis=1)]
    return Polygon(g).buffer(0)


def footprint_check(site, camera):
    """Our footprint vs the pipeline's study_area_ground.geojson (area and overlap)."""
    from shapely.geometry import shape

    fp = footprint(site, camera)
    gj = cam_dir(site, camera) / "study_area_ground.geojson"
    if fp is None or not gj.exists():
        return None
    ref = shape(json.load(open(gj))["features"][0]["geometry"]).buffer(0)
    return {"area_m2": fp.area, "pipeline_area_m2": ref.area, "iou": fp.intersection(ref).area / fp.union(ref).area}


def route_map(site, camera):
    p = cam_dir(site, camera) / "route_map" / f"{camera}_route_map.json"
    return json.load(open(p)) if p.exists() else None


# ================================ detections table ================================
COLUMNS = ["site", "camera", "date", "clip_id", "t", "track_id", "track_id_raw", "person_id", "x_m", "y_m",
           "dist_m", "px_height", "pos_source", "in_study_area", "frag_s", "frag_raw_s",
           "n_repaired_breaks", "ended_lost", "lost_per_min_bin", "lost_q", "track_q",
           "conf_L0", "conf_L1", "conf_L2", "conf_L3", "conf_band_L0", "conf_band_L1", "conf_band_L2", "conf_band_L3",
           "val_L1", "val_L2", "val_L3",
           "l2_status", "sit_conf", "stand_conf", "lean_conf"]

FEATURE_COLS = ["track_id", "clip_frame", "t_s", "position_x", "position_y", "position_source",
                "in_study_area", "moving", "y1", "y2"]
BREAK_COLUMNS = ["camera", "date", "clip_id", "track_id", "track_id_raw", "person_id", "kind", "t", "x_m", "y_m",
                 "dist_m", "n_repaired_breaks", "ended_lost"]


def _posture_windows(site, date_compact, camera):
    """Sitting / standing (/ leaning when a rule output exists) windows of one date on one key
    (person_id + window span).
    Returns (table, {behavior: file name or None})."""
    keys = ["person_id", "window_start_s", "window_end_s"]  # track_id here is 7.0's day-level id, not 4.0's
    used, W = {}, None
    for beh in ("sitting", "standing", "leaning"):
        f = latest_rule_file(site, date_compact, camera, beh)
        used[beh] = f.name if f else None
        if f is None:
            continue
        w = pd.read_csv(f, usecols=keys + ["status", "confidence"])
        w = w.rename(columns={"status": f"{beh}_status", "confidence": f"{beh}_conf"})
        W = w if W is None else W.merge(w, on=keys, how="outer")
    if W is None:
        return None, used
    W["center"] = (W["window_start_s"] + W["window_end_s"]) / 2
    W = W.sort_values("center").reset_index(drop=True)
    return W, used


def _posture(df):
    """val_L2 / winning confidence / l2_status from the matched window columns.
    judged = the behaviour's status is met or not_met (a real score); sparse / cannot_evaluate
    and detections with no window are 'unsure' with confidence 0."""
    def judged_conf(beh):
        st = df.get(f"{beh}_status")
        if st is None:
            return pd.Series(np.nan, index=df.index)
        ok = st.isin(["met", "not_met"])
        return df[f"{beh}_conf"].where(ok, 0.0).where(st.notna())

    sit, stand, lean = judged_conf("sitting"), judged_conf("standing"), judged_conf("leaning")
    stand_c = pd.concat([stand, lean], axis=1).max(axis=1, skipna=True)  # leaning counts as standing
    has_window = df.get("sitting_status", pd.Series(index=df.index, dtype=object)).notna()
    any_judged = pd.Series(False, index=df.index)
    for beh in ("sitting", "standing", "leaning"):
        if f"{beh}_status" in df:
            any_judged |= df[f"{beh}_status"].isin(["met", "not_met"])
    s, st = sit.fillna(0.0), stand_c.fillna(0.0)
    win = np.maximum(s, st)
    val = np.where(s > st, "sitting", np.where(st > s, "standing", "unsure"))
    val = np.where(win > 0, val, "unsure")
    status = np.where(~has_window, "no_window", np.where(any_judged, "judged", "not_judged"))
    win = np.where(val == "unsure", 0.0, win)
    return val, win, status, sit, stand, lean


def _groups(site, date_compact, camera):
    """Level 3: per-person-per-second group membership + group confidence, or None while the
    gathering output is empty (find_groups() is still a placeholder)."""
    fg = latest_rule_file(site, date_compact, camera, "gathering", "group_frames")
    gg = latest_rule_file(site, date_compact, camera, "gathering", "groups")
    if fg is None or gg is None:
        return None
    frames, groups = pd.read_csv(fg), pd.read_csv(gg)
    if frames.empty or groups.empty:
        return None
    frames["sec"] = np.floor(frames["clock"].map(_clock_to_s)).astype(int)
    m = frames.merge(groups[["group_id", "confidence"]], on="group_id")
    return m.groupby(["person_id", "sec"], as_index=False)["confidence"].max().rename(columns={"confidence": "group_conf"})



def _clip_breaks(F, T, clip_end_ts, fp_inner, lost_end_s):
    """Tracking breaks in one clip, at full frame rate (before any sampling).

    F: the clip's feature rows (study-area frames) with track_id_raw. T: every 4.0 tracks row of the clip.
    repaired_break: a raw tracker fragment (track_id_raw) ends inside the study area while its stitched
      track_id carries on (4.0 joined the pieces back together).
    lost_track: a stitched track_id ends inside the study area, more than EDGE_BUFFER_M inside the footprint
      (fp_inner = footprint shrunk by that) and more than lost_end_s before the clip's usable end: the
      person vanished, they didn't walk out of view or out of the recording.
    Location = the last placed position of that fragment / track. Returns one row per break."""
    from shapely import contains_xy

    F = F.sort_values("clip_frame")
    placed = F.dropna(subset=["position_x", "position_y"])
    rows = []

    raw_end_T = T.groupby("track_id_raw")["frame"].max()
    trk_end_T = T.groupby("track_id")["frame"].max()
    last_raw = F.groupby("track_id_raw").tail(1).set_index("track_id_raw")
    pos_raw = placed.groupby("track_id_raw").tail(1).set_index("track_id_raw")
    for raw, r in last_raw.iterrows():
        if raw_end_T.get(raw) != r["clip_frame"]:  # the fragment carried on outside the study area
            continue
        if trk_end_T.get(r["track_id"], -1) <= r["clip_frame"]:  # the stitched track ends here too
            continue
        p = pos_raw.loc[raw] if raw in pos_raw.index else None
        rows.append({"track_id": r["track_id"], "track_id_raw": raw, "kind": "repaired_break", "t_s": r["t_s"],
                     "x_m": p["position_x"] if p is not None else np.nan,
                     "y_m": p["position_y"] if p is not None else np.nan})

    last_trk = F.groupby("track_id").tail(1).set_index("track_id")
    pos_trk = placed.groupby("track_id").tail(1).set_index("track_id")
    for tid, r in last_trk.iterrows():
        if trk_end_T.get(tid) != r["clip_frame"] or r["t_s"] >= clip_end_ts - lost_end_s or tid not in pos_trk.index:
            continue
        p = pos_trk.loc[tid]
        if fp_inner is None or not contains_xy(fp_inner, p["position_x"], p["position_y"]):
            continue
        rows.append({"track_id": tid, "track_id_raw": r["track_id_raw"], "kind": "lost_track", "t_s": r["t_s"],
                     "x_m": p["position_x"], "y_m": p["position_y"]})
    return pd.DataFrame(rows, columns=["track_id", "track_id_raw", "kind", "t_s", "x_m", "y_m"])


def break_rates(dets, breaks, bins, sample_fps):
    """Per distance bin: person-minutes seen (placed rows), repaired breaks, lost tracks, and both per
    person-minute. Breaks are placed in the bin of the position where they happened."""
    d = dets.dropna(subset=["dist_m"])
    pm = d.groupby(pd.cut(d["dist_m"], bins, right=False), observed=False).size() / sample_fps / 60.0
    out = pd.DataFrame({"person_min": pm})
    b = breaks.dropna(subset=["dist_m"])
    for kind in ("repaired_break", "lost_track"):
        k = b[b["kind"] == kind]
        out[kind] = k.groupby(pd.cut(k["dist_m"], bins, right=False), observed=False).size()
    out = out.fillna(0)
    out["repaired_per_min"] = out["repaired_break"] / out["person_min"].replace(0, np.nan)
    out["lost_per_min"] = out["lost_track"] / out["person_min"].replace(0, np.nan)
    out["breaks_per_min"] = out["repaired_per_min"] + out["lost_per_min"]
    out["lo"] = [iv.left for iv in out.index]
    out["hi"] = [iv.right for iv in out.index]
    out["mid"] = (out["lo"] + out["hi"]) / 2
    return out.reset_index(drop=True)


def build_detections(site, camera, settings=None, log=print):
    """One row per person per sampled second for one camera (see README for the columns).
    Writes results/<site>/<camera>/detections.parquet, breaks.csv, settings.json, build_report.json.
    Returns (table, report dict). An unprocessed camera gives an empty table, not an error."""
    S = settings_with_defaults(settings)
    status = camera_status(site, camera)
    out_dir = results_dir(site, camera)
    if status != "ready":
        log(f"{camera}: {status}. Empty table.")
        return pd.DataFrame(columns=COLUMNS), {"camera": camera, "status": status}

    geo = camera_ground_xy(site, camera, S["CAMERA_OVERRIDES"])
    fp = footprint(site, camera)
    fp_inner = fp.buffer(-S["EDGE_BUFFER_M"]) if fp is not None else None
    cov = coverage(site, camera)
    pres = pd.read_csv(site_dir(site) / "reports" / "tables" / "presence.csv")
    pres = pres[pres["camera"] == camera][["clip_id", "track_id", "person_id", "counted", "image_only"]]
    rep = {"camera": camera, "status": "ready", "geometry": geo, "clips": [], "rule_files": {},
           "rows_before_filters": 0, "dropped": {}}
    parts, bparts = [], []
    for date_compact, cdates in cov.groupby(cov["recording_id"].str.extract(r"_(\d{8})_")[0]):
        W, used = _posture_windows(site, date_compact, camera)
        G = _groups(site, date_compact, camera)
        rep["rule_files"][date_compact] = {**used, "gathering": "has groups" if G is not None else "empty / none"}
        for _, c in cdates.iterrows():
            clip = c["clip_id"]
            fpath = cam_dir(site, camera) / "features" / f"{clip}_features_frames.csv"
            tpath = cam_dir(site, camera) / "detections" / f"{clip}_tracks.csv"
            if not fpath.exists() or not tpath.exists():
                log(f"  {clip}: features or tracks missing, skipped")
                continue
            F = pd.read_csv(fpath, usecols=FEATURE_COLS)
            T = pd.read_csv(tpath, usecols=["frame", "track_id", "track_id_raw", "conf", "t_s"])
            raw = T.groupby("track_id_raw")["t_s"].agg(lambda s: s.max() - s.min()).rename("frag_raw_s")
            Tj = T.join(raw, on="track_id_raw").drop(columns="t_s")
            n0 = len(F)
            F = F.merge(Tj, left_on=["track_id", "clip_frame"], right_on=["track_id", "frame"], how="left")
            assert len(F) == n0, f"{clip}: features <-> tracks join is not 1:1"
            FT = pd.read_csv(cam_dir(site, camera) / "features" / f"{clip}_features_tracks.csv",
                             usecols=["track_id", "duration_s"]).rename(columns={"duration_s": "frag_s"})
            F = F.merge(FT, on="track_id", how="left")
            F["t"] = c["clip_start_s"] + F["t_s"]
            F = F[(F["t"] >= c["start_s"]) & (F["t"] <= c["end_s"])]  # coverage: recorded spans only

            # breaks at full frame rate, before sampling
            B = _clip_breaks(F, T, c["end_s"] - c["clip_start_s"], fp_inner, S["LOST_END_S"])
            B["t"] = c["clip_start_s"] + B["t_s"]
            B["clip_id"], B["date"] = clip, c["date"]
            bparts.append(B.drop(columns="t_s"))

            F["sec"] = np.floor(F["t"] * S["SAMPLE_FPS"]).astype(int)
            F = F.sort_values(["track_id", "t"]).drop_duplicates(["track_id", "sec"])
            F["clip_id"], F["date"] = clip, c["date"]
            F = F.merge(pres, on=["clip_id", "track_id"], how="left")
            if W is not None:  # windows carry the day-level track id, so join them on person_id + time
                F["person_id"] = F["person_id"].fillna("__none__")
                F = pd.merge_asof(F.sort_values("t"), W, left_on="t", right_on="center", by="person_id",
                                  direction="nearest", tolerance=S["WINDOW_TOL_S"])
                F["person_id"] = F["person_id"].replace("__none__", np.nan)
            if G is not None:
                F["gsec"] = np.floor(F["t"]).astype(int)
                F = F.merge(G, left_on=["person_id", "gsec"], right_on=["person_id", "sec"], how="left",
                            suffixes=("", "_g"))
            rep["clips"].append({"clip_id": clip, "rows_sampled": len(F), "repaired_breaks": int((B["kind"] == "repaired_break").sum()),
                                 "lost_tracks": int((B["kind"] == "lost_track").sum())})
            parts.append(F)

    D = pd.concat(parts, ignore_index=True)
    Bk = pd.concat(bparts, ignore_index=True).merge(pres, on=["clip_id", "track_id"], how="left")
    rep["rows_before_filters"] = len(D)
    if S["COUNTED_ONLY"]:
        rep["dropped"]["not counted"] = int((D["counted"] != True).sum())  # noqa: E712
        D, Bk = D[D["counted"] == True], Bk[Bk["counted"] == True]  # noqa: E712
    if not S["INCLUDE_IMAGE_ONLY"]:
        rep["dropped"]["image_only"] = int((D["image_only"] == True).sum())  # noqa: E712
        D, Bk = D[D["image_only"] != True], Bk[Bk["image_only"] != True]  # noqa: E712

    # per stitched track: how many repaired breaks, and did it end lost
    Bk = Bk.assign(camera=camera, dist_m=np.hypot(Bk["x_m"] - geo["x"], Bk["y_m"] - geo["y"]))
    per = Bk.groupby(["clip_id", "track_id"]).agg(
        n_repaired_breaks=("kind", lambda k: int((k == "repaired_break").sum())),
        ended_lost=("kind", lambda k: bool((k == "lost_track").any()))).reset_index()
    Bk = Bk.merge(per, on=["clip_id", "track_id"], how="left")[BREAK_COLUMNS]
    D = D.merge(per, on=["clip_id", "track_id"], how="left")
    D["n_repaired_breaks"] = D["n_repaired_breaks"].fillna(0).astype(int)
    D["ended_lost"] = D["ended_lost"].astype("boolean").fillna(False).astype(bool)

    src = D["position_source"].replace({"held_back": "held"})
    unknown = sorted(set(src.dropna()) - set(S["SOURCE_WEIGHT"]))
    if unknown:
        raise ValueError(f"position_source values with no SOURCE_WEIGHT: {unknown}")

    out = pd.DataFrame({
        "site": site, "camera": camera, "date": D["date"].values, "clip_id": D["clip_id"].values,
        "t": D["t"].values, "track_id": D["track_id"].values, "track_id_raw": D["track_id_raw"].values,
        "person_id": D["person_id"].values, "x_m": D["position_x"].values, "y_m": D["position_y"].values,
        "px_height": (D["y2"] - D["y1"]).values, "pos_source": src.values,
        "in_study_area": D["in_study_area"].astype(bool).values,
        "frag_s": D["frag_s"].values, "frag_raw_s": D["frag_raw_s"].values,
        "n_repaired_breaks": D["n_repaired_breaks"].values, "ended_lost": D["ended_lost"].values,
    })
    out["dist_m"] = np.hypot(out["x_m"] - geo["x"], out["y_m"] - geo["y"])

    # track_q = source weight x lost_q; lost_q = 1 / (1 + lost tracks per person-minute in the row's distance bin
    # / LOST_SCALE). Repaired breaks (the stitcher reconnected them) are a diagnostic only, not in confidence.
    bins = dist_bins(np.nanmax(out["dist_m"]), S["DIST_BIN_M"])
    rates = break_rates(out, Bk, bins, S["SAMPLE_FPS"])
    idx = np.clip(np.floor(out["dist_m"] / S["DIST_BIN_M"]), 0, len(rates) - 1)
    pm = out["dist_m"].notna().sum() / S["SAMPLE_FPS"] / 60.0
    overall = float((Bk["kind"] == "lost_track").sum() / pm) if pm else 0.0  # rows with no position: the overall rate
    lpm = np.where(out["dist_m"].notna(), rates["lost_per_min"].fillna(overall).to_numpy()[idx.fillna(0).astype(int)], overall)
    out["lost_per_min_bin"] = lpm
    out["lost_q"] = 1.0 / (1.0 + lpm / S["LOST_SCALE"])
    out["track_q"] = src.map(S["SOURCE_WEIGHT"]).fillna(0).to_numpy() * out["lost_q"]

    out["conf_L0"] = D["conf"].values
    out["conf_L1"] = out["conf_L0"] * out["track_q"]
    out["val_L1"] = np.where(D["moving"].isna(), None, np.where(D["moving"].astype(bool), "moving", "stationary"))
    if "sitting_status" in D:
        val, win, l2s, sit, stand, lean = _posture(D)
    else:  # no posture rule output for this camera yet
        n = len(D)
        val, win, l2s = np.full(n, "unsure"), np.zeros(n), np.full(n, "no_rule_output")
        sit = stand = lean = pd.Series(np.nan, index=D.index)
    out["val_L2"], out["l2_status"] = val, l2s
    out["conf_L2"] = out["conf_L1"] * win
    out["sit_conf"], out["stand_conf"], out["lean_conf"] = sit.values, stand.values, lean.values
    if "group_conf" in D:
        out["val_L3"] = np.where(D["group_conf"].notna(), "in_group", None)
        out["conf_L3"] = out["conf_L2"] * D["group_conf"].values
    else:
        out["val_L3"], out["conf_L3"] = None, np.nan
    for lv in LEVELS:
        out[f"conf_band_{lv}"] = conf_band(out[f"conf_{lv}"], S["CONF_BANDS"])
    out = out[COLUMNS]

    rep["rows"] = len(out)
    rep["people"] = int(out["person_id"].nunique())
    rep["pos_source"] = out["pos_source"].value_counts(dropna=False).to_dict()
    rep["l2_status"] = out["l2_status"].value_counts().to_dict()
    rep["breaks"] = Bk["kind"].value_counts().to_dict()
    rep["recorded_minutes"] = recorded_minutes(site, camera)
    out.to_parquet(out_dir / "detections.parquet", index=False)
    Bk.to_csv(out_dir / "breaks.csv", index=False)
    rates.to_csv(out_dir / "break_rates_by_dist.csv", index=False)
    json.dump(S, open(out_dir / "settings.json", "w"), indent=1)
    json.dump(rep, open(out_dir / "build_report.json", "w"), indent=1, default=str)
    return out, rep


def load_detections(site, cameras):
    """{camera: table}; a camera with no detections.parquet yet gets an empty table."""
    out = {}
    for cam in cameras:
        p = RESULTS / site / cam / "detections.parquet"
        out[cam] = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=COLUMNS)
    return out


def load_breaks(site, cameras):
    out = {}
    for cam in cameras:
        p = RESULTS / site / cam / "breaks.csv"
        out[cam] = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=BREAK_COLUMNS)
    return out


# ================================ binning ================================
def dist_bins(max_m, step):
    return np.arange(0, max_m + step, step)


PX_BINS = [0, 25, 50, 75, 100, 150, 200, 300, 400, 600, 1000, 2000]


def binned(df, x, y, bins, n_min):
    """Median + IQR of y per x bin. ok = n >= n_min."""
    d = df[[x, y]].dropna()
    cut = pd.cut(d[x], bins, right=False)
    g = d.groupby(cut, observed=False)[y]
    t = pd.DataFrame({"n": g.size(), "median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)})
    t["lo"] = [iv.left for iv in t.index]
    t["hi"] = [iv.right for iv in t.index]
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n"] >= n_min
    return t.reset_index(drop=True)


def share_by_bin(df, x, flag, bins, n_min):
    """Share of rows where `flag` is True per x bin (flag NaN rows left out)."""
    d = df[[x]].assign(f=flag).dropna()
    cut = pd.cut(d[x], bins, right=False)
    g = d.groupby(cut, observed=False)["f"]
    t = pd.DataFrame({"n": g.size(), "share": g.mean()})
    t["lo"] = [iv.left for iv in t.index]
    t["hi"] = [iv.right for iv in t.index]
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n"] >= n_min
    return t.reset_index(drop=True)


def reach(curve, threshold):
    """From a binned() table: the farthest bin (its far edge) with median >= threshold and n ok, and
    the contiguous reach (the far edge of the last passing bin before the first failing one, walking
    out from the camera, ignoring empty bins)."""
    ok = curve[curve["ok"]]
    passing = ok[ok["median"] >= threshold]
    far = float(passing["hi"].max()) if len(passing) else np.nan
    contig = np.nan
    for _, r in ok.sort_values("lo").iterrows():
        if r["median"] >= threshold:
            contig = float(r["hi"])
        else:
            break
    return far, contig


# ================================ hex grid ================================
def hex_axial(x, y, size_m):
    """Pointy-top hexes, neighbouring centres size_m apart. Returns integer axial (q, r)."""
    R = size_m / math.sqrt(3)  # centre to corner
    q = (math.sqrt(3) / 3 * x - y / 3) / R
    r = (2 / 3 * y) / R
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_z = ~fix_x & (dz >= dy)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return rx.astype(int), rz.astype(int)


def hex_center(q, r, size_m):
    R = size_m / math.sqrt(3)
    return R * math.sqrt(3) * (q + r / 2), R * 1.5 * r


def hex_verts(cx, cy, size_m):
    R = size_m / math.sqrt(3)
    a = np.radians(np.arange(6) * 60 + 30)
    return np.column_stack([cx + R * np.cos(a), cy + R * np.sin(a)])


def hex_cells(df, value, conf, size_m, n_min, footprint_poly=None):
    """Per hex: n, value (mean of `value`; for counts pass value=None), mean conf, and the haze
    opacity = mean conf x min(1, n / n_min). Hexes whose centre is outside footprint_poly are dropped."""
    from shapely.geometry import Point

    d = df.dropna(subset=["x_m", "y_m"]).copy()
    if d.empty:
        return pd.DataFrame(columns=["q", "r", "cx", "cy", "n", "value", "conf", "opacity"])
    d["q"], d["r"] = hex_axial(d["x_m"].to_numpy(), d["y_m"].to_numpy(), size_m)
    agg = {"n": ("x_m", "size"), "conf": (conf, "mean")}
    if value is not None:
        agg["value"] = (value, "mean")
    h = d.groupby(["q", "r"]).agg(**agg).reset_index()
    if value is None:
        h["value"] = h["n"]
    h["cx"], h["cy"] = zip(*[hex_center(q, r, size_m) for q, r in zip(h["q"], h["r"])])
    h["conf"] = h["conf"].fillna(0)
    h["opacity"] = h["conf"] * np.minimum(1, h["n"] / n_min)
    if footprint_poly is not None:
        h = h[[footprint_poly.contains(Point(x, y)) for x, y in zip(h["cx"], h["cy"])]]
    return h.reset_index(drop=True)


# ================================ plotting ================================
def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titlecolor": TEXT,
        "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 110,
    })


def ramp_cmap(ramp):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ramp", ramp)


def base_extent(site, cameras, margin=2.0):
    """Plot extent covering the base footprint and every camera's footprint and position."""
    xs, ys = [], []
    for cam in cameras:
        fp = footprint(site, cam)
        if fp is not None:
            x0, y0, x1, y1 = fp.bounds
            xs += [x0, x1]
            ys += [y0, y1]
        g = camera_ground_xy(site, cam)
        if g:
            xs.append(g["x"])
            ys.append(g["y"])
    return min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin


def draw_base(ax, site, base_camera, extent):
    """BASE MAP: the base camera's footprint (dashed) and its 7.1 traveler paths as thin outlines
    (the edge of the cells at least MIN_TRACKS travelers crossed). No density underlay."""
    rm = route_map(site, base_camera)
    if rm is not None:
        N = np.array(rm["n_tracks_per_cell"], float)
        cell = float(rm["settings"]["CELL_M"])
        x0, y0 = rm["origin"]
        ny, nx = N.shape
        xc, yc = x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell
        ax.contour(xc, yc, N, levels=[float(rm["settings"].get("MIN_TRACKS", 5))], colors=TEXT2,
                   linewidths=0.6, alpha=0.7, zorder=1)
    fp = footprint(site, base_camera)
    if fp is not None:
        x, y = fp.exterior.xy
        ax.plot(x, y, color=TEXT2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    frame_axes(ax, extent)


def frame_axes(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def draw_camera(ax, site, camera, rings_m=5, max_ring=40):
    """The camera's own footprint (solid outline), its ground position and distance rings."""
    from matplotlib.patches import Circle

    fp = footprint(site, camera)
    if fp is not None:
        x, y = fp.exterior.xy
        ax.plot(x, y, color=TEXT, lw=1.0, zorder=4)
    g = camera_ground_xy(site, camera)
    if g:
        ax.scatter([g["x"]], [g["y"]], marker="^", s=60, color=TEXT, zorder=6, clip_on=True)
        # ring labels along the bearing from the camera to its footprint, so they land on the map
        ang = math.atan2(fp.centroid.y - g["y"], fp.centroid.x - g["x"]) - 0.35 if fp is not None else math.pi / 4
        for r in range(rings_m, max_ring + 1, rings_m):
            ax.add_patch(Circle((g["x"], g["y"]), r, fill=False, lw=0.5, color=TEXT2, alpha=0.45, zorder=3))
            ax.text(g["x"] + r * math.cos(ang), g["y"] + r * math.sin(ang), f"{r} m", fontsize=6.5, color=TEXT2,
                    zorder=7, clip_on=True, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc=SURFACE, ec="none", alpha=0.8))


def hex_rgba(cells, cmap, vmax, n_min_map, bands):
    """The map's three channels. HUE = value (cmap). GREY = the band of the hex's mean confidence, in five
    steps (High = full colour ... Very low = nearly grey; BAND_GREY_MIX). PALENESS = rows: alpha = 0.15 +
    0.85 x min(1, n / n_min_map). A hex with rows but no value (e.g. every posture unsure) is grey.
    Returns (rgba, usable): usable is False for Not usable hexes (drawn as an outline)."""
    from matplotlib.colors import Normalize, to_rgb

    grey = np.array(to_rgb(UNSURE_GREY))
    v = cells["value"].to_numpy(float)
    base = np.tile(grey, (len(cells), 1))
    has = ~np.isnan(v)
    base[has] = cmap(Normalize(0, vmax, clip=True)(v[has]))[:, :3]
    names = [b[0] for b in bands]
    band = conf_band(cells["conf"], bands).to_numpy()
    mix = np.array([BAND_GREY_MIX[names.index(b)] if b in names else 0.9 for b in band])[:, None]
    rgb = base * (1 - mix) + grey * mix
    alpha = 0.15 + 0.85 * np.minimum(1, cells["n"].to_numpy(float) / n_min_map)
    return np.column_stack([rgb, alpha]), np.isin(band, names)


def draw_hexes(ax, cells, cmap, vmax, size_m, n_min, n_min_map, bands):
    """Filled hexes; outline only where n < n_min or the hex's mean confidence is Not usable."""
    from matplotlib.collections import PolyCollection

    if cells.empty:
        return
    rgba, usable = hex_rgba(cells, cmap, vmax, n_min_map, bands)
    solid = (cells["n"].to_numpy() >= n_min) & usable
    polys = [hex_verts(x, y, size_m * 0.98) for x, y in zip(cells["cx"], cells["cy"])]
    if solid.any():
        ax.add_collection(PolyCollection([p for p, s in zip(polys, solid) if s], facecolors=rgba[solid],
                                         edgecolors="none", zorder=5))
    if (~solid).any():
        out = rgba[~solid].copy()
        out[:, 3] = np.maximum(out[:, 3], 0.5)
        ax.add_collection(PolyCollection([p for p, s in zip(polys, solid) if not s], facecolors="none",
                                         edgecolors=out, linewidths=0.7, zorder=5))


def map_key(fig, rect, cmap, n_min, n_min_map, bands):
    """Legend: the five bands by name and % range (GREY steps), Not usable (outline), and paleness."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import RegularPolygon

    ax = fig.add_axes(rect)
    grey = np.array(to_rgb(UNSURE_GREY))
    col = np.array(cmap(0.8)[:3])
    rows = [(f"{b[0]}  {b[1]:.0%}–{b[2]:.0%}", col * (1 - m) + grey * m, True) for b, m in zip(bands, BAND_GREY_MIX)]
    rows.append((f"{NOT_USABLE}  <{bands[-1][1]:.0%}", grey, False))
    for k, (label, rgb, filled) in enumerate(rows):
        ax.add_patch(RegularPolygon((0, -k), 6, radius=0.42, facecolor=rgb if filled else "none",
                                    edgecolor="none" if filled else rgb, lw=0.8))
        ax.text(0.7, -k, label, va="center", fontsize=7.5, color=TEXT)
    for k, (a, label) in enumerate([(1.0, f"≥{n_min_map:g} rows"), (0.15 + 0.85 * 0.4, f"{int(n_min_map * 0.4)} rows"),
                                    (None, f"<{n_min} rows")]):
        x = 10.5
        rgb = col
        ax.add_patch(RegularPolygon((x, -k), 6, radius=0.42, facecolor=(*rgb, a) if a else "none",
                                    edgecolor="none" if a else (*rgb, 0.6), lw=0.8))
        ax.text(x + 0.7, -k, label, va="center", fontsize=7.5, color=TEXT)
    ax.text(0, 1.0, "confidence band (grey)", fontsize=7.5, color=TEXT2)
    ax.text(10.5, 1.0, "rows (pale)", fontsize=7.5, color=TEXT2)
    ax.set_xlim(-0.6, 15)
    ax.set_ylim(-len(rows) + 0.4, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0, -len(rows) - 0.2, "grey = the camera is unsure · pale = few people", fontsize=7.5, color=TEXT2)
    return ax


def unseen_panel(ax, camera, reason):
    ax.text(0.5, 0.5, f"{camera}\n{reason}", transform=ax.transAxes, ha="center", va="center", fontsize=9,
            color=TEXT2, bbox=dict(boxstyle="round,pad=0.5", fc=SURFACE, ec=GRID), zorder=10)


# ================================ per-level map values ================================
MAP_SPECS = {
    "L0": {"title": "Where were people seen, and how sure is the camera that they were there?",
           "what": "people-seconds per recorded minute", "ramp": BLUE_RAMP},
    "L1": {"title": "Where do people move and where do they stay, and how well can the camera follow them?",
           "what": "share of time moving", "ramp": ORANGE_RAMP},
    "L1_feet_hidden": {"title": "Where the camera can't see feet",
                       "what": "share of positions from the box or held (feet not seen)", "ramp": VIOLET_RAMP},
    "L2": {"title": "Where do people who stay sit or stand, and how sure is the camera of their posture?",
           "what": "sitting share (of sitting + standing; people staying only)", "ramp": AQUA_RAMP},
    "L3": {"title": "Where are people in groups, and how sure is the camera?",
           "what": "share of time in a group", "ramp": YELLOW_RAMP},
}


def map_frame(df, key):
    """Rows (x_m, y_m, value, conf) for one map. L0's value is a count, filled in per hex."""
    if key == "L2":
        df = df[df["val_L1"] == "stationary"]  # posture only applies to people staying
    d = df[["x_m", "y_m"]].copy()
    if key == "L0":
        d["conf"], d["value"] = df["conf_L0"].astype(float), np.nan
    elif key == "L1":
        d["conf"], d["value"] = df["conf_L1"].astype(float), df["val_L1"].map({"moving": 1.0, "stationary": 0.0})
    elif key == "L1_feet_hidden":
        d["conf"], d["value"] = df["conf_L0"].astype(float), df["pos_source"].isin(["box", "held"]).astype(float)
    elif key == "L2":
        d["conf"], d["value"] = df["conf_L2"].astype(float), df["val_L2"].map({"sitting": 1.0, "standing": 0.0})
    else:
        d["conf"] = df["conf_L3"].astype(float)
        d["value"] = np.where(df["conf_L3"].notna(), (df["val_L3"] == "in_group").astype(float), np.nan)
    return d


def map_cells(df, key, size_m, n_min, fp, minutes, sample_fps):
    d = map_frame(df, key)
    if key == "L3" and d["conf"].isna().all():
        return pd.DataFrame(columns=["q", "r", "cx", "cy", "n", "value", "conf", "opacity"])
    cells = hex_cells(d, None if key == "L0" else "value", "conf", size_m, n_min, fp)
    if key == "L0" and len(cells):
        cells["value"] = cells["n"] / sample_fps / max(minutes, 1e-9)
    return cells


def map_figure(site, cameras, dets, key, base_camera, size_m=1.0, n_min=30, n_min_map=100, sample_fps=1, bands=None):
    """One map, cameras side by side, on the base camera's footprint + path outlines. Hexes only inside
    each camera's own footprint, so unseen never looks like empty. Returns (fig, {camera: cells})."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    spec = MAP_SPECS[key]
    bands = bands or DEFAULTS["CONF_BANDS"]
    cmap = ramp_cmap(spec["ramp"])
    ext = base_extent(site, [c for c in cameras if camera_status(site, c) == "ready"] or [base_camera])
    fig, axes = plt.subplots(1, len(cameras), figsize=(5.2 * len(cameras) + 1.2, 5.6), squeeze=False)
    fig.subplots_adjust(bottom=0.28, top=0.86, wspace=0.18)
    cells_by = {}
    for cam in cameras:
        d = dets.get(cam, pd.DataFrame())
        if len(d):
            cells_by[cam] = map_cells(d, key, size_m, n_min, footprint(site, cam), recorded_minutes(site, cam), sample_fps)
    filled = [c["value"].dropna() for c in cells_by.values() if len(c)]
    vals = pd.concat(filled, ignore_index=True) if filled else pd.Series(dtype=float)
    vmax = float(np.nanpercentile(vals, 95)) if key == "L0" and len(vals) else 1.0
    for ax, cam in zip(axes[0], cameras):
        ax.set_title(cam, loc="left")
        status = camera_status(site, cam)
        if status != "ready" or not len(dets.get(cam, [])):  # only its own footprint (if any) and a note
            frame_axes(ax, ext)
            fp = footprint(site, cam)
            if fp is not None:
                ax.plot(*fp.exterior.xy, color=TEXT, lw=1.0)
            unseen_panel(ax, cam, "not processed yet")
            continue
        draw_base(ax, site, base_camera, ext)
        draw_camera(ax, site, cam)
        c = cells_by.get(cam, pd.DataFrame())
        if len(c):
            draw_hexes(ax, c, cmap, vmax, size_m, n_min, n_min_map, bands)
            ax.set_title(f"{cam}  ·  {int(c['n'].sum()):,} rows", loc="left")
        else:
            unseen_panel(ax, cam, f"no {key} output yet")
    fig.suptitle(spec["title"], x=0.02, ha="left", fontsize=11, color=TEXT)
    cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), cmap), ax=axes[0].tolist(), shrink=0.6, pad=0.02)
    cb.set_label(spec["what"], color=TEXT2)
    cb.outline.set_visible(False)
    map_key(fig, [0.03, 0.0, 0.36, 0.2], cmap, n_min, n_min_map, bands)
    fig.text(0.42, 0.06, f"dashed = {base_camera} footprint · thin lines = 7.1 traveler paths · solid = each camera's "
             f"footprint\n▲ camera, rings every 5 m · outline-only hex = fewer than {n_min} rows or Not usable",
             fontsize=7.5, color=TEXT2)
    return fig, cells_by


def plot_binned(ax, t, color, label, band=True, y="median"):
    """Line over bins with n >= n_min (solid), thin dashed where n < n_min, optional IQR band."""
    ok = t[t["ok"]]
    if band and len(ok) and "q25" in t:
        ax.fill_between(ok["mid"], ok["q25"], ok["q75"], color=color, alpha=0.15, lw=0)
    few = t[t["n"] > 0]
    ax.plot(few["mid"], few[y], color=color, lw=1, ls=(0, (2, 2)), alpha=0.5)
    ax.plot(ok["mid"], ok[y], color=color, lw=2, label=label, marker="o", ms=4)


# ================================ L1 / L2 measures ================================
def movement_flips(df, sample_fps, min_visible_s=60):
    """Rows of people visible >= min_visible_s, with flip = val_L1 changed since the same track's
    previous sampled row (rows more than 2 samples apart don't count as consecutive)."""
    d = df.dropna(subset=["val_L1"]).sort_values(["clip_id", "track_id", "t"])
    vis = d.groupby("person_id")["t"].transform("size") / sample_fps
    d = d[vis >= min_visible_s].copy()
    g = d.groupby(["clip_id", "track_id"])
    prev, pt = g["val_L1"].shift(), g["t"].shift()
    d["flip"] = prev.notna() & (prev != d["val_L1"]) & ((d["t"] - pt) <= 2.0 / sample_fps)
    return d


def per_min_by_bin(d, flag, bins, sample_fps, n_min):
    """Events (flag True) per person-minute of rows, per distance bin."""
    d = d.dropna(subset=["dist_m"])
    g = d.assign(f=flag.loc[d.index]).groupby(pd.cut(d["dist_m"], bins, right=False), observed=False)["f"]
    t = pd.DataFrame({"n": g.size(), "events": g.sum()})
    t["per_min"] = t["events"] / (t["n"] / sample_fps / 60.0).replace(0, np.nan)
    t["lo"] = [iv.left for iv in t.index]
    t["hi"] = [iv.right for iv in t.index]
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n"] >= n_min
    return t.reset_index(drop=True)


def l2_curve(df, bins, n_min):
    """Posture by distance, people staying only (val_L1 == stationary; moving = posture not applicable).
    decided_share = share with a posture (val_L2 != unsure); conf_when_decided = median conf_L2 over those."""
    st = df[(df["val_L1"] == "stationary")].dropna(subset=["dist_m"])
    dec = st["val_L2"] != "unsure"
    cut = pd.cut(st["dist_m"], bins, right=False)
    g = st.assign(dec=dec).groupby(cut, observed=False)
    t = pd.DataFrame({"n": g.size(), "decided_share": g["dec"].mean(), "n_decided": g["dec"].sum()})
    t["conf_when_decided"] = st[dec].groupby(cut[dec], observed=False)["conf_L2"].median()
    t["lo"] = [iv.left for iv in t.index]
    t["hi"] = [iv.right for iv in t.index]
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n"] >= n_min
    t["conf_ok"] = t["n_decided"] >= n_min
    return t.reset_index(drop=True)


def l2_reach(t, decided_min, threshold):
    """Walking out from the camera over bins with n >= n_min: the far edge of the last bin before the first
    failure where decided_share >= decided_min AND conf_when_decided >= threshold (with n_decided >= n_min).
    Returns (contiguous reach, farthest passing bin, decided_share and conf_when_decided at the reach bin)."""
    ok = t[t["ok"]].sort_values("lo")
    passes = (ok["decided_share"] >= decided_min) & (ok["conf_when_decided"] >= threshold) & ok["conf_ok"]
    contig, at = np.nan, None
    for i, p in passes.items():
        if not p:
            break
        contig, at = float(ok.loc[i, "hi"]), ok.loc[i]
    far = float(ok.loc[passes[passes].index, "hi"].max()) if passes.any() else np.nan
    return contig, far, (float(at["decided_share"]) if at is not None else np.nan), \
        (float(at["conf_when_decided"]) if at is not None else np.nan)


def feet_hidden_bins(df, bins, n_min, ratio=2.0):
    """Distance bins whose box share is more than `ratio` x the mean of their neighbours' (bins with n >= n_min)."""
    t = share_by_bin(df.dropna(subset=["dist_m"]), "dist_m", df.dropna(subset=["dist_m"])["pos_source"] == "box", bins, n_min)
    t = t[t["ok"]].reset_index(drop=True)
    flags = []
    for i, r in t.iterrows():
        nb = [t.loc[j, "share"] for j in (i - 1, i + 1) if 0 <= j < len(t)]
        if nb and r["share"] > ratio * np.mean(nb):
            flags.append(r)
    return pd.DataFrame(flags)


# ================================ confidence bands ================================
def band_names(bands):
    return [b[0] for b in bands] + [NOT_USABLE]


def conf_band(conf, bands):
    """Band name per confidence: lower bound inclusive, upper exclusive, the top band includes 1.0;
    below the lowest band = Not usable; NaN stays NaN (the level has no output)."""
    c = pd.Series(conf, dtype=float)
    out = pd.Series(np.where(c.notna(), NOT_USABLE, None), index=c.index, dtype=object)
    top = max(b[2] for b in bands)
    for name, lo, hi in bands:
        out[(c >= lo) & ((c < hi) | ((hi >= top) & (c <= hi)))] = name
    return out


def band_shares(df, x, band_col, bins, n_min, bands):
    """Per x bin: n and the share of rows in each band (High ... Very low, Not usable); rows with no band left out."""
    d = df[[x, band_col]].dropna()
    cut = pd.cut(d[x], bins, right=False)
    ct = pd.crosstab(cut, d[band_col]).reindex(columns=band_names(bands), fill_value=0)
    ct = ct.reindex(pd.IntervalIndex.from_breaks(bins, closed="left"), fill_value=0)
    n = ct.sum(axis=1)
    t = ct.div(n.replace(0, np.nan), axis=0).fillna(0)
    t.insert(0, "n", n)
    t.insert(0, "hi", [iv.right for iv in t.index])
    t.insert(0, "lo", [iv.left for iv in t.index])
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n"] >= n_min
    return t.reset_index(drop=True)


def share_at_or_better(t, min_band, bands):
    names = [b[0] for b in bands]
    return t[names[: names.index(min_band) + 1]].sum(axis=1)


def band_reach(t, min_band, share, bands):
    """Walking out from the camera over bins with n >= n_min: the far edge of the last bin, before the first
    failure, where at least `share` of rows are at min_band or better. Returns (reach_m, share of High there)."""
    ok = t[t["ok"]].sort_values("lo")
    good = share_at_or_better(ok, min_band, bands) >= share
    reach_m, high = np.nan, np.nan
    for i, g in good.items():
        if not g:
            break
        reach_m, high = float(ok.loc[i, "hi"]), float(ok.loc[i, bands[0][0]])
    return reach_m, high


def plot_band_stack(ax, t, level, bands, width, n_min, show_n=True, x="mid", reach_m=None, label=None):
    """100% stacked bars per bin, High at the bottom (darkest), Not usable on top (light neutral). Bins with
    n < n_min are drawn faint. n per bin small along the top."""
    colors = BAND_COLORS[level] + [NOT_USABLE_COLOR]
    bottom = np.zeros(len(t))
    alpha = np.where(t["ok"], 1.0, 0.3)
    for name, colr in zip(band_names(bands), colors):
        h = t[name].to_numpy()
        for xi, hi_, b, a in zip(t[x], h, bottom, alpha):
            if hi_ > 0:
                ax.bar(xi, hi_, bottom=b, width=width, color=colr, alpha=a, edgecolor="white", linewidth=0.6)
        bottom += h
    if show_n:
        for xi, n in zip(t[x], t["n"]):
            if n > 0:
                ax.text(xi, 1.015, f"{int(n):,}" if n < 1000 else f"{n / 1000:.0f}k", ha="center", va="bottom",
                        fontsize=5.8, color=TEXT2)
    if reach_m is not None and reach_m == reach_m:
        ax.plot([reach_m, reach_m], [-0.04, 1.0], color=TEXT, lw=1.6, zorder=6)
        ax.text(reach_m, -0.06, f"{label or level} reach {reach_m:g} m", ha="center", va="top", fontsize=7.5,
                color=TEXT, fontweight="bold")
    ax.set_ylim(0, 1.09)
    ax.grid(axis="x", visible=False)


def unsure_bars(ax, u, width, labels=True):
    """Share of staying people left unsure per bin (grey bars; faint where n < n_min)."""
    from matplotlib.colors import to_rgb

    cols = [(*to_rgb(UNSURE_GREY), 1.0 if ok else 0.3) for ok in u["ok"]]
    ax.bar(u["mid"], u["share"].fillna(0), width=width, color=cols)
    if labels:
        for _, r in u[u["n"] > 0].iterrows():
            ax.text(r["mid"], min(r["share"], 0.85) + 0.03, f"{r['share']:.0%}", ha="center", fontsize=6.5, color=TEXT2)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)


def band_legend(ax, level, bands, loc="upper left", bbox=(1.01, 1)):
    from matplotlib.patches import Patch

    colors = BAND_COLORS[level] + [NOT_USABLE_COLOR]
    labels = [f"{b[0]} {b[1]:.0%}–{b[2]:.0%}" for b in bands] + [f"{NOT_USABLE} <{bands[-1][1]:.0%}"]
    ax.legend([Patch(color=c) for c in colors], labels, fontsize=7, loc=loc, bbox_to_anchor=bbox, title_fontsize=7)


def cross_match(a, b, radius_m, footprint_overlap=None):
    """Match people seen by two cameras in the same second (Hungarian, within radius_m on the ground).
    a, b: detection tables already on a shared clock (column `t`). Rows outside footprint_overlap are
    left out, so a person only one camera could see doesn't count as a miss.
    Returns a's rows with the matched b row's values (b_* columns, NaN when unmatched)."""
    from scipy.optimize import linear_sum_assignment
    from shapely import contains_xy

    a = a.dropna(subset=["x_m", "y_m"]).copy()
    b = b.dropna(subset=["x_m", "y_m"]).copy()
    if footprint_overlap is not None:
        a = a[contains_xy(footprint_overlap, a["x_m"], a["y_m"])]
        b = b[contains_xy(footprint_overlap, b["x_m"], b["y_m"])]
    a["sec"], b["sec"] = np.floor(a["t"]).astype(int), np.floor(b["t"]).astype(int)
    a = a.reset_index(drop=True)
    keep = ["x_m", "y_m", "dist_m", "val_L1", "val_L2", "val_L3", "conf_L0", "conf_L1", "conf_L2", "conf_L3"]
    out = pd.DataFrame(np.nan, index=a.index, columns=["b_" + k for k in keep], dtype=object)
    bg = dict(tuple(b.groupby("sec")))
    for sec, ga in a.groupby("sec"):
        gb = bg.get(sec)
        if gb is None:
            continue
        D = np.hypot(ga["x_m"].to_numpy()[:, None] - gb["x_m"].to_numpy()[None, :],
                     ga["y_m"].to_numpy()[:, None] - gb["y_m"].to_numpy()[None, :])
        cost = np.where(D <= radius_m, D, 1e6)
        ia, ib = linear_sum_assignment(cost)
        good = cost[ia, ib] <= radius_m
        out.loc[ga.index[ia[good]]] = gb.iloc[ib[good]][keep].to_numpy()
    a = pd.concat([a, out], axis=1)
    a["matched"] = a["b_x_m"].notna()
    a["match_dist_m"] = np.hypot(a["x_m"] - a["b_x_m"].astype(float), a["y_m"] - a["b_y_m"].astype(float))
    return a


def agreement_by_distance(m, bins, n_min):
    """Per distance bin (from camera a): L0 = share of a's people that b also saw; L1/L2/L3 = share of
    matched pairs with the same value (L2: only where both decided sitting/standing)."""
    rows = []
    cut = pd.cut(m["dist_m"], bins, right=False)
    for iv, g in m.groupby(cut, observed=False):
        mm = g[g["matched"]]
        r = {"lo": iv.left, "hi": iv.right, "n_a": len(g), "n_matched": len(mm), "L0": g["matched"].mean() if len(g) else np.nan}
        l1 = mm.dropna(subset=["val_L1", "b_val_L1"])
        r["L1"], r["n_L1"] = ((l1["val_L1"] == l1["b_val_L1"]).mean() if len(l1) else np.nan), len(l1)
        dec = {"sitting", "standing"}
        l2 = mm[mm["val_L2"].isin(dec) & mm["b_val_L2"].isin(dec)]
        r["L2"], r["n_L2"] = ((l2["val_L2"] == l2["b_val_L2"]).mean() if len(l2) else np.nan), len(l2)
        l3 = mm.dropna(subset=["conf_L3", "b_conf_L3"])
        r["L3"], r["n_L3"] = ((l3["val_L3"] == l3["b_val_L3"]).mean() if len(l3) else np.nan), len(l3)
        rows.append(r)
    t = pd.DataFrame(rows)
    t["mid"] = (t["lo"] + t["hi"]) / 2
    t["ok"] = t["n_a"] >= n_min
    return t
