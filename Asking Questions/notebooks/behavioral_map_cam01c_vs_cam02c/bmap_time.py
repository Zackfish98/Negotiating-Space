"""Helpers for behavioral_map_cam01c_vs_cam02c.ipynb: the behavioral map of cam01c (GoPro) and cam02c (ESP32) on
2026-12-02, whole session and over time. Not pipeline step 8.x and no shared code changed: reads 8.0's tables
(through report_utils), 7.2 route maps, coverage and cam02c's clock_sync.csv, and imports the cam01a_vs_cam01c
folder's bmap_lib.py read-only.

Views (where each camera's data is kept):
  whole    each camera's own study area
  detect   each camera inside DETECT[cam] = its footprint ∩ the base camera's study area: the base camera (cam01c) on
           its whole study area, cam02c on the part of it cam02c can see. Drawn in every detect figure / GIF, with
           the overlap (both cameras detect) outlined dashed.
  overlap  only where both cameras detect. Kept in the data files for numbers (per-hex agreement); not drawn.

Stages:
  load(S)          tables, selection, places; TIME_MATCH "clip_seconds" keeps only the base camera's seconds inside
                   the other camera's clips (both sampled at the same moments)
  build_data(...)  -> results/data/: instances_windowed.parquet, hex_windows.parquet, windows.csv, clips.csv,
                   settings.json. hex_windows holds every minute (set "minute") plus the morph windows, the blocks and
                   the whole session, so any whole-minute window can be summed from the minute rows.
  render / make_gif / blocks_figure   drawn from those files only, no rebuild
  session_figure   whole-session maps (variant B layers) from the loaded tables
  paths_figure / make_paths_gif       walking and Traveling Through paths, whole session or per window

Positions in meters only. No camera frames and no images of people.
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "project_config.py").exists())
for _p in (ROOT, ROOT / "Naming_Behaviors", HERE.parent / "behavioral_map_cam01a_vs_cam01c"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import report_utils as ru  # noqa: E402
_dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave no __pycache__ in the cam01a_vs_cam01c folder
import bmap_lib as bl  # noqa: E402  (read-only import from the cam01a_vs_cam01c folder)
sys.dont_write_bytecode = _dwb

RESULTS = HERE  # figures and GIFs beside the notebook (Asking Questions convention)
DATA = HERE / "results" / "data"
FRAMES = HERE / "frames"

# same colours as the cam01a_vs_cam01c notebook (8.1's colour per behavior)
COLOR = {"sitting": "#1b9e77", "standing": "#7570b3", "traveling_through": "#2166ac"}
PATH_COLOR = "#08306b"   # Traveling Through: the only blue (Blues family); "newest minutes" lines
TT_SWATCH = "#2166ac"    # legend swatch / route-map flow lines
WALK_COLOR, WALK_RECENT = "#8c8c8c", "#4d4d4d"   # other moving: neutral grey, no blue cast
TT_DRAW_DEFAULT, TT_RASTER_DEFAULT = "density", 0.1

# Movement style "D2", one definition for every map (levels_lib imports it). Hue AND weight separate the two:
# other movement = thin warm sand hairlines; Traveling Through = heavier cool blue lines (all selected paths).
DRAW = {
    "MOVE_DRAW": "lines",        # "lines" (D2) or "density" (Traveling Through density + grey other-movement hexes)
    "OTHER_COLOR": "#b59b6e",    # moving, not Traveling Through: sand
    "TT_COLOR": "#2166ac",       # Traveling Through: blue (also cam02c's route-map flow lines)
    "OTHER_ALPHA": 0.5, "TT_ALPHA": 0.5,   # TT 0.7 fused the whole-session lanes into solid slabs
    "OTHER_LW": 0.35, "TT_LW": 1.1,
    "OTHER_RECENT": "#7d6540", "TT_RECENT": "#08306b",  # paths GIF, newest minutes
    "RECENT_LW_K": 1.4, "RECENT_ALPHA": 0.9,
    "ALPHA_CAP": 0.9,            # per-recorded-minute scaling never goes above this
    "PATH_ALPHA_PER_REC_MIN": True,
    "MIN_WALK_M": 1.5,           # other-movement pieces shorter than this (m) are dropped
    "TT_RASTER_M": 0.1,          # density mode only
}


def set_style(**kw):
    """Set the movement style from a notebook's SETTINGS (unknown keys are ignored)."""
    DRAW.update({k: v for k, v in kw.items() if k in DRAW})


def lines_mode():
    return DRAW["MOVE_DRAW"] == "lines"


def move_handles(other_label="moving, not Traveling Through", tt_label=None, flow=False):
    """Legend entries that match the drawn lines."""
    from matplotlib.lines import Line2D
    h = [(Line2D([], [], color=DRAW["OTHER_COLOR"], lw=1.2), other_label)]
    if tt_label is not False:
        h.append((Line2D([], [], color=DRAW["TT_COLOR"], lw=2.0, solid_capstyle="round"),
                  tt_label or "Traveling Through (conf ≥ 0.8, all paths)"))
    if flow:
        h.append((Line2D([], [], color=DRAW["TT_COLOR"], lw=2.6, alpha=0.8), "cam02c traveler flow (route map)"))
    return h
OTHER_CMAP = bl.ramp("#6e6e6e", light="#f4f4f4", name="other")
SIT_CMAP = bl.ramp(COLOR["sitting"], name="sit")
TRAVEL_CMAP = bl.ramp(COLOR["traveling_through"], name="travel")
CMAPS = {"other_movement": OTHER_CMAP, "traveler": TRAVEL_CMAP, "sitting": SIT_CMAP}
LAYERS = ["sitting", "standing", "other_movement", "traveler"]
VIEWS = ["whole", "detect", "overlap"]
VIEW_TITLE = {"whole": "whole study areas",
              "detect": "detectable area (cam01c = its whole study area; dashed = both cameras detect)",
              "overlap": "overlap only"}
CONF_BANDS = [("High", 0.80), ("Good", 0.60), ("Fair", 0.40), ("Low", 0.25), ("Very low", 0.10)]  # camera_depth_distance's
SQ3 = math.sqrt(3)
CAM02C_PATH_NOTE = ("cam02c's paths are clip-length fragments (≈10 s, one clip every 32.2 s): they show where movement "
                    "goes, not whole routes; most of its crossings are too short to score as Traveling Through, so expect "
                    "mostly sand (other walking).")


# ------------------------------------------------------------------ small helpers
def fmt(s):
    s = int(round(float(s)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}"


def fmt_s(s):
    s = int(round(float(s)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def tag(S):
    return f"{S['SITE']}_{'_'.join(S['CAMERAS'])}"


def conf_band(c):
    c = np.asarray(c, float)
    out = np.full(c.shape, "Not usable", dtype=object)
    for name, lo in reversed(CONF_BANDS):
        out[c >= lo] = name
    out[~np.isfinite(c)] = ""
    return out


def hex_axial(x, y, size_m):
    """Pointy-top hexes, neighbouring centres size_m apart -> integer axial (q, r) (camera_depth_distance's grid)."""
    R = size_m / SQ3
    q = (SQ3 / 3 * np.asarray(x, float) - np.asarray(y, float) / 3) / R
    r = (2 / 3 * np.asarray(y, float)) / R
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
    R = size_m / SQ3
    return R * SQ3 * (np.asarray(q) + np.asarray(r) / 2), R * 1.5 * np.asarray(r)


def hex_verts(cx, cy, size_m):
    R = size_m / SQ3
    a = np.radians(np.arange(6) * 60 + 30)
    return np.stack([np.column_stack([x + R * np.cos(a), y + R * np.sin(a)]) for x, y in zip(cx, cy)]) if len(cx) else np.zeros((0, 6, 2))


def poly_patch(ax, poly):
    """A clip patch (data coordinates) for a shapely Polygon / MultiPolygon."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    verts, codes = [], []
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty or not hasattr(g, "exterior"):
            continue
        xy = np.asarray(g.exterior.coords)
        verts.append(xy)
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    if not verts:
        return None
    return PathPatch(MPath(np.vstack(verts), codes), transform=ax.transData, fc="none", ec="none")


# ------------------------------------------------------------------ time and coverage
def clip_status(site, camera):
    """cam02c-style clock sync: clip_id -> status (anchor / interpolated / extrapolated). None when the camera has
    no clock_sync.csv (it runs on its own clock, e.g. cam01c)."""
    p = ROOT / "Data" / "Sites" / site / camera / "clock_sync" / "clock_sync.csv"
    if not p.exists():
        return None
    cs = pd.read_csv(p)
    return cs[["clip_id", "start_s", "duration_s", "status"]].rename(columns={"start_s": "sync_start_s"})


def clips_table(cov, site, cameras):
    """Processed clips (coverage.csv) per camera with the clock-sync status of each (own clock = 'own clock')."""
    rows = []
    for c in cameras:
        d = cov[(cov.camera == c) & (cov.processed == True)][["camera", "clip_id", "start_s", "end_s", "duration_s"]].copy()  # noqa: E712
        st = clip_status(site, c)
        d["status"] = d.clip_id.map(dict(zip(st.clip_id, st.status))) if st is not None else "own clock"
        rows.append(d)
    return pd.concat(rows, ignore_index=True).sort_values(["camera", "start_s"]).reset_index(drop=True)


def rec_seconds(clips, camera, a, b):
    c = clips[clips.camera == camera]
    return float((np.minimum(c.end_s, b) - np.maximum(c.start_s, a)).clip(lower=0).sum())


def segments(clips, camera, join_gap_s):
    """Recorded spans merged across pauses up to join_gap_s (cam02c records ~10 s every 32.2 s)."""
    c = clips[clips.camera == camera].sort_values("start_s")
    out = []
    for a, b in zip(c.start_s, c.end_s):
        if out and a - out[-1][1] <= join_gap_s:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in out]


def both_recorded_span(clips, cameras, join_gap_s):
    """The longest span inside the recorded segments of every camera: (a, b, a whole minute up, b whole minute down)."""
    spans = [(-np.inf, np.inf)]
    for c in cameras:
        segs = segments(clips, c, join_gap_s)
        spans = [(max(a, s), min(b, e)) for a, b in spans for s, e in segs if min(b, e) > max(a, s)]
    if not spans:
        return None
    a, b = max(spans, key=lambda t: t[1] - t[0])
    return a, b, math.ceil(a / 60) * 60, math.floor(b / 60) * 60


def equal_blocks(span, n, override=None):
    """n equal blocks (whole minutes) of the span both cameras recorded, as [(a_s, b_s), ...]; override = a list of
    clock pairs [("13:40", "14:00"), ...] used as given."""
    if override:
        return [(bl.clock_s(a), bl.clock_s(b)) for a, b in override]
    m0, m1 = int(span[2] // 60), int(span[3] // 60)
    edges = [m0 + round(k * (m1 - m0) / n) for k in range(n + 1)]
    return [(edges[k] * 60, edges[k + 1] * 60) for k in range(n)]


def clip_share(clips, camera, a, b, status="extrapolated"):
    c = clips[(clips.camera == camera) & (clips.end_s > a) & (clips.start_s < b)]
    c = c.drop_duplicates("clip_id")
    return (float((c.status == status).mean()) if len(c) else np.nan), len(c)


def span_array(clips, camera):
    """Sorted (start, end) array of one camera's clip spans."""
    c = clips[clips.camera == camera].sort_values("start_s")
    return c[["start_s", "end_s"]].to_numpy(float)


def in_spans(t, spans):
    """Boolean: each t inside one of the (sorted, disjoint) spans [start, end)."""
    t = np.asarray(t, float)
    i = np.searchsorted(spans[:, 0], t, side="right") - 1
    ok = i >= 0
    out = np.zeros(len(t), bool)
    out[ok] = t[ok] < spans[i[ok], 1]
    return out


def intersect_spans(a, b, spans):
    """[(s, e), ...]: the parts of [a, b) inside the spans."""
    out = []
    i = int(np.searchsorted(spans[:, 1], a, side="right"))
    for s, e in spans[i:]:
        if s >= b:
            break
        lo, hi = max(a, s), min(b, e)
        if hi > lo:
            out.append((lo, hi))
    return out


# ------------------------------------------------------------------ load and select
def load(S):
    """Tables, selection, places. S = the notebook's SETTINGS as a dict.
    TIME_MATCH "span": each camera uses all its own recorded seconds. "clip_seconds": the base camera keeps only the
    seconds inside the other camera's clips (instances: their parts inside; path and movement seconds inside; its clip
    table becomes the intersection), so both cameras are sampled at the same moments."""
    site, cams, base = S["SITE"], S["CAMERAS"], S["BASE_CAMERA"]
    T = ru.load_tables(site)
    I, COV, PATHS, MOVE = T["instances"], T["coverage"], T["paths"], T["movement"]
    SEL = ru.select(I, behaviors=S["BEHAVIORS"], cameras=cams, dates=None, statuses=S["STATUSES"],
                    min_confidence=S["MIN_CONFIDENCE"], counted_only=S["COUNTED_ONLY"],
                    include_image_only=S["INCLUDE_IMAGE_ONLY"], include_censored=S["INCLUDE_CENSORED"],
                    rule_versions=S["RULE_VERSIONS"])
    clips = clips_table(COV, site, cams)
    TT = SEL[SEL.behavior == "traveling_through"]
    TT_PATHS = PATHS[PATHS.instance_id.isin(TT.instance_id)].merge(
        TT[["instance_id", "person_id", "camera", "confidence", "clip_id"]].rename(columns={"person_id": "tt_person"}),
        on="instance_id").dropna(subset=["x", "y"])
    MV = MOVE[MOVE.camera.isin(cams) & (MOVE.in_study_area == True)]  # noqa: E712
    if S["COUNTED_ONLY"]:
        MV = MV[MV.counted == True]  # noqa: E712
    if not S["INCLUDE_IMAGE_ONLY"]:
        MV = MV[MV.image_only != True]  # noqa: E712
    MV = MV.dropna(subset=["x", "y"])
    OTHER, REMOVED = {}, {}
    for c in cams:
        stops = SEL[(SEL.camera == c) & SEL.behavior.isin(["sitting", "standing"])]
        OTHER[c], REMOVED[c] = bl.remove_shown(MV[MV.camera == c], stops, TT_PATHS[TT_PATHS.camera == c])
    match = S.get("TIME_MATCH", "span")
    MATCH = None
    if match == "clip_seconds":
        other = [c for c in cams if c != base and (clips[clips.camera == c].status != "own clock").any()]
        if not other:
            raise ValueError("TIME_MATCH clip_seconds needs a camera with clip-based recording (clock_sync.csv)")
        spans = span_array(clips, other[0])
        MATCH = {"base": base, "clip_camera": other[0], "spans": spans}
        keep = (SEL.camera != base).to_numpy()
        keep |= np.array([bool(intersect_spans(a, b, spans)) for a, b in zip(SEL.start_s, SEL.end_s)], bool)
        SEL = SEL[keep]
        TT_PATHS = TT_PATHS[(TT_PATHS.camera != base) | in_spans(TT_PATHS.t_s, spans)]
        OTHER[base] = OTHER[base][in_spans(OTHER[base].t_s, spans)]
        rows = []
        for r in clips[clips.camera == base].itertuples(index=False):
            for s, e in intersect_spans(r.start_s, r.end_s, spans):
                rows.append({"camera": base, "clip_id": r.clip_id, "start_s": s, "end_s": e, "duration_s": e - s,
                             "status": r.status})
        clips = pd.concat([clips[clips.camera != base], pd.DataFrame(rows)], ignore_index=True).sort_values(
            ["camera", "start_s"]).reset_index(drop=True)
    elif match != "span":
        raise ValueError(f"TIME_MATCH must be 'span' or 'clip_seconds', not {match!r}")
    AREAS = bl.study_areas(site, cams)
    DETECT = {c: AREAS[c].intersection(AREAS[base]) for c in cams}  # what each camera can detect inside the base study area
    OVERLAP = DETECT[cams[0]]
    for c in cams[1:]:
        OVERLAP = OVERLAP.intersection(DETECT[c])
    return {"I": I, "SEL": SEL, "COV": COV, "clips": clips, "TT_PATHS": TT_PATHS, "MV": MV, "OTHER": OTHER,
            "REMOVED": REMOVED, "AREAS": AREAS, "DETECT": DETECT, "OVERLAP": OVERLAP,
            "EXT": ru.plan_extent(site, cams), "MOVE": MOVE, "MATCH": MATCH, "TIME_MATCH": match}


def inside_detect(df, DETECT):
    """Rows of df (camera, x, y) inside their own camera's DETECT polygon."""
    out = np.zeros(len(df), bool)
    cam = df["camera"].to_numpy()
    for c, poly in DETECT.items():
        m = cam == c
        if m.any():
            out[m] = bl.inside(df[m], poly)
    return out


# ------------------------------------------------------------------ data files
def instances_windowed(B, S):
    d = B["SEL"][["instance_id", "camera", "date", "behavior", "person_id", "clip_id", "start_s", "end_s", "duration_s",
                  "x", "y", "confidence", "censored_start", "censored_end"]].copy()
    d["clock_s"] = (d.start_s + d.end_s) / 2
    d["clock"] = d.clock_s.map(fmt_s)
    d["conf"] = d.confidence
    d["conf_band"] = conf_band(d.confidence)
    st = dict(zip(B["clips"].clip_id, B["clips"].status))
    d["clip_status"] = d.clip_id.map(st)
    tt = (d.behavior == "traveling_through").to_numpy()
    tp = B["TT_PATHS"]
    d["in_overlap"] = bl.inside(d, B["OVERLAP"])
    d["in_detect"] = inside_detect(d, B["DETECT"])
    # a traveler counts in an area if any second of its path is in it
    ov_tt = set(tp[bl.inside(tp, B["OVERLAP"])].instance_id)
    de_tt = set(tp[inside_detect(tp, B["DETECT"])].instance_id)
    d.loc[tt, "in_overlap"] = d.loc[tt, "instance_id"].isin(ov_tt)
    d.loc[tt, "in_detect"] = d.loc[tt, "instance_id"].isin(de_tt)
    d["site"] = S["SITE"]
    d["time_match"] = B["TIME_MATCH"]
    return d.drop(columns=["confidence"]).reset_index(drop=True)


def _explode_minutes(d, B):
    """Sitting / standing instances -> one row per minute piece (w = seconds in it). Under TIME_MATCH clip_seconds the
    base camera's instances only count their seconds inside the other camera's clips."""
    M = B["MATCH"]
    out = []
    for r in d.itertuples(index=False):
        if M is not None and r.camera == M["base"]:
            pieces = intersect_spans(r.start_s, r.end_s, M["spans"])
        else:
            pieces = [(r.start_s, r.end_s)]
        for s, e in pieces:
            m = int(s // 60)
            while m * 60 < e:
                w = min(e, (m + 1) * 60) - max(s, m * 60)
                if w > 0:
                    out.append((r.camera, m, r.x, r.y, w, r.confidence))
                m += 1
    return pd.DataFrame(out, columns=["camera", "minute", "x", "y", "w", "conf"])


def _points_by_minute(B, S):
    """One row per (camera, layer, minute, x, y) piece with weight w (seconds) and conf: the source of every hex."""
    rows = []
    sel = B["SEL"]
    for lay in ("sitting", "standing"):
        e = _explode_minutes(sel[sel.behavior == lay].dropna(subset=["x", "y"]), B)
        rows.append(e.assign(layer=lay))
    tp = B["TT_PATHS"]
    rows.append(pd.DataFrame({"camera": tp.camera, "layer": "traveler", "minute": np.floor(tp.t_s / 60).astype(int),
                              "x": tp.x, "y": tp.y, "w": 1.0, "conf": tp.confidence}))
    for c, o in B["OTHER"].items():
        rows.append(pd.DataFrame({"camera": c, "layer": "other_movement", "minute": np.floor(o.t_s / 60).astype(int),
                                  "x": o.x, "y": o.y, "w": 1.0, "conf": np.nan}))
    return pd.concat(rows, ignore_index=True)


def _bin(P, hex_m):
    q, r = hex_axial(P.x, P.y, hex_m)
    P = P.assign(q=q, r=r, wconf=P.conf * 1.0)
    g = P.groupby(["camera", "layer", "minute", "q", "r"], as_index=False).agg(
        total_s=("w", "sum"), n=("w", "size"), conf_sum=("wconf", "sum"), conf_n=("wconf", "count"))
    return g


def aggregate(minute_rows, clips, a, b):
    """Sum the minute rows of [a, b) (seconds, whole minutes) into one window per camera / view / layer / hex.
    value_per_rec_min = seconds of the layer per recorded minute of that camera inside the window."""
    m = minute_rows[(minute_rows.minute >= a // 60) & (minute_rows.minute < b // 60)]
    g = m.groupby(["camera", "view", "layer", "q", "r"], as_index=False)[["total_s", "n", "conf_sum", "conf_n"]].sum()
    rec = {c: rec_seconds(clips, c, a, b) / 60 for c in clips.camera.unique()}
    g["recorded_min"] = g.camera.map(rec)
    g["value_per_rec_min"] = np.where(g.recorded_min > 0, g.total_s / g.recorded_min, np.nan)
    g["mean_conf"] = np.where(g.conf_n > 0, g.conf_sum / g.conf_n.where(g.conf_n > 0, 1), np.nan)
    return g, rec


def window_list(S, span, blocks):
    a0, b0 = span[2], span[3]
    starts = list(range(int(a0), int(b0 - S["WINDOW_MIN"] * 60) + 1, S["STEP_MIN"] * 60))
    out = [("morph", s, s + S["WINDOW_MIN"] * 60) for s in starts]
    out += [("block", a, b) for a, b in blocks]
    return out


def build_data(B, S, span, blocks, data_dir=DATA, log=print):
    """Write data_dir (results/data/). Returns (hex_windows, windows table)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    S = dict(S, USUAL_SHARE=usual_share(B["clips"], S["CAMERAS"], span))
    inst = instances_windowed(B, S)
    inst.to_parquet(data_dir / "instances_windowed.parquet", index=False)
    P = _points_by_minute(B, S)
    minute = pd.concat([_bin(P, S["HEX_M"]).assign(view="whole"),
                        _bin(P[inside_detect(P, B["DETECT"])], S["HEX_M"]).assign(view="detect"),
                        _bin(P[bl.inside(P, B["OVERLAP"])], S["HEX_M"]).assign(view="overlap")], ignore_index=True)
    clips = B["clips"]
    parts = []
    # the minute rows themselves (set "minute"): recorded minutes per camera-minute
    mm = minute.copy()
    rec_m = {(c, k): rec_seconds(clips, c, k * 60, k * 60 + 60) / 60 for c, k in mm[["camera", "minute"]].drop_duplicates().itertuples(index=False)}
    mm["recorded_min"] = [rec_m[(c, k)] for c, k in zip(mm.camera, mm.minute)]
    mm["value_per_rec_min"] = np.where(mm.recorded_min > 0, mm.total_s / mm.recorded_min, np.nan)
    mm["mean_conf"] = np.where(mm.conf_n > 0, mm.conf_sum / mm.conf_n.where(mm.conf_n > 0, 1), np.nan)
    mm["window_start_s"], mm["window_end_s"], mm["set"] = mm.minute * 60, mm.minute * 60 + 60, "minute"
    parts.append(mm.drop(columns=["minute"]))
    lo = clips.start_s.min() // 60 * 60
    hi = math.ceil(clips.end_s.max() / 60) * 60
    wins = window_list(S, span, blocks) + [("session", lo, hi)]
    wrows = []
    for set_, a, b in wins:
        g, rec = aggregate(minute, clips, a, b)
        g["window_start_s"], g["window_end_s"], g["set"] = a, b, set_
        parts.append(g)
        wrows += window_rows(inst, B, clips, set_, a, b, rec, S)
    H = pd.concat(parts, ignore_index=True)
    H["cx"], H["cy"] = hex_center(H.q, H.r, S["HEX_M"])
    H["window_start"], H["window_end"] = H.window_start_s.map(fmt_s), H.window_end_s.map(fmt_s)
    H["site"] = S["SITE"]
    H = H[["site", "set", "window_start", "window_end", "window_start_s", "window_end_s", "camera", "view", "layer", "q", "r",
           "cx", "cy", "value_per_rec_min", "total_s", "n", "mean_conf", "recorded_min", "conf_sum", "conf_n"]]
    H.to_parquet(data_dir / "hex_windows.parquet", index=False)
    move_rows(B, S).to_parquet(data_dir / "move_rows.parquet", index=False)
    W = pd.DataFrame(wrows)
    W.to_csv(data_dir / "windows.csv", index=False)
    clips.assign(site=S["SITE"], status_note=np.where(clips.status == "own clock", "base clock", "1.2 clock sync")).to_csv(
        data_dir / "clips.csv", index=False)
    meta = {k: S[k] for k in ("SITE", "CAMERAS", "BASE_CAMERA", "BEHAVIORS", "STATUSES", "MIN_CONFIDENCE", "COUNTED_ONLY",
                              "INCLUDE_IMAGE_ONLY", "INCLUDE_CENSORED", "RULE_VERSIONS", "HEX_M", "WINDOW_MIN", "STEP_MIN",
                              "THIN_SHARE", "USUAL_SHARE", "N_BLOCKS", "BLOCKS_OVERRIDE", "DOT_S")}
    meta["TIME_MATCH"] = B["TIME_MATCH"]
    meta["blocks"] = [[fmt(a), fmt(b)] for a, b in blocks]
    meta["span"] = {"both_recorded": [fmt_s(span[0]), fmt_s(span[1])], "windows_from_to": [fmt_s(span[2]), fmt_s(span[3])]}
    meta["morph_starts"] = [fmt_s(a) for s, a, b in wins if s == "morph"]
    (data_dir / "settings.json").write_text(json.dumps(meta, indent=1, default=str))
    _load_data.cache_clear()
    log(f"wrote {data_dir.relative_to(ROOT)} (TIME_MATCH {B['TIME_MATCH']}): instances_windowed {len(inst)}, "
        f"hex_windows {len(H)} rows, windows {len(W)}")
    return H, W


def move_rows(B, S):
    """The two movement line layers as rows: other movement (B["OTHER"], key person_id) and the selected Traveling
    Through paths (conf >= TT_PATH_MIN_CONF, key instance_id), with in_detect / in_overlap (a traveler's rows are all in
    when any second of its path is)."""
    o = pd.concat([d.assign(camera=c) for c, d in B["OTHER"].items()], ignore_index=True)
    o = pd.DataFrame({"kind": "other", "camera": o.camera, "key": o.person_id, "t_s": o.t_s, "x": o.x, "y": o.y})
    o["in_detect"] = inside_detect(o, B["DETECT"])
    o["in_overlap"] = bl.inside(o, B["OVERLAP"])
    tp = B["TT_PATHS"][B["TT_PATHS"].confidence >= S["TT_PATH_MIN_CONF"]]
    tt = pd.DataFrame({"kind": "tt", "camera": tp.camera, "key": tp.instance_id, "t_s": tp.t_s, "x": tp.x, "y": tp.y})
    tt["in_detect"] = tt.key.isin(set(tt.key[inside_detect(tt, B["DETECT"])]))
    tt["in_overlap"] = tt.key.isin(set(tt.key[bl.inside(tt, B["OVERLAP"])]))
    return pd.concat([o, tt], ignore_index=True)


def write_move_rows(B, S, data_dir=DATA):
    m = move_rows(B, S)
    m.to_parquet(Path(data_dir) / "move_rows.parquet", index=False)
    _load_data.cache_clear()
    return m


def usual_share(clips, cameras, span):
    """Each camera's recorded share of wall-clock time over the span both cameras recorded (cam01c ~1.0,
    cam02c ~0.33: ~10 s clips, one every 32.2 s)."""
    return {c: round(rec_seconds(clips, c, span[0], span[1]) / (span[1] - span[0]), 4) for c in cameras}


def expected_min(S, camera, a, b):
    return S["USUAL_SHARE"].get(camera, 1.0) * (b - a) / 60


def is_thin(S, camera, rec_min, a, b, share=None):
    """Few minutes: the camera recorded less than THIN_SHARE of its usual minutes for a window this long."""
    return bool(rec_min < (share if share is not None else S["THIN_SHARE"]) * expected_min(S, camera, a, b))


def window_rows(inst, B, clips, set_, a, b, rec, S):
    out = []
    for c in S["CAMERAS"]:
        d = inst[(inst.camera == c) & (inst.end_s > a) & (inst.start_s < b)]
        o = B["OTHER"][c]
        o = o[(o.t_s >= a) & (o.t_s < b)]
        share, n_clips = clip_share(clips, c, a, b)
        r = {"site": S["SITE"], "set": set_, "window_start": fmt_s(a), "window_end": fmt_s(b), "window_start_s": a,
             "window_end_s": b, "camera": c, "recorded_min": round(rec.get(c, 0.0), 2),
             "usual_min": round(expected_min(S, c, a, b), 2),
             "thin_data": is_thin(S, c, rec.get(c, 0.0), a, b), "clips": n_clips,
             "share_extrapolated": round(share, 3) if np.isfinite(share) else np.nan}
        for lay, b_ in (("sitting", "sitting"), ("standing", "standing"), ("traveler", "traveling_through")):
            r[f"{lay}_instances"] = int((d.behavior == b_).sum())
            r[f"{lay}_instances_detect"] = int(((d.behavior == b_) & d.in_detect).sum())
            r[f"{lay}_instances_overlap"] = int(((d.behavior == b_) & d.in_overlap).sum())
        r["other_movement_person_s"] = len(o)
        r["other_movement_person_s_detect"] = int(bl.inside(o, B["DETECT"][c]).sum())
        r["other_movement_person_s_overlap"] = int(bl.inside(o, B["OVERLAP"]).sum())
        out.append(r)
    return out


# ------------------------------------------------------------------ drawing from the data files
@lru_cache(maxsize=4)
def _load_data(data_dir=str(DATA)):
    d = Path(data_dir)
    H = pd.read_parquet(d / "hex_windows.parquet")
    mv = d / "move_rows.parquet"
    return {"H": H, "minute": H[H.set == "minute"].assign(minute=lambda x: (x.window_start_s // 60).astype(int)),
            "inst": pd.read_parquet(d / "instances_windowed.parquet"), "clips": pd.read_csv(d / "clips.csv"),
            "S": json.loads((d / "settings.json").read_text()),
            "moves": pd.read_parquet(mv) if mv.exists() else None}


@lru_cache(maxsize=1)
def _places(site, cameras, base):
    cams = list(cameras)
    AREAS = bl.study_areas(site, cams)
    DETECT = {c: AREAS[c].intersection(AREAS[base]) for c in cams}
    OV = DETECT[cams[0]]
    for c in cams[1:]:
        OV = OV.intersection(DETECT[c])
    from project_config import load_calibration
    cam_xy = {}
    for c in cams:
        xyz = (load_calibration(c, site) or {}).get("camera_xyz_m")
        cam_xy[c] = xyz[:2] if xyz else None
    return AREAS, DETECT, OV, ru.plan_extent(site, cams), cam_xy


def fixed_scales(view, data_dir=str(DATA), q=0.99, set_="morph"):
    """One colour scale per layer for every frame of a view: the q-quantile of all morph windows' hexes (both
    cameras), so a change of colour between frames is a change in the data."""
    H = _load_data(str(data_dir))["H"]
    h = H[(H.set == set_) & (H.view == view)]
    return {lay: float(max(np.nanquantile(h[h.layer == lay].value_per_rec_min, q), 1e-9)) if (h.layer == lay).any() else 1.0
            for lay in CMAPS}


def _norm(vmax, gamma=0.5):
    from matplotlib.colors import PowerNorm
    return PowerNorm(gamma, vmin=0, vmax=vmax)


def draw_hexes(ax, g, layer, vmax, hex_m, zorder, alpha=1.0):
    from matplotlib.collections import PolyCollection
    d = g[(g.layer == layer) & (g.value_per_rec_min > 0)]
    if not len(d):
        return None
    pc = PolyCollection(hex_verts(d.cx.to_numpy(), d.cy.to_numpy(), hex_m), array=d.value_per_rec_min.to_numpy(),
                        cmap=CMAPS[layer], norm=_norm(vmax), edgecolors="none", alpha=alpha, zorder=zorder)
    ax.add_collection(pc)
    return pc


def draw_dots(ax, d, color, size, zorder, label):
    d = d.dropna(subset=["x", "y"])
    ax.scatter(d.x, d.y, s=size, color=color, alpha=0.6, edgecolors="white", linewidths=0.4, zorder=zorder, label=label)
    return len(d)


OBSTRUCTION_STEP_PX = 4  # pixel grid inside each traced obstruction, sent to the ground


def hidden_ground(site, cam):
    """Ground hidden behind the camera's traced obstructions (obstructions_px.json, raw-frame px, the same pixels as
    the detections): the places where a person's foot point would fall inside an obstruction in the image. Each
    obstruction's pixels go through the pipeline's own lens + homography (homography_utils.apply_homography), kept
    within the camera's 30 m forward view, as one polygon per obstruction (convex hull). None if nothing is traced."""
    import plan_maps as pm
    import homography_utils as hu
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    f = ROOT / "Data" / "Sites" / site / cam / "obstructions_px.json"
    if not f.exists():
        return None
    calib, _ = ru.camera_plans(site, [cam])[cam]
    w, h = calib["fitted_image_size"]
    cam_xy, fwd = pm._cam_fwd(calib)
    view = pm.view_polygon(calib)
    polys = []
    for o in json.load(open(f))["obstructions"]:
        P = np.asarray(o["polygon"], float)
        x0, y0 = P.min(axis=0)
        x1, y1 = P.max(axis=0)
        us, vs = np.meshgrid(np.arange(x0, x1 + 1, OBSTRUCTION_STEP_PX), np.arange(y0, y1 + 1, OBSTRUCTION_STEP_PX))
        px = np.column_stack([us.ravel(), vs.ravel()])
        px = px[MPath(P).contains_points(px)]
        if len(px) < 3:
            continue
        g = hu.apply_homography(px, calib, (w, h))
        ok = np.isfinite(g).all(axis=1) & (np.hypot(*(g - cam_xy).T) < pm.MAX_RANGE) & (((g - cam_xy) @ fwd) > 0)
        g = g[ok]
        if len(g) >= 3:
            polys.append(Polygon(g[ConvexHull(g).vertices]))
    if not polys:
        return None
    out = unary_union(polys)
    return out.intersection(view) if view is not None else out


def own_camera_view(ax, site, cam, label_hidden=True):
    """Replace the light-blue "camera view" fill that ru.plan_base drew (in the detect view, the base camera's, as the
    base plan is drawn in every panel) with this camera's own view (plan_maps.view_polygon, <= 30 m) minus the
    ground hidden behind its traced obstructions (hidden_ground), whose edge is drawn dotted."""
    import plan_maps as pm
    from matplotlib.colors import to_rgba
    target = np.array(to_rgba(pm.STYLE["view"], 0.07))
    for p in list(ax.patches):
        if np.allclose(np.array(p.get_facecolor()), target, atol=2e-3):
            p.remove()
    calib, _ = ru.camera_plans(site, [cam])[cam]
    v = pm.view_polygon(calib)
    hid = hidden_ground(site, cam)
    if v is not None and hid is not None and not hid.is_empty:
        v = v.difference(hid)
    for k, g in enumerate(getattr(v, "geoms", [v]) if v is not None else []):
        from matplotlib.patches import Polygon as MPoly
        from matplotlib.path import Path as MPath
        verts, codes = [], []
        for ring in [g.exterior, *g.interiors]:  # holes (the hidden wedges) stay unshaded
            xy = np.asarray(ring.coords)
            verts += list(xy)
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
        from matplotlib.patches import PathPatch
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=pm.STYLE["view"], alpha=0.07, lw=0, zorder=0.5,
                               label=f"camera view (≤{pm.MAX_RANGE:.0f} m)" if k == 0 else None))
    if hid is not None and not hid.is_empty:
        for k, g in enumerate(getattr(hid, "geoms", [hid])):
            xy = np.asarray(g.exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="#5b8fd0", lw=0.7, ls=(0, (1, 1.5)), zorder=1.6,
                    label="hidden behind a traced obstruction (unshaded)" if (k == 0 and label_hidden) else None)


def panel_base(ax, site, cam, view, base, places, title):
    """Plan base. whole: the camera's own plan, the overlap dashed. detect / overlap: the base camera's study area
    (solid) in every panel, this camera's detectable part of it (light grey band), the overlap dashed."""
    AREAS, DETECT, OV, EXT, cam_xy = places
    if view == "whole":
        ru.plan_base(ax, site, [cam], extent=EXT, title=title)
        own_camera_view(ax, site, cam)
    else:
        ru.plan_base(ax, site, [base], extent=EXT, title=title)
        own_camera_view(ax, site, cam)  # this panel's own view (plan_base shaded the base camera's), minus hidden ground
        if cam != base and cam_xy.get(cam) is not None:
            ax.scatter([cam_xy[cam][0]], [cam_xy[cam][1]], marker="^", s=90, color="#111111", zorder=10,
                       label=f"{cam} camera")
        bl.outline(ax, DETECT[cam], label=f"{cam} can detect (its footprint ∩ {base} study area)", color="#c4c4c4",
                   ls="-", lw=4.0, zorder=1.8)  # under the study-area outline, so the base outline stays visible
    if ax.get_legend():
        ax.get_legend().remove()
    bl.outline(ax, OV, label="overlap: both cameras detect")
    ax.set_xlim(EXT[0], EXT[1])
    ax.set_ylim(EXT[2], EXT[3])


def frame_axes(cameras, rows=1, panel=(7.2, 7.3)):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(rows, len(cameras), figsize=(panel[0] * len(cameras), panel[1] * rows + 2.0), squeeze=False)
    return fig, axes


def _view_rows(d, view):
    if view == "overlap":
        return d[d.in_overlap]
    if view == "detect":
        return d[d.in_detect]
    return d


def draw_window_panel(ax, cam, a, b, view, scales, data_dir=str(DATA), title=None):
    """One camera, one window [a, b) (seconds), drawn from the data files. No fade: a window with few recorded
    minutes only says so in the grey subtitle. Returns {layer: collection}, recorded min, few-minutes flag."""
    D = _load_data(str(data_dir))
    S = D["S"]
    places = _places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
    g, rec = aggregate(D["minute"][(D["minute"].camera == cam) & (D["minute"].view == view)], D["clips"], a, b)
    g["cx"], g["cy"] = hex_center(g.q, g.r, S["HEX_M"])
    panel_base(ax, S["SITE"], cam, view, S["BASE_CAMERA"], places, title or cam)
    if lines_mode() and D["moves"] is not None:  # D2: sand other movement, blue Traveling Through, behaviors on top
        M = D["moves"]
        M = M[(M.camera == cam) & (M.t_s >= a) & (M.t_s < b)]
        if view in ("detect", "overlap"):
            M = M[M[f"in_{view}"]]
        rec_c = rec_seconds(D["clips"], cam, a, b) / 60
        k = rec_seconds(D["clips"], S["BASE_CAMERA"], a, b) / 60 / rec_c if (DRAW["PATH_ALPHA_PER_REC_MIN"] and rec_c) else 1.0
        area = places[1][cam] if view == "detect" else (places[2] if view == "overlap" else None)
        draw_move_lines(ax, M[M.kind == "other"], M[M.kind == "tt"], k, poly_patch(ax, area) if area is not None else None,
                        other_key="key", tt_key="key")
        hx = {"sitting": draw_hexes(ax, g, "sitting", scales["sitting"], S["HEX_M"], 6, 0.85)}
    else:
        hx = {"other_movement": draw_hexes(ax, g, "other_movement", scales["other_movement"], S["HEX_M"], 2.5, 0.9),
              "traveler": draw_hexes(ax, g, "traveler", scales["traveler"], S["HEX_M"], 4, 0.75),
              "sitting": draw_hexes(ax, g, "sitting", scales["sitting"], S["HEX_M"], 6, 0.85)}
    inst = D["inst"]
    d = _view_rows(inst[(inst.camera == cam) & (inst.end_s > a) & (inst.start_s < b)], view)
    n_st = draw_dots(ax, d[d.behavior == "standing"], COLOR["standing"], S["DOT_S"], 6.5, "standing episode")
    n_si = draw_dots(ax, d[d.behavior == "sitting"], COLOR["sitting"], S["DOT_S"], 6.8, "sitting episode")
    m = rec.get(cam, 0.0)
    thin = is_thin(S, cam, m, a, b)
    share, n_clips = clip_share(D["clips"], cam, a, b)
    note = f"{m:.1f} recorded min · sitting episodes {n_si} · standing {n_st}"
    if (D["clips"][D["clips"].camera == cam].status != "own clock").any():
        note += f" · {n_clips} clips, {share:.0%} extrapolated" if n_clips else " · no clips"
    if thin:
        note += " · few minutes"
    ax.text(0, 1.005, note, transform=ax.transAxes, fontsize=8, color="#555555", va="bottom")
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=16)
    return hx, m, thin


def legend_and_bars(fig, axes, scales, view, bottom=0.11, travel="hex", extra=(), tt=None):
    """tt = (vmax, cell): add the Traveling Through density colour bar."""
    from matplotlib.cm import ScalarMappable
    handles, labels = [], []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l.startswith("camera ("):
                l = "camera (triangle; arrow = facing)"
            if l not in labels:
                handles.append(h)
                labels.append(l)
    for h, l in extra:
        handles.append(h)
        labels.append(l)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
    if scales is None:
        if tt is not None:
            tt_colorbar(fig, [0.3, bottom, 0.4, 0.012], *tt)
        return
    bars = [("other_movement", "other movement: person-seconds per recorded minute per 1 m hexagon"),
            ("sitting", "sitting: sit-seconds per recorded minute per 1 m hexagon")]
    if lines_mode():
        bars = [("sitting", "sitting: sit-seconds per recorded minute per 1 m hexagon")]
    elif travel == "hex":
        bars.insert(1, ("traveler", "Traveling Through: traveler-seconds per recorded minute per 1 m hexagon"))
    if tt is not None:
        bars.append(("tt", None))
    w = 0.8 / max(len(bars), 2)
    x0 = 0.5 - w * len(bars) / 2 + 0.03
    for k, (lay, lab) in enumerate(bars):
        if lay == "tt":
            tt_colorbar(fig, [x0 + k * w, bottom, w - 0.06, 0.012], *tt)
            continue
        cax = fig.add_axes([x0 + k * w, bottom, w - 0.06, 0.012])
        cb = fig.colorbar(ScalarMappable(_norm(scales[lay]), CMAPS[lay]), cax=cax, orientation="horizontal")
        cb.set_label(lab, fontsize=7.5)
        from matplotlib.ticker import MaxNLocator
        cb.ax.xaxis.set_major_locator(MaxNLocator(5))
        cb.ax.tick_params(labelsize=7)


def render(window_start, window_min, view="detect", cameras=None, out=None, data_dir=str(DATA), scales=None, dpi=110):
    """Draw one frame (cameras side by side) from results/data/ only. window_start '13:40' or seconds; whole minutes.
    scales: None = the fixed morph scales of this view (same colours as the GIF). Returns the figure."""
    D = _load_data(str(data_dir))
    S = D["S"]
    cameras = cameras or S["CAMERAS"]
    a = bl.clock_s(window_start) if isinstance(window_start, str) else float(window_start)
    a = math.floor(a / 60) * 60
    b = a + int(window_min) * 60
    scales = scales or fixed_scales(view, data_dir)
    fig, axes = frame_axes(cameras)
    recs, thin = {}, False
    for ax, c in zip(axes[0], cameras):
        _, recs[c], t = draw_window_panel(ax, c, a, b, view, scales, data_dir)
        thin |= t
    share, _ = clip_share(D["clips"], "cam02c", a, b) if "cam02c" in cameras else (np.nan, 0)
    sub = (f"{fmt(a)}–{fmt(b)}  ·  recorded " + ", ".join(f"{c} {m:.1f} min" for c, m in recs.items())
           + (f"  ·  cam02c: {share:.0%} of clips extrapolated" if np.isfinite(share) else ""))
    fig.suptitle(f"Behavioral map over time, {VIEW_TITLE[view]}, {S['SITE']}, {window_min}-min window\n{sub}",
                 x=0.01, ha="left", fontsize=11.5)
    fig.subplots_adjust(top=0.86, bottom=0.2, wspace=0.08)
    legend_and_bars(fig, axes, scales, view, bottom=0.135, extra=move_handles() if lines_mode() else ())
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor="white")
    return fig


def write_gif(paths, out_gif, frame_s=1.0, last_s=3.0):
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    h = max(i.height for i in ims)
    ims = [i if i.size == (w, h) else i.resize((w, h)) for i in ims]
    pal = [i.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for i in ims]
    dur = [int(frame_s * 1000)] * len(pal)
    dur[-1] = int(last_s * 1000)
    Path(out_gif).parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out_gif, save_all=True, append_images=pal[1:], duration=dur, loop=0, optimize=True)


def make_gif(starts, window_min, view, out_gif, frames_dir=None, frame_s=1.0, last_s=3.0, data_dir=str(DATA),
             prefix=None, dpi=90):
    """Render each start to frames_dir/<prefix>_<view>_<HHMM>.png and join them into out_gif (frame_s per frame,
    the last held last_s). All frames share the fixed scales of the view. Returns the PNG paths."""
    import matplotlib.pyplot as plt
    D = _load_data(str(data_dir))
    prefix = prefix or tag(D["S"])
    frames_dir = Path(frames_dir or FRAMES)
    scales = fixed_scales(view, data_dir)
    paths = []
    for s in starts:
        a = bl.clock_s(s) if isinstance(s, str) else float(s)
        p = frames_dir / f"{prefix}_{view}_{fmt(a).replace(':', '')}.png"
        fig = render(a, window_min, view, out=p, data_dir=data_dir, scales=scales, dpi=dpi)
        plt.close(fig)
        paths.append(p)
    write_gif(paths, out_gif, frame_s, last_s)
    return paths


def blocks_figure(blocks=None, view="detect", cameras=None, data_dir=str(DATA), title_note=""):
    """Small multiples: rows = blocks [(a_s, b_s), ...] (default: the blocks in settings.json), columns = cameras, on
    the fixed morph scales of the same data folder."""
    D = _load_data(str(data_dir))
    S = D["S"]
    cameras = cameras or S["CAMERAS"]
    blocks = blocks or [(bl.clock_s(a), bl.clock_s(b)) for a, b in S["blocks"]]
    scales = fixed_scales(view, data_dir)
    fig, axes = frame_axes(cameras, rows=len(blocks), panel=(6.4, 7.4))
    thin = []
    for i, (a, b) in enumerate(blocks):
        for ax, c in zip(axes[i], cameras):
            _, _, t = draw_window_panel(ax, c, a, b, view, scales, data_dir, title=f"{c}  {fmt(a)}–{fmt(b)}")
            if t:
                thin.append(f"{c} {fmt(a)}–{fmt(b)}")
    fig.suptitle(f"Behavioral map in {len(blocks)} equal blocks of the time both cameras recorded, {VIEW_TITLE[view]}\n"
                 f"{S['SITE']}, 2026-12-02 · same colour scales as the time morph{title_note}", x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(top=0.94, bottom=0.08, wspace=0.08, hspace=0.18)
    legend_and_bars(fig, axes, scales, view, bottom=0.055, extra=move_handles() if lines_mode() else ())
    if thin:
        print("few recorded minutes in:", ", ".join(thin))
    return fig


# ------------------------------------------------------------------ whole session (variant B layers)
def session_figure(B, S, view, data_dir=str(DATA)):
    """Whole session, cameras side by side. Variant B layers: other movement (grey hexes), traveler paths, standing,
    sitting (hexes + dots); episode dots one fixed size. Travelers: bundled paths (paths.csv.gz, conf >=
    TT_PATH_MIN_CONF) for cameras on their own clock; the 7.2 route map (flow lines) for cameras in
    S['ROUTE_MAP_TRAVELERS']. view "detect": every layer kept to the camera's DETECT area. Colour scales shared by
    both cameras (q99 of the session hexes)."""
    import shapely
    from matplotlib.lines import Line2D
    site, cams, base = S["SITE"], S["CAMERAS"], S["BASE_CAMERA"]
    H = _load_data(str(data_dir))["H"]
    h = H[(H.set == "session") & (H.view == view)]
    scales = {lay: float(max(np.nanquantile(h[h.layer == lay].value_per_rec_min, 0.99), 1e-9)) if (h.layer == lay).any() else 1.0
              for lay in CMAPS}
    places = _places(site, tuple(cams), base)
    fig, axes = frame_axes(cams, panel=(8.0, 8.0))
    extra, captions = [], []
    tt_used = None
    for ax, c in zip(axes[0], cams):
        area = places[1][c] if view == "detect" else (places[2] if view == "overlap" else None)
        g = h[h.camera == c]
        rec = g.recorded_min.iloc[0] if len(g) else rec_seconds(B["clips"], c, -np.inf, np.inf) / 60
        segs = segments(B["clips"], c, S["JOIN_GAP_S"])
        span_txt = ", ".join(f"{fmt(a)}–{fmt(b)}" for a, b in segs)
        panel_base(ax, site, c, view, base, places, f"{c}  2026-12-02  {span_txt}")
        clip = poly_patch(ax, area) if area is not None else None
        rec_b = rec_seconds(B["clips"], base, -np.inf, np.inf) / 60
        k = rec_b / rec if (DRAW["PATH_ALPHA_PER_REC_MIN"] and rec) else 1.0
        p = B["TT_PATHS"][(B["TT_PATHS"].camera == c) & (B["TT_PATHS"].confidence >= S["TT_PATH_MIN_CONF"])]
        if area is not None:
            p = p[p.instance_id.isin(set(p[bl.inside(p, area)].instance_id))]
        if lines_mode():  # D2: sand other movement, blue Traveling Through (all selected paths)
            o = B["OTHER"][c]
            if area is not None:
                o = o[bl.inside(o, area)]
            draw_move_lines(ax, o, p, k, clip, break_s=S["PATH_BREAK_S"])
        else:
            draw_hexes(ax, g, "other_movement", scales["other_movement"], S["HEX_M"], 2.5, 0.9)
        if c in S["ROUTE_MAP_TRAVELERS"]:
            rm = bl.load_route_map(site, c)
            F = bl.fold_route_map(rm, rec)
            if area is not None:
                X, Y = np.meshgrid(F["x"], F["y"])
                F["ntracks"] = np.where(shapely.contains_xy(area, X, Y), F["ntracks"], 0)
            est = F["ntracks"] >= F["min_tracks"]
            mag_max = float(np.quantile(F["mag_pm"][est], 0.98)) if est.any() else 1.0
            bl.draw_flow(ax, F, F["min_tracks"], mag_max, DRAW["TT_COLOR"],
                         DRAW["TT_LW"] * 2.5 if lines_mode() else S["FLOW_LW_MAX"], S["STREAM_DENSITY"],
                         S["DOMINANT_RATIO"], S["ARROW_EVERY"], zorder=4.4)  # under its own traveler lines
            captions.append(f"{c}: traveler flow from its 7.2 route map ({rm['n_traveler_tracks']} travelers ≥ "
                            f"{rm['settings']['MIN_CONFIDENCE']}, cells ≥ {F['min_tracks']} tracks). Its paths are "
                            f"clip-length fragments (≈10 s, one clip every 32.2 s): the lines show direction where "
                            f"fragments pile up, not whole routes.")
            if lines_mode():
                captions[-1] += f" Its own {p.instance_id.nunique()} traveler paths (conf ≥ {S['TT_PATH_MIN_CONF']}) are drawn as lines."
            if not any(l.startswith("cam02c traveler flow") for _, l in extra):
                extra.append((Line2D([], [], color=DRAW["TT_COLOR"], lw=2.6, alpha=0.8), "cam02c traveler flow (route map)"))
        else:
            if lines_mode():
                pass
            elif DRAW["MOVE_DRAW"] == "density":
                tt_used = (paths_tt_scale(B, S, "detect"), DRAW["TT_RASTER_M"])
                draw_tt_density(ax, p, "instance_id", places[3], tt_used[1], S["PATH_BREAK_S"], rec, tt_used[0], clip)
            else:
                n0 = len(ax.collections)
                bl.draw_paths(ax, p, S["PATH_BREAK_S"], PATH_COLOR, S["PATH_ALPHA"], S["PATH_LW"], zorder=5)
                if clip is not None:
                    for coll in ax.collections[n0:]:
                        coll.set_clip_path(clip)
            captions.append(f"{c}: {p.instance_id.nunique()} traveler paths (conf ≥ {S['TT_PATH_MIN_CONF']}), whole tracks.")
        draw_hexes(ax, g, "sitting", scales["sitting"], S["HEX_M"], 6, 0.85)
        d = B["SEL"][B["SEL"].camera == c]
        if area is not None:
            d = d[bl.inside(d, area)]
        n_st = draw_dots(ax, d[d.behavior == "standing"], COLOR["standing"], S["DOT_S"], 6.5, "standing episode (one fixed size)")
        n_si = draw_dots(ax, d[d.behavior == "sitting"], COLOR["sitting"], S["DOT_S"], 6.8, "sitting episode (one fixed size)")
        ax.text(0, 1.005, f"{rec:.0f} recorded min · sitting episodes {n_si} · standing {n_st}", transform=ax.transAxes,
                fontsize=8, color="#555555", va="bottom")
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=16)
    fig.suptitle(f"Behavioral map, whole session, {VIEW_TITLE[view]}\n{site}, 2026-12-02 (variant B layers)",
                 x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(top=0.88, bottom=0.3, wspace=0.08)
    if lines_mode():
        extra = move_handles(tt_label=f"Traveling Through (conf ≥ {S['TT_PATH_MIN_CONF']}, all paths)") + extra
        tt_used = None
    else:
        extra = [(Line2D([], [], color=TT_SWATCH, lw=2.0),
                  f"Traveling Through path (conf ≥ {S['TT_PATH_MIN_CONF']}; darker = more paths)")] + extra
    legend_and_bars(fig, axes, scales, view, bottom=0.235, travel="lines", extra=extra, tt=tt_used)
    fig.text(0.01, 0.2, "\n".join(captions) + (f"\nLine alpha × ({base}'s recorded min ÷ the camera's own), capped at "
             f"{DRAW['ALPHA_CAP']}." if lines_mode() and DRAW["PATH_ALPHA_PER_REC_MIN"] else "") + "\ncam02c episodes are clip-tracks: one long sit or stand can show as several "
             "dots. Compare where and the per-recorded-minute colours, not how many dots.", fontsize=8, color="#333333",
             va="top")
    return fig, scales


# ------------------------------------------------------------------ paths: walking and Traveling Through
def path_pieces(df, key, break_s, min_m=0.0):
    """Rows (key, t_s, x, y) -> [(xy, t), ...]: one piece per key in time order, broken where seconds are more than
    break_s apart; pieces with a path length under min_m dropped."""
    if not len(df):
        return []
    d = df.sort_values([key, "t_s"])
    k, t = d[key].to_numpy(), d.t_s.to_numpy(float)
    xy = d[["x", "y"]].to_numpy(float)
    cut = np.flatnonzero((k[1:] != k[:-1]) | (np.diff(t) > break_s)) + 1
    out = []
    for p_xy, p_t in zip(np.split(xy, cut), np.split(t, cut)):
        if len(p_xy) < 2:
            continue
        if min_m and np.hypot(*np.diff(p_xy, axis=0).T).sum() < min_m:
            continue
        out.append((p_xy, p_t))
    return out


def tt_cmap():
    """Blues cut to its saturated part (from 0.35), so one path is already clearly blue, never pale grey."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    return ListedColormap(colormaps["Blues"](np.linspace(0.35, 1.0, 256)), name="tt_blues")


def tt_grid(tt, key, ext, cell, break_s):
    """Paths per cell: each path (key, broken at gaps > break_s) rasterised onto a cell-m grid over ext, segments
    sampled every <= cell / 2 and each path counted once per cell. Returns (ny, nx) counts."""
    nx, ny = int(math.ceil((ext[1] - ext[0]) / cell)), int(math.ceil((ext[3] - ext[2]) / cell))
    g = np.zeros(ny * nx)
    if not len(tt):
        return g.reshape(ny, nx)
    for _, d in tt.groupby(key, sort=False):
        cells = []
        for xy, _t in path_pieces(d, key, break_s):
            seg = np.diff(xy, axis=0)
            n = np.maximum(1, np.ceil(np.hypot(*seg.T) / (cell / 2))).astype(int)
            f = np.concatenate([np.arange(k) / k for k in n])
            base = np.repeat(xy[:-1], n, axis=0) + np.repeat(seg, n, axis=0) * f[:, None]
            pts = np.vstack([base, xy[-1:]])
            ix = np.floor((pts[:, 0] - ext[0]) / cell).astype(int)
            iy = np.floor((pts[:, 1] - ext[2]) / cell).astype(int)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            cells.append(iy[ok] * nx + ix[ok])
        if cells:
            g[np.unique(np.concatenate(cells))] += 1
    return g.reshape(ny, nx)


def tt_values(grid, rec_min):
    """Paths per cell per 10 recorded minutes, blurred by about one cell; mask = cells no path came near."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    v = gaussian_filter(grid, 0.8) * (10.0 / rec_min) if rec_min else np.zeros_like(grid)
    return np.ma.masked_where(maximum_filter(grid, 3) == 0, v)


def tt_scale(tt, key, clips, windows, cameras, ext, cell, break_s, q=0.99):
    """One fixed top for the Traveling Through density: the q-quantile of every drawn cell over the windows [(a, b)] and
    cameras (paths per cell per 10 recorded minutes)."""
    vals = []
    for a, b in windows:
        for c in cameras:
            d = tt[(tt.camera == c) & (tt.t_s >= a) & (tt.t_s < b)]
            rec = rec_seconds(clips, c, a, b) / 60
            if len(d) and rec:
                vals.append(np.ma.compressed(tt_values(tt_grid(d, key, ext, cell, break_s), rec)))
    v = np.concatenate(vals) if vals else np.array([1.0])
    return float(max(np.quantile(v, q), 1e-6))


def draw_tt_density(ax, tt, key, ext, cell, break_s, rec_min, vmax, clip=None, zorder=5.1):
    """Traveling Through as paths per cell per 10 recorded minutes (imshow, saturated Blues, transparent where no path)."""
    v = tt_values(tt_grid(tt, key, ext, cell, break_s), rec_min)
    if v.count() == 0:
        return None
    im = ax.imshow(v, extent=(ext[0], ext[0] + v.shape[1] * cell, ext[2], ext[2] + v.shape[0] * cell), origin="lower",
                   cmap=tt_cmap(), norm=_norm(vmax), interpolation="nearest", zorder=zorder, aspect="equal")
    if clip is not None:
        im.set_clip_path(clip)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    return im


def tt_colorbar(fig, rect, vmax, cell):
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator
    cb = fig.colorbar(ScalarMappable(_norm(vmax), tt_cmap()), cax=fig.add_axes(rect), orientation="horizontal")
    cb.set_label(f"Traveling Through: paths per {cell:g} m cell per 10 recorded min (darker = more paths)", fontsize=7.5)
    cb.ax.xaxis.set_major_locator(MaxNLocator(5))
    cb.ax.tick_params(labelsize=7)
    return cb


_TT_SCALE = {}


def paths_tt_scale(B, S, view="detect"):
    """The fixed density top for this question's traveler paths (conf >= TT_PATH_MIN_CONF, kept to each camera's
    area): q99 over every morph window and both cameras. Cached per settings."""
    cell = DRAW["TT_RASTER_M"]
    k = ("bmap", view, cell, S["TT_PATH_MIN_CONF"], S["PATH_BREAK_S"])
    if k not in _TT_SCALE:
        places = _places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
        Q = json.loads((DATA / "settings.json").read_text())
        wins = [(bl.clock_s(s), bl.clock_s(s) + Q["WINDOW_MIN"] * 60) for s in Q["morph_starts"]]
        tp = _tt_rows(B, S, view)
        _TT_SCALE[k] = tt_scale(tp, "instance_id", B["clips"], wins, S["CAMERAS"], places[3], cell, S["PATH_BREAK_S"])
    return _TT_SCALE[k]


def _tt_rows(B, S, view):
    """Selected traveler path rows (conf >= TT_PATH_MIN_CONF), per camera only instances touching its area."""
    places = _places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
    tp = B["TT_PATHS"][B["TT_PATHS"].confidence >= S["TT_PATH_MIN_CONF"]]
    if view == "whole":
        return tp
    parts = []
    for c in S["CAMERAS"]:
        area = places[1][c] if view == "detect" else places[2]
        d = tp[tp.camera == c]
        parts.append(d[d.instance_id.isin(set(d[bl.inside(d, area)].instance_id))])
    return pd.concat(parts, ignore_index=True)


def _split_recent(pieces, t_recent):
    """Each piece split at t_recent (the boundary point kept in both): (older segments, recent segments)."""
    old, new = [], []
    for xy, t in pieces:
        if t_recent is None or t[-1] < t_recent:
            old.append(xy)
            continue
        if t[0] >= t_recent:
            new.append(xy)
            continue
        i = int(np.searchsorted(t, t_recent))
        old.append(xy[: i + 1] if i + 1 <= len(xy) else xy)
        new.append(xy[max(i - 1, 0):])
    return [p for p in old if len(p) >= 2], [p for p in new if len(p) >= 2]


def draw_move_lines(ax, other, tt, alpha_k=1.0, clip=None, t_recent=None, min_walk=None, break_s=5,
                    other_key="person_id", tt_key="instance_id"):
    """D2: other movement as sand hairlines (pieces >= MIN_WALK_M), then Traveling Through as blue lines with round
    caps, every selected path. alpha_k = per-recorded-minute scaling (alpha capped at ALPHA_CAP). t_recent: pieces after
    it drawn in the recent colours on top (paths GIF). Returns (other pieces, traveler pieces)."""
    from matplotlib.collections import LineCollection
    s = DRAW
    mw = s["MIN_WALK_M"] if min_walk is None else min_walk
    walk = path_pieces(other.rename(columns={other_key: "_k"}), "_k", break_s, mw) if other is not None and len(other) else []
    trav = path_pieces(tt.rename(columns={tt_key: "_k"}), "_k", break_s) if tt is not None and len(tt) else []
    w_old, w_new = _split_recent(walk, t_recent)
    t_old, t_new = _split_recent(trav, t_recent)
    cap = s["ALPHA_CAP"]
    specs = [(w_old, s["OTHER_COLOR"], min(cap, s["OTHER_ALPHA"] * alpha_k), s["OTHER_LW"], 4.0, "butt"),
             (t_old, s["TT_COLOR"], min(cap, s["TT_ALPHA"] * alpha_k), s["TT_LW"], 4.5, "round")]
    if t_recent is not None:
        specs += [(w_new, s["OTHER_RECENT"], s["RECENT_ALPHA"], s["OTHER_LW"] * s["RECENT_LW_K"], 4.3, "butt"),
                  (t_new, s["TT_RECENT"], s["RECENT_ALPHA"], s["TT_LW"] * s["RECENT_LW_K"], 4.8, "round")]
    for segs, col, al, lw, z, capst in specs:
        if segs:
            lc = LineCollection(segs, colors=col, linewidths=lw, alpha=al, zorder=z, capstyle=capst, joinstyle="round")
            ax.add_collection(lc)
            if clip is not None:
                lc.set_clip_path(clip)
    return len(walk), len(trav)


def draw_paths_panel(ax, B, S, cam, a, b, alpha_k=1.0, recent_s=None, view="detect"):
    """Lines only, one camera, seconds in [a, b): other walking (grey, under) and Traveling Through paths (dark blue,
    conf >= TT_PATH_MIN_CONF); the newest recent_s seconds a step darker. Returns counts for the subtitle."""
    from matplotlib.collections import LineCollection
    places = _places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
    area = places[1][cam] if view == "detect" else (places[2] if view == "overlap" else None)
    t_recent = (b - recent_s) if recent_s else None
    o = B["OTHER"][cam]
    o = o[(o.t_s >= a) & (o.t_s < b)]
    tp = B["TT_PATHS"]
    tp = tp[(tp.camera == cam) & (tp.confidence >= S["TT_PATH_MIN_CONF"]) & (tp.t_s >= a) & (tp.t_s < b)]
    if area is not None:
        o = o[bl.inside(o, area)]
        tp = tp[tp.instance_id.isin(set(tp[bl.inside(tp, area)].instance_id))]
    clip = poly_patch(ax, area) if area is not None else None
    if lines_mode():
        nw, _ = draw_move_lines(ax, o, tp, alpha_k, clip, t_recent, S["MIN_WALK_M"], S["PATH_BREAK_S"])
        return {"traveler_paths": tp.instance_id.nunique(), "walk_pieces": nw, "traveler_s": len(tp)}
    walk = path_pieces(o, "person_id", S["PATH_BREAK_S"], S["MIN_WALK_M"])
    trav = path_pieces(tp, "instance_id", S["PATH_BREAK_S"])
    wa, ta = S["WALK_ALPHA"] * alpha_k, S["PATH_ALPHA"] * alpha_k
    w_old, w_new = _split_recent(walk, t_recent)
    t_old, t_new = _split_recent(trav, t_recent)
    wlw = S["PATH_LW"] * 0.7
    layers = [(w_old, WALK_COLOR, min(1, wa), wlw, 4.0), (w_new, WALK_RECENT, min(1, wa * 2.2), wlw * 1.3, 4.2)]
    if not lines_mode():
        rec = rec_seconds(B["clips"], cam, a, b) / 60
        draw_tt_density(ax, tp, "instance_id", places[3], DRAW["TT_RASTER_M"], S["PATH_BREAK_S"],
                        rec, paths_tt_scale(B, S, view), clip)
        layers.append((t_new, PATH_COLOR, 0.9, S["PATH_LW"] * 1.4, 5.3))  # "now": crisp lines on top of the density
    else:
        layers += [(t_old, PATH_COLOR, min(1, ta), S["PATH_LW"], 5.0), (t_new, PATH_COLOR, min(1, ta * 2.2), S["PATH_LW"] * 1.4, 5.2)]
    for segs, col, al, lw, z in layers:
        if segs:
            lc = LineCollection(segs, colors=col, linewidths=lw, alpha=al, zorder=z)
            ax.add_collection(lc)
            if clip is not None:
                lc.set_clip_path(clip)
    return {"traveler_paths": tp.instance_id.nunique(), "walk_pieces": len(walk), "traveler_s": len(tp)}


def _paths_frame(B, S, a, b, recent_s, title, view="detect", cameras=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cams = cameras or S["CAMERAS"]
    base = S["BASE_CAMERA"]
    places = _places(S["SITE"], tuple(S["CAMERAS"]), base)
    recs = {c: rec_seconds(B["clips"], c, a, b) / 60 for c in cams}
    fig, axes = frame_axes(cams)
    for ax, c in zip(axes[0], cams):
        k = min(recs[base] / recs[c], 1 / max(S["PATH_ALPHA"], 1e-9)) if (DRAW["PATH_ALPHA_PER_REC_MIN"] and recs[c] > 0) else 1.0
        panel_base(ax, S["SITE"], c, view, base, places, c)
        n = draw_paths_panel(ax, B, S, c, a, b, k, recent_s, view)
        note = (f"{recs[c]:.1f} recorded min · traveler paths {n['traveler_paths']} · other-walking pieces "
                f"{n['walk_pieces']} · {n['traveler_s'] / recs[c] if recs[c] else 0:.1f} traveler-s per rec. min")
        if (B["clips"][B["clips"].camera == c].status != "own clock").any():
            share, n_clips = clip_share(B["clips"], c, a, b)
            note += f" · {share:.0%} of {n_clips} clips extrapolated" if n_clips else ""
        ax.text(0, 1.005, note, transform=ax.transAxes, fontsize=7.5, color="#555555", va="bottom")
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=16)
    dens = not lines_mode()
    if not dens:
        extra = move_handles(f"other walking (≥ {S['MIN_WALK_M']} m pieces)",
                             f"Traveling Through (conf ≥ {S['TT_PATH_MIN_CONF']}, all paths)")
        if recent_s:
            extra += [(Line2D([], [], color=DRAW["OTHER_RECENT"], lw=1.4), f"other walking, newest {recent_s / 60:.0f} min"),
                      (Line2D([], [], color=DRAW["TT_RECENT"], lw=2.2), f"Traveling Through, newest {recent_s / 60:.0f} min")]
    else:
        extra = [(Line2D([], [], color=TT_SWATCH, lw=2.0), f"Traveling Through (conf ≥ {S['TT_PATH_MIN_CONF']}; darker = more paths)"),
             (Line2D([], [], color=WALK_COLOR, lw=1.0), f"other walking (≥ {S['MIN_WALK_M']} m pieces)")]
        if recent_s:
            extra.append((Line2D([], [], color=WALK_RECENT, lw=1.6), f"other walking, newest {recent_s / 60:.0f} min"))
            extra.append((Line2D([], [], color=PATH_COLOR, lw=1.6), f"Traveling Through, newest {recent_s / 60:.0f} min"))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5)
    fig.subplots_adjust(top=0.86, bottom=0.26, wspace=0.08)
    legend_and_bars(fig, axes, None, view, extra=extra, bottom=0.175,
                    tt=(paths_tt_scale(B, S, view), DRAW["TT_RASTER_M"]) if dens else None)
    alpha_note = (f"Line alpha scaled per recorded minute (PATH_ALPHA_PER_REC_MIN on): each camera's lines × "
                  f"({base}'s recorded min ÷ its own, capped at {DRAW['ALPHA_CAP']}), so a camera recording a third of the time isn't drawn fainter."
                  if DRAW["PATH_ALPHA_PER_REC_MIN"] else "Line alpha fixed (PATH_ALPHA_PER_REC_MIN off): cam02c records "
                  "about a third of the time, so its lines look fainter.")
    if dens:
        alpha_note = ("Traveling Through as density: paths per cell per 10 recorded minutes of each camera, one fixed scale "
                      "for every frame; other walking alpha × (" + base + "'s recorded min ÷ its own)."
                      if DRAW["PATH_ALPHA_PER_REC_MIN"] else "Traveling Through as density per 10 recorded minutes; other walking alpha fixed.")
    fig.text(0.01, 0.125, alpha_note + "\n" + CAM02C_PATH_NOTE, fontsize=8, color="#333333", va="top")
    return fig, recs


def paths_figure(B, S, view="detect"):
    """Whole-session still of the two path layers per camera (no recency)."""
    lo, hi = B["clips"].start_s.min(), B["clips"].end_s.max()
    fig, recs = _paths_frame(B, S, lo, hi, None, f"Walking and Traveling Through paths, whole session, {VIEW_TITLE[view]}\n"
                             f"{S['SITE']}, 2026-12-02 · recorded " + ", ".join(f"{c} {m:.0f} min" for c, m in
                             {c: rec_seconds(B['clips'], c, lo, hi) / 60 for c in S['CAMERAS']}.items()), view)
    return fig


def make_paths_gif(B, S, starts, out_gif, frames_dir=None, frame_s=1.0, last_s=3.0, view="detect", dpi=90):
    """Paths over time: the behavioral morph's windows (WINDOW_MIN every STEP_MIN), lines only, the newest STEP_MIN
    minutes darker. Frames in frames_dir/paths_<TAG>_<HHMM>.png. Returns the PNG paths."""
    import matplotlib.pyplot as plt
    frames_dir = Path(frames_dir or FRAMES)
    paths = []
    for s in starts:
        a = bl.clock_s(s) if isinstance(s, str) else float(s)
        a = math.floor(a / 60) * 60
        b = a + S["WINDOW_MIN"] * 60
        share, _ = clip_share(B["clips"], "cam02c", a, b)
        fig, recs = _paths_frame(B, S, a, b, S["STEP_MIN"] * 60,
                                 f"Walking and Traveling Through paths over time, {VIEW_TITLE[view]}, {S['WINDOW_MIN']}-min window\n"
                                 f"{fmt(a)}–{fmt(b)}  ·  recorded " + ", ".join(f"{c} {m:.1f} min" for c, m in
                                 {c: rec_seconds(B['clips'], c, a, b) / 60 for c in S['CAMERAS']}.items())
                                 + (f"  ·  cam02c: {share:.0%} of clips extrapolated" if np.isfinite(share) else ""), view)
        p = frames_dir / f"paths_{tag(S)}_{fmt(a).replace(':', '')}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, facecolor="white")
        plt.close(fig)
        paths.append(p)
    write_gif(paths, out_gif, frame_s, last_s)
    return paths
