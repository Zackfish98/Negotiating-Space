"""Helpers for Asking Questions/notebooks/behavioral_map_cam01a_vs_cam01c/behavioral_map_cam01a_vs_cam01c.ipynb: a first behavioral map of one site, compared
across camera positions. Not pipeline step 8.x: reads only 8.0's tables (through report_utils), the
committed route maps (7.2) and the plan base. Changes no shared code.

Everything a choice depends on is an argument; the notebook's SETTINGS cell passes them in.
No camera frames and no images of people: positions in meters only.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "project_config.py").exists())
SQ3 = math.sqrt(3)


# ------------------------------------------------------------------ time and coverage
def clock_s(hhmm):
    """'13:30' or '13:30:15' -> seconds since midnight."""
    parts = [float(p) for p in str(hhmm).split(":")]
    return parts[0] * 3600 + parts[1] * 60 + (parts[2] if len(parts) > 2 else 0)


def window(clock):
    """(start_s, end_s) for a CLOCK setting, or (-inf, inf) when None."""
    if clock is None:
        return -np.inf, np.inf
    return clock_s(clock[0]), clock_s(clock[1])


def recorded_minutes(coverage, camera, clock=None):
    """Minutes recorded and processed (coverage.csv, processed == True) for one camera, inside CLOCK if set."""
    a, b = window(clock)
    c = coverage[(coverage.camera == camera) & (coverage.processed == True)]  # noqa: E712
    ov = (np.minimum(c.end_s, b) - np.maximum(c.start_s, a)).clip(lower=0)
    return float(ov.sum() / 60)


def clip_instances(d, clock=None):
    """Instances overlapping CLOCK, with dur_in = seconds of the instance inside it (= duration_s when None)."""
    d = d.copy()
    a, b = window(clock)
    d["dur_in"] = (np.minimum(d.end_s, b) - np.maximum(d.start_s, a)).clip(lower=0)
    if clock is None:
        d["dur_in"] = d["duration_s"]
    return d[(d.end_s >= a) & (d.start_s <= b)]


def clip_rows(df, clock=None, col="t_s"):
    a, b = window(clock)
    return df[(df[col] >= a) & (df[col] <= b)]


# ------------------------------------------------------------------ places
def study_areas(site, cameras):
    """{camera: study-area polygon (m)} through report_utils.camera_plans (the shared site frame)."""
    import report_utils as ru
    return {c: sa for c, (calib, sa) in ru.camera_plans(site, cameras).items()}


def overlap_polygon(site, cameras):
    """The intersection of the cameras' study areas."""
    areas = list(study_areas(site, cameras).values())
    poly = areas[0]
    for a in areas[1:]:
        poly = poly.intersection(a)
    return poly


def inside(df, poly):
    """Boolean array: rows of df (x, y in m) inside poly. Missing x, y -> False."""
    import shapely
    x, y = df["x"].to_numpy(float), df["y"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.zeros(len(df), bool)
    if ok.any():
        out[ok] = shapely.contains_xy(poly, x[ok], y[ok])
    return out


def outline(ax, poly, label="overlap of the study areas", **kw):
    style = dict(color="#111111", lw=1.6, ls=(0, (5, 3)), zorder=9)
    style.update(kw)
    for k, g in enumerate(getattr(poly, "geoms", [poly])):
        if g.is_empty or not hasattr(g, "exterior"):
            continue
        xy = np.asarray(g.exterior.coords)
        ax.plot(xy[:, 0], xy[:, 1], label=label if k == 0 else None, **style)


# ------------------------------------------------------------------ other movement
def remove_shown(mv, stops, tt_paths):
    """Movement rows not already shown by a stop or traveler layer.

    mv: movement rows (person_id, t_s). stops: selected Sitting / Standing instances (person_id, start_s, end_s).
    tt_paths: paths.csv.gz rows of the selected Traveling Through instances (person_id, t_s).
    A movement row goes when the same person_id at that t_s falls inside a stop (floor(start_s) <= t_s <= end_s:
    movement t_s is whole seconds, the median of that second, so the second an instance starts in counts)
    or is a second of a selected traveler path. Returns (kept rows, {reason: rows removed})."""
    m = mv.reset_index(drop=True)
    in_stop = np.zeros(len(m), bool)
    if len(stops):
        j = m[["person_id", "t_s"]].reset_index().merge(stops[["person_id", "start_s", "end_s"]], on="person_id")
        hit = j[(j.t_s >= np.floor(j.start_s)) & (j.t_s <= j.end_s)]["index"].unique()
        in_stop[hit] = True
    in_tt = np.zeros(len(m), bool)
    if len(tt_paths):
        key = tt_paths[["person_id", "t_s"]].drop_duplicates()
        in_tt = m[["person_id", "t_s"]].merge(key, on=["person_id", "t_s"], how="left", indicator=True)["_merge"].eq("both").to_numpy()
    keep = ~(in_stop | in_tt)
    return m[keep], {"in a Sitting / Standing instance": int(in_stop.sum()),
                     "on a selected traveler path (and not in a stop)": int((in_tt & ~in_stop).sum()),
                     "kept as other movement": int(keep.sum()), "movement rows in": len(m)}


# ------------------------------------------------------------------ hexbins
def hex_gridsize(extent, hex_m):
    """matplotlib hexbin gridsize for regular hexagons about hex_m across, over extent."""
    w, h = extent[1] - extent[0], extent[3] - extent[2]
    return max(1, int(round(w / hex_m))), max(1, int(round(h / (hex_m * SQ3))))


def hexbin_sum(ax, x, y, w, extent, hex_m, cmap, zorder, alpha=1.0):
    """Hexbin of the sum of w per hexagon (cells with no point are not drawn). Returns the collection
    (its norm is set later, once, for every camera together)."""
    return ax.hexbin(x, y, C=w, reduce_C_function=np.sum, gridsize=hex_gridsize(extent, hex_m), extent=extent,
                     mincnt=1, cmap=cmap, zorder=zorder, alpha=alpha, linewidths=0)


def share_norm(collections, gamma=0.5, q=0.99):
    """One PowerNorm for several hexbins (0 to the q-quantile of all their cells), set on each."""
    from matplotlib.colors import PowerNorm
    vals = np.concatenate([np.ma.compressed(c.get_array()) for c in collections if c is not None and c.get_array().size]
                          or [np.array([1.0])])
    vmax = float(np.quantile(vals, q)) if vals.size else 1.0
    norm = PowerNorm(gamma, vmin=0, vmax=max(vmax, 1e-9))
    for c in collections:
        if c is not None:
            c.set_norm(norm)
    return norm


def ramp(color, light="#f7f7f7", name="ramp"):
    """A single-hue sequential colour map from near-white to color, then a bit darker."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    c = np.array(to_rgb(color))
    return LinearSegmentedColormap.from_list(name, [to_rgb(light), tuple(0.35 + 0.65 * c), tuple(c), tuple(0.55 * c)])


# ------------------------------------------------------------------ episodes (markers)
MARKER_K = 7.0  # marker area (pt^2) = MARKER_K * sqrt(duration_s), capped
MARKER_MAX = 420.0


def marker_size(duration_s):
    return np.minimum(MARKER_MAX, MARKER_K * np.sqrt(np.clip(np.asarray(duration_s, float), 0, None)))


def draw_episodes(ax, d, color, zorder, label):
    """One marker per episode at x, y, area by duration_s. Censored (cut by a coverage edge) = hollow:
    at least this long."""
    d = d.dropna(subset=["x", "y"])
    cens = (d.censored_start.astype(bool) | d.censored_end.astype(bool)).to_numpy()
    s = marker_size(d.duration_s)
    ax.scatter(d.x[~cens], d.y[~cens], s=s[~cens], color=color, alpha=0.55, edgecolors="white", linewidths=0.4,
               zorder=zorder, label=label)
    ax.scatter(d.x[cens], d.y[cens], s=s[cens], facecolors="none", edgecolors=color, linewidths=1.1,
               zorder=zorder, label=f"{label}, censored: at least this long")
    return int((~cens).sum()), int(cens.sum())


def size_legend_handles(color="#555555"):
    from matplotlib.lines import Line2D
    out = []
    for lab, sec in (("10 s", 10), ("1 min", 60), ("5 min", 300)):
        out.append(Line2D([], [], ls="", marker="o", markersize=math.sqrt(marker_size(sec)), color=color, alpha=0.6,
                          label=lab))
    return out


# ------------------------------------------------------------------ traveler paths (variant B)
def draw_paths(ax, paths, break_s, color, alpha, lw, zorder):
    """Each instance's path, broken where consecutive positions are more than break_s apart."""
    from matplotlib.collections import LineCollection
    segs = []
    for _, g in paths.sort_values(["instance_id", "t_s"]).groupby("instance_id", sort=False):
        xy = g[["x", "y"]].to_numpy(float)
        ok = np.isfinite(xy).all(axis=1)
        xy, t = xy[ok], g.t_s.to_numpy(float)[ok]
        if len(xy) < 2:
            continue
        cuts = np.flatnonzero(np.diff(t) > break_s) + 1
        for piece in np.split(xy, cuts):
            if len(piece) >= 2:
                segs.append(piece)
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, alpha=alpha, zorder=zorder))
    return len(segs)


# ------------------------------------------------------------------ route maps (variant A)
def load_route_map(site, camera):
    p = ROOT / "Data" / "Sites" / site / camera / "route_map" / f"{camera}_route_map.json"
    return json.load(open(p)) if p.exists() else None


def fold_route_map(rm, minutes):
    """A route map's direction field read as undirected lines.

    flow (ny x nx x N_DIRS: metres of path per direction bin, bin k centred on -pi + (k + 0.5) 2pi / N_DIRS)
    is folded onto 0-180 deg: the doubled-angle mean of all N_DIRS bins gives each cell's dominant axis
    (bins k and k + N_DIRS/2 add up instead of cancelling). Magnitude = total flow (all directions), per
    recorded minute. Every axis is given one sign (+x for mostly-horizontal axes, +y for mostly-vertical ones)
    so streamplot can trace it.
    dominance = flow along the axis one way / the other (>= 1); dom_sign = +1 when the axis's own sign
    is the stronger way, -1 otherwise."""
    flow = np.asarray(rm["flow"], float)
    ny, nx, nd = flow.shape
    cell = rm["settings"]["CELL_M"]
    x0, y0 = rm["origin"]
    theta = -np.pi + (np.arange(nd) + 0.5) * 2 * np.pi / nd
    mag = flow.sum(axis=2)
    z = (flow * np.exp(2j * theta)).sum(axis=2)
    phi = np.angle(z) / 2  # (-pi/2, pi/2]
    coherence = np.divide(np.abs(z), mag, out=np.zeros_like(mag), where=mag > 0)
    ux, uy = np.cos(phi), np.sin(phi)
    # one sign per axis: +x for mostly-horizontal axes, +y for mostly-vertical ones (a bare "+x unless x ~ 0" rule
    # flips neighbouring near-vertical cells against each other and breaks the streamlines)
    flip = np.where(np.abs(ux) >= np.abs(uy), ux < 0, uy < 0)
    ux, uy, phi = np.where(flip, -ux, ux), np.where(flip, -uy, uy), np.where(flip, phi + np.pi, phi)
    proj = np.cos(theta[None, None, :] - phi[:, :, None])
    fwd = (flow * (proj > 0)).sum(axis=2)
    back = (flow * (proj < 0)).sum(axis=2)
    big, small = np.maximum(fwd, back), np.minimum(fwd, back)
    dominance = np.divide(big, small, out=np.full_like(big, np.inf), where=small > 0)
    dominance[big <= 0] = np.nan
    return {"x": x0 + (np.arange(nx) + 0.5) * cell, "y": y0 + (np.arange(ny) + 0.5) * cell, "cell": cell,
            "origin": (x0, y0), "shape": (ny, nx), "ux": ux, "uy": uy, "phi": np.mod(phi, np.pi),
            "mag_pm": mag / max(minutes, 1e-9), "coherence": coherence,
            "ntracks": np.asarray(rm["n_tracks_per_cell"], float), "dominance": dominance,
            "dom_sign": np.where(fwd >= back, 1.0, -1.0), "n_traveler_tracks": rm.get("n_traveler_tracks"),
            "built": rm.get("date"), "min_tracks": rm["settings"].get("MIN_TRACKS")}


def draw_flow(ax, F, min_tracks, mag_max, color, lw_max, density, dominant_ratio, arrow_every, zorder):
    """streamplot of the folded field over established cells (n_tracks >= min_tracks); line width proportional
    to magnitude per recorded minute (mag_max = the shared top of the scale). A small arrowhead where one way
    dominates by dominant_ratio or more. Returns cells drawn and cells with an arrowhead."""
    est = F["ntracks"] >= min_tracks
    if not est.any():
        return 0, 0
    U = np.ma.array(F["ux"], mask=~est)
    V = np.ma.array(F["uy"], mask=~est)
    lw = lw_max * np.clip(F["mag_pm"] / mag_max, 0, 1)
    lw = np.where(est, np.maximum(lw, 0.25), 0)
    ax.streamplot(F["x"], F["y"], U, V, linewidth=lw, color=color, density=density, arrowstyle="-",
                  minlength=0.15, broken_streamlines=True, zorder=zorder)
    jj, ii = np.nonzero(est & (F["dominance"] >= dominant_ratio))
    keep = ((ii + jj) % arrow_every) == 0 if arrow_every > 1 else np.ones(len(ii), bool)
    jj, ii = jj[keep], ii[keep]
    for j, i in zip(jj, ii):
        s = F["dom_sign"][j, i]
        dx, dy = s * F["ux"][j, i] * 0.35, s * F["uy"][j, i] * 0.35
        ax.annotate("", xy=(F["x"][i] + dx, F["y"][j] + dy), xytext=(F["x"][i] - dx, F["y"][j] - dy),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=color, lw=0.6),
                    zorder=zorder + 0.1)
    return int(est.sum()), len(ii)


def field_on_grid(F, cx, cy):
    """Sample a folded field at cell centres cx (nx,) x cy (ny,) of another grid. NaN outside it."""
    i = np.floor((np.asarray(cx) - F["origin"][0]) / F["cell"]).astype(int)
    j = np.floor((np.asarray(cy) - F["origin"][1]) / F["cell"]).astype(int)
    ny, nx = F["shape"]
    J, Ii = np.meshgrid(j, i, indexing="ij")
    ok = (Ii >= 0) & (Ii < nx) & (J >= 0) & (J < ny)
    out = {}
    for k in ("phi", "mag_pm", "ntracks"):
        a = np.full(J.shape, np.nan)
        a[ok] = F[k][J[ok], Ii[ok]]
        out[k] = a
    return out


# ------------------------------------------------------------------ 1 m grid (difference maps)
def grid_for(poly, cell=1.0):
    """Edges and centres of a cell-m grid over poly's bounds (aligned to whole metres), and which cells'
    centres are inside poly."""
    import shapely
    minx, miny, maxx, maxy = poly.bounds
    xe = np.arange(math.floor(minx), math.ceil(maxx) + cell, cell)
    ye = np.arange(math.floor(miny), math.ceil(maxy) + cell, cell)
    cx, cy = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    X, Y = np.meshgrid(cx, cy)
    return xe, ye, cx, cy, shapely.contains_xy(poly, X, Y)


def grid_sum(df, w, xe, ye):
    """Sum of w per cell (ny x nx)."""
    H, _, _ = np.histogram2d(df["y"].to_numpy(float), df["x"].to_numpy(float), bins=[ye, xe], weights=np.asarray(w, float))
    return H


# ------------------------------------------------------------------ tables
def duration_summary(d):
    """median, p75 and longest duration (s) of episodes; censored ones count as 'at least' their duration
    (their value is a lower bound: the summary is a lower bound too when any are censored)."""
    if not len(d):
        return {"median_s": np.nan, "p75_s": np.nan, "longest": "-", "censored_share": np.nan}
    cens = d.censored_start.astype(bool) | d.censored_end.astype(bool)
    k = d.duration_s.idxmax()
    longest = f"{'≥ ' if cens.loc[k] else ''}{d.duration_s.loc[k]:.0f} s"
    return {"median_s": round(float(d.duration_s.median()), 1), "p75_s": round(float(d.duration_s.quantile(0.75)), 1),
            "longest": longest, "censored_share": round(float(cens.mean()), 3)}


def split_pairs(sit, dist_m, gap_s):
    """Episodes that start within gap_s after another episode ends (0 <= gap <= gap_s) and within dist_m of
    it, on the same date and camera: likely one sit split in two. One per later episode (its nearest
    predecessor). Returns the pairs (a = earlier, b = later)."""
    rows = []
    for _, g in sit.dropna(subset=["x", "y"]).groupby(["date", "camera"]):
        g = g.sort_values("start_s")
        e, s = g.end_s.to_numpy(), g.start_s.to_numpy()
        x, y = g.x.to_numpy(), g.y.to_numpy()
        ids, pids = g.instance_id.to_numpy(), g.person_id.to_numpy()
        for b in range(len(g)):
            gap = s[b] - e
            d = np.hypot(x - x[b], y - y[b])
            ok = (gap >= 0) & (gap <= gap_s) & (d <= dist_m)
            ok[b] = False
            if ok.any():
                a = np.flatnonzero(ok)[np.argmin(gap[ok])]
                rows.append({"a": ids[a], "b": ids[b], "gap_s": gap[a], "dist_m": d[a], "same_person": pids[a] == pids[b]})
    return pd.DataFrame(rows, columns=["a", "b", "gap_s", "dist_m", "same_person"])


def parse_build_report(site):
    """build_report.txt: its date, and per camera-day the movement counts (people, image_only, counted but no
    5.0 position)."""
    p = ROOT / "Data" / "Sites" / site / "reports" / "tables" / "build_report.txt"
    txt = p.read_text()
    m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", txt.splitlines()[0])
    rows = {}
    for line in txt.splitlines():
        r = re.match(r"\s+(\d{4}-\d{2}-\d{2}) (\S+): (\d+) rows, (\d+) of (\d+) people; no rows: (\d+) never placed on the ground "
                     r"\(image_only\), (\d+) counted but with no 5.0 position", line)
        if r:
            rows[r.group(2)] = {"date": r.group(1), "movement_rows": int(r.group(3)), "people_with_rows": int(r.group(4)),
                                "people": int(r.group(5)), "image_only_no_rows": int(r.group(6)),
                                "counted_no_position": int(r.group(7))}
    return (m.group(1) if m else None), rows
