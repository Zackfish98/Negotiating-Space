"""Shared counting for section 8 (8.1 behavioral map, 8.2 quality, and any copy): one way to select,
bin and count the instances 8.0 wrote, so every notebook counts the same (imported, never run).

Every choice is an argument; nothing has a hidden default. Typical use:

    import report_utils as ru
    T = ru.load_tables("nycmancolumbuspark")
    sel = ru.select(T["instances"], behaviors=None, cameras=None, dates=None, statuses=None,
                    min_confidence=0.0, counted_only=False, include_image_only=True, include_censored=True,
                    rule_versions="latest")
    per = ru.intervals(sel, size="15min", mode="overlap")
    n = ru.count(per, unit="people", by=["behavior"])

Times: instances carry seconds since midnight of `date`; intervals are real timestamps (date + seconds).
Counts for every interval size come straight from the instances, never from adding up smaller
intervals (a long sit touches several 15-minute intervals but is one person in the hour).
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "Detection" / "calibration"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def tables_dir(site):
    return ROOT / "Data" / "Sites" / site / "reports" / "tables"


MOVEMENT_COLS = ["date", "camera", "person_id", "clip_id", "track_id", "t_s", "clock", "x", "y", "position_source",
                 "counted", "image_only", "in_study_area"]


def load_tables(site):
    """{instances, flags, presence, coverage, paths, movement}: 8.0's tables, times also as timestamps
    (t0 / t1 = date + start_s / end_s; movement: t = date + t_s). movement is an empty frame with its
    columns when movement.csv.gz is missing (tables built before 8.0 wrote it)."""
    d = tables_dir(site)
    if not (d / "instances.csv").exists():
        raise SystemExit(f"No {d / 'instances.csv'}: run Naming_Behaviors/8.0_build_report_tables.py first")
    T = {"instances": pd.read_csv(d / "instances.csv", low_memory=False), "flags": pd.read_csv(d / "flags.csv"),
         "presence": pd.read_csv(d / "presence.csv"), "coverage": pd.read_csv(d / "coverage.csv")}
    p = d / "paths.csv.gz"
    T["paths"] = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["instance_id", "person_id", "t_s", "x", "y", "position_source"])
    m = d / "movement.csv.gz"
    T["movement"] = pd.read_csv(m) if m.exists() else pd.DataFrame(columns=MOVEMENT_COLS)
    T["movement"]["t"] = pd.to_datetime(T["movement"]["date"]) + pd.to_timedelta(T["movement"]["t_s"], unit="s")
    for k in ("instances", "presence", "coverage"):
        _stamp(T[k])
    for c in ("counted", "image_only", "censored_start", "censored_end", "partial", "in_study_area"):
        for k in ("instances", "presence", "movement"):
            if c in T[k]:
                T[k][c] = T[k][c].map({True: True, False: False, "True": True, "False": False})
    return T


def _stamp(df):
    day = pd.to_datetime(df["date"])
    df["t0"] = day + pd.to_timedelta(df["start_s"], unit="s")
    df["t1"] = day + pd.to_timedelta(df["end_s"], unit="s")


def _version_key(v):
    """A rule_version as a tuple of numbers, compared part by part ("2.1" < "10"; 3 == 3.0 == "3");
    None when there is none."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "None"):
        return None
    parts = [int(float(x)) for x in str(v).strip().split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def latest_versions(instances):
    """{behavior: its highest rule_version present} (compared with _version_key)."""
    out = {}
    for b, g in instances.groupby("behavior"):
        keys = [k for k in map(_version_key, g.rule_version.unique()) if k is not None]
        if keys:
            out[b] = max(keys)
    return out


def select(instances, behaviors, cameras, dates, statuses, min_confidence, counted_only, include_image_only,
           include_censored, rule_versions):
    """Filter instances. behaviors / cameras / dates / statuses: lists, or None for all. min_confidence:
    keep confidence >= this (instances with no confidence, e.g. too_short, are kept only when it is
    None or 0). counted_only: only counted people (7.0). include_image_only: keep people who never had a
    ground position. include_censored: keep instances cut by a coverage edge (else only fully seen ones).
    rule_versions: "latest" = per behavior, only the highest rule_version present (compared as numbers,
    part by part: 2.1 < 10), so a behavior scored by two rule versions isn't counted twice; None = every
    version; or a dict {behavior: version} (behaviors not in it: their latest). Behaviors with no
    rule_version at all are kept."""
    d = instances
    if rule_versions is not None:
        if rule_versions == "latest":
            want = latest_versions(d)
        elif isinstance(rule_versions, dict):
            want = {**latest_versions(d), **{b: _version_key(v) for b, v in rule_versions.items()}}
        else:
            raise ValueError('rule_versions is "latest", None or a dict {behavior: version}')
        key = d.rule_version.map(_version_key)
        keep = [b not in want or k == want[b] for b, k in zip(d.behavior, key)]
        d = d[np.asarray(keep, bool)]
    if behaviors is not None:
        d = d[d.behavior.isin(behaviors)]
    if cameras is not None:
        d = d[d.camera.isin(cameras)]
    if dates is not None:
        d = d[d.date.isin(dates)]
    if statuses is not None:
        d = d[d.status.isin(statuses)]
    if min_confidence:
        d = d[d.confidence >= min_confidence]
    if counted_only:
        d = d[d.counted == True]  # noqa: E712
    if not include_image_only:
        d = d[d.image_only != True]  # noqa: E712
    if not include_censored:
        d = d[~(d.censored_start.astype(bool) | d.censored_end.astype(bool))]
    return d


def _bins(t0, t1, size):
    lo, hi = pd.Timestamp(t0.min()).floor(size), pd.Timestamp(t1.max())
    starts = pd.date_range(lo, hi, freq=size)
    return starts


def intervals(instances, size, mode):
    """One row per instance x interval it falls in. size: any pandas frequency ("15min", "1h", "1D").
    mode: "overlap" = every interval the instance touches (start < interval end and end > interval
    start; an instant counts in the interval holding it), "start" = the interval holding its start.
    Adds interval_start, interval_end."""
    d = instances.dropna(subset=["t0"]).copy()
    if not len(d):
        return d.assign(interval_start=pd.NaT, interval_end=pd.NaT)
    t1 = d["t1"].fillna(d["t0"])
    if mode == "start":
        d["interval_start"] = d["t0"].dt.floor(size)
    elif mode == "overlap":
        first = d["t0"].dt.floor(size)
        last = (t1 - pd.Timedelta(microseconds=1)).where(t1 > d["t0"], d["t0"]).dt.floor(size)
        d["interval_start"] = [list(pd.date_range(a, b, freq=size)) for a, b in zip(first, last)]
        d = d.explode("interval_start")
        d["interval_start"] = pd.to_datetime(d["interval_start"])
    else:
        raise ValueError("mode is 'overlap' or 'start'")
    d["interval_end"] = d["interval_start"] + pd.tseries.frequencies.to_offset(size)
    return d


def count(table, unit, by):
    """Counts per interval (and by: e.g. ["behavior"], [] for all together). unit: "people" (distinct
    person_id, per date + camera) or "instances" (rows)."""
    keys = ["interval_start", "interval_end"] + list(by)
    if unit == "instances":
        return table.groupby(keys, dropna=False).size().rename("n").reset_index()
    if unit == "people":
        pk = table["date"].astype(str) + "/" + table["camera"].astype(str) + "/" + table["person_id"].astype(str)
        return table.assign(_pk=pk).groupby(keys, dropna=False)["_pk"].nunique().rename("n").reset_index()
    raise ValueError("unit is 'people' or 'instances'")


def presence_per_interval(presence, size, counted_only):
    """Distinct people present per interval (a person counts in every interval their spans touch)."""
    p = presence[presence.counted == True] if counted_only else presence  # noqa: E712
    t = intervals(p, size, "overlap")
    return count(t, "people", by=[])


def coverage_per_interval(coverage, size):
    """Minutes recorded and processed per interval, from the manifest's usable ranges; partial = the
    interval is not fully covered."""
    c = coverage[coverage.processed == True]  # noqa: E712
    rows = []
    off = pd.tseries.frequencies.to_offset(size)
    for r in c.itertuples():
        for a in pd.date_range(r.t0.floor(size), r.t1, freq=size):
            b = a + off
            ov = (min(b, r.t1) - max(a, r.t0)).total_seconds()
            if ov > 0:
                rows.append((a, b, r.camera, ov / 60))
    t = pd.DataFrame(rows, columns=["interval_start", "interval_end", "camera", "minutes"])
    t = t.groupby(["interval_start", "interval_end", "camera"], as_index=False).minutes.sum()
    t["interval_minutes"] = (t.interval_end - t.interval_start).dt.total_seconds() / 60
    t["partial"] = t.minutes < t.interval_minutes - 1e-6
    return t


def movement_per_interval(movement, size, counted_only):
    """Movement positions (one per person per second, 8.0's movement.csv.gz) with interval_start /
    interval_end: the interval holding each position. size: any pandas frequency ("15min", "1h").
    counted_only: only counted people (7.0). A person moving through several intervals is in each."""
    m = movement[movement.counted == True] if counted_only else movement  # noqa: E712
    m = m.dropna(subset=["x", "y"]).copy()
    t = m["t"] if "t" in m else pd.to_datetime(m["date"]) + pd.to_timedelta(m["t_s"], unit="s")
    m["interval_start"] = t.dt.floor(size)
    m["interval_end"] = m["interval_start"] + pd.tseries.frequencies.to_offset(size)
    return m


# ------------------------------------------------------------------ site elements (3.3)
def load_site_elements(site):
    """Data/Sites/<site>/site_elements.geojson (3.3) as a DataFrame: name, type, drawn_from, date, geometry
    (shapely, meters in the site frame). Empty if the file doesn't exist yet."""
    from shapely.geometry import shape
    p = ROOT / "Data" / "Sites" / site / "site_elements.geojson"
    cols = ["name", "type", "drawn_from", "date", "geometry"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    rows = [{**{k: f["properties"].get(k) for k in cols[:-1]}, "geometry": shape(f["geometry"])}
            for f in json.load(open(p))["features"]]
    return pd.DataFrame(rows, columns=cols)


def _chosen(site, names, types):
    e = load_site_elements(site)
    if not len(e):
        raise SystemExit(f"No Data/Sites/{site}/site_elements.geojson: draw the elements with "
                         "Detection/calibration/3.3_draw_site_elements.py")
    if names is not None:
        missing = set(names) - set(e.name)
        if missing:
            raise ValueError(f"not in site_elements.geojson: {sorted(missing)} (there: {sorted(e.name)})")
        e = e[e.name.isin(names)]
    if types is not None:
        e = e[e.type.isin(types)]
    return e


def in_elements(df, site, names=None, types=None, buffer_m=0.0):
    """Rows of df (instances, movement, or anything with x, y in meters) whose x, y fall inside the chosen
    site elements, or within buffer_m of them. names / types: lists, or None for all. A line element
    (a path's centre line, an entrance) has no inside: give it a buffer_m. Rows with no x, y are dropped."""
    import shapely
    from shapely.ops import unary_union
    e = _chosen(site, names, types)
    if not len(e) or not len(df):
        return df.iloc[:0]
    area = unary_union([g.buffer(buffer_m) if buffer_m else g for g in e.geometry])
    x, y = df["x"].to_numpy(float), df["y"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    inside = np.zeros(len(df), bool)
    inside[ok] = shapely.contains_xy(area, x[ok], y[ok]) | shapely.intersects_xy(area, x[ok], y[ok])
    return df[inside]


def nearest_element(df, site, types=None):
    """df with two columns added: element (the nearest chosen site element's name) and element_distance_m
    (meters to its edge; 0 inside a polygon). types: list, or None for all. NaN where x, y is missing."""
    import shapely
    e = _chosen(site, None, types)
    out = df.copy()
    x, y = out["x"].to_numpy(float), out["y"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    name = np.full(len(out), None, object)
    dist = np.full(len(out), np.nan)
    if len(e) and ok.any():
        pts = shapely.points(x[ok], y[ok])
        D = np.column_stack([shapely.distance(g, pts) for g in e.geometry])
        k = D.argmin(axis=1)
        name[ok], dist[ok] = e.name.to_numpy()[k], D[np.arange(len(k)), k]
    out["element"], out["element_distance_m"] = name, dist
    return out


def sweep(func, param, values):
    """Run func(**{param: v}) for each value; func returns a DataFrame (e.g. counts by behavior).
    Returns them stacked with a column named param, for a sensitivity plot."""
    out = []
    for v in values:
        r = func(**{param: v})
        out.append(r.assign(**{param: str(v) if isinstance(v, (list, tuple, set)) else v}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ plan base
def camera_plans(site, cameras):
    """{camera: (calib, study_area_ground)} from the calibration bundles (shared site frame)."""
    from project_config import load_calibration, load_config
    import plan_maps as pm
    out = {}
    for c in cameras:
        cfg = load_config(site, c)
        out[c] = (load_calibration(c, site), pm.load_study_area_ground(cfg))
    return out


def plan_extent(site, cameras, margin=2.0):
    import plan_maps as pm
    ext = None
    for calib, sa in camera_plans(site, cameras).values():
        e = pm.scene_extent(calib, sa, margin)
        ext = e if ext is None else (min(ext[0], e[0]), max(ext[1], e[1]), min(ext[2], e[2]), max(ext[3], e[3]))
    return ext


def plan_base(ax, site, cameras, extent=None, title=None):
    """The shared plan base (plan_maps.draw_base: grid, study area, camera) for every camera position,
    on one extent (the union of theirs). Returns the extent."""
    import plan_maps as pm
    plans = camera_plans(site, cameras)
    ext = extent or plan_extent(site, cameras)
    for k, (calib, sa) in enumerate(plans.values()):
        pm.draw_base(ax, calib, sa, extent=ext, title=title if k == 0 else None)
    return ext


def draw_behavior(ax, behavior_name, instances, site, camera, extent=None):
    """Map 4 for one behavior and camera (plan_maps.draw_behavior: a behavior's own map.py if it has one,
    else points coloured by confidence). instances: rows of instances.csv."""
    import plan_maps as pm
    calib, sa = camera_plans(site, [camera])[camera]
    res = instances.rename(columns={"x": "position_x", "y": "position_y"})
    folder = {json.load(open(p)).get("behavior"): p.parent for p in (ROOT / "Behaviors").glob("*/rules.json")}
    return pm.draw_behavior(ax, behavior_name, res, folder.get(behavior_name, ROOT / "Behaviors" / behavior_name),
                            calib, sa, extent)
