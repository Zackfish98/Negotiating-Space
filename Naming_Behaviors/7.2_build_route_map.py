"""7.2 Build the route map (a reference built from behavior results): where travelers walk, and which way.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
Run once per camera position after 7.1 has run on its clips (all clips: more travelers fill in
more of the map), and again when clips are added. Then 7.3.

Built from every 7.1 Traveling Through track result of this camera position at confidence >=
MIN_CONFIDENCE. 7.1 scores Traveling Through with route_similarity unknown (the registry has no
route map in 5.0 / 7.1), so the map is built without the route signal and can't feed on itself.
Keep it that way: 7.1 must never load the route map; only 7.3 does.

Representation: a gridded direction field (Detection/features/route_map.py has the details and
why): per CELL_M cell, metres of traveler path in each of N_DIRS directions, spread over
SPREAD_M, plus the number of distinct traveler tracks passing within SPREAD_M. route_similarity
of any path or slice of one is a degree 0-1: per step, the cell's traveler flow going the same way
(full within ANGLE_FULL_DEG, none past ANGLE_ZERO_DEG) relative to the flow in the cell's strongest
direction (so either way along a two-way path scores near 1), times how established the cell is
(tracks / MIN_TRACKS, at most 1), averaged along the path. Stops are left out of paths.

READS   Data/Sites/<SITE>/rule_results/<site>_<date>_<CAMERA>_traveling_through_v*_tracks.csv (7.1, per person
        per day; not the _routed_ ones from 7.3), 7.0's day tables + <CAMERA>/features/ (5.0: smoothed positions
        sx, sy, assembled per person), study area (3.1)
WRITES  <CAMERA>/route_map/<CAMERA>_route_map.json   field, track counts, settings, clips, n tracks, date
        <CAMERA>/route_map/<CAMERA>_route_map.png    plan: main directions per cell, and how established
        Earlier outputs go to route_map/archive/.
"""
import datetime
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
from project_config import load_calibration, load_config  # noqa: E402
import route_map as rmap  # noqa: E402
sys.path.insert(0, str(HERE))
import day_assembly as da  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
MIN_CONFIDENCE = 0.8  # Traveling Through tracks at or above this build the map
CELL_M = 1.0  # grid cell (m)
N_DIRS = 16  # direction bins (22.5 degrees each)
STEP_M = 0.5  # paths are resampled every this many metres
SPREAD_M = 1.0  # flow and track counts spread this far (Gaussian sigma / disk radius)
MIN_TRACKS = 5  # a cell is fully established with this many distinct traveler tracks
ANGLE_FULL_DEG = 30  # same direction within this
ANGLE_ZERO_DEG = 60  # ... fading to no match at this
MIN_PATH_M = 2.0  # paths shorter than this get NaN
# ===========================================================================

TODAY = datetime.date.today().isoformat()


def traveler_paths(cfg):
    out, clips = [], []
    for date in da.dates(cfg):
        cands = sorted((cfg["site_dir"] / "rule_results").glob(f"{da.day_tag(cfg, date)}_traveling_through_v*_tracks.csv"))
        cands = [c for c in cands if "_routed_" not in c.name]
        if not cands:
            continue
        res = pd.read_csv(cands[-1])
        keep = set(res.loc[res["confidence"] >= MIN_CONFIDENCE, "track_id"])
        if not keep:
            continue
        day = da.load_day_table(cfg, date)
        f, _ = da.assemble(cfg, date, day)  # people across the day's chapters; track_id = person
        f = f[f["track_id"].isin(keep) & ~f["in_stop"].astype(bool)].sort_values(["track_id", "t_s"])
        for tid, g in f.groupby("track_id"):
            out.append((f"{g['person_id'].iloc[0]}", g[["sx", "sy"]].to_numpy(float)))
        clips += sorted(day["clip_id"].unique())
    return out, clips


def main():
    cfg = load_config(SITE, CAMERA)
    calib = load_calibration(CAMERA, SITE)
    import plan_maps as pm
    sa = pm.load_study_area_ground(cfg)
    paths, clips = traveler_paths(cfg)
    if not paths:
        raise SystemExit(f"No Traveling Through tracks at >= {MIN_CONFIDENCE} for {cfg['camera']} in {cfg['site_dir'] / 'rule_results'}: run 7.1 first")
    minx, miny, maxx, maxy = sa.bounds
    x0, y0 = math.floor(minx) - 1, math.floor(miny) - 1
    nx, ny = int(math.ceil((maxx + 1 - x0) / CELL_M)), int(math.ceil((maxy + 1 - y0) / CELL_M))
    flow = np.zeros((ny, nx, N_DIRS))
    ntr = np.zeros((ny, nx))
    r = SPREAD_M / CELL_M
    disk = np.hypot(*np.mgrid[-math.ceil(r):math.ceil(r) + 1, -math.ceil(r):math.ceil(r) + 1]) <= r + 1e-9
    total_m = 0.0
    for _, xy in paths:
        pts, hd = rmap.resample(xy, STEP_M)
        if not len(pts):
            continue
        ix = np.floor((pts[:, 0] - x0) / CELL_M).astype(int)
        iy = np.floor((pts[:, 1] - y0) / CELL_M).astype(int)
        b = (np.floor((hd + math.pi) / (2 * math.pi / N_DIRS)).astype(int)) % N_DIRS
        ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        np.add.at(flow, (iy[ok], ix[ok], b[ok]), STEP_M)
        total_m += ok.sum() * STEP_M
        seen = np.zeros((ny, nx), bool)
        seen[iy[ok], ix[ok]] = True
        ntr += ndimage.binary_dilation(seen, structure=disk)
    for k in range(N_DIRS):  # spread each direction layer over neighbouring cells
        flow[:, :, k] = ndimage.gaussian_filter(flow[:, :, k], sigma=r, mode="constant")

    out = {"site": SITE, "camera_position_id": CAMERA, "date": TODAY, "calibration_version": calib.get("version"),
           "settings": {"MIN_CONFIDENCE": MIN_CONFIDENCE, "CELL_M": CELL_M, "N_DIRS": N_DIRS, "STEP_M": STEP_M,
                        "SPREAD_M": SPREAD_M, "MIN_TRACKS": MIN_TRACKS, "ANGLE_FULL_DEG": ANGLE_FULL_DEG,
                        "ANGLE_ZERO_DEG": ANGLE_ZERO_DEG, "MIN_PATH_M": MIN_PATH_M},
           "note": "Built from 7.1 Traveling Through at >= MIN_CONFIDENCE, scored without route_similarity "
                   "(unknown in 7.1), so the map doesn't feed on itself.",
           "clips": clips, "n_traveler_tracks": len(paths), "path_m": round(total_m, 1),
           "origin": [x0, y0], "shape": [ny, nx],
           "flow": np.round(flow, 3).tolist(), "n_tracks_per_cell": np.round(ntr).astype(int).tolist()}
    jpath = rmap.map_path(cfg)
    jpath.parent.mkdir(exist_ok=True)
    png = jpath.with_suffix(".png")
    for p in (jpath, png):
        if p.exists():
            (p.parent / "archive").mkdir(exist_ok=True)
            shutil.move(str(p), str(p.parent / "archive" / f"{p.stem}_{TODAY}_{int(time.time())}{p.suffix}"))
    json.dump(out, open(jpath, "w"))

    # coverage over the study area
    from shapely.geometry import Point
    cx = x0 + (np.arange(nx) + 0.5) * CELL_M
    cy = y0 + (np.arange(ny) + 0.5) * CELL_M
    inside = np.array([[sa.contains(Point(x, y)) for x in cx] for y in cy])
    est = np.minimum(1, ntr / MIN_TRACKS)
    full = (ntr >= MIN_TRACKS) & inside
    some = (ntr >= 1) & inside

    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    fig, axes = pm.new_figure(2)
    pm.draw_base(axes[0], calib, sa, title=f"Traveler directions ({len(paths)} tracks at >= {MIN_CONFIDENCE})")
    pm.draw_base(axes[1], calib, sa, title=f"How established: traveler tracks per cell / {MIN_TRACKS}")
    centers = (np.arange(N_DIRS) + 0.5) * 2 * math.pi / N_DIRS - math.pi
    for j in range(ny):
        for i in range(nx):
            h = flow[j, i]
            if ntr[j, i] < 1 or h.sum() <= 0:
                continue
            share = h / h.sum()
            for k in np.flatnonzero(share >= 0.2):  # main directions only
                L = 0.45 * CELL_M * share[k] / share.max()
                axes[0].arrow(cx[i], cy[j], L * math.cos(centers[k]), L * math.sin(centers[k]), width=0.02,
                              head_width=0.12, length_includes_head=True, color="#1f77b4", alpha=0.4 + 0.6 * est[j, i], zorder=5)
    rect = [Rectangle((cx[i] - CELL_M / 2, cy[j] - CELL_M / 2), CELL_M, CELL_M) for j in range(ny) for i in range(nx) if ntr[j, i] >= 1]
    pc = PatchCollection(rect, cmap="Blues", zorder=3)
    pc.set_array(np.array([est[j, i] for j in range(ny) for i in range(nx) if ntr[j, i] >= 1]))
    pc.set_clim(0, 1)
    axes[1].add_collection(pc)
    fig.colorbar(pc, ax=axes[1], fraction=0.035, pad=0.01)
    pm.save(fig, png)

    print(f"7.2 route map: {SITE} / {CAMERA}  ({TODAY})")
    print(f"{len(paths)} Traveling Through tracks at >= {MIN_CONFIDENCE} from {len(clips)} clips; {total_m:.0f} m of moving path")
    print(f"Representation: direction field, {CELL_M:g} m cells x {N_DIRS} directions, spread {SPREAD_M:g} m")
    print(f"Study-area cells: {inside.sum()}; with any traveler {some.sum()} ({some.sum() / inside.sum():.0%}), "
          f"fully established (>= {MIN_TRACKS} tracks) {full.sum()} ({full.sum() / inside.sum():.0%})")
    print(f"Saved {jpath.name} and {png.name} to {jpath.parent}")


if __name__ == "__main__":
    main()
