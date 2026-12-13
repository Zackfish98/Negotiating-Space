"""7.0 Assemble the day, and build the references that need only features. Two sections, in order:

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
Run once per camera position after 5.0 (before 7.1), and again when clips are added.

SECTION 1, ASSEMBLE THE DAY. GoPro chapters split one continuous recording into files, and 4.0
tracks each file on its own, so anyone present across a chapter boundary would be two people. For
each boundary between consecutive chapters of a recording, people present in the last LINK_EDGE_S
of chapter N and the first LINK_EDGE_S of chapter N+1 are linked by 4.0's own rules
(tracking_utils.link_chapters: reach from the last trusted ground point + clothing hue, "when unsure,
don't join"; the overlap rule of 4.0's tracker where a piece has no trusted ground point). Gaps
between recordings on the same day are not bridged. Writes, per date:
    Data/Sites/<SITE>/rule_results/day/<site>_<date>_<camera>_day.csv            person_id per (clip_id, track_id),
                                                                                  with clock times
    Data/Sites/<SITE>/rule_results/day/<site>_<date>_<camera>_chapter_links.csv  every link
To undo a link, copy its row into <site>_<date>_<camera>_chapter_links_rejected.csv (same folder) and
re-run 7.0 onward: 7.0 skips every link listed there.
track_id stays per clip; 7.1-7.3 score per person_id across the day (day_assembly.py).

SECTION 2, THE HEIGHT MAP: how tall upright people's shoulders are at each spot (more clips fill in
areas where few people stand upright, e.g. around tables).

The yardstick for shoulder_height_ratio_local: when someone's hip angle can't be read (knees
hidden behind a table or bench back), their shoulder height is compared with that of upright
people at the same spot. Yardstick from upright people for now (hip angle >= bg.UPRIGHT_HIP_DEG,
at least one confident ankle: walkers and standers both count); later to be weighted by
Standing confidence once Standing is calibrated (Zach, 2026-12-11). Built once per camera
position and applied to all rules evenly, like the homography.

Per ground cell (CELL_M): median shoulder height, frame count, distinct track count (track ids
namespaced by clip). Lookups (height_map.py) widen a radius from START_RADIUS_M by RADIUS_STEP_M
until MIN_TRACKS distinct tracks, up to MAX_RADIUS_M; beyond that the camera-wide median.

READS   section 1: <CAMERA>/detections/<clip>_tracks.csv + _hue.csv.gz (4.0), the manifest (clock times);
        section 2: every <CAMERA>/features/*_features_frames.csv of this camera position (5.0), the
        calibration bundle (3.0; shoulder heights are computed from keypoints for clips whose
        frames table predates shoulder_h), the study area (3.1)
WRITES  (section 1 above) and <CAMERA>/height_map/<CAMERA>_height_map.json   cells, camera-wide median, settings, clips, date
        <CAMERA>/height_map/<CAMERA>_height_map.png    plan: median per cell (cells under MIN_TRACKS
                                                        marked) and the radius a lookup needs
        Earlier outputs go to height_map/archive/.
"""
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
sys.path.insert(0, str(ROOT / "Detection" / "processing"))
sys.path.insert(0, str(HERE))
from project_config import load_calibration, load_config  # noqa: E402
import day_assembly as da  # noqa: E402
import tracking_utils as tu  # noqa: E402
import body_geometry as bg  # noqa: E402
import height_map as hmap  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
# section 1: linking across chapter boundaries (the reach / hue values are read from 4.0's SETTINGS)
LINK_EDGE_S = 2.0  # people present in the last / first this many seconds of consecutive chapters
# keep but don't count: every person stays in the day table, but only people with a ground position are
# counted (counted = True), so fragments seen only in the image (people hidden behind people, never
# placed on the ground) don't inflate headcounts. 8.0 counts counted people only.
COUNT_ESTIMATED = False  # True: a person placed only by estimated points (4.0 est_x / est_y) counts too.
#                          False while the estimates fail validation (p90 5-7 m, 2026-12-12)
# section 2: the height map
CELL_M = 0.5  # ground cell size (m)
MIN_TRACKS = 5  # distinct upright tracks a lookup needs before it stops widening
START_RADIUS_M = 1.0  # first lookup radius (m)
RADIUS_STEP_M = 0.5  # widen by this
MAX_RADIUS_M = 6.0  # beyond this: the camera-wide median
# ===========================================================================

TODAY = datetime.date.today().isoformat()
KP_CONF_MIN = 0.5
L_SHOULDER, R_SHOULDER, L_ANKLE, R_ANKLE = 5, 6, 15, 16


def kp(df, k):
    xy = df[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(float).copy()
    xy[~(df[f"kp{k}_c"].to_numpy(float) >= KP_CONF_MIN)] = np.nan
    return xy


def upright_frames(cfg, camera):
    rows, clips, filled = [], [], []
    for p in sorted(cfg["features_dir"].glob("*_features_frames.csv")):
        clip_id = p.name[: -len("_features_frames.csv")]
        f = pd.read_csv(p)
        if "shoulder_h" not in f or f["shoulder_h"].isna().all():
            # frames table from before shoulder_h: same definition as feature_registry.measure_frames
            f["shoulder_h"] = camera.point_height(bg.mid(kp(f, L_SHOULDER), kp(f, R_SHOULDER)),
                                                  f[["position_x", "position_y"]].to_numpy(float))
            filled.append(clip_id)
        ankle = ~np.isnan(bg.mid(kp(f, L_ANKLE), kp(f, R_ANKLE))[:, 0])
        ok = (f["hip_angle"] >= bg.UPRIGHT_HIP_DEG).to_numpy() & ankle & f["shoulder_h"].notna().to_numpy() \
            & f["position_x"].notna().to_numpy()
        u = f.loc[ok, ["track_id", "position_x", "position_y", "shoulder_h"]].copy()
        u["track"] = clip_id + ":" + u["track_id"].astype(str)
        rows.append(u)
        clips.append(clip_id)
    return pd.concat(rows, ignore_index=True), clips, filled


def settings_40():
    """4.0's stitching settings, so chapter links follow exactly the same rules."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("process_40", ROOT / "Detection" / "processing" / "4.0_process_footage.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def position_counts(d):
    """Rows per track by position quality: trusted (ankle / box, not held), held, estimated (not held),
    none (image only), from 4.0's ground_source / position_held."""
    src = d["ground_source"] if "ground_source" in d else pd.Series("ankle", index=d.index)
    held = d["position_held"].fillna(False).astype(bool) if "position_held" in d else pd.Series(False, index=d.index)
    k = pd.DataFrame({"track_id": d["track_id"],
                      "n_trusted": src.isin(["ankle", "box"]) & ~held,
                      "n_held": held,
                      "n_estimated": (src == "estimated") & ~held})
    k["n_rows"] = 1
    return k.groupby("track_id").sum().astype(int)


def person_columns(day):
    """Per person (repeated on each of its rows): counted, image_only and position_quality_* (share of
    the person's detections trusted / held / estimated)."""
    if not len(day):
        return day
    n = day.groupby("person_id")[["n_trusted", "n_held", "n_estimated", "n_rows"]].sum()
    placed = n["n_trusted"] + n["n_held"]
    per = pd.DataFrame({
        "counted": (placed + (n["n_estimated"] if COUNT_ESTIMATED else 0)) > 0,
        "image_only": placed == 0,  # never a trusted or held ground position (estimates aside)
        "position_quality_trusted": (n["n_trusted"] / n["n_rows"]).round(3),
        "position_quality_held": (n["n_held"] / n["n_rows"]).round(3),
        "position_quality_estimated": (n["n_estimated"] / n["n_rows"]).round(3),
    })
    return day.drop(columns=["n_trusted", "n_held", "n_estimated", "n_rows"]).join(per, on="person_id")


def clip_pieces(cfg, clip_id):
    """track_table rows of a clip (4.0's tracks + hue), and its last processed time."""
    d = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv")
    hp = cfg["detections_dir"] / f"{clip_id}_hue.csv.gz"
    dh = d.merge(pd.read_csv(hp), on=["frame", "det"], how="left") if hp.exists() else d
    return tu.track_table(dh), float(d["t_s"].max()), d


def assemble_days(cfg):
    s40 = settings_40()
    clocks = da.clip_clock(cfg)
    have = {c for c in clocks if (cfg["detections_dir"] / f"{c}_tracks.csv").exists()}
    out_dir = da.day_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for date in sorted({v[0] for c, v in clocks.items() if c in have}):
        clips = sorted([c for c in have if clocks[c][0] == date], key=lambda c: (clocks[c][1], clocks[c][2]))
        pieces, links, rows = {}, [], []
        for c in clips:
            pieces[c] = clip_pieces(cfg, c)
        for a, b in zip(clips[:-1], clips[1:]):
            if clocks[a][1] != clocks[b][1]:
                continue  # a different recording: not bridged
            fps = float(pieces[a][2]["process_fps"].iloc[0])
            L = tu.link_chapters(pieces[a][0], pieces[b][0], pieces[a][1], fps, s40.STITCH_SLACK_M, s40.STITCH_TAU,
                                 max_speed=s40.STITCH_MAX_SPEED_MS, dist_per_m=s40.STITCH_DIST_PER_M,
                                 edge_s=LINK_EDGE_S, held_iou=s40.HELD_IOU_MIN)
            L.insert(0, "clip_a", a)
            L.insert(1, "clip_b", b)
            rej_p = out_dir / f"{da.day_tag(cfg, date)}_chapter_links_rejected.csv"
            if rej_p.exists() and len(L):
                rej = {(r.clip_a, int(r.track_a), r.clip_b, int(r.track_b)) for r in pd.read_csv(rej_p).itertuples()}
                L = L[[(a, int(x), b, int(y)) not in rej for x, y in zip(L.track_a, L.track_b)]]
            L["clock_boundary"] = da.clock(clocks[b][2])
            links.append(L)
        links = pd.concat(links, ignore_index=True) if links else pd.DataFrame(columns=["clip_a", "clip_b"] + tu.LINK_COLS)
        parent = {}
        for c in clips:
            for tid in pieces[c][2].loc[pieces[c][2]["track_id"] >= 0, "track_id"].unique():
                parent[(c, int(tid))] = (c, int(tid))

        def root(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for r in links.itertuples():
            parent[root((r.clip_b, int(r.track_b)))] = root((r.clip_a, int(r.track_a)))
        roots = sorted({root(k) for k in parent}, key=lambda k: (clips.index(k[0]), k[1]))
        name = {r: f"{str(date).replace('-', '')}_{cfg['camera']}_p{i:05d}" for i, r in enumerate(roots)}
        for c in clips:
            d = pieces[c][2]
            d = d[d["track_id"] >= 0]
            q = position_counts(d)
            span = d.groupby("track_id")["t_s"].agg(["min", "max"])
            for tid, r in span.iterrows():
                off = clocks[c][2]
                rows.append({"person_id": name[root((c, int(tid)))], "clip_id": c, "track_id": int(tid),
                             "t_start_s": round(r["min"], 3), "t_end_s": round(r["max"], 3),
                             "clock_start": da.clock(off + r["min"]), "clock_end": da.clock(off + r["max"]),
                             "recording_id": clocks[c][1], **q.loc[tid].to_dict()})
        day = person_columns(pd.DataFrame(rows))
        tag = da.day_tag(cfg, date)
        for df, suffix in ((day, "day"), (links, "chapter_links")):
            p = out_dir / f"{tag}_{suffix}.csv"
            if p.exists():
                (out_dir / "archive").mkdir(exist_ok=True)
                shutil.move(str(p), str(out_dir / "archive" / f"{p.stem}_{TODAY}_{int(time.time())}{p.suffix}"))
            df.to_csv(p, index=False)
        per = day.drop_duplicates("person_id")
        print(f"7.0 day {date}: {len(clips)} clips, {len(day)} tracks -> {day['person_id'].nunique()} people "
              f"({int(per['counted'].sum())} counted, {int((~per['counted']).sum())} not counted: "
              f"{int(per['image_only'].sum())} image only); "
              f"{len(links)} chapter links (" + ", ".join(f"{a[-4:]}->{b[-4:]} {n}" for (a, b), n in links.groupby(['clip_a', 'clip_b']).size().items()) + ")")
        print(f"   saved {tag}_day.csv and {tag}_chapter_links.csv to {out_dir}")


def main():
    cfg = load_config(SITE, CAMERA)
    print("== section 1: assemble the day")
    assemble_days(cfg)
    print("== section 2: the height map")
    calib = load_calibration(CAMERA, SITE)
    camera = bg.bundle_camera(calib)
    u, clips, filled = upright_frames(cfg, camera)
    if u.empty:
        raise SystemExit("No upright frames with a visible ankle and shoulders: run 5.0 first")
    track_ids = sorted(u["track"].unique())
    tindex = {t: i for i, t in enumerate(track_ids)}
    u["ti"] = u["track"].map(tindex)
    u["cx"] = np.floor(u["position_x"] / CELL_M).astype(int)
    u["cy"] = np.floor(u["position_y"] / CELL_M).astype(int)
    cells = []
    for (cx, cy), g in u.groupby(["cx", "cy"]):
        per_track = g.groupby("ti")["shoulder_h"].median()
        cells.append({"x": (cx + 0.5) * CELL_M, "y": (cy + 0.5) * CELL_M,
                      "median_m": round(float(g["shoulder_h"].median()), 4), "n_frames": int(len(g)),
                      "n_tracks": int(len(per_track)),
                      "tracks": [[int(k), round(float(v), 4)] for k, v in per_track.items()]})
    cam_wide = float(u.groupby("ti")["shoulder_h"].median().median())  # one vote per track
    out = {"site": SITE, "camera_position_id": CAMERA, "date": TODAY, "calibration_version": calib.get("version"),
           "settings": {"CELL_M": CELL_M, "MIN_TRACKS": MIN_TRACKS, "START_RADIUS_M": START_RADIUS_M,
                        "RADIUS_STEP_M": RADIUS_STEP_M, "MAX_RADIUS_M": MAX_RADIUS_M,
                        "UPRIGHT_HIP_DEG": bg.UPRIGHT_HIP_DEG, "KP_CONF_MIN": KP_CONF_MIN},
           "camera_wide_median_m": round(cam_wide, 4), "n_upright_frames": int(len(u)),
           "n_tracks": len(track_ids), "clips": clips, "track_ids": track_ids,
           "note": "Yardstick from upright people (hip angle >= UPRIGHT_HIP_DEG, an ankle visible); to be "
                   "weighted by Standing confidence once Standing is calibrated (Zach, 2026-12-11).",
           "cells": cells}
    jpath = hmap.map_path(cfg)
    jpath.parent.mkdir(exist_ok=True)
    png = jpath.with_suffix(".png")
    for p in (jpath, png):
        if p.exists():
            (p.parent / "archive").mkdir(exist_ok=True)
            shutil.move(str(p), str(p.parent / "archive" / f"{p.stem}_{TODAY}_{int(time.time())}{p.suffix}"))
    json.dump(out, open(jpath, "w"), indent=1)

    # lookups over the study area, for the report and the second panel
    hm = hmap.HeightMap(out)
    import plan_maps as pm
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
    sa = pm.load_study_area_ground(cfg)
    minx, miny, maxx, maxy = sa.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, CELL_M) + CELL_M / 2, np.arange(miny, maxy, CELL_M) + CELL_M / 2)
    from shapely.geometry import Point
    pts = [(x, y) for x, y in zip(gx.ravel(), gy.ravel()) if sa.contains(Point(x, y))]
    look = [hm.lookup(x, y) for x, y in pts]
    radii = np.array([l[1] for l in look], float)
    n_cam_wide = sum(l[3] == "camera_wide" for l in look)

    fig, axes = pm.new_figure(2)
    meds = np.array([c["median_m"] for c in cells])
    vmin, vmax = np.nanpercentile(meds, 5), np.nanpercentile(meds, 95)
    for k, ax in enumerate(axes):
        ext = pm.draw_base(ax, calib, sa, title=("Upright shoulder height per cell (m)" if k == 0
                                                  else "Lookup radius needed (m; black = camera-wide)"))
    rect = [Rectangle((c["x"] - CELL_M / 2, c["y"] - CELL_M / 2), CELL_M, CELL_M) for c in cells]
    pc = PatchCollection(rect, cmap="viridis", zorder=3)
    pc.set_array(meds)
    pc.set_clim(vmin, vmax)
    axes[0].add_collection(pc)
    few = [Rectangle((c["x"] - CELL_M / 2, c["y"] - CELL_M / 2), CELL_M, CELL_M) for c in cells if c["n_tracks"] < MIN_TRACKS]
    axes[0].add_collection(PatchCollection(few, facecolor="none", edgecolor="#d62728", lw=0.6, zorder=4))
    axes[0].plot([], [], "s", mfc="none", mec="#d62728", label=f"cell with < {MIN_TRACKS} tracks")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.colorbar(pc, ax=axes[0], fraction=0.035, pad=0.01)
    rr = [Rectangle((x - CELL_M / 2, y - CELL_M / 2), CELL_M, CELL_M) for x, y in pts]
    pr = PatchCollection(rr, cmap="magma_r", zorder=3)
    pr.set_array(np.where(np.isnan(radii), MAX_RADIUS_M + RADIUS_STEP_M, radii))
    pr.set_clim(START_RADIUS_M, MAX_RADIUS_M + RADIUS_STEP_M)
    axes[1].add_collection(pr)
    fig.colorbar(pr, ax=axes[1], fraction=0.035, pad=0.01)
    pm.save(fig, png)

    full = sum(c["n_tracks"] >= MIN_TRACKS for c in cells)
    print(f"7.0 height map: {SITE} / {CAMERA}  ({TODAY})")
    print(f"{len(clips)} clips" + (f" ({len(filled)} without shoulder_h in the frames table: computed here from keypoints)" if filled else ""))
    print(f"{len(u)} upright frames from {len(track_ids)} tracks; camera-wide median shoulder height {cam_wide:.2f} m")
    print(f"{len(cells)} cells with upright people; {full} ({full / len(cells):.0%}) have >= {MIN_TRACKS} tracks")
    ok = radii[~np.isnan(radii)]
    print(f"Lookups over the study area ({len(pts)} points, {CELL_M} m apart): radius median {np.median(ok):.1f} m, "
          f"95th pct {np.percentile(ok, 95):.1f} m; {n_cam_wide} fall back to camera-wide")
    print(f"Saved {jpath.name} and {png.name} to {jpath.parent}")


if __name__ == "__main__":
    main()
