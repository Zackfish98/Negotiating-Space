"""4.1 Check tracks: are the tracks from 4.0 believable before features are computed?

HOW TO USE: set SITE and CAMERA (and CLIPS) in SETTINGS below, then press Run (play button).
No Terminal input.

For each clip: track durations, each track's speed measured over SPEED_WINDOW_S on positions
median-smoothed over the same window (a one-frame wobble of the foot point, 1-2 m along the
camera's line of sight when the feet are hidden, is removed; an ID handed to another person is
a lasting offset and stays), implausible jumps (faster than MAX_SPEED_MS; a run of consecutive
fast steps counts as one jump),
hue-stitch joins, and where people were seen on the plan. Maps share one base and extent per
camera (Detection/calibration/plan_maps.py), so they line up with map 1 (scene.png).

READS   <CAMERA>/detections/<clip_id>_tracks.csv (4.0), <CAMERA>/calibration_master.json (3.0),
        <CAMERA>/study_area_ground.geojson (3.1 / 3.0; required with USE_STUDY_AREA = True)
WRITES  <CAMERA>/checks/<clip_id>/tracks_report.txt   durations, jumps, joins, the 10 worst jumps
        <CAMERA>/checks/<clip_id>/people_plan.png     map 2: every detection's foot point (ground_x/y),
                                                      inside the study area in colour, outside grey; + density
        <CAMERA>/checks/<clip_id>/tracks_plan.png     map 3: A all tracks; B problems only (jumps,
                                                      stitch joins, short tracks); speed histogram
        <CAMERA>/checks/people_plan_<first>_to_<last>.png   map 2 for all clips of the run together
Check: map 3 panel B: few red jumps; check the listed worst ones in the footage. Durations that make
sense for the site; people cover the ground you expect.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.collections

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "calibration"))
from project_config import load_calibration, load_config
import plan_maps as pm

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
CLIPS = "all"  # "all" = every clip of this camera with a 4.0 tracks file; or a list of clip_ids
USE_STUDY_AREA = True  # True: only people whose feet are inside the study area; False: everyone the camera
#                        captured (e.g. to test how far the camera reaches)
MAX_SPEED_MS = 3.0  # faster is likely an ID switch (brisk walking is ~1.5 m/s)
SPEED_WINDOW_S = (
    0.5  # speed over this long, on positions median-smoothed over this long (0 = raw
)
#                       frame-to-frame steps: at 10 fps mostly flags position wobble, ~4% of steps)
SHORT_TRACK_S = 4.0  # tracks shorter than this are counted separately (grey in map 3 B)
N_WORST = 10  # worst jumps listed in the report, to find in the footage
# ===========================================================================
S = pm.STYLE
CYCLE = [
    "#2a78d6",
    "#1baf7a",
    "#eda100",
    "#8e5cd9",
    "#d6456b",
    "#3fa7c4",
    "#7d8a2e",
    "#b8641f",
]


def clips_to_check(cfg):
    have = sorted(
        p.name[: -len("_tracks.csv")]
        for p in cfg["detections_dir"].glob("*_tracks.csv")
    )
    if CLIPS == "all":
        if not have:
            raise SystemExit(
                f"No tracks in {cfg['detections_dir']}: run 4.0_process_footage.py first (step 4.0)"
            )
        return have
    missing = [c for c in CLIPS if c not in have]
    if missing:
        raise SystemExit(
            f"No 4.0 tracks for {missing}: run 4.0_process_footage.py first (step 4.0)"
        )
    return list(CLIPS)


def read_tracks(cfg, clip_id):
    df = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv")
    tag = df["in_study_area"].map(
        {True: True, False: False, "True": True, "False": False, 1: True, 0: False}
    )
    df["in_study_area"] = tag  # True / False / NaN (no study area when 4.0 ran)
    if "track_id_raw" not in df:
        df["track_id_raw"] = df["track_id"]
    return df


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def people_map(fig, axes, calib, sa, ext, det, title):
    """Map 2 on two axes: dots (inside colour, outside grey) and a 0.5 m density."""
    ax_dots, ax_hex = axes
    pm.draw_base(ax_dots, calib, sa, extent=ext)
    ok = det[["ground_x", "ground_y"]].notna().all(axis=1)
    d = det[ok]
    inside = d["in_study_area"].eq(True)
    outside = d["in_study_area"].eq(False)
    untagged = d["in_study_area"].isna()
    n_in, n_out, n_na = int(inside.sum()), int(outside.sum()), int(untagged.sum())
    alpha = float(np.clip(3000 / max(len(d), 1), 0.03, 0.4))
    ax_dots.scatter(
        d.loc[outside, "ground_x"],
        d.loc[outside, "ground_y"],
        s=2,
        color=S["outside"],
        alpha=alpha,
        lw=0,
        zorder=3,
        label=f"outside the study area ({n_out})",
    )
    ax_dots.scatter(
        d.loc[inside | untagged, "ground_x"],
        d.loc[inside | untagged, "ground_y"],
        s=2,
        color=S["view"],
        alpha=alpha,
        lw=0,
        zorder=3,
        label=(
            f"inside the study area ({n_in})"
            if not n_na
            else f"not tagged: no study area ({n_na})"
        ),
    )
    leg = ax_dots.legend(**pm.LEGEND)
    for (
        h
    ) in leg.legend_handles:  # solid legend dots (the dots themselves are translucent)
        if isinstance(h, matplotlib.collections.PathCollection):
            h.set_alpha(1)
    ax_dots.set_title(
        "Every detection's foot point (ground_x/y)",
        loc="left",
        fontsize=10,
        color=S["ink"],
    )

    pm.draw_base(ax_hex, calib, sa, extent=ext, show_view=False)
    if len(d):
        nx = max(1, int((ext[1] - ext[0]) / 0.5))
        ny = max(1, int((ext[3] - ext[2]) / 0.5 / np.sqrt(3)))
        hb = ax_hex.hexbin(
            d["ground_x"],
            d["ground_y"],
            gridsize=(nx, ny),
            extent=ext,
            mincnt=1,
            cmap="Blues",
            bins="log",
            zorder=3,
            lw=0,
        )
        fig.colorbar(hb, ax=ax_hex, fraction=0.035, pad=0.02).set_label(
            "detections per 0.5 m cell (log)", color=S["ink2"]
        )
    ax_hex.legend(**pm.LEGEND)
    ax_hex.set_title(
        "Density (0.5 m cells): where people spend time",
        loc="left",
        fontsize=10,
        color=S["ink"],
    )
    fig.suptitle(
        title, x=0.125, ha="left", fontsize=12, fontweight="bold", color=S["ink"]
    )


def check_clip(cfg, clip_id, calib, sa, ext):
    out_dir = cfg["checks_dir"] / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    det = read_tracks(cfg, clip_id)
    pfps = float(det["process_fps"].iloc[0]) if len(det) else float("nan")
    if USE_STUDY_AREA and len(det) and det["in_study_area"].isna().all():
        raise SystemExit(
            f"{clip_id}: in_study_area is empty (no study area when 4.0 ran). Draw it with "
            "3.1_draw_study_area.py and re-run 4.0, or set USE_STUDY_AREA = False"
        )
    df = det[det["track_id"] >= 0]
    if USE_STUDY_AREA:
        df = df[df["in_study_area"].eq(True)]
    where = (
        "inside the study area"
        if USE_STUDY_AREA
        else "anywhere in view (USE_STUDY_AREA = False)"
    )
    df = df.sort_values(["track_id", "t_s"]).copy()
    n_people = det.loc[det["track_id"] >= 0, "track_id"].nunique()

    # ---------- map 2: people ----------
    fig, axes = pm.new_figure(2)
    people_map(
        fig,
        axes,
        calib,
        sa,
        ext,
        det,
        f"{clip_id}: {len(det)} detections, {n_people} people (tracks)  ·  map 2, people",
    )
    pm.save(fig, out_dir / "people_plan.png")

    L = [
        f"4.1 check tracks: {clip_id}",
        f"{len(df)} tracked detections {where}, processed at {pfps:g} fps",
    ]
    if df.empty:
        L.append(f"No tracked detections {where}.")
        (out_dir / "tracks_report.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return det

    # ---------- speeds over SPEED_WINDOW_S on smoothed ground_x/y ----------
    lag = max(1, round(SPEED_WINDOW_S * pfps))
    g = df.groupby("track_id")
    if SPEED_WINDOW_S > 0:
        win = lag + 1 - lag % 2  # odd number of frames, centred
        for c in ("ground_x", "ground_y"):
            df[f"s_{c}"] = g[c].transform(
                lambda v: v.rolling(win, center=True, min_periods=1).median()
            )
    else:
        df["s_ground_x"], df["s_ground_y"], lag = df["ground_x"], df["ground_y"], 1
    g = df.groupby("track_id")
    df["dt"] = df["t_s"] - g["t_s"].shift(lag)
    df["step_m"] = np.hypot(
        df["s_ground_x"] - g["s_ground_x"].shift(lag),
        df["s_ground_y"] - g["s_ground_y"].shift(lag),
    )
    df["speed_ms"] = df["step_m"] / df["dt"]
    df["implausible"] = df["speed_ms"] > MAX_SPEED_MS
    # one jump = a run of consecutive fast steps in a track
    df["jump_start"] = df["implausible"] & ~g["implausible"].shift(
        1, fill_value=False
    ).astype(bool)
    df["stitch_join"] = (
        g["track_id_raw"].diff().fillna(0).ne(0)
    )  # same final track, raw piece changes
    near_join = (
        g["stitch_join"]
        .transform(lambda v: v.rolling(2 * lag + 1, center=True, min_periods=1).max())
        .astype(bool)
    )

    tracks = g.agg(first=("t_s", "min"), last=("t_s", "max"), n=("frame", "size"))
    tracks["duration_s"] = tracks["last"] - tracks["first"]
    tracks["implausible_steps"] = df.groupby("track_id")["jump_start"].sum()
    short = set(tracks.index[tracks["duration_s"] < SHORT_TRACK_S])
    pct = [5, 25, 50, 75, 95]
    n_jump, n_join = int(df["jump_start"].sum()), int(df["stitch_join"].sum())
    L.append(f"Tracks: {len(tracks)}")
    L.append(
        "Duration (s): "
        + ", ".join(
            f"p{p} {v:.1f}"
            for p, v in zip(pct, np.percentile(tracks["duration_s"], pct))
        )
        + f", max {tracks['duration_s'].max():.1f}"
    )
    L.append(f"Short tracks (< {SHORT_TRACK_S:g} s): {len(short)}")
    meas = (
        f"over {SPEED_WINDOW_S:g} s on positions median-smoothed over {SPEED_WINDOW_S:g} s"
        if SPEED_WINDOW_S > 0
        else "between consecutive detections"
    )
    L.append(
        f"Jumps (faster than {MAX_SPEED_MS:g} m/s, {meas}): {n_jump} "
        f"({int(df['implausible'].sum())} of {int(df['dt'].notna().sum())} measurements), in {(tracks['implausible_steps'] > 0).sum()} tracks"
    )
    L.append(
        f"Hue-stitch joins (track_id kept across a change of track_id_raw): {n_join}, "
        f"of which {int((df['jump_start'] & near_join).sum())} are at a jump"
    )
    df["stitch_join_near"] = near_join
    df["run"] = df.groupby("track_id")["jump_start"].cumsum()
    worst = (
        df[df["implausible"]]
        .sort_values("speed_ms", ascending=False)
        .drop_duplicates(["track_id", "run"])
        .head(N_WORST)
    )
    if len(worst):
        L.append(
            f"{len(worst)} worst jumps (find them in the footage at the given time):"
        )
        L.append("  track    time (m:ss)   t_s      speed     step    stitch join")
        L += [
            f"  {int(r.track_id):<8} {mmss(r.t_s):>9}  {r.t_s:7.1f}  {r.speed_ms:5.1f} m/s  {r.step_m:5.1f} m  "
            f"{'yes' if r.stitch_join_near else ''}"
            for r in worst.itertuples()
        ]

    # ---------- map 3: movement ----------
    fig = plt.figure(figsize=(16, 11.5))
    fig.patch.set_facecolor(S["bg"])
    gsp = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.42, wspace=0.12)
    ax_a, ax_b, ax_h = (
        fig.add_subplot(gsp[0, 0]),
        fig.add_subplot(gsp[0, 1]),
        fig.add_subplot(gsp[1, :]),
    )

    pm.draw_base(ax_a, calib, sa, extent=ext)
    for k, (tid, t) in enumerate(df.groupby("track_id")):
        c = CYCLE[k % len(CYCLE)]
        ax_a.plot(t["ground_x"], t["ground_y"], color=c, lw=0.7, alpha=0.45, zorder=3)
        ax_a.scatter(
            t["ground_x"].iloc[0],
            t["ground_y"].iloc[0],
            s=10,
            facecolor="none",
            edgecolor=c,
            lw=0.7,
            zorder=4,
        )
        ax_a.scatter(
            t["ground_x"].iloc[-1], t["ground_y"].iloc[-1], s=8, color=c, zorder=4
        )
    ax_a.scatter(
        [], [], s=10, facecolor="none", edgecolor=S["ink2"], label="track start"
    )
    ax_a.scatter([], [], s=8, color=S["ink2"], label="track end")
    ax_a.legend(**pm.LEGEND)
    ax_a.set_title(
        f"A  All {len(tracks)} tracks", loc="left", fontsize=10, color=S["ink"]
    )

    pm.draw_base(ax_b, calib, sa, extent=ext, show_view=False)
    for tid, t in df.groupby("track_id"):
        xy = t[["ground_x", "ground_y"]].to_numpy()
        ax_b.plot(
            xy[:, 0],
            xy[:, 1],
            color=S["short"] if tid in short else S["grid"],
            lw=0.6 if tid in short else 0.5,
            alpha=0.9,
            zorder=2,
        )
        for j in np.flatnonzero(t["stitch_join"].to_numpy()):
            ax_b.plot(
                xy[j - 1 : j + 1, 0],
                xy[j - 1 : j + 1, 1],
                color=S["view"],
                lw=1.2,
                ls="--",
                zorder=3,
            )
        sxy = t[["s_ground_x", "s_ground_y"]].to_numpy()
        for j in np.flatnonzero(t["implausible"].to_numpy()):
            ax_b.plot(
                sxy[max(0, j - lag) : j + 1, 0],
                sxy[max(0, j - lag) : j + 1, 1],
                color=S["jump"],
                lw=2.2,
                zorder=4,
            )
    ax_b.plot(
        [], [], color=S["jump"], lw=2.2, label=f"jump > {MAX_SPEED_MS:g} m/s ({n_jump})"
    )
    ax_b.plot(
        [], [], color=S["view"], lw=1.2, ls="--", label=f"hue-stitch join ({n_join})"
    )
    ax_b.plot(
        [],
        [],
        color=S["short"],
        lw=0.8,
        label=f"short track < {SHORT_TRACK_S:g} s ({len(short)})",
    )
    ax_b.legend(**pm.LEGEND)
    ax_b.set_title("B  Problems only", loc="left", fontsize=10, color=S["ink"])

    speeds = df["speed_ms"].dropna().clip(upper=10)
    bins = np.arange(0, 10.25, 0.25)
    ax_h.hist(
        speeds[speeds <= MAX_SPEED_MS],
        bins=bins,
        color=S["view"],
        rwidth=0.85,
        label="normal",
    )
    ax_h.hist(
        speeds[speeds > MAX_SPEED_MS],
        bins=bins,
        color=S["jump"],
        rwidth=0.85,
        label="jump",
    )
    ax_h.axvline(MAX_SPEED_MS, color=S["ink"], lw=1, ls="--")
    ax_h.set_yscale("log")
    ax_h.set_xlabel(
        f"speed {meas} (m/s, at {pfps:g} fps; >10 shown at 10)", color=S["ink2"]
    )
    ax_h.set_ylabel("measurements (log)", color=S["ink2"])
    ax_h.set_title(
        f"Speeds: {int((speeds > MAX_SPEED_MS).sum())} of {len(speeds)} measurements "
        f"({(speeds > MAX_SPEED_MS).mean():.1%}) too fast, in {n_jump} jumps",
        loc="left",
        fontsize=10,
        color=S["ink"],
    )
    ax_h.set_facecolor(S["bg"])
    ax_h.grid(axis="y", color=S["grid"], lw=0.4)
    for s_ in ax_h.spines.values():
        s_.set_color(S["grid"])
    ax_h.legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(
        f"{clip_id}: {len(tracks)} tracks {where}  ·  map 3, movement  ·  {pfps:g} fps",
        x=0.125,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=S["ink"],
    )
    pm.save(fig, out_dir / "tracks_plan.png")

    (out_dir / "tracks_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"Saved {out_dir / 'tracks_report.txt'}, people_plan.png and tracks_plan.png")
    return det


def main():
    cfg = load_config(SITE, CAMERA)
    calib = load_calibration(CAMERA, SITE)
    sa = pm.load_study_area_ground(cfg)
    if USE_STUDY_AREA and sa is None:
        raise SystemExit(
            f"No {cfg['calib_dir'] / 'study_area_ground.geojson'}: draw the study area (3.1_draw_study_area.py) "
            "after building the calibration (3.0), or set USE_STUDY_AREA = False"
        )
    ext = pm.scene_extent(
        calib, sa
    )  # same extent as map 1 and every other map of this camera
    clips = clips_to_check(cfg)
    dets = [check_clip(cfg, c, calib, sa, ext) for c in clips]
    if len(clips) > 1:
        allp = pd.concat(dets, ignore_index=True)
        n_people = sum(d.loc[d["track_id"] >= 0, "track_id"].nunique() for d in dets)
        fig, axes = pm.new_figure(2)
        people_map(
            fig,
            axes,
            calib,
            sa,
            ext,
            allp,
            f"{len(clips)} clips ({clips[0][-4:]} to {clips[-1][-4:]}): {len(allp)} detections, "
            f"{n_people} tracks  ·  map 2, people",
        )
        out = cfg["checks_dir"] / f"people_plan_{clips[0]}_to_{clips[-1]}.png"
        pm.save(fig, out)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
