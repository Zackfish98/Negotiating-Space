"""The day, assembled: people followed across the continuous chapters of a recording (imported, never run).

GoPro chapters split one continuous recording into files, and 4.0 tracks each file on its own, so
anyone present across a chapter boundary would be two people. 7.0 links them (tracking_utils
.link_chapters, 4.0's rules) and writes a day table; 7.1, 7.2 and 7.3 score per person across the day.
Gaps between recordings on the same day are not bridged: people are only linked across the
continuous chapters of one recording.

    day = load_day_table(cfg, date)               # person_id per (clip_id, track_id)
    frames, fps = assemble(cfg, date, day)        # 5.0 frames of the day, one person = one track_id
    tracks = person_tracks(frames, ctx)           # track-scale features recomputed on the person

Keep but don't count: the day table's counted column (7.0) travels with each person into the frames
and every result row (annotate), so 7.1 / 7.3 score everyone and 8.0 counts counted people only.

In assembled frames, t_s is seconds since midnight (clock time: manifest date + recording start +
the earlier chapters' durations + the clip's t_s), track_id is an integer per person (person_id
holds the readable id), and clip_id / clip_t_s say where each frame is in the footage.
"""
import csv
import datetime
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Detection" / "features"))
import feature_registry as fr  # noqa: E402

MIN_TRACK_S = 4.0  # as 5.0: shorter people keep NaN track features (too_short)


def day_dir(cfg):
    return cfg["site_dir"] / "rule_results" / "day"


def day_tag(cfg, date):
    """<site>_<yyyymmdd>_<camera>: the prefix of every per-day file."""
    return f"{cfg['site']}_{str(date).replace('-', '')}_{cfg['camera']}"


def clip_clock(cfg):
    """{clip_id: (date, recording_id, seconds since midnight at the clip's t_s = 0, duration_s)}
    for this camera position's manifest clips. Chapter offsets add up the earlier chapters'
    durations from the recording's start (the manifest's per-chapter start times are rounded)."""
    rows = [r for r in csv.DictReader(open(ROOT / "Data" / "footage_manifest.csv"))
            if r["site_id"] == cfg["site"] and r["camera_position_id"] == cfg["camera"]]
    out = {}
    by_rec = {}
    for r in rows:
        by_rec.setdefault(r["recording_id"] or r["clip_id"], []).append(r)
    for rec, rs in by_rec.items():
        rs.sort(key=lambda r: r["chapter"] or r["clip_id"])
        h, m, s = (int(x) for x in rs[0]["start_time"].split(":"))
        t = h * 3600 + m * 60 + s
        for r in rs:
            d = float(r["duration_s"] or 0)
            out[r["clip_id"]] = (r["date"], rec, float(t), d)
            t += d
    return out


def clock(sec):
    sec = float(sec)
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:05.2f}"


def load_day_table(cfg, date):
    p = day_dir(cfg) / f"{day_tag(cfg, date)}_day.csv"
    if not p.exists():
        raise SystemExit(f"No day table {p.name}: run 7.0 first (Naming_Behaviors/7.0_assemble_day_and_references.py)")
    return pd.read_csv(p)


def assemble(cfg, date, day):
    """5.0 frames of every clip of this date, joined into people. Returns (frames, fps)."""
    clocks = clip_clock(cfg)
    pid = {(c, int(t)): p for c, t, p in zip(day["clip_id"], day["track_id"], day["person_id"])}
    persons = sorted(day["person_id"].unique())
    pidx = {p: i for i, p in enumerate(persons)}
    parts, fps = [], None
    for clip_id in sorted(day["clip_id"].unique()):
        fpath = cfg["features_dir"] / f"{clip_id}_features_frames.csv"
        if not fpath.exists():
            raise SystemExit(f"No 5.0 features for {clip_id}: run 5.0 first")
        f = pd.read_csv(fpath)
        if fps is None:
            fps = float(pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv", usecols=["process_fps"], nrows=1)["process_fps"].iloc[0])
        f["clip_id"] = clip_id
        f["clip_t_s"] = f["t_s"]
        f["clip_track_id"] = f["track_id"]
        f["person_id"] = [pid.get((clip_id, int(t))) for t in f["track_id"]]
        f = f[f["person_id"].notna()]
        if "counted" in day:
            f["counted"] = f["person_id"].map(day.drop_duplicates("person_id").set_index("person_id")["counted"])
        f["t_s"] = clocks[clip_id][2] + f["clip_t_s"]
        f["track_id"] = f["person_id"].map(pidx)
        parts.append(f)
    frames = pd.concat(parts, ignore_index=True).sort_values(["track_id", "t_s"], kind="stable").reset_index(drop=True)
    frames["frame"] = np.round(frames["t_s"] * fps).astype(int)
    return frames, fps


def person_tracks(frames, ctx):
    """Track-scale features (registry scale "track") recomputed on each assembled person."""
    feats = [n for n, f in fr.REGISTRY.items() if f["scale"] == "track"]
    rows = []
    for tid, f in frames.groupby("track_id"):
        dur = f["t_s"].iloc[-1] - f["t_s"].iloc[0]
        row = {"track_id": tid, "n_frames": len(f), "duration_s": dur, "too_short": dur < MIN_TRACK_S}
        for n in feats:
            row[n] = math.nan if row["too_short"] else fr.REGISTRY[n]["fn"](f, ctx)
        rows.append(row)
    return pd.DataFrame(rows)


def annotate(df, frames):
    """Add person_id, counted (7.0), clip_id and clip_t_s (where the row's start is in the footage) to result rows."""
    if not len(df):
        return df
    persons = frames.groupby("track_id")["person_id"].first()
    df = df.copy()
    df.insert(df.columns.get_loc("track_id") + 1, "person_id", df["track_id"].map(persons))
    if "counted" in frames:
        df.insert(df.columns.get_loc("person_id") + 1, "counted", df["track_id"].map(frames.groupby("track_id")["counted"].first()))
    by = dict(tuple(frames.groupby("track_id")))
    clips, ts = [], []
    for tid, t0 in zip(df["track_id"], df["window_start_s"]):
        f = by.get(tid)
        if f is None or pd.isna(t0):
            clips.append(None), ts.append(math.nan)
            continue
        k = int(np.clip(np.searchsorted(f["t_s"].to_numpy(), t0), 0, len(f) - 1))
        clips.append(f["clip_id"].iloc[k]), ts.append(round(float(f["clip_t_s"].iloc[k]), 2))
    df["clip_id"], df["clip_t_s"] = clips, ts
    df["clock_start"] = [clock(t) if not pd.isna(t) else None for t in df["window_start_s"]]
    return df


def dates(cfg):
    return sorted({v[0] for v in clip_clock(cfg).values()})


def process_fps(cfg, clip_id):
    """4.0's processing frame rate for a clip (from its tracks file)."""
    return float(pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv", usecols=["process_fps"], nrows=1)["process_fps"].iloc[0])


def clip_person_frames(cfg, day, clip_id, columns=None, clocks=None):
    """One clip's 5.0 frames, every row (blank positions too), with person_id from 7.0's day table and
    clock time. Unlike assemble(), track_id stays 4.0's per-clip id and nothing is re-indexed.
    columns: 5.0 columns to keep (None = all). Adds person_id, clip_id, clock_s (seconds since
    midnight) and clock (HH:MM:SS.ss). Rows whose (clip_id, track_id) is not in the day table are
    dropped; returns (frames, n_dropped)."""
    clocks = clocks or clip_clock(cfg)
    fpath = cfg["features_dir"] / f"{clip_id}_features_frames.csv"
    if not fpath.exists():
        raise SystemExit(f"No 5.0 features for {clip_id}: run 5.0 first")
    f = pd.read_csv(fpath, usecols=lambda c: columns is None or c in columns or c == "track_id")
    d = day[day["clip_id"] == clip_id]
    pid = dict(zip(d["track_id"].astype(int), d["person_id"]))
    f.insert(0, "person_id", f["track_id"].map(pid))
    n_dropped = int(f["person_id"].isna().sum())
    f = f[f["person_id"].notna()].copy()
    f.insert(1, "clip_id", clip_id)
    f["clock_s"] = (clocks[clip_id][2] + f["t_s"]).round(3)
    f["clock"] = [clock(t) for t in f["clock_s"]]
    return f, n_dropped


# ---------------------------------------------------------------- gapped linking (7.0 LINK_MODE = "gapped")
def _bhatt(p, q):
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))))))


def r_colour(ea, eb, limits, gap_s, long_gap_s):
    """Colour distance and limit for one pair of track ends with R signatures ({"mask": h, "shoulder": h}):
    mask/R when both ends have it, else shoulder/R, else none (-> no link). Stricter limits for gaps >= long_gap_s.
    limits: {"mask": 0.34, "shoulder": 0.40, "mask_long": 0.31, "shoulder_long": ...}."""
    long_ = gap_s >= long_gap_s
    for kind in ("mask", "shoulder"):
        if ea and eb and ea.get(kind) is not None and eb.get(kind) is not None:
            return _bhatt(ea[kind], eb[kind]), limits[kind + ("_long" if long_ else "")], kind
    return np.nan, np.nan, None


def link_gapped(tracks_a, tracks_b, t_last_a, fps, gap_s, slack_m, max_speed, dist_per_m, edge_s, held_iou,
                colour, iou_fn, still_only=False, still_ms=0.3):
    """tracking_utils.link_chapters with a recording gap: the gap (gap_s, s) is added to the time between A's end and
    B's start, so the reach is max_speed x (time between the trusted end points + gap_s) + slack_m; people with no
    trusted point need box IoU >= held_iou. colour(a, b) -> (distance, limit, kind) decides each candidate ("when
    unsure, don't join": no colour or over the limit = no link). One-to-one by colour + dist_per_m x distance
    (Hungarian). gap_s = 0 with colour = 4.0's hue at STITCH_TAU reproduces link_chapters exactly.
    still_only: only people whose ends are not moving (speed at the end < still_ms, from end_speed)."""
    from scipy.optimize import linear_sum_assignment

    cand = []
    for i, a in enumerate(tracks_a):
        if a["t1"] < t_last_a - edge_s:
            continue
        for k, b in enumerate(tracks_b):
            if b["t0"] > edge_s:
                continue
            if still_only and not (a.get("end_speed", np.nan) < still_ms and b.get("start_speed", np.nan) < still_ms):
                continue
            gap = (t_last_a - a["t1"]) + b["t0"] + 1.0 / fps + gap_s
            if a.get("pT1") is not None and b.get("pT0") is not None:
                d = float(np.linalg.norm(b["pT0"] - a["pT1"]))
                gap_t = (t_last_a - a["tT1"]) + b["tT0"] + 1.0 / fps + gap_s
                if d > max_speed * gap_t + slack_m:
                    continue
                by = "reach"
            else:
                if iou_fn(np.asarray(a["box1"], float)[None], np.asarray(b["box0"], float)[None])[0, 0] < held_iou:
                    continue
                d, by = np.nan, "overlap"
            hue, lim, kind = colour(a, b)
            if not np.isfinite(hue) or hue > lim:
                continue
            cost = hue + (dist_per_m * d if np.isfinite(d) else 0.0)
            cand.append((i, k, a["track_id"], b["track_id"], a["t1"], b["t0"], gap, d, hue, cost, by, lim, kind))
    rows = []
    if cand:
        ia = {v: n for n, v in enumerate(sorted({c[0] for c in cand}))}
        ib = {v: n for n, v in enumerate(sorted({c[1] for c in cand}))}
        M = np.full((len(ia), len(ib)), 1e6)
        info = {}
        for c in cand:
            if c[9] < M[ia[c[0]], ib[c[1]]]:
                M[ia[c[0]], ib[c[1]]] = c[9]
                info[(ia[c[0]], ib[c[1]])] = c
        for x, y in zip(*linear_sum_assignment(M)):
            if M[x, y] < 1e6:
                c = info[(x, y)]
                rows.append({"track_a": c[2], "track_b": c[3], "t_end_a": c[4], "t_start_b": c[5], "gap_s": c[6],
                             "dist_m": c[7], "hue_distance": c[8], "cost": c[9], "by": c[10],
                             "confidence": 1 - c[8] / c[11], "recording_gap_s": gap_s, "colour_limit": c[11],
                             "signature": c[12]})
    return pd.DataFrame(rows)


def end_speeds(d, edge_s=2.0):
    """{track_id: (start speed, end speed)} in m/s from trusted ground points (ankle / box, not held) over the first /
    last edge_s; NaN when fewer than 2 points span at least edge_s / 2."""
    ok = d["ground_x"].notna()
    if "ground_source" in d:
        ok &= d["ground_source"].isin(["ankle", "box"])
    if "position_held" in d:
        ok &= ~d["position_held"].fillna(False).astype(bool)
    x = d[ok & (d["track_id"] >= 0)]
    out = {}
    for tid, g in x.groupby("track_id"):
        g = g.sort_values("t_s")
        t = g["t_s"].to_numpy()
        P = g[["ground_x", "ground_y"]].to_numpy(float)

        def sp(sel):
            if sel.sum() < 2 or t[sel][-1] - t[sel][0] < edge_s / 2:
                return np.nan
            return float(np.linalg.norm(P[sel][-1] - P[sel][0]) / (t[sel][-1] - t[sel][0]))

        out[int(tid)] = (sp(t <= t[0] + edge_s), sp(t >= t[-1] - edge_s))
    return out
