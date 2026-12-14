"""7.4 Group behaviors: behaviors of several people together (Gathering), from everyone's positions.

HOW TO USE: set SITE, CAMERA and DATE in SETTINGS below, then press Run (play button).
No Terminal input. No footage is touched. Run after 7.0 and 7.1, again every time the method changes.

METHOD (Gathering, draft v0, 2026-12): find_groups() below finds stationary conversational groups in four
passes, every number in the GATHERING block of SETTINGS. Method, comparisons and open questions:
Behaviors/Gathering/METHOD.md. The loading and writing around find_groups() are unchanged.
  1. who: people placed on the ground (uncertainty_m <= MAX_UNCERTAINTY_M) who are stopped or slow
     (in_stop, or speed < SLOW_SPEED_MS) and have a facing direction (smoothed over FACING_SMOOTH_FRAMES).
  2. each frame: each person's gaze range is the segment GAZE_NEAR_M..GAZE_FAR_M in front of the body.
     People whose gaze ranges all come within GAZE_LINK_M of each other form a candidate (complete
     linkage); members must stay within GROUP_RADIUS_M of the candidate's centre (iterated).
  3. pieces: a frame's group continues a piece seen within LINK_GAP_S that shares a person or whose
     centre is within LINK_CENTRE_M.
  4. groups: pieces that overlap in time or follow within MERGE_GAP_S, with centres within
     MERGE_CENTRE_M, are one group (no shared-person condition: person_ids break too often).
     Groups shorter than MIN_DURATION_S are dropped. Recordings are never joined to each other.
  confidence (per row) = the group's detected share: the fraction of its lifetime's frames in which it
  was actually found (the rest are gaps bridged by steps 3-4).

Which behaviors: every Behaviors/<Name>/ whose config.json has type "multi_person_rule" (7.1 skips
these; 7.3 handles builds_on). Version: rules.json "version" when there is one, else 0.

Inputs, two sources, same frame table (SOURCE = "auto" picks):
  features  5.0's <CAMERA>/features/<clip_id>_features_frames.csv for every clip of the day, joined to
            person_id through 7.0's day table (stops with "run 7.0 first" if it is missing), process_fps
            from 4.0's tracks file. Needs the footage-drive outputs (git-ignored).
  handoff   the committed export <CAMERA>/handoff/gathering/ (export_gathering_handoff.py): the same
            rows and columns, already joined; used when the features folder is absent, so the code runs
            the same without the drive.
  Optional: 7.1's newest sitting / standing episodes (rule_results/, else the handoff copies).

The frame table (one row per person per processed frame, blank positions kept):
  person_id, clip_id, track_id (4.0's, per clip: use person_id), frame (per clip), t_s (per clip),
  clock_s (seconds since midnight; runs across clips), clock (HH:MM:SS.ss), day_frame (round(clock_s x fps),
  the same day frame number 7.1 uses; unique across the day's clips), position_x/y (5.0's position:
  blank when position_source is "none"), ground_x/y (4.0's box point), sx, sy, speed, in_stop, moving,
  facing_x/y, position_source, uncertainty_m, in_study_area, legs_hidden, cut_off, kp0-kp6 _x/_y/_c.
  Columns: Behaviors/Gathering/HANDOFF.md.

OUTPUT CONTRACT (Data/Sites/<SITE>/rule_results/, git-ignored; earlier outputs go to rule_results/archive/):
  <site>_<date>_<camera>_<behavior>_v<n>_group_frames.csv   one row per person per frame in a group
      frame       day_frame (round(clock_s x fps))
      clock       HH:MM:SS.ss
      group_id    <behavior>_<yyyymmdd>_<camera>_g<00000>: one id per group, the same across its frames
      person_id   7.0's person_id
  <site>_<date>_<camera>_<behavior>_v<n>_groups.csv         one row per group
      group_id, start_clock, end_clock (HH:MM:SS.ss), duration_s,
      n_members (distinct person_ids over the group's life), member_person_ids (";"-joined, sorted),
      centroid_ground_x, centroid_ground_y (mean position_x/y of the members' rows, local metres),
      confidence (0-1; the mean of find_groups()' optional confidence column, else blank)
  <site>_<date>_<camera>_<behavior>_v<n>_group_report.txt   what was read, groups found
8.0 does not read these yet (its file-name pattern skips them; they are listed in its "skipped" line).
"""
import datetime
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402
import day_assembly as da  # noqa: E402
import export_gathering_handoff as eh  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
DATE = "all"  # "all" = every recorded date of this camera position; or one date like "2026-12-02"
BEHAVIORS = "all"  # "all" = every Behaviors/<Name>/ with type multi_person_rule; or a list of folder names
SOURCE = "auto"  # "auto": 5.0 features + 7.0 day table if the features folder exists, else the handoff export;
#                  or "features" / "handoff" to force one
USE_EPISODES = True  # also load 7.1's sitting / standing episodes (passed to find_groups)

# --- GATHERING: every number the method uses (see the docstring and Behaviors/Gathering/METHOD.md) ---
MAX_UNCERTAINTY_M = 1.0     # use ground positions with uncertainty_m at most this (HANDOFF.md: ~1 m keeps 93.7%)
SLOW_SPEED_MS = 0.3         # "stopped" = in_stop, or speed below this (m/s); people milling around count
FACING_SMOOTH_FRAMES = 5    # rolling mean of facing_x/y per person (frames, ~0.5 s) before use
GAZE_NEAR_M = 0.2           # gaze range starts this far in front of the body (m)
GAZE_FAR_M = 2.5            # ... and ends this far (m)
GAZE_LINK_M = 1.0           # two people look at a shared spot when their gaze ranges come this close (m)
GROUP_RADIUS_M = 2.1        # members within this of the group centre (description.md: 2.1 m)
LINK_GAP_S = 3.0            # frame-to-frame: continue a piece last seen at most this long ago (s)
LINK_CENTRE_M = 1.0         # ... when it shares a person, or its centre is within this (m)
MERGE_GAP_S = 180.0         # piece-to-piece: join pieces that overlap or follow within this (s)
MERGE_CENTRE_M = 2.1        # ... when their centres are within this (m)
MIN_DURATION_S = 10.0       # drop groups shorter than this (s)
# ===========================================================================

TODAY = datetime.date.today().isoformat()
BEHAVIORS_DIR = ROOT / "Behaviors"
FRAME_COLUMNS = eh.BASE_COLUMNS + eh.KP_COLUMNS
GROUP_FRAME_COLUMNS = ["frame", "clock", "group_id", "person_id"]
GROUP_COLUMNS = ["group_id", "start_clock", "end_clock", "duration_s", "n_members", "member_person_ids",
                 "centroid_ground_x", "centroid_ground_y", "confidence"]
EPISODE_BEHAVIORS = ["sitting", "standing"]


# ---------------------------------------------------------------------------
# Gathering method (draft v0): settings in the GATHERING block above.
# ---------------------------------------------------------------------------
def _seg_point(P, A, B):
    """Distance from points P to segments A-B (arrays (..., 2))."""
    AB = B - A
    t = np.clip(((P - A) * AB).sum(-1) / np.maximum((AB ** 2).sum(-1), 1e-12), 0, 1)
    return np.hypot(*np.moveaxis(A + AB * t[..., None] - P, -1, 0))


def _gaze_distances(seg):
    """Pairwise shortest distance between gaze segments seg[i] = (start, end); 0 where they cross."""
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    a0, a1, b0, b1 = np.broadcast_arrays(seg[:, None, 0], seg[:, None, 1], seg[None, :, 0], seg[None, :, 1])
    crosses = ((cross(a1 - a0, b0 - a0) * cross(a1 - a0, b1 - a0) < 0)
               & (cross(b1 - b0, a0 - b0) * cross(b1 - b0, a1 - b0) < 0))
    d = np.minimum.reduce([_seg_point(a0, b0, b1), _seg_point(a1, b0, b1), _seg_point(b0, a0, a1), _seg_point(b1, a0, a1)])
    d = np.where(crosses, 0.0, d)
    np.fill_diagonal(d, 0.0)
    return (d + d.T) / 2


def _frame_groups(f):
    """Step 2 for one frame: list of (member person_ids, centre xy)."""
    if len(f) < 2:
        return []
    p = f[["position_x", "position_y"]].to_numpy()
    face = f[["fx", "fy"]].to_numpy()
    ids = f["person_id"].to_numpy()
    seg = np.stack([p + GAZE_NEAR_M * face, p + GAZE_FAR_M * face], 1)
    lab = fcluster(linkage(squareform(_gaze_distances(seg), checks=False), "complete"), GAZE_LINK_M, "distance")
    out = []
    for L in np.unique(lab):
        m = lab == L
        while m.sum() >= 2:  # keep members within GROUP_RADIUS_M of the centre, recomputing the centre
            centre = p[m].mean(0)
            keep = m & (np.hypot(*(p - centre).T) <= GROUP_RADIUS_M)
            if (keep == m).all():
                break
            m = keep
        if m.sum() >= 2:
            out.append((frozenset(ids[m]), p[m].mean(0)))
    return out


def _pieces(groups_by_time):
    """Step 3: chain frame groups into pieces. groups_by_time: [(clock_s, members, centre), ...] sorted."""
    pieces, active = [], []
    for t, mem, cen in groups_by_time:
        active = [k for k in active if t - pieces[k]["last_t"] <= LINK_GAP_S]
        best, best_score = None, None
        for k in active:
            pc = pieces[k]
            if pc["last_t"] == t:
                continue
            shared = len(mem & pc["last_mem"])
            dist = float(np.hypot(*(cen - pc["last_c"])))
            if shared > 0 or dist <= LINK_CENTRE_M:
                score = (shared, -dist)
                if best_score is None or score > best_score:
                    best, best_score = k, score
        if best is None:
            pieces.append({"rows": []})
            best = len(pieces) - 1
            active.append(best)
        pc = pieces[best]
        pc["rows"].append((t, mem, cen))
        pc["last_t"], pc["last_mem"], pc["last_c"] = t, mem, cen
    return [pc["rows"] for pc in pieces]


def _merge(pieces):
    """Step 4: join pieces that overlap or follow within MERGE_GAP_S at nearly the same place."""
    info = []
    for rows in pieces:
        c = np.array([r[2] for r in rows])
        info.append({"t0": rows[0][0], "t1": rows[-1][0], "c": c.mean(0), "c0": c[:10].mean(0), "c1": c[-10:].mean(0)})
    parent = list(range(len(info)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    order = sorted(range(len(info)), key=lambda i: info[i]["t0"])
    for ai, a in enumerate(order):
        A = info[a]
        for b in order[ai + 1:]:
            B = info[b]
            gap = B["t0"] - A["t1"]
            if gap > MERGE_GAP_S:
                continue
            dist = np.hypot(*(B["c0"] - A["c1"])) if gap > 0 else np.hypot(*(B["c"] - A["c"]))
            if dist <= MERGE_CENTRE_M:
                parent[root(b)] = root(a)
    merged = {}
    for i, rows in enumerate(pieces):
        merged.setdefault(root(i), []).extend(rows)
    groups = [sorted(rows, key=lambda r: r[0]) for rows in merged.values()]
    groups = [g for g in groups if g[-1][0] - g[0][0] >= MIN_DURATION_S]
    return sorted(groups, key=lambda g: g[0][0])


def find_groups(frames, episodes, behavior, fps):
    """Frame table in, group frames out.

    frames    the day's frame table (columns in the module docstring), sorted by clock_s, person_id.
              Rows with blank position_x/y are people out of view or without a ground point: drop them
              before clustering. uncertainty_m above about 1 m (position_source "box") is rough.
    episodes  {"sitting": DataFrame, "standing": DataFrame} from 7.1 (window_start_s / window_end_s are
              seconds since midnight, like clock_s; person_id joins), or {} if not loaded.
    behavior  (folder name, config.json dict, rules.json dict or None, version)
    fps       processed frames per second (day_frame = round(clock_s x fps))

    Return a DataFrame with one row per person per frame they are in a group:
        frame (day_frame), clock, group_id (any label, the same across a group's frames), person_id
        and optionally confidence (0-1 per row; groups.csv takes the mean).
    One frame alone flickers: Gathering is "for a period of time", so a group must persist across
    frames before it counts (decide how long through the Describing Behavior skill).
    """
    name = (behavior[2] or {}).get("behavior", behavior[0].lower())
    # step 1: who can be in a group
    d = frames[frames["position_x"].notna() & (frames["uncertainty_m"] <= MAX_UNCERTAINTY_M)].copy()
    d = d.sort_values(["person_id", "clock_s"], kind="stable")
    for k in ("facing_x", "facing_y"):
        d[k + "_s"] = d.groupby("person_id")[k].transform(
            lambda s: s.rolling(FACING_SMOOTH_FRAMES, center=True, min_periods=1).mean())
    norm = np.hypot(d["facing_x_s"], d["facing_y_s"])
    d["fx"], d["fy"] = d["facing_x_s"] / norm, d["facing_y_s"] / norm
    stopped = d["in_stop"].fillna(False).astype(bool) | (d["speed"] < SLOW_SPEED_MS)
    d = d[stopped & d["fx"].notna()]
    # recordings (clip_id ..._<NN><cc>) are separate: people and groups are not joined across them
    d["recording"] = d["clip_id"].str.extract(r"_(\d{2})[a-z]{2}$", expand=False).fillna("00")
    groups = []
    for _, rec in d.groupby("recording", sort=True):
        by_time = [(t, mem, cen) for t, f in rec.groupby("clock_s", sort=True) for mem, cen in _frame_groups(f)]
        groups += _merge(_pieces(by_time))
    groups.sort(key=lambda g: g[0][0])
    # output: one row per person per frame the group was actually found
    day = str(frames["person_id"].iloc[0]).split("_")[0] if len(frames) else "day"
    clock_of = dict(zip(frames["day_frame"], frames["clock"]))
    rows = []
    for n, g in enumerate(groups, 1):
        gid = f"{name}_{day}_{CAMERA}_g{n:05d}"
        times = sorted({r[0] for r in g})
        span = times[-1] - times[0]
        detected = min(1.0, len(times) / (span * fps + 1))
        seen = {}
        for t, mem, _ in g:
            seen.setdefault(t, set()).update(mem)
        for t in times:
            frame = int(round(t * fps))
            clock = clock_of.get(frame, da.clock(t))
            for pid in sorted(seen[t]):
                rows.append((frame, clock, gid, pid, round(detected, 3)))
    out = pd.DataFrame(rows, columns=GROUP_FRAME_COLUMNS + ["confidence"])
    # two clock_s values can round to the same day_frame: keep one row per frame, group and person
    return out.drop_duplicates(["frame", "group_id", "person_id"]).reset_index(drop=True)
# ---------------------------------------------------------------------------


def group_behaviors():
    out = []
    for d in sorted(BEHAVIORS_DIR.iterdir()):
        cp = d / "config.json"
        if not cp.exists() or (BEHAVIORS != "all" and d.name not in BEHAVIORS):
            continue
        cfg = json.load(open(cp))
        if cfg.get("type") != "multi_person_rule":
            continue
        rp = d / "rules.json"
        rules = json.load(open(rp)) if rp.exists() else None
        version = (rules or {}).get("version", 0)
        out.append((d.name, cfg, rules, version))
    return out


def pick_source(cfg):
    if SOURCE != "auto":
        return SOURCE
    feats = cfg["features_dir"]
    return "features" if feats.exists() and any(feats.glob("*_features_frames.csv")) else "handoff"


def dates_for(cfg, source):
    if source == "handoff":
        meta = handoff_meta(cfg)
        return [meta["date"]] if DATE == "all" else [DATE]
    return da.dates(cfg) if DATE == "all" else [DATE]


def handoff_meta(cfg):
    p = eh.handoff_dir(cfg) / "handoff.json"
    if not p.exists():
        raise SystemExit(f"No features folder and no handoff export ({p}): run 5.0 + 7.0, or "
                         f"Naming_Behaviors/export_gathering_handoff.py on the machine with the drive")
    return json.load(open(p))


def load_frames(cfg, date, source):
    """(frames, fps, list of (clip_id, rows)) for one day, from either source."""
    parts, fps = [], None
    if source == "features":
        day = da.load_day_table(cfg, date)  # stops with "run 7.0 first" if missing
        clocks = da.clip_clock(cfg)
        for clip_id in sorted(day["clip_id"].unique()):
            fps = fps or da.process_fps(cfg, clip_id)
            f, _ = da.clip_person_frames(cfg, day, clip_id, FRAME_COLUMNS, clocks)
            parts.append(f)
    else:
        meta = handoff_meta(cfg)
        if str(meta["date"]) != str(date):
            raise SystemExit(f"The handoff export is for {meta['date']}, not {date}: set DATE, or re-export")
        fps = float(meta["fps"])
        for c in meta["clips"]:
            parts.append(pd.read_csv(eh.handoff_dir(cfg) / c["file"]))
    frames = pd.concat(parts, ignore_index=True).sort_values(["clock_s", "person_id"], kind="stable").reset_index(drop=True)
    frames["day_frame"] = (frames["clock_s"] * fps).round().astype(int)
    return frames, fps, [(p["clip_id"].iloc[0], len(p)) for p in parts if len(p)]


def load_episodes(cfg, date):
    out = {}
    for b in EPISODE_BEHAVIORS:
        p = eh.newest_episodes(cfg, date, b)
        if p is None:  # no rule_results here: the handoff copy
            pat = re.compile(rf"^{re.escape(da.day_tag(cfg, date))}_{b}_v(\d+)_episodes\.csv$")
            hd = eh.handoff_dir(cfg)
            found = sorted((int(m.group(1)), q) for q in hd.glob("*.csv") if (m := pat.match(q.name))) if hd.exists() else []
            p = found[-1][1] if found else None
        if p is not None:
            out[b] = pd.read_csv(p).assign(source_file=p.name)
    return out


def check_group_frames(gf):
    missing = [c for c in GROUP_FRAME_COLUMNS if c not in gf]
    if missing:
        raise SystemExit(f"find_groups() must return columns {GROUP_FRAME_COLUMNS}; missing {missing}")
    if gf[GROUP_FRAME_COLUMNS].isna().any().any():
        raise SystemExit("find_groups() returned blank frame / clock / group_id / person_id values")


def summarize_groups(gf, frames, fps):
    """groups.csv from group frames: life span, members, centroid of their positions, confidence."""
    if not len(gf):
        return pd.DataFrame(columns=GROUP_COLUMNS)
    pos = (frames[["day_frame", "person_id", "clock_s", "position_x", "position_y"]].rename(columns={"day_frame": "frame"})
           .drop_duplicates(["frame", "person_id"]))
    g = gf.merge(pos, on=["frame", "person_id"], how="left")
    rows = []
    for gid, x in g.groupby("group_id", sort=False):
        t = x["clock_s"].fillna(x["frame"] / fps)  # the rows' own clock; frame / fps if a row has no match
        rows.append({"group_id": gid, "start_clock": da.clock(t.min()), "end_clock": da.clock(t.max()),
                     "duration_s": round(float(t.max() - t.min()), 2), "n_members": x["person_id"].nunique(),
                     "member_person_ids": ";".join(sorted(x["person_id"].unique())),
                     "centroid_ground_x": round(float(x["position_x"].mean()), 3) if x["position_x"].notna().any() else math.nan,
                     "centroid_ground_y": round(float(x["position_y"].mean()), 3) if x["position_y"].notna().any() else math.nan,
                     "confidence": round(float(x["confidence"].mean()), 3) if "confidence" in x and x["confidence"].notna().any() else math.nan})
    return pd.DataFrame(rows, columns=GROUP_COLUMNS).sort_values("start_clock", kind="stable")


def archive(path):
    if path.exists():
        (path.parent / "archive").mkdir(exist_ok=True)
        shutil.move(str(path), str(path.parent / "archive" / f"{path.stem}_{TODAY}_{int(time.time())}{path.suffix}"))


def save(df, path):
    archive(path)
    df.to_csv(path, index=False)


def run_day(cfg, date, behaviors, source):
    frames, fps, clips = load_frames(cfg, date, source)
    episodes = load_episodes(cfg, date) if USE_EPISODES else {}
    out_dir = cfg["site_dir"] / "rule_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = da.day_tag(cfg, date)
    positioned = frames["position_x"].notna()
    for b in behaviors:
        name, _, rules, version = b
        btag = f"{tag}_{(rules or {}).get('behavior', name.lower())}_v{version}"
        gf = find_groups(frames, episodes, b, fps)
        check_group_frames(gf)
        groups = summarize_groups(gf, frames, fps)
        save(gf[GROUP_FRAME_COLUMNS], out_dir / f"{btag}_group_frames.csv")
        save(groups, out_dir / f"{btag}_groups.csv")
        L = [f"7.4 group behaviors: {btag}  ({TODAY})",
             f"source: {source}; {len(clips)} clips, {len(frames)} rows, {frames['person_id'].nunique()} people, "
             f"{fps:g} fps, clock {frames['clock'].iloc[0]} to {frames['clock'].iloc[-1]}",
             f"rows with a position: {positioned.mean():.1%}",
             "episodes: " + (", ".join(f"{k} ({v['source_file'].iloc[0]}, {len(v)})" for k, v in episodes.items()) or "none"),
             f"rules.json: {'v' + str(version) if rules else 'none yet (Describing Behavior skill)'}",
             f"groups: {len(groups)} ({len(gf)} group-frame rows)"
             + ("  <- find_groups() is still the placeholder" if not len(gf) else ""),
             "8.0 does not read these files yet."]
        save_txt = out_dir / f"{btag}_group_report.txt"
        archive(save_txt)
        save_txt.write_text("\n".join(L) + "\n")
        print("\n".join(L))
    print(f"\nSaved to {out_dir}")


def main():
    behaviors = group_behaviors()
    if not behaviors:
        raise SystemExit('No Behaviors/<Name>/config.json with type "multi_person_rule"')
    cfg = load_config(SITE, CAMERA)
    source = pick_source(cfg)
    for date in dates_for(cfg, source):
        run_day(cfg, date, behaviors, source)


if __name__ == "__main__":
    main()
