"""Helpers for levels_morph.ipynb: cam01c vs cam02c on 2026-12-02, one level at a time.

  L0 presence   every foot point (1 per person per second) as a small dot; a stay (a person within DWELL_RADIUS_M of the
                stay's running centre for at least MIN_STAY_S) becomes one dot, area = its duration; optional heat map
  L1 movement   the same rows split: moving (trajectories) / stationary (runs of val_L1 == stationary, one dot each)
  L2 posture    stationary -> Sitting / Standing episodes (8.0) or "posture not decided"; moving -> Traveling Through
                paths (8.0, conf >= TT_PATH_MIN_CONF) or "moving, not Traveling Through"

Sources: L0 and L1 rows = camera_depth_distance's detections.parquet (results/nycmancolumbuspark/<cam>/), strict
(counted only, no image-only), kept to each camera's detectable area (bmap_time's detect view). L2 = 8.0's tables
through report_utils with the question's strict selection (bmap_time.load). Imports bmap_time and cdd_common read-only;
changes no shared code. Positions in meters only; no camera frames, no images of people.

build(...) writes results/data/levels_*.parquet + levels_settings.json + the agreement table; render_level() and
make_level_gif() draw from those files alone.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bmap_time as bt  # noqa: E402  (this folder; imports bmap_lib read-only)

ROOT = bt.ROOT
CDD = ROOT / "Asking Questions" / "camera_depth_distance"
if str(CDD) not in sys.path:
    sys.path.insert(0, str(CDD))
_dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave no __pycache__ in camera_depth_distance
import cdd_common  # noqa: E402  (read-only)
sys.dont_write_bytecode = _dwb

DATA = bt.DATA
FRAMES = bt.FRAMES
OUT = bt.RESULTS

NEAR_BLACK = "#222222"
MOVING = bt.DRAW["OTHER_COLOR"]   # moving, uncategorised: sand (bmap_time's D2 style; legend swatches read DRAW live)
STATIONARY = "#d95f02"   # L1 stationary: dark orange
TT = "#2166ac"           # L2 Traveling Through: the only blue (legend swatch; drawn as a Blues density)
DRAW = bt.DRAW   # one movement style for every map: bmap_time.DRAW, set by bt.set_style() from the notebook SETTINGS
SIT = "#1b9e77"
STAND = "#7570b3"
KIND_COLOR = {"stay": NEAR_BLACK, "stationary": STATIONARY, "undecided": STATIONARY, "sitting": SIT, "standing": STAND}
HEAT_CMAP = bt.bl.ramp("#6e6e6e", light="#f6f6f6", name="heat")
CENSOR_TOL_S = 1.5       # an item starting / ending within this of a clip or coverage edge is censored (1 fps rows)
COVERAGE_JOIN_S = 5      # cam01c chapters closer than this are one coverage span
DOT_MIN_PT2, DOT_MAX_PT2 = 4.0, 520.0
LEVEL_TITLE = {"L0": "L0 spatial presence", "L1": "L1 movement", "L2": "L2 postural behavior"}


# ------------------------------------------------------------------ settings and loading
def question_settings(data_dir=DATA):
    """The behavioral map's settings.json: the strict selection, WINDOW_MIN, STEP_MIN, span, blocks, morph starts."""
    return json.loads((Path(data_dir) / "settings.json").read_text())


def check_inputs(site, cameras):
    """Stops (SystemExit) when camera_depth_distance has no detections for a camera."""
    missing = [c for c in cameras if not (CDD / "results" / site / c / "detections.parquet").exists()]
    if missing:
        raise SystemExit(f"STOP: camera_depth_distance has no detections.parquet for {missing}: run its 00_setup first "
                         f"(this notebook doesn't rebuild it)")


def load(S):
    """Everything the levels need: the question's strict 8.0 selection (bmap_time.load), the detections rows of each
    camera inside its detectable area, places, recorded spans. S = this notebook's SETTINGS (dict)."""
    Q = question_settings()
    check_inputs(S["SITE"], S["CAMERAS"])
    SB = {k: Q[k] for k in ("SITE", "CAMERAS", "BASE_CAMERA", "BEHAVIORS", "STATUSES", "MIN_CONFIDENCE", "COUNTED_ONLY",
                            "INCLUDE_IMAGE_ONLY", "INCLUDE_CENSORED", "RULE_VERSIONS")}
    SB["TIME_MATCH"] = "span"
    B = bt.load(SB)
    dets = cdd_common.load_detections(S["SITE"], S["CAMERAS"])
    rows = []
    for c in S["CAMERAS"]:
        d = dets[c]
        d = d[d.x_m.notna() & d.y_m.notna() & d.val_L1.notna()]
        d = pd.DataFrame({"camera": c, "person_id": d.person_id.values, "clip_id": d.clip_id.values, "t": d.t.values,
                          "x": d.x_m.values, "y": d.y_m.values, "val_L1": d.val_L1.values})
        d["sec"] = np.floor(d.t).astype(int)
        d = d.sort_values(["person_id", "t"]).drop_duplicates(["person_id", "sec"])
        d = d[bt.bl.inside(d, B["DETECT"][c])]
        rows.append(d)
    R = pd.concat(rows, ignore_index=True)
    R["in_overlap"] = bt.bl.inside(R, B["OVERLAP"])
    edges = {c: coverage_edges(B["clips"], c) for c in S["CAMERAS"]}
    return {"S": S, "Q": Q, "B": B, "rows": R, "edges": edges, "dets": dets}


def coverage_edges(clips, camera):
    """Sorted (start, end) spans that count as edges: cam02c's clips one by one; cam01c's chapters joined."""
    return np.array(bt.segments(clips, camera, COVERAGE_JOIN_S), float)


def clock_check(ctx, n=3):
    """n rows per camera, detections vs 8.0's movement.csv.gz (same person_id and second)."""
    M = ctx["B"]["MOVE"]
    out = []
    for c in ctx["S"]["CAMERAS"]:
        r = ctx["rows"][ctx["rows"].camera == c]
        m = M[M.camera == c][["person_id", "t_s", "x", "y"]]
        j = r.merge(m, left_on=["person_id", "sec"], right_on=["person_id", "t_s"], suffixes=("_det", "_mov"))
        s = j.sample(n, random_state=3)
        out.append(s.assign(camera=c)[["camera", "person_id", "t", "t_s", "x_det", "x_mov", "y_det", "y_mov"]])
        out.append(pd.DataFrame([{"camera": c, "person_id": f"matched {len(j)} of {len(r)} rows; median |dx| "
                                  f"{(j.x_det - j.x_mov).abs().median():.3f} m, |dy| {(j.y_det - j.y_mov).abs().median():.3f} m"}]))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ building items
def _edge_flags(start, end, edges):
    """censored_start / censored_end and the edge-span index of each item (start, end in s)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    i = np.clip(np.searchsorted(edges[:, 0], start, side="right") - 1, 0, len(edges) - 1)
    cs = (start - edges[i, 0]) <= CENSOR_TOL_S
    j = np.clip(np.searchsorted(edges[:, 0], np.maximum(end - 1e-6, start), side="right") - 1, 0, len(edges) - 1)
    ce = (edges[j, 1] - end) <= CENSOR_TOL_S
    return cs, ce, i, j


def _item_rows(c, pid, t, x, y, i0, i1):
    k = slice(i0, i1 + 1)
    a, b = slice(i0, min(i0 + 3, i1 + 1)), slice(max(i1 - 2, i0), i1 + 1)
    return {"camera": c, "person_id": pid, "start": float(t[i0]), "end": float(t[i1]) + 1.0,
            "x": float(np.median(x[k])), "y": float(np.median(y[k])), "xs": float(np.median(x[a])), "ys": float(np.median(y[a])),
            "xe": float(np.median(x[b])), "ye": float(np.median(y[b])), "n_rows": i1 - i0 + 1}


def l0_stays(R, S):
    """Geometric stays: per person, consecutive rows (gaps <= GAP_S) within DWELL_RADIUS_M of the stay's running centre
    for at least MIN_STAY_S. Returns (stays, per-row stay index or -1). Uses no moving / stationary label."""
    member = np.full(len(R), -1)
    out = []
    Rr = R.reset_index(drop=True)
    for (c, pid), g in Rr.groupby(["camera", "person_id"], sort=False):
        idx = g.index.to_numpy()
        t, x, y = g.t.to_numpy(), g.x.to_numpy(), g.y.to_numpy()
        n, i = len(t), 0
        while i < n:
            j, sx, sy, k = i, x[i], y[i], 1
            while j + 1 < n and t[j + 1] - t[j] <= S["GAP_S"] and math.hypot(x[j + 1] - sx / k, y[j + 1] - sy / k) <= S["DWELL_RADIUS_M"]:
                j += 1
                sx += x[j]
                sy += y[j]
                k += 1
            if t[j] + 1 - t[i] >= S["MIN_STAY_S"]:
                member[idx[i:j + 1]] = len(out)
                out.append(dict(_item_rows(c, pid, t, x, y, i, j), src=len(out)))
                i = j + 1
            else:
                i += 1
    return pd.DataFrame(out), member


def l1_runs(R, S):
    """Runs of val_L1 == stationary per person (consecutive rows, gaps <= GAP_S, broken by any moving row), kept if
    >= MIN_STAY_S. Returns (runs, per-row run index or -1)."""
    member = np.full(len(R), -1)
    out = []
    Rr = R.reset_index(drop=True)
    for (c, pid), g in Rr.groupby(["camera", "person_id"], sort=False):
        idx = g.index.to_numpy()
        t, x, y = g.t.to_numpy(), g.x.to_numpy(), g.y.to_numpy()
        st = (g.val_L1 == "stationary").to_numpy()
        n, i = len(t), 0
        while i < n:
            if not st[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and st[j + 1] and t[j + 1] - t[j] <= S["GAP_S"]:
                j += 1
            if t[j] + 1 - t[i] >= S["MIN_STAY_S"]:
                member[idx[i:j + 1]] = len(out)
                out.append(dict(_item_rows(c, pid, t, x, y, i, j), src=len(out)))
            i = j + 1
    return pd.DataFrame(out), member


def finish_items(items, edges, level, kind_col=None, kind=None):
    if not len(items):
        return items
    parts = []
    for c, g in items.groupby("camera"):
        g = g.copy()
        g["censored_start"], g["censored_end"], g["seg"], g["seg_end"] = _edge_flags(g.start, g.end, edges[c])
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["level"] = level
    if kind is not None:
        out["kind"] = kind
    out["duration_s"] = out.end - out.start
    return out


def l2_assign(runs, sel, share):
    """Each L1 run: seconds overlapped by the same person's Sitting / Standing episodes; decided (sitting / standing)
    when the larger covers >= share of the run, else 'undecided'. Also 'any_episode' (any overlap at all)."""
    ep = sel[sel.behavior.isin(["sitting", "standing"])][["person_id", "behavior", "start_s", "end_s"]]
    j = runs.reset_index().merge(ep, on="person_id", how="left")
    j["ov"] = (np.minimum(j.end, j.end_s) - np.maximum(j.start, j.start_s)).clip(lower=0).fillna(0)
    ov = j.pivot_table(index="index", columns="behavior", values="ov", aggfunc="sum").reindex(runs.index).fillna(0)
    for b in ("sitting", "standing"):
        if b not in ov:
            ov[b] = 0.0
    dur = runs.end - runs.start
    best = np.where(ov.sitting >= ov.standing, "sitting", "standing")
    sh = np.maximum(ov.sitting, ov.standing) / dur
    out = runs.copy()
    out["l2_share"] = sh.round(3)
    out["l2_label"] = np.where(sh >= share, best, "undecided")
    out["any_episode"] = (ov.sitting + ov.standing) > 0
    return out


def l2_fill(runs, sel, share, radius, gap_s=60.0):
    """Second pass for runs l2_assign left 'undecided', because the two sources don't always share person_id
    (camera_depth_distance's tracks vs 8.0's episodes) and one stay can be split into several runs:
      'same spot & time'    an 8.0 Sitting / Standing episode of ANY person_id within `radius` m of the run that covers
                            >= `share` of the run's time (the largest wins)
      'same person, split'  else the same person's decided run within `radius` m and `gap_s` s (the nearest in time)
    Runs decided by l2_assign keep 'same person'; the rest stay 'undecided'. Column l2_match says which rule."""
    out = runs.copy()
    out["l2_match"] = np.where(out.l2_label != "undecided", "same person", "")
    ep = sel[sel.behavior.isin(["sitting", "standing"])].dropna(subset=["x", "y"])
    und = np.flatnonzero((out.l2_label == "undecided").to_numpy())
    lab = out.l2_label.to_numpy().astype(object)
    how = out.l2_match.to_numpy().astype(object)
    for i in und:
        r = out.iloc[i]
        e = ep[(ep.camera == r.camera) & (ep.start_s < r.end) & (ep.end_s > r.start)
               & (np.hypot(ep.x - r.x, ep.y - r.y) <= radius)]
        if len(e):
            ov = (np.minimum(e.end_s, r.end) - np.maximum(e.start_s, r.start)).clip(lower=0)
            by = ov.groupby(e.behavior.to_numpy()).sum()
            if by.max() / max(r.end - r.start, 1e-9) >= share:
                lab[i], how[i] = by.idxmax(), "same spot & time"
                continue
    dec = out[(pd.Series(lab, index=out.index) != "undecided").to_numpy()]
    for i in und:
        if how[i]:
            continue
        r = out.iloc[i]
        d = dec[(dec.camera == r.camera) & (dec.person_id == r.person_id) & (dec.start < r.end + gap_s)
                & (dec.end > r.start - gap_s) & (np.hypot(dec.x - r.x, dec.y - r.y) <= radius)]
        if len(d):
            k = (np.maximum(d.start - r.end, r.start - d.end).clip(lower=0)).to_numpy().argmin()
            lab[i], how[i] = lab[out.index.get_loc(d.index[k])], "same person, split"
    out["l2_label"] = lab
    out["l2_match"] = np.where(lab == "undecided", "", how)
    return out


def episodes_items(sel, B, edges):
    """8.0 Sitting / Standing episodes inside each camera's detectable area, as items (one position: x, y)."""
    e = sel[sel.behavior.isin(["sitting", "standing"])].dropna(subset=["x", "y"]).copy()
    e = e[bt.inside_detect(e, B["DETECT"])]
    it = pd.DataFrame({"camera": e.camera.values, "person_id": e.person_id.values, "start": e.start_s.values,
                       "end": e.end_s.values, "x": e.x.values, "y": e.y.values, "xs": e.x.values, "ys": e.y.values,
                       "xe": e.x.values, "ye": e.y.values, "n_rows": np.nan, "kind": e.behavior.values,
                       "instance_id": e.instance_id.values})
    it = finish_items(it, edges, "L2")
    # 8.0's own coverage censoring for episodes (same edges, its tolerance)
    it["censored_start"] = e.censored_start.astype(bool).values | it.censored_start.values
    it["censored_end"] = e.censored_end.astype(bool).values | it.censored_end.values
    return it


# ------------------------------------------------------------------ chaining across cam02c clips
def chain(items, radius, group="kind"):
    """Link an item that ends at its clip's end to one of the same group that starts at the next clip's start within
    radius m of where it ended (greedy, nearest first; one successor / predecessor each). Returns chain ids."""
    it = items.reset_index(drop=True)
    nxt = {}
    prv = set()
    cand = []
    A = it[it.censored_end]
    Bc = it[it.censored_start]
    for (grp, seg), a in A.groupby([group, "seg_end"]):
        b = Bc[(Bc[group] == grp) & (Bc.seg == seg + 1)]
        if not len(b):
            continue
        d = np.hypot(a.xe.to_numpy()[:, None] - b["xs"].to_numpy()[None, :], a.ye.to_numpy()[:, None] - b.ys.to_numpy()[None, :])
        ia, ib = np.nonzero(d <= radius)
        cand += [(d[p, q], a.index[p], b.index[q]) for p, q in zip(ia, ib)]
    for d, ia, ib in sorted(cand):
        if ia in nxt or ib in prv:
            continue
        nxt[ia] = ib
        prv.add(ib)
    cid = np.arange(len(it))
    for start in [i for i in range(len(it)) if i not in prv]:
        k = start
        while k in nxt:
            k = nxt[k]
            cid[k] = start
    return cid


def merge_chains(items):
    """One dot per chain: from the first start to the last end (gaps between clips counted in), position weighted by
    each member's duration; censored_start / end from the first / last member."""
    size = items.groupby("chain_id").item_id.transform("size")
    single = items[size == 1].copy()
    single["n_members"], single["chained"], single["recorded_s"] = 1, False, single.end - single.start
    single["person_ids"] = single.person_id
    rows = []
    for cid, g in items[size > 1].sort_values("start").groupby("chain_id", sort=False):
        w = (g.end - g.start).to_numpy()
        r = g.iloc[0].to_dict()
        r.update({"end": g.end.max(), "x": float(np.average(g.x, weights=w)), "y": float(np.average(g.y, weights=w)),
                  "censored_end": bool(g.sort_values("end").censored_end.iloc[-1]), "n_members": len(g),
                  "chained": len(g) > 1, "recorded_s": float(w.sum()),
                  "person_ids": ";".join(dict.fromkeys(g.person_id))})
        rows.append(r)
    out = pd.concat([single, pd.DataFrame(rows)], ignore_index=True)
    out["duration_s"] = out.end - out.start
    return out


def reverse_check(items, radius, cycle_s, group="kind"):
    """cam01c: how many items would chain with the same rule if consecutive pieces up to cycle_s apart (the cam02c clip
    cycle) and within radius counted as one (ends close to the next start in time and place). Nothing is drawn."""
    rows = []
    for grp, g in items.groupby(group):
        g = g.sort_values("start").reset_index(drop=True)
        s, e = g.start.to_numpy(), g.end.to_numpy()
        pairs = 0
        nxt = {}
        prv = set()
        for i in range(len(g)):
            gap = s - e[i]
            d = np.hypot(g["xs"].to_numpy() - g.xe.iloc[i], g.ys.to_numpy() - g.ye.iloc[i])
            ok = np.flatnonzero((gap >= 0) & (gap <= cycle_s) & (d <= radius))
            ok = [k for k in ok if k not in prv and k != i]
            if ok:
                k = min(ok, key=lambda k: gap[k])
                nxt[i] = k
                prv.add(k)
                pairs += 1
        longest_single = float((e - s).max()) if len(g) else 0.0
        longest_chain = 0.0
        for st in [i for i in range(len(g)) if i not in prv]:
            k, end = st, e[st]
            while k in nxt:
                k = nxt[k]
                end = e[k]
            longest_chain = max(longest_chain, end - s[st])
        in_chain = set(nxt) | prv
        rows.append({"group": grp, "items": len(g), "would chain (pairs)": pairs,
                     "share of items in a chain": round(len(in_chain) / len(g), 3) if len(g) else np.nan,
                     "share of time in a chain": round(float((e - s)[sorted(in_chain)].sum() / (e - s).sum()), 3) if in_chain else 0.0,
                     "longest single (s)": round(longest_single), "longest chain (s)": round(longest_chain)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ build
def build(ctx, log=print):
    """All items, chains, L2 labels, data files and the agreement table. Returns a dict of tables and reports."""
    S, B, R = ctx["S"], ctx["B"], ctx["rows"].reset_index(drop=True)
    edges = ctx["edges"]
    rep = {}
    # L0 stays, L1 runs
    stays, smem = l0_stays(R, S)
    runs, rmem = l1_runs(R, S)
    R["stay"] = smem
    R["run"] = rmem
    stays = finish_items(stays, edges, "L0", kind="stay")
    runs = finish_items(runs, edges, "L1", kind="stationary")
    in_stay = R.stay >= 0
    rep["L0 stay time L1 also calls stationary"] = round(float((R.val_L1[in_stay] == "stationary").mean()), 3)
    rep["L1 stationary time inside an L0 stay"] = round(float(in_stay[R.val_L1 == "stationary"].mean()), 3)
    # L2: runs decided by 8.0's episodes; moving seconds on a selected traveler path
    runs = l2_assign(runs, B["SEL"], S["L2_MATCH_SHARE"])
    runs = l2_fill(runs, B["SEL"], S["L2_MATCH_SHARE"], S["CHAIN_RADIUS_M"])
    rep["L2 runs by how they were decided"] = runs.groupby(["camera", "l2_match"]).size().to_dict()
    rep["L1 stationary runs with no L2 episode at all"] = {c: int((~g.any_episode).sum()) for c, g in runs.groupby("camera")}
    rep["L1 stationary runs"] = runs.groupby("camera").size().to_dict()
    tp = B["TT_PATHS"][B["TT_PATHS"].confidence >= S["TT_PATH_MIN_CONF"]]
    tt_keys = set(zip(tp.person_id, np.floor(tp.t_s).astype(int)))
    R["tt"] = (R.val_L1 == "moving") & np.array([(p, s) in tt_keys for p, s in zip(R.person_id, R.sec)], bool)
    # L2 = the L1 stationary runs, each drawn once in its label's colour (sitting / standing / undecided), so L2 is a
    # partition of L1's stationary time: no run is drawn twice, and 8.0 episodes outside every L1 run are not drawn
    # (counted in the report). Before 2026-12-14 L2 drew every 8.0 episode plus the undecided runs, which double-drew
    # time where an undecided run touched an episode, and showed episodes L1 never had.
    episodes = episodes_items(B["SEL"], B, edges)
    k = episodes.reset_index(drop=True).reset_index().merge(runs[["person_id", "start", "end"]], on="person_id",
                                                              how="left", suffixes=("", "_r"))
    k["ov"] = (np.minimum(k.end, k.end_r) - np.maximum(k.start, k.start_r)).clip(lower=0).fillna(0)
    cov = (k.groupby("index").ov.sum() / (episodes.end - episodes.start).to_numpy()).fillna(0)
    outside = cov.to_numpy() < 0.5
    rep["8.0 episodes mostly outside every L1 stationary run (not drawn in L2)"] = {
        c: int((outside & (episodes.camera == c).to_numpy()).sum()) for c in S["CAMERAS"]}
    undecided = runs.copy()
    undecided["kind"] = runs.l2_label.to_numpy()
    undecided["level"] = "L2"
    # chaining (cam02c), per level
    items = pd.concat([stays, runs.assign(kind="stationary"), undecided], ignore_index=True)
    items["item_id"] = np.arange(len(items))
    items["chain_id"] = items.item_id
    chain_rep = []
    for lvl, kinds in (("L0", ["stay"]), ("L1", ["stationary"]), ("L2", ["sitting", "standing", "undecided"])):
        for c in S["CAMERAS"]:
            m = (items.level == lvl) & items.kind.isin(kinds) & (items.camera == c)
            if c == "cam02c" and S["CHAIN_CAM02C"] and m.any():
                sub = items[m]
                cid = chain(sub, S["CHAIN_RADIUS_M"])
                items.loc[m, "chain_id"] = sub.item_id.to_numpy()[cid]
                ch = items[m].groupby("chain_id").agg(n=("item_id", "size"), s=("start", "min"), e=("end", "max"),
                                                      rec=("duration_s", "sum"))
                chained = ch[ch.n > 1]
                chain_rep.append({"level": lvl, "camera": c, "items": int(m.sum()), "chains made": len(chained),
                                  "items in chains": int(chained.n.sum()),
                                  "longest chain (min)": round(float((chained.e - chained.s).max()) / 60, 1) if len(chained) else 0,
                                  "longest single item (min)": round(float(items[m].duration_s.max()) / 60, 1),
                                  "share of stationary recorded time in chains": round(float(chained.rec.sum() / ch.rec.sum()), 3)})
    rep["chains"] = pd.DataFrame(chain_rep)
    cyc = 32.2 + 3
    rev = []
    for lvl, kinds in (("L1", ["stationary"]), ("L2", ["sitting", "standing"])):
        sub = items[(items.level == lvl) & items.kind.isin(kinds) & (items.camera == S["BASE_CAMERA"])]
        rev.append(reverse_check(sub, S["CHAIN_RADIUS_M"], cyc).assign(level=lvl))
    rep["reverse_check"] = pd.concat(rev, ignore_index=True)
    dots = pd.concat([merge_chains(g) for _, g in items.groupby(["level", "kind", "camera"])], ignore_index=True)
    dots["in_overlap"] = bt.bl.inside(dots, B["OVERLAP"])
    items["in_overlap"] = bt.bl.inside(items, B["OVERLAP"])
    # traveler paths for L2 (conf >= TT_PATH_MIN_CONF), instances touching the detectable area
    tpd = tp[tp.instance_id.isin(set(tp[bt.inside_detect(tp, B["DETECT"])].instance_id))]
    tpd = tpd[["camera", "instance_id", "person_id", "t_s", "x", "y"]].copy()
    tpd["in_overlap"] = bt.bl.inside(tpd, B["OVERLAP"])
    # files
    DATA.mkdir(parents=True, exist_ok=True)
    R.to_parquet(DATA / "levels_rows.parquet", index=False)
    items.drop(columns=["index"], errors="ignore").to_parquet(DATA / "levels_items.parquet", index=False)
    dots.drop(columns=["index"], errors="ignore").to_parquet(DATA / "levels_dots.parquet", index=False)
    tpd.to_parquet(DATA / "levels_tt.parquet", index=False)
    heat = heat_scale(R, B["clips"], ctx["Q"], S)
    meta = {k: S[k] for k in ("SITE", "CAMERAS", "BASE_CAMERA", "HEX_M", "POINT_S", "POINT_ALPHA", "DWELL_RADIUS_M",
                              "MIN_STAY_S", "GAP_S", "PATH_BREAK_S", "TT_PATH_MIN_CONF", "L2_MATCH_SHARE", "CHAIN_CAM02C",
                              "CHAIN_RADIUS_M", "DOT_CAP_S", "BASE_ALPHA", "PATH_ALPHA_PER_REC_MIN", "PATH_ALPHA",
                              "MOVE_ALPHA", "PATH_LW")}
    meta.update({"WINDOW_MIN": ctx["Q"]["WINDOW_MIN"], "STEP_MIN": ctx["Q"]["STEP_MIN"], "blocks": ctx["Q"]["blocks"],
                 "span": ctx["Q"]["span"], "morph_starts": ctx["Q"]["morph_starts"], "heat_vmax": heat})
    (DATA / "levels_settings.json").write_text(json.dumps(meta, indent=1, default=str))
    _data.cache_clear()
    _run_labels_cached.cache_clear()
    _tt_scale.cache_clear()
    log(f"wrote results/data/levels_rows ({len(R)}), levels_items ({len(items)}), levels_dots ({len(dots)}), "
        f"levels_tt ({len(tpd)}), levels_settings.json")
    return {"rows": R, "items": items, "dots": dots, "tt": tpd, "report": rep}


def heat_scale(R, clips, Q, S, q=0.99):
    """q99 of the L0 hexes (person-seconds per recorded minute) over all morph windows and both cameras."""
    vals = []
    for st in Q["morph_starts"]:
        a = bt.bl.clock_s(st)
        b = a + Q["WINDOW_MIN"] * 60
        for c in S["CAMERAS"]:
            r = R[(R.camera == c) & (R.t >= a) & (R.t < b)]
            rec = bt.rec_seconds(clips, c, a, b) / 60
            if len(r) and rec:
                qq, rr = bt.hex_axial(r.x, r.y, S["HEX_M"])
                vals.append(pd.Series(1.0, index=pd.MultiIndex.from_arrays([qq, rr])).groupby(level=[0, 1]).sum().to_numpy() / rec)
    v = np.concatenate(vals) if vals else np.array([1.0])
    return float(np.quantile(v, q))


# ------------------------------------------------------------------ agreement (inside the overlap)
def _hex_vals(x, y, w, rec, hex_m):
    if not len(x) or not rec:
        return pd.Series(dtype=float)
    q, r = bt.hex_axial(x, y, hex_m)
    return pd.Series(np.asarray(w, float) / rec, index=pd.MultiIndex.from_arrays([q, r])).groupby(level=[0, 1]).sum()


def _corr(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).fillna(0)
    if len(j) < 3 or j.a.std() == 0 or j.b.std() == 0:
        return np.nan
    return round(float(np.corrcoef(j.a, j.b)[0, 1]), 3)


def _dur_in(it, a, b):
    return (np.minimum(it.end, b) - np.maximum(it.start, a)).clip(lower=0)


def agreement(built, ctx):
    """Per morph window, inside the overlap: L0 hex correlation and totals; L1 share moving, hex correlation of
    stationary seconds; L2 share of stationary time sit / stand / undecided, hex correlation of sit- and stand-seconds.
    Seconds are recorded seconds (no chaining)."""
    S, Q, clips = ctx["S"], ctx["Q"], ctx["B"]["clips"]
    A, C = S["CAMERAS"]
    R = built["rows"][built["rows"].in_overlap]
    items = built["items"][built["items"].in_overlap]
    out = []
    for st in Q["morph_starts"]:
        a = bt.bl.clock_s(st)
        b = a + Q["WINDOW_MIN"] * 60
        row = {"window_start": bt.fmt(a), "window_end": bt.fmt(b)}
        hv = {}
        for c in (A, C):
            rec = bt.rec_seconds(clips, c, a, b) / 60
            r = R[(R.camera == c) & (R.t >= a) & (R.t < b)]
            row[f"recorded_min {c}"] = round(rec, 2)
            row[f"L0 person-s per rec min {c}"] = round(len(r) / rec, 1) if rec else np.nan
            row[f"L1 share moving {c}"] = round(float((r.val_L1 == "moving").mean()), 3) if len(r) else np.nan
            ru_ = items[(items.camera == c) & (items.level == "L1") & (items.kind == "stationary")]
            d = _dur_in(ru_, a, b)
            tot = d.sum()
            for lab in ("sitting", "standing", "undecided"):
                row[f"L2 share of stationary {lab} {c}"] = round(float(d[ru_.l2_label == lab].sum() / tot), 3) if tot else np.nan
            ep = items[(items.camera == c) & (items.level == "L2")]
            hv[c] = {"L0": _hex_vals(r.x, r.y, np.ones(len(r)), rec, S["HEX_M"]),
                     "L1": _hex_vals(r[r.val_L1 == "stationary"].x, r[r.val_L1 == "stationary"].y,
                                     np.ones(int((r.val_L1 == "stationary").sum())), rec, S["HEX_M"])}
            for lab in ("sitting", "standing"):
                e = ep[ep.kind == lab]
                hv[c][lab] = _hex_vals(e.x, e.y, _dur_in(e, a, b), rec, S["HEX_M"])
        row["L0 hex corr"] = _corr(hv[A]["L0"], hv[C]["L0"])
        row["L1 hex corr stationary"] = _corr(hv[A]["L1"], hv[C]["L1"])
        row["L2 hex corr sitting"] = _corr(hv[A]["sitting"], hv[C]["sitting"])
        row["L2 hex corr standing"] = _corr(hv[A]["standing"], hv[C]["standing"])
        out.append(row)
    return pd.DataFrame(out)


def agreement_figure(T, cameras):
    import matplotlib.pyplot as plt
    A, C = cameras
    x = np.arange(len(T))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=False)
    specs = [("L0 spatial presence", [("L0 hex corr", "hex correlation, person-seconds", "#222222", "-")]),
             ("L1 movement", [("L1 hex corr stationary", "hex correlation, stationary seconds", STATIONARY, "-"),
                              (f"L1 share moving {A}", f"share moving, {A}", MOVING, "--"),
                              (f"L1 share moving {C}", f"share moving, {C}", MOVING, ":")]),
             ("L2 postural behavior", [("L2 hex corr sitting", "hex correlation, sit-seconds", SIT, "-"),
                                       ("L2 hex corr standing", "hex correlation, stand-seconds", STAND, "-"),
                                       (f"L2 share of stationary undecided {A}", f"stationary undecided, {A}", STATIONARY, "--"),
                                       (f"L2 share of stationary undecided {C}", f"stationary undecided, {C}", STATIONARY, ":")])]
    for ax, (title, lines) in zip(axes, specs):
        for col, lab, colr, ls in lines:
            ax.plot(x, T[col], ls=ls, color=colr, marker="o", ms=3, label=lab)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_ylim(-0.4, 1.0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks(x[::2])
        ax.set_xticklabels(T.window_start[::2], rotation=45, fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("correlation / share")
    fig.suptitle(f"Does agreement fall as the level rises? {A} vs {C}, inside the overlap, 30-min windows "
                 f"(window start on the axis)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ drawing from the files
@lru_cache(maxsize=1)
def _data(data_dir=str(DATA)):
    d = Path(data_dir)
    return {"rows": pd.read_parquet(d / "levels_rows.parquet"), "dots": pd.read_parquet(d / "levels_dots.parquet"),
            "tt": pd.read_parquet(d / "levels_tt.parquet"), "clips": pd.read_csv(d / "clips.csv"),
            "S": json.loads((d / "levels_settings.json").read_text())}


def dot_area(sec, cap_s):
    return DOT_MIN_PT2 + (DOT_MAX_PT2 - DOT_MIN_PT2) * np.clip(np.asarray(sec, float), 0, cap_s) / cap_s


def draw_dots(ax, d, color, a, b, cap_s, zorder, label=None):
    """Dots sized by seconds inside [a, b); ring (outline only) = censored by the window or a clip / coverage edge;
    dashed edge = chained across cam02c clips (estimated)."""
    if not len(d):
        return 0
    sec = _dur_in(d, a, b)
    d = d[sec > 0]
    sec = sec[sec > 0]
    if not len(d):
        return 0
    ring = (d.start < a) | (d.end > b) | d.censored_start.astype(bool) | d.censored_end.astype(bool)
    ch = d.chained.astype(bool) if "chained" in d else pd.Series(False, index=d.index)
    s = dot_area(sec, cap_s)
    for rg in (False, True):
        for c_ in (False, True):
            m = ((ring == rg) & (ch == c_)).to_numpy()
            if not m.any():
                continue
            kw = dict(s=s[m], zorder=zorder + (0.05 if c_ else 0))
            if rg:
                kw.update(facecolors="none", edgecolors=color, linewidths=1.0)
            else:
                kw.update(color=color, alpha=0.6, edgecolors="white", linewidths=0.4)
            if c_:
                kw.update(edgecolors=NEAR_BLACK if not rg else color, linewidths=0.9, linestyles=(0, (2, 1.5)))
            ax.scatter(d.x.to_numpy()[m], d.y.to_numpy()[m], **kw)
    return int(len(d))


@lru_cache(maxsize=4)
def _tt_scale(data_dir, cell):
    D = _data(data_dir)
    S = D["S"]
    places = bt._places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
    wins = [(bt.bl.clock_s(s), bt.bl.clock_s(s) + S["WINDOW_MIN"] * 60) for s in S["morph_starts"]]
    return bt.tt_scale(D["tt"], "instance_id", D["clips"], wins, S["CAMERAS"], places[3], cell, S["PATH_BREAK_S"])


def tt_scale(data_dir=str(DATA)):
    """Fixed top of the Traveling Through density (paths per cell per 10 recorded min): q99 over every morph window and
    both cameras, the same rule (and data) as the paths GIF."""
    return _tt_scale(str(data_dir), DRAW["TT_RASTER_M"])


def tt_colorbar(fig, a=None, b=None, rect=(0.3, 0.155, 0.4, 0.011), data_dir=str(DATA)):
    if not bt.lines_mode():
        bt.tt_colorbar(fig, list(rect), tt_scale(data_dir), DRAW["TT_RASTER_M"])


def draw_lines(ax, df, key, color, alpha, lw, zorder, break_s, clip=None):
    from matplotlib.collections import LineCollection
    pieces = bt.path_pieces(df, key, break_s)
    if pieces:
        lc = LineCollection([p for p, _ in pieces], colors=color, linewidths=lw, alpha=min(1.0, alpha), zorder=zorder)
        ax.add_collection(lc)
        if clip is not None:
            lc.set_clip_path(clip)
    return len(pieces)


def draw_level_panel(ax, level, cam, a, b, heat=False, data_dir=str(DATA), title=None, points_only=False):
    """One camera, one level, seconds [a, b), from the levels files. Returns the subtitle numbers."""
    D = _data(data_dir)
    S = D["S"]
    clips = D["clips"]
    places = bt._places(S["SITE"], tuple(S["CAMERAS"]), S["BASE_CAMERA"])
    bt.panel_base(ax, S["SITE"], cam, "detect", S["BASE_CAMERA"], places, title or cam)
    rec = bt.rec_seconds(clips, cam, a, b) / 60
    rec_base = bt.rec_seconds(clips, S["BASE_CAMERA"], a, b) / 60
    k = (rec_base / rec) if (S["PATH_ALPHA_PER_REC_MIN"] and rec) else 1.0
    R = D["rows"]
    r = R[(R.camera == cam) & (R.t >= a) & (R.t < b)]
    dots = D["dots"]
    dots = dots[(dots.camera == cam) & (dots.end > a) & (dots.start < b)]
    cap = S["DOT_CAP_S"]
    note = f"{rec:.1f} recorded min"
    if level == "L0":
        if heat and len(r):
            g = pd.DataFrame({"q": 0, "r": 0}, index=[])
            qq, rr = bt.hex_axial(r.x, r.y, S["HEX_M"])
            g = pd.DataFrame({"q": qq, "r": rr}).value_counts().rename("n").reset_index()
            g["value_per_rec_min"] = g.n / rec if rec else 0
            g["cx"], g["cy"] = bt.hex_center(g.q, g.r, S["HEX_M"])
            from matplotlib.collections import PolyCollection
            ax.add_collection(PolyCollection(bt.hex_verts(g.cx.to_numpy(), g.cy.to_numpy(), S["HEX_M"]),
                                             array=g.value_per_rec_min.to_numpy(), cmap=HEAT_CMAP,
                                             norm=bt._norm(S["heat_vmax"]), edgecolors="none", alpha=S["BASE_ALPHA"],
                                             zorder=2.2))
        pts = r if points_only else r[r.stay < 0]
        ax.scatter(pts.x, pts.y, s=S["POINT_S"], color=NEAR_BLACK, alpha=S["POINT_ALPHA"], linewidths=0, zorder=4,
                   rasterized=True)
        n_st = 0 if points_only else draw_dots(ax, dots[(dots.level == "L0")], NEAR_BLACK, a, b, cap, 6)
        st_share = float((r.stay >= 0).mean()) if len(r) else 0
        note += f" · {len(r) / rec if rec else 0:.0f} person-s per rec. min"
        if not points_only:
            note += f" · stays {n_st} · {st_share:.0%} of time in stays"
    else:
        ax.scatter(r.x, r.y, s=S["POINT_S"], color=NEAR_BLACK, alpha=0.08, linewidths=0, zorder=3, rasterized=True)
        mv = r[r.val_L1 == "moving"].rename(columns={"t": "t_s"})
        share_mv = float((r.val_L1 == "moving").mean()) if len(r) else 0
        if level == "L1":  # nothing is Traveling Through yet: all moving in the uncategorised sand
            if bt.lines_mode():
                bt.draw_move_lines(ax, mv, None, k, min_walk=0, break_s=S["PATH_BREAK_S"])
            else:
                draw_lines(ax, mv, "person_id", "#8c8c8c", S["MOVE_ALPHA"] * k, S["PATH_LW"] * 0.7, 5, S["PATH_BREAK_S"])
            st_short = r[(r.val_L1 == "stationary") & (r.run < 0)]
            ax.scatter(st_short.x, st_short.y, s=S["POINT_S"], color=STATIONARY, alpha=0.3, linewidths=0, zorder=4.5,
                       rasterized=True)
            n_ru = draw_dots(ax, dots[(dots.level == "L1")], STATIONARY, a, b, cap, 6)
            note += f" · moving {share_mv:.0%} / stationary {1 - share_mv:.0%} · stationary runs {n_ru}"
        else:
            other = mv[~mv.tt]
            tt = D["tt"]
            tt = tt[(tt.camera == cam) & (tt.t_s >= a) & (tt.t_s < b)]
            clip = bt.poly_patch(ax, places[1][cam])
            if bt.lines_mode():  # L2 adds: Traveling Through turns blue on top of L1's sand (same widths and alphas)
                bt.draw_move_lines(ax, other, tt, k, clip, min_walk=0, break_s=S["PATH_BREAK_S"])
            else:
                draw_lines(ax, other, "person_id", "#8c8c8c", S["MOVE_ALPHA"] * k, S["PATH_LW"] * 0.7, 4.8, S["PATH_BREAK_S"])
            if bt.lines_mode():
                pass
            elif DRAW["MOVE_DRAW"] == "density":  # grey moving lines -> TT density -> dots
                bt.draw_tt_density(ax, tt, "instance_id", places[3], DRAW["TT_RASTER_M"], S["PATH_BREAK_S"], rec,
                                   tt_scale(data_dir), clip)
            else:
                draw_lines(ax, tt, "instance_id", TT, S["PATH_ALPHA"] * k, S["PATH_LW"], 5.2, S["PATH_BREAK_S"], clip)
            l2 = dots[dots.level == "L2"]
            n_u = draw_dots(ax, l2[l2.kind == "undecided"], STATIONARY, a, b, cap, 6.0)
            n_sd = draw_dots(ax, l2[l2.kind == "standing"], STAND, a, b, cap, 6.3)
            n_si = draw_dots(ax, l2[l2.kind == "sitting"], SIT, a, b, cap, 6.6)
            ru_ = r[r.run >= 0]
            lab = _run_labels(D).reindex(ru_.run.to_numpy())
            tot = len(ru_)
            sh = {x: (float((lab.to_numpy() == x).sum()) / tot if tot else 0) for x in ("sitting", "standing", "undecided")}
            note += (f" · stationary: sit {sh['sitting']:.0%} / stand {sh['standing']:.0%} / undecided {sh['undecided']:.0%}"
                     f" · traveler paths {tt.instance_id.nunique()}")
    if (clips[clips.camera == cam].status != "own clock").any():
        share, n_clips = bt.clip_share(clips, cam, a, b)
        note += f" · {share:.0%} of clips extrapolated" if n_clips else ""
    ax.text(0, 1.005, note, transform=ax.transAxes, fontsize=7.2, color="#555555", va="bottom")
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=16)
    return note


@lru_cache(maxsize=1)
def _run_labels_cached(data_dir):
    it = pd.read_parquet(Path(data_dir) / "levels_items.parquet", columns=["level", "kind", "src", "l2_label"])
    return it


def _run_labels(D, data_dir=str(DATA)):
    """Per L1 run index (rows.run): its L2 label. Runs were numbered in build order inside the L1 items."""
    it = _run_labels_cached(data_dir)
    l1 = it[(it.level == "L1") & (it.kind == "stationary")]
    return l1.set_index(l1.src.astype(int)).l2_label


def legend(fig, level, cap_s, heat_vmax=None, heat=False):
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    h = [Line2D([], [], ls="", marker="o", markersize=2, color=NEAR_BLACK, alpha=0.6, label="foot point (1 per person per second)")]
    if level == "L0":
        h.append(Line2D([], [], ls="", marker="o", markersize=8, color=NEAR_BLACK, alpha=0.6, label="stay (one dot, area = time)"))
    if level == "L1":
        h += [Line2D([], [], color=DRAW["OTHER_COLOR"], lw=1.2, label="moving"),
              Line2D([], [], ls="", marker="o", markersize=8, color=STATIONARY, alpha=0.6, label="stationary run (area = time)")]
    if level == "L2":
        h += [Line2D([], [], color=DRAW["TT_COLOR"], lw=2.0, solid_capstyle="round", label="Traveling Through (conf ≥ 0.8, all paths)"),
              Line2D([], [], color=DRAW["OTHER_COLOR"], lw=1.2, label="moving, not Traveling Through"),
              Line2D([], [], ls="", marker="o", markersize=8, color=SIT, alpha=0.6, label="sitting (stationary run, mostly a Sitting episode)"),
              Line2D([], [], ls="", marker="o", markersize=8, color=STAND, alpha=0.6, label="standing (stationary run, mostly a Standing episode)"),
              Line2D([], [], ls="", marker="o", markersize=8, color=STATIONARY, alpha=0.6, label="stationary, posture not decided")]
    h += [Line2D([], [], ls="", marker="o", markersize=8, mfc="none", mec="#555555", label="ring = at least this long (cut by window or clip)"),
          Line2D([], [], ls="", marker="o", markersize=8, mfc="#bbbbbb", mec=NEAR_BLACK, mew=0.9, linestyle="none",
                 label="dark dashed edge = chained across cam02c clips (estimated)"),
          Line2D([], [], color=NEAR_BLACK, ls=(0, (5, 3)), lw=1.4, label="overlap: both cameras detect")]
    for lab, sec in (("10 s", 10), ("1 min", 60), ("5 min", 300), (f"{cap_s // 60:.0f}+ min", cap_s)):
        h.append(Line2D([], [], ls="", marker="o", markersize=math.sqrt(dot_area(sec, cap_s)), color="#888888", alpha=0.6,
                        label=lab))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.8, frameon=False)
    if heat and heat_vmax:
        cax = fig.add_axes([0.3, 0.135, 0.4, 0.012])
        cb = fig.colorbar(ScalarMappable(bt._norm(heat_vmax), HEAT_CMAP), cax=cax, orientation="horizontal")
        cb.set_label("person-seconds per recorded minute per 1 m hexagon (÷ 60 = average people there at any moment)", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)


def render_level(level, window_start, window_min, heat=False, out=None, data_dir=str(DATA), dpi=110, cameras=None,
                 points_only=False, title=None):
    """One frame of one level (cameras side by side), from results/data/levels_* alone. window_start '13:40' or s."""
    D = _data(data_dir)
    S = D["S"]
    cameras = cameras or S["CAMERAS"]
    a = bt.bl.clock_s(window_start) if isinstance(window_start, str) else float(window_start)
    b = a + float(window_min) * 60
    fig, axes = bt.frame_axes(cameras)
    for ax, c in zip(axes[0], cameras):
        draw_level_panel(ax, level, c, a, b, heat, data_dir, points_only=points_only)
    clips = D["clips"]
    recs = {c: bt.rec_seconds(clips, c, a, b) / 60 for c in cameras}
    share, _ = bt.clip_share(clips, "cam02c", a, b)
    sub = (f"{bt.fmt(a)}–{bt.fmt(b)}  ·  recorded " + ", ".join(f"{c} {m:.1f} min" for c, m in recs.items())
           + (f"  ·  cam02c: {share:.0%} of clips extrapolated" if np.isfinite(share) else ""))
    head = title or f"{LEVEL_TITLE[level]}{' (with heat map)' if heat else ''}, detectable area (cam01c = its whole study area; dashed = both cameras detect)"
    fig.suptitle(f"{head}\n{sub}", x=0.01, ha="left", fontsize=11.5)
    fig.subplots_adjust(top=0.86, bottom=0.23, wspace=0.08)
    legend(fig, "L0" if points_only else level, S["DOT_CAP_S"], S["heat_vmax"], heat)
    if level == "L2" and not points_only:
        tt_colorbar(fig, rect=(0.3, 0.175, 0.4, 0.011), data_dir=data_dir)
    if S.get("PATH_ALPHA_PER_REC_MIN") and level != "L0":
        fig.text(0.01, 0.165, f"Line alpha × (cam01c's recorded min ÷ this camera's) per window, capped at {DRAW['ALPHA_CAP']}"
                 + ("; Traveling Through: paths per cell per 10 recorded min, one fixed scale." if (level == "L2" and not bt.lines_mode()) else "."),
                 fontsize=7.5, color="#333333")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor="white")
    return fig


def make_level_gif(level, starts, window_min, out, heat=False, frames_dir=None, frame_s=1.0, last_s=3.0, dpi=90,
                   data_dir=str(DATA)):
    import matplotlib.pyplot as plt
    frames_dir = Path(frames_dir or FRAMES)
    tagv = f"{level}{'_heat' if heat else ''}"
    paths = []
    for s in starts:
        a = bt.bl.clock_s(s) if isinstance(s, str) else float(s)
        p = frames_dir / f"levels_{tagv}_{bt.fmt(a).replace(':', '')}.png"
        fig = render_level(level, a, window_min, heat, out=p, data_dir=data_dir, dpi=dpi)
        plt.close(fig)
        paths.append(p)
    bt.write_gif(paths, out, frame_s, last_s)
    return paths


def levels_figure(a, b, title, data_dir=str(DATA)):
    """Rows L0, L1, L2 x columns cameras for [a, b)."""
    D = _data(data_dir)
    S = D["S"]
    cams = S["CAMERAS"]
    fig, axes = bt.frame_axes(cams, rows=3, panel=(6.4, 7.2))
    for i, lv in enumerate(("L0", "L1", "L2")):
        for ax, c in zip(axes[i], cams):
            draw_level_panel(ax, lv, c, a, b, data_dir=data_dir, title=f"{LEVEL_TITLE[lv]} · {c}")
    from matplotlib.lines import Line2D
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(top=0.95, bottom=0.085, wspace=0.08, hspace=0.2)
    tt_colorbar(fig, rect=(0.3, 0.062, 0.4, 0.006), data_dir=data_dir)
    h = [Line2D([], [], ls="", marker="o", markersize=7, color=col, alpha=0.6, label=lab) for col, lab in
         ((NEAR_BLACK, "L0 stay"), (STATIONARY, "L1 stationary run / L2 posture not decided"), (SIT, "L2 sitting"),
          (STAND, "L2 standing"))]
    h += [Line2D([], [], color=DRAW["OTHER_COLOR"], lw=1.2, label="moving (L1) / moving, not Traveling Through (L2)"),
          Line2D([], [], color=DRAW["TT_COLOR"], lw=2.0, solid_capstyle="round", label="L2 Traveling Through (conf ≥ 0.8, all paths)"),
          Line2D([], [], ls="", marker="o", markersize=8, mfc="none", mec="#555555", label="ring = at least this long"),
          Line2D([], [], ls="", marker="o", markersize=8, mfc="#bbbbbb", mec=NEAR_BLACK, label="dark dashed edge = chained (cam02c)")]
    for lab, sec in (("10 s", 10), ("1 min", 60), ("5 min", 300), (f"{S['DOT_CAP_S'] // 60:.0f}+ min", S["DOT_CAP_S"])):
        h.append(Line2D([], [], ls="", marker="o", markersize=math.sqrt(dot_area(sec, S["DOT_CAP_S"])), color="#888888",
                        alpha=0.6, label=lab))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=8, frameon=False)
    return fig


def level_blocks_figure(level, blocks, title, data_dir=str(DATA)):
    """One level in equal blocks: rows = blocks [(a, b) in s], columns = cameras, the level's own legend. Used for
    the behavioral map (L2) by blocks."""
    D = _data(data_dir)
    S = D["S"]
    cams = S["CAMERAS"]
    fig, axes = bt.frame_axes(cams, rows=len(blocks), panel=(6.4, 7.2))
    clips = D["clips"]
    for i, (a, b) in enumerate(blocks):
        for ax, c in zip(axes[i], cams):
            draw_level_panel(ax, level, c, a, b, data_dir=data_dir, title=f"{c}  {bt.fmt(a)}–{bt.fmt(b)}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(top=0.95, bottom=0.1, wspace=0.08, hspace=0.2)
    legend(fig, level, S["DOT_CAP_S"], S["heat_vmax"], False)
    return fig
