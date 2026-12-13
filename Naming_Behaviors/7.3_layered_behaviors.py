"""7.3 Layered behaviors: behaviors built on other behaviors' results.

HOW TO USE: set SITE, CAMERA and DATES in SETTINGS below, then press Run (play button).
No Terminal input. Run after 7.1 and 7.2 (the route map). No footage is touched. Scores per
person per day (7.0's day table), like 7.1; "the end of the footage" is the end of the person's recording.

1. Re-scores Traveling Through with the route map (route_similarity now known) and writes it next to
   7.1's result as <site>_<date>_<camera>_traveling_through_v<version>_routed_tracks.csv; 7.1's file is left as is.
2. Every Behaviors/<Name>/ whose config.json has a non-empty builds_on and a rules.json with a
   trigger (BehaviorSwitch to start): trigger episodes from 7.1 (status evaluated, confidence >=
   trigger.min_confidence) are grouped into stops (rules.json "stop"): back-to-back episodes of a
   track are one stop when the next starts within merge_postures_within_m of where the previous one
   was and there's no walking between them (walking = speed >= speed_min for more than min_s). The
   stop records its posture sequence (e.g. sitting>standing); episodes inside it are not separate
   triggers. The rule's conditions are scored on the stop's segments ("segment" scale: a stretch
   of one track bounded by stops or track ends):
     approach = the track's frames before the stop, back to the track start or the end of the
                previous stop, ending where the person last walked: settling-in time belongs to
                the stop (no walking at all = no approach)
     after    = the frames after the whole stop, to the next stop or the track end
   Registry functions (speed_median, route_similarity, enters_site) run on the segment's frames.
   An approach shorter than segments.min_measure_s can't be measured (status too_short_to_measure).
   enters_site on an approach counts as unknown (0.5) instead of false when the track's start is
   explained by a tracking break, or when the approach follows traveler routes (route_similarity
   > 0.7). A start is explained by a tracking break when (4.0's files):
     possible_link   the track is a to_track in <clip>_possible_links.csv (a long hide behind an
                     obstruction, 30 s - 10 min, that 4.0 didn't join)
     obstruction     its first box is behind an obstruction (tracking_utils.box_context, 4.0's test)
     unjoined_break  another track ended within BREAK_GAP_S before it, within walking reach
                     (BREAK_SPEED_MS x gap + BREAK_SLACK_M, 4.0's open-ground reach)
   (<clip>_joins.csv only holds joins inside a final track, so it can't explain where one starts.)
   Outcome after the whole stop (rules.json "outcome"): paused / ended / unclear.

READS   Behaviors/*/rules.json + config.json, Data/Sites/<SITE>/rule_results/ (7.1 results),
        <CAMERA>/route_map/ (7.2), <CAMERA>/features/ (5.0), <CAMERA>/detections/<clip>_tracks.csv,
        _possible_links.csv (4.0), obstructions_px.json (3.2), study_area_px.json / _ground.geojson (3.1)
WRITES  Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_traveling_through_v<version>_routed_tracks.csv
        Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_<behavior>_v<version>_switches.csv  (one row per stop)
        and a 7.3 section at the end of <site>_<date>_<camera>_rules_report.txt. Earlier outputs go to rule_results/archive/.
"""
import datetime
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
sys.path.insert(0, str(ROOT / "Detection" / "processing"))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402
import feature_registry as fr  # noqa: E402
import route_map as rmap  # noqa: E402
import rule_engine as re_  # noqa: E402
import tracking_utils as tu  # noqa: E402
import day_assembly as da  # noqa: E402

_spec = importlib.util.spec_from_file_location("apply_rules_71", HERE / "7.1_apply_rules.py")
a71 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a71)  # reuse 7.1's track scoring, archiving and report helpers

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"  # one camera position id, or a list
DATES = "all"  # "all" = every date with 7.1 results for this camera position; or a list like ["2026-12-02"]
BREAK_GAP_S = 5.0  # unjoined break: another track ended at most this long before the start ...
BREAK_SPEED_MS, BREAK_SLACK_M = 1.5, 1.0  # ... and within this walking reach (4.0's STITCH_MAX_SPEED_MS, STITCH_SLACK_M)
ROUTE_NEUTRAL = 0.7  # an approach following traveler routes above this makes a mid-site start neutral
FOOTAGE_END_TOL_S = 2.0  # a track ending this close to the clip's last processed frame ends with the footage
N_EXAMPLES = 5
# ===========================================================================

TODAY = datetime.date.today().isoformat()
BEHAVIORS_DIR = ROOT / "Behaviors"
MARK = "== 7.3 layered behaviors"


def behavior_rules():
    """{behavior name: (folder, rules, config)} for every behavior with a rules.json."""
    out = {}
    for d in sorted(BEHAVIORS_DIR.iterdir()):
        if (d / "rules.json").exists():
            r = json.load(open(d / "rules.json"))
            c = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
            out[r["behavior"]] = (d.name, r, c)
    return out


def result_file(out_dir, clip_id, behavior, version, kind):
    p = out_dir / f"{clip_id}_{behavior}_v{version}_{kind}.csv"
    if not p.exists():
        raise SystemExit(f"No 7.1 result {p.name}: run 7.1 on {clip_id} first")
    return pd.read_csv(p)


def explained_starts(cfg, clip_id, frame_size):
    """{track_id: reason} for tracks whose start is explained by a tracking break."""
    det = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv",
                      usecols=["t_s", "track_id", "x1", "y1", "x2", "y2", "ground_x", "ground_y"])
    det = det[det.track_id >= 0].sort_values("t_s")
    first, last = det.groupby("track_id").head(1).set_index("track_id"), det.groupby("track_id").tail(1).set_index("track_id")
    out = {}
    pl = cfg["detections_dir"] / f"{clip_id}_possible_links.csv"
    if pl.exists():
        for tid in pd.read_csv(pl)["to_track"]:
            out.setdefault(int(tid), "possible_link")
    obst = tu.load_obstructions(cfg["calib_dir"])
    if len(obst) and frame_size:
        mask = tu.obstruction_mask(obst, frame_size)
        names = [o["name"] for o in obst]
        bases = [float(o["polygon"][:, 1].max()) for o in obst]
        for tid, r in first.iterrows():
            if tu.box_context((r.x1, r.y1, r.x2, r.y2), frame_size, mask, names, bases)[0] == "obstruction":
                out.setdefault(int(tid), "obstruction")
    ends_t, ends_xy, ends_id = last["t_s"].to_numpy(), last[["ground_x", "ground_y"]].to_numpy(float), last.index.to_numpy()
    for tid, r in first.iterrows():
        gap = r.t_s - ends_t
        ok = (gap > 0) & (gap <= BREAK_GAP_S) & (ends_id != tid)
        if ok.any():
            d = np.hypot(*(ends_xy[ok] - [r.ground_x, r.ground_y]).T)
            if np.any(d <= BREAK_SPEED_MS * gap[ok] + BREAK_SLACK_M):
                out.setdefault(int(tid), "unjoined_break")
    return out, float(det["t_s"].max())


def longest_moving_s(f, fps):
    """Longest continuous run of moving frames (s)."""
    if not len(f):
        return 0.0
    m = f["moving"].astype(bool).to_numpy()
    t = f["t_s"].to_numpy()
    best = 0.0
    for idx in fr._runs(m, t):
        best = max(best, fr._duration(t[idx], fps))
    return best


def routed_traveling_through(rules, frames, tracks, rm, ctx, out_dir, clip_id):
    name = "traveling_through"
    _, rule, _ = rules[name]
    tr = tracks.copy()
    by = dict(tuple(frames.groupby("track_id")))
    tr["route_similarity"] = [rm.similarity(by[t].sort_values("t_s")) if t in by and not bool(s) else math.nan
                              for t, s in zip(tr["track_id"], tr["too_short"])]
    exprs = a71.parse_expressions(rule)
    res = a71.track_rule(rule, frames, tr, exprs)
    res["value__route_similarity"] = tr.set_index("track_id").loc[res["track_id"], "route_similarity"].to_numpy()
    a71.save(da.annotate(res, frames), out_dir / f"{clip_id}_{name}_v{rule.get('version')}_routed_tracks.csv")
    before = result_file(out_dir, clip_id, name, rule.get("version"), "tracks")
    return before, res


def walking_runs(f, fps, speed_min, min_s):
    """(start, end) times of walking: speed >= speed_min for more than min_s (a time gap over the
    registry's MAX_GAP_S splits a run)."""
    m = (f["speed"] >= speed_min).to_numpy()
    t = f["t_s"].to_numpy()
    return [(t[idx[0]], t[idx[-1]]) for idx in fr._runs(m, t) if fr._duration(t[idx], fps) > min_s]


def build_stops(te, walks, within_m):
    """Group a track's trigger episodes (sorted by start) into stops: the next episode joins the stop
    when it starts within `within_m` of where the previous one was and there was no walking between
    them; moving to stand somewhere else ends the stop."""
    stops = []
    for _, e in te.iterrows():
        if stops:
            prev = stops[-1][-1]
            gap0, gap1 = prev.window_end_s, e.window_start_s
            walked = gap1 > gap0 and any(w1 > gap0 and w0 < gap1 for w0, w1 in walks)
            d = math.hypot(e.position_x - prev.position_x, e.position_y - prev.position_y)
            if not walked and (math.isnan(d) or d <= within_m):
                stops[-1].append(e)
                continue
        stops.append([e])
    return stops


def switches(rule, rules, frames, tracks, rm, ctx, out_dir, clip_id, explained, clip_end, fps):
    """One row per stop (back-to-back trigger episodes merged; rules.json "stop")."""
    trig, seg, st = rule["trigger"], rule.get("segments", {}), rule.get("stop", {})
    min_s = float(seg.get("min_measure_s", 0))
    within_m = float(st.get("merge_postures_within_m", 0))
    wb = st.get("walking_breaks_stop", {})
    walk_speed, walk_s = float(wb.get("speed_min", 0.5)), float(wb.get("min_s", 2))
    eps = []
    for b in trig["episodes_of"]:
        _, r, _ = rules[b]
        e = result_file(out_dir, clip_id, b, r.get("version"), "episodes")
        e = e[(e.status == "evaluated") & (e.confidence >= trig["min_confidence"])].copy()
        e["trigger_behavior"] = b
        eps.append(e)
    eps = pd.concat(eps, ignore_index=True)
    by = dict(tuple(frames.groupby("track_id")))
    rows = []
    for tid, te in eps.groupby("track_id"):
        f = by.get(tid)
        if f is None:
            continue
        f = f.sort_values("t_s")
        t = f["t_s"].to_numpy()
        t_first, t_last = t[0], t[-1]
        walks = walking_runs(f, fps, walk_speed, walk_s)
        stops = build_stops(te.sort_values(["window_start_s", "window_end_s"]), walks, within_m)
        for k, stop in enumerate(stops):
            s0 = min(e.window_start_s for e in stop)
            s1 = max(e.window_end_s for e in stop)
            seq = []
            for e in sorted(stop, key=lambda e: e.window_start_s):
                if not seq or seq[-1] != e.trigger_behavior:
                    seq.append(e.trigger_behavior)
            a0 = t_first if k == 0 else max(t_first, max(e.window_end_s for e in stops[k - 1]))
            b1 = t_last if k == len(stops) - 1 else min(t_last, min(e.window_start_s for e in stops[k + 1]))
            last_walk = max((min(w1, s0) for w0, w1 in walks if w0 < s0 and w1 > a0), default=None)
            a1 = a0 if last_walk is None else last_walk  # approach ends where the person last walked
            appr = f[(t >= a0) & (t <= a1)] if last_walk is not None else f.iloc[:0]
            after = f[(t >= s1) & (t <= b1)]
            a_dur = fr._duration(appr["t_s"].to_numpy(), fps) if len(appr) else 0.0
            row = {"track_id": tid, "stop_id": k + 1, "posture_sequence": ">".join(seq),
                   "trigger_episodes": ";".join(f"{e.trigger_behavior}:{int(e.episode_id)}" for e in stop),
                   "n_episodes": len(stop), "trigger_confidence": max(e.confidence for e in stop),
                   "stop_start_s": round(s0, 3), "stop_end_s": round(s1, 3),
                   "settle_s": round(s0 - a1, 2) if last_walk is not None else math.nan,
                   "approach_start_s": round(a0, 3), "approach_end_s": round(a1, 3), "approach_s": round(a_dur, 2),
                   "approach_from": ("no_walking" if last_walk is None else
                                     ("track_start" if abs(a0 - t_first) < 1e-6 else "previous_stop")),
                   "after_start_s": round(s1, 3), "after_end_s": round(b1, 3)}
            values, neutral = {}, ""
            if a_dur < min_s or len(appr) < 2:
                res = {"status": "too_short_to_measure", "confidence": math.nan, "req_score": math.nan,
                       "sup_score": math.nan, "missing_features": [], "partial": False, "excluded_by": None,
                       "scores": {}, "route": "primary"}
            else:
                # feat, not f: f holds this track's frames and is used again below
                for feat in dict.fromkeys(x for c in rule["conditions"] for x in re_.condition_features(c)):
                    values[feat] = fr.REGISTRY[feat]["fn"](appr, ctx)
                if "enters_site" in values and not re_.is_unknown(values["enters_site"]) and not bool(values["enters_site"]):
                    if abs(a0 - t_first) < 1e-6 and tid in explained:
                        neutral = explained[tid]
                    elif not re_.is_unknown(values.get("route_similarity")) and values["route_similarity"] > ROUTE_NEUTRAL:
                        neutral = "route_following"
                    if neutral:
                        values["enters_site"] = math.nan
                res = re_.evaluate(rule, values)
            moved = longest_moving_s(after, fps)
            at_edge = ctx["boundary"].exterior.distance(Point(f["position_x"].dropna().iloc[-1], f["position_y"].dropna().iloc[-1])) <= fr.EDGE_DIST_M \
                if f["position_x"].notna().any() else False
            if moved >= 2.0:
                outcome = "paused"
            elif t_last >= clip_end.get(tid, math.inf) - FOOTAGE_END_TOL_S or at_edge:
                outcome = "ended"
            else:
                outcome = "unclear"
            row.update({"status": res["status"], "confidence": res["confidence"],
                        "req_score": res["req_score"], "sup_score": res["sup_score"],
                        "missing_features": ";".join(res["missing_features"]), "partial": res["partial"],
                        "enters_site_neutral": neutral})
            for c in rule["conditions"]:
                row.update(a71.score_columns(c, res["scores"].get, lambda m: res.get("member_scores", {}).get(m["feature"])))
                for feat in re_.condition_features(c):
                    row[f"value__{feat}"] = values.get(feat)
            row.update({"switched_to": seq[0], "outcome": outcome,
                        "next_stop_follows": bool(k < len(stops) - 1 and b1 <= s1 + 1e-6),
                        "stop_duration": round(s1 - a1, 2) if last_walk is not None else round(s1 - s0, 2),
                        "approach_confidence": res["confidence"],
                        "rejoined_route": rm.similarity(after) if len(after) >= 2 else math.nan,
                        "moving_after_s": round(moved, 2),
                        "position_x": float(np.nanmedian([e.position_x for e in stop])),
                        "position_y": float(np.nanmedian([e.position_y for e in stop]))})
            rows.append(row)
    return pd.DataFrame(rows), len(eps)


def day_context(cfg, date, day, frames, frame_size):
    """Per person: why their start is explained (their first piece's tracking break, per clip from 4.0's
    files) and when their recording's footage ends (day seconds)."""
    clocks = da.clip_clock(cfg)
    exp_clip, rec_end = {}, {}
    for clip_id in sorted(day["clip_id"].unique()):
        e, last_t = explained_starts(cfg, clip_id, frame_size)
        exp_clip[clip_id] = e
        rec = clocks[clip_id][1]
        rec_end[rec] = max(rec_end.get(rec, -math.inf), clocks[clip_id][2] + last_t)
    pidx = frames.groupby("person_id")["track_id"].first().to_dict()
    explained, footage_end = {}, {}
    for pid, g in day.sort_values(["person_id", "clock_start"]).groupby("person_id"):
        if pid not in pidx:
            continue
        first, last = g.iloc[0], g.iloc[-1]
        reason = exp_clip.get(first.clip_id, {}).get(int(first.track_id))
        if reason:
            explained[pidx[pid]] = reason
        footage_end[pidx[pid]] = rec_end[clocks[last.clip_id][1]]
    return explained, footage_end


def run_day(cfg, date, rules, layered):
    out_dir = cfg["site_dir"] / "rule_results"
    rm = rmap.RouteMap.load(cfg)
    if rm is None:
        raise SystemExit(f"{cfg['camera']} has no route map ({rmap.map_path(cfg)}): run 7.2 first")
    day = da.load_day_table(cfg, date)
    frames, fps = da.assemble(cfg, date, day)
    boundary = shape(json.load(open(cfg["calib_dir"] / "study_area_ground.geojson"))["features"][0]["geometry"])
    tracks = da.person_tracks(frames, {"fps": fps, "boundary": boundary})  # route_similarity added in routed_traveling_through
    clip_id = da.day_tag(cfg, date)  # per-day file prefix
    sa_px = json.load(open(cfg["calib_dir"] / "study_area_px.json"))
    frame_size = tuple(sa_px.get("frame_size") or ()) or None
    ctx = {"fps": fps, "boundary": boundary, "route_map": rm}
    L = ["", f"{MARK}: {clip_id}  ({TODAY})",
         f"route map: {rmap.map_path(cfg).name} ({rm.d['date']}, {rm.d['n_traveler_tracks']} traveler tracks from {len(rm.d['clips'])} clips)"]

    before, routed = routed_traveling_through(rules, frames, tracks, rm, ctx, out_dir, clip_id)
    L.append("traveling_through, routed (route_similarity known) vs 7.1:")
    for lab, d in (("7.1   ", before), ("routed", routed)):
        ev = d[d.status.isin(["evaluated", "excluded"])]
        L.append(f"  {lab} pass {int((ev.confidence >= re_.PASS_CONFIDENCE).sum())} of {len(ev)}; " + a71.conf_hist(ev["confidence"]).strip())
    rs = routed["value__route_similarity"].dropna()
    L.append(f"  route_similarity over {len(rs)} tracks: median {rs.median():.2f}, p10 {rs.quantile(.1):.2f}, p90 {rs.quantile(.9):.2f}")

    explained, clip_end = day_context(cfg, date, day, frames, frame_size)
    for name in layered:
        folder, rule, _ = rules[name]
        if "trigger" not in rule:
            L.append(f"[skip] {name}: no trigger (only trigger-based layered rules are built so far)")
            continue
        sw, n_trig = switches(rule, rules, frames, tracks, rm, ctx, out_dir, clip_id, explained, clip_end, fps)
        if len(sw):
            sw = da.annotate(sw.assign(window_start_s=sw["stop_start_s"]), frames).drop(columns="window_start_s")
        a71.save(sw, out_dir / f"{clip_id}_{name}_v{rule.get('version')}_switches.csv")
        L.append(f"{name} v{rule.get('version')} ({rule.get('status')}): {n_trig} trigger episodes "
                 f"(standing / sitting at confidence >= {rule['trigger']['min_confidence']}) -> {len(sw)} stops")
        if not len(sw):
            continue
        L.append("  posture sequences: " + ", ".join(f"{k} {v}" for k, v in sw.posture_sequence.value_counts().items()))
        L.append("  status: " + ", ".join(f"{k} {v}" for k, v in sw.status.value_counts().items()))
        short = sw[sw.status == "too_short_to_measure"]
        L.append(f"  too short to measure (< {rule['segments'].get('min_measure_s')} s of approach): {len(short)}; by approach: "
                 + ", ".join(f"{k} {v}" for k, v in short.approach_from.value_counts().items()))
        ok = sw[sw.status == "evaluated"]
        L.append(f"  pass (confidence >= {re_.PASS_CONFIDENCE}): {int((ok.confidence >= re_.PASS_CONFIDENCE).sum())} of {len(ok)}; "
                 + a71.conf_hist(ok["confidence"]).strip())
        ct = pd.crosstab(sw.posture_sequence, sw.outcome)
        L.append("  posture_sequence x outcome (all stops):")
        for b, r in ct.iterrows():
            L.append(f"    {b:<28} " + "   ".join(f"{k} {v}" for k, v in r.items()))
        p = ok[ok.confidence >= re_.PASS_CONFIDENCE]
        if len(p):
            ctp = pd.crosstab(p.posture_sequence, p.outcome)
            L.append("  posture_sequence x outcome (passing switches):")
            for b, r in ctp.iterrows():
                L.append(f"    {b:<28} " + "   ".join(f"{k} {v}" for k, v in r.items()))
        nn = sw.enters_site_neutral.fillna("")
        L.append(f"  enters_site neutral: {int((nn != '').sum())} (" + ", ".join(f"{k} {v}" for k, v in nn[nn != ''].value_counts().items()) + ")")
        L.append(f"  after-segment empty because the next stop follows directly: {int(sw.next_stop_follows.sum())}; "
                 f"settling-in before the first posture: median {sw.settle_s.median():.1f} s")
        ex = ok.sort_values("confidence", ascending=False)
        if len(ex):
            pick = pd.concat([ex.head(2), ex.iloc[[len(ex) // 2]], ex.tail(2)]).drop_duplicates(["track_id", "stop_id"]).head(N_EXAMPLES)
            L.append("  examples (highest, middle, lowest confidence):")
            for _, r in pick.iterrows():
                L.append(f"    track {r.track_id} stop {r.stop_id} ({r.posture_sequence}) at {r.stop_start_s:.1f} s: conf {r.confidence:.2f} "
                         f"(req {r.req_score:.2f}, sup {r.sup_score:.2f}); outcome {r.outcome}, stop {r.stop_duration:.0f} s")
                vals = []
                for c in rule["conditions"]:
                    for m in re_.members(c):
                        feat = m["feature"]
                        v, s = r.get(f"value__{feat}"), r.get(f"score__{feat}")
                        vv = "?" if re_.is_unknown(v) else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
                        vals.append(f"{feat} {vv}" + ("" if re_.is_unknown(s) else f" ({s:.2f})"))
                    if "feature" not in c:
                        k = re_.condition_key(c)
                        s = r.get(f"score__{k}")
                        vals[-1] += f" -> {k} ({'?' if re_.is_unknown(s) else f'{s:.2f}'})"
                L.append(f"      approach {r.approach_s:.1f} s: " + ";  ".join(vals)
                         + (f"  [enters_site neutral: {r.enters_site_neutral}]" if r.enters_site_neutral else "")
                         + f";  rejoined_route {'?' if pd.isna(r.rejoined_route) else f'{r.rejoined_route:.2f}'}")

    rep = out_dir / f"{clip_id}_rules_report.txt"
    old = rep.read_text() if rep.exists() else ""
    if MARK in old:  # replace an earlier 7.3 section
        old = old[: old.index(MARK)].rstrip("\n") + "\n"
    rep.write_text(old + "\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved to {out_dir}")


def main():
    rules = behavior_rules()
    layered = [n for n, (_, r, c) in rules.items() if c.get("builds_on")]
    missing = [b for n in layered for b in rules[n][2]["builds_on"] if b not in rules]
    if missing:
        raise SystemExit(f"Layered behaviors build on behaviors without a rules.json: {missing}")
    for cam in [CAMERA] if isinstance(CAMERA, str) else CAMERA:
        cfg = load_config(SITE, cam)
        for date in (da.dates(cfg) if DATES == "all" else list(DATES)):
            if not (cfg["site_dir"] / "rule_results" / f"{da.day_tag(cfg, date)}_rules_report.txt").exists():
                raise SystemExit(f"No 7.1 results for {date} ({cam}): run 7.1 first")
            run_day(cfg, date, rules, layered)


if __name__ == "__main__":
    main()
