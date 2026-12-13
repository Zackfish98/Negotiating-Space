"""7.1 Apply single rules: score every behavior's rules.json against 5.0's feature tables.

HOW TO USE: set SITE, CAMERA and DATES in SETTINGS below, then press Run (play button).
No Terminal input. No footage is touched. Run again every time a rule changes.

For each behavior folder with a rules.json (Behaviors/<Name>/rules.json, read as written):
  - window_s null (Traveling Through): one result per track, from the tracks table. Tracks
    shorter than the rule's min_track_s get status too_short.
  - window_s set (Sitting, Standing): sliding windows of window_s over each track's frames
    (step half a window). A window "meets" the rule when its window-scale required conditions
    score >= 0.5. Consecutive meeting windows of a track merge into an episode; the
    episode-scale features (posture_duration, posture_hold_ratio, episode_displacement) and
    the window-scale ones are computed on the episode's frames, and every condition is scored.
Scoring (rule_engine.py): tolerance fades linearly outside a threshold; a required feature that
is unknown -> cannot_evaluate; unknown supporting counts 0.5 (partial = True); exclusions veto.
confusions / flags `when` texts that can't be read unambiguously are listed as unparsed, not
guessed: rephrase them through the Describing Behavior skill (6.0).

Scores per person per day: 7.0's day table joins the clips' tracks into people (across the
continuous chapters of a recording); track-scale features are recomputed on each person.
Skipped here, and listed in the report's "skipped" line: behaviors whose config.json has a non-empty
builds_on (layered, scored by 7.3) and behaviors whose config.json type is "multi_person_rule"
(Gathering: groups of people, not one person; 7.4_group_behaviors.py).

READS   Behaviors/<Name>/rules.json, 7.0's day table, <CAMERA>/features/<clip_id>_features_frames.csv
        (5.0; its per-clip _features_tracks.csv is not used: track features are recomputed per person), process_fps from <CAMERA>/detections/<clip_id>_tracks.csv (4.0),
        Detection/features/feature_registry.py
WRITES  Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_<behavior>_v<version>_tracks.csv     (track rules)
        Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_<behavior>_v<version>_windows.csv    (windowed rules)
        Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_<behavior>_v<version>_episodes.csv   (windowed rules)
        Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_rules_report.txt
        (one folder per site; one set of files per day and camera position). Earlier outputs go to rule_results/archive/.
        Windows not in an episode have confidence 0 (not met) or NaN (cannot evaluate / sparse);
        windows inside an episode carry the episode's confidence.
"""
import datetime
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402
import feature_registry as fr  # noqa: E402
import height_map as hmap  # noqa: E402
import rule_engine as re_  # noqa: E402
import day_assembly as da  # noqa: E402
from shapely.geometry import shape  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"  # one camera position id, or a list
DATES = "all"  # "all" = every recorded date of this camera position (7.0's day tables); or a list like ["2026-12-02"]
BEHAVIORS = "all"  # "all" = every Behaviors/<Name>/ with a rules.json; or a list of folder names
MIN_WINDOW_FILL = 0.5  # a window needs at least this share of its expected frames, else status sparse
N_EXAMPLES = 5  # example episodes printed per windowed behavior
# ===========================================================================

TODAY = datetime.date.today().isoformat()
BEHAVIORS_DIR = ROOT / "Behaviors"
TRACK_META = {"track_id", "n_frames", "duration_s", "too_short"}
SKIPPED = []  # (folder, why) of behaviors with a rules.json that 7.1 leaves to 7.3 / 7.4
NOT_SCORABLE = []  # (folder, why) of rules written in formats rule_engine can't score yet (also in SKIPPED)
FAILED = []  # (camera, date, folder, error) of behaviors that raised while being scored
ATTEMPTS = []  # one entry per behavior per day tried


def unsupported_formats(rule):
    """What in a rule 7.1 / rule_engine.py can't score yet; empty = fine.

    The engine reads a condition (and a fallback) as one feature {feature, op, value}, or an any_of /
    all_of group of them (groups can nest); an exclusion as one feature, or a `when` expression read
    against the feature registry. Listed here, and the rule skipped (never guessed at): an empty group,
    a member with no feature / op / value, a condition with no role, a `when` that doesn't parse, and a
    windowed rule with no posture condition (posture_condition: episode features test it frame by frame)."""
    why = []

    def check(c, where):
        kind = next((k for k in ("any_of", "all_of") if k in c), None)
        if kind:
            ms = c[kind]
            if not isinstance(ms, list) or not ms:
                why.append(f"{where} is an empty {kind} group")
                return
            for j, m in enumerate(ms, 1):
                check(m, f"{where} ({kind} member {j})")
        else:
            lack = [k for k in ("feature", "op", "value") if k not in c]
            if lack:
                why.append(f"{where} has no {'/'.join(lack)}")

    for i, c in enumerate(rule.get("conditions", []), 1):
        check(c, f"condition {i}")
        if "role" not in c:
            why.append(f"condition {i} has no role")
        if c.get("fallback"):
            check(c["fallback"], f"condition {i}'s fallback")
    for i, e in enumerate(rule.get("exclusions", []), 1):
        if "when" in e:
            try:
                re_.when_expr(e["when"], fr.REGISTRY, rule.get("behavior"))
            except re_.Unparsed as err:
                why.append(f"exclusion {i}'s `when` doesn't parse ({err})")
        else:
            lack = [k for k in ("feature", "op", "value") if k not in e]
            if lack:
                why.append(f"exclusion {i} has no {'/'.join(lack)}")
    try:
        no_posture = posture_condition(rule) is None
    except KeyError:  # a malformed member, listed above
        no_posture = False
    if rule.get("window_s") and no_posture:
        why.append("windowed, with no posture condition (a hip_angle_window condition, or a required condition whose "
                   f"features all have per-frame columns: {', '.join(fr.FRAME_COLUMN)})")
    return why


def posture_condition(rule):
    """The condition episode features test frame by frame (posture_hold_ratio, episode_displacement):
    the hip_angle_window condition if there is one, else the first required condition whose own
    features (not its fallback's) all have a per-frame column (fr.FRAME_COLUMN). None if neither."""
    conds = rule.get("conditions", [])
    hip = next((c for c in conds if c.get("feature") == "hip_angle_window"), None)
    if hip is not None:
        return hip
    return next((c for c in conds if c.get("role") == "required"
                 and all(f in fr.FRAME_COLUMN for f in re_.condition_features(c, fallback=False))), None)


def load_rules():
    out = []
    for d in sorted(BEHAVIORS_DIR.iterdir()):
        p = d / "rules.json"
        if not p.exists() or (BEHAVIORS != "all" and d.name not in BEHAVIORS):
            continue
        cfgp = d / "config.json"
        cfg = json.load(open(cfgp)) if cfgp.exists() else {}
        if cfg.get("builds_on"):
            SKIPPED.append((d.name, "layered: 7.3"))  # built on other behaviors' results
            continue
        if cfg.get("type") == "multi_person_rule":
            SKIPPED.append((d.name, "multi_person_rule: 7.4"))  # groups of people, not one person
            continue
        try:
            rule = json.load(open(p))
        except ValueError as e:
            NOT_SCORABLE.append((d.name, f"rules.json doesn't parse: {e}"))
            SKIPPED.append(NOT_SCORABLE[-1])
            continue
        why = unsupported_formats(rule)
        if why:
            NOT_SCORABLE.append((d.name, "; ".join(why)))
            SKIPPED.append((d.name, "not scorable yet: " + "; ".join(why)))
            continue
        out.append((d.name, rule))
    return out


def rule_features(rule):
    """Every feature a rule reads: conditions' own, exclusions', then fallbacks'."""
    names = [f for c in rule.get("conditions", []) for f in re_.condition_features(c, fallback=False)]
    for e in rule.get("exclusions", []):
        if "when" in e:
            try:
                names += sorted(re_.expression_features(re_.when_expr(e["when"], fr.REGISTRY, rule["behavior"])))
            except re_.Unparsed:
                pass  # listed by unsupported_formats
        else:
            names.append(e["feature"])
    names += [f for c in rule.get("conditions", []) if c.get("fallback") for f in re_.condition_features(c["fallback"])]
    return list(dict.fromkeys(names))


def score_columns(c, score, member_score):
    """score__ columns of one condition: its key, then (a group) each member's."""
    k = re_.condition_key(c)
    out = {f"score__{k}": score(k)}
    if "feature" not in c:
        for m in re_.members(c):
            out[f"score__{m['feature']}"] = member_score(m)
    return out


def parse_expressions(rule):
    """[(kind, name, text, Expr or None, why)] for confusions and flags."""
    out = []
    feats = list(fr.REGISTRY)
    for kind, key in (("confusion", "looks_like"), ("flag", "name")):
        for item in rule.get("confusions" if kind == "confusion" else "flags", []):
            try:
                out.append((kind, item[key], item["when"], re_.parse_when(item["when"], feats, rule["behavior"]), None))
            except re_.Unparsed as e:
                out.append((kind, item[key], item["when"], None, str(e)))
    return out


def run_expressions(exprs, env):
    conf, flags, unk = [], [], []
    for kind, name, _, ex, _ in exprs:
        if ex is None:
            continue
        v = ex.ev(env)
        if v is True:
            (conf if kind == "confusion" else flags).append(name)
        elif v is None:
            unk.append(name)
    return conf, flags, unk


def needed_by_expressions(exprs):
    s = set()
    for *_, ex, _ in exprs:
        if ex is not None:
            s |= re_.expression_features(ex)
    return s


def result_row(rule, behavior_name, track_id, t0, t1, episode_id, res, exprs, env, frames):
    conf, flags, unk = run_expressions(exprs, env)
    row = {
        "behavior": rule["behavior"], "rule_version": rule.get("version"), "track_id": track_id,
        "window_start_s": round(t0, 3), "window_end_s": round(t1, 3), "episode_id": episode_id,
        "status": res["status"], "route": res.get("route", "primary"), "confidence": res["confidence"], "req_score": res["req_score"],
        "sup_score": res["sup_score"], "missing_features": ";".join(res["missing_features"]),
        "partial": res["partial"], "excluded_by": res["excluded_by"] or "",
        "confusions_fired": ";".join(conf), "flags_fired": ";".join(flags),
        "unknown_expressions": ";".join(unk),
        "unparsed": ";".join(n for _, n, _, ex, _ in exprs if ex is None),
    }
    for c in rule["conditions"]:
        row.update(score_columns(c, res["scores"].get, lambda m: res.get("member_scores", {}).get(m["feature"])))
    for c in rule["conditions"]:
        for f in re_.condition_features(c):
            row[f"value__{f}"] = env["values"].get(f)
    for k in ("visible_leg_count", "displacement_source"):
        if k in env["values"]:
            row[k] = env["values"][k]
    row["position_x"] = float(np.nanmedian(frames["position_x"])) if len(frames) else math.nan
    row["position_y"] = float(np.nanmedian(frames["position_y"])) if len(frames) else math.nan
    return row


def track_rule(rule, frames, tracks, exprs):
    """One result per track (window_s null)."""
    stop = rule.get("stop_definition")
    if stop and (stop.get("speed_below") != fr.STOP_SPEED or stop.get("min_duration_s") != fr.STOP_MIN_S):
        print(f"[warning] {rule['behavior']}: stop_definition {stop} differs from the registry's "
              f"(speed < {fr.STOP_SPEED} m/s for {fr.STOP_MIN_S} s). Using the registry's (5.0 computed with it).")
    min_s = float(rule.get("min_track_s") or 0)
    by_track = dict(tuple(frames.groupby("track_id")))
    rows = []
    for _, tr in tracks.iterrows():
        f = by_track.get(tr["track_id"], frames.iloc[:0])
        values = {k: v for k, v in tr.items() if k not in TRACK_META}
        t0, t1 = (f["t_s"].min(), f["t_s"].max()) if len(f) else (math.nan, math.nan)
        if tr["duration_s"] < min_s:
            res = {"status": "too_short", "confidence": math.nan, "req_score": math.nan, "sup_score": math.nan,
                   "missing_features": [], "partial": False, "excluded_by": None, "scores": {}}
            rows.append(result_row(rule, None, tr["track_id"], t0, t1, None, res, [], {"values": values}, f))
            continue
        res = re_.evaluate(rule, values)
        env = {"values": values, "self": re_.passes(res), "windows": None}
        rows.append(result_row(rule, None, tr["track_id"], t0, t1, None, res, exprs, env, f))
    return pd.DataFrame(rows)


def windowed_rule(rule, frames, tracks, exprs, fps, height_map=None):
    """Windows and episodes (window_s set)."""
    W = float(rule["window_s"])
    step = W / 2
    conds = rule["conditions"]
    posture = posture_condition(rule)
    if posture is None:
        raise SystemExit(f"{rule['behavior']}: windowed rules need a posture condition (a hip_angle_window condition, "
                         f"or a required condition on {', '.join(fr.FRAME_COLUMN)}; episode features test it frame by "
                         "frame). Add one through the skill (6.0).")
    hip = posture if posture.get("feature") == "hip_angle_window" else None
    needed = set(rule_features(rule)) | needed_by_expressions(exprs)
    win_feats = [n for n in needed if fr.REGISTRY.get(n, {}).get("scale") == "window"]
    ep_feats = [n for n in needed if fr.REGISTRY.get(n, {}).get("scale") == "episode"]
    win_required = [c for c in conds if c["role"] == "required"
                    and all(fr.REGISTRY.get(f, {}).get("scale") == "window" for f in re_.condition_features(c, fallback=False))]
    min_dur = (rule.get("episodes") or {}).get("min_duration_s")
    ctx = {"fps": fps, "posture_condition": posture, "height_map": height_map}
    if hip is not None:  # the hip case: its {op, value} and the shoulder-ratio fallback, as before
        fb = hip.get("fallback")
        ctx.update({"hip_condition": {"op": hip["op"], "value": hip["value"]},
                    "fallback_condition": {"op": fb["op"], "value": fb["value"]} if fb else None})
    track_vals = {r["track_id"]: {k: v for k, v in r.items() if k not in TRACK_META} for _, r in tracks.iterrows()}
    expected = W * fps
    win_rows, ep_rows = [], []
    ep_counter = 0
    for tid, f in frames.groupby("track_id"):
        f = f.sort_values("t_s")
        t = f["t_s"].to_numpy()
        tv = track_vals.get(tid, {})
        wins = []  # (start, end, frames, values, status)
        for start in np.arange(t[0], t[-1] - W + 1e-9, step):
            w = f[(t >= start) & (t < start + W)]
            vals = {n: fr.REGISTRY[n]["fn"](w, ctx) for n in win_feats}
            if len(w) < MIN_WINDOW_FILL * expected:
                status = "sparse"
            else:
                sc = [re_.cond_score(c, vals) for c in win_required]
                status = "cannot_evaluate" if any(s is None for s, _, _ in sc) else ("met" if min((s for s, _, _ in sc), default=1.0) >= 0.5 else "not_met")
            sc = [re_.cond_score(c, vals) for c in win_required]
            route = ";".join(r for _, r, _ in sc if r != "primary") or "primary"
            wins.append([start, start + W, w, vals, status, None, route])
        # merge consecutive met windows into episodes
        i = 0
        while i < len(wins):
            if wins[i][4] != "met":
                i += 1
                continue
            j = i
            while j + 1 < len(wins) and wins[j + 1][4] == "met" and abs(wins[j + 1][0] - wins[j][0] - step) < 1e-6:
                j += 1
            ep_counter += 1
            t0, t1 = wins[i][0], wins[j][1]
            ef = f[(t >= t0) & (t < t1)]
            values = dict(tv)
            values.update({n: fr.REGISTRY[n]["fn"](ef, ctx) for n in win_feats})
            values.update({n: fr.REGISTRY[n]["fn"](ef, ctx) for n in ep_feats})
            if "episode_displacement" in ep_feats:
                values["displacement_source"] = fr.episode_displacement_source(ef, ctx)
            res = re_.evaluate(rule, values)
            if min_dur is not None and not re_.is_unknown(values.get("posture_duration")) and values["posture_duration"] < min_dur and res["status"] == "evaluated":
                res["status"] = "below_min_duration"
            env = {"values": values, "self": re_.passes(res),
                   "windows": [(a, b, v) for a, b, _, v, s, _, _ in wins[i:j + 1]]}
            ep_rows.append(result_row(rule, None, tid, t0, t1, ep_counter, res, exprs, env, ef))
            for k in range(i, j + 1):
                wins[k][5] = (ep_counter, res["confidence"])
            i = j + 1
        for start, end, w, vals, status, ep, route in wins:
            row = {"behavior": rule["behavior"], "rule_version": rule.get("version"), "track_id": tid,
                   "window_start_s": round(start, 3), "window_end_s": round(end, 3),
                   "episode_id": ep[0] if ep else None, "status": status, "route": route,
                   "confidence": ep[1] if ep else (0.0 if status == "not_met" else math.nan), "n_frames": len(w)}
            for c in conds:
                own = re_.condition_features(c, fallback=False)
                if all(f in vals for f in own):
                    row.update(score_columns(c, lambda k: re_.cond_score(c, vals)[0], lambda m: re_.group_score(m, vals)[0]))
                    for f in own:
                        row[f"value__{f}"] = vals[f]
                for f in re_.condition_features(c):
                    if f not in own and f in vals:
                        row[f"value__{f}"] = vals[f]
            if "visible_leg_count" in vals:
                row["visible_leg_count"] = vals["visible_leg_count"]
            if height_map is not None and "body_scale_shoulder_h" in w and len(w):
                # recorded only, for annotation (no rule reads it): the shoulder ratio the body-size
                # distance would give, against the height map at the point that distance implies
                h = np.nanmedian(w["body_scale_shoulder_h"]) if w["body_scale_shoulder_h"].notna().any() else math.nan
                ref = height_map.lookup(np.nanmedian(w["body_scale_x"]), np.nanmedian(w["body_scale_y"]))[0] if not math.isnan(h) else math.nan
                row["body_scale_ratio"] = h / ref if ref and not math.isnan(ref) else math.nan
            row["position_x"] = float(np.nanmedian(w["position_x"])) if len(w) else math.nan
            row["position_y"] = float(np.nanmedian(w["position_y"])) if len(w) else math.nan
            win_rows.append(row)
    return pd.DataFrame(win_rows), pd.DataFrame(ep_rows)


def archive(path):
    if path.exists():
        (path.parent / "archive").mkdir(exist_ok=True)
        shutil.move(str(path), str(path.parent / "archive" / f"{path.stem}_{TODAY}_{int(time.time())}{path.suffix}"))


def save(df, path):
    archive(path)
    df.to_csv(path, index=False)


def conf_hist(c):
    c = c.dropna()
    if not len(c):
        return "  (no confidences)"
    bins = [0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0001]
    labels = ["0-0.2", "0.2-0.35", "0.35-0.5", "0.5-0.65", "0.65-0.8", "0.8-1"]
    counts = pd.cut(c, bins, labels=labels, right=False).value_counts().reindex(labels)
    return "  confidence: " + "   ".join(f"{k} {v}" for k, v in counts.items())


def score_behavior(L, name, rule, frames, tracks, fps, height_map, clip_id, out_dir):
    """One behavior's results for the day: writes its rule_results files, appends its report lines to L."""
    if height_map is None and "shoulder_height_ratio_local" in rule_features(rule):
        raise RuntimeError(f"{rule['behavior']} uses shoulder_height_ratio_local, but there is no height map "
                           "for this camera: run 7.0 first (Naming_Behaviors/7.0_assemble_day_and_references.py)")
    exprs = parse_expressions(rule)
    missing = [n for n in (rule.get("needs_features") or rule_features(rule)) if n not in fr.REGISTRY]
    tag = f"{clip_id}_{rule['behavior']}_v{rule.get('version')}"
    L.append("")
    L.append(f"== {rule['behavior']} v{rule.get('version')} ({rule.get('status')}), "
             + (f"window {rule['window_s']:g} s" if rule.get("window_s") else "one result per track"))
    if missing:
        L.append(f"  [warning] features not in the registry: {', '.join(missing)}")
    if not rule.get("window_s"):
        res = track_rule(rule, frames, tracks, exprs)
        save(da.annotate(res, frames), out_dir / f"{tag}_tracks.csv")
        L.append(f"  tracks: " + ", ".join(f"{k} {v}" for k, v in res["status"].value_counts().items()))
        ev = res[res.status.isin(["evaluated", "excluded"])]
        L.append(conf_hist(ev["confidence"]))
        L.append(f"  pass (confidence >= {re_.PASS_CONFIDENCE}): {int((ev.confidence >= re_.PASS_CONFIDENCE).sum())} of {len(ev)}")
        focus = ev
    else:
        wins, eps = windowed_rule(rule, frames, tracks, exprs, fps, height_map)
        save(da.annotate(wins, frames), out_dir / f"{tag}_windows.csv")
        save(da.annotate(eps, frames), out_dir / f"{tag}_episodes.csv")
        L.append(f"  windows: {len(wins)}  (" + ", ".join(f"{k} {v}" for k, v in wins["status"].value_counts().items()) + ")")
        met = wins[wins.status == "met"]
        if len(met):
            L.append("  met windows by route: " + ", ".join(f"{k} {v}" for k, v in met["route"].value_counts().items()))
        if not len(eps):
            L.append("  episodes: 0")
            focus = eps
        else:
            L.append(f"  episodes: {len(eps)} in {eps.track_id.nunique()} tracks  ("
                     + ", ".join(f"{k} {v}" for k, v in eps["status"].value_counts().items()) + ")")
            L.append("  episodes by route: " + ", ".join(f"{k} {v}" for k, v in eps["route"].value_counts().items()))
            if "displacement_source" in eps:
                L.append("  displacement measured from: " + ", ".join(f"{k} {v}" for k, v in eps["displacement_source"].value_counts().items()))
            ok = eps[eps.status == "evaluated"]
            L.append(f"  counted (status evaluated, at least {rule['episodes'].get('min_duration_s')} s): {len(ok)}; "
                     f"pass (confidence >= {re_.PASS_CONFIDENCE}): {int((ok.confidence >= re_.PASS_CONFIDENCE).sum())}; "
                     f"total time passing {ok.loc[ok.confidence >= re_.PASS_CONFIDENCE, 'value__posture_duration'].sum():.0f} s")
            L.append(conf_hist(ok["confidence"]))
            if len(ok):
                L.append(f"  duration of counted episodes (s): median {ok['value__posture_duration'].median():.1f}, "
                         f"max {ok['value__posture_duration'].max():.1f}")
            focus = eps
    # expressions
    for kind, nm, text, ex, why in exprs:
        if ex is None:
            L.append(f"  UNPARSED {kind} {nm}: \"{text}\"  ({why})")
    if len(focus):
        for col, label in (("confusions_fired", "confusions"), ("flags_fired", "flags"), ("unknown_expressions", "unknown (touch unavailable features)")):
            cnt = focus[col].fillna("").str.split(";").explode()
            cnt = cnt[cnt != ""].value_counts()
            L.append(f"  {label}: " + (", ".join(f"{k} {v}" for k, v in cnt.items()) if len(cnt) else "none"))
    if rule.get("window_s") and len(focus):
        ex = focus[focus.status == "evaluated"].sort_values("confidence", ascending=False)
        if len(ex):
            pick = pd.concat([ex.head(2), ex.iloc[[len(ex) // 2]], ex.tail(2)]).drop_duplicates(["track_id", "episode_id"]).head(N_EXAMPLES)
            cols = [c for c in pick.columns if c.startswith("value__") or c.startswith("score__")]
            L.append(f"  examples (highest, middle, lowest confidence):")
            for _, r in pick.iterrows():
                L.append(f"    track {r.track_id} ep {r.episode_id}: {r.window_start_s:.1f}-{r.window_end_s:.1f} s "
                         f"conf {r.confidence:.2f} (req {r.req_score:.2f}, sup {r.sup_score:.2f})"
                         + (f"  flags {r.flags_fired}" if r.flags_fired else "")
                         + (f"  confusions {r.confusions_fired}" if r.confusions_fired else ""))
                parts = []
                for c in rule["conditions"]:
                    for m in re_.members(c):
                        f = m["feature"]
                        v, s = r.get(f"value__{f}"), r.get(f"score__{f}")
                        if re_.is_unknown(v):
                            parts.append(f"{f} ?")
                        else:
                            vv = f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
                            parts.append(f"{f} {vv} ({s:.2f})")
                    if "feature" not in c:
                        k = re_.condition_key(c)
                        s = r.get(f"score__{k}")
                        parts[-1] += f" -> {k} ({'?' if re_.is_unknown(s) else f'{s:.2f}'})"
                L.append("      " + ";  ".join(parts))


def run_day(cfg, date, rules):
    """Score every rule per person across the day: 5.0's frames of all the date's clips, joined into
    people by 7.0's day table; track-scale features recomputed on each person (day_assembly)."""
    day = da.load_day_table(cfg, date)
    frames, fps = da.assemble(cfg, date, day)
    boundary = shape(json.load(open(cfg["calib_dir"] / "study_area_ground.geojson"))["features"][0]["geometry"])
    tracks = da.person_tracks(frames, {"fps": fps, "boundary": boundary})
    clip_id = da.day_tag(cfg, date)  # every output file name starts with <site>_<date>_<camera>
    out_dir = cfg["site_dir"] / "rule_results"
    out_dir.mkdir(exist_ok=True)
    height_map = hmap.HeightMap.load(cfg)
    L = [f"7.1 apply rules: {clip_id}  ({TODAY})",
         f"{day['clip_id'].nunique()} clips, {len(day)} tracks -> {tracks.shape[0]} people (7.0's day table); "
         f"{len(frames)} frames inside the study area, processed at {fps:g} fps",
         ("height map: " + (f"{hmap.map_path(cfg).name} ({height_map.d['date']}, {len(height_map.d['clips'])} clips)"
                            if height_map else "none (run 7.0)")),
         "skipped: " + (", ".join(f"{n} ({why})" for n, why in SKIPPED) or "none")]
    for name, rule in rules:
        # each behavior on its own: one that raises is reported and skipped, the others are still scored
        ATTEMPTS.append(name)
        try:
            score_behavior(L, name, rule, frames, tracks, fps, height_map, clip_id, out_dir)
        except (Exception, SystemExit) as e:  # SystemExit too: some checks above stop with it
            err = f"{type(e).__name__}: {e}".replace("\n", " ")
            traceback.print_exc()
            # earlier results of this behavior for the day would otherwise be read by 7.2, 7.3 and 8.0
            # as tonight's: move them (and anything half-written now) to rule_results/archive/
            for kind in ("tracks", "windows", "episodes"):
                archive(out_dir / f"{clip_id}_{rule.get('behavior')}_v{rule.get('version')}_{kind}.csv")
            L += ["", f"== {rule.get('behavior', name)} v{rule.get('version')}: FAILED: {err}",
                  "  (traceback in the console; its earlier results for this day moved to rule_results/archive/)"]
            FAILED.append((cfg["camera"], date, name, err))
    rep = out_dir / f"{clip_id}_rules_report.txt"
    archive(rep)
    rep.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved to {out_dir}")


def main():
    for lst in (SKIPPED, NOT_SCORABLE, FAILED, ATTEMPTS):
        lst.clear()
    rules = load_rules()
    if not rules:
        raise SystemExit("No scorable Behaviors/<Name>/rules.json"
                         + (": not scorable yet: " + "; ".join(f"{n} ({w})" for n, w in NOT_SCORABLE) if NOT_SCORABLE else ""))
    for cam in [CAMERA] if isinstance(CAMERA, str) else CAMERA:
        cfg = load_config(SITE, cam)
        for date in (da.dates(cfg) if DATES == "all" else list(DATES)):
            run_day(cfg, date, rules)
    parts = []
    if FAILED:
        parts.append("behaviors FAILED, left out of tonight's tables: "
                     + "; ".join(f"{b} {d} ({e[:160]})" for _, d, b, e in FAILED))
    if NOT_SCORABLE:
        parts.append("not scorable yet, skipped: " + "; ".join(f"{n} ({w})" for n, w in NOT_SCORABLE))
    summary = " | ".join(parts) or None
    if summary:
        print("\n7.1: " + summary)
    if ATTEMPTS and len(FAILED) == len(ATTEMPTS):
        raise SystemExit(f"7.1: every behavior failed ({len(FAILED)}): " + "; ".join(f"{b} {d}: {e[:120]}" for _, d, b, e in FAILED))
    return summary


if __name__ == "__main__":
    main()
