"""8.0 Build report tables: every behavior instance of a site in a few flat tables, for the section-8
notebooks (8.1 behavioral map, 8.2 quality) and anyone making their own.

HOW TO USE: set SITE (and DATES / CAMERAS) in SETTINGS below, then press Run (play button).
No Terminal input. Run after 7.1 / 7.3 (again whenever their results are regenerated), then open
8.1_behavioral_map.ipynb or 8.2_quality.ipynb.

8.0 MAKES NO DECISIONS. It keeps every instance: all statuses, all confidences, counted and not
counted, image-only people, every flag and confusion as fired / unknown / not fired. Filtering,
thresholds and time intervals happen in the notebooks, through report_utils.py, so every notebook
counts the same way. A teammate needs only reports/tables/ (and the plan base, report_utils.plan_base).

READS   Data/Sites/<SITE>/rule_results/<site>_<date>_<camera>_<behavior>_v<version>_<kind>.csv (7.1 / 7.3;
            not archive/): kind episodes (Sitting, Standing, any episode rule), routed_tracks (Traveling
            Through; falls back to its tracks file, recorded in routed_source), switches (BehaviorSwitch).
            Any new behavior is picked up from the file names; two versions of one behavior are both kept
            (listed at the top of build_report.txt; report_utils.select(rule_versions="latest") keeps the highest).
            windows files are per-window detail, not instances: not read.
        rule_results/day/<site>_<date>_<camera>_day.csv (7.0: person spans, counted, image_only,
            position_quality_*) and _chapter_links.csv
        Data/footage_manifest.csv (coverage: date, start_time, duration_s, usable_start_s / usable_end_s,
            recording_id, chapter, tracked)
        Behaviors/*/rules.json (each behavior's flags and confusions), Naming_Behaviors/report_flag_kinds.csv
        <camera>/features/<clip_id>_features_frames.csv (5.0; positions for paths.csv.gz and movement.csv.gz)
WRITES  Data/Sites/<SITE>/reports/tables/ (committed: numbers only; teammates get them by syncing):
        instances.csv     one row per instance (episode / person / stop), all of them
        flags.csv         one row per instance x flag or confusion named in its behavior's rules.json
        presence.csv      one row per person span (7.0's day table)
        coverage.csv      one row per recorded clip span (manifest usable range)
        paths.csv.gz      Traveling Through instances' ground positions at 1 Hz
        movement.csv.gz   every person's ground positions at 1 Hz (people never placed on the ground: no rows)
        build_report.txt  rows in / out, counts by behavior x status, flags by state, anything skipped

Times are seconds since midnight of `date` (as 7.0 / 7.1 write window_start_s), plus clock strings.
Position (x, y) per instance, as the result files write position_x / position_y:
    episode (Sitting, Standing)   median of the person's 5.0 ground position over the episode's frames
    person (Traveling Through)    median of the person's 5.0 ground position over the whole track
                                  (for a traveller: roughly the middle of the path; paths.csv.gz has it all)
    stop (BehaviorSwitch)         median of the positions of the stop's sitting / standing episodes
Censoring: censored_start / censored_end = the instance starts (ends) within CENSOR_TOL_S of the edge of
recorded coverage: the usable start or end of its recording, or a gap in coverage (a usable cut, a
clip not processed). A chapter boundary 7.0 joined across is continuous coverage, not censoring. The
distances (edge_before_s, edge_after_s) are kept so a notebook can choose its own tolerance.
"""
import csv
import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from project_config import load_config  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
DATES = None  # None = every date with results; or a list like ["2026-12-02"]
CAMERAS = None  # None = every camera position with results; or a list like ["cam01c"]
CENSOR_TOL_S = 1.0  # censored_* columns only (a convenience): within this of a coverage edge; the
#                     distances are kept in edge_before_s / edge_after_s for any other choice
PATH_STEP_S = 1.0  # paths.csv.gz and movement.csv.gz resampling (1 Hz)
MOVEMENT_WARN_MB = 50  # say so in build_report.txt when one camera-day of movement.csv.gz is over this (GitHub warns at 50 MB)
# ===========================================================================

TODAY = datetime.date.today().isoformat()
MANIFEST = ROOT / "Data" / "footage_manifest.csv"
BEHAVIORS_DIR = ROOT / "Behaviors"
KINDS_FILE = HERE / "report_flag_kinds.csv"
NAME_RE = re.compile(r"^(?P<site>[a-z0-9]+)_(?P<date>\d{8})_(?P<camera>[a-z0-9]+)_(?P<behavior>[a-z_]+?)"
                     r"_v(?P<version>\d+(?:\.\d+)*)_(?P<kind>episodes|windows|routed_tracks|tracks|switches)\.csv$")
INSTANCE_FILES = {"episodes": "episode", "switches": "stop", "routed_tracks": "person", "tracks": "person"}
EXPRESSIONS_NOT_RUN = {"too_short"}  # 7.1 runs no flag / confusion expressions for these: state unknown
MOVEMENT_COLS = ["date", "camera", "person_id", "clip_id", "track_id", "t_s", "clock", "x", "y", "position_source",
                 "counted", "image_only", "in_study_area"]
_FRAMES = {}  # features_frames path -> its columns 8.0 reads (read once, for paths and movement)
INSTANCE_COLS = [
    "instance_id", "site", "date", "camera", "recording_id", "clip_id", "behavior", "rule_version", "instance_type",
    "person_id", "track_id", "counted", "image_only", "start_s", "end_s", "start_clock", "end_clock", "duration_s",
    "x", "y", "confidence", "status", "route", "partial", "missing_features", "excluded_by",
    "censored_start", "censored_end", "edge_before_s", "edge_after_s",
    "posture_sequence", "switched_to", "outcome", "stop_duration", "approach_s",
    "routed_source", "value__route_similarity", "value__speed_median", "source_file",
]


def clock(sec):
    if sec is None or not np.isfinite(sec):
        return None
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:05.2f}"


# ------------------------------------------------------------------ coverage
def manifest_clips(site, log):
    """Per clip of the site: date, camera, recording, chapter, clock start of the clip (s since midnight;
    recording start + the earlier chapters' durations, as 7.0's day_assembly.clip_clock), usable range."""
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["site_id"] == site]
    out, by_rec = [], {}
    for r in rows:
        by_rec.setdefault((r["camera_position_id"], r["recording_id"] or r["clip_id"]), []).append(r)
    for (cam, rec), rs in by_rec.items():
        rs.sort(key=lambda r: r["chapter"] or r["clip_id"])
        if not rs[0]["start_time"]:
            log.append(f"coverage: {cam} recording {rec}: no start_time in the manifest, skipped ({len(rs)} clips)")
            continue
        h, m, s = (int(x) for x in rs[0]["start_time"].split(":"))
        t = h * 3600 + m * 60 + s
        for r in rs:
            d = float(r["duration_s"] or 0)
            u0 = float(r["usable_start_s"] or 0)
            u1 = float(r["usable_end_s"]) if (r["usable_end_s"] or "").strip() else d
            out.append({"date": r["date"], "camera": cam, "recording_id": rec, "clip_id": r["clip_id"],
                        "chapter": r["chapter"], "clip_start_s": t, "start_s": t + u0, "end_s": t + u1,
                        "start_clock": clock(t + u0), "end_clock": clock(t + u1),
                        "duration_s": round(u1 - u0, 3), "processed": r["tracked"] == "yes"})
            t += d
    return pd.DataFrame(out)


def coverage_segments(cov):
    """Continuous processed coverage per (date, camera): processed clips merged where one ends where the
    next starts (chapters of one recording, 7.0 joins across them)."""
    seg = {}
    for (date, cam), g in cov[cov.processed].sort_values("start_s").groupby(["date", "camera"]):
        s = []
        for a, b in zip(g.start_s, g.end_s):
            if s and a - s[-1][1] <= 0.5:
                s[-1][1] = max(s[-1][1], b)
            else:
                s.append([a, b])
        seg[(date, cam)] = s
    return seg


def censoring(inst, seg):
    before, after = [], []
    for date, cam, a, b in zip(inst.date, inst.camera, inst.start_s, inst.end_s):
        best = None
        for s0, s1 in seg.get((date, cam), []):
            if np.isfinite(a) and s0 - 1 <= a <= s1 + 1:
                best = (s0, s1)
                break
        if best is None:
            before.append(np.nan), after.append(np.nan)
        else:
            before.append(round(a - best[0], 3)), after.append(round(best[1] - b, 3) if np.isfinite(b) else np.nan)
    inst["edge_before_s"], inst["edge_after_s"] = before, after
    inst["censored_start"] = ~(inst.edge_before_s > CENSOR_TOL_S)  # NaN (outside coverage) counts as censored
    inst["censored_end"] = ~(inst.edge_after_s > CENSOR_TOL_S)


# ------------------------------------------------------------------ rules: flags and confusions
def rule_expressions():
    """{behavior: [(name, type)]}: flags by name, confusions by looks_like (the name 7.1 writes into
    confusions_fired), and {folder: behavior}."""
    out, folders = {}, {}
    for p in sorted(BEHAVIORS_DIR.glob("*/rules.json")):
        r = json.load(open(p))
        b = r.get("behavior")
        folders[p.parent.name] = b
        out[b] = ([(f["name"], "flag") for f in r.get("flags", []) if f.get("name")]
                  + [(c["looks_like"], "confusion") for c in r.get("confusions", []) if c.get("looks_like")])
    return out, folders


def flag_kinds():
    if not KINDS_FILE.exists():
        return {}
    k = pd.read_csv(KINDS_FILE)
    return {(r.behavior, r["name"]): r.kind for _, r in k.iterrows()}


def split(v):
    return set() if not isinstance(v, str) or not v else set(v.split(";"))


# ------------------------------------------------------------------ main
def main():
    log = []
    cfg0 = load_config(SITE, next(iter(CAMERAS)) if CAMERAS else "cam01c")
    site_dir = cfg0["site_dir"]
    rr = site_dir / "rule_results"
    out_dir = site_dir / "reports" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    exprs, _ = rule_expressions()
    kinds = flag_kinds()

    # result files
    files, skipped = [], []
    for p in sorted(rr.glob("*.csv")):
        m = NAME_RE.match(p.name)
        if not m or m["site"] != SITE:
            skipped.append((p.name, "name not <site>_<date>_<camera>_<behavior>_v<version>_<kind>.csv"))
            continue
        date = f"{m['date'][:4]}-{m['date'][4:6]}-{m['date'][6:]}"
        if (DATES and date not in DATES) or (CAMERAS and m["camera"] not in CAMERAS):
            continue
        if m["kind"] == "windows":
            skipped.append((p.name, "per-window detail, not instances"))
            continue
        files.append({**m.groupdict(), "date": date, "path": p})
    F = pd.DataFrame(files)
    # Traveling-Through-like behaviors: routed_tracks wins over tracks for the same behavior / version
    keep = []
    for (d, c, b, v), g in F.groupby(["date", "camera", "behavior", "version"]):
        ks = set(g.kind)
        for r in g.itertuples():
            if r.kind == "tracks" and "routed_tracks" in ks:
                skipped.append((r.path.name, "routed_tracks of the same behavior / version used instead"))
                continue
            keep.append(r)

    # day tables, manifest
    day, links = [], []
    for (d, c) in {(r.date, r.camera) for r in keep}:
        tag = f"{SITE}_{d.replace('-', '')}_{c}"
        p = rr / "day" / f"{tag}_day.csv"
        if p.exists():
            day.append(pd.read_csv(p).assign(date=d, camera=c))
        else:
            log.append(f"no day table {p.name}: counted / image_only empty for {d} {c}")
        lp = rr / "day" / f"{tag}_chapter_links.csv"
        if lp.exists():
            links.append(pd.read_csv(lp).assign(date=d, camera=c))
    day = pd.concat(day, ignore_index=True) if day else pd.DataFrame()
    for col in ("counted", "image_only", "position_quality_trusted", "position_quality_held", "position_quality_estimated"):
        if len(day) and col not in day:
            log.append(f"day table has no {col} (made before 7.0 wrote it): left empty")
            day[col] = np.nan
    person = day.drop_duplicates(["date", "camera", "person_id"]).set_index(["date", "camera", "person_id"]) if len(day) else None
    cov = manifest_clips(SITE, log)
    if DATES:
        cov = cov[cov.date.isin(DATES)]
    if CAMERAS:
        cov = cov[cov.camera.isin(CAMERAS)]
    rec_of = dict(zip(cov.clip_id, cov.recording_id))
    clip_start = dict(zip(cov.clip_id, cov.clip_start_s))

    # instances
    parts, n_in = [], []
    for r in keep:
        try:
            d = pd.read_csv(r.path)
        except pd.errors.EmptyDataError:  # 7.1 found no episodes at all (e.g. every window cannot_evaluate)
            skipped.append((r.path.name, "empty: no instances"))
            continue
        n_in.append((r.path.name, len(d)))
        itype = INSTANCE_FILES[r.kind]
        beh = d["behavior"].iloc[0] if "behavior" in d and len(d) else r.behavior
        x = pd.DataFrame({"site": SITE, "date": r.date, "camera": r.camera, "behavior": beh,
                          "rule_version": d["rule_version"] if "rule_version" in d else r.version,
                          "instance_type": itype, "person_id": d.get("person_id"), "track_id": d.get("track_id"),
                          "clip_id": d.get("clip_id"), "source_file": r.path.name})
        if itype == "stop":
            x["start_s"], x["end_s"] = d["stop_start_s"], d["stop_end_s"]
        else:
            x["start_s"], x["end_s"] = d["window_start_s"], d["window_end_s"]
        for c in ("confidence", "status", "route", "partial", "missing_features", "excluded_by",
                  "posture_sequence", "switched_to", "outcome", "stop_duration", "approach_s",
                  "value__route_similarity", "value__speed_median"):
            x[c] = d[c] if c in d else np.nan
        x["x"], x["y"] = d.get("position_x"), d.get("position_y")
        x["routed_source"] = r.kind if itype == "person" else np.nan
        for c in ("flags_fired", "confusions_fired", "unknown_expressions", "unparsed"):
            x["_" + c] = d[c] if c in d else np.nan
        if "counted" in d:
            x["counted"] = d["counted"]
        known = {"behavior", "rule_version", "track_id", "person_id", "counted", "window_start_s", "window_end_s",
                 "episode_id", "stop_start_s", "stop_end_s", "clip_id", "clip_t_s", "clock_start", "position_x", "position_y",
                 "flags_fired", "confusions_fired", "unknown_expressions", "unparsed"} | set(x.columns)
        extra = [c for c in d.columns if c not in known and not c.startswith(("score__", "value__"))]
        if extra:
            log.append(f"{r.path.name}: columns not carried into instances.csv: {', '.join(extra)}")
        parts.append(x)
    inst = pd.concat(parts, ignore_index=True)
    inst["recording_id"] = inst.clip_id.map(rec_of)
    if person is not None:
        key = list(zip(inst.date, inst.camera, inst.person_id))
        for c in ("counted", "image_only"):
            v = [person[c].get(k, np.nan) if k in person.index else np.nan for k in key]
            if c not in inst or inst[c].isna().all():
                inst[c] = v
            else:
                inst[c] = inst[c].where(inst[c].notna(), pd.Series(v, index=inst.index))
    inst["duration_s"] = (inst.end_s - inst.start_s).round(3)
    inst["start_clock"] = inst.start_s.map(clock)
    inst["end_clock"] = inst.end_s.map(clock)
    censoring(inst, coverage_segments(cov))
    inst = inst.sort_values(["date", "camera", "behavior", "rule_version", "start_s"], kind="stable").reset_index(drop=True)
    inst["instance_id"] = [f"{d.replace('-', '')}_{c}_{b}_v{v}_{i:05d}" for i, (d, c, b, v) in
                           enumerate(zip(inst.date, inst.camera, inst.behavior, inst.rule_version))]

    # flags (long)
    fl = []
    unknown_names = {}
    for row in inst.itertuples():
        names = exprs.get(row.behavior, [])
        fired_f = split(inst.at[row.Index, "_flags_fired"])
        fired_c = split(inst.at[row.Index, "_confusions_fired"])
        unk = split(inst.at[row.Index, "_unknown_expressions"]) | split(inst.at[row.Index, "_unparsed"])
        not_run = row.status in EXPRESSIONS_NOT_RUN
        for name, typ in names:
            fired = name in (fired_f if typ == "flag" else fired_c)
            state = "fired" if fired else ("unknown" if (not_run or name in unk) else "not_fired")
            fl.append((row.instance_id, row.behavior, name, typ, state, kinds.get((row.behavior, name), "unsorted")))
        for n in (fired_f | fired_c) - {nm for nm, _ in names}:
            unknown_names[(row.behavior, n)] = unknown_names.get((row.behavior, n), 0) + 1
    flags = pd.DataFrame(fl, columns=["instance_id", "behavior", "name", "type", "state", "kind"])
    for (b, n), k in unknown_names.items():
        log.append(f"{b}: '{n}' fired {k} times but is not a flag / confusion in rules.json (not in flags.csv)")

    # presence, paths
    pres = pd.DataFrame()
    if len(day):
        day = day[day.clip_id.isin(clip_start)]
        off = day.clip_id.map(clip_start)
        pres = pd.DataFrame({"person_id": day.person_id, "date": day.date, "camera": day.camera, "clip_id": day.clip_id,
                             "track_id": day.track_id, "start_s": (off + day.t_start_s).round(3), "end_s": (off + day.t_end_s).round(3),
                             "counted": day.counted, "image_only": day.image_only,
                             "position_quality_trusted": day.position_quality_trusted,
                             "position_quality_held": day.position_quality_held,
                             "position_quality_estimated": day.position_quality_estimated})
    paths = build_paths(inst, day, clip_start, log)
    move, move_stats = build_movement(day, clip_start, log)

    inst_out = inst[INSTANCE_COLS]
    inst_out.to_csv(out_dir / "instances.csv", index=False)
    flags.to_csv(out_dir / "flags.csv", index=False)
    pres.to_csv(out_dir / "presence.csv", index=False)
    cov.drop(columns=["clip_start_s"]).to_csv(out_dir / "coverage.csv", index=False)
    paths.to_csv(out_dir / "paths.csv.gz", index=False, compression="gzip")
    move.to_csv(out_dir / "movement.csv.gz", index=False, compression="gzip")

    # report
    L = [f"8.0 build report tables: {SITE}  ({TODAY})", ""]
    # a raised rule version leaves the old version's files in rule_results/ (7.1 / 7.3 archive by file
    # name): both are kept here, and counted twice unless report_utils.select(rule_versions=...) picks one
    vers = inst.groupby("behavior").rule_version.apply(
        lambda v: sorted(set(map(str, v.dropna())), key=lambda x: [int(float(p)) for p in x.split(".")]))
    multi = vers[vers.map(len) > 1]
    if len(multi):
        L += ["MORE THAN ONE RULE VERSION (both kept; select(rule_versions=\"latest\") counts only the highest):"]
        L += [f"  {b}: versions {', '.join(v)}  ("
              + ", ".join(f"v{x} {int((inst.behavior.eq(b) & inst.rule_version.astype(str).eq(x)).sum())}" for x in v) + " instances)"
              for b, v in multi.items()]
    else:
        L += ["One rule version per behavior."]
    L += ["",
         f"Dates: {', '.join(sorted(inst.date.unique()))}; cameras: {', '.join(sorted(inst.camera.unique()))}", "",
         "Read (rows):"] + [f"  {n}: {k}" for n, k in n_in]
    if len(day):
        L.append(f"  day tables: {len(day)} person spans, {day.person_id.nunique()} people")
    L.append(f"  manifest: {len(cov)} clips ({int(cov.processed.sum())} processed)")
    L += ["", "Wrote (rows):", f"  instances.csv: {len(inst_out)}", f"  flags.csv: {len(flags)}",
          f"  presence.csv: {len(pres)}", f"  coverage.csv: {len(cov)}",
          f"  paths.csv.gz: {len(paths)} ({paths.instance_id.nunique() if len(paths) else 0} instances)",
          f"  movement.csv.gz: {len(move)} ({move.person_id.nunique() if len(move) else 0} people; "
          f"{(out_dir / 'movement.csv.gz').stat().st_size / 1e6:.1f} MB)", "",
          f"Movement per camera-day (one row per person per {PATH_STEP_S:g} s; people never placed on the ground have no rows):"]
    for r in move_stats:
        L.append(f"  {r['date']} {r['camera']}: {r['rows']} rows, {r['people_with_rows']} of {r['people']} people; no rows: "
                 f"{r['image_only_no_rows']} never placed on the ground (image_only), "
                 f"{r['counted'] - r['counted_with_rows']} counted but with no 5.0 position (5.0 keeps only frames inside "
                 f"the study area), {r['other_no_rows']} other; counted people with rows {r['counted_with_rows']} of "
                 f"{r['counted']}; {r['mb']:.1f} MB compressed"
                 + (f"  OVER {MOVEMENT_WARN_MB} MB (not shrunk)" if r["mb"] > MOVEMENT_WARN_MB else ""))
    L += ["",
          "Instances by behavior x status (counted / not counted / unknown):"]
    for (b, st), g in inst.groupby(["behavior", "status"], dropna=False):
        c = g.counted
        L.append(f"  {b:<18} {str(st):<22} {len(g):>6}  ({int((c == True).sum())} / {int((c == False).sum())} / {int(c.isna().sum())})")  # noqa: E712
    L += ["", f"Censored (within {CENSOR_TOL_S:g} s of a coverage edge): start {int(inst.censored_start.sum())}, "
          f"end {int(inst.censored_end.sum())}, outside coverage {int(inst.edge_before_s.isna().sum())}", "",
          "Flags and confusions by state (kind):"]
    if len(flags):
        t = flags.groupby(["behavior", "name", "type", "kind", "state"]).size().unstack("state", fill_value=0)
        for idx, r in t.iterrows():
            L.append(f"  {idx[0]:<18} {idx[1]:<16} {idx[2]:<9} {idx[3]:<9} " + "  ".join(f"{s} {r.get(s, 0)}" for s in ("fired", "unknown", "not_fired")))
    L += ["", f"Flag state 'unknown' also where 7.1 ran no expressions (status {', '.join(sorted(EXPRESSIONS_NOT_RUN))})."]
    uns = flags[flags.kind == "unsorted"][["behavior", "name"]].drop_duplicates()
    if len(uns):
        L.append("No kind in report_flag_kinds.csv (kept as unsorted): " + ", ".join(f"{b}/{n}" for b, n in uns.itertuples(index=False)))
    L += ["", "Skipped:"] + [f"  {n}: {why}" for n, why in skipped] + ["", "Notes:"] + [f"  {x}" for x in log]
    (out_dir / "build_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def build_paths(inst, day, clip_start, log):
    """Traveling Through instances: the person's 5.0 ground positions at 1 Hz (median per second; the
    most common position_source)."""
    tt = inst[inst.instance_type == "person"]
    if not len(tt) or not len(day):
        return pd.DataFrame(columns=["instance_id", "person_id", "t_s", "x", "y", "position_source"])
    out = []
    for (d, c), g in tt.groupby(["date", "camera"]):
        cfg = load_config(SITE, c)
        dd = day[(day.date == d) & (day.camera == c)]
        pid = {(cl, int(t)): p for cl, t, p in zip(dd.clip_id, dd.track_id, dd.person_id)}
        frames = []
        for clip in sorted(dd.clip_id.unique()):
            p = cfg["features_dir"] / f"{clip}_features_frames.csv"
            if not p.exists():
                log.append(f"paths: no 5.0 features for {clip}")
                continue
            f = read_frames(p)[["track_id", "t_s", "position_x", "position_y", "position_source"]].copy()
            f["person_id"] = [pid.get((clip, int(t))) for t in f.track_id]
            f = f[f.person_id.notna()]
            f["t_s"] = clip_start[clip] + f.t_s
            frames.append(f)
        if not frames:
            continue
        fr = pd.concat(frames, ignore_index=True)
        fr = fr[fr.person_id.isin(set(g.person_id))]
        fr["sec"] = (fr.t_s // PATH_STEP_S) * PATH_STEP_S
        agg = fr.groupby(["person_id", "sec"]).agg(x=("position_x", "median"), y=("position_y", "median"),
                                                   position_source=("position_source", lambda s: s.mode().iloc[0] if s.notna().any() else None)).reset_index()
        agg = agg.rename(columns={"sec": "t_s"})
        for r in g.itertuples():
            a = agg[(agg.person_id == r.person_id) & (agg.t_s >= np.floor(r.start_s)) & (agg.t_s <= r.end_s)]
            if len(a):
                out.append(a.assign(instance_id=r.instance_id))
    p = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return p[["instance_id", "person_id", "t_s", "x", "y", "position_source"]] if len(p) else p


def read_frames(p):
    """The columns of a 5.0 frames file that paths and movement use (read once per run)."""
    if p not in _FRAMES:
        cols = ["track_id", "t_s", "position_x", "position_y", "position_source", "in_study_area"]
        _FRAMES[p] = pd.read_csv(p, usecols=lambda c: c in cols)
    return _FRAMES[p]


def build_movement(day, clip_start, log):
    """Every person's 5.0 ground positions per PATH_STEP_S (median x, y per step; the most common
    position_source, clip_id / track_id and in_study_area of the step), mapped to person_id through 7.0's
    day table, with counted / image_only. Steps with no ground position are dropped, so people never placed
    on the ground have no rows. Returns (table, per camera-day stats)."""
    import io
    if not len(day):
        return pd.DataFrame(columns=MOVEMENT_COLS), []
    out, stats = [], []
    for (d, c), dd in day.groupby(["date", "camera"]):
        cfg = load_config(SITE, c)
        pid = {(cl, int(t)): p for cl, t, p in zip(dd.clip_id, dd.track_id, dd.person_id)}
        frames = []
        for clip in sorted(dd.clip_id.unique()):
            p = cfg["features_dir"] / f"{clip}_features_frames.csv"
            if not p.exists():
                log.append(f"movement: no 5.0 features for {clip}")
                continue
            f = read_frames(p).copy()
            f["person_id"] = [pid.get((clip, int(t))) for t in f.track_id]
            f = f[f.person_id.notna() & f.position_x.notna() & f.position_y.notna()]
            f["clip_id"] = clip
            f["t_s"] = clip_start[clip] + f.t_s
            frames.append(f)
        people = dd.drop_duplicates("person_id")
        if frames:
            fr = pd.concat(frames, ignore_index=True)
            fr["sec"] = (fr.t_s // PATH_STEP_S) * PATH_STEP_S
            keys = ["person_id", "sec"]
            g = fr.groupby(keys)
            m = g.agg(x=("position_x", "median"), y=("position_y", "median")).reset_index()

            def mode(col):  # the most common value per step (ties: the first in sort order)
                n = fr.groupby(keys + [col], dropna=False).size().rename("_n").reset_index()
                n = n.sort_values(keys + ["_n"], ascending=[True, True, False], kind="stable").drop_duplicates(keys)
                return n.set_index(keys)[col]
            for col in ("position_source", "clip_id", "track_id"):
                m[col] = mode(col).reindex(pd.MultiIndex.from_frame(m[keys])).to_numpy()
            if "in_study_area" in fr:
                share = fr.assign(_in=fr.in_study_area.astype(float)).groupby(keys)._in.mean()
                m["in_study_area"] = (share.reindex(pd.MultiIndex.from_frame(m[keys])) >= 0.5).to_numpy()
            else:
                m["in_study_area"] = np.nan
            pp = people.set_index("person_id")
            m["counted"], m["image_only"] = m.person_id.map(pp.counted), m.person_id.map(pp.image_only)
            m = m.rename(columns={"sec": "t_s"}).assign(date=d, camera=c)
            m["clock"] = m.t_s.map(clock)
            m = m[MOVEMENT_COLS].sort_values(["person_id", "t_s"], kind="stable")
        else:
            m = pd.DataFrame(columns=MOVEMENT_COLS)
        buf = io.BytesIO()
        m.to_csv(buf, index=False, compression={"method": "gzip"})
        with_rows = set(m.person_id)
        cnt = set(people.person_id[people.counted == True])  # noqa: E712
        img = set(people.person_id[people.image_only == True])  # noqa: E712
        none = set(people.person_id) - with_rows
        stats.append({"date": d, "camera": c, "rows": len(m), "people": len(people), "people_with_rows": len(with_rows),
                      "counted": len(cnt), "counted_with_rows": len(cnt & with_rows), "image_only_no_rows": len(img & none),
                      "other_no_rows": len(none - img - cnt), "mb": buf.tell() / 1e6})
        out.append(m)
    return pd.concat(out, ignore_index=True), stats


if __name__ == "__main__":
    main()
