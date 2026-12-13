"""9.0 Review queue: a batch of short clips of rule calls to judge by eye, and a checklist to fill in.

HOW TO USE: set SITE (and DATES / CAMERAS) in SETTINGS below, connect the footage drive, then press Run
(play button). No Terminal input. Run after 8.0. Watch each clip, fill in `answer` (and `other_behavior`,
`note`) in checklist.csv, then run 9.1_import_review.py. Reviewing never changes a rule by itself: the
answers go to Behaviors/<Name>/annotations.csv, Train_Behaviors/calibrate_rules.ipynb reads them, and a
rule changes only through the Describing Behavior skill (a new rule version).

What gets picked, per behavior (BEHAVIORS: Sitting, Standing, Traveling Through), counted people only
(7.0's `counted`), at most one instance per person per kind of item, spread across clips and across
time within a clip, the same every run (RANDOM_SEED):
    borderline       N_BORDERLINE      status evaluated, confidence in BORDERLINE (0.35-0.65)
    confident_pass   N_CONFIDENT_PASS  confidence >= PASS_MIN (0.8)
    confident_fail   N_CONFIDENT_FAIL  status evaluated, confidence <= FAIL_MAX (0.2)
    flag:<name> / confusion:<name>     N_CHECK_FLAGS per flag or confusion with kind = check
                                       (report_flag_kinds.csv) that fired (flags.csv state = fired)
and, across Sitting and Standing (behavior "sitting/standing"), N_DISAGREE of each, as 8.2 section 7
counts them:
    disagree_overlap  one person's Sitting and Standing instances overlapping >= OVERLAP_S (5 s)
    disagree_flicker  >= 3 alternating Sitting / Standing instances of one person, each gap < FLICKER_GAP_S
An instance already picked for a behavior is not picked again for it. Each pick keeps pool_n: how many
instances it was drawn from (Train_Behaviors/calibrate_rules.ipynb weights by it).

The clips (4.3's renderer, Detection/processing/4.3_join_check_clips.py, imported, not changed): the
person thick, ORANGE before and after the marked time, CYAN during it (every track of that person,
across chapters, from presence.csv); everyone else thin grey with their track id; obstructions outlined
magenta. PAD_S (3 s) before and after; instances longer than LONG_S (30 s): LONG_PART_S (8 s) at the
start, middle and end, with a card between. The clip header shows the clip, time, person and question
topic only, not the confidence or why the item was picked (the order is shuffled within each behavior).

checklist.csv (one row per clip):
    file, item_type, behavior, rule_version, person_id, clip_id, clip_time (m:ss of the marked start in
    its clip), clock_time, t_start_s, t_end_s (marked time in seconds from the start of clip_id's file:
    clock time minus the clip's clock start from the manifest; past the clip's length when it runs on
    into the next chapter), confidence, status, flags_fired, question, answer, other_behavior, note,
    plus instance_id, pool_n (for 9.1)
    answer: yes / no / unsure / tracking_wrong (the highlight is not one person, or jumps to someone else)
    other_behavior: when the answer is no, what the person is doing instead (e.g. standing, leaning)

READS   Data/Sites/<SITE>/reports/tables/instances.csv, flags.csv, presence.csv (8.0),
        Data/footage_manifest.csv (clip start times), <camera>/detections/<clip_id>_tracks.csv (4.0),
        <camera>/obstructions_px.json (3.2), the footage (manifest + paths.yaml)
WRITES  Data/Sites/<SITE>/reports/review/<today>_batchNN/ (git-ignored: the clips show people):
        <nnn>_<behavior>_<clip>_<m-ss>_<person>.mp4, checklist.csv, items.csv (the picked instances: clip,
        times, position; 9.1 matches them in the result files), batch_info.json, README.txt
        NN is the next batch number on any date; a folder with a checklist.csv is never overwritten.
"""
from pathlib import Path
import sys
import csv
import json
import datetime
import importlib.util

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from project_config import load_config, clip_path, keep_awake  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
DATES = None  # None = every date in instances.csv; or a list like ["2026-12-02"]
CAMERAS = None  # None = every camera position; or a list like ["cam01c"]
BEHAVIORS = ["sitting", "standing", "traveling_through"]  # behavior names as in instances.csv
RANDOM_SEED = 1
N_BORDERLINE = 10  # status evaluated, confidence within BORDERLINE
BORDERLINE = (0.35, 0.65)
N_CONFIDENT_PASS = 8  # confidence >= PASS_MIN
PASS_MIN = 0.8
N_CONFIDENT_FAIL = 8  # status evaluated, confidence <= FAIL_MAX
FAIL_MAX = 0.2
N_CHECK_FLAGS = 8  # per flag / confusion with kind = check that fired
N_DISAGREE = 10  # of each: Sitting and Standing overlapping, posture flicker
OVERLAP_S = 5.0  # same person Sitting and Standing at once for at least this long
FLICKER_GAP_S = 10.0  # alternating Sitting / Standing instances, each gap under this (8.2's FLICKER_GAP_S)
PAD_S = 3.0  # seconds shown before and after the marked time
LONG_S = 30.0  # marked times longer than this are shown as three parts ...
LONG_PART_S = 8.0  # ... of this many seconds: start, middle, end
CARD_S = 1.5  # card between parts
SCALE = 0.5  # output size (0.5 of the frame)
RENDER = True  # False: write the checklist only (no footage needed), e.g. to see what would be picked
KEEP_AWAKE = True  # True: keep the Mac from sleeping until this finishes (like `caffeinate`)
TABLES_DIR = None  # None = Data/Sites/<SITE>/reports/tables (8.0); or another folder with the same files
OUT_DIR = None  # None = Data/Sites/<SITE>/reports/review/<today>_batchNN
# ===========================================================================

TODAY = datetime.date.today().isoformat()
FIELDS = ["file", "item_type", "behavior", "rule_version", "person_id", "clip_id", "clip_time", "clock_time",
          "t_start_s", "t_end_s", "confidence", "status", "flags_fired", "question", "answer", "other_behavior",
          "note", "instance_id", "pool_n"]
QUESTION = {
    "sitting": "Is the highlighted person sitting during the marked time?",
    "standing": "Is the highlighted person standing (upright and staying in place) during the marked time?",
    "traveling_through": "Is the highlighted person traveling through: walking across the site to get somewhere, "
                         "without stopping to do something else?",
}
# what each check flag / confusion claims, as a question (answer yes = the flag is right)
CLAIM = {
    ("sitting", "hidden_legs"): "The rule says one or both legs are hidden. Is at least one of the highlighted "
                                "person's legs hidden (behind something, or out of the frame) during the marked time?",
    ("standing", "hidden_legs"): "The rule says one or both legs are hidden. Is at least one of the highlighted "
                                 "person's legs hidden (behind something, or out of the frame) during the marked time?",
    ("leaning", "hidden_legs"): "The rule says one or both legs are hidden. Is at least one of the highlighted "
                                "person's legs hidden during the marked time?",
    ("sitting", "leaning"): "Called sitting, but it may be leaning. Is the highlighted person leaning on something "
                            "(not sitting) during the marked time?",
    ("sitting", "biking_scooting"): "Called sitting, but it may be on a bike or scooter. Is the highlighted person "
                                    "on a bike or scooter during the marked time?",
    ("standing", "hunch"): "The rule says this is a hunch. Is the highlighted person bent over at the hips without "
                           "leaning on anything during the marked time?",
    ("standing", "leaning"): "Called standing, but it may be leaning. Is the highlighted person leaning on something "
                             "during the marked time?",
    ("standing", "sitting"): "Called standing, but it may be sitting. Is the highlighted person sitting during the "
                             "marked time?",
    ("traveling_through", "seated_moving"): "The rule says this person moves while seated. Are they moving while "
                                            "seated (a wheelchair, for example)?",
    ("traveling_through", "strolling"): "Called traveling through, but it may be strolling. Is the highlighted "
                                        "person strolling (slow, wandering, looking around) rather than going "
                                        "somewhere?",
    ("traveling_through", "running"): "Called traveling through, but it may be running. Is the highlighted person "
                                      "running?",
    ("leaning", "fallback_used"): "Leaning judged without seeing the feet. Is the highlighted person leaning on "
                                  "something during the marked time?",
    ("leaning", "sitting"): "Called leaning, but it may be a perch (sitting). Is the highlighted person sitting "
                            "on something during the marked time?",
    ("leaning", "standing"): "Called leaning, but it may be a hunch. Is the highlighted person standing hunched "
                             "(not leaning on anything) during the marked time?",
}


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def short(clip_id):
    return clip_id.rsplit("_", 1)[-1]


def pshort(person_id):
    return str(person_id).rsplit("_", 1)[-1]


def clock(sec):
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:05.2f}"


def as_bool(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ picking
def spread_pick(df, n, rng):
    """n rows spread across clips (round robin over the clips in random order) and across time within a
    clip (the clip's candidates in time order, cut into as many chunks as it gives, one random per chunk)."""
    if len(df) <= n:
        return df
    clips = sorted(df.clip_id.unique())
    rng.shuffle(clips)
    size = df.clip_id.value_counts().to_dict()
    quota = dict.fromkeys(clips, 0)
    i = 0
    while sum(quota.values()) < n:
        c = clips[i % len(clips)]
        if quota[c] < size[c]:
            quota[c] += 1
        i += 1
    out = []
    for c, q in quota.items():
        if not q:
            continue
        g = df[df.clip_id == c].sort_values("start_s")
        for chunk in np.array_split(np.arange(len(g)), q):
            out.append(g.index[rng.choice(chunk)])
    return df.loc[out]


def one_per_person(df, rng):
    return df.loc[[rng.choice(g.index) for _, g in df.groupby("person_id")]] if len(df) else df


def flicker_runs(s, gap_s):
    """8.2 section 7's posture flicker: runs of >= 3 alternating sitting / standing instances of one person,
    each starting less than gap_s after the previous one ended."""
    runs = []
    for _, g in s.sort_values("start_s").groupby(["date", "camera", "person_id"]):
        rows = list(g.sort_values("start_s").itertuples(index=False))
        run = [rows[0]]
        for r in rows[1:]:
            if r.behavior != run[-1].behavior and r.start_s - run[-1].end_s < gap_s:
                run.append(r)
            else:
                if len(run) >= 3:
                    runs.append(run)
                run = [r]
        if len(run) >= 3:
            runs.append(run)
    return runs


def pick_items(I, F, rng, log):
    fired = F[F.state == "fired"].groupby("instance_id")["name"].agg(lambda s: ";".join(sorted(s)))
    I = I.assign(flags_fired=I.instance_id.map(fired).fillna(""))
    items = []

    def add(rows, item_type, behavior, pool_n, question):
        for r in rows.itertuples():
            items.append(dict(item_type=item_type, behavior=behavior, rule_version=int(r.rule_version),
                              person_id=r.person_id, date=r.date, camera=r.camera, clip_id=r.clip_id,
                              m0=float(r.start_s), m1=float(r.end_s if np.isfinite(r.end_s) else r.start_s),
                              confidence=r.confidence, status=r.status, flags_fired=r.flags_fired,
                              instance_id=r.instance_id, pool_n=pool_n,
                              question=question if isinstance(question, str) else question(r)))

    for b in BEHAVIORS:
        d = I[I.behavior == b]
        if not len(d):
            log.append(f"{b}: no counted instances")
            continue
        used = set()
        ev = d[d.status == "evaluated"]
        pools = [("borderline", ev[(ev.confidence >= BORDERLINE[0]) & (ev.confidence <= BORDERLINE[1])], N_BORDERLINE),
                 ("confident_pass", d[d.confidence >= PASS_MIN], N_CONFIDENT_PASS),
                 ("confident_fail", ev[ev.confidence <= FAIL_MAX], N_CONFIDENT_FAIL)]
        fb = F[(F.behavior == b) & (F.kind == "check") & (F.state == "fired") & F.instance_id.isin(d.instance_id)]
        for (typ, name), g in fb.groupby(["type", "name"]):
            pools.append((f"{typ}:{name}", d[d.instance_id.isin(g.instance_id)], N_CHECK_FLAGS))
        for item_type, pool, n in pools:
            pool_n = len(pool)
            pool = one_per_person(pool[~pool.instance_id.isin(used)], rng)
            pick = spread_pick(pool, n, rng)
            used |= set(pick.instance_id)
            if item_type.startswith(("flag:", "confusion:")):
                name = item_type.split(":", 1)[1]
                q = CLAIM.get((b, name), f"The rule's '{name}' {item_type.split(':')[0]} fired for this person. "
                                         f"Is it right?")
            else:
                q = QUESTION.get(b, f"Is the highlighted person {b.replace('_', ' ')} during the marked time?")
            add(pick, item_type, b, pool_n, q)
            log.append(f"{b:<18} {item_type:<26} picked {len(pick):>3} of {pool_n} instances")

    # disagreements (Sitting x Standing), as 8.2 section 7
    s = I[I.behavior.isin(["sitting", "standing"])].dropna(subset=["start_s", "end_s"])
    sit, std = s[s.behavior == "sitting"], s[s.behavior == "standing"]
    both = sit.merge(std, on=["date", "camera", "person_id"], suffixes=("_sit", "_std"))
    both["ov0"] = np.maximum(both.start_s_sit, both.start_s_std)
    both["ov1"] = np.minimum(both.end_s_sit, both.end_s_std)
    ov = both[both.ov1 - both.ov0 >= OVERLAP_S].copy()
    pool_n = len(ov)
    ov = ov.assign(clip_id=ov.clip_id_sit, start_s=ov.ov0)
    pick = spread_pick(one_per_person(ov, rng), N_DISAGREE, rng)
    for r in pick.itertuples():
        items.append(dict(item_type="disagree_overlap", behavior="sitting/standing", rule_version=int(r.rule_version_sit),
                          person_id=r.person_id, date=r.date, camera=r.camera, clip_id=r.clip_id_sit,
                          m0=float(r.ov0), m1=float(r.ov1), confidence=r.confidence_sit, status=r.status_sit,
                          flags_fired=r.flags_fired_sit, instance_id=f"{r.instance_id_sit};{r.instance_id_std}",
                          pool_n=pool_n,
                          question=f"The rules call the highlighted person both sitting (confidence {r.confidence_sit:.2f}) "
                                   f"and standing (confidence {r.confidence_std:.2f}) during the marked time. Are they "
                                   f"sitting? (no = not sitting: write what they do in other_behavior, e.g. standing)"))
    log.append(f"{'sitting/standing':<18} {'disagree_overlap':<26} picked {len(pick):>3} of {pool_n} pairs "
               f"(>= {OVERLAP_S:g} s)")
    runs = flicker_runs(s, FLICKER_GAP_S)
    fl = pd.DataFrame([{"person_id": r[0].person_id, "date": r[0].date, "camera": r[0].camera, "clip_id": r[0].clip_id,
                        "start_s": r[0].start_s, "end_s": max(q.end_s for q in r), "n": len(r),
                        "ids": ";".join(q.instance_id for q in r), "run": k} for k, r in enumerate(runs)])
    pick = spread_pick(one_per_person(fl, rng), N_DISAGREE, rng) if len(fl) else fl
    for r in pick.itertuples():
        first = runs[r.run][0]
        items.append(dict(item_type="disagree_flicker", behavior="sitting/standing", rule_version=int(first.rule_version),
                          person_id=r.person_id, date=r.date, camera=r.camera, clip_id=r.clip_id,
                          m0=float(r.start_s), m1=float(r.end_s), confidence=np.nan, status="",
                          flags_fired="", instance_id=r.ids, pool_n=len(fl),
                          question=f"The rules switch the highlighted person between sitting and standing {r.n - 1} "
                                   f"times in the marked time (each gap under {FLICKER_GAP_S:g} s). Do they really "
                                   f"change posture that often? (no = they mostly hold one posture: write which in "
                                   f"other_behavior)"))
    log.append(f"{'sitting/standing':<18} {'disagree_flicker':<26} picked {len(pick):>3} of {len(fl)} runs "
               f"(gaps < {FLICKER_GAP_S:g} s)")
    return items


# ------------------------------------------------------------------ clips
def clock_segments(m0, m1):
    if m1 - m0 > LONG_S:
        mid = (m0 + m1) / 2
        return [(m0 - PAD_S, m0 + LONG_PART_S), (mid - LONG_PART_S / 2, mid + LONG_PART_S / 2), (m1 - LONG_PART_S, m1 + PAD_S)]
    return [(m0 - PAD_S, m1 + PAD_S)]


def to_clip_segments(segs, clips):
    """Clock segments -> (clip_id, s0, s1) in clip file seconds, split where they cross a chapter.
    clips: rows (clip_id, clip_start_s, file_end_s) of the item's recording day and camera."""
    out = []
    for a, b in segs:
        for c in clips.itertuples():
            lo, hi = max(a, c.clip_start_s), min(b, c.file_end_s)
            if hi - lo > 0.2:
                out.append((c.clip_id, lo - c.clip_start_s, hi - c.clip_start_s))
    return out


def make_renderer(m, clip_start):
    """4.3's render() drawing this queue's items: the person's every track, cyan in the marked time."""
    def piece(item, clip_id, b):
        if (clip_id, int(b.track_id)) not in item["tracks"]:
            return None
        t = clip_start[clip_id] + b.t_s
        return "B" if item["m0"] <= t <= item["m1"] else "A"

    def label(item, p):
        return f"{item['who']}" + (" MARKED" if p == "B" else "")

    def phase(item, clip_id, t):
        t = clip_start[clip_id] + t
        return "before" if t < item["m0"] else ("MARKED" if t <= item["m1"] else "after")

    m.piece, m.label, m.phase = piece, label, phase
    m.SCALE, m.CARD_S = SCALE, CARD_S
    return m.render


# ------------------------------------------------------------------ main
def next_batch_dir(review):
    nums = []
    for p in review.glob("*_batch*"):
        try:
            nums.append(int(p.name.rsplit("_batch", 1)[1][:2]))
        except ValueError:
            pass
    out = review / f"{TODAY}_batch{(max(nums) + 1) if nums else 1:02d}"
    while (out / "checklist.csv").exists():
        out = out.parent / (out.name + "_2")
    return out


def main():
    log = []
    tdir = Path(TABLES_DIR) if TABLES_DIR else ROOT / "Data" / "Sites" / SITE / "reports" / "tables"
    if not (tdir / "instances.csv").exists():
        raise SystemExit(f"No {tdir / 'instances.csv'}: run Naming_Behaviors/8.0_build_report_tables.py first")
    I = pd.read_csv(tdir / "instances.csv", low_memory=False)
    F = pd.read_csv(tdir / "flags.csv")
    P = pd.read_csv(tdir / "presence.csv")
    for c in ("counted", "image_only"):
        I[c] = as_bool(I[c])
    I = I[I.counted]
    if DATES:
        I = I[I.date.isin(DATES)]
    if CAMERAS:
        I = I[I.camera.isin(CAMERAS)]
    if not len(I):
        raise SystemExit("No counted instances for these DATES / CAMERAS")
    rng = np.random.default_rng(RANDOM_SEED)
    items = pick_items(I, F, rng, log)
    if not items:
        raise SystemExit("Nothing to review")

    # clip clock (8.0's reading of the manifest)
    m80 = load_module(HERE / "8.0_build_report_tables.py", "report_tables_80")
    cov = m80.manifest_clips(SITE, [])
    cov["file_end_s"] = cov.clip_start_s + [float(r) for r in cov.clip_id.map(
        {r["clip_id"]: r["duration_s"] or 0 for r in csv.DictReader(open(ROOT / "Data" / "footage_manifest.csv"))})]
    clip_start = dict(zip(cov.clip_id, cov.clip_start_s))
    tracks_of = {pid: set(zip(g.clip_id, g.track_id.astype(int))) for pid, g in P.groupby("person_id")}

    # order: by behavior, shuffled within it (the reviewer can't tell why an item was picked)
    order = {b: k for k, b in enumerate(BEHAVIORS + ["sitting/standing"])}
    items.sort(key=lambda it: (order.get(it["behavior"], 99), rng.random()))
    rows = []
    for n, it in enumerate(items, 1):
        cs = clip_start.get(it["clip_id"])
        if cs is None:
            log.append(f"{it['clip_id']}: no clip start in the manifest; item skipped")
            continue
        day = cov[(cov.date == it["date"]) & (cov.camera == it["camera"])].sort_values("clip_start_s")
        it["segs"] = to_clip_segments(clock_segments(it["m0"], it["m1"]), day)
        seg0 = next((s for s in it["segs"] if s[1] <= it["m0"] - clip_start[s[0]] + 1e-6 <= s[2] + 1e-6), it["segs"][0])
        it["tracks"] = tracks_of.get(it["person_id"], set())
        it["who"] = pshort(it["person_id"])
        it["kind"] = it["behavior"].replace("_", " ") + "?"
        it["track"] = f"{int(I.loc[I.instance_id == it['instance_id'].split(';')[0], 'track_id'].iloc[0])} ({short(it['clip_id'])})"
        it["detail"] = f"person {it['who']}  marked {clock(it['m0'])}-{clock(it['m1'])} ({it['m1'] - it['m0']:.0f} s)"
        it["t_a"], it["t_b"] = it["m0"] - cs, it["m1"] - cs
        bslug = it["behavior"].replace("/", "-")
        it["file"] = f"{n:03d}_{bslug}_{short(seg0[0])}_{mmss(it['m0'] - clip_start[seg0[0]]).replace(':', 'm')}_{it['who']}.mp4"
        rows.append({"file": it["file"], "item_type": it["item_type"], "behavior": it["behavior"],
                     "rule_version": it["rule_version"], "person_id": it["person_id"], "clip_id": it["clip_id"],
                     "clip_time": mmss(it["m0"] - clip_start[seg0[0]]), "clock_time": clock(it["m0"]),
                     "t_start_s": round(it["m0"] - cs, 3), "t_end_s": round(it["m1"] - cs, 3),
                     "confidence": "" if pd.isna(it["confidence"]) else round(float(it["confidence"]), 3),
                     "status": it["status"], "flags_fired": it["flags_fired"], "question": it["question"],
                     "answer": "", "other_behavior": "", "note": "", "instance_id": it["instance_id"],
                     "pool_n": it["pool_n"]})

    review = ROOT / "Data" / "Sites" / SITE / "reports" / "review"
    out_dir = Path(OUT_DIR) if OUT_DIR else next_batch_dir(review)
    if (out_dir / "checklist.csv").exists():
        raise SystemExit(f"{out_dir / 'checklist.csv'} exists (maybe filled in by hand): not overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)

    if RENDER:
        m43 = load_module(ROOT / "Detection" / "processing" / "4.3_join_check_clips.py", "join_check_43")
        render = make_renderer(m43, clip_start)
        cams = sorted({it["camera"] for it in items})
        cfgs = {c: load_config(SITE, c) for c in cams}
        tracks, obstructions, paths = {}, {}, {}
        for c in cams:
            op = cfgs[c]["calib_dir"] / "obstructions_px.json"
            obstructions[c] = [np.array(o["polygon"], float) for o in json.load(open(op))["obstructions"]] if op.exists() else []

        def path_of(clip_id):
            if clip_id not in paths:
                cam = clip_id.split("_")[2]
                p = Path(clip_path(cfgs[cam], clip_id)[1])
                if not p.exists():
                    raise SystemExit(f"Footage not found: {p} (connect the footage drive, or set RENDER = False)")
                paths[clip_id] = p
            return paths[clip_id]

        done = 0
        for it in items:
            if "segs" not in it:
                continue
            cam = it["camera"]
            for c in {s[0] for s in it["segs"]}:
                if c not in tracks:
                    p = cfgs[cam]["detections_dir"] / f"{c}_tracks.csv"
                    df = pd.read_csv(p, usecols=m43.TRACK_COLS)
                    tracks[c] = df
                    grid = np.sort(df.frame.unique())
                    m43.grids[c] = (grid, int(np.median(np.diff(grid))) if len(grid) > 1 else 1)
            missing = it["tracks"] and not any(
                ((tracks[c].track_id == t).any()) for c, t in it["tracks"] if c in tracks)
            if missing:
                log.append(f"{it['file']}: person {it['person_id']}'s tracks are not in the current 4.0 tracks "
                           f"(re-tracked since 8.0?): rendered without the highlight")
            render(it, cfgs[cam], tracks, obstructions[cam], path_of, out_dir / it["file"])
            done += 1
            print(f"[{done}/{len(rows)}] wrote {it['file']}")

    # the picked instances as they were (9.1 matches them in the result files by clip, time and position)
    ids = [i for r in rows for i in r["instance_id"].split(";")]
    keep = I[I.instance_id.isin(ids)].copy()
    cs = keep.clip_id.map(clip_start)
    keep["t_start_s"], keep["t_end_s"] = (keep.start_s - cs).round(3), (keep.end_s - cs).round(3)
    keep[["instance_id", "behavior", "rule_version", "date", "camera", "clip_id", "track_id", "person_id", "t_start_s",
          "t_end_s", "start_clock", "x", "y", "confidence", "status", "source_file"]].to_csv(out_dir / "items.csv", index=False)
    with open(out_dir / "checklist.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    info = {"site": SITE, "made": TODAY, "batch": out_dir.name, "tables": str(tdir),
            "tables_built": datetime.datetime.fromtimestamp((tdir / "instances.csv").stat().st_mtime).isoformat(timespec="minutes"),
            "dates": sorted(I.date.unique()), "cameras": sorted(I.camera.unique()), "rendered": RENDER,
            "settings": {k: globals()[k] for k in ("BEHAVIORS", "RANDOM_SEED", "N_BORDERLINE", "BORDERLINE",
                                                   "N_CONFIDENT_PASS", "PASS_MIN", "N_CONFIDENT_FAIL", "FAIL_MAX",
                                                   "N_CHECK_FLAGS", "N_DISAGREE", "OVERLAP_S", "FLICKER_GAP_S",
                                                   "PAD_S", "LONG_S", "LONG_PART_S")},
            "pools": pd.DataFrame(rows).groupby(["behavior", "item_type"]).pool_n.first().reset_index().to_dict("records"),
            "log": log}
    (out_dir / "batch_info.json").write_text(json.dumps(info, indent=1, default=str))
    (out_dir / "README.txt").write_text(
        f"Review batch {out_dir.name} ({len(rows)} clips), made {TODAY} by Naming_Behaviors/9.0_flags.py\n\n"
        "Watch each clip. The person is drawn thick: ORANGE before and after the marked time, CYAN during it.\n"
        "Fill in checklist.csv:\n"
        "  answer          yes / no / unsure / tracking_wrong (the highlight is not one person, or jumps)\n"
        "  other_behavior  when the answer is no: what the person is doing instead (standing, leaning, ...)\n"
        "  note            anything else\n"
        "Flag and confusion items (item_type flag:... / confusion:...) ask whether the flag's claim is right.\n"
        "Then run Naming_Behaviors/9.1_import_review.py, and open Train_Behaviors/calibrate_rules.ipynb.\n")
    print("\n".join(log))
    print(f"\n{len(rows)} items" + (" (clips rendered)" if RENDER else " (checklist only)") + f" in {out_dir}")
    return out_dir


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
