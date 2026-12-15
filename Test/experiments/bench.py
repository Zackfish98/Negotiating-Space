"""The experiment bench: variations of tracker settings or rule thresholds, run on scratch copies of the site,
scored against Zach's answers (CVAT answer keys + review answers), ranked against today's pipeline.
Run it from run_study.py (SETTINGS + Run); README.md in this folder says how to carry out a test.

Never changes the live pipeline:
  - every step runs in its own process with NS_SITE_DIR = a scratch copy of the site (project_config), so all
    per-camera folders are scratch ones; 4.0 / 5.0 get a scratch copy of the footage manifest (they mark clips);
  - read-only inputs are symlinked file by file (calibration, study area, obstructions, saved hue, the clips not
    re-run); the clips a tracker variant re-runs get a real copy of their _tracks.csv (4.0 rewrites it), never a link;
  - rules: a scratch Behaviors/ copy with the variant's edits (7.1 / 7.3 / 8.0's BEHAVIORS_DIR);
  - after every variant: every file under Data/Sites/, Behaviors/ and the footage manifest is compared (size +
    mtime) with before the study; any change stops the study with the list (LiveChanged).
"""
import datetime
import fnmatch
import importlib.util
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Test" / "count_check"))
sys.path.insert(0, str(ROOT / "Naming_Behaviors" / "Train_Behaviors"))
import count_check_lib as ccl  # noqa: E402
import calibrate_lib as cl  # noqa: E402

STUDIES = HERE / "studies"
RESULTS = HERE / "results"
SCRATCH = HERE / "scratch"
MANIFEST = ROOT / "Data" / "footage_manifest.csv"
PASS_LINE = 0.5  # as calibrate_rules.ipynb
PARALLEL = 4  # tracker variants: 4.0 and 5.0 run one process per clip, this many at a time (each with its own
#               manifest copy); 4.2 stays one process (the GPU)
PER_CLIP = ("4.0", "5.0")
STEP_FILES = {
    "4.0": ROOT / "Detection" / "processing" / "4.0_process_footage.py",
    "4.1": ROOT / "Detection" / "processing" / "4.1_check_tracks.py",
    "4.2": ROOT / "Detection" / "processing" / "4.2_lift_pose3d.py",
    "5.0": ROOT / "Detection" / "features" / "5.0_features.py",
    "7.0": ROOT / "Naming_Behaviors" / "7.0_assemble_day_and_references.py",
    "7.1": ROOT / "Naming_Behaviors" / "7.1_apply_rules.py",
    "7.2": ROOT / "Naming_Behaviors" / "7.2_build_route_map.py",
    "7.3": ROOT / "Naming_Behaviors" / "7.3_layered_behaviors.py",
    "8.0": ROOT / "Naming_Behaviors" / "8.0_build_report_tables.py",
}
# run_overnight.py's launcher pattern: import the step (not as __main__), set its SETTINGS, call main(). Here also:
# __PATHS__ names settings to pass as Path; __PATCH_40__ sets 4.0 settings inside 7.0's settings_40() (7.0 links
# chapters with 4.0's stitch settings, read from 4.0's file: a tracker variant's values must reach it too).
LAUNCHER = r"""
import importlib.util, json, sys
from pathlib import Path
path, over = sys.argv[1], json.loads(sys.argv[2])
paths = set(over.pop("__PATHS__", []))
patch40 = over.pop("__PATCH_40__", None)
sys.argv = [path]
spec = importlib.util.spec_from_file_location("bench_step", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for k, v in over.items():
    if not hasattr(m, k):
        raise SystemExit(f"{path}: no setting {k} (the script changed?)")
    setattr(m, k, Path(v) if k in paths else v)
if patch40:
    _orig = m.settings_40
    def settings_40():
        s = _orig()
        for k, v in patch40.items():
            setattr(s, k, v)
        return s
    m.settings_40 = settings_40
r = m.main()
if r is not None:
    print(f"__RESULT__ {r}")
"""


class LiveChanged(RuntimeError):
    pass


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ study file
def load_study(name):
    p = STUDIES / f"{name}.yaml"
    if not p.exists():
        raise SystemExit(f"No study file {p}")
    st = yaml.safe_load(open(p)) or {}
    st["name"] = name
    kind = st.get("kind")
    if kind == "detector":
        raise SystemExit("detector studies: not built yet")
    if kind not in ("tracker", "rule"):
        raise SystemExit(f"{p}: kind must be tracker or rule (detector: not built yet), not {kind!r}")
    for k in ("camera", "date", "vary"):
        if not st.get(k):
            raise SystemExit(f"{p}: '{k}' is required")
    st["date"] = str(st["date"])
    st.setdefault("tune_samples", [])
    st.setdefault("confirm_samples", [])
    st.setdefault("review_batches", [])
    st.setdefault("confirm_batches", [])
    st.setdefault("top_n", 3)
    st.setdefault("max_variants", None)
    st.setdefault("seed", 1)
    st.setdefault("retrack", "samples+group_test")
    st.setdefault("run_pose3d", True)
    st.setdefault("keep_scratch", False)
    if not isinstance(st["vary"], dict) or not all(isinstance(v, list) and v for v in st["vary"].values()):
        raise SystemExit(f"{p}: vary must map each setting to a list of values")
    return st


def variants(st):
    """[(name, {setting: value})]: baseline first, then the grid (or a fixed-seed random subset of it)."""
    keys = list(st["vary"])
    grid = [dict(zip(keys, combo)) for combo in itertools.product(*(st["vary"][k] for k in keys))]
    if st.get("max_variants") and len(grid) > st["max_variants"]:
        grid = random.Random(st["seed"]).sample(grid, st["max_variants"])
    return [("baseline", {})] + [(f"v{i:02d}", g) for i, g in enumerate(grid, 1)]


# ------------------------------------------------------------------ current values
def tracker_defaults(keys):
    m40 = load_module(STEP_FILES["4.0"], "bench_40_defaults")
    missing = [k for k in keys if not hasattr(m40, k)]
    if missing:
        raise SystemExit(f"Not 4.0 SETTINGS: {missing}")
    return {k: getattr(m40, k) for k in keys}


def rule_condition(rules, feature):
    """The condition dict (inside rules) for a feature: a top-level condition, or a member of an any_of / all_of
    group (edited in place)."""
    for c in rules.get("conditions", []):
        if c.get("feature") == feature:
            return c
        for sub in c.get("any_of", []) + c.get("all_of", []):
            if sub.get("feature") == feature:
                return sub
    return None


def split_rule_path(path):
    parts = path.split(".")
    if len(parts) != 3 or parts[2] not in ("value", "tolerance", "role"):
        raise SystemExit(f"Rule setting '{path}': write <Behavior folder>.<condition feature>.<value|tolerance|role>")
    return parts


def rule_defaults(keys, bdir=ROOT / "Behaviors"):
    out = {}
    for k in keys:
        folder, feat, field = split_rule_path(k)
        rp = bdir / folder / "rules.json"
        if not rp.exists():
            raise SystemExit(f"Rule setting '{k}': no {rp}")
        c = rule_condition(json.load(open(rp)), feat)
        if c is None:
            raise SystemExit(f"Rule setting '{k}': {folder} has no condition on '{feat}'")
        out[k] = c.get(field)
    return out


# ------------------------------------------------------------------ live guard
def snapshot(ignore=()):
    """{relative path: (size, mtime_ns)} of every file under Data/Sites/ and Behaviors/, and the footage manifest.
    ignore: glob patterns relative to Data/Sites/<site>/ or to the repo (files another process writes meanwhile,
    e.g. the overnight runner's own log)."""
    snap = {}
    for base in (ROOT / "Data" / "Sites", ROOT / "Behaviors"):
        for dirpath, _, files in os.walk(base):
            for f in files:
                p = Path(dirpath) / f
                rel = str(p.relative_to(ROOT))
                if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, f"Data/Sites/*/{pat}") for pat in ignore):
                    continue
                try:
                    s = p.lstat()
                except FileNotFoundError:
                    continue
                snap[rel] = (s.st_size, s.st_mtime_ns)
    s = MANIFEST.stat()
    snap[str(MANIFEST.relative_to(ROOT))] = (s.st_size, s.st_mtime_ns)
    return snap


def check_live(before, ignore=()):
    after = snapshot(ignore)
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    if changed or added or removed:
        lines = [f"changed: {k}" for k in changed] + [f"added: {k}" for k in added] + [f"removed: {k}" for k in removed]
        raise LiveChanged("LIVE FILES CHANGED during the experiment (the bench must never touch them); stopped.\n  "
                          + "\n  ".join(lines[:50]) + (f"\n  ... and {len(lines) - 50} more" if len(lines) > 50 else ""))
    return len(after)


# ------------------------------------------------------------------ scratch site
def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def clip_of(path):
    """clip_id of a per-clip file name (<site>_<date>_<camera>_<chapter>_...), else None."""
    parts = path.name.split("_")
    return "_".join(parts[:4]) if len(parts) > 4 else None


def build_scratch(site, st, vdir, kind, retrack=()):
    """A scratch copy of the site under vdir/site (+ vdir/Behaviors, vdir/footage_manifest.csv). Returns paths."""
    live = ROOT / "Data" / "Sites" / site
    cam = st["camera"]
    sdir = vdir / "site"
    if vdir.exists():
        shutil.rmtree(vdir)
    sdir.mkdir(parents=True)
    shutil.copy2(live / "site.json", sdir / "site.json")
    for p in live.iterdir():  # site-level read-only inputs (site_elements.geojson, ...)
        if p.is_file() and p.name != "site.json":
            link(p, sdir / p.name)
    lc, sc = live / cam, sdir / cam
    sc.mkdir()
    for p in lc.iterdir():  # calibration, study area, obstructions
        if p.is_file():
            link(p, sc / p.name)
    for p in (lc / "homography").glob("*"):
        if p.is_file():
            link(p, sc / "homography" / p.name)
    for d in ("detections", "features", "checks", "review", "height_map", "route_map"):
        (sc / d).mkdir(parents=True, exist_ok=True)
    (sdir / "rule_results" / "day").mkdir(parents=True)
    (sdir / "reports").mkdir()
    retrack = set(retrack)
    for p in (lc / "detections").iterdir():
        if not p.is_file():
            continue
        c = clip_of(p)
        if c in retrack:
            if p.name.endswith("_tracks.csv"):
                shutil.copy2(p, sc / "detections" / p.name)  # 4.0 REUSE reads and rewrites it: a real copy
            elif p.name.endswith("_hue.csv.gz"):
                link(p, sc / "detections" / p.name)  # read only (4.0 writes it only when missing)
            # every other file of a re-run clip is written fresh by 4.0 / 4.2
        else:
            link(p, sc / "detections" / p.name)
    for p in (lc / "features").iterdir():
        if p.is_file() and clip_of(p) not in retrack:
            link(p, sc / "features" / p.name)
    ref = lc / "checks" / "group_test_groups1-8_reference.csv"
    if ref.exists():
        link(ref, sc / "checks" / ref.name)
    for p in (live / "rule_results" / "day").glob("*.csv"):
        # tracker variants re-run 7.0 (day tables written fresh); its hand-made rejections stay inputs
        if kind == "rule" or p.name.endswith("_rejected.csv"):
            link(p, sdir / "rule_results" / "day" / p.name)
    if kind == "rule":
        for p in (lc / "height_map").glob("*"):
            if p.is_file():
                link(p, sc / "height_map" / p.name)
    # Behaviors: a copy (rules edited per variant); annotations stay out
    bdir = vdir / "Behaviors"
    for p in (ROOT / "Behaviors").glob("*/*"):
        if p.is_file() and p.name != "annotations.csv":
            (bdir / p.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bdir / p.parent.name / p.name)
    man = vdir / "footage_manifest.csv"
    shutil.copy2(MANIFEST, man)
    return {"site": sdir, "behaviors": bdir, "manifest": man}


def apply_rule_edits(bdir, settings):
    for k, v in settings.items():
        folder, feat, field = split_rule_path(k)
        rp = bdir / folder / "rules.json"
        rules = json.load(open(rp))
        c = rule_condition(rules, feat)
        c[field] = v
        json.dump(rules, open(rp, "w"), indent=2)


def scratch_cfg(site, camera, sdir):
    from project_config import load_config
    old = os.environ.get("NS_SITE_DIR")
    os.environ["NS_SITE_DIR"] = str(sdir)
    try:
        return load_config(site, camera)
    finally:
        if old is None:
            os.environ.pop("NS_SITE_DIR", None)
        else:
            os.environ["NS_SITE_DIR"] = old


# ------------------------------------------------------------------ running steps
def run_step(key, settings, sdir, logf, timeout_h=6.0):
    """One step in its own process on the scratch site. Returns (ok, minutes, last lines)."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1", NS_SITE_DIR=str(sdir))
    t0 = time.time()
    logf.write(f"---- {key} {json.dumps({k: v for k, v in settings.items() if not k.startswith('__')})}\n")
    proc = subprocess.Popen([sys.executable, "-c", LAUNCHER, str(STEP_FILES[key]), json.dumps(settings, default=str)],
                            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    killed = []
    timer = threading.Timer(timeout_h * 3600, lambda: (killed.append(True), proc.kill()))
    timer.start()
    tail = []
    for line in proc.stdout:
        part = line.rstrip("\n").split("\r")[-1]
        logf.write(f"    {part}\n")
        tail = (tail + [part])[-6:]
    code = proc.wait()
    timer.cancel()
    if killed:
        tail.append(f"stopped after {timeout_h:g} h")
    minutes = round((time.time() - t0) / 60, 2)
    logf.write(f"---- {key}: {'ok' if code == 0 else 'FAILED'} ({minutes} min)\n")
    logf.flush()
    return code == 0, minutes, tail


def run_per_clip(key, stg, paths, logf):
    """One process per clip, PARALLEL at a time; each its own manifest copy (4.0 / 5.0 rewrite the manifest) and
    log, appended in clip order. Returns (all ok, wall minutes, last lines of the first failure)."""
    import io
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()

    def one(clip):
        man = paths["manifest"].with_name(f"footage_manifest_{key}_{clip.rsplit('_', 1)[-1]}.csv")
        shutil.copy2(paths["manifest"], man)
        buf = io.StringIO()
        ok, minutes, tail = run_step(key, {**stg, "CLIPS": [clip], "MANIFEST": str(man)}, paths["site"], buf)
        return clip, ok, tail, buf.getvalue()

    with ThreadPoolExecutor(PARALLEL) as ex:
        out = list(ex.map(one, stg["CLIPS"]))
    for clip, ok, tail, text in out:
        logf.write(text)
    bad = [(c, t) for c, ok, t, _ in out if not ok]
    minutes = round((time.time() - t0) / 60, 2)
    logf.write(f"---- {key} per clip, {PARALLEL} at a time: {'ok' if not bad else 'FAILED ' + ', '.join(c[-4:] for c, _ in bad)} "
               f"({minutes} min wall)\n")
    return not bad, minutes, (bad[0][1] if bad else [])


def chain(st, kind, settings, paths, retrack, site):
    """[(step, settings)] for a variant."""
    cam, date = st["camera"], st["date"]
    bd = {"BEHAVIORS_DIR": str(paths["behaviors"]), "__PATHS__": ["BEHAVIORS_DIR"]}
    rules = [("7.1", {"SITE": site, "CAMERA": cam, "DATES": [date], **bd}),
             ("7.2", {"SITE": site, "CAMERA": cam}),
             ("7.3", {"SITE": site, "CAMERA": cam, "DATES": [date], **bd}),
             ("8.0", {"SITE": site, "DATES": [date], "CAMERAS": [cam], **bd})]
    if kind == "rule":
        return rules
    clips = sorted(retrack)
    man = {"MANIFEST": str(paths["manifest"]), "__PATHS__": ["MANIFEST"]}
    steps = [("4.0", {"SITE": site, "CAMERA": cam, "CLIPS": clips, "REUSE_DETECTIONS": True, "REDO": False,
                      "KEEP_AWAKE": False, "ARCHIVE_PREVIOUS": False, **man, **settings}),
             ("4.1", {"SITE": site, "CAMERA": cam, "CLIPS": clips})]
    if st.get("run_pose3d", True):
        steps.append(("4.2", {"SITE": site, "CAMERA": cam, "CLIPS": clips, "REDO": True, "KEEP_AWAKE": False}))
    steps += [("5.0", {"SITE": site, "CAMERA": cam, "CLIPS": clips, "KEEP_AWAKE": False, "ARCHIVE_PREVIOUS": False, **man}),
              ("7.0", {"SITE": site, "CAMERA": cam, "__PATCH_40__": settings})]
    return steps + rules


# ------------------------------------------------------------------ scoring
def sample_folders(site, st, names):
    """[(name, folder, manifest or None, note)] for the CVAT samples (live review/ folders: read only)."""
    rdir = ROOT / "Data" / "Sites" / site / st["camera"] / "review"
    out = []
    for n in names:
        f = rdir / n
        mp = f / "label_manifest.json"
        if not mp.exists():
            out.append((n, f, None, "no such 9.2 sample"))
        elif not (f / "annotations_gt.zip").exists():
            out.append((n, f, None, "not labelled yet"))
        else:
            out.append((n, f, json.load(open(mp)), ""))
    return out


def rebuild_boxes(site, st, cfg, man, out_dir):
    """The sample's pipeline boxes rebuilt from the scratch outputs with 9.2's own code; written only into out_dir."""
    m92 = load_module(ROOT / "Naming_Behaviors" / "9.2_cvat_samples.py", "bench_92")
    m92.SITE, m92.CAMERA, m92.DATE = site, st["camera"], st["date"]
    clip_id = man["clip_id"]
    inst = pd.read_csv(cfg["site_dir"] / "reports" / "tables" / "instances.csv", low_memory=False)
    day = pd.read_csv(cfg["site_dir"] / "rule_results" / "day" / f"{site}_{st['date'].replace('-', '')}_{st['camera']}_day.csv")
    df = pd.read_csv(cfg["detections_dir"] / f"{clip_id}_tracks.csv", usecols=m92.TRACK_COLS)
    frames = man["frames"]
    s = {"name": man["sample"], "clip": clip_id.rsplit("_", 1)[-1], "start": man["start"], "end": man["end"],
         "fps": man["fps_labelled"], "who": man["who"]}
    log = []
    b, cand, persons, cvat_id, fp = m92.select_people(cfg, s, df, frames, {f: k for k, f in enumerate(frames)}, clip_id,
                                                      man["clip_clock_start_s"], inst, day, log)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = m92.pipeline_boxes_table(b)
    t.to_csv(out_dir / "pipeline_boxes.csv", index=False)
    return ccl.load_pipe(out_dir / "pipeline_boxes.csv")


def study_area(site, camera):
    from matplotlib.path import Path as MPath
    p = ROOT / "Data" / "Sites" / site / camera / "study_area_px.json"
    return MPath(np.array(json.load(open(p))["polygon"], float))


def review_scores(site, batches, rr, bdir):
    """{behavior folder: score_behavior(...)} of the review answers of these batches matched (9.1's matching) to the
    rule results in rr. An answered instance with no matching result counts as 'rule does not pass'."""
    m91 = load_module(ROOT / "Naming_Behaviors" / "9.1_import_review.py", "bench_91")
    res = m91.Results(rr, site=site)
    folders = m91.behavior_folders(bdir)
    by_beh = {}
    for batch in batches:
        ck = ROOT / "Data" / "Sites" / site / "reports" / "review" / batch / "checklist.csv"
        if not ck.exists():
            raise SystemExit(f"No review batch {ck}")
        C = pd.read_csv(ck, dtype=str).fillna("")
        ip = ck.parent / "items.csv"
        items = pd.read_csv(ip).set_index("instance_id") if ip.exists() else None
        rows, _, _, _ = m91.match_answers(C, items, res, folders, batch)
        for beh, rs in rows.items():
            by_beh.setdefault(beh, []).extend(rs)
    out = {}
    for beh, rs in by_beh.items():
        a = pd.DataFrame(rs)
        # the same answers as calibrate_rules.ipynb: behavior items whose reviewed instance had a confidence; each is
        # then scored with the confidence of the matching instance in THESE results (none matching = does not pass)
        a = a[pd.to_numeric(a["confidence"], errors="coerce").notna()].copy()
        mc = pd.to_numeric(a["_match_confidence"], errors="coerce")
        a["confidence"] = mc.fillna(0.0)
        a = cl.prepare_answers(a, weighted=False)
        beh_items = a.item_type.isin(cl.BEHAVIOR_ITEMS) & a.answer.isin(["yes", "no"])
        out[folders[beh].name] = {**cl.score_behavior(a, PASS_LINE), "unmatched": int((mc.isna() & beh_items).sum())}
    return out


# ------------------------------------------------------------------ one variant
def run_variant(site, st, stage, vname, settings, samples, batches, live_before, ignore, say):
    kind = st["kind"]
    cam = st["camera"]
    rdir = RESULTS / st["name"]
    (rdir / "logs").mkdir(parents=True, exist_ok=True)
    vdir = SCRATCH / st["name"] / f"{stage}_{vname}"
    labelled = [s for s in samples if s[2] is not None]
    retrack = set()
    if kind == "tracker":
        tag = st["date"].replace("-", "")
        if st["retrack"] in ("samples", "samples+group_test"):
            retrack |= {m["clip_id"] for _, _, m, _ in labelled}
        if st["retrack"] == "samples+group_test":
            ro = load_module(ROOT / "Naming_Behaviors" / "run_overnight.py", "bench_overnight")
            ref = ROOT / "Data" / "Sites" / site / cam / "checks" / ro.GROUP_TEST_REF
            if cam == ro.GROUP_TEST_CAMERA and ref.exists():
                retrack |= set(pd.read_csv(ref, usecols=["clip_id"]).clip_id)
        elif isinstance(st["retrack"], list):
            retrack |= {f"{site}_{tag}_{cam}_{c}" for c in st["retrack"]}
    t0 = time.time()
    paths = build_scratch(site, st, vdir, kind, retrack)
    if kind == "rule":
        apply_rule_edits(paths["behaviors"], settings)
    timings, failed = {}, None
    with open(rdir / "logs" / f"{stage}_{vname}.log", "w", buffering=1) as logf:
        for key, stg in chain(st, kind, settings, paths, retrack, site):
            if key in PER_CLIP and len(stg.get("CLIPS", [])) > 1 and PARALLEL > 1:
                ok, minutes, tail = run_per_clip(key, stg, paths, logf)
            else:
                ok, minutes, tail = run_step(key, stg, paths["site"], logf)
            timings[f"t_{key}_min"] = timings.get(f"t_{key}_min", 0) + minutes
            check_live(live_before, ignore)  # after every step: stop at once if anything live changed
            if not ok:
                failed = f"{key} failed: " + " / ".join(x.strip() for x in tail[-3:] if x.strip())[:300]
                break
    say(f"  {vname}: steps {'FAILED (' + failed + ')' if failed else 'ok'} "
        f"({sum(timings.values()):.1f} min: " + ", ".join(f"{k[2:-4]} {v:.1f}" for k, v in timings.items()) + ")")
    base = {"study": st["name"], "kind": kind, "stage": stage, "variant": vname,
            "settings": json.dumps(settings), "retracked_clips": len(retrack), "failed": failed or "", **timings}
    rows = []
    if failed:
        rows.append({**base, "sample": ""})
    else:
        ts = time.time()
        cfg = scratch_cfg(site, cam, paths["site"])
        variant_level = {}
        if kind == "tracker":
            try:
                ro = load_module(ROOT / "Naming_Behaviors" / "run_overnight.py", "bench_overnight")
                if cam == ro.GROUP_TEST_CAMERA:
                    t, _ = ro.group_test_table(cfg)
                    variant_level["group_test_ids"] = int(pd.to_numeric(t["tonight"].iloc[:-1]).sum())
                    variant_level["group_test_groups"] = int(len(t) - 1)
            except Exception as e:  # noqa: BLE001
                variant_level["group_test_error"] = f"{type(e).__name__}: {e}"
        if kind == "rule" and batches:
            rv = review_scores(site, batches, cfg["site_dir"] / "rule_results", paths["behaviors"])
            for beh, sc in rv.items():
                for k, v in sc.items():
                    variant_level[f"{beh}_{k}"] = v
            rows.append({**base, "sample": "review: " + ", ".join(batches), **variant_level})
        area = study_area(site, cam)
        for name, folder, man, note in samples:
            if man is None:
                rows.append({**base, "sample": name, "note": note, **variant_level})
                continue
            pipe = rebuild_boxes(site, st, cfg, man, rdir / "boxes" / f"{stage}_{vname}" / name)
            sc = ccl.score_sample(folder, man, area, pipe=pipe)
            rows.append({**base, "sample": name, "sample_kind": man["who"], **variant_level, **ccl.flat_measures(sc)})
        if not rows:  # no samples listed: keep the variant-level results (group test)
            rows.append({**base, "sample": "", **variant_level})
        for r in rows:
            r["t_score_min"] = round((time.time() - ts) / 60, 2)
        check_live(live_before, ignore)
    for r in rows:
        r["t_total_min"] = round((time.time() - t0) / 60, 2)
    if not st.get("keep_scratch"):
        shutil.rmtree(vdir, ignore_errors=True)
    return rows


# ------------------------------------------------------------------ ranking
def _sum(df, col):
    return float(pd.to_numeric(df[col], errors="coerce").sum()) if (col in df and len(df)) else np.nan


def summarise(df, st):
    """One row per variant (stage rows only, samples with scores summed)."""
    out = []
    for v, g in df.groupby("variant", sort=False):
        scored = g[g.get("sample_kind").notna()] if "sample_kind" in g else g.iloc[0:0]
        r = {"variant": v, "settings": g.settings.iloc[0], "failed": g.failed.fillna("").iloc[0],
             "t_total_min": g.t_total_min.max()}
        for c in [c for c in g.columns if c.startswith("t_") and c.endswith("_min") and c != "t_total_min"]:
            r[c] = g[c].max()
        if st["kind"] == "tracker":
            for c in ("id_switches_strict", "merged_ids_strict", "id_switches_fair", "merged_ids_fair",
                      "people_never_matched_strict", "people_never_matched_fair", "missed_boxes_strict",
                      "missed_boxes_fair", "track_switches_strict", "pieces_per_person_mean_strict", "hand_people_strict"):
                r[c] = _sum(scored, c)
            alls = scored[scored.sample_kind == "all"] if len(scored) else scored
            r["false_boxes"] = _sum(alls, "extra_boxes_strict") if len(alls) else np.nan
            r["group_test_ids"] = g["group_test_ids"].dropna().iloc[0] if "group_test_ids" in g and g["group_test_ids"].notna().any() else np.nan
            r["switches_plus_merged"] = r["id_switches_strict"] + r["merged_ids_strict"]
            r["n_samples"] = len(scored)
        else:
            for c in [c for c in g.columns if c.endswith(("_errors", "_wrong", "_missed", "_right", "_answers", "_unmatched"))]:
                r[c] = g[c].dropna().iloc[0] if g[c].notna().any() else np.nan
            r["posture_flickers"] = _sum(scored, "posture_flickers_fair")
            r["posture_agreement"] = (pd.to_numeric(scored.get("agreement_fair"), errors="coerce").mean()
                                      if len(scored) and "agreement_fair" in scored else np.nan)
            r["n_samples"] = len(scored)
        out.append(r)
    return pd.DataFrame(out)


def target_behaviors(st):
    return sorted({k.split(".")[0] for k in st["vary"]})


def rank(S, st):
    """Adds eligible / why / rank. tracker: eligible = false boxes and group test no worse than baseline; then
    fewest id switches + merged ids, fewest missed people (fair), fewest missed boxes. rule: fewest errors on the
    varied behaviors (missed + wrong), ties -> fewer posture flickers."""
    S = S.copy()
    b = S[S.variant == "baseline"]
    if not len(b) or b.failed.iloc[0]:
        S["eligible"], S["why"], S["rank"] = False, "no baseline to compare with", np.nan
        return S
    b = b.iloc[0]
    why, elig = [], []
    for r in S.itertuples():
        w = []
        if r.failed:
            w.append("failed: " + r.failed)
        elif st["kind"] == "tracker":
            if np.isfinite(r.false_boxes) and np.isfinite(b.false_boxes) and r.false_boxes > b.false_boxes:
                w.append(f"more false boxes ({b.false_boxes:g} -> {r.false_boxes:g})")
            if np.isfinite(r.group_test_ids) and np.isfinite(b.group_test_ids) and r.group_test_ids > b.group_test_ids:
                w.append(f"group test worse ({b.group_test_ids:g} -> {r.group_test_ids:g} person_ids)")
            if not np.isfinite(r.group_test_ids):
                w.append("no group test result")
        if st["kind"] == "rule":
            if not np.isfinite(getattr(r, "errors_target", np.nan)):
                w.append("no review answers scored")
        why.append("; ".join(w))
        elig.append(not w)
    S["why"], S["eligible"] = why, elig
    if st["kind"] == "tracker":
        keys = ["switches_plus_merged", "people_never_matched_fair", "missed_boxes_strict"]
    else:
        keys = ["errors_target", "posture_flickers"]
    E = S[S.eligible].sort_values(keys, kind="stable")
    S["rank"] = np.nan
    S.loc[E.index, "rank"] = range(1, len(E) + 1)
    return S


def add_rule_targets(S, st):
    if st["kind"] != "rule":
        return S
    cols = [f"{b}_errors" for b in target_behaviors(st)]
    S["errors_target"] = S[[c for c in cols if c in S]].sum(axis=1, min_count=1) if any(c in S for c in cols) else np.nan
    return S


# ------------------------------------------------------------------ leaderboard
def fmt(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        return f"{int(v)}" if float(v).is_integer() else f"{v:.2f}"
    return str(v)


def settings_text(st, settings, defaults):
    s = json.loads(settings) if isinstance(settings, str) else settings
    if not s:
        return "current settings"
    return ", ".join(f"{k} {fmt(defaults.get(k))} -> {fmt(v)}" for k, v in s.items())


def table(rows, cols):
    L = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        L.append("| " + " | ".join(str(f(r)) for _, f in cols) + " |")
    return L


def before_after(b, r, col):
    bv, rv = b.get(col, np.nan), r.get(col, np.nan)
    if not np.isfinite(rv):
        return "-"
    return f"{fmt(bv)} -> {fmt(rv)}" if r["variant"] != "baseline" else fmt(rv)


def leaderboard(st, defaults, tune, confirm, notes):
    kind = st["kind"]
    L = [f"# Leaderboard: {st['name']}", "",
         f"Made {datetime.datetime.now():%Y-%m-%d %H:%M} by `Test/experiments/run_study.py`. Kind **{kind}**, "
         f"{st['camera']} {st['date']}. Varied: " + "; ".join(f"`{k}` in {v} (now {fmt(defaults.get(k))})"
                                                             for k, v in st["vary"].items()) + ".", "",
         "Nothing here changed the live pipeline: every variant ran on a scratch copy. A winner is promoted by hand "
         "(README.md, *Promote a winner*).", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    if tune is not None and len(tune):
        b = tune[tune.variant == "baseline"].iloc[0].to_dict() if (tune.variant == "baseline").any() else {}
        rows = [r for _, r in tune.sort_values(["rank", "variant"], na_position="last").iterrows()]
        rows = sorted(rows, key=lambda r: (r["variant"] != "baseline", r["rank"] if np.isfinite(r["rank"]) else 1e9))
        L += ["## Tune stage", "",
              f"Samples: {', '.join(st['tune_samples']) or 'none'}"
              + (f"; review batches: {', '.join(st['review_batches'])}" if kind == "rule" else "") + ". "
              "Each cell: baseline -> variant. Ranked among eligible variants (rank 1 = best).", ""]
        if kind == "tracker":
            cols = [("rank", lambda r: fmt(r["rank"])), ("variant", lambda r: r["variant"]),
                    ("settings", lambda r: settings_text(st, r["settings"], defaults)),
                    ("id switches + merged ids (strict)", lambda r: before_after(b, r, "switches_plus_merged")),
                    ("id switches strict / fair", lambda r: f"{fmt(r['id_switches_strict'])} / {fmt(r['id_switches_fair'])}"),
                    ("merged ids strict / fair", lambda r: f"{fmt(r['merged_ids_strict'])} / {fmt(r['merged_ids_fair'])}"),
                    ("missed people (fair)", lambda r: before_after(b, r, "people_never_matched_fair")),
                    ("missed people (strict)", lambda r: before_after(b, r, "people_never_matched_strict")),
                    ("missed boxes (strict)", lambda r: before_after(b, r, "missed_boxes_strict")),
                    ("false boxes", lambda r: before_after(b, r, "false_boxes")),
                    ("group test person_ids", lambda r: before_after(b, r, "group_test_ids")),
                    ("eligible", lambda r: "yes" if r["eligible"] else f"no: {r['why']}"),
                    ("minutes", lambda r: fmt(r["t_total_min"]))]
        else:
            beh = target_behaviors(st)
            cols = [("rank", lambda r: fmt(r["rank"])), ("variant", lambda r: r["variant"]),
                    ("settings", lambda r: settings_text(st, r["settings"], defaults)),
                    (f"errors ({', '.join(beh)})", lambda r: before_after(b, r, "errors_target"))]
            for x in beh:
                cols += [(f"{x} wrong", lambda r, x=x: before_after(b, r, f"{x}_wrong")),
                         (f"{x} missed", lambda r, x=x: before_after(b, r, f"{x}_missed")),
                         (f"{x} right", lambda r, x=x: before_after(b, r, f"{x}_right"))]
            others = sorted({c[:-7] for c in tune.columns if c.endswith("_errors")} - set(beh))
            for x in others:
                cols.append((f"{x} errors", lambda r, x=x: before_after(b, r, f"{x}_errors")))
            cols += [("posture flickers", lambda r: before_after(b, r, "posture_flickers")),
                     ("posture agreement", lambda r: before_after(b, r, "posture_agreement")),
                     ("eligible", lambda r: "yes" if r["eligible"] else f"no: {r['why']}"),
                     ("minutes", lambda r: fmt(r["t_total_min"]))]
        L += table(rows, cols) + [""]
        tcols = [c for c in tune.columns if c.startswith("t_") and c.endswith("_min") and c != "t_total_min"]
        L += ["### Minutes per step", ""] + table(rows, [("variant", lambda r: r["variant"])]
                                                  + [(c[2:-4], lambda r, c=c: fmt(r[c])) for c in tcols]
                                                  + [("total", lambda r: fmt(r["t_total_min"]))]) + [""]
    if confirm is not None:
        L += ["## Confirm stage", ""]
        if isinstance(confirm, str):
            L += [confirm, ""]
        else:
            b = confirm[confirm.variant == "baseline"].iloc[0].to_dict() if (confirm.variant == "baseline").any() else {}
            key = "switches_plus_merged" if kind == "tracker" else "errors_target"
            rows = [r for _, r in confirm.iterrows()]
            L += [f"Samples: {', '.join(st['confirm_samples']) or 'none'}"
                  + (f"; review batches: {', '.join(st['confirm_batches'])}" if kind == "rule" else "") + ".", ""]
            L += table(rows, [("variant", lambda r: r["variant"]), ("settings", lambda r: settings_text(st, r["settings"], defaults)),
                              ("score (lower is better)", lambda r: before_after(b, r, key)),
                              ("still beats baseline", lambda r: "-" if r["variant"] == "baseline" else
                               ("yes" if np.isfinite(r.get(key, np.nan)) and r[key] < b.get(key, np.nan) else
                                ("tie" if np.isfinite(r.get(key, np.nan)) and r[key] == b.get(key, np.nan) else "no"))),
                              ("minutes", lambda r: fmt(r["t_total_min"]))]) + [""]
    if tune is not None and len(tune) and (tune["rank"] >= 1).any():
        best = tune.sort_values("rank").iloc[0]
        s = json.loads(best.settings)
        L += ["## Settings to promote (rank 1 in the tune stage)", ""]
        if not s:
            L += ["Rank 1 is the current settings: nothing to promote.", ""]
        elif kind == "tracker":
            L += [f"Variant `{best.variant}`. In `Detection/processing/4.0_process_footage.py` SETTINGS, by hand:", "", "```python"]
            L += [f"{k} = {v!r}  # was {defaults.get(k)!r}" for k, v in s.items()] + ["```", "",
                  "Then re-run 4.0 (REUSE_DETECTIONS = True) -> 8.0 and the count check. Check the confirm stage first."]
        else:
            L += [f"Variant `{best.variant}`. Bring this to a Describing Behavior revision (a new rule version):", ""]
            L += [f"- `{k}`: {defaults.get(k)!r} -> {v!r}" for k, v in s.items()] + [""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ the study
def run(name, stage="tune", site="nycmancolumbuspark", only=None, ignore=(), say=print):
    st = load_study(name)
    if stage not in ("tune", "confirm", "both"):
        raise SystemExit("STAGE must be tune, confirm or both")
    rdir = RESULTS / name
    rdir.mkdir(parents=True, exist_ok=True)
    defaults = tracker_defaults(list(st["vary"])) if st["kind"] == "tracker" else rule_defaults(list(st["vary"]))
    vs = variants(st)
    for v, s in vs:
        if s and all(defaults.get(k) == x for k, x in s.items()):
            say(f"note: {v} {s} = the current settings (a repeat of the baseline: shows run-to-run noise)")
    if only:
        vs = [x for x in vs if x[0] in only]
    res_p = rdir / "results.csv"
    old = pd.read_csv(res_p) if res_p.exists() else pd.DataFrame()
    notes = []
    live = snapshot(ignore)
    say(f"study {name} ({st['kind']}), stage {stage}: {len(vs)} variants; live files watched: {len(live)}")
    tune_S = confirm_S = None
    if stage in ("tune", "both"):
        samples = sample_folders(site, st, st["tune_samples"])
        for n, _, m, note in samples:
            if m is None:
                notes.append(f"tune sample `{n}`: {note}: skipped")
        rows = []
        for v, s in vs:
            say(f"[tune] {v} {s or '(current settings)'}")
            rows += run_variant(site, st, "tune", v, s, samples, st["review_batches"], live, ignore, say)
            new = pd.DataFrame(rows)
            keep = old[~((old.get("stage") == "tune") & old.get("variant").isin(new.variant))] if len(old) else old
            pd.concat([keep, new], ignore_index=True).to_csv(res_p, index=False)
        old = pd.read_csv(res_p)
    if len(old) and (old.stage == "tune").any():
        tune_S = rank(add_rule_targets(summarise(old[old.stage == "tune"], st), st), st)
        tune_S.to_csv(rdir / "summary_tune.csv", index=False)
    if stage in ("confirm", "both"):
        samples = sample_folders(site, st, st["confirm_samples"])
        for n, _, m, note in samples:
            if m is None:
                notes.append(f"confirm sample `{n}`: {note}: skipped")
        has_answers = any(m is not None for _, _, m, _ in samples) or (st["kind"] == "rule" and st["confirm_batches"])
        if tune_S is None:
            confirm_S = "No tune results yet: run STAGE tune first."
        elif not has_answers:
            confirm_S = ("Not run: none of the confirm samples is labelled yet"
                         + (" and no confirm review batches are listed" if st["kind"] == "rule" else "") + ".")
        else:
            top = tune_S[tune_S["rank"] >= 1].sort_values("rank").head(st["top_n"])
            todo = [("baseline", {})] + [(r.variant, json.loads(r.settings)) for r in top.itertuples() if r.variant != "baseline"]
            rows = []
            for v, s in todo:
                say(f"[confirm] {v} {s or '(current settings)'}")
                rows += run_variant(site, st, "confirm", v, s, samples, st["confirm_batches"], live, ignore, say)
            new = pd.DataFrame(rows)
            old = pd.read_csv(res_p) if res_p.exists() else pd.DataFrame()
            keep = old[old.stage != "confirm"] if len(old) else old
            pd.concat([keep, new], ignore_index=True).to_csv(res_p, index=False)
            confirm_S = add_rule_targets(summarise(new, st), st)
            if st["kind"] == "rule" and "errors_target" not in confirm_S:
                confirm_S["errors_target"] = np.nan
    lb = rdir / "leaderboard.md"
    lb.write_text(leaderboard(st, defaults, tune_S, confirm_S, notes))
    n = check_live(live, ignore)
    say(f"live files unchanged ({n} checked). Leaderboard: {lb}")
    return lb
