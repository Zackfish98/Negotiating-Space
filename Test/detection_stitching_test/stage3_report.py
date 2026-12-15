"""Morning report of the stage 3 overnight run: Outputs/stage3_overnight_report.md (called by stage3_runner.py; can
also be run on its own: python3 stage3_report.py)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import stage3_lib as L3  # noqa: E402

SITE = "nycmancolumbuspark"
OUT = HERE / "Outputs"
ST = OUT / "stage3"
SITE_DIR = ROOT / "Data" / "Sites" / SITE
BK = ROOT / "_backup_2026-12-14_pre_stage3" / "Data" / "Sites" / SITE
DAY = "nycmancolumbuspark_20261202"


def step_timings():
    """ms per processed frame (4.0 detection) and s per track end, per camera, from the step logs."""
    p = ST / "steps.log"
    rows = []
    if not p.exists():
        return pd.DataFrame()
    cam = None
    for line in open(p):
        m = re.match(r"\s+\[(4\.0) (cam\d+\w)", line)
        if m:
            cam = m.group(2)
        r = re.search(r"Run time: ([\d.]+) min \(([\d.]+) s per processed frame for detection\)", line)
        if r and cam:
            rows.append({"camera": cam, "kind": "detect", "minutes": float(r.group(1)), "s_per_frame": float(r.group(2))})
        e = re.search(r"Track ends: (\d+) ends .* in (\d+) s \(([\d.]+) s per end\)", line)
        if e and cam:
            rows.append({"camera": cam, "kind": "ends", "ends": int(e.group(1)), "seconds": float(e.group(2)),
                         "s_per_end": float(e.group(3))})
    return pd.DataFrame(rows)


def footprint_people(mv, cam_a="cam02c", cam_b="cam01c"):
    """cam_b people seen inside cam_a's footprint (its positions' 2-98% box) during cam_a's recorded seconds, vs cam_a's
    people in the same table."""
    a, b = mv[mv.camera == cam_a], mv[mv.camera == cam_b]
    if not len(a) or not len(b):
        return {}
    x0, x1 = a.x.quantile([.02, .98])
    y0, y1 = a.y.quantile([.02, .98])
    secs = set(a.t_s.round().astype(int))
    bb = b[b.t_s.round().astype(int).isin(secs) & b.x.between(x0, x1) & b.y.between(y0, y1)]
    aa = a[a.x.between(x0, x1) & a.y.between(y0, y1)]
    return {f"{cam_a} people (counted, in its footprint)": int(aa[aa.counted == True].person_id.nunique()),  # noqa: E712
            f"{cam_b} people there at the same seconds": int(bb[bb.counted == True].person_id.nunique())}  # noqa: E712


def write(S, log=print):
    L = [f"# Stage 3 overnight report ({S.get('started', '')[:10]})", ""]
    L += ["Detection C2 (yolov8m-pose, conf 0.15, native, no tiles / TTA) + per-track-end colour file (shoulder/R, "
          "mask/R from yolov8m-seg on one crop per end) -> 5.0 -> 7.0-7.3 -> 8.0. cam01c linked with L7 + mask/R (chapters); "
          f"cam02c with step 3's variant **{S.get('variant')}** ({L3.VARIANT_TEXT.get(S.get('variant') or 'iv', '')}). "
          "Everything before the run is in `_backup_2026-12-14_pre_stage3/`. Nothing committed.", ""]
    # run times
    L += ["## Run times", ""]
    T = pd.DataFrame([{"unit": k, "minutes": v} for k, v in S.get("times", {}).items()])
    L += [L3.md(T, 1), ""]
    tm = step_timings()
    if len(tm):
        g = []
        for cam, x in tm.groupby("camera"):
            d, e = x[x.kind == "detect"], x[x.kind == "ends"]
            g.append({"camera": cam, "4.0 runs": len(d), "s per processed frame (detection)": d.s_per_frame.median(),
                      "4.0 minutes": d.minutes.sum(), "ends": int(e.ends.sum()) if len(e) else 0,
                      "s per end": e.s_per_end.median() if len(e) else np.nan})
        L += [L3.md(pd.DataFrame(g), 3), ""]
    L += [f"Started {S.get('started')}, finished {S.get('finished', 'not finished')}.", ""]
    # step 3
    chk = OUT / "stage3_esp32_check.md"
    L += ["## Step 3: ESP32 linking check", ""]
    L += [chk.read_text().split("\n", 1)[1] if chk.exists() else "(not written)", ""]
    extra = ST / "notes_extra.md"
    if extra.exists():
        L += [extra.read_text(), ""]
    # people before / after
    L += ["## People before and after (day tables, 7.0)", ""]
    rows = []
    for cam in ("cam02c", "cam01c"):
        pc = L3.people_compare(BK / "rule_results" / "day" / f"{DAY}_{cam}_day.csv",
                               SITE_DIR / "rule_results" / "day" / f"{DAY}_{cam}_day.csv")
        rows.append({"camera": cam, **{f"{k} {t}": v for t in ("before", "after") for k, v in pc[t].items()}})
    L += [L3.md(pd.DataFrame(rows)), ""]
    mvb, mva = BK / "reports" / "tables" / "movement.csv.gz", SITE_DIR / "reports" / "tables" / "movement.csv.gz"
    fp = []
    for tag, p in (("before", mvb), ("after", mva)):
        if p.exists():
            fp.append({"tables": tag, **footprint_people(pd.read_csv(p))})
    L += ["Same benches, same times: cam02c's counted people inside its footprint vs cam01c's counted people inside "
          "that footprint during the same recorded seconds. cam01c films without breaks, so its count is the reference: "
          "cam02c far above it = people split at every pause.", "", L3.md(pd.DataFrame(fp)), ""]
    # sitting
    L += ["## Sitting durations: cam02c vs cam01c at the same bench (within 1 m) and time", ""]
    srows = []
    for tag, p in (("before", BK / "reports" / "tables" / "instances.csv"), ("after", SITE_DIR / "reports" / "tables" / "instances.csv")):
        if p.exists():
            try:
                D, s = L3.sitting_compare(p)
                srows.append({"tables": tag, **s})
            except Exception as e:
                srows.append({"tables": tag, "error": f"{type(e).__name__}: {e}"})
    L += [L3.md(pd.DataFrame(srows), 2), "",
          "cam02c records ~11 s of every 32 s, so a cam02c sitting episode can never be longer than its linked clips "
          "allow; a ratio near the share of time recorded (~0.34) is what unlinked clips give.", ""]
    # long links
    L += ["## Long-link check sheet (cam02c, links over 10 s)", ""]
    ll = sorted(SITE_DIR.glob("cam02c/checks/long_links_*/checklist.csv"))
    if ll:
        c = pd.read_csv(ll[-1])
        L += [f"`{ll[-1].parent.relative_to(ROOT)}/`: {len(c)} links listed in checklist.csv (fill in 'correct (y/n)'), "
              "torso crops side by side in long_links_sheet.png (git-ignored: shows people).", ""]
    else:
        L += ["(none written: no links over 10 s, or 7.0 did not run in gapped mode)", ""]
    # cam01a / b rows
    L += ["## cam01a / cam01b rows in 8.0's tables (must not change)", ""]
    rr = []
    for name in ("instances.csv", "movement.csv.gz", "presence.csv", "coverage.csv", "paths.csv.gz"):
        a, b = BK / "reports" / "tables" / name, SITE_DIR / "reports" / "tables" / name
        if a.exists() and b.exists():
            try:
                for cam, (na, nb, same) in L3.rows_unchanged(a, b).items():
                    rr.append({"table": name, "camera": cam, "rows before": na, "rows after": nb, "identical": same})
            except Exception as e:
                rr.append({"table": name, "camera": "", "rows before": "", "rows after": "", "identical": f"check failed: {e}"})
    L += [L3.md(pd.DataFrame(rr)), ""]
    # unexpected
    L += ["## Anything unexpected", ""]
    L += [f"- {n}" for n in S.get("notes", [])] or ["- none noted by the runner"]
    if S.get("failed"):
        L += ["", "Failed / skipped units:", ""] + [f"- {k}: {v}" for k, v in S["failed"].items()]
    L += ["", "Found while building (not changed, for Zach):",
          "- 4.0 with REUSE_DETECTIONS = False and ARCHIVE_PREVIOUS = False keeps an existing <clip>_hue.csv.gz, which "
          "then no longer matches the new detections (the runner removed each clip's old hue file first).",
          "- The ESP32 files hold portrait 1024x1280 frames with a -90 display rotation; 1.3 decodes them upright "
          "(1280x1024), as Rachel's run did."]
    tmp = OUT / "stage3_overnight_report.md.tmp"
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(OUT / "stage3_overnight_report.md")
    log(f"wrote {OUT / 'stage3_overnight_report.md'}")


if __name__ == "__main__":
    write(json.load(open(ST / "state.json")))
