"""Stage 3 overnight run (detection + stitching test): C2 + ends file -> 5.0 -> 7.0-7.3 (new linker) -> 8.0.

HOW TO USE: Terminal-free: `caffeinate -i python3 stage3_runner.py` (the agent starts it; battery_guard.sh watches it).
Resumable: every finished unit (a clip's 4.0, a clip's 5.0, the step 3 check, each camera step) is recorded in
Outputs/stage3/state.json and skipped on a rerun. Progress goes to Outputs/RUN_STATUS.md after every unit.

Order (time short -> cam02c and cam01c through 8.0 come first; nothing optional is in this runner):
  1. cam02c, all clips: 4.0 (REUSE_DETECTIONS False, REDO, CONF 0.15, ENDS_FILE) -> 5.0, in batches of BATCH clips
     (a failed batch is redone one clip at a time; a failed clip is logged, skipped, retried once at the end)
  2. step 3 c/d on cam02c clips 182-215 -> Outputs/stage3_esp32_check.md, the chosen variant
  3. cam01c, all 9 chapters: the same, one chapter per batch
  4. retry once every clip that failed
  5. 7.0-7.3 cam02c (chosen variant) and cam01c (L7 + mask/R: chapters, signature R)
  6. 8.0 (CAMERAS None, DATES None)
  7. the morning report: Outputs/stage3_overnight_report.md
Each script runs in its own process with its SETTINGS overridden (Naming_Behaviors/run_overnight.py's launcher);
no script file is changed by this runner. Before a clip's re-detection its old _hue.csv.gz is removed (4.0 keeps an
existing hue file when ARCHIVE_PREVIOUS is False, which would no longer match the new detections); the backup is in
_backup_2026-12-14_pre_stage3/.
"""
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402

SITE = "nycmancolumbuspark"
OUT = HERE / "Outputs"
ST = OUT / "stage3"
STATE = ST / "state.json"
LOGF = ST / "run.log"
STATUS = OUT / "RUN_STATUS.md"
BACKUP = ROOT / "_backup_2026-12-14_pre_stage3"
BATCH = {"cam02c": 15, "cam01c": 1}
TEST_CLIPS = [f"{SITE}_20261202_cam02c_{n}" for n in range(182, 216)]
DET = {"REUSE_DETECTIONS": False, "REDO": True, "CONF": 0.15, "ENDS_FILE": True, "KEEP_AWAKE": False,
       "ARCHIVE_PREVIOUS": False}
CAM01C_70 = {"LINK_MODE": "chapters", "LINK_SIGNATURE": "R"}
BATTERY_MIN = 10
STEP_TIMEOUT_H = 3.0
STEPS = {
    "4.0": ROOT / "Detection" / "processing" / "4.0_process_footage.py",
    "5.0": ROOT / "Detection" / "features" / "5.0_features.py",
    "7.0": ROOT / "Naming_Behaviors" / "7.0_assemble_day_and_references.py",
    "7.1": ROOT / "Naming_Behaviors" / "7.1_apply_rules.py",
    "7.2": ROOT / "Naming_Behaviors" / "7.2_build_route_map.py",
    "7.3": ROOT / "Naming_Behaviors" / "7.3_layered_behaviors.py",
    "8.0": ROOT / "Naming_Behaviors" / "8.0_build_report_tables.py",
}
LAUNCHER = r"""
import importlib.util, json, sys
path, over = sys.argv[1], json.loads(sys.argv[2])
sys.argv = [path]
spec = importlib.util.spec_from_file_location("stage3_step", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for k, v in over.items():
    if not hasattr(m, k):
        raise SystemExit(f"{path}: no setting {k}")
    setattr(m, k, v)
r = m.main()
"""


def now():
    return datetime.datetime.now()


def log(msg):
    ST.mkdir(parents=True, exist_ok=True)
    line = f"[{now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGF, "a") as fh:
        fh.write(line + "\n")


def load_state():
    if STATE.exists():
        return json.load(open(STATE))
    return {"started": now().isoformat(timespec="seconds"), "done": {}, "failed": {}, "times": {}, "notes": [],
            "variant": None}


def save_state(S):
    tmp = Path(str(STATE) + ".tmp")
    json.dump(S, open(tmp, "w"), indent=1)
    tmp.replace(STATE)


def battery():
    try:
        b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
        pct = int(re.search(r"(\d+)%", b).group(1))
        return pct, "discharging" in b
    except Exception:
        return None, None


def write_status(S, why="running", left=None):
    pct, dis = battery()
    done = S["done"]
    lines = ["# Run status: stage 3 overnight", "",
             f"**{why}** at {now():%Y-%m-%d %H:%M}, battery {pct if pct is not None else '?'}%"
             f"{' (discharging)' if dis else ''}.", "",
             "## Finished", ""]
    by = {}
    for k in done:
        step, cam = k.split("|")[0], k.split("|")[1]
        by.setdefault((step, cam), 0)
        by[(step, cam)] += 1
    lines += [f"- {s} {c}: {n} unit(s)" for (s, c), n in sorted(by.items())] or ["- nothing yet"]
    lines += ["", "## Failed / skipped (retried once at the end)", ""]
    lines += [f"- {k}: {v}" for k, v in S["failed"].items()] or ["- none"]
    if S.get("variant"):
        lines += ["", f"Step 3 chosen variant (cam02c): **{S['variant']}** (Outputs/stage3_esp32_check.md)"]
    if left:
        lines += ["", "## Left", ""] + [f"- {x}" for x in left]
    lines += ["", "## Notes", ""] + ([f"- {n}" for n in S["notes"]] or ["- none"])
    lines += ["", "## Resume", "", "    cd Test/detection_stitching_test && caffeinate -i python3 stage3_runner.py",
              "    (finished units are skipped; battery_guard.sh <pid> to watch it)", "",
              "## Decisions waiting for Zach", "", "- see Outputs/stage3_overnight_report.md once written"]
    tmp = Path(str(STATUS) + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(STATUS)


def guard(S):
    pct, dis = battery()
    if pct is None:
        if "battery guard could not read the battery" not in S["notes"]:
            S["notes"].append("battery guard could not read the battery")
        return
    if dis and pct <= BATTERY_MIN:
        write_status(S, f"Stopped by the battery guard ({pct}%, discharging)")
        save_state(S)
        log(f"battery {pct}% discharging: stopping cleanly")
        sys.exit(0)


def run_step(key, settings, label):
    """One script in its own process. Returns (ok, minutes, error tail)."""
    over = {"SITE": SITE, **settings}
    log(f"---- {label}: start {json.dumps(settings)[:300]}")
    t0 = time.time()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, "-c", LAUNCHER, str(STEPS[key]), json.dumps(over)], cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    killed = []
    timer = threading.Timer(STEP_TIMEOUT_H * 3600, lambda: (killed.append(True), proc.kill()))
    timer.start()
    tail = []
    with open(ST / "steps.log", "a", buffering=1) as fh:
        for line in proc.stdout:
            line = line.rstrip("\n").split("\r")[-1]
            fh.write(f"    [{label}] {line}\n")
            tail = (tail + [line])[-12:]
    code = proc.wait()
    timer.cancel()
    mins = round((time.time() - t0) / 60, 2)
    err = "" if code == 0 else ("timed out" if killed else " / ".join(x.strip() for x in tail[-4:] if x.strip())[:400])
    log(f"---- {label}: {'ok' if code == 0 else 'FAILED'} ({mins} min){': ' + err if err else ''}")
    return code == 0, mins, err


def clip_ids(cam):
    m = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", dtype=str, keep_default_na=False)
    m = m[(m.site_id == SITE) & (m.camera_position_id == cam)]
    return sorted(m.clip_id)


def det_ok(cfg, c, t_start):
    t = cfg["detections_dir"] / f"{c}_tracks.csv"
    e = cfg["detections_dir"] / f"{c}_ends.csv.gz"
    return t.exists() and e.exists() and t.stat().st_mtime >= t_start and e.stat().st_mtime >= t_start


def feat_ok(cfg, c, t_start):
    f = cfg["features_dir"] / f"{c}_features_frames.csv"
    return f.exists() and f.stat().st_mtime >= t_start


def restore_hue(cfg, cam, c):
    b = BACKUP / "Data" / "Sites" / SITE / cam / "detections" / f"{c}_hue.csv.gz"
    d = cfg["detections_dir"] / f"{c}_hue.csv.gz"
    if b.exists() and not d.exists():
        import shutil
        shutil.copy2(b, d)


def process_clips(S, cam, clips, retry=False):
    """4.0 (C2 + ends) then 5.0 for each clip not done yet, in batches; failures logged and skipped."""
    cfg = load_config(SITE, cam)
    todo = [c for c in clips if f"5.0|{cam}|{c}" not in S["done"]]
    if retry:
        todo = [c for c in todo if f"{cam}|{c}" in S["failed"]]
    n = BATCH[cam]
    for i in range(0, len(todo), n):
        guard(S)
        batch = todo[i:i + n]
        need_det = [c for c in batch if f"4.0|{cam}|{c}" not in S["done"]]
        if need_det:
            for c in need_det:  # 4.0 keeps an existing hue file on re-detection: remove it (backed up)
                h = cfg["detections_dir"] / f"{c}_hue.csv.gz"
                if h.exists():
                    h.unlink()
            t0 = time.time()
            ok, mins, err = run_step("4.0", {"CAMERA": cam, "CLIPS": need_det, **DET},
                                     f"4.0 {cam} {need_det[0][-4:]}..{need_det[-1][-4:]} ({len(need_det)})")
            good = [c for c in need_det if det_ok(cfg, c, t0)]
            if not ok and len(need_det) > 1:  # the batch failed: one clip at a time for the rest
                for c in [c for c in need_det if c not in good]:
                    t1 = time.time()
                    ok1, m1, e1 = run_step("4.0", {"CAMERA": cam, "CLIPS": [c], **DET}, f"4.0 {cam} {c[-4:]}")
                    if det_ok(cfg, c, t1):
                        good.append(c)
                    else:
                        S["failed"][f"{cam}|{c}"] = f"4.0: {e1}"
                        restore_hue(cfg, cam, c)
            for c in need_det:
                if c in good:
                    S["done"][f"4.0|{cam}|{c}"] = now().isoformat(timespec="seconds")
                    S["failed"].pop(f"{cam}|{c}", None)
                elif f"{cam}|{c}" not in S["failed"]:
                    S["failed"][f"{cam}|{c}"] = f"4.0: {err or 'no new tracks / ends file'}"
                    restore_hue(cfg, cam, c)
            S["times"].setdefault(f"4.0|{cam}", 0.0)
            S["times"][f"4.0|{cam}"] += mins
            save_state(S)
            write_status(S)
        need_f = [c for c in batch if f"4.0|{cam}|{c}" in S["done"] and f"5.0|{cam}|{c}" not in S["done"]]
        if need_f:
            t0 = time.time()
            ok, mins, err = run_step("5.0", {"CAMERA": cam, "CLIPS": need_f, "KEEP_AWAKE": False},
                                     f"5.0 {cam} {need_f[0][-4:]}..{need_f[-1][-4:]} ({len(need_f)})")
            good = [c for c in need_f if feat_ok(cfg, c, t0)]
            if not ok and len(need_f) > 1:
                for c in [c for c in need_f if c not in good]:
                    t1 = time.time()
                    ok1, m1, e1 = run_step("5.0", {"CAMERA": cam, "CLIPS": [c], "KEEP_AWAKE": False}, f"5.0 {cam} {c[-4:]}")
                    if feat_ok(cfg, c, t1):
                        good.append(c)
                    else:
                        S["failed"][f"{cam}|{c}"] = f"5.0: {e1}"
            for c in need_f:
                if c in good:
                    S["done"][f"5.0|{cam}|{c}"] = now().isoformat(timespec="seconds")
                    S["failed"].pop(f"{cam}|{c}", None)
                elif f"{cam}|{c}" not in S["failed"]:
                    S["failed"][f"{cam}|{c}"] = f"5.0: {err or 'no new features file'}"
            S["times"].setdefault(f"5.0|{cam}", 0.0)
            S["times"][f"5.0|{cam}"] += mins
            save_state(S)
            write_status(S)


def step3(S):
    if S.get("variant"):
        return
    import stage3_lib as L3

    cfg = load_config(SITE, "cam02c")
    ready = [c for c in TEST_CLIPS if f"5.0|cam02c|{c}" in S["done"]]
    if len(ready) < len(TEST_CLIPS) * 0.8:
        S["notes"].append(f"step 3: only {len(ready)} of {len(TEST_CLIPS)} test clips processed; check run on those")
    t0 = time.time()
    try:
        T, chosen, D = L3.esp32_check(ready, log=log)
        T.to_csv(ST / "stage3_esp32_check_table.csv", index=False)
        if len(D):
            D.to_csv(ST / "stage3_esp32_links.csv", index=False)
        L3.write_check(T, chosen, D, ready, OUT / "stage3_esp32_check.md", log=log)
        S["variant"] = chosen
    except Exception as e:
        S["notes"].append(f"step 3 check FAILED ({type(e).__name__}: {e}); cam02c falls back to variant iv (no linking "
                          "across pauses)")
        log(traceback.format_exc())
        S["variant"] = "iv"
    S["times"]["step3"] = round((time.time() - t0) / 60, 2)
    S["done"]["step3|cam02c|check"] = now().isoformat(timespec="seconds")
    save_state(S)
    write_status(S)


def camera_steps(S, cam, s70):
    for key, st in (("7.0", {"CAMERA": cam, **s70}), ("7.1", {"CAMERA": cam, "DATES": "all"}), ("7.2", {"CAMERA": cam}),
                    ("7.3", {"CAMERA": cam, "DATES": "all"})):
        k = f"{key}|{cam}|camera"
        if k in S["done"]:
            continue
        guard(S)
        ok, mins, err = run_step(key, st, f"{key} {cam}")
        S["times"][k] = mins
        if ok:
            S["done"][k] = now().isoformat(timespec="seconds")
            S["failed"].pop(k, None)
        else:
            S["failed"][k] = err
        save_state(S)
        write_status(S)


def main():
    S = load_state()
    log(f"==== stage 3 runner start (resume: {len(S['done'])} units done)")
    write_status(S)
    try:
        process_clips(S, "cam02c", clip_ids("cam02c"))
        step3(S)
        process_clips(S, "cam01c", clip_ids("cam01c"))
        for cam in ("cam02c", "cam01c"):  # retry each failed clip once
            if any(k.startswith(f"{cam}|") for k in S["failed"]) and f"retried|{cam}|clips" not in S["done"]:
                S["done"][f"retried|{cam}|clips"] = now().isoformat(timespec="seconds")
                process_clips(S, cam, clip_ids(cam), retry=True)
        import stage3_lib as L3

        camera_steps(S, "cam02c", L3.VARIANTS[S["variant"] or "iv"])
        camera_steps(S, "cam01c", CAM01C_70)
        for k in [k for k in list(S["failed"]) if k.startswith(("7.", "8."))]:  # retry camera steps once
            if f"retried|{k}" in S["done"]:
                continue
            S["done"][f"retried|{k}"] = now().isoformat(timespec="seconds")
            S["done"].pop(k, None)
            step, cam = k.split("|")[0], k.split("|")[1]
            camera_steps(S, cam, L3.VARIANTS[S["variant"] or "iv"] if cam == "cam02c" else CAM01C_70)
        if "8.0|all|tables" not in S["done"]:
            guard(S)
            ok, mins, err = run_step("8.0", {"DATES": None, "CAMERAS": None}, "8.0 all")
            S["times"]["8.0|all|tables"] = mins
            if not ok:
                ok, mins, err = run_step("8.0", {"DATES": None, "CAMERAS": None}, "8.0 all (retry)")
            if ok:
                S["done"]["8.0|all|tables"] = now().isoformat(timespec="seconds")
            else:
                S["failed"]["8.0|all|tables"] = err
            save_state(S)
        import stage3_report

        stage3_report.write(S, log)
        S["finished"] = now().isoformat(timespec="seconds")
        save_state(S)
        write_status(S, "Finished")
    except SystemExit:
        raise
    except Exception as e:
        S["notes"].append(f"runner error: {type(e).__name__}: {e}")
        log(traceback.format_exc())
        save_state(S)
        write_status(S, f"Stopped by an error in the runner ({type(e).__name__}: {e})")
        raise


if __name__ == "__main__":
    main()
