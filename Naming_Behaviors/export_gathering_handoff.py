"""Export Gathering handoff data: per-person ground positions of every clip of a day, as numbers
only, for a teammate who builds Gathering (7.4) without the footage drive.

HOW TO USE: set SITE, CAMERA and DATE in SETTINGS below, then press Run (play button).
No Terminal input. Run after 7.0 and 7.1 (again whenever 4.0 / 5.0 / 7.0 are rerun).

What goes out: no images, no video, no appearance (hue) data. Positions, speeds, facing and the
first seven pose keypoints (nose, eyes, ears, shoulders: image pixels) per person per processed frame.
Two ground positions, as in 5.0: position_x/y (5.0's best point; blank exactly when position_source
is "none"; what speed, sx/sy and uncertainty_m describe) and ground_x/y (4.0's box-bottom point, kept
for comparison).

READS   Data/Sites/<SITE>/rule_results/day/<site>_<date>_<camera>_day.csv   (7.0: person_id per clip + track)
        <CAMERA>/features/<clip_id>_features_frames.csv                     (5.0)
        <CAMERA>/detections/<clip_id>_tracks.csv                            (4.0: process_fps only)
        rule_results/<site>_<date>_<camera>_sitting_v*_episodes.csv, _standing_v*_episodes.csv (7.1; newest version)
WRITES  Data/Sites/<SITE>/<CAMERA>/handoff/gathering/   (committed to the repo; see COMMIT_NOTES.md)
        <clip_id>_frames.csv.gz   one row per person per processed frame, blank positions kept
        <copied 7.1 episodes CSVs, same names>
        handoff.json              site, camera, date, fps, clips (clock range, rows, people), columns
        export_report.txt         what was written, file sizes, anything dropped
Every file must stay under 50 MB (GitHub warns at 50 MB and refuses over 100 MB): if a clip's file
is over, it is rewritten without the kp columns, and the report says so.
Behaviors/Gathering/HANDOFF.md explains the columns.
"""
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402
import day_assembly as da  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
DATE = "2026-12-02"  # one recorded date of this camera position (7.0's day table)
EPISODES = ["sitting", "standing"]  # 7.1 episode files copied alongside (newest version of each)
MAX_MB = 50.0  # per file
# ===========================================================================

BASE_COLUMNS = ["track_id", "frame", "t_s", "position_x", "position_y", "ground_x", "ground_y", "sx", "sy", "speed", "in_stop", "moving",
                "facing_x", "facing_y", "position_source", "uncertainty_m", "in_study_area", "legs_hidden", "cut_off"]
KP_COLUMNS = [f"kp{i}_{a}" for i in range(7) for a in ("x", "y", "c")]
ORDER = ["person_id", "clip_id", "track_id", "frame", "t_s", "clock_s", "clock"] + BASE_COLUMNS[3:]
ROUND = {"t_s": 3, "position_x": 3, "position_y": 3, "ground_x": 3, "ground_y": 3, "sx": 3, "sy": 3, "speed": 3, "facing_x": 3, "facing_y": 3,
         "uncertainty_m": 3, **{c: (1 if c[-1] in "xy" else 3) for c in KP_COLUMNS}}


def handoff_dir(cfg):
    return cfg["calib_dir"] / "handoff" / "gathering"


def newest_episodes(cfg, date, behavior):
    rr = cfg["site_dir"] / "rule_results"
    pat = re.compile(rf"^{re.escape(da.day_tag(cfg, date))}_{behavior}_v(\d+)_episodes\.csv$")
    found = sorted(((int(m.group(1)), p) for p in rr.glob("*.csv") if (m := pat.match(p.name))))
    return found[-1][1] if found else None


def write(df, path):
    df.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 9, "mtime": 0})
    return path.stat().st_size / 1e6


def main():
    cfg = load_config(SITE, CAMERA)
    day = da.load_day_table(cfg, DATE)  # stops with "run 7.0 first" if missing
    clocks = da.clip_clock(cfg)
    out = handoff_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    L = [f"Gathering handoff export: {da.day_tag(cfg, DATE)}  ({datetime.date.today().isoformat()})", ""]
    meta = {"site": SITE, "camera": CAMERA, "date": DATE, "fps": None,
            "coordinates": "local metres, origin = point A, +x toward point B, right-handed (same frame as "
                           f"Data/Sites/{SITE}/{CAMERA}/study_area_ground.geojson)",
            "clips": [], "episodes": [], "columns": None}
    for clip_id in sorted(day["clip_id"].unique()):
        fps = da.process_fps(cfg, clip_id)
        meta["fps"] = meta["fps"] or fps
        if fps != meta["fps"]:
            L.append(f"[warning] {clip_id}: process_fps {fps} differs from {meta['fps']}")
        f, n_drop = da.clip_person_frames(cfg, day, clip_id, BASE_COLUMNS + KP_COLUMNS, clocks)
        f = f[ORDER + KP_COLUMNS].round({k: v for k, v in ROUND.items() if k in f})
        path = out / f"{clip_id}_frames.csv.gz"
        mb = write(f, path)
        kp = True
        if mb >= MAX_MB:
            mb, kp = write(f.drop(columns=KP_COLUMNS), path), False
        if mb >= MAX_MB:
            raise SystemExit(f"{path.name} is {mb:.1f} MB without keypoints: still over {MAX_MB} MB, split it")
        meta["clips"].append({"clip_id": clip_id, "file": path.name, "rows": len(f), "people": int(f["person_id"].nunique()),
                              "clock_start": da.clock(f["clock_s"].min()) if len(f) else None,
                              "clock_end": da.clock(f["clock_s"].max()) if len(f) else None,
                              "clock_s_min": float(f["clock_s"].min()), "clock_s_max": float(f["clock_s"].max()),
                              "blank_position_rows": int(f["position_x"].isna().sum()), "keypoints": kp, "mb": round(mb, 2)})
        L.append(f"{path.name}: {len(f)} rows, {f['person_id'].nunique()} people, {mb:.1f} MB"
                 f"{'' if kp else ' (kp columns dropped: over the limit)'}"
                 f"{f'; {n_drop} rows of tracks not in the day table dropped' if n_drop else ''}")
        meta["columns"] = meta["columns"] or list(f.columns)
    for b in EPISODES:
        p = newest_episodes(cfg, DATE, b)
        if p is None:
            L.append(f"[warning] no 7.1 {b} episodes for {DATE}: not copied")
            continue
        shutil.copy2(p, out / p.name)
        mb = (out / p.name).stat().st_size / 1e6
        if mb >= MAX_MB:
            raise SystemExit(f"{p.name} is {mb:.1f} MB: over {MAX_MB} MB")
        meta["episodes"].append(p.name)
        L.append(f"{p.name}: copied, {mb:.1f} MB")
    (out / "handoff.json").write_text(json.dumps(meta, indent=1) + "\n")
    L += ["", f"Every file under {MAX_MB:g} MB. Written to {out.relative_to(ROOT)}"]
    (out / "export_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
