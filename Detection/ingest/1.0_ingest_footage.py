#!/usr/bin/env python3
"""1.0 Ingest footage: rename, file and log new raw footage.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
    1. Copy the camera's files into ingest_root (paths.yaml; or set INCOMING).
    2. Run with DRY_RUN = True and read the plan it prints (check the dates and times).
    3. Set DRY_RUN = False and run again to move the files and write the manifest rows.

Takes the videos in the incoming folder, groups GoPro chapters into recordings, renames
each chapter and moves it to

    raw_video/{site}/{YYYYMMDD}/{camera}/{site}_{YYYYMMDD}_{camera}_{NN}{cc}.mp4
    NN = recording number (01, 02 ...) in start-time order for that site/date/camera
    cc = chapter letters (aa, ab ... zz)

READS   ingest_root from Data/Data_Config/paths.yaml (or INCOMING; fallback <footage_root>/_incoming),
        Data/footage_manifest.csv
WRITES  the clips, filed under <footage_root>/raw_video/ ; one manifest row per chapter
        (date, times, duration, fps, resolution, device). GoPro .LRV previews and .THM
        thumbnails are deleted once their MP4 is filed (KEEP_PROXIES = True keeps them); an .LRV
        with no matching MP4 is never deleted; .WAV audio files are left in place.
        Emptied subfolders of the incoming folder (e.g. 100GOPRO/) are removed, so it is left blank.
        Copied files keep working: "Copy of GOPR0139.MP4" or "GX010139 copy.MP4" still group as chapters.

If the camera clock was never set, it stops: set START to the real date (and time).
Requires ffprobe (comes with ffmpeg: brew install ffmpeg). PyYAML is optional.
"""

import types
import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

# ===================== SETTINGS: edit, then press Run =====================
SITE = (
    "nycmancolumbuspark"  # site code, lowercase letters/digits (folder in Data/Sites/)
)
CAMERA = "cam01c"  # camera position id; moving the camera = a new id
DRY_RUN = True  # True: only print the plan. False: move the files and write the manifest rows
INCOMING = None  # folder of new footage; None = ingest_root in paths.yaml (else <footage_root>/_incoming)
KEEP_PROXIES = False  # True: keep GoPro .LRV/.THM side files instead of deleting them
START = "2026-12-02 13:32"  # camera clock wrong/unset? real start of the earliest recording: "2026-11-20 14:00",
#              or just "2026-11-20" if the time is unknown (start/end times are then left blank)
TZ = "America/New_York"  # time zone the footage was recorded in
CLOCK = "local"  # "local": camera clock is local time even if tagged UTC (typical GoPro); "utc": true UTC (phones)
FOOTAGE_ROOT = (
    None  # None = footage_root from paths.yaml (then archive_root, working_root)
)
MANIFEST = None  # None = Data/footage_manifest.csv in this repo
# ===========================================================================

VIDEO_EXTS = {".mp4", ".mov"}
# GoPro side files. .LRV = low-res preview copy, .THM = thumbnail.
# Deleted after their matching MP4 is filed (unless KEEP_PROXIES = True).
PROXY_EXTS = {".lrv", ".thm"}
# .WAV = separate high-quality audio (Protune RAW audio). Real data: left alone.
LEAVE_EXTS = {".wav"}

MANIFEST_COLUMNS = [
    # identity
    "clip_id",
    "recording_id",
    "chapter",
    "filename",
    "original_filename",
    "site_id",
    "camera_position_id",
    # time (filled by this script)
    "date",
    "start_time",
    "end_time",
    "duration_s",
    "day_of_week",
    "season",
    # context (you)
    "holiday_or_event",
    "special_note",
    "usable_start_s",  # camera-movement cuts (README 1.0): blank = whole clip
    "usable_end_s",
    # capture (fps/resolution/device filled by this script)
    "device",
    "lens",
    "lens_mode",
    "stabilization",
    "shutter",
    "exposure",
    "fps",
    "resolution",
    "camera_height_m",
    "camera_angle",
    "mount",
    # conditions (later: weather/light lookup)
    "weather",
    "temp",
    "light",
    # study design and ethics (you)
    "intervention_state",
    "intervention_notes",
    "source",
    "signage_posted",
    "anonymized",
    "retain_until",
    # pipeline
    "split",
    "tracked",
    "features_done",
    "notes",
]

# GoPro names: GX010123.MP4 / GH010123.MP4 = chapter 01 of file 0123.
# Older models: GOPR0123.MP4 (first chapter), GP010123.MP4 (later chapters).
GOPRO_NEW = re.compile(r"^G[HXL](\d{2})(\d{4})$", re.I)
GOPRO_OLD_FIRST = re.compile(r"^GOPR(\d{4})$", re.I)
GOPRO_OLD_NEXT = re.compile(r"^GP(\d{2})(\d{4})$", re.I)
SITE_CAMERA_OK = re.compile(r"^[a-z0-9]+$")


def find_repo_root() -> Path:
    """The repo is the nearest folder above this script holding project_config.py,
    so the script works from wherever it sits and whatever folder you run it in."""
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        if (folder / "project_config.py").exists():
            return folder
    sys.exit(f"Can't find the repo: no project_config.py in any folder above {here}")


# ---------------------------------------------------------------- config


def load_paths(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    text = config_path.read_text()
    try:
        import yaml

        return yaml.safe_load(text) or {}
    except ImportError:
        out = {}
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
        return out


def pick_root(args, paths: dict) -> Path:
    if args.root:
        return Path(args.root).expanduser()
    for key in ("footage_root", "archive_root", "working_root"):
        if paths.get(key):
            return Path(paths[key]).expanduser()
    sys.exit(
        "No drive root. Set footage_root (or archive_root / working_root) in "
        "Data/Data_Config/paths.yaml, or FOOTAGE_ROOT in SETTINGS."
    )


# ---------------------------------------------------------------- probing


def probe(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        sys.exit("ffprobe not found. Install ffmpeg (e.g. `brew install ffmpeg`).")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffprobe could not read {path.name}: {e.stderr.strip()}")
    return json.loads(res.stdout)


def video_info(path: Path, clock: str, tz: ZoneInfo) -> dict:
    data = probe(path)
    fmt = data.get("format", {})
    tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}
    vstream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), {}
    )
    stags = {k.lower(): v for k, v in vstream.get("tags", {}).items()}

    raw = tags.get("creation_time") or stags.get("creation_time")
    if not raw:
        raise RuntimeError(f"{path.name} has no creation_time in its metadata")
    t = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if clock == "local":
        # Camera clock is local wall time even though the tag says UTC.
        start = t.replace(tzinfo=tz)
    else:
        start = (
            t.astimezone(tz)
            if t.tzinfo
            else t.replace(tzinfo=timezone.utc).astimezone(tz)
        )

    fps = ""
    rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or ""
    if "/" in rate:
        n, d = rate.split("/")
        if float(d):
            fps = f"{float(n) / float(d):.3f}".rstrip("0").rstrip(".")
    h = vstream.get("height")
    resolution = f"{h}p" if h else ""
    device = (
        tags.get("com.apple.quicktime.model")
        or tags.get("model")
        or ("GoPro" if "gopro" in json.dumps(data).lower() else "")
    )
    firmware = tags.get("firmware", "")
    if firmware and device:
        device = f"{device} ({firmware})"

    return {
        "start": start,
        "duration": float(fmt.get("duration") or 0),
        "fps": fps,
        "resolution": resolution,
        "device": device,
    }


# ---------------------------------------------------------------- grouping


def clean_stem(stem: str) -> str:
    """Drop what copying adds to a name: "Copy of GOPR0139", "GOPR0139 copy", "GOPR0139 (1)"."""
    stem = re.sub(r"^(copy of\s+)+", "", stem.strip(), flags=re.I)
    return re.sub(r"(\s+copy(\s+\d+)?|\s*\(\d+\))+$", "", stem, flags=re.I)


def gopro_key(stem: str):
    """Return (file_number, chapter_index) for a GoPro filename, else None.
    chapter_index counts from 0 for the first chapter in both naming styles:
    GX010123 -> 0, GX020123 -> 1 ...; GOPR0123 -> 0, GP010123 -> 1 ..."""
    stem = clean_stem(stem)
    if m := GOPRO_NEW.match(stem):
        return m.group(2), int(m.group(1)) - 1
    if m := GOPRO_OLD_FIRST.match(stem):
        return m.group(1), 0
    if m := GOPRO_OLD_NEXT.match(stem):
        return m.group(2), int(m.group(1))
    return None


def chapter_letters(i: int) -> str:
    if i >= 676:
        raise ValueError("more than 676 chapters in one recording")
    return chr(97 + i // 26) + chr(97 + i % 26)


def season_of(d: datetime) -> str:
    return {
        12: "winter",
        1: "winter",
        2: "winter",
        3: "spring",
        4: "spring",
        5: "spring",
        6: "summer",
        7: "summer",
        8: "summer",
    }.get(d.month, "fall")


def find_files(incoming: Path):
    vids, proxies, left = [], [], []
    for p in sorted(incoming.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS:
            vids.append(p)
        elif ext in PROXY_EXTS:
            proxies.append(p)
        elif ext in LEAVE_EXTS:
            left.append(p)
    return vids, proxies, left


def match_key(p: Path):
    """Key shared by a video and its side files.
    GX010001.MP4, GL010001.LRV and GX010001.THM -> same key;
    GOPR0150.MP4 and GOPR0150.LRV -> same key; other files match by name."""
    k = gopro_key(p.stem)
    return (str(p.parent), k) if k else (str(p.parent), p.stem.lower())


def group_recordings(videos, clock, tz):
    """List of recordings; each is a list of (path, info) in chapter order."""
    groups = {}
    for p in videos:
        key = gopro_key(p.stem)
        gid = ("gopro", str(p.parent), key[0]) if key else ("single", str(p))
        order = key[1] if key else 0
        groups.setdefault(gid, []).append((order, p))

    recordings = []
    for members in groups.values():
        members.sort()
        chapters = []
        for order, p in members:
            info = video_info(p, clock, tz)
            info["index"] = order  # GoPro chapter number, not position in the list
            chapters.append((p, info))
        recordings.append(chapters)
    recordings.sort(key=lambda r: r[0][1]["start"])
    return recordings


# ---------------------------------------------------------------- manifest


def read_manifest(path: Path):
    if not path.exists():
        return list(MANIFEST_COLUMNS), []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    for col in MANIFEST_COLUMNS:  # add any new columns, keep yours
        if col not in header:
            header.append(col)
    return header, rows


def write_manifest(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    tmp.replace(path)


def next_recording_number(rows, raw_root: Path, site, date_str, camera) -> int:
    prefix = f"{site}_{date_str}_{camera}_"
    used = set()
    for r in rows:
        rid = r.get("recording_id", "")
        if rid.startswith(prefix) and rid[len(prefix) :].isdigit():
            used.add(int(rid[len(prefix) :]))
    folder = raw_root / site / date_str / camera
    if folder.exists():
        for f in folder.iterdir():
            m = re.match(re.escape(prefix) + r"(\d{2})[a-z]{2}$", f.stem)
            if m:
                used.add(int(m.group(1)))
    return max(used, default=0) + 1


# ---------------------------------------------------------------- main


def main():
    args = types.SimpleNamespace(
        site=SITE,
        camera=CAMERA,
        apply=not DRY_RUN,
        incoming=INCOMING,
        root=FOOTAGE_ROOT,
        config=None,
        manifest=MANIFEST,
        keep_proxies=KEEP_PROXIES,
        start=START,
        tz=TZ,
        clock=CLOCK,
    )

    site, camera = args.site.lower(), args.camera.lower()
    for name, val in (("site", site), ("camera", camera)):
        if not SITE_CAMERA_OK.match(val):
            sys.exit(
                f"--{name} '{val}' must be lowercase letters/digits only "
                "(no spaces or underscores)."
            )

    tz = ZoneInfo(args.tz)
    # lens mode: GoPros like the HERO5 don't record it in the file, so it comes from the camera
    # position's lens profile in Data/Sites/<site>/site.json (set once per camera position)
    lens_mode = ""
    try:
        _repo = find_repo_root()
        _cam = (
            json.load(open(_repo / "Data" / "Sites" / site / "site.json"))
            .get("cameras", {})
            .get(camera, {})
        )
        if _cam.get("lens_profile"):
            _prof = json.load(
                open(_repo / "Data" / "Lens_Profiles" / _cam["lens_profile"])
            )
            lens_mode = f"{_prof.get('mode', '').split(',')[0].strip().lower()} (from site.json lens_profile)"
        elif _cam.get(
            "lens_mode"
        ):  # no profile yet: plain "lens_mode": "linear" in site.json
            lens_mode = (
                f"{str(_cam['lens_mode']).strip().lower()} (from site.json lens_mode)"
            )
    except (OSError, ValueError):
        pass
    if not lens_mode:
        print(
            f"[note] no lens_profile or lens_mode for {site}/{camera} in site.json: lens_mode left blank (fill it in by hand)"
        )

    repo = None
    if not args.config or not args.manifest:
        repo = find_repo_root()
    config_path = (
        Path(args.config).expanduser()
        if args.config
        else repo / "Data" / "Data_Config" / "paths.yaml"
    )
    if args.manifest:
        args.manifest = str(Path(args.manifest).expanduser())
    else:
        args.manifest = str(repo / "Data" / "footage_manifest.csv")
    root = pick_root(
        args, load_paths(config_path)
    )  # where clips are filed (raw_video/)
    raw_root = root / "raw_video"
    paths = load_paths(config_path)
    incoming = (
        Path(args.incoming).expanduser()
        if args.incoming
        else (
            Path(paths["ingest_root"]).expanduser()
            if paths.get("ingest_root")
            else root / "_incoming"
        )
    )
    if not incoming.is_dir():
        sys.exit(f"Incoming folder not found: {incoming}")

    videos, proxies, left = find_files(incoming)
    if not videos:
        sys.exit(f"No videos in {incoming}")

    manifest_path = Path(args.manifest)
    header, rows = read_manifest(manifest_path)
    already = {
        (r.get("original_filename"), r.get("date"), r.get("start_time")) for r in rows
    }

    recordings = group_recordings(videos, args.clock, tz)

    # Camera clock wrong? Shift everything so the earliest recording starts at START.
    time_unknown = False
    if args.start:
        camera_start = recordings[0][0][1]["start"]
        try:
            true_start = datetime.strptime(args.start, "%Y-%m-%d %H:%M").replace(
                tzinfo=tz
            )
        except ValueError:
            try:
                # Date only: move by whole days; the clock time stays meaningless.
                true_start = datetime.strptime(args.start, "%Y-%m-%d").replace(
                    hour=camera_start.hour,
                    minute=camera_start.minute,
                    second=camera_start.second,
                    tzinfo=tz,
                )
                time_unknown = True
            except ValueError:
                sys.exit('START must look like "2026-11-20 14:00" or "2026-11-20"')
        shift = true_start - camera_start
        for chapters in recordings:
            for _, info in chapters:
                info["start"] += shift
        if time_unknown:
            print(
                f"\nClock correction: camera said {camera_start:%Y-%m-%d}, set date to "
                f"{true_start:%Y-%m-%d}. Time of day unknown: start/end times left blank."
            )
        else:
            print(
                f"\nClock correction: camera said {camera_start:%Y-%m-%d %H:%M:%S}, "
                f"set to {true_start:%Y-%m-%d %H:%M}  (shift {shift})"
            )
    elif recordings[0][0][1]["start"].year < 2020:
        # Unset camera clock: the metadata date is meaningless, so don't file under it.
        sys.exit(
            f"\nStopped: camera date is {recordings[0][0][1]['start']:%Y-%m-%d}, so the clock "
            "was never set and the files can't be dated from their metadata.\n"
            'Set START = "YYYY-MM-DD HH:MM" in SETTINGS (or "YYYY-MM-DD" if the time is '
            "unknown). Set the camera's clock (GoPro Quik app or a GoPro Labs QR code) for next time."
        )

    # Build the plan.
    plan, next_num, gap_warnings = [], {}, []
    for chapters in recordings:
        rec_start = chapters[0][1]["start"]
        date_str = rec_start.strftime("%Y%m%d")
        if date_str not in next_num:
            next_num[date_str] = next_recording_number(
                rows, raw_root, site, date_str, camera
            )
        num = next_num[date_str]
        next_num[date_str] += 1
        if num > 99:
            sys.exit(f"More than 99 recordings for {site}/{date_str}/{camera}.")
        rec_id = f"{site}_{date_str}_{camera}_{num:02d}"

        # Missing chapters: compare the GoPro chapter numbers present with 0..last.
        present = [info["index"] for _, info in chapters]
        missing = sorted(set(range(max(present) + 1)) - set(present))
        if missing:
            gap_warnings.append((chapters[0][0], rec_id, missing))

        # Does the camera stamp each chapter with its own time, or all with the
        # recording's start? Own times -> use them. Shared -> add up durations.
        own_times = len({info["start"] for _, info in chapters}) > 1
        # Every chapter but the last is the same full length; use it for missing ones.
        full = max(info["duration"] for _, info in chapters)
        durations = {info["index"]: info["duration"] for _, info in chapters}

        for src, info in chapters:
            idx = info["index"]
            ch = chapter_letters(idx)  # letter follows the GoPro number, so gaps show
            estimated = False
            if own_times:
                c_start = info["start"]
            else:
                before = sum(durations.get(j, full) for j in range(idx))
                estimated = any(j not in durations for j in range(idx))
                c_start = rec_start + timedelta(seconds=before)
            c_end = c_start + timedelta(seconds=info["duration"])

            key = (src.name, c_start.strftime("%Y-%m-%d"), c_start.strftime("%H:%M:%S"))
            if key in already:
                print(f"  skip (already in manifest): {src.name}")
                continue

            clip_id = f"{rec_id}{ch}"
            dest = (
                raw_root / site / date_str / camera / f"{clip_id}{src.suffix.lower()}"
            )
            row = {
                "clip_id": clip_id,
                "recording_id": rec_id,
                "chapter": ch,
                "filename": dest.relative_to(raw_root).as_posix(),
                "original_filename": src.name,
                "site_id": site,
                "camera_position_id": camera,
                "date": c_start.strftime("%Y-%m-%d"),
                "start_time": c_start.strftime("%H:%M:%S"),
                "end_time": c_end.strftime("%H:%M:%S"),
                "duration_s": f"{info['duration']:.1f}",
                "day_of_week": c_start.strftime("%a"),
                "season": season_of(c_start),
                "device": info["device"],
                "lens_mode": lens_mode,
                "fps": info["fps"],
                "resolution": info["resolution"],
                "tracked": "no",
                "features_done": "no",
            }
            notes = []
            if missing:
                notes.append(
                    "recording has missing chapters: "
                    + " ".join(chapter_letters(m) for m in missing)
                )
            if estimated and not time_unknown:
                notes.append("start time estimated across missing chapters")
            if time_unknown:
                row["start_time"] = row["end_time"] = ""
                notes.append(
                    "time of day unknown (camera clock unset); date set by hand"
                )
            row["notes"] = "; ".join(notes)
            plan.append((src, dest, row))

    # Show it. Header first, so a wrong SITE / START is caught before DRY_RUN = False.
    if plan:
        dates = sorted({row["date"] for _, _, row in plan})
        day_txt = ", ".join(
            f"{d} ({datetime.strptime(d, '%Y-%m-%d'):%a})" for d in dates
        )
        source = (
            "date typed by hand (START), time unknown"
            if time_unknown
            else "clock corrected with START" if args.start else "from the camera clock"
        )
        n_rec = len({row["recording_id"] for _, _, row in plan})
        bar = "=" * 72
        print(
            f"\n{bar}\n  {site} / {camera} · {day_txt} · {source}\n"
            f"  {n_rec} recording(s), {len(plan)} chapter(s). Check site and date before setting DRY_RUN = False.\n{bar}"
        )
    print(
        f"\nIncoming: {incoming}\nDestination: {raw_root}\nManifest: {manifest_path}\n"
    )
    for src, dest, row in plan:
        when = (
            f"{row['date']} time unknown, {row['duration_s']}s"
            if time_unknown
            else f"{row['date']} {row['start_time']}-{row['end_time']}"
        )
        print(
            f"  {src.relative_to(incoming)}  ->  {dest.relative_to(raw_root)}"
            f"   [{when}, "
            f"{row['resolution']} {row['fps']}fps]"
        )
    for first, rec_id, missing in gap_warnings:
        letters = " ".join(chapter_letters(m) for m in missing)
        print(
            f"\n  WARNING: {rec_id} (GoPro file {first.name}) is missing {len(missing)} "
            f"chapter(s): {letters}\n    Check the card before setting DRY_RUN = False. "
            "Missing chapters at the END of a recording can't be detected."
        )

    # Side files whose MP4 is in this batch get deleted; orphans are kept.
    filed_keys = {match_key(src) for src, _, _ in plan}
    to_delete = (
        [] if args.keep_proxies else [p for p in proxies if match_key(p) in filed_keys]
    )
    orphans = [p for p in proxies if p not in to_delete]
    if to_delete:
        print(
            f"\n  Will delete {len(to_delete)} preview/thumbnail file(s) (.LRV/.THM) "
            "once their MP4 is filed"
        )
    if orphans:
        print(
            f"\n  Keeping {len(orphans)} .LRV/.THM file(s) "
            f"{'(KEEP_PROXIES = True)' if args.keep_proxies else 'with NO matching MP4 (may be the only copy)'}:"
        )
        for p in orphans:
            print(f"    {p.relative_to(incoming)}")
    if left:
        print(f"\n  Left in place: {len(left)} .WAV audio file(s)")

    clashes = [d for _, d, _ in plan if d.exists()]
    if clashes:
        sys.exit(
            "\nStopped: these destination files already exist:\n  "
            + "\n  ".join(str(c) for c in clashes)
        )

    if not args.apply:
        print(
            f"\nDRY RUN: {len(plan)} file(s) would move. Check the times above "
            "against when you know you started recording, then set DRY_RUN = False and run again."
        )
        return

    # Do it: move one file, then log it, so the manifest never lags behind.
    for src, dest, row in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        rows.append(row)
        write_manifest(manifest_path, header, rows)
    print(f"\nMoved {len(plan)} file(s) and added {len(plan)} manifest row(s).")

    # Only reached if every move above succeeded.
    for p in to_delete:
        p.unlink()
    if to_delete:
        print(f"Deleted {len(to_delete)} .LRV/.THM file(s).")
    # leave the incoming folder blank: remove subfolders that are now empty (only ever empty ones;
    # macOS .DS_Store files don't count as content)
    for d in sorted(
        (p for p in incoming.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if all(f.name == ".DS_Store" for f in d.iterdir()):
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
    leftover = [p for p in incoming.rglob("*") if p.is_file() and p.name != ".DS_Store"]
    print(
        f"Incoming folder is now empty: {incoming}"
        if not leftover
        else f"Left in {incoming}: {len(leftover)} file(s) (see above: .WAV audio or .LRV/.THM with no MP4)"
    )


if __name__ == "__main__":
    main()
