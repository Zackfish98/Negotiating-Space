"""1.3 Prepare ESP32 footage: aligned + flipped video, so 4.0 can detect on the footage itself.

HOW TO USE: check the SETTINGS block below, then press Run (play button). No Terminal input.

1.1 imported Rachel's v10 detections (made on the raw, MIRRORED ESP32 frames) by aligning them to the position's
reference view (her align_clips_v10 similarity transform, measured in the mirrored pixels) and then flipping them back.
This script does the same to the PICTURE, so a fresh 4.0 run (REUSE_DETECTIONS = False) sees exactly the pixels the
imported detections live in:

  for each cam02c row of footage_manifest.csv
    1. read SOURCE_DIR/clipNNN.mp4 (Rachel's copy of the camera's files) as DISPLAYED: the files hold portrait
       1024x1280 frames with a -90 display rotation; decoded upright they are 1280x1024, the size Rachel's run
       and the cam02c calibration use
    2. warp every frame with that clip's row of clip_alignment.csv (cv2.warpAffine, the same matrix
       1.1_import_esp32_detections.align() applies to boxes and keypoints; mirrored pixels)
    3. THEN flip it left-right (x -> W - 1 - x, as 1.1's unmirror())
    4. write it to footage_root/raw_video/<manifest filename> with OpenCV: same fps, same size, every frame
       (written to a temporary name, renamed when complete; a clip already written with the same frame count is
       skipped, so a rerun resumes)
  and adds "aligned + flipped by 1.3" to each clip's manifest notes.

WRITES  <footage_root>/raw_video/nycmancolumbuspark/20261202/cam02c/cam02_c1202/clipNNN.mp4
        Data/footage_manifest.csv (notes only)
        Data/Sites/<site>/cam02c/checks/1.3_prepare_esp32_footage_report.csv
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam02c"
SOURCE_DIR = Path("/Volumes/Backup Drive/GSAPP Flash/Rachel/cam02_c1202")  # Rachel's clipNNN.mp4 files
FOLDER = "cam02_c1202"  # the clip_id prefix in clip_alignment.csv
ALIGNMENT = ROOT / "Asking Questions" / "notebooks" / "existing_seat_use" / "v10" / "full_run" / "ground" / "clip_alignment.csv"
CODEC = "mp4v"  # OpenCV's MPEG-4 writer (always available)
NOTE = "aligned + flipped by 1.3"
ONLY = None  # e.g. [200] to write only clip200 (None = every cam02c row)
OVERWRITE = False  # True: rewrite clips that already exist (a clip whose size differs from the source's display size is always rewritten)
# ===========================================================================


def matrix(r):
    """1.1_import_esp32_detections.align()'s similarity transform: x' = a x + b y + tx, y' = c x + d y + ty."""
    return np.array([[r.a, r.b, r.tx], [r.c, r.d, r.ty]], dtype=np.float64)


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else -1
    cap.release()
    return n


def landscape(path):
    cap = cv2.VideoCapture(str(path))
    ok = cap.get(cv2.CAP_PROP_FRAME_WIDTH) > cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return ok


def prepare(src, dst, M):
    """Warp + flip every frame of src into dst (temporary name, renamed at the end). Returns (frames, fps, W, H)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    # The ESP32 files store portrait 1024x1280 frames with a display rotation (-90): decode them as displayed
    # (1280x1024, as Rachel's run and the calibration see them). The written file has no rotation flag.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, first = cap.read()
    if not ok:
        raise RuntimeError(f"no frames in {src}")
    H, W = first.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*CODEC), fps, (W, H))
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out.write(cv2.flip(img, 1))
        n += 1
    cap.release()
    out.release()
    tmp.replace(dst)
    return n, fps, W, H


def main():
    from project_config import load_config

    cfg = load_config(SITE, CAMERA)
    base = cfg["footage_root"] / "raw_video"
    man = pd.read_csv(ROOT / "Data" / "footage_manifest.csv", dtype=str, keep_default_na=False)
    AL = pd.read_csv(ALIGNMENT).set_index("clip_id")
    rows = man.index[man.camera_position_id == CAMERA]
    report = []
    for i in rows:
        r = man.loc[i]
        n = r.original_filename.replace("clip", "").replace(".mp4", "")
        if ONLY is not None and int(n) not in ONLY:
            continue
        src, dst = SOURCE_DIR / r.original_filename, base / r.filename
        key = f"{FOLDER}__clip{n}"
        if key not in AL.index or not src.exists():
            report.append({"clip_id": r.clip_id, "status": "no alignment row" if key not in AL.index else "no source file"})
            print(r.clip_id, report[-1]["status"])
            continue
        n_src = frame_count(src)
        if dst.exists() and not OVERWRITE and frame_count(dst) == n_src and landscape(dst):
            status, nf = "already written", n_src
        else:
            nf, fps, W, H = prepare(src, dst, matrix(AL.loc[key]))
            status = "written"
        report.append({"clip_id": r.clip_id, "status": status, "frames": nf, "source_frames": n_src, "path": str(dst)})
        if NOTE not in r.notes:
            man.loc[i, "notes"] = (r.notes + " | " if r.notes else "") + NOTE
        print(f"{r.clip_id}: {status}, {nf} frames")
    man.to_csv(ROOT / "Data" / "footage_manifest.csv", index=False)
    out = cfg["calib_dir"] / "checks"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(out / "1.3_prepare_esp32_footage_report.csv", index=False)
    print(f"{sum(x['status'] in ('written', 'already written') for x in report)} of {len(report)} clips ready under {base}")


if __name__ == "__main__":
    main()
