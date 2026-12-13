"""3.2 Draw obstructions: fixed things in the camera view that hide people (tree trunks, poles,
kiosks, big planters), as outlines on the camera frame.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
    window keys: click = add a corner   n = close this outline, start the next one   u = undo
                 h = show / hide where tracks end and start   q = save   Esc = quit without saving
    A magnifier follows the mouse (top-right corner).

WHAT TO TRACE: the object as it appears in the image, wherever it can cover a person: a tree
trunk from its base up to well above head height of someone standing behind it; a pole; a kiosk.
Put the lowest corners where the object meets the GROUND: that base line is how 4.0 tells
someone behind the object (feet higher in the image: can be hidden) from someone walking in
front of it (feet lower: cannot be hidden by it).
Not its footprint on the ground (that is the study area's job, 3.1). Leave out thin things a
person stays visible around (railings, low benches, lamp heads).

WHY: 4.0's hue stitching re-joins a person whose track broke. A track that ends at an obstruction
means "hidden", not "gone": the stitcher waits longer (up to OBSTRUCTION_MAX_GAP_S in 4.0, e.g.
someone sitting on a bench behind a tree) and only re-joins someone who reappears from the same
obstruction. Without this file, every break is treated as short (open ground).

GUIDE (h): once 4.0 has run, dots show where tracks ended (red) and started (green) away from
the frame edges. Clusters of both on one object are the obstructions that matter.

READS   Data/Sites/<SITE>/<CAMERA>/homography/reference_frame_raw.png (raw pixels, same as the
        detections; made by 2.0_homo_pick_points.py), <CAMERA>/detections/*_tracks.csv (guide only)
WRITES  <CAMERA>/obstructions_px.json   the outlines in raw pixels; the previous file is kept as a
                                       dated backup. Re-stitch with 4.0 (REUSE_DETECTIONS = True:
                                       minutes, no detector) to use new outlines.
"""

import datetime
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
from project_config import load_config  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
# ===========================================================================

LOUPE_HALF = 40  # magnifier: half-size of the source window (px)
LOUPE_ZOOM = 5
EDGE_FRAC = 0.02  # guide: skip track ends / starts this close to the frame edge (people leaving the frame)


def guide_points(det_dir, frame_size):
    """Raw-pixel foot points where tracks (as the tracker made them, before stitching) end and start."""
    import pandas as pd

    W, H = frame_size
    ends, starts = [], []
    for p in sorted(det_dir.glob("*_tracks.csv")):
        df = pd.read_csv(
            p,
            usecols=lambda c: c
            in {
                "t_s",
                "x1",
                "x2",
                "y2",
                "foot_x",
                "foot_y",
                "track_id",
                "track_id_raw",
            },
        )
        col = "track_id_raw" if "track_id_raw" in df else "track_id"
        df = df[df[col] >= 0].sort_values("t_s")
        m = EDGE_FRAC * W
        inner = (df.x1 > m) & (df.x2 < W - m) & (df.y2 < H - m)
        g = df.groupby(col)
        last, first = g.tail(1), g.head(1)
        ends.append(last[inner.loc[last.index]][["foot_x", "foot_y"]].to_numpy())
        starts.append(first[inner.loc[first.index]][["foot_x", "foot_y"]].to_numpy())
    cat = lambda a: np.concatenate(a) if a else np.zeros((0, 2))
    return cat(ends), cat(starts)


def main():
    cfg = load_config(SITE, CAMERA)
    frame_path = cfg["homography_dir"] / "reference_frame_raw.png"
    if not frame_path.exists():
        raise SystemExit(
            f"No {frame_path.name}: run 2.0_homo_pick_points.py once first (step 2.0 grabs the reference frame)"
        )
    out_path = cfg["calib_dir"] / "obstructions_px.json"
    img = cv2.imread(str(frame_path))
    H, W = img.shape[:2]
    shapes = []  # finished outlines
    if out_path.exists():  # start from the saved outlines
        shapes = [
            [list(map(int, c)) for c in o["polygon"]]
            for o in json.load(open(out_path))["obstructions"]
        ]
        print(f"Loaded {len(shapes)} saved outline(s) from {out_path.name}")
    cur, state = [], {"mouse": None, "guide": False}
    ends, starts = (
        guide_points(cfg["detections_dir"], (W, H))
        if cfg["detections_dir"].exists()
        else (np.zeros((0, 2)),) * 2
    )

    def redraw():
        vis = img.copy()
        if state["guide"]:
            for pts, col in ((ends, (0, 0, 255)), (starts, (0, 200, 0))):
                for x, y in pts[np.isfinite(pts).all(axis=1)].astype(int):
                    cv2.circle(vis, (x, y), 4, col, -1)
        ov = vis.copy()
        for s in shapes:
            cv2.fillPoly(ov, [np.array(s, np.int32)], (255, 0, 255))
        vis = cv2.addWeighted(ov, 0.3, vis, 0.7, 0)
        for n, s in enumerate(shapes):
            pts = np.array(s, np.int32)
            cv2.polylines(vis, [pts], True, (255, 0, 255), 3)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(
                vis, str(n + 1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6
            )
            cv2.putText(
                vis,
                str(n + 1),
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                2,
            )
        if cur:
            pts = np.array(cur, np.int32)
            cv2.polylines(vis, [pts], False, (0, 255, 255), 3)
            for c in cur:
                cv2.circle(vis, tuple(c), 6, (0, 0, 255), -1)
        lines = [
            f"Obstructions: {len(shapes)} done, current outline {len(cur)} corners",
            "click = corner  n = next outline  u = undo  h = guide  q = save  Esc = quit",
        ]
        if state["guide"]:
            lines.append(
                f"guide: red = {len(ends)} track ends, green = {len(starts)} track starts"
            )
        for n, s in enumerate(lines):
            cv2.putText(
                vis, s, (20, 50 + 45 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6
            )
            cv2.putText(
                vis,
                s,
                (20, 50 + 45 * n),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 255),
                2,
            )
        if state["mouse"] is not None:  # magnifier
            x, y = state["mouse"]
            x0, y0 = max(0, x - LOUPE_HALF), max(0, y - LOUPE_HALF)
            crop = vis[y0 : y0 + 2 * LOUPE_HALF, x0 : x0 + 2 * LOUPE_HALF]
            if crop.size:
                big = cv2.resize(
                    crop,
                    None,
                    fx=LOUPE_ZOOM,
                    fy=LOUPE_ZOOM,
                    interpolation=cv2.INTER_NEAREST,
                )
                cx, cy = (x - x0) * LOUPE_ZOOM, (y - y0) * LOUPE_ZOOM
                cv2.line(big, (cx, 0), (cx, big.shape[0]), (0, 255, 0), 1)
                cv2.line(big, (0, cy), (big.shape[1], cy), (0, 255, 0), 1)
                bh, bw = big.shape[:2]
                vis[10 : 10 + bh, W - bw - 10 : W - 10] = big
        cv2.imshow("obstructions", vis)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (x, y)
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            cur.append([int(x), int(y)])
            redraw()

    def close_current():
        if len(cur) >= 3:
            shapes.append(list(cur))
        elif cur:
            print(f"Outline with {len(cur)} corners dropped (needs 3+).")
        cur.clear()

    cv2.namedWindow("obstructions", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("obstructions", click)
    redraw()
    save = False
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            break
        if k == ord("q"):
            save = True
            break
        if k == ord("n"):
            close_current()
            redraw()
        elif k == ord("u"):
            if cur:
                cur.pop()
            elif shapes:
                cur.extend(shapes.pop())  # reopen the last outline
            redraw()
        elif k == ord("h"):
            state["guide"] = not state["guide"]
            redraw()
    cv2.destroyAllWindows()
    if not save:
        print("Quit without saving.")
        return
    close_current()
    if out_path.exists():  # keep the previous outlines
        bak = out_path.with_name(
            f"{out_path.stem}_backup_{datetime.date.today().isoformat()}{out_path.suffix}"
        )
        bak.write_text(out_path.read_text())
        print(f"Previous obstructions kept as {bak.name}")
    json.dump(
        {
            "camera_position_id": cfg["camera"],
            "frame": frame_path.name,
            "frame_size": [W, H],
            "pixel_space": "raw frame as recorded (not undistorted); same pixels as the detections",
            "obstructions": [
                {"name": f"obstruction {n + 1}", "polygon": s}
                for n, s in enumerate(shapes)
            ],
            "date": datetime.date.today().isoformat(),
        },
        open(out_path, "w"),
        indent=1,
    )
    print(
        f"Saved {out_path} ({len(shapes)} outline(s)). Re-stitch: 4.0 with REUSE_DETECTIONS = True."
    )


if __name__ == "__main__":
    main()
