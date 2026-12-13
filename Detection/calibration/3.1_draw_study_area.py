"""3.1 Draw study area: the patch of ground being studied, as an outline on the camera frame.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
    window keys: click = add a corner (as many as you need)   u = undo   q = save   Esc = quit without saving
    A magnifier follows the mouse (top-right corner).

TRACE GROUND-LEVEL EDGES: the outline is the pixels a person's FEET can be in. A person counts
when their feet (bottom-centre of their box) are inside. Follow curbs, fence bases and paving
edges; don't trace treetops, building faces or bench tops.

READS   Data/Sites/<SITE>/<CAMERA>/homography/reference_frame_raw.png (pixels as recorded, the
        same pixels the detections are in; made by 2.0_homo_pick_points.py)
WRITES  <CAMERA>/study_area_px.json          the outline in raw pixels (the source of truth)
        <CAMERA>/study_area_ground.geojson   the same outline in meters, if the calibration
                                             exists (3.0 rewrites it after every rebuild)
        <CAMERA>/homography/scene.png        map 1, redrawn with the new outline (plan_maps.py)
        The previous outline is kept as a dated backup.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
# ===========================================================================

LOUPE_HALF = 40  # magnifier: half-size of the source window (px)
LOUPE_ZOOM = 5


def study_area_mode(cfg):
    """Draw the study area as a pixel polygon on the raw reference frame."""
    import datetime

    calib_dir = cfg["calib_dir"]
    frame_path = cfg["homography_dir"] / "reference_frame_raw.png"
    if not frame_path.exists():
        raise SystemExit(
            f"No {frame_path.name}: run 2.0_homo_pick_points.py once first (step 2.0 grabs the reference frame)"
        )
    out_path = calib_dir / "study_area_px.json"
    img = cv2.imread(str(frame_path))
    corners, state = [], {"mouse": None}

    def redraw():
        vis = img.copy()
        if corners:
            pts = np.array(corners, np.int32)
            ov = vis.copy()
            if len(corners) >= 3:
                cv2.fillPoly(ov, [pts], (0, 255, 255))
                vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
            cv2.polylines(vis, [pts], len(corners) >= 3, (0, 255, 255), 3)
            for n, c in enumerate(corners):
                cv2.circle(vis, tuple(c), 7, (0, 0, 255), -1)
                cv2.putText(
                    vis,
                    str(n + 1),
                    (c[0] + 10, c[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                )
        for n, s in enumerate(
            [
                f"Study area: {len(corners)} corners",
                "click = add corner   u = undo   q/Esc = finish",
            ]
        ):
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
            w = img.shape[1]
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
                vis[10 : 10 + bh, w - bw - 10 : w - 10] = big
        cv2.imshow("study area", vis)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (x, y)
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            corners.append([int(x), int(y)])
            redraw()

    cv2.namedWindow("study area", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("study area", click)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("u") and corners:
            corners.pop()
            redraw()
    cv2.destroyAllWindows()
    if len(corners) < 3:
        print(f"Only {len(corners)} corners: nothing saved.")
        return
    if out_path.exists():  # keep the previous outline
        bak = out_path.with_name(
            f"{out_path.stem}_backup_{datetime.date.today().isoformat()}{out_path.suffix}"
        )
        bak.write_text(out_path.read_text())
        print(f"Previous study area kept as {bak.name}")
    json.dump(
        {
            "camera_position_id": cfg["camera"],
            "frame": frame_path.name,
            "frame_size": [img.shape[1], img.shape[0]],
            "pixel_space": "raw frame as recorded (not undistorted); same pixels as the detections",
            "polygon": corners,
            "date": datetime.date.today().isoformat(),
        },
        open(out_path, "w"),
        indent=1,
    )
    print(f"Saved {out_path} ({len(corners)} corners)")
    import homography_utils as hu

    g = hu.write_study_area_ground(cfg["site"], cfg["camera"])
    print(
        f"Saved {g} (the outline in meters)"
        if g
        else "No calibration yet: run 3.0_build_homography.py to get the outline in meters"
    )
    if g:
        import plan_maps as pm

        print(
            f"Saved {pm.write_scene(cfg['site'], cfg['camera'])} (map 1, redrawn with the new outline)"
        )


if __name__ == "__main__":
    study_area_mode(load_config(SITE, CAMERA))
