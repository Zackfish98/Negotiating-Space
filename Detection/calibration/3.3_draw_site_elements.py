"""3.3 Draw site elements: the fixed things in the site (benches, tables, planters, paths, entrances,
zones), as shapes in meters, so questions can say "near the tables" or "on the north path".

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.
    window keys: click = add a corner
                 n = close the shape as an outline (3+ corners)   l = finish it as a line (2+ corners)
                 after n / l: type its name (Backspace fixes, Enter accepts), then press the number of its type
                 Tab = select the next shape   e = rename / retype the selected shape   d = delete it
                 u = undo   q = save   Esc = quit without saving
    A magnifier follows the mouse (top-right corner).

TRACE WHERE EACH THING MEETS THE GROUND, as with the study area (3.1): a bench's footprint (the feet
or base on the paving), not its seat; a planter's base; a table's footprint. Paths and zones: their
edges on the ground. A line (l) suits a path's centre line or an entrance threshold.

ONE FILE PER SITE, in the shared site frame (meters, the calibration's crs_note): every camera position
adds to it. A second camera can re-draw an element it sees better: saving a name that is already in the
file asks, in the window, r = replace or s = skip. Elements other cameras drew are listed on screen.

READS   Data/Sites/<SITE>/<CAMERA>/homography/reference_frame_raw.png (raw pixels, same as the detections;
        2.0_homo_pick_points.py), <CAMERA>/calibration_master.json (3.0), Data/Sites/<SITE>/site_elements.geojson
WRITES  Data/Sites/<SITE>/site_elements.geojson   every element in meters: name, type, drawn_from (camera),
                                                  date, plus the traced pixels and frame size (to redraw).
                                                  Committed: no people in it. The previous file is kept as a
                                                  dated backup next to it.
        <CAMERA>/checks/site_elements_<CAMERA>.png the reference frame with the shapes (shows people: git-ignored)
        <CAMERA>/homography/scene.png              map 1, redrawn (plan_maps draws the site elements)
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
sys.path.insert(0, str(HERE))
from project_config import load_calibration, load_config  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
TYPES = ["bench", "table", "planter", "path", "entrance", "zone", "other"]  # press 1-7 to pick one
# ===========================================================================

LOUPE_HALF = 40  # magnifier: half-size of the source window (px)
LOUPE_ZOOM = 5
WIN = "site elements"


# ------------------------------------------------------------------ file
def elements_path(site):
    return ROOT / "Data" / "Sites" / site / "site_elements.geojson"


def load_elements(path):
    if path.exists():
        return json.load(open(path))
    return {"type": "FeatureCollection", "features": []}


def to_feature(calib, camera, shape, frame_size):
    """One traced shape {pixels, closed, name, type} -> a GeoJSON feature in site meters (None if it
    can't be projected: e.g. all its corners above the horizon)."""
    import homography_utils as hu
    from shapely.geometry import mapping

    g = hu.shape_ground(calib, shape["pixels"], frame_size, shape["closed"])
    if g is None or g.is_empty:
        return None
    props = {"name": shape["name"], "type": shape["type"], "drawn_from": camera,
             "date": datetime.date.today().isoformat(), "shape": "polygon" if shape["closed"] else "line",
             "calibration_version": calib.get("version"), "calibration_status": calib.get("status"),
             "pixels": [list(map(int, c)) for c in shape["pixels"]], "frame_size": list(frame_size)}
    props["area_m2" if shape["closed"] else "length_m"] = round(float(g.area if shape["closed"] else g.length), 2)
    return {"type": "Feature", "geometry": mapping(g), "properties": props}


def merge(fc, new, decide):
    """Add new features to the collection. A name already there asks decide(old_feature, new_feature) ->
    "replace" or "skip". Returns (collection, [(name, what happened)])."""
    feats = list(fc.get("features", []))
    log = []
    for f in new:
        i = next((k for k, o in enumerate(feats) if o["properties"]["name"] == f["properties"]["name"]), None)
        if i is None:
            feats.append(f)
            log.append((f["properties"]["name"], "added"))
        elif decide(feats[i], f) == "replace":
            feats[i] = f
            log.append((f["properties"]["name"], "replaced"))
        else:
            log.append((f["properties"]["name"], "skipped (kept the one in the file)"))
    return {**fc, "features": feats}, log


# ------------------------------------------------------------------ window
def text(vis, lines, y0=50, color=(0, 255, 255)):
    for n, s in enumerate(lines):
        cv2.putText(vis, s, (20, y0 + 45 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(vis, s, (20, y0 + 45 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)


def draw_shapes(img, shapes, selected=None):
    vis = img.copy()
    ov = vis.copy()
    for s in shapes:
        if s["closed"]:
            cv2.fillPoly(ov, [np.array(s["pixels"], np.int32)], (255, 200, 0))
    vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
    for k, s in enumerate(shapes):
        pts = np.array(s["pixels"], np.int32)
        col = (0, 0, 255) if k == selected else (255, 200, 0)
        cv2.polylines(vis, [pts], s["closed"], col, 4 if k == selected else 3)
        cx, cy = pts.mean(axis=0).astype(int)
        lab = f"{k + 1} {s.get('name') or '?'} ({s.get('type') or '?'})"
        cv2.putText(vis, lab, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(vis, lab, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return vis


def main():
    cfg = load_config(SITE, CAMERA)
    frame_path = cfg["homography_dir"] / "reference_frame_raw.png"
    if not frame_path.exists():
        raise SystemExit(f"No {frame_path.name}: run 2.0_homo_pick_points.py once first (step 2.0 grabs the reference frame)")
    calib = load_calibration(CAMERA, SITE)  # stops with "run 3.0" if there is no bundle
    out_path = elements_path(SITE)
    fc = load_elements(out_path)
    others = [f["properties"] for f in fc["features"]]
    img = cv2.imread(str(frame_path))
    H, W = img.shape[:2]
    # this camera's own elements come back as editable shapes (traced on this same frame)
    shapes = [{"pixels": p["pixels"], "closed": p.get("shape") == "polygon", "name": p["name"], "type": p["type"]}
              for p in others if p.get("drawn_from") == CAMERA and p.get("pixels")]
    loaded = {s["name"] for s in shapes}
    cur = []
    st = {"mouse": None, "sel": None, "mode": "draw", "buf": "", "msg": "", "ask": None}

    def redraw():
        vis = draw_shapes(img, shapes, st["sel"])
        if cur:
            pts = np.array(cur, np.int32)
            cv2.polylines(vis, [pts], False, (0, 255, 255), 3)
            for c in cur:
                cv2.circle(vis, tuple(c), 6, (0, 0, 255), -1)
        if st["mode"] == "name":
            lines = [f"Name of shape {st['sel'] + 1}: {st['buf']}_", "type it, Enter = accept, Esc = cancel"]
        elif st["mode"] == "type":
            lines = [f"Type of '{shapes[st['sel']]['name']}': press a number",
                     "   ".join(f"{i + 1} {t}" for i, t in enumerate(TYPES))]
        elif st["mode"] == "ask":
            old, new = st["ask"]
            lines = [f"'{new['properties']['name']}' is already in site_elements.geojson "
                     f"({old['properties']['type']}, drawn from {old['properties']['drawn_from']} on {old['properties']['date']})",
                     "r = replace it with this camera's   s = skip (keep the one in the file)"]
        else:
            lines = [f"Site elements: {len(shapes)} shapes, current {len(cur)} corners",
                     "click = corner  n = outline  l = line  Tab = select  e = edit  d = delete  u = undo  q = save  Esc = quit"]
            other = sorted({p["name"] for p in others if p.get("drawn_from") != CAMERA})
            if other:
                lines.append("in the file from other cameras: " + ", ".join(other)[:110])
        if st["msg"]:
            lines.append(st["msg"])
        text(vis, lines)
        if st["mouse"] is not None:  # magnifier
            x, y = st["mouse"]
            x0, y0 = max(0, x - LOUPE_HALF), max(0, y - LOUPE_HALF)
            crop = vis[y0: y0 + 2 * LOUPE_HALF, x0: x0 + 2 * LOUPE_HALF]
            if crop.size:
                big = cv2.resize(crop, None, fx=LOUPE_ZOOM, fy=LOUPE_ZOOM, interpolation=cv2.INTER_NEAREST)
                cx, cy = (x - x0) * LOUPE_ZOOM, (y - y0) * LOUPE_ZOOM
                cv2.line(big, (cx, 0), (cx, big.shape[0]), (0, 255, 0), 1)
                cv2.line(big, (0, cy), (big.shape[1], cy), (0, 255, 0), 1)
                bh, bw = big.shape[:2]
                vis[10: 10 + bh, W - bw - 10: W - 10] = big
        cv2.imshow(WIN, vis)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            st["mouse"] = (x, y)
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN and st["mode"] == "draw":
            cur.append([int(x), int(y)])
            redraw()

    def finish(closed):
        need = 3 if closed else 2
        if len(cur) < need:
            st["msg"] = f"an {'outline' if closed else 'line'} needs {need}+ corners"
            return
        shapes.append({"pixels": list(cur), "closed": closed, "name": "", "type": ""})
        cur.clear()
        st.update(sel=len(shapes) - 1, mode="name", buf="", msg="")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, click)
    redraw()
    save = False
    while True:
        k = cv2.waitKey(30)
        if k < 0:
            continue
        k &= 0xFF
        if st["mode"] == "name":
            if k in (13, 10):
                name = st["buf"].strip()
                if not name:
                    st["msg"] = "a name can't be empty"
                elif any(s["name"] == name for i, s in enumerate(shapes) if i != st["sel"]):
                    st["msg"] = f"'{name}' is already a shape here: pick another name"
                else:
                    shapes[st["sel"]]["name"] = name
                    st.update(mode="type", msg="")
            elif k == 27:
                st.update(mode="draw", msg="name unchanged")
            elif k in (8, 127):
                st["buf"] = st["buf"][:-1]
            elif 32 <= k < 127:
                st["buf"] += chr(k)
        elif st["mode"] == "type":
            if ord("1") <= k < ord("1") + len(TYPES):
                shapes[st["sel"]]["type"] = TYPES[k - ord("1")]
                st.update(mode="draw", msg="")
            elif k == 27:
                st.update(mode="draw", msg="type unchanged")
        else:
            if k == 27:
                break
            if k == ord("q"):
                bad = [i + 1 for i, s in enumerate(shapes) if not s["name"] or not s["type"]]
                if bad:
                    st["msg"] = f"shape(s) {bad} have no name or type: select (Tab) and press e"
                else:
                    save = True
                    break
            elif k == ord("n"):
                finish(True)
            elif k == ord("l"):
                finish(False)
            elif k == 9 and shapes:  # Tab
                st["sel"] = 0 if st["sel"] is None else (st["sel"] + 1) % len(shapes)
            elif k == ord("e") and st["sel"] is not None:
                st.update(mode="name", buf=shapes[st["sel"]]["name"], msg="")
            elif k == ord("d") and st["sel"] is not None:
                gone = shapes.pop(st["sel"])
                st.update(sel=None, msg=f"deleted '{gone['name'] or '?'}'"
                          + (" (still in the file: it is only removed from this camera's view; remove it from the file by hand)"
                             if gone["name"] in loaded else ""))
            elif k == ord("u"):
                if cur:
                    cur.pop()
                elif shapes:
                    s = shapes.pop()
                    cur.extend(s["pixels"])  # reopen the last shape
                    st["sel"] = None
        redraw()

    if not save:
        cv2.destroyAllWindows()
        print("Quit without saving.")
        return
    new, failed = [], []
    for s in shapes:
        f = to_feature(calib, CAMERA, s, (W, H))
        (new.append(f) if f else failed.append(s["name"]))

    def decide(old, f):
        if old["properties"].get("drawn_from") == CAMERA and f["properties"]["name"] in loaded:
            return "replace"  # this camera's own element, edited here
        st.update(mode="ask", ask=(old, f), msg="")
        redraw()
        while True:
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("r"), ord("s")):
                return "replace" if k == ord("r") else "skip"

    fc2, log = merge(fc, new, decide)
    cv2.destroyAllWindows()
    fc2["crs_note"] = calib.get("crs_note", calib.get("crs"))
    fc2["note"] = ("Site elements traced where they meet the ground (3.3_draw_site_elements.py), in the shared "
                   "site frame (meters). One file per site; each feature says which camera it was drawn from.")
    if out_path.exists():  # keep the previous file
        bak = out_path.with_name(f"{out_path.stem}_backup_{datetime.date.today().isoformat()}{out_path.suffix}")
        bak.write_text(out_path.read_text())
        print(f"Previous file kept as {bak.name}")
    json.dump(fc2, open(out_path, "w"), indent=1)
    for name, what in log:
        print(f"  {name}: {what}")
    for name in failed:
        print(f"  {name}: NOT saved (could not be projected: above the horizon?)")
    print(f"Saved {out_path} ({len(fc2['features'])} elements in the file)")
    chk = cfg["checks_dir"] / f"site_elements_{CAMERA}.png"
    cv2.imwrite(str(chk), draw_shapes(img, shapes))
    print(f"Saved {chk} (check image: shows people, git-ignored)")
    import plan_maps as pm
    print(f"Saved {pm.write_scene(SITE, CAMERA)} (map 1, redrawn with the site elements)")


if __name__ == "__main__":
    main()
