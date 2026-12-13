"""Pick calibration points A-Z on the camera position's reference frame.

HOW TO USE: set SITE and CAMERA below, then press Run (play button). No Terminal input.
    window keys: click empty space = place the next letter   drag a point = move it
                 i / j / k / l = nudge the selected point 1 px up / left / down / right   x = delete it
                 s = skip a letter (keeps names matching your sketch)   u = undo   q = save   Esc = quit without saving
                 f / b = next / previous frame (FRAME_STEP_S later / earlier; F / B = 10x that), carrying
                         on into the next or previous clip of this camera. The points stay put (same camera
                         position), and the frame showing when you press q becomes the reference frame.
    With EDIT_POINTS = True (default) the saved points are loaded, so you can fix a pixel or two.
    A magnifier follows the mouse (top-right corner).

Everything lives in Data/Sites/<SITE>/<CAMERA>/homography/:
    homo_pick_points.json     the picked letters (pixels)                 <- written here
    picked_points.jpg         the frame with the letters drawn on          <- written here
    field_sheet.pdf           printable sheet: frame + measurement table   <- written here
    field_measurements.yaml   what each letter is + tape measurements      <- you fill this in
                              (a template is created the first time)
Then run 3.0_build_homography.py. To draw the study area, use 3.1_draw_study_area.py.

Normally the saved reference frame is reused. Set NEW_REFERENCE_FRAME = True only if the camera
was moved, or people block points you need; it replaces the frame, so every point must be picked again.

WILDTRACK (no lens profile): the old behaviour (prints clicked pixels).
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import clip_path, load_config

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
EXPORT_ONLY = False  # True: no window, just re-make picked_points.jpg + field_sheet.pdf (e.g. after editing the yaml)
EDIT_POINTS = True  # True: start from the saved points (move / add / delete them); False: start over from A
NEW_REFERENCE_FRAME = False  # True only if the camera moved or the saved frame is unusable (then re-pick everything)
CLIP_ID = None  # with NEW_REFERENCE_FRAME: clip to grab the frame from (None = the longest clip)
TIME_S = 60.0  # with NEW_REFERENCE_FRAME: seconds into that clip
FRAME_STEP_S = 30.0  # f / b in the window jump this many seconds (F / B jump 10x); needs the footage drive
# ===========================================================================

FRAME_INDEX = 39  # WILDTRACK legacy mode: which frame of the sequence to click on
LOUPE_HALF = 40  # magnifier: half-size of the source window (px)
LOUPE_ZOOM = 5


def field_mode(cfg):
    import homography_utils as hu

    import datetime
    import string

    calib_dir = cfg["calib_dir"]
    # points are simply A-Z in click order; descriptions are shown if field_measurements.json has them
    meas = {"points": {}}
    hd = cfg["homography_dir"]  # all homography inputs and exports live here
    if (hd / "field_measurements.yaml").exists():
        import yaml

        y = yaml.safe_load(open(hd / "field_measurements.yaml")) or {}
        meas["points"] = {
            k: {"desc": v} for k, v in (y.get("points") or {}).items() if v
        }
    ids = list(string.ascii_uppercase)
    lens = (
        hu.lens_setup(hu.load_lens_profile(cfg["lens_profile"]))
        if cfg["lens_profile"]
        else None
    )

    ref_path, raw_path = (
        hd / "reference_frame.png",
        hd / "reference_frame_raw.png",
    )
    out_path = hd / "homo_pick_points.json"
    old = json.load(open(out_path)) if out_path.exists() else {}
    if ref_path.exists() and not NEW_REFERENCE_FRAME:
        img = cv2.imread(str(ref_path))
        clip_id, t = old.get("clip_id"), old.get("time_s")
        print(f"Reusing {ref_path.name}")
    else:
        clip_id, path = clip_path(cfg, CLIP_ID)
        t = TIME_S
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, raw = cap.read()
        if not ok:
            raise SystemExit(f"Could not read {path.name} at {t} s")
        cv2.imwrite(str(raw_path), raw)
        img = hu.undistort_image(raw, lens) if lens else raw
        cv2.imwrite(str(ref_path), img)
        print(
            f"Saved {raw_path.name} and {ref_path.name} from {clip_id} at {t} s"
            + (" (undistorted)" if lens else "")
        )

    # f / b: switch to another frame of this camera position (the points stay valid: same camera)
    frame = {
        "img": img,
        "clip": clip_id,
        "t": float(t or 0.0),
        "raw": None,
        "changed": False,
    }
    cam_clips = sorted(
        r["clip_id"]
        for r in csv.DictReader(open(ROOT / "Data" / "footage_manifest.csv"))
        if r["site_id"] == cfg["site"] and r["camera_position_id"] == cfg["camera"]
    )

    def open_clip(cid):
        try:
            _, path = clip_path(cfg, cid)
        except SystemExit as e:
            print(e)
            return None, 0.0
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"Can't open {path} (is the footage drive connected?)")
            return None, 0.0
        return cap, cap.get(cv2.CAP_PROP_FRAME_COUNT) / (
            cap.get(cv2.CAP_PROP_FPS) or 30.0
        )

    def switch_frame(step):
        if not cam_clips:
            print("No manifest clips for this camera position")
            return False
        ci = cam_clips.index(frame["clip"]) if frame["clip"] in cam_clips else 0
        t_new = frame["t"] + step
        while True:
            cap, dur = open_clip(cam_clips[ci])
            if cap is None:
                return False
            if t_new < 0 and ci > 0:  # back into the previous clip
                ci -= 1
                prev, prev_dur = open_clip(cam_clips[ci])
                if prev is None:
                    return False
                t_new += prev_dur
                continue
            if t_new > dur - 0.5 and ci + 1 < len(cam_clips):  # on into the next clip
                t_new -= dur
                ci += 1
                continue
            t_new = min(max(t_new, 0.0), max(dur - 0.5, 0.0))
            break
        cap.set(cv2.CAP_PROP_POS_MSEC, t_new * 1000)
        ok, raw_new = cap.read()
        if not ok:
            print(f"Could not read {cam_clips[ci]} at {t_new:.0f} s")
            return False
        frame.update(
            img=hu.undistort_image(raw_new, lens) if lens else raw_new,
            raw=raw_new,
            clip=cam_clips[ci],
            t=round(t_new, 2),
            changed=True,
        )
        print(f"Frame: {frame['clip']} at {frame['t']:.0f} s")
        return True

    picks, skipped = {}, []
    if EDIT_POINTS and old.get("points") and not NEW_REFERENCE_FRAME:
        picks = {
            p["name"]: [float(v) for v in p["pixel"]]
            for p in old["points"]
            if p["name"] in ids
        }
        skipped = [x for x in old.get("skipped", []) if x in ids and x not in picks]
        print(f"Editing the {len(picks)} saved points (EDIT_POINTS = True)")
    history = []  # snapshots for undo
    state = {"mouse": None, "sel": None, "drag": False, "off": (0.0, 0.0)}

    def current():  # next unused letter
        return next((i for i in ids if i not in picks and i not in skipped), None)

    def near(x, y, r=25):
        hits = [(np.hypot(p[0] - x, p[1] - y), n) for n, p in picks.items()]
        hits = [h for h in hits if h[0] <= r]
        return min(hits)[1] if hits else None

    def snapshot():
        history.append(({n: p[:] for n, p in picks.items()}, skipped[:], state["sel"]))

    def redraw():
        vis = frame["img"].copy()
        for name, p in picks.items():
            q = tuple(int(round(v)) for v in p)
            col = (0, 255, 255) if name == state["sel"] else (0, 0, 255)
            cv2.circle(vis, q, 7, col, -1)
            cv2.putText(
                vis,
                name,
                (q[0] + 10, q[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 0),
                6,
            )
            cv2.putText(
                vis, name, (q[0] + 10, q[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3
            )
        cur = current()
        pt = meas["points"].get(cur, {}) if cur else {}
        lines = [
            (
                (
                    f"Click empty space = place {cur}"
                    + (f": {pt['desc']}" if pt.get("desc") else "")
                )
                if cur
                else "All 26 letters used"
            )
        ]
        if state["sel"]:
            x_, y_ = picks[state["sel"]]
            lines.append(
                f"Selected {state['sel']} at ({x_:.0f}, {y_:.0f}):  i/j/k/l = nudge 1 px up/left/down/right   x = delete"
            )
        lines.append(
            f"{len(picks)} points   drag a point = move it   s = skip {cur or '-'}   u = undo   q = save   Esc = quit without saving"
        )
        lines.append(
            f"Frame: {frame['clip'] or '?'} at {frame['t']:.0f} s   f / b = {FRAME_STEP_S:.0f} s later / earlier   F / B = {10 * FRAME_STEP_S:.0f} s"
        )
        for n, s_ in enumerate(lines):
            cv2.putText(
                vis, s_, (20, 50 + 45 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6
            )
            cv2.putText(
                vis,
                s_,
                (20, 50 + 45 * n),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 255),
                2,
            )
        if state["mouse"] is not None:  # magnifier
            x, y = state["mouse"]
            h, w = frame["img"].shape[:2]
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
        cv2.imshow("pick", vis)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (x, y)
            if state["drag"] and state["sel"]:
                picks[state["sel"]] = [x + state["off"][0], y + state["off"][1]]
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            n = near(x, y)
            if n:  # grab an existing point
                snapshot()
                state.update(sel=n, drag=True, off=(picks[n][0] - x, picks[n][1] - y))
            elif current():  # place the next letter
                snapshot()
                n = current()
                picks[n] = [float(x), float(y)]
                state["sel"] = n
                print(f"{n}: [{x}, {y}]")
            redraw()
        elif event == cv2.EVENT_LBUTTONUP and state["drag"]:
            state["drag"] = False
            x_, y_ = picks[state["sel"]]
            print(f"{state['sel']} moved to [{x_:.0f}, {y_:.0f}]")
            redraw()

    cv2.namedWindow("pick", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("pick", click)
    redraw()
    save = False
    nudge = {ord("i"): (0, -1), ord("k"): (0, 1), ord("j"): (-1, 0), ord("l"): (1, 0)}
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            save = True
            break
        if k == 27:
            break
        if k in nudge and state["sel"] in picks:
            snapshot()
            picks[state["sel"]][0] += nudge[k][0]
            picks[state["sel"]][1] += nudge[k][1]
            redraw()
        elif k == ord("x") and state["sel"] in picks:
            snapshot()
            print(f"deleted {state['sel']}")
            picks.pop(state["sel"])
            state["sel"] = None
            redraw()
        elif k == ord("s") and current():
            snapshot()
            print(f"{current()}: skipped")
            skipped.append(current())
            redraw()
        elif k in (ord("f"), ord("b"), ord("F"), ord("B")):
            step = FRAME_STEP_S * (10 if k in (ord("F"), ord("B")) else 1)
            if switch_frame(step if k in (ord("f"), ord("F")) else -step):
                redraw()
        elif k == ord("u") and history:
            prev_picks, prev_skipped, prev_sel = history.pop()
            picks.clear()
            picks.update(prev_picks)
            skipped[:] = prev_skipped
            state["sel"] = prev_sel if prev_sel in picks else None
            print("undo")
            redraw()
    cv2.destroyAllWindows()

    if not save:
        print("Quit without saving.")
        return
    if not picks:
        print("Nothing picked; nothing saved.")
        return
    # keep a copy of a picks file with other names (e.g. the old A1-B3 set) before replacing it
    if old and {p["name"] for p in old.get("points", [])} - set(ids):
        bak = out_path.with_name(
            f"{out_path.stem}_backup_{datetime.date.today().isoformat()}{out_path.suffix}"
        )
        if not bak.exists():
            bak.write_text(out_path.read_text())
            print(f"Backed up {out_path.name} -> {bak.name}")
    skipped = [i for i in skipped if i not in picks]
    if frame[
        "changed"
    ]:  # switched with f / b: the frame on screen becomes the reference frame
        cv2.imwrite(str(raw_path), frame["raw"])
        cv2.imwrite(str(ref_path), frame["img"])
        print(f"Reference frame is now {frame['clip']} at {frame['t']:.0f} s")
    out = {
        "camera_position_id": cfg["camera"],
        "clip_id": frame["clip"],
        "time_s": frame["t"],
        "reference_frame": ref_path.name,
        "frame_size": [frame["img"].shape[1], frame["img"].shape[0]],
        "undistorted": lens is not None,
        "lens_profile": lens["name"] if lens else None,
        "new_K": lens["new_K"].tolist() if lens else None,
        "points": [
            {"name": i, "pixel": picks[i], "use": "fit"} for i in ids if i in picks
        ],
        "skipped": skipped,  # letters deliberately skipped (unused letters after the last pick aren't listed)
    }
    json.dump(out, open(out_path, "w"), indent=1)
    print(
        f"Saved {out_path} ({len(picks)} points"
        + (f"; not picked: {out['skipped']}" if out["skipped"] else "")
        + ")"
    )
    export_picks(cfg, frame["img"], {i: picks[i] for i in ids if i in picks})


def export_picks(cfg, img, picks):
    """picked_points.jpg + check of field_measurements.yaml + field_sheet.pdf."""
    hd = cfg["homography_dir"]
    names = sorted(picks)
    chk = img.copy()
    for n in names:
        q = tuple(int(round(v)) for v in picks[n])
        cv2.circle(chk, q, 9, (0, 0, 255), -1)
        cv2.putText(
            chk, n, (q[0] + 12, q[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 7
        )
        cv2.putText(
            chk,
            n,
            (q[0] + 12, q[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (0, 0, 255),
            3,
        )
    cv2.imwrite(str(hd / "picked_points.jpg"), chk)
    print(f"Saved {hd / 'picked_points.jpg'} (the letters on the frame)")
    check_measurements_yaml(cfg, names)
    write_field_sheet(cfg, img, picks)


MEASUREMENTS_TEMPLATE = """# Tape measurements for {site} / {camera}
# Fill this in by hand. Points are the letters picked with 2.0_homo_pick_points.py
# (see homography/picked_points.jpg). All points are on the ground.
# One line per measurement: from point, to point, metres. Add as many as you have.
# Tip: each point needs measurements to two points that are already fixed (triangles).

camera_position_id: {camera}
date_measured: {date}   # day the tape measurements were taken
units: m

points:                 # optional notes per point
  A: ""
  B: ""

measurements:           # from point -> to point = metres
  # - {{from: A, to: B, m: 1.75}}

notes: ""
"""


def check_measurements_yaml(cfg, picked):
    """Create field_measurements.yaml from the template if missing; otherwise check it
    against the picked letters (unknown letters, missing values, which points the tape fixes).
    """
    import datetime

    import yaml

    path = cfg["homography_dir"] / "field_measurements.yaml"
    if not path.exists():
        path.write_text(
            MEASUREMENTS_TEMPLATE.format(
                site=cfg["site"],
                camera=cfg["camera"],
                date=datetime.date.today().isoformat(),
            )
        )
        print(f"Created {path} : fill in the measurements there")
        return
    m = yaml.safe_load(open(path)) or {}
    rows = m.get("measurements") or []
    bad, dists = [], []
    for r in rows:
        a, b, v = (
            str(r.get("from", "")).upper(),
            str(r.get("to", "")).upper(),
            r.get("m"),
        )
        if (
            a not in picked
            or b not in picked
            or not isinstance(v, (int, float))
            or v <= 0
        ):
            bad.append(r)
        else:
            dists.append([a, b, float(v)])
    print(f"{path.name}: {len(dists)} measurements between picked points")
    for r in bad:
        print(f"  check this line (letter not picked, or no number): {r}")
    if dists:
        rigid = _rigid_points(picked, dists)
        free = [n for n in picked if n not in rigid]
        print(
            f"  fixed by the tape alone: {', '.join(sorted(rigid)) or '-'}"
            + (
                f"; not yet: {', '.join(free)} (each needs measurements to 2 fixed points)"
                if free
                else ""
            )
        )


def write_field_sheet(cfg, img, picks, blank_rows=22):
    """Printable checks/field_sheet.pdf: page 1 = the frame with the letters (+ close-ups where
    points sit close together); page 2 = points list and a measurement table to fill in,
    pre-filled from field_measurements.yaml."""
    import datetime

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.patheffects as pe

    ypath = cfg["homography_dir"] / "field_measurements.yaml"
    y = (yaml.safe_load(open(ypath)) or {}) if ypath.exists() else {}
    notes = y.get("points") or {}
    rows = [r for r in (y.get("measurements") or []) if isinstance(r, dict)]
    names = sorted(picks)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    outline = [pe.withStroke(linewidth=3, foreground="white")]

    # clusters of points closer than 90 px get a close-up
    clusters, used = [], set()
    for n in names:
        if n in used:
            continue
        grp = [
            m
            for m in names
            if m not in used and np.hypot(*(np.array(picks[m]) - picks[n])) < 90
        ]
        if len(grp) > 1:
            clusters.append(grp)
            used |= set(grp)

    out = cfg["homography_dir"] / "field_sheet.pdf"
    title = f"{cfg['site']} / {cfg['camera']}  -  field sheet ({datetime.date.today().isoformat()})"
    with PdfPages(out) as pdf:
        # ---- page 1: frame + close-ups ----
        fig = plt.figure(figsize=(11, 8.5))
        n_c = len(clusters)
        top = fig.add_axes([0.03, 0.30 if n_c else 0.05, 0.94, 0.62 if n_c else 0.87])
        top.imshow(rgb)
        for n in names:
            x, yy = picks[n]
            top.plot(x, yy, "o", ms=5, color="#e34948", mec="white", mew=1)
            if not any(n in c for c in clusters):
                top.text(
                    x + 14,
                    yy - 14,
                    n,
                    fontsize=11,
                    fontweight="bold",
                    color="#e34948",
                    path_effects=outline,
                )
        for k, c in enumerate(clusters):
            cx, cy = np.mean([picks[m] for m in c], axis=0)
            top.text(
                cx + 30,
                cy - 30,
                f"close-up {k + 1}",
                fontsize=8,
                color="#2a78d6",
                path_effects=outline,
            )
        top.set_axis_off()
        fig.suptitle(title, x=0.03, ha="left", fontsize=13, fontweight="bold")
        for k, c in enumerate(clusters):
            ax = fig.add_axes(
                [0.03 + k * (0.94 / max(n_c, 1)), 0.03, 0.94 / max(n_c, 1) - 0.01, 0.24]
            )
            cx, cy = np.mean([picks[m] for m in c], axis=0)
            r = 110
            x0, x1 = int(max(0, cx - r)), int(min(W, cx + r))
            y0, y1 = int(max(0, cy - r * 0.7)), int(min(H, cy + r * 0.7))
            ax.imshow(rgb[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
            offs = [(-28, -12), (12, -12), (-28, 22), (12, 22)]
            for j, m in enumerate(sorted(c)):
                x, yy = picks[m]
                ax.plot(x, yy, "o", ms=7, color="#e34948", mec="white", mew=1.2)
                dx, dy = offs[j % 4]
                ax.text(
                    x + dx,
                    yy + dy,
                    m,
                    fontsize=12,
                    fontweight="bold",
                    color="#e34948",
                    path_effects=outline,
                )
            ax.set_title(
                f"close-up {k + 1}: {', '.join(sorted(c))}", fontsize=9, loc="left"
            )
            ax.set_axis_off()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- page 2: points + measurement table ----
        fig = plt.figure(figsize=(8.5, 11))
        fig.suptitle(title, x=0.06, ha="left", fontsize=12, fontweight="bold")
        ax = fig.add_axes([0.06, 0.70, 0.88, 0.24])
        ax.set_axis_off()
        ax.set_title(
            "Points (all on the ground)", loc="left", fontsize=11, fontweight="bold"
        )
        pt_rows = [[n, str(notes.get(n, "") or "")] for n in names]
        half = (len(pt_rows) + 1) // 2
        cells = [
            pt_rows[i] + (pt_rows[i + half] if i + half < len(pt_rows) else ["", ""])
            for i in range(half)
        ]
        t = ax.table(
            cellText=cells,
            colLabels=["Point", "Note", "Point", "Note"],
            loc="upper left",
            colWidths=[0.07, 0.43, 0.07, 0.43],
            cellLoc="left",
        )
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(1, 1.25)
        ax2 = fig.add_axes([0.06, 0.04, 0.88, 0.62])
        ax2.set_axis_off()
        ax2.set_title(
            "Tape measurements (metres)  -  copy into field_measurements.yaml as  - {from: A, to: B, m: 1.75}",
            loc="left",
            fontsize=10,
            fontweight="bold",
        )
        mrows = [
            [
                str(r.get("from", "")),
                str(r.get("to", "")),
                str(r.get("m", "")),
                "from yaml",
            ]
            for r in rows
        ]
        mrows += [["", "", "", ""] for _ in range(blank_rows)]
        t2 = ax2.table(
            cellText=mrows,
            colLabels=["From point", "To point", "Measurement (m)", "Notes"],
            loc="upper left",
            colWidths=[0.15, 0.15, 0.22, 0.48],
            cellLoc="left",
        )
        t2.auto_set_font_size(False)
        t2.set_fontsize(9)
        t2.scale(1, 1.55)
        pdf.savefig(fig)
        plt.close(fig)
    print(f"Saved {out} (printable: frame with letters + measurement table)")
    return out


def _rigid_points(names, dists):
    """Points whose position is fixed by the tape distances alone: start from one measured
    pair, then keep adding any point with >= 2 distances to points already fixed."""
    nbr = {n: set() for n in names}
    for a, b, _ in dists:
        nbr[a].add(b)
        nbr[b].add(a)
    best = set()
    for a, b, _ in dists:
        fixed = {a, b}
        grew = True
        while grew:
            grew = False
            for n in names:
                if n not in fixed and len(nbr[n] & fixed) >= 2:
                    fixed.add(n)
                    grew = True
        if len(fixed) > len(best):
            best = fixed
    return best


def legacy_mode(cfg):
    frame = sorted(cfg["frames_dir"].glob("*.png"))[FRAME_INDEX]

    img = cv2.imread(str(frame))
    ref_path = cfg["calib_dir"] / "reference_frame.png"
    if not ref_path.exists():  # keep the frame the points were picked on
        cv2.imwrite(str(ref_path), img)
        print(f"Saved {ref_path}")

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"[{x}, {y}]")
            cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow("frame", img)

    cv2.namedWindow("frame", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("frame", click)
    cv2.imshow("frame", img)
    cv2.waitKey(0)  # press any key to close
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cfg = load_config(SITE, CAMERA)
    if EXPORT_ONLY:
        pj = json.load(open(cfg["homography_dir"] / "homo_pick_points.json"))
        export_picks(
            cfg,
            cv2.imread(
                str(
                    cfg["homography_dir"]
                    / pj.get("reference_frame", "reference_frame.png")
                )
            ),
            {p["name"]: p["pixel"] for p in pj["points"]},
        )
    elif cfg["lens_profile"]:
        field_mode(cfg)  # own site: pick points A-Z
    else:
        legacy_mode(cfg)  # WILDTRACK
