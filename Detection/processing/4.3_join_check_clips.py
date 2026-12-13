"""4.3 Join check clips: short labelled videos of the tracker's riskiest joins, to check by eye.

HOW TO USE: set SITE, CAMERA and DATE in SETTINGS below, connect the footage drive, then press Run
(play button). No Terminal input. Watch the clips and fill in checklist.csv (correct y/n, note).

Kinds of item (KINDS), chosen over every clip of the camera position on DATE:
    stop   the N_STOP longest "stop" joins (reason = stop in <clip>_joins.csv, by gap_s):
           PAD_S before the gap to PAD_S after it
    held   the N_HELD longest held stretches (runs of position_held in <clip>_tracks.csv: the
           person was followed by box overlap + hue while their feet were hidden): PAD_S before to
           PAD_S after; stretches longer than 2 x HELD_EDGE_S are cut to their first and last
           HELD_EDGE_S with a card between
    link   chapter links (7.0's rule_results/day/<site>_<date>_<camera>_chapter_links.csv): the
           N_LINK_LOW lowest-confidence ones and every link with no distance (dist_m empty: joined
           by overlap at the chapter edge): the end of chapter N (from PAD_S before the person's
           last sighting), a card, then the start of chapter N+1 (to PAD_S after the first sighting)
    same_spot  the N_SAME_SPOT longest same-spot rejoins (reason = same_spot, by gap_s): a sitter
           covered by passers-by; gaps longer than 2 x PAD_S are cut around the end and the restart
    same_spot_image  the same for same-spot rejoins in the image (no ground position)
    estimated  N_ESTIMATED joins that used an estimated ground point (people hidden behind people),
           a fixed random sample (ESTIMATED_PICK): from <clip>_joins.csv (estimated = True) when 4.0 stitches with them, else
           the joins they WOULD make (<clip>_joins_if_estimated.csv, not made: the two pieces keep
           their own ids; coloured by their raw ids)
    HELD_TRACKS: particular tracks' longest held stretches, e.g. to re-check a fix

Drawing (as TRACKING.md "Checking joins by eye"): the item's person thick, piece A orange
(before the join / trusted position / chapter N), piece B cyan (after the join / position held /
chapter N+1); obstructions outlined magenta; everyone else thin grey with their track id. For held
stretches a small orange cross marks the last trusted foot point (where the track is held).

READS   <CAMERA>/detections/<clip_id>_tracks.csv, _joins.csv (4.0), <CAMERA>/obstructions_px.json (3.2),
        rule_results/day/<tag>_chapter_links.csv (7.0), the footage (manifest + paths.yaml)
WRITES  <CAMERA>/checks/join_check_<today>/<kind><rank>_<clip>_track<id>_....mp4 and checklist.csv
        (git-ignored: the clips show identifiable people). A folder that already has a checklist.csv
        (filled in by hand) is never overwritten: the new set goes to join_check_<today>_2, _3, ...
"""
from pathlib import Path
import sys
import csv
import json
import datetime
import textwrap
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
from project_config import load_config, clip_path, keep_awake

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
DATE = "2026-12-02"  # the recording day (all its clips; chapter links come from 7.0's day files)
KINDS = ["stop", "held", "link"]  # any of "stop", "held", "link", "same_spot", "same_spot_image", "estimated"
N_SAME_SPOT = 10  # longest same-spot rejoins
N_ESTIMATED = 10  # joins that used (or would use) an estimated ground point ...
ESTIMATED_PICK = "random"  # ... "random" (a fixed random sample: what they typically look like) or "farthest"
HELD_TRACKS = []  # extra held stretches by track, e.g. [("01ag", 1040)] (clip suffix, 4.0 track id)
N_STOP = 10  # longest "stop" joins
N_HELD = 10  # longest held stretches
N_LINK_LOW = 10  # lowest-confidence chapter links (plus every link with no distance)
LINKS_NO_DIST = True  # also every chapter link with dist_m empty
PAD_S = 5.0  # seconds shown before and after each item
HELD_EDGE_S = 10.0  # long held stretches: show their first and last this many seconds
CARD_S = 1.5  # length of the card between cut segments
SCALE = 0.5  # output size (0.5 of the 2.7K frame)
OUT_NAME = None  # None = join_check_<today>
KEEP_AWAKE = True  # True: keep the Mac from sleeping until this finishes (like `caffeinate`)
# ===========================================================================

TODAY = datetime.date.today().isoformat()
ORANGE, CYAN, MAGENTA, GREY = (0, 140, 255), (255, 220, 0), (255, 0, 255), (170, 170, 170)
TRACK_COLS = ["frame", "t_s", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "track_id", "track_id_raw", "position_held"]


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def short(clip_id):
    return clip_id.rsplit("_", 1)[-1]


# ------------------------------------------------------------------ choosing items
def pick_stops(cfg, clips):
    J = []
    for c in clips:
        p = cfg["detections_dir"] / f"{c}_joins.csv"
        if p.exists():
            j = pd.read_csv(p)
            J.append(j[j.reason == "stop"].assign(clip_id=c))
    if not J:
        return []
    J = pd.concat(J).nlargest(N_STOP, "gap_s")
    return [dict(kind="stop", clip_id=r.clip_id, track=int(r.track_id), t_a=r.t_end, t_b=r.t_start,
                 detail=f"gap {r.gap_s:.1f} s, {r.dist_m:.1f} m, conf {r.confidence:.2f}",
                 tag=f"gap{r.gap_s:.0f}s", segs=[(r.clip_id, r.t_end - PAD_S, r.t_start + PAD_S)])
            for r in J.itertuples()]


def pick_same_spot(cfg, clips, reason="same_spot"):
    J = []
    for c in clips:
        p = cfg["detections_dir"] / f"{c}_joins.csv"
        if p.exists():
            j = pd.read_csv(p)
            J.append(j[j.reason == reason].assign(clip_id=c))
    if not J:
        return []
    J = pd.concat(J).nlargest(N_SAME_SPOT, "gap_s")
    out = []
    for r in J.itertuples():
        segs = ([(r.clip_id, r.t_end - PAD_S, r.t_start + PAD_S)] if r.gap_s <= 2 * PAD_S
                else [(r.clip_id, r.t_end - PAD_S, r.t_end + PAD_S), (r.clip_id, r.t_start - PAD_S, r.t_start + PAD_S)])
        dist = f"{r.dist_m:.2f} m" if pd.notna(r.dist_m) else "same spot in the image"
        out.append(dict(kind=reason, clip_id=r.clip_id, track=int(r.track_id), t_a=r.t_end, t_b=r.t_start,
                        detail=f"hidden {r.gap_s:.1f} s, {dist}, conf {r.confidence:.2f}",
                        tag=f"gap{r.gap_s:.0f}s", segs=segs))
    return out


def pick_estimated(cfg, clips):
    J = []
    for c in clips:
        jp, ip = cfg["detections_dir"] / f"{c}_joins.csv", cfg["detections_dir"] / f"{c}_joins_if_estimated.csv"
        j = pd.read_csv(jp) if jp.exists() else pd.DataFrame()
        if "estimated" in j and j["estimated"].astype(bool).any():
            J.append(j[j["estimated"].astype(bool)].assign(clip_id=c, made=True))
        elif ip.exists():
            J.append(pd.read_csv(ip).assign(clip_id=c, made=False, track_id=-1))
    if not J:
        return []
    J = pd.concat(J)
    J = (J.nlargest(N_ESTIMATED, "dist_m") if ESTIMATED_PICK == "farthest"
         else J.sample(min(N_ESTIMATED, len(J)), random_state=0).sort_values("dist_m"))
    out = []
    for r in J.itertuples():
        segs = ([(r.clip_id, r.t_end - PAD_S, r.t_start + PAD_S)] if r.gap_s <= 2 * PAD_S
                else [(r.clip_id, r.t_end - PAD_S, r.t_end + PAD_S), (r.clip_id, r.t_start - PAD_S, r.t_start + PAD_S)])
        out.append(dict(kind="estimated", clip_id=r.clip_id, track=int(r.from_raw), raw_a=int(r.from_raw), raw_b=int(r.to_raw),
                        t_a=r.t_end, t_b=r.t_start,
                        detail=f"{'made' if r.made else 'NOT made (what-if)'}: raw {r.from_raw} -> {r.to_raw}, {r.reason}, "
                               f"gap {r.gap_s:.1f} s, {r.dist_m:.1f} m, conf {r.confidence:.2f}",
                        tag=f"{r.dist_m:.0f}m" + ("" if r.made else "_whatif"), segs=segs))
    return out


def held_runs(df):
    d = df[df.track_id >= 0].sort_values(["track_id", "frame"])
    h = d.position_held.astype(str).eq("True")
    new = (h != h.shift(fill_value=False)) | (d.track_id != d.track_id.shift())
    d = d.assign(run=new.cumsum())[h]
    r = d.groupby("run").agg(track=("track_id", "first"), t0=("t_s", "first"), t1=("t_s", "last"), n=("frame", "size"))
    return r.assign(dur=r.t1 - r.t0)


def pick_held(cfg, clips, tracks, only=None):
    R = pd.concat([held_runs(tracks[c]).assign(clip_id=c) for c in clips])
    if only is None:
        R = R.nlargest(N_HELD, "dur")
    else:  # [(clip suffix, track)]: each track's longest held stretch
        want = {(f"{SITE}_{DATE.replace('-', '')}_{CAMERA}_{c}", int(t)) for c, t in only}
        R = R[[(c, int(t)) in want for c, t in zip(R.clip_id, R.track)]].sort_values("dur").groupby(["clip_id", "track"]).tail(1)
    out = []
    for r in R.itertuples():
        if r.dur > 2 * HELD_EDGE_S:
            segs = [(r.clip_id, r.t0 - PAD_S, r.t0 + HELD_EDGE_S), (r.clip_id, r.t1 - HELD_EDGE_S, r.t1 + PAD_S)]
        else:
            segs = [(r.clip_id, r.t0 - PAD_S, r.t1 + PAD_S)]
        out.append(dict(kind="held", clip_id=r.clip_id, track=int(r.track), t_a=r.t0, t_b=r.t1,
                        detail=f"held {r.dur:.0f} s ({r.n} detections)", tag=f"held{r.dur:.0f}s", segs=segs))
    return out


def pick_links(cfg):
    p = cfg["site_dir"] / "rule_results" / "day" / f"{cfg['site']}_{DATE.replace('-', '')}_{cfg['camera']}_chapter_links.csv"
    if not p.exists():
        print(f"No {p.name}: run 7.0 first; skipping chapter links")
        return []
    L = pd.read_csv(p)
    pick = L.nsmallest(N_LINK_LOW, "confidence")
    if LINKS_NO_DIST:
        pick = pd.concat([pick, L[L.dist_m.isna()]])
    pick = pick[~pick.index.duplicated()].sort_values("confidence")
    out = []
    for r in pick.itertuples():
        dist = "no distance (overlap)" if pd.isna(r.dist_m) else f"{r.dist_m:.1f} m"
        out.append(dict(kind="link", clip_id=r.clip_a, clip_b=r.clip_b, track=int(r.track_a), track_b=int(r.track_b),
                        t_a=r.t_end_a, t_b=r.t_start_b,
                        detail=f"{short(r.clip_a)} track {r.track_a} -> {short(r.clip_b)} track {r.track_b}, {r.by}, "
                               f"gap {r.gap_s:.1f} s, {dist}, conf {r.confidence:.2f}, boundary {r.clock_boundary}",
                        tag=("nodist_" if pd.isna(r.dist_m) else "") + f"conf{r.confidence:.2f}",
                        segs=[(r.clip_a, r.t_end_a - PAD_S, None), (r.clip_b, 0.0, r.t_start_b + PAD_S)]))
    return out


# ------------------------------------------------------------------ drawing
def piece(item, clip_id, b):
    """'A', 'B' or None: is this detection the item's person, and which piece."""
    t = b.t_s
    if item["kind"] == "link":
        if clip_id == item["clip_id"] and b.track_id == item["track"]:
            return "A"
        if clip_id == item["clip_b"] and b.track_id == item["track_b"]:
            return "B"
        return None
    if item["kind"] == "estimated":  # the pieces may not be joined: by raw id
        return "A" if b.track_id_raw == item["raw_a"] else ("B" if b.track_id_raw == item["raw_b"] else None)
    if b.track_id != item["track"]:
        return None
    if item["kind"] == "held":
        return "B" if str(b.position_held) == "True" else "A"
    return "A" if t <= item["t_a"] + 1e-6 else ("B" if t >= item["t_b"] - 1e-6 else "A")


def label(item, p):
    if item["kind"] == "held":
        return f"TRACK {item['track']} " + ("HELD" if p == "B" else "trusted")
    if item["kind"] == "link":
        return f"TRACK {item['track'] if p == 'A' else item['track_b']} " + ("chapter N" if p == "A" else "chapter N+1")
    return f"TRACK {item['track']} piece {p}"


def phase(item, clip_id, t):
    k = item["kind"]
    if k in ("stop", "same_spot", "same_spot_image", "estimated"):
        return "piece A" if t <= item["t_a"] else ("GAP" if t < item["t_b"] else "piece B")
    if k == "held":
        return "before hold" if t < item["t_a"] else ("HELD" if t <= item["t_b"] else "after hold")
    return "chapter N (end)" if clip_id == item["clip_id"] else "chapter N+1 (start)"


def card(vw, W, H, fps_out, lines):
    img = np.zeros((H, W, 3), np.uint8)
    lines = [w for s in lines for w in textwrap.wrap(s, 56)]
    for i, s in enumerate(lines):
        cv2.putText(img, s, (40, H // 2 - 20 + 40 * i), 0, 1.0, (255, 255, 255), 2)
    for _ in range(max(1, int(CARD_S * fps_out))):
        vw.write(img)


def render(item, cfg, tracks, obstructions, path_of, out):
    vw, fps_out, W, H = None, None, None, None
    held_cross = None
    for n, (clip_id, s0, s1) in enumerate(item["segs"]):
        df, grid, step = tracks[clip_id], grids[clip_id][0], grids[clip_id][1]
        cap = cv2.VideoCapture(str(path_of(clip_id)))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if vw is None:
            W, H = int(cap.get(3) * SCALE), int(cap.get(4) * SCALE)
            fps_out = fps / step
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))
        if n:
            if item["kind"] == "link":
                card(vw, W, H, fps_out, [f"... chapter boundary {short(item['clip_id'])} -> {short(clip_id)} ...", item["detail"]])
            else:
                card(vw, W, H, fps_out, [f"... {mmss(item['segs'][n - 1][2])} -> {mmss(s0)} cut ...", item["detail"]])
        f0 = int(max(0.0, s0) * fps)
        f0 = int(grid[min(len(grid) - 1, np.searchsorted(grid, f0))]) if len(grid) else f0
        f1 = n_total - 1 if s1 is None else min(n_total - 1, int(s1 * fps))
        rows = df[(df.frame >= f0) & (df.frame <= f1)].groupby("frame")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f1 + 1):
            if (f - f0) % step:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.resize(img, (W, H))
            for p in obstructions:
                cv2.polylines(img, [np.round(p * SCALE).astype(np.int32)], True, MAGENTA, 2)
            g = rows.get_group(f) if f in rows.groups else df.iloc[:0]
            for b in g.itertuples():
                x1, y1, x2, y2 = (int(v * SCALE) for v in (b.x1, b.y1, b.x2, b.y2))
                p = piece(item, clip_id, b)
                if p:
                    col = ORANGE if p == "A" else CYAN
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 4)
                    cv2.putText(img, label(item, p), (x1, max(20, y1 - 8)), 0, 0.8, col, 2)
                    if item["kind"] == "held" and p == "A" and np.isfinite([b.foot_x, b.foot_y]).all():
                        held_cross = (int(b.foot_x * SCALE), int(b.foot_y * SCALE))
                elif b.track_id >= 0:
                    cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
                    cv2.putText(img, str(b.track_id), (x1, max(12, y1 - 4)), 0, 0.45, (200, 200, 200), 1)
            t = f / fps
            if item["kind"] == "held" and held_cross and item["t_a"] <= t <= item["t_b"]:
                cv2.drawMarker(img, held_cross, ORANGE, cv2.MARKER_CROSS, 18, 2)
            hdr = f"{short(clip_id)} {mmss(t)}  {item['kind']} track {item['track']}: {phase(item, clip_id, t)} | {item['detail']}"
            cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(img, hdr[:150], (10, 24), 0, 0.6, (255, 255, 255), 2)
            vw.write(img)
        cap.release()
    vw.release()


# ------------------------------------------------------------------ main
grids = {}


def main():
    cfg = load_config(SITE, CAMERA)
    tag = DATE.replace("-", "")
    clips = sorted(p.name[: -len("_tracks.csv")] for p in cfg["detections_dir"].glob(f"{SITE}_{tag}_{CAMERA}_*_tracks.csv"))
    if not clips:
        raise SystemExit(f"No 4.0 tracks for {SITE} {CAMERA} on {DATE}")
    tracks = {}
    for c in clips:
        df = pd.read_csv(cfg["detections_dir"] / f"{c}_tracks.csv", usecols=TRACK_COLS)
        tracks[c] = df
        grid = np.sort(df.frame.unique())
        grids[c] = (grid, int(np.median(np.diff(grid))) if len(grid) > 1 else 1)
    op = cfg["calib_dir"] / "obstructions_px.json"
    obstructions = [np.array(o["polygon"], float) for o in json.load(open(op))["obstructions"]] if op.exists() else []

    paths = {}

    def path_of(c):
        if c not in paths:
            p = Path(clip_path(cfg, c)[1])
            if not p.exists():
                raise SystemExit(f"Footage not found: {p} (connect the footage drive)")
            paths[c] = p
        return paths[c]

    pickers = {"stop": lambda: pick_stops(cfg, clips), "held": lambda: pick_held(cfg, clips, tracks),
               "link": lambda: pick_links(cfg), "same_spot": lambda: pick_same_spot(cfg, clips),
               "same_spot_image": lambda: pick_same_spot(cfg, clips, "same_spot_image"),
               "estimated": lambda: pick_estimated(cfg, clips)}
    items = [it for k in KINDS for it in pickers[k]()]
    if HELD_TRACKS:
        extra = pick_held(cfg, clips, tracks, only=HELD_TRACKS)
        for it in extra:
            it["name_kind"] = "heldtrack"
        items += extra
    out_dir = cfg["checks_dir"] / (OUT_NAME or f"join_check_{TODAY}")
    base, k = out_dir, 2
    while (out_dir / "checklist.csv").exists():  # never overwrite a checklist filled in by hand
        out_dir = base.parent / f"{base.name}_{k}"
        k += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    rank = {}
    rows = []
    for it in items:
        nk = it.get("name_kind", it["kind"])
        rank[nk] = rank.get(nk, 0) + 1
        k = rank[nk]
        if it["kind"] == "link":
            name = f"link{k:02d}_{short(it['clip_id'])}-{short(it['clip_b'])}_track{it['track']}-{it['track_b']}_{it['tag']}.mp4"
        else:
            name = f"{nk}{k:02d}_{short(it['clip_id'])}_track{it['track']}_{mmss(it['t_a']).replace(':', 'm')}_{it['tag']}.mp4"
        render(it, cfg, tracks, obstructions, path_of, out_dir / name)
        print("wrote", name)
        rows.append({"file": name, "kind": nk, "clip_id": it["clip_id"], "track_id": it["track"],
                     "at": mmss(it["t_a"]), "detail": it["detail"], "correct": "", "note": ""})
    with open(out_dir / "checklist.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} clips + checklist.csv in {out_dir}")


if __name__ == "__main__":
    keep_awake(KEEP_AWAKE)
    main()
