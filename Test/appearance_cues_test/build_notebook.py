"""Writes appearance_cues_test.ipynb from the cells below (as Test/pose3d_test/build_notebook.py does).
Edit the cells here, then:
    python build_notebook.py            writes the notebook
    python build_notebook.py --quick    writes it, then runs the quick pass (Step 1 + part A on 30 s) in a kernel
    python build_notebook.py --run      writes it, then runs the whole notebook in a kernel (outputs kept)
Opening the notebook and pressing Run All does the same as --run."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = []
QUICK_END = "# ---- end of the quick pass ----"


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("""
# Appearance cues test: colour signatures, crown colour, background reference

**Question:** before 4.0 changes, do richer colour signatures, head (crown) colour and a background reference
help tracking? **This is a test only**: nothing in the pipeline changes. The variants are re-implemented in
`appearance_lib.py` from the pipeline's own constants (`tracking_utils`, `groundbased_tracker`).

| Part | Asks | Answers from |
|---|---|---|
| 1. Background | One reference per camera position from every clip, masked by track: ghosts? does it shift over the day? | cam01c, all clips |
| A. Separation | Same person vs a different person nearby: which signature tells them apart? | CVAT ground truth: cam01c sitters_01ae, cam01a label_S1_2fps |
| B. Your verdicts | The joins you checked: would each variant still pass the right ones and refuse the wrong ones? | `checks/join_check_*/checklist.csv` |
| C. Coverage | How often is each part (and the crown) usable, by distance? How much does masking remove? | sitters_01ae window |
| D. Occupancy | Over a track break: is the spot still occupied (stayed) or empty (left)? | sitters_01ae GT, same-spot / held cases |
| E. Misses | Foreground blobs the size of a person with no detection (flags only, for review) | sitters_01ae, full_01ad |
| F. Cost | Decoding, background, signatures: minutes per 9-minute clip | timings here |

**Signature variants** (each unmasked and background-masked): V0 = today's 16 hue + 3 grey; V1 = 16 hue + 5 grey;
V2 = 16 hue x light / dark + 5 grey; V3 = V2 with muted colours kept in decent light (S >= 35 where V >= 70);
+H = any of these plus crown colour as a 4th part. Distance = `_hue_dist` (mean Bhattacharyya over shared parts).

**Rules** (decided): the detector leads (the background never adds or removes a detection); one background per
camera position; masks by track (boxes carried over gaps, dilated, weak tracks included); weighted median
(weight = 1 - coverage; too little clean weight = background unknown); crown only, never the face; shadows aren't
foreground; only numbers are kept, apart from the background images and review sheets in `Outputs/` (git-ignored
by `Test/*/Outputs/`).

Frames are read **only where needed** (background samples, and short windows around each case at process fps).
Press Run All. The report is `Outputs/appearance_cues_report_<date>.md`.
""")

md("## 0. Setup")
code("""
%matplotlib inline
import sys, json, time, datetime, math, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath

def find_repo_root(start=Path.cwd()):
    for p in [start, *start.parents]:
        if (p / "project_config.py").exists():
            return p
    raise SystemExit("Open this notebook from inside the Negotiating-Space repo")

ROOT = find_repo_root()
TEST = ROOT / "Test" / "appearance_cues_test"
for p in (TEST, ROOT, ROOT / "Detection" / "features"):
    sys.path.insert(0, str(p))
import appearance_lib as al
import body_geometry as bg
from height_map import HeightMap
from project_config import load_config, load_calibration, clip_path, keep_awake
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
""")

md("### Settings\n\nEverything you might change lives here.")
code("""
SITE, CAMERA = "nycmancolumbuspark", "cam01c"
SECOND_CAMERA = "cam01a"          # only for the cam01a ID ground truth (part A); skipped if its clips aren't on the drive
BG_SAMPLE_EVERY_S = 10            # one frame per 10 s across every clip at the position
BG_TIME_BINS = [None, "1h"]       # None = one reference; "1h" = per clock hour; compare both
MASK_DILATE = 0.10                # x box height
MIN_CLEAN_WEIGHT = 5.0            # summed weight below this = background unknown
FG_THRESH = 30                    # colour distance from the background: CIE76 Delta E in Lab (L 0-100)
SHADOW_V = (0.4, 0.9)
SKIN_HUE = (0, 25)                # OpenCV hue (0-179)
HEAD_MIN_PX = [30, 50, 150]       # compare
WINDOW_PAD_S = 3                  # seconds read around each case

# added for this test (not in the brief)
QUICK = False                     # quick pass: background every 60 s, part A on the first 30 s of sitters_01ae, then stop
BG_SCALE = 0.5                    # the background is built at half resolution (GoPro 4:2:0 colour is half resolution anyway)
COVER_FULL_CONF = 0.5             # a track whose median confidence is >= this covers its pixels fully; weaker ones partly
SHADOW_H, SHADOW_S = 10, 40       # shadow test: hue (OpenCV units) and saturation may differ by at most this
UNKNOWN_FALLBACK = 0.5            # a part with more than this share of its pixels on unknown background stays unmasked
GT_SAMPLE = "sitters_01ae_0000-0200"
SECOND_GT_SAMPLE = "label_S1_2fps"
FLAG_SAMPLE = "full_01ad_0200-0400_1fps"
GT_IOU = 0.5                      # GT box <-> 4.0 detection
SIG_HALF_S = 1.5                  # part A: a person's signature = their raw track's detections within this of the GT frame
SAME_DT_S = (1, 30)               # same-person pairs: this far apart in time
DIFF_DT_S, DIFF_M = 10, 3.0       # different-person (hard) pairs: within this time and ground distance
SIG_S = 3.0                       # part B: A's last / B's first seconds (as 4.0's track_table)
OCC_MIN_GAP_S = 1.0               # part D: breaks shorter than this are skipped
OCC_LEFT_S = 10                   # ... a person who left: occupancy measured over this long after the break
OCC_HELD_S = 30                   # ... held cases: the first this many seconds of the hold
EMPTY_MAX = 8                     # ... controls: up to this many background-sample frames per sitter box with no track over it
BLOB_H, BLOB_W = (0.35, 1.3), (0.15, 1.2)  # part E: blob height / width vs the expected standing height there
BLOB_MIN_PX = 150                 # ... and at least this many full-resolution pixels
MAX_SHEET = 30
N_BOOT = 200
KEEP_AWAKE = True
""")

code("""
TODAY = datetime.date.today().isoformat()
if QUICK:
    BG_SAMPLE_EVERY_S = 60
OUT = TEST / "Outputs" / ("quick" if QUICK else "")
OUT.mkdir(parents=True, exist_ok=True)
cfg = load_config(SITE, CAMERA)
if not cfg["footage_root"] or not Path(cfg["footage_root"]).exists():
    raise SystemExit(f"The footage drive isn't mounted ({cfg['footage_root']}): stopping (no run with missing frames)")
print("footage drive:", cfg["footage_root"])
AWAKE = keep_awake(KEEP_AWAKE)

src40 = (ROOT / "Detection" / "processing" / "4.0_process_footage.py").read_text()
STITCH_TAU = float(re.search(r"STITCH_TAU = \\(?\\s*([\\d.]+)", src40).group(1))
SAME_SPOT_TAU = float(re.search(r"SAME_SPOT_IMAGE_TAU = ([\\d.]+)", src40).group(1))
print(f"current limits (4.0): stitch {STITCH_TAU}, same-spot {SAME_SPOT_TAU}")

DEC = al.Decoder()
TIMES = {}
KEY_COLS = ["tr_idx", "clip_id", "frame", "det", "t_s", "track_id", "track_id_raw", "conf", "x1", "y1", "x2", "y2",
            "foot_y", "ground_x", "ground_y", "est_x", "est_y"]
_TR = {}

def tracks(cfg_, cid):
    \"\"\"4.0's tracks file of a clip (cached), with tr_idx and each detection's overlap with another (as clean_parts).\"\"\"
    key = (cfg_["camera"], cid)
    if key not in _TR:
        tr = al.load_tracks(cfg_, cid)
        tr["tr_idx"] = tr.index
        tr["ovl"] = al.tu.overlaps(tr)
        _TR[key] = tr
    return _TR[key]

def position(cfg_, camera):
    sa = json.load(open(cfg_["calib_dir"] / "study_area_px.json"))
    fs = tuple(sa["frame_size"])
    cam = bg.bundle_camera(load_calibration(camera, SITE), fs)
    return fs, MPath(np.array(sa["polygon"], float)), cam, HeightMap.load(cfg_)

FRAME_SIZE, AREA, CAM, HMAP = position(cfg, CAMERA)
MAN = al.manifest_rows(SITE, CAMERA)
print(f"{CAMERA}: {len(MAN)} tracked clips, frame {FRAME_SIZE}")
""")

md("""
## 1. The background reference (per camera position)

One frame every `BG_SAMPLE_EVERY_S` across every clip at the position. Each frame's pixels count with weight
1 - coverage, where coverage comes from every track's box (carried across gaps, dilated by `MASK_DILATE` x box height;
weak tracks cover partly). Weighted median per pixel and channel; less than `MIN_CLEAN_WEIGHT` frames of clean weight =
background unknown.
""")
code("""
def bg_plan(man, cfg_, every_s):
    rows = []
    for _, m in man.iterrows():
        cid = m.clip_id
        if not (cfg_["detections_dir"] / f"{cid}_tracks.csv").exists():
            continue
        fps = float(m.fps)
        step = int(round(fps / float(m.process_fps))) if m.process_fps else 5
        a = float(m.usable_start_s or 0)
        b = float(m.usable_end_s or m.duration_s)
        for t in np.arange(a + every_s / 2, b, every_s):
            f = int(round(t * fps / step)) * step
            clock = al.clock_s(m.start_time) + f / fps
            rows.append({"clip_id": cid, "frame": f, "t_s": f / fps, "clock_s": clock, "hour": int(clock // 3600)})
    return pd.DataFrame(rows)

def build_background(cfg_, camera, man, every_s, bins):
    t0 = time.perf_counter()
    plan = bg_plan(man, cfg_, every_s)
    W, H = FRAME_SIZE if camera == CAMERA else position(cfg_, camera)[0]
    Ws, Hs = int(round(W * BG_SCALE)), int(round(H * BG_SCALE))
    N = len(plan)
    stack = np.zeros((N, Hs, Ws, 3), np.uint8)
    w8 = np.zeros((N, Hs, Ws), np.uint8)
    got = np.zeros(N, bool)
    n_boxes = []
    for cid, g in plan.groupby("clip_id", sort=False):
        tr = tracks(cfg_, cid)
        boxes = al.track_boxes_at(tr, g.frame, MASK_DILATE, COVER_FULL_CONF)
        _, path = clip_path(cfg_, cid)
        k_of = {int(f): k for k, f in zip(g.index, g.frame)}
        for f, img in DEC.frames(path, g.frame):
            k = k_of[f]
            stack[k] = cv2.resize(img, (Ws, Hs), interpolation=cv2.INTER_AREA)
            cov = al.coverage_map(boxes[f], (Hs, Ws), BG_SCALE)
            w8[k] = np.round((1 - cov) * 255).astype(np.uint8)
            got[k] = True
            n_boxes.append(len(boxes[f]))
        print(f"  {cid}: {len(g)} frames")
    t_read = time.perf_counter() - t0
    sels = {"all": got}
    if "1h" in bins:
        for h in sorted(plan.hour.unique()):
            sels[f"{h:02d}h"] = got & (plan.hour == h).to_numpy()
    res = al.weighted_median(stack, w8, list(sels.values()))
    BGs = {}
    for (name, sel), (img, wsum) in zip(sels.items(), res):
        BGs[name] = al.Background(img, wsum, MIN_CLEAN_WEIGHT, BG_SCALE, (W, H), FG_THRESH, SHADOW_V, SHADOW_H,
                                  SHADOW_S, name=name)
        cv2.imwrite(str(OUT / f"bg_{camera}_{name}.png"), img)
        cv2.imwrite(str(OUT / f"bg_samples_{camera}_{name}.png"),
                    np.clip(wsum / max(1, sel.sum()) * 255, 0, 255).astype(np.uint8))
        cv2.imwrite(str(OUT / f"bg_unknown_{camera}_{name}.png"), (wsum < MIN_CLEAN_WEIGHT).astype(np.uint8) * 255)
        np.savez_compressed(OUT / f"bg_{camera}_{name}.npz", img=img, wsum=wsum, frames=int(sel.sum()))
    t_all = time.perf_counter() - t0
    keep = np.linspace(0, N - 1, 3).round().astype(int)
    info = {"frames": int(got.sum()), "planned": N, "read_s": t_read, "median_s": t_all - t_read, "total_s": t_all,
            "boxes_per_frame": float(np.mean(n_boxes)) if n_boxes else 0, "samples": stack[keep].copy(),
            "sample_rows": plan.iloc[keep], "mean_weight": float(w8[got].mean() / 255)}
    del stack, w8
    return plan, BGs, info

with_hours = [b for b in BG_TIME_BINS if b]
PLAN, BG, BGINFO = build_background(cfg, CAMERA, MAN, BG_SAMPLE_EVERY_S, with_hours)
TIMES["background"] = BGINFO
print(f"background {CAMERA}: {BGINFO['frames']} frames in {BGINFO['read_s']:.0f} s reading + {BGINFO['median_s']:.0f} s "
      f"median; bins: {list(BG)}; mean clean weight per frame {BGINFO['mean_weight']:.2f}")
for name, b in BG.items():
    print(f"  {name}: unknown {b.unknown.mean():.1%} of the frame; median clean weight {np.median(b.wsum):.0f} frames")
print(DEC.summary())
""")

md("""
### Check sheet: background beside raw frames, unknown mask, possible ghosts

A **ghost** is a person baked into the background (someone who sat still through most samples while their track was
weak or missing). The detector is run once on each background image: any person it finds there is a ghost candidate.
""")
code("""
def ghost_check(B, cam_name):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "Test" / "capture_settings_test" / "yolov8m-pose.pt"))
    full = cv2.resize(B.img, (B.W, B.H), interpolation=cv2.INTER_LINEAR)
    dev = al.tu.pick_device()
    boxes, conf, kps = al.tu.detect(model, full, al.tu.imgsz_for(full.shape), 0.2, dev)
    rows = []
    for b, c in zip(boxes, conf):
        foot = ((b[0] + b[2]) / 2, b[3])
        a, d = int(b[0] * BG_SCALE), int(b[1] * BG_SCALE)
        e, f = int(b[2] * BG_SCALE) + 1, int(b[3] * BG_SCALE) + 1
        rows.append({"bin": B.name, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "conf": float(c),
                     "in_study_area": bool(AREA.contains_point(foot)) if cam_name == CAMERA else None,
                     "band": str(al.band_of(b[3], B.H)),
                     "clean_weight_median": float(np.median(B.wsum[d:f, a:e])) if f > d and e > a else np.nan})
    return pd.DataFrame(rows, columns=["bin", "x1", "y1", "x2", "y2", "conf", "in_study_area", "band", "clean_weight_median"])

GHOSTS = pd.concat([ghost_check(B, CAMERA) for B in BG.values()], ignore_index=True)
print("ghost candidates (the detector finds a person in the background):")
print(GHOSTS.round(2).to_string() if len(GHOSTS) else "  none")

def check_sheet(BGs, info, ghosts, cam_name, path):
    B = BGs["all"]
    panels = []
    g = B.img.copy()
    for _, r in ghosts[ghosts.bin == "all"].iterrows():
        cv2.rectangle(g, (int(r.x1 * BG_SCALE), int(r.y1 * BG_SCALE)), (int(r.x2 * BG_SCALE), int(r.y2 * BG_SCALE)), (0, 0, 255), 2)
    panels.append((g, "background (all clips); red = ghost candidates"))
    for img, (_, r) in zip(info["samples"], info["sample_rows"].iterrows()):
        panels.append((img, f"raw {r.clip_id[-4:]} {r.t_s:.0f} s"))
    over = B.img.copy()
    over[B.unknown] = (0.4 * over[B.unknown] + [0, 0, 150]).astype(np.uint8)
    panels.append((over, f"unknown (red): {B.unknown.mean():.1%}"))
    hours = [k for k in BGs if k != "all"]
    if len(hours) >= 2:
        de = al.lab_delta_e(BGs[hours[0]].img, BGs[hours[-1]].img)
        panels.append((cv2.applyColorMap(np.clip(de * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
                       f"Delta E {hours[0]} vs {hours[-1]} (x4)"))
    else:
        panels.append((cv2.cvtColor(np.clip(B.wsum / B.wsum.max() * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), "clean weight"))
    fig, axes = plt.subplots(2, 3, figsize=(24, 9))
    for ax, (im, title) in zip(axes.flat, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print("check sheet:", path)

check_sheet(BG, BGINFO, GHOSTS, CAMERA, OUT / f"bg_check_{CAMERA}.png")
""")

md("""
### How much does the background shift across the day?

Delta E between the time-binned references, inside the study area, by distance band (pixels on known background
only). A shift above `FG_THRESH` would turn background into foreground under the single reference.
""")
code("""
def day_shift(BGs):
    Hs, Ws = BGs["all"].img.shape[:2]
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    inside = AREA.contains_points(np.c_[xx.ravel() / BG_SCALE, yy.ravel() / BG_SCALE]).reshape(Hs, Ws)
    band = al.band_of(yy / BG_SCALE, FRAME_SIZE[1])
    names = list(BGs)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = BGs[names[i]], BGs[names[j]]
            de = al.lab_delta_e(A.img, B.img)
            ok = inside & ~A.unknown & ~B.unknown
            for bn in ("all", "far", "middle", "near"):
                m = ok if bn == "all" else ok & (band == bn)
                if m.any():
                    rows.append({"pair": f"{names[i]} vs {names[j]}", "band": bn, "median_dE": np.median(de[m]),
                                 "p90_dE": np.percentile(de[m], 90), "share_over_fg_thresh": (de[m] > FG_THRESH).mean(),
                                 "pixels": int(m.sum())})
    return pd.DataFrame(rows)

SHIFT = day_shift(BG)
print(SHIFT.round(3).to_string() if len(SHIFT) else "one bin only")
""")

md("""
## A. Same person versus a different person nearby (CVAT ground truth)

GT boxes are matched to 4.0's detections (IoU >= `GT_IOU`). A person's signature at a GT frame is the mean over
their raw track's detections within `SIG_HALF_S` (like 4.0's 3-second end signatures). **Same** pairs: one GT person,
1-30 s apart. **Different (hard)** pairs: two GT people within 3 m on the ground and 10 s. AUC = chance a different
pair is farther apart than a same pair. "Calibrated" limit = the limit at which a variant passes the same share of
same-person pairs as V0 unmasked does at today's limit; the share of different pairs it then passes is the fair
comparison (false joins at equal recall).
""")
code("""
def sample_window(cfg_, name):
    d = cfg_["review_dir"] / name
    man = json.load(open(d / "label_manifest.json"))
    fps = float(man["clip_fps"])
    return d, man, fps

def sitter_breaks(tr, gt, fps, t0, t1):
    \"\"\"Track breaks in the window whose person is in the GT, labelled stayed / left from the GT (part D).\"\"\"
    w = tr[(tr.t_s >= t0) & (tr.t_s <= t1)]
    RT = al.raw_track_table(w, fps)
    gt = gt.assign(t=gt.clip_frame / fps)
    gtimes = np.sort(gt.t.unique())
    rows = []
    for a, r in RT.iterrows():
        if r.t1 >= t1 - OCC_MIN_GAP_S:
            continue
        k = np.argmin(np.abs(gtimes - r.t1))
        if abs(gtimes[k] - r.t1) > 0.6:
            continue
        G = gt[gt.t == gtimes[k]]
        iou = al.tu.iou_matrix(r.box1[None], G[["x1", "y1", "x2", "y2"]].to_numpy(float))[0]
        if not len(iou) or iou.max() < 0.3:
            continue
        gid = int(G.gt_id.iloc[int(np.argmax(iou))])
        after = gt[(gt.gt_id == gid) & (gt.t > r.t1 + 0.05) & (gt.t <= r.t1 + OCC_LEFT_S)]
        at_spot = al.tu.iou_matrix(after[["x1", "y1", "x2", "y2"]].to_numpy(float), r.box1[None])[:, 0] >= 0.3 if len(after) else np.array([])
        if not len(after) or at_spot.mean() <= 0.2:
            label, end = "left", min(r.t1 + OCC_LEFT_S, t1)
        elif at_spot.mean() >= 0.6:
            nxt = RT[(RT.t0 > r.t1) & (RT.index != a)]
            nxt = nxt[[al.tu.iou_matrix(b[None], r.box1[None])[0, 0] >= 0.3 for b in nxt.box0]] if len(nxt) else nxt
            end = min(nxt.t0.min() if len(nxt) else np.inf, r.t1 + 30, t1)
            label = "stayed"
        else:
            continue
        if end - r.t1 < OCC_MIN_GAP_S:
            continue
        rows.append({"case": f"sitters:{a}", "source": "sitters_01ae GT", "clip_id": tr.clip_id.iloc[0], "a_raw": int(a),
                     "gt_id": gid, "t_end": r.t1, "t_start": end, "label": label, "box": r.box1})
    return pd.DataFrame(rows)

def measure_gt_sample(cfg_, camera, name, BGs, plan_hours, window_s=None, breaks=False, flagger=None):
    d, man, fps = sample_window(cfg_, name)
    cid = man["clip_id"]
    gt = al.read_cvat(d / "annotations_gt.zip", man["frames"])
    tr = tracks(cfg_, cid)
    t0 = min(man["frames"]) / fps
    t1 = max(man["frames"]) / fps if window_s is None else t0 + window_s
    gt = gt[gt.clip_frame / fps <= t1 + 1e-6]
    win = tr[(tr.t_s >= t0 - SIG_HALF_S) & (tr.t_s <= t1 + SIG_HALF_S)]
    B = sitter_breaks(tr, gt, fps, t0, t1) if breaks else pd.DataFrame()
    jobs = {}
    for f, idx in win.groupby("frame").indices.items():
        jobs[int(f)] = {"sig": win.index[idx], "occ": [], "flag": False}
    step = int(np.median(np.diff(np.sort(tr.frame.unique()))))
    for _, b in B.iterrows():
        for f in range(int(math.ceil(b.t_end * fps / step)) * step, int(b.t_start * fps) + 1, step):
            if f / fps > b.t_end:
                jobs.setdefault(f, {"sig": [], "occ": [], "flag": False})["occ"].append((b.case, b.box, b.a_raw))
    if flagger is not None:
        for f in gt.clip_frame.unique():
            jobs.setdefault(int(f), {"sig": [], "occ": [], "flag": False})["flag"] = True
    clock0 = al.clock_s(al.manifest_rows(SITE, camera).set_index("clip_id").start_time[cid])
    hours = [k for k in BGs if k != "all"]
    def bgs_for(f):
        h = f"{int((clock0 + f / fps) // 3600):02d}h"
        return {"all": BGs["all"], **({"hour": BGs[h]} if h in BGs else {})}
    store = al.SigStore(SKIN_HUE, UNKNOWN_FALLBACK)
    _, path = clip_path(cfg_, cid)
    tt = time.perf_counter(); s0 = DEC.s
    occ, flags = al.process_frames(DEC, path, tr, jobs, bgs_for, store, KEY_COLS, MASK_DILATE, flagger)
    wall = time.perf_counter() - tt
    T = store.table()
    T["ovl"] = tr.loc[T.tr_idx, "ovl"].to_numpy()
    T["band"] = al.band_of(T.y2, FRAME_SIZE[1] if camera == CAMERA else position(cfg_, camera)[0][1])
    timing = {"frames": len(jobs), "detections": len(T), "wall_s": wall, "decode_s": DEC.s - s0,
              "sig_s": store.t_sig, "fg_s": store.t_fg}
    return {"gt": gt, "tr": tr, "T": T, "H": store.hists(), "fps": fps, "man": man, "breaks": B, "occ": pd.DataFrame(occ),
            "flags": pd.DataFrame(flags), "timing": timing, "clip_id": cid}

def part_a(S, frame_h):
    T, H, tr, gt = S["T"], S["H"], S["tr"], S["gt"]
    pos = pd.Series(np.arange(len(T)), index=T.tr_idx.to_numpy())
    Mt = al.gt_detection_matches(gt, tr.loc[T.tr_idx], GT_IOU)
    rows = []
    by_raw = tr.loc[T.tr_idx].groupby("track_id_raw").indices
    trT = tr.loc[T.tr_idx]
    for _, m in Mt.iterrows():
        r = tr.loc[m.tr_idx]
        idx = by_raw.get(r.track_id_raw, []) if r.track_id_raw >= 0 else []
        cand = trT.iloc[idx] if len(idx) else trT.loc[[m.tr_idx]]
        cand = cand[(cand.t_s - r.t_s).abs() <= SIG_HALF_S]
        win = [int(pos[i]) for i in cand.tr_idx if i in pos.index]
        gx = r.ground_x if np.isfinite(r.ground_x) else r.est_x
        gy = r.ground_y if np.isfinite(r.ground_y) else r.est_y
        rows.append({"gt_id": m.gt_id, "t": r.t_s, "gx": gx, "gy": gy, "foot_y": r.y2, "win": set(win), "group": win})
    M = pd.DataFrame(rows)
    P = al.build_pairs(M, SAME_DT_S, DIFF_DT_S, DIFF_M)
    P["band"] = al.band_of(P.foot_y, frame_h)
    for mode, var, hm in al.CONFIGS:
        U = al.usable(T, T.ovl.to_numpy(), mode, hm, var)
        parts = al.BODY + (("head_crown",) if hm else ())
        Sg = al.window_sigs(H, U, M.group.tolist(), mode, var, parts)
        P[al.config_name(mode, var, hm)] = al.pair_dist(Sg, Sg, P.i.to_numpy(), P.j.to_numpy())
    return M, P

def summarize_a(P, people, boot=True):
    base = P["V0 unmasked"].to_numpy()
    s_all = P.same.to_numpy()
    rows = []
    b0 = base[s_all][np.isfinite(base[s_all])]
    q_base = {lim: np.mean(b0 <= lim) for lim in (STITCH_TAU, SAME_SPOT_TAU)}  # shares over comparable pairs
    for mode, var, hm in al.CONFIGS:
        name = al.config_name(mode, var, hm)
        d = P[name].to_numpy()
        for bn in ("all", "far", "middle", "near"):
            m = np.ones(len(P), bool) if bn == "all" else (P.band == bn).to_numpy()
            s, df = d[m & s_all], d[m & ~s_all]
            s, df = s[np.isfinite(s)], df[np.isfinite(df)]  # shares below are over the pairs whose colours compare
            row = {"config": name, "band": bn, "same_pairs": len(s), "diff_pairs": len(df),
                   "not_comparable": float(np.mean(~np.isfinite(d[m]))) if m.any() else np.nan,
                   "AUC": al.auc(s, df)}
            for lim, tag in ((STITCH_TAU, "stitch"), (SAME_SPOT_TAU, "same_spot")):
                row[f"same_pass_{tag}"] = np.mean(s <= lim) if len(s) else np.nan
                row[f"diff_pass_{tag}"] = np.mean(df <= lim) if len(df) else np.nan
                # calibrated limit: the limit at which this config passes V0's share of same pairs (all bands)
                dsa = d[s_all]
                dsa = dsa[np.isfinite(dsa)]
                cal = np.quantile(dsa, min(1, q_base[lim])) if len(dsa) else np.nan
                row[f"limit_cal_{tag}"] = cal
                row[f"diff_pass_cal_{tag}"] = np.mean(df <= cal) if len(df) else np.nan
            if bn == "all" and boot:
                lo, hi = al.boot_auc(P, d, people, N_BOOT)
                row["AUC_lo"], row["AUC_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)

FL_A = None if QUICK else al.MissFlagger(CAM, HMAP, AREA, FRAME_SIZE, MASK_DILATE, BLOB_H, BLOB_W, BLOB_MIN_PX, clip_id="01ae")
SA = measure_gt_sample(cfg, CAMERA, GT_SAMPLE, BG, PLAN, window_s=30 if QUICK else None, breaks=not QUICK, flagger=FL_A)
TIMES["A_window"] = SA["timing"]
MA, PA = part_a(SA, FRAME_SIZE[1])
SUMA = summarize_a(PA, sorted(MA.gt_id.unique()), boot=not QUICK)
print(f"{GT_SAMPLE}: {len(SA['gt'])} GT boxes of {SA['gt'].gt_id.nunique()} people; {len(MA)} matched to detections; "
      f"pairs: {int(PA.same.sum())} same, {int((~PA.same).sum())} different (hard)")
print(SA["timing"])
cols = ["config", "same_pairs", "diff_pairs", "AUC", "same_pass_stitch", "diff_pass_stitch", "same_pass_same_spot",
        "diff_pass_same_spot", "limit_cal_stitch", "diff_pass_cal_stitch", "limit_cal_same_spot", "diff_pass_cal_same_spot"]
print(SUMA[SUMA.band == "all"][cols + (["AUC_lo", "AUC_hi"] if "AUC_lo" in SUMA else [])].round(3).to_string())
""")

md("### Time per decoded frame and an estimate for the full run")
code("""
def estimate_full():
    \"\"\"Minutes for the full run, from the timings so far (frames planned at the full settings).\"\"\"
    seek_s = TIMES["background"]["read_s"] / max(1, TIMES["background"]["frames"])
    full_bg = len(bg_plan(MAN, cfg, 10))
    ta = TIMES["A_window"]
    per_frame = ta["wall_s"] / max(1, ta["frames"])
    d, man, fps = sample_window(cfg, GT_SAMPLE)
    trw = tracks(cfg, man["clip_id"])
    a_frames = trw[trw.t_s <= max(man["frames"]) / fps + 1.5].frame.nunique()
    # cases: about 90 windows of (gap + 2 x pad) s at process fps, plus 11 held stretches of OCC_HELD_S, plus cam01a
    case_s = 90 * (2 * WINDOW_PAD_S + 10) + 11 * OCC_HELD_S
    case_frames = case_s * 9.59
    cam01a_bg = 300
    e_frames = 120
    mins = {"background cam01c": full_bg * seek_s / 60 + TIMES["background"]["median_s"] / 60 * 4,
            "A + D + E window (cam01c)": a_frames * per_frame / 60,
            "B + D cases": case_frames * per_frame * 0.6 / 60,
            "cam01a background + A": (cam01a_bg * seek_s + 300 * per_frame) / 60,
            "E full_01ad": e_frames * 0.25 / 60}
    return mins, seek_s, per_frame

EST, SEEK_S, PER_FRAME = estimate_full()
print(DEC.summary())
print(f"background frame (seek + read): {SEEK_S * 1000:.0f} ms; a window frame at process fps (decode + signatures of "
      f"every detection): {PER_FRAME * 1000:.0f} ms")
for k, v in EST.items():
    print(f"  {k}: ~{v:.1f} min")
print(f"estimated full run: ~{sum(EST.values()):.0f} min")
""" + "\n" + QUICK_END)

md("""
### Second camera: cam01a (label_S1_2fps)

The same separation test on cam01a's own ground truth, with cam01a's own background (one reference).
""")
code("""
SB_ = None
cfg2 = load_config(SITE, SECOND_CAMERA) if SECOND_CAMERA else None
if cfg2 is not None:
    d2, man2, _ = sample_window(cfg2, SECOND_GT_SAMPLE)
    try:
        clip_path(cfg2, man2["clip_id"])
        ok2 = (d2 / "annotations_gt.zip").exists()
    except SystemExit as e:
        ok2 = False
        print("cam01a skipped:", e)
    if ok2:
        FS2, AREA2, CAM2, HMAP2 = position(cfg2, SECOND_CAMERA)
        MAN2 = al.manifest_rows(SITE, SECOND_CAMERA)
        PLAN2, BG2, BGINFO2 = build_background(cfg2, SECOND_CAMERA, MAN2, BG_SAMPLE_EVERY_S, [])
        TIMES["background_cam01a"] = BGINFO2
        print(f"background {SECOND_CAMERA}: {BGINFO2['frames']} frames; unknown {BG2['all'].unknown.mean():.1%}")
        GH2 = ghost_check(BG2["all"], SECOND_CAMERA)
        check_sheet(BG2, BGINFO2, GH2, SECOND_CAMERA, OUT / f"bg_check_{SECOND_CAMERA}.png")
        SB_ = measure_gt_sample(cfg2, SECOND_CAMERA, SECOND_GT_SAMPLE, BG2, PLAN2)
        MB_, PB_ = part_a(SB_, FS2[1])
        SUMB_ = summarize_a(PB_, sorted(MB_.gt_id.unique()))
        print(f"{SECOND_GT_SAMPLE}: {len(SB_['gt'])} GT boxes of {SB_['gt'].gt_id.nunique()} people; {len(MB_)} matched; "
              f"pairs: {int(PB_.same.sum())} same, {int((~PB_.same).sum())} different")
        print(SUMB_[SUMB_.band == "all"][cols].round(3).to_string())
""")

md("""
## B. Your verdicts on the joins, re-scored

Every checklist row with a verdict is found again in the current run (clip, the time A ends, the gap, the distance
and box heights; the old track ids changed since). Rows that can't be found unambiguously are listed and left out.
Each variant's distance between A's last and B's first 3 s is compared with today's limit for that kind of join
(same-spot kinds 0.35, the others 0.20) and with its calibrated limit from part A. `unresolved` and refused cases have
no verdict: listed separately as "what the variant would say".
""")
code("""
CHK = al.load_checklists(cfg["checks_dir"])
CHK["role"] = CHK.kind.map(al.case_role)
_J = {}
def joins_of(cid):
    if cid not in _J:
        dd = cfg["detections_dir"]
        _J[cid] = (al.raw_track_table(tracks(cfg, cid), None), pd.read_csv(dd / f"{cid}_joins.csv"),
                   pd.read_csv(dd / f"{cid}_possible_links.csv"))
    return _J[cid]

CASES = []
for i, r in CHK[CHK.role.isin(["join", "unresolved", "held"])].iterrows():
    RT, J, Pl = joins_of(r.clip_id)
    if r.role == "join":
        L = al.locate_join(r, RT, J, Pl)
    elif r.role == "held":
        L = al.locate_held(r, tracks(cfg, r.clip_id), RT)
    else:
        dt = al.parse_detail(r.detail)
        L = al.locate_unresolved(r, RT, dt["spot"]) if dt["spot"] else None
    L = L or {"found_in": "not found"}
    CASES.append({"case": f"{r.check}:{i}", "check": r.check, "kind": r.kind, "role": r.role, "clip_id": r.clip_id,
                  "at": r["at"], "verdict": r.verdict, "note": r.note, **L})
CASES = pd.DataFrame(CASES)
CASES["usable"] = CASES.a_raw.notna()
CASES["same_spot_kind"] = [al.same_spot_kind(k, n if isinstance(n, str) else "") for k, n in zip(CASES.kind, CASES.now)]
print(CHK.role.value_counts().to_string())
print("found again:", CASES.groupby(["role", "found_in"]).size().to_string())

def case_jobs():
    \"\"\"Frames to read per clip: [t_end - pad, t_start + pad] at process fps; signatures of A's last / B's first SIG_S;
    occupancy over the gap (same-spot kinds, guard cases, unresolved refused) or the first OCC_HELD_S of a hold.\"\"\"
    jobs = {}
    for _, c in CASES[CASES.usable].iterrows():
        tr = tracks(cfg, c.clip_id)
        fps = float(MAN.set_index("clip_id").fps[c.clip_id])
        step = int(round(fps / float(tr.process_fps.iloc[0])))
        J = jobs.setdefault(c.clip_id, {})
        a, b = int(c.a_raw), int(c.b_raw)
        if c.role == "held":
            ta, tb = c.t_end, min(c.t_start, c.t_end + OCC_HELD_S)
            box = tr[(tr.track_id_raw == a) & (tr.t_s >= ta)].iloc[0][["x1", "y1", "x2", "y2"]].to_numpy(float)
            for f in range(int(math.ceil(ta * fps / step)) * step, int(tb * fps) + 1, step):
                J.setdefault(f, {"sig": [], "occ": [], "flag": False})["occ"].append((c.case, box, a))
            continue
        if "overlap" in c.kind:
            A = tr[(tr.track_id_raw == a) & ((tr.t_s - c.t_end).abs() <= SIG_S / 2)]
            B = tr[(tr.track_id_raw == b) & ((tr.t_s - c.t_end).abs() <= SIG_S / 2)]
        else:
            A = tr[(tr.track_id_raw == a) & (tr.t_s >= c.t_end - SIG_S) & (tr.t_s <= c.t_end)]
            B = tr[(tr.track_id_raw == b) & (tr.t_s >= c.t_start) & (tr.t_s <= c.t_start + SIG_S)]
        for f, g in pd.concat([A, B]).groupby("frame"):
            J.setdefault(int(f), {"sig": [], "occ": [], "flag": False})["sig"] = list(J.get(int(f), {}).get("sig", [])) + list(g.index)
        occ = c.same_spot_kind or "guard" in c.kind or "refused" in c.kind
        if occ and c.t_start - c.t_end >= OCC_MIN_GAP_S and len(A):
            box = A.iloc[-1][["x1", "y1", "x2", "y2"]].to_numpy(float)
            for f in range(int(math.ceil(c.t_end * fps / step)) * step, int(c.t_start * fps) + 1, step):
                if c.t_end < f / fps < c.t_start:
                    J.setdefault(f, {"sig": [], "occ": [], "flag": False})["occ"].append((c.case, box, a))
        for f in range(int((c.t_end - WINDOW_PAD_S) * fps / step) * step, int((c.t_start + WINDOW_PAD_S) * fps) + 1, step):
            J.setdefault(max(0, f), {"sig": [], "occ": [], "flag": False})
    return jobs

CJOBS = case_jobs()
print("frames to read for the cases:", {k[-4:]: len(v) for k, v in CJOBS.items()}, "total", sum(len(v) for v in CJOBS.values()))
""")
code("""
TB_parts, HB_parts, OCC_parts = [], [], []
tt = time.perf_counter(); s0 = DEC.s
for cid, J in CJOBS.items():
    tr = tracks(cfg, cid)
    for f in J:
        J[f]["sig"] = sorted(set(J[f]["sig"]))
    m = MAN.set_index("clip_id").loc[cid]
    clock0, fps = al.clock_s(m.start_time), float(m.fps)
    def bgs_for(f, clock0=clock0, fps=fps):
        h = f"{int((clock0 + f / fps) // 3600):02d}h"
        return {"all": BG["all"], **({"hour": BG[h]} if h in BG else {})}
    store = al.SigStore(SKIN_HUE, UNKNOWN_FALLBACK)
    _, path = clip_path(cfg, cid)
    occ, _ = al.process_frames(DEC, path, tr, J, bgs_for, store, KEY_COLS, MASK_DILATE)
    T = store.table()
    if len(T):
        T["ovl"] = tr.loc[T.tr_idx, "ovl"].to_numpy()
        TB_parts.append(T)
        HB_parts.append(store.hists())
    OCC_parts.append(pd.DataFrame(occ))
    print(f"  {cid[-4:]}: {len(J)} frames, {len(T)} detections measured")
TIMES["B_cases"] = {"frames": sum(len(v) for v in CJOBS.values()), "wall_s": time.perf_counter() - tt, "decode_s": DEC.s - s0}
TB = pd.concat(TB_parts, ignore_index=True)
HB = {k: np.concatenate([h[k] for h in HB_parts]) for k in HB_parts[0]}
OCCB = pd.concat(OCC_parts, ignore_index=True) if OCC_parts else pd.DataFrame()
print(TIMES["B_cases"])
""")
code("""
def case_distances():
    rows = []
    TBk = TB.reset_index(drop=True)
    key = {(c, int(r)): k for k, (c, r) in enumerate(zip(TBk.clip_id, TBk.tr_idx))}
    U_all = {(m, v, hm): al.usable(TBk, TBk.ovl.to_numpy(), m, hm, v) for m, v, hm in al.CONFIGS}
    for _, c in CASES[CASES.usable & (CASES.role != "held")].iterrows():
        tr = tracks(cfg, c.clip_id)
        a, b = int(c.a_raw), int(c.b_raw)
        if "overlap" in c.kind:
            A = tr[(tr.track_id_raw == a) & ((tr.t_s - c.t_end).abs() <= SIG_S / 2)]
            B = tr[(tr.track_id_raw == b) & ((tr.t_s - c.t_end).abs() <= SIG_S / 2)]
        else:
            A = tr[(tr.track_id_raw == a) & (tr.t_s >= c.t_end - SIG_S) & (tr.t_s <= c.t_end)]
            B = tr[(tr.track_id_raw == b) & (tr.t_s >= c.t_start) & (tr.t_s <= c.t_start + SIG_S)]
        ga = [key[(c.clip_id, int(i))] for i in A.index if (c.clip_id, int(i)) in key]
        gb = [key[(c.clip_id, int(i))] for i in B.index if (c.clip_id, int(i)) in key]
        row = {"case": c.case, "band": str(al.band_of(A.y2.iloc[-1] if len(A) else np.nan, FRAME_SIZE[1]))}
        for (m, v, hm), U in U_all.items():
            parts = al.BODY + (("head_crown",) if hm else ())
            S = al.window_sigs(HB, U, [ga, gb], m, v, parts)
            row[al.config_name(m, v, hm)] = float(al.pair_dist(S, S, np.array([0]), np.array([1]))[0])
        rows.append(row)
    return pd.DataFrame(rows)

DB = CASES.merge(case_distances(), on="case", how="inner")
CAL = SUMA[SUMA.band == "all"].set_index("config")
NAMES = [al.config_name(*c) for c in al.CONFIGS]

def b_table(DBj):
    rows = []
    lim_nom = np.where(DBj.same_spot_kind, SAME_SPOT_TAU, STITCH_TAU)
    base = DBj["V0 unmasked"].to_numpy() <= lim_nom
    same, diff = (DBj.verdict == "same").to_numpy(), (DBj.verdict == "different").to_numpy()
    for name in NAMES:
        d = DBj[name].to_numpy()
        lim_cal = np.where(DBj.same_spot_kind, CAL.limit_cal_same_spot[name], CAL.limit_cal_stitch[name])
        for tag, lim in (("today's limits", lim_nom), ("calibrated limits", lim_cal)):
            ok = d <= lim
            comp = np.isfinite(d)
            rows.append({"config": name, "limits": tag,
                         "right joins still passed": f"{int((ok & same).sum())} of {int(same.sum())}",
                         "wrong joins refused": f"{int((~ok & comp & diff).sum())} of {int(diff.sum())}",
                         "no colour to compare": int((~comp & (same | diff)).sum()),
                         "flips vs today: right now refused": int((base & ~ok & same).sum()),
                         "right now passed": int((~base & ok & same).sum()),
                         "wrong now passed": int((~base & ok & diff).sum()),
                         "wrong now refused": int((base & ~ok & comp & diff).sum())})
    return pd.DataFrame(rows)

JUDGED = DB[(DB.role == "join") & DB.verdict.isin(["same", "different"])]
BT = b_table(JUDGED)
chk = JUDGED[np.isfinite(JUDGED.hue_now.astype(float))]
print(f"judged joins re-scored: {len(JUDGED)} ({int((JUDGED.verdict == 'same').sum())} right, "
      f"{int((JUDGED.verdict == 'different').sum())} wrong); sanity: V0 unmasked vs 4.0's stored hue distance, "
      f"median |diff| {np.median(np.abs(chk['V0 unmasked'] - chk.hue_now.astype(float))):.3f} over {len(chk)}")
print(BT[BT.limits == "today's limits"].to_string())
UNRES = DB[DB.role == "unresolved"][["case", "kind", "clip_id", "at", "a_raw", "b_raw", "V0 unmasked", "V0 masked",
                                      "V3 unmasked", "V3 masked", "V3+H50 masked", "note"]]
print(UNRES.round(3).to_string())
""")

md("""
## C. Coverage: which parts are usable, how much masking removes, where crown colour stops

From every detection in the sitters_01ae window. A body part is usable as in `clean_parts` (keypoints, at least
`PART_MIN_PX` pixels, overlap < 0.3), counting only foreground pixels when masked. Crown: chromatic, non-skin pixels.
GoPro video is 4:2:0: a head 8 px wide carries only about 4 x 4 colour samples.
""")
code("""
def coverage(T):
    rows = []
    U = {m: al.usable(T, T.ovl.to_numpy(), m, None, "V0") for m in ("raw", "fg")}
    for bn in ("all", "far", "middle", "near"):
        m = np.ones(len(T), bool) if bn == "all" else (T.band == bn).to_numpy()
        row = {"band": bn, "detections": int(m.sum()), "head_w_median_px": float(np.nanmedian(T.head_w[m]))}
        for p in al.BODY:
            row[f"{p} usable"] = U["raw"][p][m].mean()
            row[f"{p} usable masked"] = U["fg"][p][m].mean()
            nr, nf = T[f"{p}_n_raw"].to_numpy(float)[m], T[f"{p}_n_fg"].to_numpy(float)[m]
            fb = T.get(f"{p}_fallback", pd.Series(False, index=T.index)).fillna(False).to_numpy(bool)[m]
            ok = np.isfinite(nr) & (nr > 0) & ~fb
            row[f"{p} px removed by mask"] = 1 - np.nansum(nf[ok]) / max(1, np.nansum(nr[ok]))
            for t in al.FG_SENS:
                nt = T.get(f"{p}_n_de{t}", pd.Series(np.nan, index=T.index)).to_numpy(float)[m]
                row[f"{p} px kept at dE>{t}"] = np.nansum(nt[ok]) / max(1, np.nansum(nr[ok]))
            row[f"{p} px kept at dE>{FG_THRESH}"] = np.nansum(nf[ok]) / max(1, np.nansum(nr[ok]))
            row[f"{p} on unknown background"] = float(np.nanmean(fb[np.isfinite(nr) & (nr > 0)])) if (np.isfinite(nr) & (nr > 0)).any() else np.nan
        for hm in HEAD_MIN_PX:
            for v in ("V0", "V3"):
                row[f"crown usable >= {hm} px ({v})"] = (T[f"crown_chroma_raw_{v}"].fillna(0).to_numpy()[m] >= hm).mean()
        row["crown found (kp1-4)"] = T.head_crown_kpok.fillna(False).to_numpy(bool)[m].mean()
        rows.append(row)
    return pd.DataFrame(rows)

def crown_by_width(T):
    bins = [0, 8, 12, 16, 20, 30, 1e9]
    lab = ["<8", "8-12", "12-16", "16-20", "20-30", ">=30"]
    w = pd.cut(T.head_w, bins, labels=lab, right=False)
    rows = []
    for b in lab:
        m = (w == b).to_numpy()
        if not m.any():
            continue
        row = {"head width px": b, "detections": int(m.sum())}
        for hm in HEAD_MIN_PX:
            row[f"usable >= {hm}"] = (T.crown_chroma_raw_V0.fillna(0).to_numpy()[m] >= hm).mean()
        row["median chromatic px (V0)"] = float(np.median(T.crown_chroma_raw_V0.fillna(0).to_numpy()[m]))
        row["median chromatic px (V3)"] = float(np.median(T.crown_chroma_raw_V3.fillna(0).to_numpy()[m]))
        rows.append(row)
    return pd.DataFrame(rows)

COV = coverage(SA["T"])
CROWN = crown_by_width(SA["T"])
mask_diff = {p: SA["T"].get(f"{p}_mask_diff_hour", pd.Series(dtype=float)).sum() / max(1, SA["T"][f"{p}_n_raw"].sum())
             for p in al.BODY}
print(COV.round(3).T.to_string())
print(CROWN.round(3).to_string())
print("one reference vs the per-hour reference: share of part pixels whose foreground label differs:",
      {k: round(v, 4) for k, v in mask_diff.items()})
""")

md("""
## D. Still there or left: occupancy over a break

Foreground share inside the person's last box over the hidden gap, at process fps. `occ_free` counts only the box's
pixels no other detection covers (the people hiding the sitter are not evidence); frames with less than 20% of the
box uncovered are "covered" (no evidence). Labels: the sitters_01ae GT (stayed = their next GT boxes are on the spot;
left = absent or elsewhere), your verdicts on same-spot / guard joins (stayed), and the held cases (stayed).
""")
code("""
def empty_controls():
    # Controls for 'left': each sitters_01ae break box, on background-sample frames from the whole day where no track
    # covers it (tracks carried over their gaps, so a hidden sitter still covers it). A proxy for an empty spot: a
    # sitter missed by every track at that moment would count as empty here.
    boxes = SA["breaks"].drop_duplicates("a_raw")
    if not len(boxes):
        return pd.DataFrame()
    out = []
    for cid, g in PLAN.groupby("clip_id"):
        tr = tracks(cfg, cid)
        TBX = al.track_boxes_at(tr, g.frame, 0.0, COVER_FULL_CONF)
        jobs = {}
        for _, b in boxes.iterrows():
            n = 0
            for f in g.frame:
                tb = TBX[int(f)]
                hit = len(tb) and ((np.minimum(tb[:, 2], b.box[2]) > np.maximum(tb[:, 0], b.box[0]))
                                   & (np.minimum(tb[:, 3], b.box[3]) > np.maximum(tb[:, 1], b.box[1]))).any()
                if not hit and n < max(1, EMPTY_MAX // PLAN.clip_id.nunique() + 1):
                    jobs.setdefault(int(f), {"sig": [], "occ": [], "flag": False})["occ"].append((f"{b.case}:empty", b.box, -2))
                    n += 1
        if jobs:
            _, path = clip_path(cfg, cid)
            occ, _ = al.process_frames(DEC, path, tr, jobs, lambda f: {"all": BG["all"]}, al.SigStore(SKIN_HUE, UNKNOWN_FALLBACK), KEY_COLS)
            out.extend(occ)
    return pd.DataFrame(out)

CTRL = empty_controls()
print(f"empty-spot controls: {len(CTRL)} box-frames for {CTRL.case.nunique() if len(CTRL) else 0} sitter boxes")

def occupancy_cases():
    Bk = SA["breaks"][["case", "source", "clip_id", "t_end", "t_start", "label"]] if len(SA["breaks"]) else pd.DataFrame()
    occ_sa = SA["occ"]
    Ck = CASES[CASES.usable & ((CASES.role == "held") | (CASES.same_spot_kind | CASES.kind.str.contains("guard|refused")))].copy()
    Ck["source"] = Ck.role.map({"held": "held (your check)", "join": "join (your verdict)", "unresolved": "unresolved (your note)"})
    Ck["label"] = np.where(Ck.role == "held", "stayed",
                  np.where((Ck.role == "join") & (Ck.verdict == "same"), "stayed",
                  np.where(Ck.role == "unresolved", "stayed (note)", "")))
    Ek = pd.DataFrame()
    if len(Bk):
        Ek = Bk.drop_duplicates("case").assign(case=lambda d: d.case + ":empty", source="control: same box, other times, no track over it",
                                               label="empty (proxy)")
    allc = pd.concat([Bk, Ck[["case", "source", "clip_id", "t_end", "t_start", "label"]], Ek], ignore_index=True)
    occ = pd.concat([occ_sa, OCCB, CTRL], ignore_index=True)
    rows = []
    for _, c in allc.iterrows():
        o = occ[occ.case == c.case]
        if not len(o):
            continue
        free = o.occ_free.dropna()
        rows.append({**c.to_dict(), "frames": len(o), "covered_share": float(o.occ_free.isna().mean()),
                     "occ_free_median": float(free.median()) if len(free) else np.nan,
                     "occ_raw_median": float(o.occ_raw.median()), "free_values": free.to_numpy()})
    return pd.DataFrame(rows)

OCC = occupancy_cases()
lab = OCC[OCC.label.isin(["stayed", "left", "empty (proxy)"])].copy()
lab["label"] = lab.label.replace({"empty (proxy)": "left"})  # an empty spot is what 'left' looks like
print(OCC.groupby(["source", "label"]).size().to_string())
st, lf = lab[lab.label == "stayed"], lab[lab.label == "left"]
print(f"AUC of the median free occupancy (stayed above left / empty): {al.auc(lf.occ_free_median, st.occ_free_median):.3f} "
      f"({len(st)} stayed, {len(lf)} left or empty); raw occupancy: {al.auc(lf.occ_raw_median, st.occ_raw_median):.3f}")

def rule_grid(L):
    rows = []
    for X in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        for Y in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            says = np.array([(np.mean(v >= X) >= Y) if len(v) else np.nan for v in L.free_values], float)
            ev = np.isfinite(says)
            s = (L.label == "stayed").to_numpy()
            tp = int(((says == 1) & s).sum()); fn = int(((says == 0) & s).sum())
            tn = int(((says == 0) & ~s).sum()); fp = int(((says == 1) & ~s).sum())
            sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
            rows.append({"X (fg share)": X, "Y (share of frames)": Y, "stayed called stayed": f"{tp} of {tp + fn}",
                         "left called left": f"{tn} of {tn + fp}", "no evidence": int((~ev).sum()),
                         "balanced_accuracy": (sens + spec) / 2})
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)

RULES = rule_grid(lab) if len(st) and len(lf) else pd.DataFrame()
print(RULES.head(8).to_string())
""")

md("""
## E. Possible misses (flags only)

Foreground blobs inside the study area, not under any detection box (dilated), whose height fits a person at that spot
(`BLOB_H` x the standing height from the height map) . **Flags only**: nothing is added to the tracks. The review sheet
and its checklist (`E_miss_flags_checklist.csv`, `answer` column: person / not person) are in `Outputs/`.
""")
code("""
dF, manF, fpsF = sample_window(cfg, FLAG_SAMPLE)
cidF = manF["clip_id"]
trF = tracks(cfg, cidF)
flF = al.MissFlagger(CAM, HMAP, AREA, FRAME_SIZE, MASK_DILATE, BLOB_H, BLOB_W, BLOB_MIN_PX, clip_id=cidF[-4:])
mF = MAN.set_index("clip_id").loc[cidF]
hF = f"{int((al.clock_s(mF.start_time) + manF['frames'][0] / fpsF) // 3600):02d}h"
_, pathF = clip_path(cfg, cidF)
tt = time.perf_counter(); s0 = DEC.s
_, flagsF = al.process_frames(DEC, pathF, trF, {int(f): {"sig": [], "occ": [], "flag": True} for f in manF["frames"]},
                              lambda f: {"all": BG["all"]}, al.SigStore(SKIN_HUE, UNKNOWN_FALLBACK), KEY_COLS, MASK_DILATE, flF)
TIMES["E_full"] = {"frames": len(manF["frames"]), "wall_s": time.perf_counter() - tt, "decode_s": DEC.s - s0}
FLAGS = pd.concat([SA["flags"].assign(sample=GT_SAMPLE), pd.DataFrame(flagsF).assign(sample=FLAG_SAMPLE)], ignore_index=True)

def persistence(F):
    \"\"\"A flag is persistent when the next sampled frame has a flag at the same place (IoU >= 0.3).\"\"\"
    F = F.sort_values(["sample", "frame"]).reset_index(drop=True)
    F["persistent"] = False
    for s, g in F.groupby("sample"):
        fr = sorted(g.frame.unique())
        for a, b in zip(fr[:-1], fr[1:]):
            A, B = g[g.frame == a], g[g.frame == b]
            m = al.tu.iou_matrix(A[["x1", "y1", "x2", "y2"]].to_numpy(float), B[["x1", "y1", "x2", "y2"]].to_numpy(float))
            if m.size:
                F.loc[A.index[m.max(1) >= 0.3], "persistent"] = True
                F.loc[B.index[m.max(0) >= 0.3], "persistent"] = True
    return F

FLAGS = persistence(FLAGS) if len(FLAGS) else FLAGS

def gt_compare(F, S):
    \"\"\"sitters_01ae: GT boxes with no detection (IoU >= 0.3) are missed people; a flag on one is a real miss.\"\"\"
    gt, tr = S["gt"], S["tr"]
    F = F.copy()
    F["gt_match"] = ""
    missed_boxes, found = 0, 0
    for f, g in gt.groupby("clip_frame"):
        d = tr[tr.frame == f][["x1", "y1", "x2", "y2"]].to_numpy(float)
        G = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        m = al.tu.iou_matrix(G, d).max(1) if len(d) else np.zeros(len(G))
        miss = G[m < 0.3]
        missed_boxes += len(miss)
        fl = F[(F["sample"] == GT_SAMPLE) & (F.frame == f)]
        if not len(fl):
            continue
        B = fl[["x1", "y1", "x2", "y2"]].to_numpy(float)
        if len(miss):
            mm = al.tu.iou_matrix(B, miss)
            F.loc[fl.index[mm.max(1) >= 0.2], "gt_match"] = "missed GT person"
            found += int((mm.max(0) >= 0.2).sum())
        hit = al.tu.iou_matrix(B, G).max(1) if len(G) else np.zeros(len(B))
        F.loc[fl.index[(hit < 0.2) & (F.loc[fl.index, "gt_match"] == "")], "gt_match"] = "no GT box (sitters sample: unlabelled or not a person)"
        F.loc[fl.index[(hit >= 0.2) & (F.loc[fl.index, "gt_match"] == "")], "gt_match"] = "GT person with a detection"
    return F, missed_boxes, found

if len(FLAGS):
    FLAGS, MISSED_GT, FOUND_GT = gt_compare(FLAGS, SA)
else:
    MISSED_GT = FOUND_GT = 0
print(FLAGS.groupby(["sample", "persistent"]).size().to_string() if len(FLAGS) else "no flags")
if len(FLAGS):
    print(FLAGS[FLAGS["sample"] == GT_SAMPLE].gt_match.value_counts().to_string())
print(f"GT boxes with no detection in {GT_SAMPLE}: {MISSED_GT}; of these found by a flag: {FOUND_GT}")

def review_sheet(F, thumbs, path, n):
    pick = pd.concat([F[F.persistent], F[~F.persistent]]).drop_duplicates("flag_id")
    pick = pick.groupby("sample", group_keys=False).apply(lambda g: g.iloc[np.linspace(0, len(g) - 1, min(len(g), n // 2)).round().astype(int)] if len(g) else g)
    pick = pick.head(n)
    cols = 6
    rows_ = max(1, math.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3 * cols, 3.4 * rows_))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).flat, pick.iterrows()):
        im = thumbs.get(r.flag_id)
        if im is not None:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r.flag_id}\\nh {r.h_ratio:.2f}x {'persists' if r.persistent else ''}", fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return pick

if len(FLAGS):
    thumbs = {**(FL_A.thumbs if FL_A else {}), **flF.thumbs}
    PICK = review_sheet(FLAGS, thumbs, OUT / "E_miss_flags_sheet.png", MAX_SHEET)
    ck = PICK[["flag_id", "sample", "clip_id", "frame", "x1", "y1", "x2", "y2", "h_ratio", "band", "persistent"]].copy()
    ck["answer"] = ""
    ck.round(1).to_csv(OUT / "E_miss_flags_checklist.csv", index=False)
    print("review sheet: E_miss_flags_sheet.png; checklist: E_miss_flags_checklist.csv")
""")

md("## F. Cost")
code("""
def cost_table():
    ta = TIMES["A_window"]
    n_det = ta["detections"]
    fr = ta["frames"]
    tr = tracks(cfg, SA["clip_id"])
    clip_frames = 532.5 * float(tr.process_fps.iloc[0])
    det_per_frame = len(tr) / tr.frame.nunique()
    # per variant: histogram time on real part pixels (a micro-benchmark on the window's first frames)
    rng = np.random.default_rng(0)
    px = rng.integers(0, 256, (400, 3)).astype(np.uint8)
    px[:, 0] = px[:, 0] % 180
    var_s = {}
    for v in al.VARIANTS:
        t0 = time.perf_counter()
        for _ in range(2000):
            al.body_hist(px[:, 0], px[:, 1], px[:, 2], v)
        var_s[v] = (time.perf_counter() - t0) / 2000
    bgi = TIMES["background"]
    full_bg_frames = len(bg_plan(MAN.iloc[:1], cfg, 10))
    rows = [
        {"item": "decode, sequential (per processed frame: 4 frames read through + 1 decoded)", "ms": 1000 * (DEC.s / max(1, DEC.n_read + DEC.n_grab)) * 5,
         "per 9-min clip (min)": clip_frames * (DEC.s / max(1, DEC.n_read + DEC.n_grab)) * 5 / 60},
        {"item": "decode by seeking (background samples)", "ms": 1000 * bgi["read_s"] / max(1, bgi["frames"]),
         "per 9-min clip (min)": full_bg_frames * bgi["read_s"] / max(1, bgi["frames"]) / 60},
        {"item": "background weighted median, all bins (whole position)", "ms": np.nan, "per 9-min clip (min)": bgi["median_s"] / 60 / max(1, len(MAN))},
        {"item": "foreground mask per detection (both references)", "ms": 1000 * ta["fg_s"] / max(1, n_det),
         "per 9-min clip (min)": clip_frames * det_per_frame * ta["fg_s"] / max(1, n_det) / 60},
        {"item": "all signatures per detection (4 variants x 2 modes + crown)", "ms": 1000 * ta["sig_s"] / max(1, n_det),
         "per 9-min clip (min)": clip_frames * det_per_frame * ta["sig_s"] / max(1, n_det) / 60},
    ]
    for v, s in var_s.items():
        rows.append({"item": f"one histogram, {v} (400 px part)", "ms": 1000 * s,
                     "per 9-min clip (min)": clip_frames * det_per_frame * 4 * s / 60})
    return pd.DataFrame(rows), clip_frames, det_per_frame

COST, CLIP_FRAMES, DET_PER_FRAME = cost_table()
print(f"a 9-minute clip at process fps: {CLIP_FRAMES:.0f} frames, {DET_PER_FRAME:.1f} detections per frame")
print(COST.round(2).to_string())
print(DEC.summary())
""")

md("## Report")
code("""
def hand_blocks(path):
    \"\"\"Hand-written blocks (<!-- HAND:name --> ... <!-- /HAND -->) kept from an earlier report.\"\"\"
    if not path.exists():
        return {}
    t = path.read_text()
    return dict(re.findall(r"<!-- HAND:(\\w+) -->\\n(.*?)\\n<!-- /HAND -->", t, flags=re.S))

def hand(name, keep, default):
    return f"<!-- HAND:{name} -->\\n{keep.get(name, default)}\\n<!-- /HAND -->"

REPORT = OUT / f"appearance_cues_report_{TODAY}.md"
KEEP = hand_blocks(REPORT)
pick_cols = ["config", "same_pairs", "diff_pairs", "not_comparable", "AUC", "AUC_lo", "AUC_hi", "same_pass_stitch",
             "diff_pass_stitch", "same_pass_same_spot", "diff_pass_same_spot", "limit_cal_stitch", "diff_pass_cal_stitch",
             "limit_cal_same_spot", "diff_pass_cal_same_spot"]
A_all = SUMA[SUMA.band == "all"][pick_cols].sort_values("AUC", ascending=False)
A_band = SUMA[SUMA.band != "all"].pivot(index="config", columns="band", values="AUC")[["near", "middle", "far"]].loc[A_all.config]
A_band_n = SUMA[(SUMA.band != "all") & (SUMA.config == "V0 unmasked")][["band", "same_pairs", "diff_pairs"]]
L = []
L += [f"# Appearance cues test: {SITE} {CAMERA}  ({TODAY})", ""]
L += ["## Answer", "", hand("answer", KEEP, "(written by hand after reading the numbers)"), ""]
L += ["## Settings", "",
      f"- Background: one frame per {BG_SAMPLE_EVERY_S} s over {BGINFO['frames']} frames of {PLAN.clip_id.nunique()} clips, at "
      f"{BG_SCALE:g} x resolution; masks by track dilated {MASK_DILATE:g} x box height, coverage = median track confidence / "
      f"{COVER_FULL_CONF:g}; unknown below {MIN_CLEAN_WEIGHT:g} frames of clean weight; bins {list(BG)}",
      f"- Foreground: CIE76 Delta E (Lab) > {FG_THRESH}; shadows (V ratio {SHADOW_V}, |dH| <= {SHADOW_H}, |dS| <= {SHADOW_S}) are not "
      f"foreground; a part with > {UNKNOWN_FALLBACK:.0%} of its pixels on unknown background stays unmasked (flagged)",
      f"- Crown: above kp1-kp4, inside the box, {al.CROWN_UP:g} x head width high; chromatic pixels outside hue {SKIN_HUE}; "
      f"HEAD_MIN_PX {HEAD_MIN_PX}",
      f"- Today's limits (4.0): stitch {STITCH_TAU}, same-spot {SAME_SPOT_TAU}",
      f"- Frames: {DEC.summary()}", ""]
L += ["## 1. Background reference", "",
      f"- Unknown: " + ", ".join(f"{k} {b.unknown.mean():.1%}" for k, b in BG.items()) + " of the frame",
      f"- Ghost candidates (the detector finds a person in the background): {len(GHOSTS)}"
      + (" (" + "; ".join(f"{r.bin} {r.band} conf {r.conf:.2f} at ({r.x1:.0f}, {r.y1:.0f}), clean weight {r.clean_weight_median:.0f}" for _, r in GHOSTS.iterrows()) + ")" if len(GHOSTS) else ""),
      f"- Check sheet: `bg_check_{CAMERA}.png`" + (f", `bg_check_{SECOND_CAMERA}.png`" if SB_ is not None else ""), "",
      "Shift across the day (Delta E between references, study area, known background):", "", al.md_table(SHIFT.round(3)), "",
      f"Per-hour vs one reference, share of person part pixels whose foreground label differs (sitters_01ae): "
      + ", ".join(f"{k} {v:.2%}" for k, v in mask_diff.items()), "",
      hand("background", KEEP, "(ghosts and benches: written by hand after looking at the check sheet)"), ""]
L += ["## A. Same versus different person", "",
      f"{GT_SAMPLE}: {SA['gt'].gt_id.nunique()} GT people, {len(MA)} GT boxes matched to detections; {int(PA.same.sum())} same pairs, "
      f"{int((~PA.same).sum())} hard different pairs (within {DIFF_M:g} m and {DIFF_DT_S} s). AUC range: {N_BOOT} resamples of GT people.", "",
      al.md_table(A_all.round(3)), "", "AUC by distance band (pairs per band, V0: "
      + ", ".join(f"{r.band} {r.same_pairs} same / {r.diff_pairs} diff" for _, r in A_band_n.iterrows()) + "):", "",
      al.md_table(A_band.reset_index().round(3)), ""]
if SB_ is not None:
    B_all = SUMB_[SUMB_.band == "all"][[c for c in pick_cols if c in SUMB_]].sort_values("AUC", ascending=False)
    L += [f"cam01a {SECOND_GT_SAMPLE}: {SB_['gt'].gt_id.nunique()} GT people, {len(MB_)} matched boxes; {int(PB_.same.sum())} same, "
          f"{int((~PB_.same).sum())} different pairs.", "", al.md_table(B_all.round(3)), ""]
L += ["## B. Your verdicts re-scored", "",
      f"Checklist rows: " + ", ".join(f"{k} {v}" for k, v in CHK.role.value_counts().items()) + ". Found again in the current run: "
      + ", ".join(f"{k} {v}" for k, v in CASES.found_in.value_counts().items()) + ".",
      f"Judged joins re-scored: {len(JUDGED)} ({int((JUDGED.verdict == 'same').sum())} right, {int((JUDGED.verdict == 'different').sum())} wrong). "
      f"Sanity: V0 unmasked here vs 4.0's stored hue distance, median |difference| {np.median(np.abs(chk['V0 unmasked'] - chk.hue_now.astype(float))):.3f} over {len(chk)} joins.", "",
      "With today's limits:", "", al.md_table(BT[BT.limits == "today's limits"].drop(columns="limits")), "",
      "With each variant's calibrated limits (from part A):", "", al.md_table(BT[BT.limits == "calibrated limits"].drop(columns="limits")), "",
      "Not found again (left out): " + (", ".join(f"{r.kind} {r.clip_id[-4:]} {r['at']} ({r.found_in})" for _, r in CASES[~CASES.usable].iterrows()) or "none"), "",
      "Unresolved and refused cases (no verdict; what each variant would say; same-spot limit 0.35):", "",
      al.md_table(UNRES.drop(columns="note").round(3)), ""]
L += ["## C. Coverage", "", al.md_table(COV.round(3).set_index("band").T.reset_index().rename(columns={"index": "measure"})), "",
      "Crown by head width (V0 chroma rule):", "", al.md_table(CROWN.round(3)), "",
      hand("crown", KEEP, "(where crown colour stops being usable: written by hand)"), ""]
L += ["## D. Occupancy", "",
      f"Cases: " + ", ".join(f"{s} {l}: {n}" for (s, l), n in OCC.groupby(['source', 'label']).size().items()) + ".",
      f"AUC of the median free occupancy, stayed vs left or empty (the GT controls count as left): {al.auc(lf.occ_free_median, st.occ_free_median):.3f} ({len(st)} stayed, {len(lf)} left or empty); "
      f"raw occupancy (others' pixels included): {al.auc(lf.occ_raw_median, st.occ_raw_median):.3f}.", "",
      al.md_table(OCC.drop(columns=["free_values"]).round(3)), "",
      "Rule 'stayed if at least Y of the uncovered gap frames have at least X foreground', best 8:", "",
      al.md_table(RULES.head(8).round(3)), ""]
L += ["## E. Possible misses (flags)", "",
      al.md_table(FLAGS.groupby(["sample", "persistent"]).size().reset_index(name="flags")) if len(FLAGS) else "no flags", "",
      (al.md_table(FLAGS[FLAGS["sample"] == GT_SAMPLE].gt_match.value_counts().reset_index()) if len(FLAGS) else ""), "",
      f"GT boxes with no detection in {GT_SAMPLE}: {MISSED_GT}; found by a flag: {FOUND_GT}. Review sheet `E_miss_flags_sheet.png`, "
      f"checklist `E_miss_flags_checklist.csv`.", ""]
L += ["## F. Cost", "", f"A 9-minute clip at process fps: {CLIP_FRAMES:.0f} frames, {DET_PER_FRAME:.1f} detections per frame.", "",
      al.md_table(COST.round(2)), "",
      "Run times here: " + "; ".join(f"{k} {v.get('wall_s', v.get('total_s', 0)) / 60:.1f} min" for k, v in TIMES.items()), ""]
L += ["## Recommendation", "", hand("recommendation", KEEP, "(written by hand)"), "",
      "## Where it would go", "", hand("where", KEEP, "(written by hand)"), "",
      "## Still uncertain", "", hand("uncertain", KEEP, "(written by hand)"), ""]
REPORT.write_text("\\n".join(L))
for name, df in (("A_pairs_summary", SUMA), ("B_cases", DB.drop(columns=[c for c in ("note",) if c in DB])), ("B_table", BT),
                 ("C_coverage", COV), ("C_crown", CROWN), ("D_occupancy", OCC.drop(columns=["free_values"])),
                 ("D_rules", RULES), ("E_flags", FLAGS), ("F_cost", COST), ("shift", SHIFT), ("ghosts", GHOSTS)):
    df.to_csv(OUT / f"{name}.csv", index=False)
print("report:", REPORT)
""")


def write():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    path = HERE / "appearance_cues_test.ipynb"
    path.write_text(json.dumps(nb, indent=1))
    return path, nb


def run(nb, quick):
    import copy
    import nbformat
    from nbclient import NotebookClient
    nb = copy.deepcopy(nb)
    if quick:
        cut = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and QUICK_END in "".join(c["source"]))
        nb["cells"] = nb["cells"][:cut + 1]
        for c in nb["cells"]:
            s = "".join(c["source"])
            if "QUICK = False" in s:
                c["source"] = s.replace("QUICK = False", "QUICK = True").splitlines(keepends=True)
    node = nbformat.reads(json.dumps(nb), as_version=4)
    client = NotebookClient(node, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    try:
        client.execute()
    finally:
        out = HERE / "Outputs" / ("quick_run.ipynb" if quick else "full_run.ipynb")
        out.parent.mkdir(exist_ok=True)
        nbformat.write(node, out)
        for c in node.cells:
            if c.cell_type == "code":
                for o in c.get("outputs", []):
                    if o.get("output_type") == "stream":
                        print(o.get("text", ""), end="")
                    elif o.get("output_type") == "error":
                        import re as _re
                        print("ERROR:", o.get("ename"), o.get("evalue"))
                        print(_re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(o.get("traceback", [])))[-2500:])


if __name__ == "__main__":
    path, nb = write()
    print("wrote", path)
    if "--quick" in sys.argv:
        run(nb, True)
    elif "--run" in sys.argv:
        run(nb, False)
