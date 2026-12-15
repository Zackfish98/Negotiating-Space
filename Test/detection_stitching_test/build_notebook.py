"""Writes detection_stitching_test.ipynb from the cells below (as the other tests' build_notebook.py do).
Edit the cells here, then:
    python build_notebook.py            writes the notebook (outputs empty)
    python build_notebook.py --quick    writes it, then runs a copy with QUICK = True (20 frames per sample, baseline +
                                        3 variants, timing + estimate) -> Outputs/quick/quick_run.ipynb
    python build_notebook.py --run      writes it, then runs a copy of the whole notebook -> Outputs/full_run.ipynb
Opening the notebook and pressing Run All does the same as --run. The committed notebook stays without outputs."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("""
# Detection + stitching test (staged)

**Question:** noticing people and stitching them together decides whether the counts are right. The appearance cues
test (2026-12-14) found YOLO finds only ~58% of the GT sitter boxes in `sitters_01ae` (losses at the crowded chess
tables) and that colour is a weaker lever than detection. This test runs in **stages, with a stop after each**; each
stage carries forward only its top 2-3 variants. **A test only**: nothing in `Detection/`, `Naming_Behaviors/` or
`project_config.py` changes; their functions are imported (`dst_lib.py`).

| stage | question | data | runs when |
|---|---|---|---|
| 1 | Who gets found? | labelled review frames (JPEGs, no drive) | `STAGE >= 1` |
| 2 | Who is who? | the same frames | `STAGE >= 2` and `STAGE2_CONFIGS` set (after Zach approves stage 1) |
| 3 | One track per real person? | video windows at process fps | `STAGE >= 3`, `STAGE3_COMBOS` set, `full_01ad .../annotations_gt.zip` exists **and** the footage drive is mounted |
| 4 | Jetson Orin Nano? | the board | not built: `STAGE4_JETSON.md` |

**Ground truth differs by sample:** `sitters_01ae` labels **sitters only** (recall and identities, no precision);
`label_S1_2fps` (cam01a, another day) labels everyone (recall + precision), frames after 660 only (the camera was still
settling before, as in the capture-settings test); `full_01ad` (everyone) and `sitters_01ab` join in when their
`annotations_gt.zip` exist. The frames are JPEGs re-saved from the video (one extra compression): fine for comparing
variants, slightly pessimistic in absolute terms.

**Matching:** Hungarian on IoU over all GT and detections of a frame, reported at 0.5 and 0.3. GT counts for recall
when its feet (box bottom centre) are inside the study area; a detection counts for precision when its feet are.
**Keyframe-only** recall uses only the boxes drawn by hand in CVAT (not interpolated). Distance bands: ground distance
from the point below the camera, with the earlier tests' image bands (foot at 0.35 / 0.60 of the frame height, image
centre) converted to metres per camera.

Press Run All. Reports: `Outputs/stage<N>_report_<date>.md`. Everything in `Outputs/` is git-ignored (`Test/*/Outputs/`).
""")

md("## 0. Setup")
code("""
%matplotlib inline
import sys, os, json, pickle, time, datetime, math, re, warnings, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

def find_repo_root(start=Path.cwd()):
    for p in [start, *start.parents]:
        if (p / "project_config.py").exists():
            return p
    raise SystemExit("Open this notebook from inside the Negotiating-Space repo")

ROOT = find_repo_root()
TEST = ROOT / "Test" / "detection_stitching_test"
sys.path.insert(0, str(TEST))
import dst_lib as L
from dst_lib import tu, al
from project_config import load_config, keep_awake
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 220, "display.max_columns", 40)
""")

md("### Settings\n\nEverything you might change lives here.")
code("""
STAGE = 2                         # run stages up to this one (2: stage 1 approved 2026-12-14; 3 when gated)
QUICK = False                     # quick pass: 20 frames per sample, baseline + 3 variants, timing + estimate, then stop
QUICK_FRAMES = 20
SITE = "nycmancolumbuspark"
SAMPLES = [  # (camera, review folder, who is labelled, only frames after)
    ("cam01c", "sitters_01ae_0000-0200", "sitters", None),
    ("cam01a", "label_S1_2fps", "everyone", 660),
    ("cam01c", "full_01ad_0200-0400_1fps", "everyone", None),   # used when annotations_gt.zip exists
    ("cam01c", "sitters_01ab_0600-0800", "sitters", None),      # used when annotations_gt.zip exists
]
IOU_LEVELS = (0.5, 0.3)

# ---- stage 1: detection
POSE_M, POSE_X = "yolov8m-pose.pt", "yolov8x-pose.pt"   # repo root
SEG_M, SEG_X = "yolov8m-seg.pt", "yolov8x-seg.pt"       # Ultralytics' own weights (download by name, AGPL-3.0 like the pose models)
RUN_SEG_X = True                  # x-seg "if time allows"
IMGSZ_SWEEP = [1920, None, 3200]  # None = native (= 4.0's baseline: 2704 -> 2720 after rounding to 32)
CONF_SWEEP = [0.10, 0.15, 0.25]   # + baseline (read from 4.0)
NMS_SWEEP = [0.5, 0.85]           # + baseline (Ultralytics' default 0.7; 4.0 doesn't set it)
TILE_SWEEP = [(2, 2), (3, 2)]     # at native resolution (each tile 1:1)
TILE_OVERLAP = 0.20
TILE_IOS = 0.6                    # tile merge: a box cut by a tile border is merged when >= this inside another box
TILE_UPSCALED = True              # added: 2x2 tiles each run at the native size (about 1.8x upscale)
RUN_TTA = True
RAW_CONF = 0.05                   # every run keeps conf >= 0.05; the confidence sweep is a filter on it (exact: NMS runs
                                  # after the confidence filter, and lower boxes only suppress even lower ones)
HEAD_MODEL = TEST / "Outputs" / "weights" / "yolo11m_merged.torchscript"  # Idiap HeadTracking (CC BY-NC 4.0, approved by Zach
                                  # 2026-12-14; git-ignored); missing file = no head voter. Fixed 640x640, batch 1 ->
HEAD_TILES = (5, 3)               # ... run on 5 x 3 overlapping tiles at about native scale
HEAD_CONF = 0.30
T_LOW_SWEEP = [0.05, 0.10, 0.15]
T_HIGH_SWEEP = [0.25, None]       # None = baseline conf
SEG_CONF = 0.25                   # a seg instance votes when its conf >= this ...
SEG_AGREE = 0.6                   # ... >= this share of its mask lies inside the pose box ...
SEG_MIN_FILL = 0.20               # ... and the mask fills >= this share of the box (added: a small neighbour inside the box doesn't vote)
HEAD_TOP = 0.35                   # a head votes when its centre is in the top 35% of the pose box
LOOSE_NMS = 0.9                   # head-aware NMS: pose run with this NMS IoU ...
HEAD_SEP = 0.25                   # ... keypoint heads (no head detector) distinct when > this x the narrower box width apart
PREC_DROP_MAX = 0.05              # greedy combination: a factor level is eligible only if cam01a precision stays within this of baseline
MIN_GAIN = 0.005                  # ... and it raises the mean recall by at least this
MISSED_SHEET_N = 40
ESTIMATE_LIMIT_H = 2.0            # quick pass: ask before the full stage if the estimate is over this

# ---- stage 2: appearance (fill in after stage 1 is approved: names from stage1_configs.json)
STAGE2_CONFIGS = ["gate seg_m_crops 0.10/0.25", "C2 m, no tiles/TTA", "C3 light 1920"]  # approved 2026-12-14
SAME_DT_S = (1, 30)
DIFF_DT_S, DIFF_M = 10, 3.0
N_BOOT = 200
REID = False                      # optional within-clip re-ID row: NOT built (see the stage 2 note); stays False
# ---- stage 2b: linking across recording gaps (L7 = 7.0's link_chapters, LR = cross_clip_links)
CALIB_CONFIG = "C2 m, no tiles/TTA"  # stage 2 pairs used to put every signature at the same same-person recall
GAPS_S = [2, 5, 10, 21]            # simulated recording gaps (21 s = the ESP32 cycle: ~11 s every 32 s)
GAPS_SHORT_S = [2, 5]              # samples shorter than SHORT_SPAN_S (cam01a label_S1)
SHORT_SPAN_S = 40
CLIP_S = 11.0                      # simulated clip length (ESP32 clips record ~11 s)
OFFSET_STEP_S = 4.0                # the cut is repeated with its start shifted by this (more boundaries; they overlap in time)
LINK_EDGE_S = 2.0                  # 7.0's LINK_EDGE_S; LR's window is cross_clip_links.WINDOW_S (2 s)
LR_LIKELY = 0.35                   # cross_clip_links.LIKELY_COLOUR (its native limit, for R)

# ---- stage 3: end to end (fill in after stage 2: [(stage-1 config name, region, signature), ...])
STAGE3_COMBOS = []                # e.g. [("C1", "poly+bands", "V1")]
STAGE3_WINDOWS = [  # (camera, clip_id, start s, end s, GT sample)
    ("cam01c", "nycmancolumbuspark_20261202_cam01c_01ae", 0, 120, "sitters_01ae_0000-0200"),
    ("cam01c", "nycmancolumbuspark_20261202_cam01c_01ad", 120, 240, "full_01ad_0200-0400_1fps"),
    ("cam01c", "nycmancolumbuspark_20261202_cam01c_01ab", 360, 480, "sitters_01ab_0600-0800"),
]
CHESS_AREA_PX = {}                # {camera: [[x, y], ...]} image polygon of the chess tables; empty = sitters not split
CROWD_N, CROWD_M = 3, 2.0         # a crowded moment: >= 3 GT people within 2 m of each other
KEEP_AWAKE = True
""")

code("""
TODAY = datetime.date.today().isoformat()
OUT = TEST / "Outputs" / ("quick" if QUICK else "")
CACHE = TEST / "Outputs" / "cache"
for p in (OUT, CACHE):
    p.mkdir(parents=True, exist_ok=True)
AWAKE = keep_awake(KEEP_AWAKE)
DEVICE = tu.pick_device()

src40 = (ROOT / "Detection" / "processing" / "4.0_process_footage.py").read_text()
BASE_MODEL = re.search(r'^MODEL = "([^"]+)"', src40, re.M).group(1)
BASE_CONF = float(re.search(r"^CONF = ([\\d.]+)", src40, re.M).group(1))
m = re.search(r"^IMGSZ = (\\w+)", src40, re.M).group(1)
BASE_IMGSZ = None if m == "None" else int(m)
BASE_IOU = 0.7  # 4.0 calls model(img, imgsz=, conf=, device=): NMS IoU is Ultralytics' default
print(f"4.0 baseline: {BASE_MODEL}, imgsz {BASE_IMGSZ or 'native'}, conf {BASE_CONF}, NMS IoU {BASE_IOU} (default); device {DEVICE}")
T_HIGH_SWEEP = [BASE_CONF if t is None else t for t in T_HIGH_SWEEP]
""")

md("## Samples: which exist")
code("""
rows, SMP = [], []
for cam, name, who, mf in SAMPLES:
    d = load_config(SITE, cam)["calib_dir"] / "review" / name
    ok = (d / "label_manifest.json").exists()
    s = L.Sample(SITE, cam, name, who, mf) if ok else None
    rows.append({"sample": name, "camera": cam, "who": who, "folder": ok, "images": len(list((d / "images").glob("*.jpg"))) if ok else 0,
                 "annotations_gt.zip": bool(s and s.has_gt), "frames used": len(s.frames) if s else 0,
                 "GT boxes": len(s.gt) if s is not None and s.gt is not None else 0})
    if s is not None and s.has_gt:
        SMP.append(s)
display(pd.DataFrame(rows))
BYNAME = {s.name: s for s in SMP}
POS = {c: L.Position(SITE, c) for c in sorted({s.camera for s in SMP})}
for c, p in POS.items():
    print(f"{c}: distance bands near < {p.band_edges_m[0]:.1f} m <= middle < {p.band_edges_m[1]:.1f} m <= far")
FULL_GT = any(s.name.startswith("full_01ad") for s in SMP)
NFR = QUICK_FRAMES if QUICK else None
FRAMES_TOTAL = sum(len(s.frames) for s in SMP)
""")

md("""
## Stage 1. Who gets found?

### 1.1 Baseline, and the sanity check against what 4.0 saved

4.0's settings exactly, on the review JPEGs. Checked against the boxes 4.0 saved for the same frames (`tracks.csv`;
`pipeline_boxes.csv` holds only the pre-filled sitters, so the full tracks file is used). Small differences are
expected from the JPEG re-save.
""")
code("""
def pose_spec(name, model=POSE_M, imgsz=BASE_IMGSZ, iou=BASE_IOU, **kw):
    return {"name": name, "model": str(ROOT / model), "kind": "pose", "imgsz": imgsz, "iou": iou, "conf": RAW_CONF, **kw}

RUNS, TIMING = {}, {}
def run(spec):
    if spec["name"] not in RUNS:
        d, t = L.run_spec(spec, SMP, DEVICE, CACHE, NFR)
        RUNS[spec["name"]], TIMING[spec["name"]] = d, t
    return RUNS[spec["name"]]

SPECS = {"base": pose_spec("base")}
base_raw = run(SPECS["base"])
BASE = L.filter_conf(base_raw, BASE_CONF)

san = []
for s in SMP:
    try:
        tr = al.load_tracks(s.cfg, s.clip_id)
    except FileNotFoundError:
        print(f"{s.name}: no tracks.csv, sanity check skipped"); continue
    byf = tr.groupby("frame").indices
    for f in s.frames[: (NFR or len(s.frames))]:
        a = BASE[(s.name, f)]["boxes"]
        b = tr.iloc[byf.get(f, [])][["x1", "y1", "x2", "y2"]].to_numpy(float)
        mt = al.match_boxes(a, b, 0.5)
        ious = [tu.iou_matrix(a[i][None], b[j][None])[0, 0] for i, j in mt]
        san.append({"sample": s.name, "frame": f, "here": len(a), "4.0": len(b), "matched": len(mt), "median_iou": np.median(ious) if ious else np.nan})
SAN = pd.DataFrame(san)
if len(SAN):
    S1 = SAN.groupby("sample").agg(frames=("frame", "size"), boxes_here=("here", "sum"), boxes_40=("4.0", "sum"),
                                   matched=("matched", "sum"), median_iou=("median_iou", "median")).reset_index()
    S1["matched_share_of_40"] = S1.matched / S1.boxes_40
    display(S1)
""")

md("""
### 1.2 One factor at a time

Every run keeps conf >= 0.05; each row is a run + a confidence filter. Timing is the model call per frame (median, this
Mac). Device class (rough guide to the Jetson Orin Nano at 5-10 fps; stage 4 measures it): *light* one model at <= 1920;
*medium* two models or native size; *heavy* tiling, x at native, 3 models, upscaling or TTA.
""")
code("""
VARIANTS = {}   # name -> dict(recipe, run names, device class)
def add_variant(name, recipe, runs, dclass, factor, level):
    VARIANTS[name] = {"recipe": recipe, "runs": runs, "class": dclass, "factor": factor, "level": level}

add_variant("baseline", {"kind": "plain", "conf": BASE_CONF, "pose": "base"}, ["base"],
            L.device_class(1, BASE_IMGSZ, BASE_MODEL), "baseline", "4.0")
if QUICK:
    plan = [("model", "x", pose_spec("x", POSE_X), BASE_CONF),
            ("conf", "0.10", None, 0.10),
            ("tiles", "2x2", pose_spec("tiles2x2", tiles=[2, 2], overlap=TILE_OVERLAP, tile_ios=TILE_IOS), BASE_CONF)]
else:
    plan = [("model", "x", pose_spec("x", POSE_X), BASE_CONF)]
    plan += [("imgsz", str(z or "native"), pose_spec(f"imgsz{z}", imgsz=z), BASE_CONF) for z in IMGSZ_SWEEP if z != BASE_IMGSZ]
    plan += [("conf", f"{c:.2f}", None, c) for c in CONF_SWEEP]
    plan += [("nms", f"{u}", pose_spec(f"nms{u}", iou=u), BASE_CONF) for u in NMS_SWEEP]
    plan += [("tiles", f"{a}x{b}", pose_spec(f"tiles{a}x{b}", tiles=[a, b], overlap=TILE_OVERLAP, tile_ios=TILE_IOS), BASE_CONF)
             for a, b in TILE_SWEEP]
    if TILE_UPSCALED:
        plan.append(("tiles", "2x2 up", pose_spec("tiles2x2up", tiles=[2, 2], overlap=TILE_OVERLAP, tile_ios=TILE_IOS,
                                                  tile_imgsz=L.round32(2704)), BASE_CONF))
    if RUN_TTA:
        plan.append(("tta", "augment", pose_spec("tta", augment="flip"), BASE_CONF))
for factor, level, spec, c in plan:
    rn = "base"
    if spec is not None:
        SPECS[spec["name"]] = spec
        if run(spec) is None:
            print(f"{factor} {level}: skipped ({TIMING[spec['name']].get('error')})"); continue
        rn = spec["name"]
    sp = SPECS[rn]
    dc = L.device_class(1, sp.get("tile_imgsz") or sp["imgsz"], sp["model"], tiles=bool(sp.get("tiles")), augment=bool(sp.get("augment")))
    add_variant(f"{factor}={level}", {"kind": "plain", "conf": c, "pose": rn}, [rn], dc, factor, level)

def dets_of(v):
    rc = VARIANTS[v]["recipe"]
    pose = RUNS[rc["pose"]]
    seg = RUNS.get(rc.get("seg")) if rc.get("seg") else None
    heads = RUNS.get(rc.get("head")) if rc.get("head") else None
    if rc.get("seg_dets") is not None:
        seg = rc["seg_dets"]
    if rc.get("head_dets") is not None:
        heads = rc["head_dets"]
    return L.apply_recipe(rc, pose, seg, heads)

def cost_ms(v):
    extra = VARIANTS[v].get("extra_ms", 0.0)
    return sum(TIMING[r]["ms_per_frame"] for r in VARIANTS[v]["runs"]) + extra

SUMMARY, BREAK, GS = [], [], {}
def score_variant(v):
    G, D = L.score(dets_of(v), SMP, POS, IOU_LEVELS)
    GS[v] = G
    r = L.summarize(G, D, v)
    r.update({"factor": VARIANTS[v]["factor"], "ms_per_frame": cost_ms(v), "class": VARIANTS[v]["class"]})
    SUMMARY.append(r)
    BREAK.append(L.breakdown(G, v))
    return r

for v in list(VARIANTS):
    score_variant(v)

def table():
    T = pd.DataFrame(SUMMARY).drop_duplicates("variant", keep="last").set_index("variant")
    rec = [c for c in T.columns if c.startswith("rec_") and not c.startswith(("rec_kf", "rec03", "rec_edited"))]
    T["recall_mean"] = T[rec].mean(1)
    T["rel_cost"] = T.ms_per_frame / T.loc["baseline", "ms_per_frame"]
    lead = ["factor", "recall_mean"] + rec + [c for c in T.columns if c.startswith(("rec03_", "rec_kf_", "rec_edited_", "prec_"))]
    rest = ["dup_per100", "torso_kp", "leg_kp", "ms_per_frame", "rel_cost", "class", "n_gt"]
    return T[[c for c in lead + rest if c in T.columns]]
display(table().round(3))
""")

md("""
### Quick pass: timing and estimate

In the quick pass the notebook stops here with the estimate for the whole of stage 1.
""")
code("""
if QUICK:
    per = {n: TIMING[n]["ms_per_frame"] for n in TIMING if "ms_per_frame" in TIMING[n]}
    full_frames = sum(len(L.Sample(SITE, c, n, w, mf).frames) for c, n, w, mf in SAMPLES
                      if (load_config(SITE, c)["calib_dir"] / "review" / n / "annotations_gt.zip").exists())
    base_ms = per["base"]
    # the full plan in units of the baseline's cost (measured where the quick pass ran the same kind of run)
    units = {"x (pose, native)": per.get("x", 3 * base_ms) / base_ms, "imgsz 1920": 0.5, "imgsz 3200": 1.4,
             "nms 0.5": 1, "nms 0.85": 1, "nms 0.9 (head-aware)": 1, "tiles 2x2": per.get("tiles2x2", base_ms) / base_ms,
             "tiles 3x2": 1.5 * per.get("tiles2x2", base_ms) / base_ms, "tiles 2x2 up": 4, "tta": 3,
             "seg m": 1.1, "seg x": per.get("x", 3 * base_ms) / base_ms * 1.1, "seg crops": 0.5,
             "combined (3)": 3 * per.get("x", 3 * base_ms) / base_ms, "baseline": 1}
    est_s = sum(units.values()) * base_ms / 1000 * full_frames + 60 * 3  # + scoring / loading
    print(f"quick pass: {', '.join(f'{k} {v:.0f} ms/frame' for k, v in per.items())} on {DEVICE}")
    print(f"full stage 1: {full_frames} frames x {sum(units.values()):.0f} baseline-units -> about {est_s / 60:.0f} min")
    print("OVER the limit: ask Zach before the full run" if est_s / 3600 > ESTIMATE_LIMIT_H else "under the limit: go on")
    json.dump({"per_frame_ms": per, "estimate_min": est_s / 60, "frames": full_frames, "device": DEVICE},
              open(OUT / "quick_estimate.json", "w"), indent=1)
    raise SystemExit("Quick pass done (QUICK = True). Set QUICK = False for the full stage.")
""")

md("""
### 1.3 The voters: segmentation (and a head detector if approved)

Segmentation (`yolov8m-seg`, `x-seg` if time allows), person class only, full frame. Scored as a detector on its own
too (no keypoints). Head detector: only with `HEAD_MODEL` set to approved weights.
""")
code("""
def seg_spec(name, model):
    return {"name": name, "model": str(ROOT / model), "kind": "seg", "imgsz": BASE_IMGSZ, "iou": BASE_IOU, "conf": RAW_CONF}

VOTERS = {}
for nm, mdl in (("seg_m", SEG_M), ("seg_x", SEG_X)):
    if nm == "seg_x" and not RUN_SEG_X:
        continue
    SPECS[nm] = seg_spec(nm, mdl)
    if run(SPECS[nm]) is not None:
        VOTERS[nm] = RUNS[nm]
        add_variant(f"{nm} alone", {"kind": "plain", "conf": BASE_CONF, "pose": nm}, [nm],
                    L.device_class(1, BASE_IMGSZ, mdl), "voter alone", nm)
        score_variant(f"{nm} alone")
if HEAD_MODEL and Path(HEAD_MODEL).exists():
    SPECS["head"] = {"name": "head", "model": str(HEAD_MODEL), "kind": "head", "imgsz": 640, "iou": BASE_IOU, "conf": 0.05,
                     "tiles": list(HEAD_TILES), "overlap": TILE_OVERLAP, "tile_ios": TILE_IOS, "tile_imgsz": 640, "batch1": True,
                     "device": "cpu"}  # this TorchScript export needs float64, which MPS lacks: CPU timing
    if run(SPECS["head"]) is not None:
        RUNS["head"] = L.filter_conf(RUNS["head"], HEAD_CONF)
        VOTERS["head"] = RUNS["head"]
else:
    print("No head detector (HEAD_MODEL missing): the head rows are skipped; keypoint heads stand in for head-aware NMS.")
display(table().loc[[v for v in VARIANTS if VARIANTS[v]["factor"] in ("baseline", "voter alone")]].round(3))
""")

md("""
### 1.4 The cascades

1. **Gate**: keep conf >= `T_HIGH`; keep `T_LOW` <= conf < `T_HIGH` only if a voter agrees (head centre in the top 35%
   of the box, or a seg instance with >= `SEG_AGREE` of its mask inside the box, filling >= `SEG_MIN_FILL` of it).
2. **Head-aware NMS**: pose at NMS IoU 0.9; overlapping pairs above the baseline IoU both kept only with distinct heads.
3. **Possible people**: voter instances with no pose box, counted separately (never detections); how many match a GT
   person the config missed.
4. **Cost**: seg on full frames vs seg only on crops around the low-confidence boxes.
""")
code("""
SPECS["nms0.9"] = pose_spec("nms0.9", iou=LOOSE_NMS)
run(SPECS["nms0.9"])
base_dc = VARIANTS["baseline"]["class"]

# 4. seg only on the regions needing a vote (per T_LOW, T_HIGH pair)
CROP = {}
for tl, th in itertools.product(T_LOW_SWEEP, T_HIGH_SWEEP):
    if tl >= th:
        continue
    t0 = time.perf_counter()
    CROP[(tl, th)] = L.seg_on_regions(RUNS["base"], lambda k: BYNAME[k[0]].image(k[1]), tl, th,
                                      {"model": str(SEG_M), "conf": RAW_CONF, "iou": BASE_IOU}, DEVICE,
                                      cache_path=CACHE / f"segcrops_{tl}_{th}_{QUICK}.pkl")
    print(f"seg crops for {tl}/{th}: {CROP[(tl, th)][1]:.0f} ms/frame, {CROP[(tl, th)][2]:.1f} crops/frame")
HCROP = {}
if "head" in VOTERS:
    for tl, th in itertools.product(T_LOW_SWEEP, T_HIGH_SWEEP):
        if tl >= th:
            continue
        hc = L.seg_on_regions(RUNS["base"], lambda k: BYNAME[k[0]].image(k[1]), tl, th,
                              {"model": str(HEAD_MODEL), "conf": HEAD_CONF, "iou": BASE_IOU, "batch1": True, "imgsz": 640,
                               "device": "cpu"},
                              DEVICE, kind="head", cache_path=CACHE / f"headcrops_{tl}_{th}_{QUICK}.pkl")
        HCROP[(tl, th)] = hc
        print(f"head crops for {tl}/{th}: {hc[1]:.0f} ms/frame, {hc[2]:.1f} crops/frame")

for tl, th in itertools.product(T_LOW_SWEEP, T_HIGH_SWEEP):
    if tl >= th:
        continue
    for vname in [v for v in VOTERS] + ["seg_m_crops"] + (["head_crops"] if HCROP else []) + (["seg_m+head"] if "head" in VOTERS else []):
        rc = {"kind": "gate", "t_low": tl, "t_high": th, "pose": "base", "seg_conf": SEG_CONF, "seg_agree": SEG_AGREE,
              "seg_min_fill": SEG_MIN_FILL}
        if vname == "head":
            rc.update(voters=["head"], head="head"); runs, extra = ["base", "head"], 0.0
        elif vname == "head_crops":
            rc.update(voters=["head_crops"], head_dets=HCROP[(tl, th)][0]); runs, extra = ["base"], HCROP[(tl, th)][1]
        elif vname == "seg_m+head":
            rc.update(voters=["seg_m", "head"], seg="seg_m", head="head"); runs, extra = ["base", "seg_m", "head"], 0.0
        elif vname == "seg_m_crops":
            rc.update(voters=["seg_crops"], seg_dets=CROP[(tl, th)][0]); runs, extra = ["base"], CROP[(tl, th)][1]
        else:
            rc.update(voters=[vname], seg=vname); runs, extra = ["base", vname], 0.0
        n = f"gate {vname} {tl:.2f}/{th:.2f}"
        add_variant(n, rc, runs, L.device_class(len(runs) if not vname.endswith("_crops") else 2, BASE_IMGSZ,
                    SEG_X if vname == "seg_x" else BASE_MODEL), "cascade gate", vname)
        VARIANTS[n]["extra_ms"] = extra
        score_variant(n)

for c in sorted({BASE_CONF, 0.15}):
    rc = {"kind": "head_nms", "conf": c, "base_iou": BASE_IOU, "heads": "kp", "sep": HEAD_SEP, "pose": "nms0.9"}
    add_variant(f"head-NMS kp {c:.2f}", rc, ["nms0.9"], base_dc, "cascade head-NMS", "kp heads")
    score_variant(f"head-NMS kp {c:.2f}")
    if "head" in VOTERS:
        rc = {**rc, "heads": "head", "head": "head"}
        add_variant(f"head-NMS det {c:.2f}", rc, ["nms0.9", "head"], "medium", "cascade head-NMS", "head detector")
        score_variant(f"head-NMS det {c:.2f}")

display(table().loc[[v for v in VARIANTS if VARIANTS[v]["factor"].startswith(("baseline", "cascade"))]]
        .sort_values("recall_mean", ascending=False).round(3))

# 3. possible people: voters with no pose box, against GT people the baseline missed
PP = []
for vname in VOTERS:
    kind = "head" if vname == "head" else "seg"
    pp = L.possible_people(BASE, VOTERS[vname], lambda k: POS[BYNAME[k[0]].camera], kind,
                           HEAD_CONF if kind == "head" else SEG_CONF)
    G = GS["baseline"]
    for s in SMP:
        miss = G[(G["sample"] == s.name) & G.in_area & ~G["hit0.5"]]
        n_pp = n_hit = 0
        for f in s.frames[: (NFR or len(s.frames))]:
            p = pp[(s.name, f)]
            inside = POS[s.camera].inside(L.feet(p["boxes"])) if len(p["conf"]) else np.zeros(0, bool)
            n_pp += int(inside.sum())
            mg = miss[miss.frame == f]
            if not len(mg) or not inside.any():
                continue
            gb = s.gt[(s.gt.clip_frame == f) & s.gt.gt_id.isin(mg.gt_id)][["x1", "y1", "x2", "y2"]].to_numpy(float)
            n_hit += len(al.match_boxes(gb, p["boxes"][inside], 0.3))
        PP.append({"voter": vname, "sample": s.name, "possible_people": n_pp,
                   "per_frame": n_pp / len(s.frames[: (NFR or len(s.frames))]), "baseline_misses": len(miss),
                   "misses_matched (IoU>=0.3)": n_hit, "share_of_possible_that_are_missed_GT": n_hit / max(1, n_pp)})
PP = pd.DataFrame(PP)
display(PP.round(3))
""")

md("""
### 1.5 Greedy combination

For each factor, the best level by mean recall (IoU 0.5 across the samples), eligible only if cam01a precision stays
within `PREC_DROP_MAX` of the baseline and the gain is at least `MIN_GAIN`. Then 2-3 combined configs (each a new run)
and the best cascade, scored the same way.
""")
code("""
T = table()
prec_col = next((c for c in T.columns if c.startswith("prec_a")), None)
p0 = T.loc["baseline", prec_col] if prec_col else np.nan
r0 = T.loc["baseline", "recall_mean"]
def eligible(v):
    return (not prec_col or not np.isfinite(T.loc[v, prec_col]) or T.loc[v, prec_col] >= p0 - PREC_DROP_MAX) \\
        and T.loc[v, "recall_mean"] >= r0 + MIN_GAIN
BEST = {}
for f in ("model", "imgsz", "conf", "nms", "tiles", "tta"):
    c = [v for v in VARIANTS if VARIANTS[v]["factor"] == f and eligible(v)]
    if c:
        BEST[f] = max(c, key=lambda v: T.loc[v, "recall_mean"])
print("best level per factor (eligible):", BEST or "none beat the baseline")

def level(f, default):
    return VARIANTS[BEST[f]]["level"] if f in BEST else default

conf_b = float(level("conf", BASE_CONF))
nms_b = float(level("nms", BASE_IOU))
model_b = POSE_X if "model" in BEST else POSE_M
imgsz_b = None if level("imgsz", "native") == "native" else int(level("imgsz", "native"))
tiles_b = level("tiles", None)
combos = {}
# C1: every winning factor together
kw = {}
if tiles_b:
    a, b = (2, 2) if tiles_b.startswith("2x2") else tuple(int(x) for x in tiles_b.split("x"))
    kw = {"tiles": [a, b], "overlap": TILE_OVERLAP, "tile_ios": TILE_IOS}
    if tiles_b.endswith("up"):
        kw["tile_imgsz"] = L.round32(2704)
if "tta" in BEST:
    kw["augment"] = "flip"
combos["C1 all winners"] = (pose_spec("C1", model_b, imgsz_b, nms_b, **kw), conf_b)
# C2: the same without tiling / TTA / x (a medium-or-lighter device class)
combos["C2 m, no tiles/TTA"] = (pose_spec("C2", POSE_M, imgsz_b if (imgsz_b or 9999) <= 2720 else None, nms_b), conf_b)
# C3: x model, winning conf / NMS, no tiling (if x won); else the light 1920 version
if "model" in BEST and tiles_b:
    combos["C3 x, no tiles"] = (pose_spec("C3", POSE_X, imgsz_b, nms_b), conf_b)
else:
    combos["C3 light 1920"] = (pose_spec("C3", POSE_M, 1920, nms_b), conf_b)
seen = set()
for n, (sp, c) in combos.items():
    k = L.spec_key({kk: vv for kk, vv in sp.items() if kk != "name"}) + f"{c}"
    if k in seen:
        print(f"{n}: same as an earlier combination, skipped"); continue
    seen.add(k)
    SPECS[sp["name"]] = sp
    if run(sp) is None:
        continue
    add_variant(n, {"kind": "plain", "conf": c, "pose": sp["name"]}, [sp["name"]],
                L.device_class(1, sp.get("tile_imgsz") or sp["imgsz"], sp["model"], tiles=bool(sp.get("tiles")),
                               augment=bool(sp.get("augment"))), "combined", n.split()[0])
    score_variant(n)
T = table()
casc = [v for v in VARIANTS if VARIANTS[v]["factor"].startswith("cascade") and (not prec_col or not np.isfinite(T.loc[v, prec_col])
        or T.loc[v, prec_col] >= p0 - PREC_DROP_MAX)]
BEST_CASCADE = max(casc, key=lambda v: T.loc[v, "recall_mean"]) if casc else None
print("best cascade:", BEST_CASCADE)
final = ["baseline"] + [v for v in VARIANTS if VARIANTS[v]["factor"] == "combined"] + ([BEST_CASCADE] if BEST_CASCADE else [])
display(T.loc[final].round(3))
""")

md("""
### 1.6 Report, the missed sheet and the configs carried forward

The proposed top configs: highest mean recall among those within the precision limit, at most one per device class
first, then the next best (2-3 in all). They are saved to `Outputs/stage1_configs.json` for stages 2-3.
""")
code("""
T = table()
ok = [v for v in final if v != "baseline" and (not prec_col or not np.isfinite(T.loc[v, prec_col]) or T.loc[v, prec_col] >= p0 - PREC_DROP_MAX)]
ok = sorted(ok, key=lambda v: -T.loc[v, "recall_mean"])
PROPOSED = []
for v in ok:  # best per device class first
    if T.loc[v, "class"] not in {T.loc[p, "class"] for p in PROPOSED}:
        PROPOSED.append(v)
for v in ok:
    if len(PROPOSED) >= 3:
        break
    if v not in PROPOSED:
        PROPOSED.append(v)
PROPOSED = PROPOSED[:3]
print("proposed:", PROPOSED)
best = PROPOSED[0] if PROPOSED else "baseline"
n_sheet = L.missed_sheet(GS[best], dets_of(best), BYNAME, OUT / "stage1_missed_sheet.png", MISSED_SHEET_N)
print(f"missed sheet: {n_sheet} GT boxes still missed by '{best}' -> Outputs/stage1_missed_sheet.png")

def ser(rc):
    return {k: v for k, v in rc.items() if k not in ("seg_dets", "head_dets")}
cfgs = {v: {"recipe": ser(VARIANTS[v]["recipe"]), "specs": {r: SPECS[r] for r in VARIANTS[v]["runs"] if r in SPECS},
            "class": VARIANTS[v]["class"], "ms_per_frame": cost_ms(v)} for v in VARIANTS}
for v, c in cfgs.items():  # seg-crop cascades need the seg spec for stage 3
    if c["recipe"].get("voters") == ["seg_crops"]:
        c["recipe"]["seg_model"] = str(SEG_M)
    if c["recipe"].get("voters") == ["head_crops"]:
        c["recipe"]["head"] = {"model": str(HEAD_MODEL), "conf": HEAD_CONF, "iou": BASE_IOU, "batch1": True, "imgsz": 640}
json.dump({"proposed": PROPOSED, "configs": cfgs, "baseline": {"model": BASE_MODEL, "conf": BASE_CONF, "imgsz": BASE_IMGSZ, "iou": BASE_IOU}},
          open(OUT / "stage1_configs.json", "w"), indent=1, default=str)
T.to_csv(OUT / "stage1_table.csv")
B = pd.concat(BREAK, ignore_index=True).drop_duplicates(["variant", "sample", "by", "value"], keep="last")
B.to_csv(OUT / "stage1_breakdown.csv", index=False)
PP.to_csv(OUT / "stage1_possible_people.csv", index=False)
if len(SAN):
    S1.to_csv(OUT / "stage1_sanity.csv", index=False)
""")

code("""
# what limits recall: the baseline's misses, by cause
G0 = GS["baseline"]
Gi = G0[G0.in_area]
miss = Gi[~Gi["hit0.5"]]
why = pd.DataFrame({
    "share_of_misses": [
        (miss.best_iou >= 0.3).mean(),
        ((miss.best_iou < 0.3) & (miss.best_iou > 0)).mean(),
        (miss.best_iou == 0).mean()],
}, index=["a box there, IoU 0.3-0.5 (loose label or loose box)", "a box overlapping, IoU < 0.3", "no box at all"])
lowc = {}
lc = L.score(L.filter_conf(RUNS["base"], RAW_CONF), SMP, POS, IOU_LEVELS)[0]
lc = lc[lc.in_area].set_index(["sample", "frame", "gt_id"])
mi = miss.set_index(["sample", "frame", "gt_id"]).index
rec_low = lc.loc[lc.index.intersection(mi), "hit0.5"].mean()
display(why.round(3))
print(f"of the baseline's misses, {rec_low:.0%} have a pose box at conf 0.05-{BASE_CONF} (low confidence)")

def md_tab(df, cols=None, fl=3):
    return al.md_table(df.reset_index() if df.index.name else df, fl) if cols is None else al.md_table(df[cols], fl)

Tn = T.reset_index()
B_base = B[B.variant.isin(["baseline", best])].pivot_table(index=["sample", "by", "value"], columns="variant",
                                                             values="recall", aggfunc="first").reset_index()
nB = B[B.variant == "baseline"][["sample", "by", "value", "n"]]
B_base = B_base.merge(nB, on=["sample", "by", "value"], how="left")

kf = {c: T.loc["baseline", c] for c in T.columns if c.startswith("rec_kf_")}
rc_ = {c: T.loc["baseline", c] for c in T.columns if c.startswith("rec_") and not c.startswith(("rec_kf", "rec03"))}
cols_main = [c for c in Tn.columns if c not in ("n_gt",)]
L1 = [f"# Detection + stitching test: stage 1 (who gets found?), {TODAY}", "",
      f"Device: {DEVICE} (Apple M-series Mac). Frames: {FRAMES_TOTAL} labelled review JPEGs "
      f"({', '.join(f'{s.name} {len(s.frames)}' for s in SMP)}). The JPEGs are re-saved from the video (one extra "
      "compression): fine for comparing variants, slightly pessimistic in absolute terms.", "",
      f"Baseline = 4.0's settings: {BASE_MODEL}, native size (2704 -> 2720), conf {BASE_CONF}, NMS IoU {BASE_IOU} "
      "(Ultralytics default; 4.0 doesn't set it). The 'native' imgsz row is the baseline itself.", "",
      "## What limits recall", "", "SUMMARY_PARAGRAPH", "",
      "## Sanity check: baseline here vs 4.0's saved boxes (same frames)", "",
      al.md_table(S1, 3) if len(SAN) else "(no tracks files)", "",
      "## All variants", "",
      "rec_* = recall at IoU 0.5 (study area), rec03_* at IoU 0.3, rec_kf_* keyframes only, rec_edited_* only keyframes "
      "Zach moved or drew (keyframes that are untouched pre-fill came from the detector itself, so rec_kf_* favours it); prec_a_S1 = cam01a precision; "
      "sit01ae has **no precision** (sitters only). dup_per100 = matched GT people with a second detection on them, per 100. "
      "torso_kp / leg_kp = share of matched detections with usable torso / leg keypoints (KP_MIN). ms_per_frame = model "
      "calls on this Mac (sum of the models a variant needs); rel_cost vs baseline.", "",
      al.md_table(Tn[cols_main], 3), "",
      "## Baseline misses by cause", "", al.md_table(why.reset_index().rename(columns={"index": "cause"}), 3), "",
      f"Of the baseline's misses, **{rec_low:.0%}** have a pose box at conf {RAW_CONF}-{BASE_CONF} (found, but below the threshold).", "",
      f"## Recall by distance band, box height, posture, occlusion, keyframe (baseline vs {best})", "",
      al.md_table(B_base, 3), "",
      "## Possible people (voters with no pose box; never counted as detections)", "", al.md_table(PP, 3), "",
      "## Proposed configs to carry forward", ""]
for v in PROPOSED:
    rc = VARIANTS[v]["recipe"]
    L1.append(f"- **{v}** ({VARIANTS[v]['class']}): mean recall {T.loc[v, 'recall_mean']:.3f} "
              f"(baseline {r0:.3f}), {T.loc[v, 'ms_per_frame']:.0f} ms/frame (x{T.loc[v, 'rel_cost']:.1f}); "
              + (f"cam01a precision {T.loc[v, prec_col]:.3f} (baseline {p0:.3f}); " if prec_col else "")
              + f"recipe `{json.dumps(ser(rc))}`")
L1 += ["", f"`Outputs/stage1_missed_sheet.png`: {n_sheet} GT boxes still missed by **{best}** (GT green, its detections "
       "red, orange under conf 0.2). Git-ignored (shows people).", "",
       "Tables: `stage1_table.csv`, `stage1_breakdown.csv`, `stage1_possible_people.csv`, `stage1_sanity.csv`; configs: "
       "`stage1_configs.json`.", "", "**Stopped after stage 1.** Waiting for Zach to approve the configs for stage 2."]
REPORT1 = OUT / f"stage1_report_{TODAY}.md"
_old1 = sorted(OUT.glob("stage1_report_*.md"))
if _old1 and "SUMMARY_PARAGRAPH" not in _old1[-1].read_text():  # a finished (hand-summarised) report is never overwritten
    REPORT1 = OUT / f"stage1_report_{TODAY}_rerun.md"
REPORT1.write_text("\\n".join(L1) + "\\n")
print("wrote", REPORT1, "(SUMMARY_PARAGRAPH is filled in by hand after reading the tables)")
""")

md("""
## Stage 2. Who is who? (runs only after stage 1's configs are approved)

For each approved detector config, on its matched detections: colour from each **region** (`poly` keypoint polygons;
`poly+bands` with box-band fallback: torso 20-50% of the box height, upper legs 50-72%, lower legs 72-100%, full
width; `mask` the seg mask split into the same bands) x signature **V0 / V1** (`appearance_lib`). Pairs as in the
previous test: same = one GT person 1-30 s apart; different (hard) = two GT people within 3 m and 10 s. Single-frame
signatures (the review frames have no tracks). **Coverage** = share of matched detections with any usable part.

*Re-ID row:* not built. Your standing decision (2026-11-29) is no re-ID networks or appearance embeddings, so identity
is removed from the start. `REID` stays False unless you decide otherwise; it would need your OK on the package and
weights (OSNet, torchreid: MIT code, weights trained on Market-1501 / MSMT17, research-use datasets).
""")
code("""
if STAGE < 2 or not STAGE2_CONFIGS:
    print("Stage 2 waits: set STAGE = 2 and STAGE2_CONFIGS to the approved stage 1 configs.")
else:
    C1 = json.load(open(TEST / "Outputs" / "stage1_configs.json"))
    S2, S2B, DISTS = [], [], {}
    for cname in STAGE2_CONFIGS:
        c = C1["configs"][cname]
        for r, sp in c["specs"].items():
            if r not in RUNS:
                SPECS[r] = sp; run(sp)
        if "seg_m" not in RUNS:
            SPECS["seg_m"] = seg_spec("seg_m", SEG_M); run(SPECS["seg_m"])
        VARIANTS.setdefault(cname, {"recipe": c["recipe"], "runs": list(c["specs"]), "class": c["class"], "factor": "stage2", "level": ""})
        dets = dets_of(cname)
        Mrows, H, N, OV = [], [], [], []
        t_meas, n_meas = 0.0, 0
        mcache = CACHE / f"stage2_meas_{L.spec_key({'c': cname, 'samples': [s.name for s in SMP]})}.pkl"  # resumable
        if mcache.exists():
            Mrows, H, N, OV, t_meas, n_meas = pickle.load(open(mcache, "rb"))
        for si, s in enumerate(SMP if not mcache.exists() else []):
            pos = POS[s.camera]
            for f in s.frames:
                d = dets[(s.name, f)]
                g = s.gt[s.gt.clip_frame == f]
                if not len(g) or not len(d["conf"]):
                    continue
                gb = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
                mt = al.match_boxes(gb, d["boxes"], 0.5)
                if not mt:
                    continue
                img = s.image(f)
                t0 = time.perf_counter()
                meas = L.measure_regions(img, d, RUNS["seg_m"].get((s.name, f)))
                t_meas += time.perf_counter() - t0; n_meas += len(d["conf"])
                ovm = tu.iou_matrix(d["boxes"], d["boxes"]); np.fill_diagonal(ovm, 0)
                gp = pos.ground(L.feet(gb))
                for i, j in mt:
                    if not pos.inside(L.feet(gb[i:i + 1]))[0]:
                        continue
                    Mrows.append({"gt_id": si * 100000 + int(g.gt_id.iloc[i]), "t": si * 1e6 + f / s.clip_fps,
                                  "gx": gp[i, 0], "gy": gp[i, 1], "foot_y": gb[i, 3], "band": str(pos.band(L.feet(gb[i:i + 1]))[0]),
                                  "posture": g.posture.iloc[i], "sample": s.name})
                    H.append(meas[j][0]); N.append(meas[j][1]); OV.append(ovm[j].max() if len(ovm) > 1 else 0.0)
        if not mcache.exists():
            pickle.dump((Mrows, H, N, OV, t_meas, n_meas), open(str(mcache) + ".tmp", "wb")); os.replace(str(mcache) + ".tmp", mcache)
        M = pd.DataFrame(Mrows)
        src = (ROOT / "Detection" / "processing" / "4.0_process_footage.py").read_text()
        tau = float(re.search(r"STITCH_TAU = \\(?\\s*([\\d.]+)", src).group(1))
        tab, by, P, rec_today, dists = L.pairs_auc_table(M, H, N, OV, tau, SAME_DT_S, DIFF_DT_S, DIFF_M, N_BOOT)
        DISTS[cname] = (dists, P)
        tab.insert(0, "config", cname); by.insert(0, "config", cname)
        tab["ms_per_detection"] = 1000 * t_meas / max(1, n_meas) / (len(L.REGIONS) * len(L.SIG_VARIANTS) + 2)
        S2.append(tab); S2B.append(by)
        print(f"{cname}: {len(M)} matched GT boxes, {P.same.sum()} same / {(~P.same).sum()} different pairs; "
              f"today's recall (V0 poly at {tau}) {rec_today:.2f}")
    S2 = pd.concat(S2, ignore_index=True); S2B = pd.concat(S2B, ignore_index=True)
    display(S2.round(3)); S2.to_csv(OUT / "stage2_table.csv", index=False); S2B.to_csv(OUT / "stage2_by.csv", index=False)
    S2["key"] = S2["region"] + "/" + S2["signature"]
    MEAN_AUC = S2.groupby("key")[["auc", "coverage", "false_join_rate"]].mean().sort_values("auc", ascending=False)
    display(MEAN_AUC.round(3))
    BEST_KEY = tuple(MEAN_AUC.index[0].split("/"))
    print("stage 2's best signature (mean AUC over the configs):", BEST_KEY)
"""
)

md("""
## Stage 2b. Linking one person across recording gaps

Two linkers on equal terms, each crossed with the signatures V0, V1, R and stage 2's best:

- **L7** = `tracking_utils.link_chapters` (7.0 at GoPro chapter boundaries) with 4.0's settings: reach from the last
  trusted ground point (`STITCH_MAX_SPEED_MS` x time + `STITCH_SLACK_M`), else box overlap; colour limit; edge 2 s.
  Copied into `dst_lib.link_l7` with one change: the recording gap is added to the time between the pieces (7.0 assumes
  chapters touch). The check below shows the copy equals `link_chapters` at gap 0.
- **LR** = `cross_clip_links` (Rachel, 2ddf051): median position (uncertainty <= 1 m, >= 3 rows) in the clip's last /
  first 2 s, within 1 m, Hungarian on dist + 2 x colour (0.6 if none), linked only when "likely".

Colour limits are put on equal terms with stage 2's pairs (`CALIB_CONFIG`): L7's limit for every signature gives the
same same-person recall as V0 at 4.0's `STITCH_TAU`; LR's gives the same recall as R at 0.35.

**Data.** Positions and pieces from 4.0's `<clip>_tracks.csv` (+ 5.0's positions); colour from the labelled review
JPEGs nearest each piece end (within 2 s, widened to 3 s); GT person of each piece = majority of its GT matches on the
labelled frames. **Simulated gaps:** each labelled window is cut into 11 s clips with gaps of 2 / 5 / 10 / 21 s
(cam01a label_S1: 2 / 5 s, shorter clips), everything inside a gap dropped, each piece keeps its own ID; the cut is
repeated with its start shifted every 4 s (boundaries overlap in time: not independent).
""")
code("""
if STAGE < 2 or not STAGE2_CONFIGS:
    print("Stage 2b waits for stage 2.")
else:
    s40 = L.load_40()
    dC, PC = DISTS[CALIB_CONFIG]
    SIG2B = [("poly", "V0"), ("poly", "V1"), ("shoulder", "R")] + ([BEST_KEY] if BEST_KEY not in
                                                                  [("poly", "V0"), ("poly", "V1"), ("shoulder", "R")] else [])
    lim7, rec7 = L.calibrate_limits(dC, PC, ("poly", "V0"), s40.STITCH_TAU, SIG2B)
    limR, recR = L.calibrate_limits(dC, PC, ("shoulder", "R"), LR_LIKELY, SIG2B)
    LIMITS = {**{("L7", k): v for k, v in lim7.items()}, **{("LR", k): v for k, v in limR.items()},
              **{("L7 @LR limits", k): v for k, v in limR.items()}, **{("LR @L7 limits", k): v for k, v in lim7.items()}}
    LINKERS = ["L7", "LR", "L7 @LR limits", "LR @L7 limits"]  # the last two: same method, the other's limits (fairness check)
    LIM_TAB = pd.DataFrame([{"signature": "/".join(k), "L7 limit": lim7[k], "LR limit": limR[k]} for k in SIG2B])
    print(f"L7 limits at same-person recall {rec7:.2f} (V0 at {s40.STITCH_TAU}); LR limits at {recR:.2f} (R at {LR_LIKELY})")
    display(LIM_TAB.round(3))

    # the copy of link_chapters equals the original at gap 0 (4.0's own hue signatures)
    s = SMP[[x.camera for x in SMP].index("cam01c")]
    d = L.load_track_frames(s.cfg, s.clip_id)
    fps = float(d["process_fps"].iloc[0])
    cl = L.simulate_clips(d, s.frames[0] / s.clip_fps, s.frames[-1] / s.clip_fps, CLIP_S, 0.0, 0.0)
    n_same = n_all = 0
    for (sa, A_df), (sb, B_df) in zip(cl[:-1], cl[1:]):
        A, B = tu.track_table(A_df), tu.track_table(B_df)
        ref = tu.link_chapters(A, B, float(A_df.t_s.max()), fps, s40.STITCH_SLACK_M, s40.STITCH_TAU, max_speed=s40.STITCH_MAX_SPEED_MS,
                               dist_per_m=s40.STITCH_DIST_PER_M, edge_s=LINK_EDGE_S, held_iou=s40.HELD_IOU_MIN)
        A2 = [{**r, "sig1": {"own": r["sig1"]}} for r in A]; B2 = [{**r, "sig0": {"own": r["sig0"]}} for r in B]
        mine = L.link_l7(A2, B2, float(A_df.t_s.max()), fps, 0.0, "own", s40.STITCH_TAU, s40.STITCH_SLACK_M,
                         s40.STITCH_MAX_SPEED_MS, s40.STITCH_DIST_PER_M, LINK_EDGE_S, s40.HELD_IOU_MIN)
        a_ = {(int(r.track_a), int(r.track_b)) for r in ref.itertuples()}
        b_ = {(int(A[i]["track_id"]), int(B[j]["track_id"])) for i, j, *_ in mine}
        n_same += a_ == b_; n_all += 1
    print(f"link_l7 at gap 0 == tracking_utils.link_chapters on {n_same} / {n_all} boundaries")

    R2B, PERS, LNK = [], [], []
    for s in SMP:
        d = L.load_track_frames(s.cfg, s.clip_id)
        fps = float(d["process_fps"].iloc[0])
        ident, fsig = L.label_frame_signatures(d, s, RUNS["seg_m"], SIG2B)
        t_lo, t_hi = s.frames[0] / s.clip_fps, s.frames[-1] / s.clip_fps
        span = t_hi - t_lo
        gaps = GAPS_S if span >= SHORT_SPAN_S else GAPS_SHORT_S
        cov = {"/".join(k): np.mean([bool(v[k]) for v in fsig.values()]) for k in SIG2B}
        print(f"{s.name}: {span:.0f} s labelled, {ident[ident.gt_id >= 0].gt_id.nunique()} GT people on 4.0 tracks; "
              f"signature coverage {({k: round(v, 2) for k, v in cov.items()})}")
        for gap in gaps:
            gcache = CACHE / f"stage2b_{L.spec_key({'s': s.name, 'gap': gap, 'lim': sorted((a, '/'.join(k), round(v, 6)) for (a, k), v in LIMITS.items()), 'clip': CLIP_S, 'step': OFFSET_STEP_S})}.pkl"
            if gcache.exists():  # resumable: this sample x gap is done
                pr_, lk_, r2_ = pickle.load(open(gcache, "rb"))
                PERS += pr_; LNK += lk_; R2B += r2_
                continue
            n0 = (len(PERS), len(LNK), len(R2B))
            L.battery_check()
            clip_s = CLIP_S if span >= SHORT_SPAN_S else (span - gap) / 2
            offs = np.arange(0, clip_s + gap, OFFSET_STEP_S) if span >= SHORT_SPAN_S else [0.0]
            for off in offs:
                clips = L.simulate_clips(d, t_lo, t_hi, clip_s, gap, off)
                if len(clips) < 2:
                    continue
                pr, lk, cnt, gtp, npc, ms = L.run_linkers(clips, ident, fsig, SIG2B, LIMITS, s40, fps, gap, LINK_EDGE_S)
                for df in (pr, lk):
                    if len(df):
                        df["sample"], df["gap_s"], df["offset"] = s.name, gap, off
                PERS.append(pr); LNK.append(lk)
                for lkr in LINKERS:
                    for k in SIG2B:
                        sk = "/".join(k)
                        R2B.append({"sample": s.name, "gap_s": gap, "offset": off, "linker": lkr, "signature": sk,
                                    "ids_counted": cnt[sk + "|" + lkr], "gt_people": gtp, "pieces": npc,
                                    "ms_per_boundary": ms.get(f"{lkr}|{sk}", np.nan)})
            pickle.dump((PERS[n0[0]:], LNK[n0[1]:], R2B[n0[2]:]), open(str(gcache) + ".tmp", "wb"))
            os.replace(str(gcache) + ".tmp", gcache)
    PERS = pd.concat([p for p in PERS if len(p)], ignore_index=True)
    LNK = pd.concat([x for x in LNK if len(x)], ignore_index=True)
    R2B = pd.DataFrame(R2B)
    # score per sample x gap x linker x signature, summed over the shifted cuts
    T2B = []
    for (sn, gap), pp in PERS.groupby(["sample", "gap_s"]):
        pp = pp.assign(boundary=pp["offset"].astype(str) + "_" + pp["boundary"].astype(str))
        ll = LNK[(LNK["sample"] == sn) & (LNK["gap_s"] == gap)]
        ll = ll.assign(boundary=ll["offset"].astype(str) + "_" + ll["boundary"].astype(str))
        for lkr in LINKERS:
            for k in SIG2B:
                sk = "/".join(k)
                row = {"sample": sn, "gap_s": gap, "linker": lkr, "signature": sk, **L.score_links(pp, ll, lkr, sk)}
                rr = R2B[(R2B["sample"] == sn) & (R2B["gap_s"] == gap) & (R2B["linker"] == lkr) & (R2B["signature"] == sk)]
                row.update({"ids_per_gt_person": (rr.ids_counted / rr.gt_people).mean(),
                            "pieces_per_gt_person": (rr.pieces / rr.gt_people).mean(), "ms_per_boundary": rr.ms_per_boundary.mean()})
                T2B.append(row)
    T2B = pd.DataFrame(T2B)
    T2B.to_csv(OUT / "stage2b_table.csv", index=False); PERS.to_csv(OUT / "stage2b_persons.csv", index=False)
    LNK.to_csv(OUT / "stage2b_links.csv", index=False)
    show = ["sample", "gap_s", "linker", "signature", "linkable_all", "right_all", "wrong_all", "missed_all", "recall_still",
            "recall_moving", "linkable_moving", "wrong_still", "wrong_moving", "unverifiable", "ids_per_gt_person",
            "pieces_per_gt_person", "ms_per_boundary"]
    display(T2B[show].round(3))
    # moving people: who could any linker reach across each gap?
    REACH = []
    for (sn, gap), pp in PERS.groupby(["sample", "gap_s"]):
        known = pp["still"].map(lambda x: x is not None and x == x)
        mv = pp[known & ~pp["still"].map(lambda x: bool(x) if x is not None and x == x else True)]
        best_rec = T2B[(T2B["sample"] == sn) & (T2B["gap_s"] == gap)]["recall_moving"].max()
        REACH.append({"sample": sn, "gap_s": gap, "linkable_people": len(pp), "moving": len(mv),
                      "speed_unknown": int((~known).sum()), "still_share": 1 - len(mv) / max(1, known.sum()),
                      "moving_within_1m (LR reach)": (mv["disp_m"] <= 1.0).mean() if len(mv) else np.nan,
                      "moving_within_L7_reach": (mv["disp_m"] <= s40.STITCH_MAX_SPEED_MS * (gap + 2 * LINK_EDGE_S) + s40.STITCH_SLACK_M).mean() if len(mv) else np.nan,
                      "best_linker_recall_moving": best_rec,
                      "median_disp_moving_m": mv["disp_m"].median() if len(mv) else np.nan})
    REACH = pd.DataFrame(REACH)
    display(REACH.round(3))
    # why linkable people are missed: geometry first (no position / out of reach), then colour
    WHY = []
    for (sn, gap), pp in PERS.groupby(["sample", "gap_s"]):
        pp = pp.assign(bkey=pp["offset"].astype(str) + "_" + pp["boundary"].astype(str))
        ll = LNK[(LNK["sample"] == sn) & (LNK["gap_s"] == gap) & (LNK["verdict"] == "right")]
        ll = ll.assign(bkey=ll["offset"].astype(str) + "_" + ll["boundary"].astype(str))
        for lkr in ("L7", "LR"):
            for k in SIG2B:
                sk = "/".join(k)
                got = set(zip(ll.loc[(ll.linker == lkr) & (ll.sig == sk), "bkey"], ll.loc[(ll.linker == lkr) & (ll.sig == sk), "gt"]))
                miss = pp[[(b_, g_) not in got for b_, g_ in zip(pp["bkey"], pp["gt"])]]
                if lkr == "LR":
                    geo = {"no position before gap": int((~miss.lr_pos_a).sum()),
                           "no position after gap": int((miss.lr_pos_a & ~miss.lr_pos_b).sum()),
                           "positions > 1 m apart": int((miss.lr_pos_a & miss.lr_pos_b & ~(miss.lr_dist_m <= 1.0)).sum())}
                    col = len(miss) - sum(geo.values())
                else:
                    geo = {"out of reach / no overlap": int((~miss.l7_geom_ok).sum())}
                    col = int(miss.l7_geom_ok.sum())
                WHY.append({"sample": sn, "gap_s": gap, "linker": lkr, "signature": sk, "linkable": len(pp), "missed": len(miss),
                            **geo, "colour (none / over limit / lost the assignment)": col})
    WHY = pd.DataFrame(WHY).fillna(0)
    display(WHY)
""")

md("""
### Real GoPro cases and the ESP32 clips

- **Real GoPro cases:** the joined / held / possible_links rows of `cam01c/checks/join_check_*/checklist.csv` that carry
  Zach's verdicts, re-scored with each linker. Runs only when such a checklist exists.
- **ESP32 (cam02c):** both linkers on the same consecutive clip pairs, agreement, and a check sheet per method of up to
  30 links where they disagree. Runs only when the cam02c clips are reachable (manifest path under the footage root).
""")
code("""
if STAGE < 2 or not STAGE2_CONFIGS:
    print("waits for stage 2")
else:
    cfg_c = load_config(SITE, "cam01c")
    lists = sorted(Path(cfg_c["checks_dir"]).glob("join_check_*/checklist.csv"))
    REAL_NOTE = (f"{len(lists)} join-check checklist(s) found" if lists else
                 f"no join_check_*/checklist.csv under {cfg_c['checks_dir']} (nor on the drive): real GoPro cases not scored")
    print(REAL_NOTE)
    cfg_e = load_config(SITE, "cam02c")
    man = pd.read_csv(ROOT / "Data" / "footage_manifest.csv")
    me = man[man["camera_position_id"] == "cam02c"]
    bases = [b for b in (cfg_e["footage_root"] / "raw_video" if cfg_e["footage_root"] else None, cfg_e["working_root"]) if b is not None]
    found = [f for f in me["filename"] if any((Path(b) / f).exists() for b in bases)]
    ESP_NOTE = (f"cam02c: {len(found)} of {len(me)} clips reachable" if found else
                f"cam02c: none of the {len(me)} manifest clips is reachable (looked for e.g. {me['filename'].iloc[0]} under "
                f"{', '.join(str(b) for b in bases)}): ESP32 part skipped")
    print(ESP_NOTE)
""")

code("""
if STAGE >= 2 and STAGE2_CONFIGS:
    keep = ["config", "region", "signature", "coverage", "auc", "auc_lo", "auc_hi", "false_join_rate", "limit_at_today_recall",
            "same_recall_at_0.35", "false_join_at_0.35", "n_same", "n_diff", "ms_per_detection"]
    BY = S2B.copy()
    BY["key"] = BY["region"] + "/" + BY["signature"]
    by_band = BY[BY["band"].notna()].pivot_table(index=["config", "key"], columns="band", values="auc").reset_index() if "band" in BY else pd.DataFrame()
    by_post = BY[BY["posture"].notna()].pivot_table(index=["config", "key"], columns="posture", values="auc").reset_index() if "posture" in BY else pd.DataFrame()
    agg = T2B.groupby(["gap_s", "linker", "signature"])[["linkable_all", "right_all", "wrong_all", "missed_all", "linkable_still",
                                                         "right_still", "linkable_moving", "right_moving", "wrong_still",
                                                         "wrong_moving", "unverifiable"]].sum().reset_index()
    agg["recall_still"] = agg.right_still / agg.linkable_still
    agg["recall_moving"] = agg.right_moving / agg.linkable_moving.replace(0, np.nan)
    agg["wrong_per_100_right"] = 100 * agg.wrong_all / agg.right_all.replace(0, np.nan)
    L2 = [f"# Detection + stitching test: stage 2 (who is who?) and 2b (linking across gaps), {TODAY}", "",
          "CONCLUSIONS", "",
          "## Stage 2: signatures on the approved detector configs", "",
          "Single-frame signatures on the labelled review JPEGs (re-saved: one extra compression). Pairs: same = one GT person "
          "1-30 s apart; different = two GT people within 3 m and 10 s. AUC with a 95% range from resampled GT people. "
          "False-join rate = share of different-person pairs under the limit that keeps today's same-person recall "
          f"(V0 / poly at STITCH_TAU = {tau}). R = cross_clip_links.torso_hist (shoulder crop, 12x6x6 HSV); R+ov = R with 4.0's "
          "overlap rule (a box overlapping another by IoU >= 0.3 gives no colour), to separate the two effects on coverage; "
          "mask/R = R's histogram on the seg mask's torso band. Coverage = share of matched detections with a usable signature.", "",
          al.md_table(S2[keep], 3), "", "### Mean over the three configs", "", al.md_table(MEAN_AUC.reset_index(), 3), "",
          "### AUC by distance band", "", al.md_table(by_band, 3), "", "### AUC by GT posture", "", al.md_table(by_post, 3), "",
          "## Stage 2b: linking across recording gaps", "",
          f"Limits (equal same-person recall on stage 2's `{CALIB_CONFIG}` pairs): L7 at {rec7:.2f} (V0 at {s40.STITCH_TAU}), "
          f"LR at {recR:.2f} (R at {LR_LIKELY}).", "", al.md_table(LIM_TAB, 3), "",
          f"Check: `link_l7` at gap 0 equals `tracking_utils.link_chapters` on {n_same} / {n_all} boundaries.", "",
          "Linkable = a GT person with a labelled piece ending in the last 2 s before the gap and one starting in the first "
          "2 s after it. Still = median speed < 0.3 m/s on both sides (cross_clip_links' SLOW_SPEED_MS). Right / wrong = the "
          "link joins pieces of the same / two different GT people (wrong is the worst error: 'when unsure, don't join'); "
          "unverifiable = a link touching a piece with no GT person (unlabelled people: 01ae labels sitters only). "
          "IDs per GT person: after chaining the links, labelled pieces' IDs per GT person (1.0 = perfect; pieces per GT "
          "person = no linking).", "",
          "### All samples, summed over the shifted cuts", "", al.md_table(agg, 3), "",
          "### Per sample", "", al.md_table(T2B[show], 3), "",
          "### Moving people: who can any linker reach?", "", al.md_table(REACH, 3), "",
          "### Why linkable people were missed", "", al.md_table(WHY, 3), "",
          "### Real GoPro cases and ESP32", "", f"- {REAL_NOTE}", f"- {ESP_NOTE}", "",
          "**Stopped after stage 2 / 2b.** Waiting for Zach."]
    REPORT2 = OUT / f"stage2_report_{TODAY}.md"
    _old2 = sorted(OUT.glob("stage2_report_*.md"))
    if _old2 and "\\nCONCLUSIONS\\n" not in _old2[-1].read_text():  # a finished report is never overwritten
        REPORT2 = OUT / f"stage2_report_{TODAY}_rerun.md"
    REPORT2.write_text("\\n".join(L2) + "\\n")
    print("wrote", REPORT2, "(CONCLUSIONS filled in by hand)")
""")

md("""
## Stage 3. One track per real person? (gated)

**Gate:** `full_01ad_0200-0400_1fps/annotations_gt.zip` exists **and** the footage drive is mounted. Each approved
combination runs **4.0's own `process_clip`** (detect -> ground points -> GroundBased tracker -> stitching) over each
labelled window at the clip's process fps, with only the detector (`tracking_utils.detect`) and the colour measure
(`tracking_utils.hue_features` / `HUE_COLS`, for V1 grey bands and the band fallback) swapped by `dst_lib.patched_40`
(restored afterwards); `mark_tracked` is a no-op, so the manifest is never touched, and outputs go to
`Outputs/stage3/`. Compared with the pipeline's existing `tracks.csv` for the same windows and with a baseline re-run
of the window (the existing file was tracked over the whole clip).

*Sitting time:* the pipeline's sitting time comes from 5.0 + 7.1 (rules), which this test doesn't run on test tracks.
Stage 3 reports, per GT sitter, the longest stretch one track holds them while GT says sitting: the most a Sitting
instance could get from those tracks.
""")
code("""
gate_gt = (load_config(SITE, "cam01c")["calib_dir"] / "review" / "full_01ad_0200-0400_1fps" / "annotations_gt.zip").exists()
fr = load_config(SITE, "cam01c")["footage_root"]
gate_drive = bool(fr) and Path(fr).exists()
if STAGE < 3 or not STAGE3_COMBOS:
    print("Stage 3 waits: set STAGE = 3 and STAGE3_COMBOS after stage 2.")
elif not (gate_gt and gate_drive):
    print("Stage 3 waiting on: " + "; ".join(x for x, ok in (
        ("full_01ad_0200-0400_1fps/annotations_gt.zip (label it in CVAT)", gate_gt),
        (f"the footage drive ({fr})", gate_drive)) if not ok))
else:
    mod40 = L.load_40()
    C1 = json.load(open(TEST / "Outputs" / "stage1_configs.json"))
    combos = [("baseline rerun", "poly", "V0")] + list(STAGE3_COMBOS)
    S3, S3P = [], []
    for cname, region, sig in combos:
        rc = dict(C1["configs"]["baseline" if cname == "baseline rerun" else cname]["recipe"])
        specs = C1["configs"]["baseline" if cname == "baseline rerun" else cname]["specs"]
        rc["pose"] = specs[rc["pose"]]
        if rc.get("seg") in specs: rc["seg"] = specs[rc["seg"]]
        if rc.get("voters") == ["seg_crops"]: rc["seg"] = {"model": str(ROOT / rc["seg_model"]) if not Path(rc["seg_model"]).is_absolute() else rc["seg_model"], "conf": RAW_CONF, "iou": BASE_IOU}
        if rc.get("head") in specs: rc["head"] = specs[rc["head"]]
        if region == "mask":
            print(f"{cname} / mask: the mask region inside 4.0 needs seg per frame; not wired into stage 3 yet: skipped"); continue
        det_fn = L.recipe_detector(rc, DEVICE)
        hue_fn = (lambda img, b, k, fb=(region == "poly+bands"): L.grey5_hue_features(img, b, k, fb)) if (sig == "V1" or region == "poly+bands") else None
        nb = tu.HUE_BINS + 5 if hue_fn is not None else None
        for cam, clip, a, b_, gname in STAGE3_WINDOWS:
            smp = BYNAME.get(gname)
            if smp is None:
                print(f"{gname}: no GT, skipped"); continue
            cfg = load_config(SITE, cam)
            row = al.manifest_rows(SITE, cam).set_index("clip_id").loc[clip].to_dict(); row["clip_id"] = clip
            od = OUT / "stage3" / re.sub(r"[^\\w.-]+", "_", f"{cname}_{region}_{sig}") / clip[-4:]
            with L.patched_40(mod40, det_fn, hue_fn, nb):
                secs = L.run_40_window(mod40, cfg, row, a, b_, od, None, DEVICE, "test recipe", RAW_CONF, None)
            tr = pd.read_csv(od / f"{clip}_tracks.csv", low_memory=False)
            tr["track_id"] = tr.track_id.fillna(-1).astype(int)
            per, Mx, crowded = L.score_tracks(tr, smp, POS[cam], crowd_n=CROWD_N, crowd_m=CROWD_M)
            per.insert(0, "combo", f"{cname} / {region} / {sig}"); per.insert(1, "window", f"{clip[-4:]} {a}-{b_} s")
            per["s_per_window"] = secs
            S3P.append(per)
        # the pipeline's existing tracks for the same windows
    for cam, clip, a, b_, gname in STAGE3_WINDOWS:
        smp = BYNAME.get(gname)
        if smp is None: continue
        tr = al.load_tracks(load_config(SITE, cam), clip)
        per, _, _ = L.score_tracks(tr, smp, POS[cam], crowd_n=CROWD_N, crowd_m=CROWD_M)
        per.insert(0, "combo", "pipeline tracks.csv (whole clip)"); per.insert(1, "window", f"{clip[-4:]} {a}-{b_} s")
        S3P.append(per)
    S3P = pd.concat(S3P, ignore_index=True)
    S3P.to_csv(OUT / "stage3_per_person.csv", index=False)
    agg = S3P.groupby(["combo", "window", "group"]).agg(people=("gt_id", "size"), pieces=("pieces", "mean"), covered=("covered", "mean"),
          id_switches=("id_switches", "mean"), id_recall=("id_recall", "mean"), in_merged=("in_merged_track", "mean"),
          sit_s_gt=("sitting_s_gt", "sum"), sit_s_one_track=("sitting_s_one_track", "sum")).reset_index()
    crowd = S3P[S3P.crowded_share >= 0.5].groupby(["combo", "window"]).agg(people=("gt_id", "size"), pieces=("pieces", "mean"),
          id_recall=("id_recall", "mean")).reset_index()
    display(agg.round(3)); display(crowd.round(3))
    L3 = [f"# Detection + stitching test: stage 3 (one track per person?), {TODAY}", "",
          "4.0's own process_clip per window with the detector / colour swapped; study area; labelled frames.", "",
          "## By group", "", al.md_table(agg, 3), "", "## Crowded moments (people in a crowd >= half their frames)", "",
          al.md_table(crowd, 3), "", "## Recommendation", "", "(filled in by hand from the tables)", "", "**Stopped after stage 3.**"]
    (OUT / f"stage3_report_{TODAY}.md").write_text("\\n".join(L3) + "\\n")
""")


def build():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    p = HERE / "detection_stitching_test.ipynb"
    p.write_text(json.dumps(nb, indent=1) + "\n")
    return p, nb


def execute(nb, out_path, overrides):
    import copy
    import nbformat
    from nbclient import NotebookClient

    nb = copy.deepcopy(nb)
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "STAGE = 1" in "".join(c["source"]):
            src = "".join(c["source"])
            for k, v in overrides.items():
                src = src.replace(f"{k} = False", f"{k} = {v}", 1)
            c["source"] = src.splitlines(keepends=True)
    for c in nb["cells"]:
        c["source"] = "".join(c["source"])
    nbn = nbformat.from_dict(nb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nbn, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    try:
        client.execute()
    except Exception as e:  # the quick pass stops on purpose with SystemExit
        print(f"stopped: {type(e).__name__}: {str(e)[-600:]}")
    nbformat.write(nbn, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    path, nb = build()
    print("wrote", path)
    if "--quick" in sys.argv:
        execute(nb, HERE / "Outputs" / "quick" / "quick_run.ipynb", {"QUICK": "True"})
    elif "--run" in sys.argv:
        execute(nb, HERE / "Outputs" / "full_run.ipynb", {})
