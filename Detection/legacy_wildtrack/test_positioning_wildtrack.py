from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Detection" / "features"))
from project_config import load_config, clip_fps
import body_geometry as bg

# ---------- settings ----------
# WILDTRACK only: scores ground placement against the annotated positions. Everything is
# compared in WILDTRACK's local frame (before the UTM alignment) so nothing else adds error.
MODEL_NAME = "yolov8m-pose"
MIN_IOU = 0.5
DIST_BINS = [0, 10, 20, np.inf]  # m from the camera's nadir
GOOD_M = 0.5
HEAD_RANGE = (1.4, 2.0)  # plausible standing head heights, m
MAX_SPEED_MS = 3.0  # jump threshold, as in check_tracks.py
METHODS = ["box", "ankle", "proportion", "cascade"]
COLORS = {"box": "#2a78d6", "ankle": "#eb6834", "proportion": "#1baf7a", "cascade": "#eda100"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"

# ---------- paths ----------
cfg = load_config("wildtrack", "C1")  # WILDTRACK test dataset
cam_id, view = cfg["camera"], cfg["view_num"]
fps = clip_fps(cfg)
out_dir = cfg["checks_dir"] / "positioning_test"
out_dir.mkdir(parents=True, exist_ok=True)
gt_files = sorted((cfg["dataset_root"] / "annotations_positions").glob("*.json"))
if not gt_files:
    raise SystemExit("No WILDTRACK annotations found. Is the working drive mounted?")

cam = bg.wildtrack_camera(cfg)
image_h = bg.image_height(cfg)
print(f"{cam_id}: camera {cam.height:.2f} m above the ground, nadir at ({cam.nadir[0]:.1f}, {cam.nadir[1]:.1f}) m (WILDTRACK frame)")

# ---------- ground points for every YOLO detection (ByteTrack tracks) ----------
dets = pd.read_csv(cfg["detections_dir"] / f"detections_{cam_id}_{MODEL_NAME}.csv")
offset, n_off = bg.ankle_offset_frac(dets)
print(f"Ankle → ground offset: {offset:.3f} of box height (median over {n_off} unoccluded detections with a confident ankle)")

occ = np.zeros(len(dets), bool)
for _, idx in dets.groupby("frame").indices.items():
    occ[idx] = bg.occluded_bottom(dets.iloc[idx][["x1", "y1", "x2", "y2"]].values)
dets["occluded"] = occ
gp = pd.concat([bg.ground_points(t, cam, fps, offset, image_h) for _, t in dets.groupby("track_id")]).sort_index()
gp["cascade_x"], gp["cascade_y"] = gp["position_x"], gp["position_y"]

# ---------- match annotated people to detections ----------
def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


by_file = {Path(f).stem: g for f, g in gp.groupby("file")}
pairs = []
for f in gt_files:
    d = by_file.get(f.stem)
    if d is None:
        continue
    people = [(p, next(v for v in p["views"] if v["viewNum"] == view)) for p in json.load(open(f))]
    people = [(p, v) for p, v in people if v["xmin"] != -1]
    if not people:
        continue
    m = iou(np.array([[v["xmin"], v["ymin"], v["xmax"], v["ymax"]] for _, v in people], float), d[["x1", "y1", "x2", "y2"]].values)
    for gi, di in zip(*linear_sum_assignment(-m)):
        if m[gi, di] >= MIN_IOU:
            pid = people[gi][0]["positionID"]
            pairs.append({"idx": d.index[di], "person_id": people[gi][0]["personID"],
                          "gt_x": -3.0 + 0.025 * (pid % 480), "gt_y": -9.0 + 0.025 * (pid // 480)})
pairs = pd.DataFrame(pairs).set_index("idx")
m = gp.loc[pairs.index].join(pairs)
m["dist_cam"] = np.hypot(m["gt_x"] - cam.nadir[0], m["gt_y"] - cam.nadir[1])
m["dist_bin"] = pd.cut(m["dist_cam"], DIST_BINS, labels=["0–10 m", "10–20 m", "20+ m"], right=False)
for meth in METHODS:
    m[f"err_{meth}"] = np.hypot(m[f"{meth}_x"] - m["gt_x"], m[f"{meth}_y"] - m["gt_y"])
print(f"{len(m)} detections matched to annotated people (IoU ≥ {MIN_IOU})")

# ================= 1. placement error =================
def summarize(df, group):
    rows = []
    for meth in METHODS:
        e = df[f"err_{meth}"]
        rows.append({"group": group, "method": meth, "n": int(e.notna().sum()), "coverage": e.notna().mean(),
                     "median_m": e.median(), "p90_m": e.quantile(0.9), f"under_{GOOD_M}m": (e < GOOD_M).sum() / max(e.notna().sum(), 1)})
    return rows


rows = summarize(m, "all")
for b, g in m.groupby("dist_bin", observed=True):
    rows += summarize(g, f"distance {b}")
rows += summarize(m[~m["occluded"]], "not occluded")
rows += summarize(m[m["occluded"]], "occluded")
summary = pd.DataFrame(rows)
summary.to_csv(out_dir / "placement_error.csv", index=False)
m[["frame", "file", "track_id", "person_id", "gt_x", "gt_y", "dist_cam", "occluded", "position_source"]
  + [f"err_{x}" for x in METHODS]].to_csv(out_dir / "placement_error_detections.csv")

print("\n1. Placement error (m) vs annotated position")
for group, g in summary.groupby("group", sort=False):
    print(f"  {group}  (n = {len(m) if group == 'all' else int(g['n'].max())} matched)")
    for _, r in g.iterrows():
        print(f"    {r['method']:<11} coverage {r['coverage']:>4.0%}  median {r['median_m']:5.2f}  p90 {r['p90_m']:5.2f}  "
              f"under {GOOD_M} m {r[f'under_{GOOD_M}m']:>4.0%}")
src = m["position_source"].value_counts(normalize=True)
print("  cascade sources: " + ", ".join(f"{k} {v:.0%}" for k, v in src.items()))
for s, g in m.groupby("position_source"):
    print(f"    cascade error when source = {s:<10} median {g['err_cascade'].median():.2f} m, p90 {g['err_cascade'].quantile(.9):.2f} m (n = {len(g)})")
print(f"  boxes cut off at the image's bottom edge: {int(m['cut_off'].sum())} matched; their box error median "
      f"{m.loc[m['cut_off'], 'err_box'].median():.2f} m, cascade placed {m.loc[m['cut_off'], 'err_cascade'].notna().mean():.0%} of them")

# uncertainty_m table for body_geometry.UNCERTAINTY_M: median cascade error per source × distance band
unc = m.groupby(["position_source", "dist_bin"], observed=False)["err_cascade"].agg(["median", "size"])
unc.reset_index().to_csv(out_dir / "uncertainty_by_source_distance.csv", index=False)
print("  uncertainty_m = median error per source × distance band (n):")
for s in ("ankle", "proportion", "held", "box"):
    cells = [unc.loc[(s, b)] if (s, b) in unc.index else pd.Series({"median": np.nan, "size": 0}) for b in ["0–10 m", "10–20 m", "20+ m"]]
    print(f"    {s:<11}" + "".join(f"  {c['median']:5.2f} (n={int(c['size'])})" for c in cells))

# plot: median error vs distance, one line per method
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
bins = np.arange(0, np.ceil(m["dist_cam"].max()) + 2, 2)
centers = (bins[:-1] + bins[1:]) / 2
labels = {0: [], 1: []}  # (y at line end, x, method) per panel
for meth in METHODS:
    g = m.groupby(pd.cut(m["dist_cam"], bins), observed=False)[f"err_{meth}"]
    med, n = g.median().to_numpy(copy=True), g.count().to_numpy()
    med[n < 10] = np.nan  # too few to plot
    share = g.apply(lambda e: (e < GOOD_M).mean() if e.notna().sum() >= 10 else np.nan).values
    for k, y in ((0, med), (1, share)):
        axes[k].plot(centers, y, color=COLORS[meth], lw=2, marker="o", ms=4, zorder=3 if meth == "cascade" else 2)
        last = np.flatnonzero(~np.isnan(y))
        if len(last):
            labels[k].append([y[last[-1]], centers[last[-1]], meth])
for k, ax in enumerate(axes):  # end labels, spread apart where lines finish close together
    lo_y, hi_y = ax.get_ylim()
    gap = 0.05 * (hi_y - lo_y)
    lab = sorted(labels[k])
    for i in range(1, len(lab)):
        lab[i][0] = max(lab[i][0], lab[i - 1][0] + gap)
    for y, x, meth in lab:
        ax.annotate(meth, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=COLORS[meth], fontweight="bold")
axes[0].set_ylabel("median placement error (m)", color=MUTED)
axes[0].set_title("Median error vs distance from camera", loc="left", fontsize=11, color=INK)
axes[1].set_ylabel(f"share under {GOOD_M} m", color=MUTED)
axes[1].set_ylim(0, 1)
axes[1].set_title(f"Share of detections placed within {GOOD_M} m", loc="left", fontsize=11, color=INK)
for ax in axes:
    ax.set_xlabel("distance from camera nadir (m, 2 m bins with ≥ 10 detections)", color=MUTED)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
fig.suptitle(f"{cam_id} ground placement vs WILDTRACK annotations ({len(m)} matched detections)", x=0.06, ha="left", fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(out_dir / "placement_error_vs_distance.png", dpi=150, facecolor="white")

# ================= 2. geometry sanity check: standing head height =================
stand = gp[(bg.hip_angle(gp) >= bg.UPRIGHT_HIP_DEG) & gp["ankle_x"].notna()].copy()
nose = bg.kp(stand, bg.NOSE)
face = bg.mid(bg.mid(bg.kp(stand, bg.L_EYE), bg.kp(stand, bg.R_EYE)), bg.mid(bg.kp(stand, bg.L_EAR), bg.kp(stand, bg.R_EAR)))
use_nose = stand.assign(n=~np.isnan(nose[:, 0])).groupby("track_id")["n"].transform("mean").to_numpy() >= 0.5  # one choice per track
head = np.where(use_nose[:, None], nose, face)
stand["head_h"] = cam.point_height(head, stand[["ankle_x", "ankle_y"]].values)
stand["head_point"] = np.where(use_nose, "nose", "eyes/ears")
# cross-check with the annotated position as the ground point (isolates camera geometry from placement)
stand = stand.join(pairs[["gt_x", "gt_y"]], how="left")
stand["head_h_gt"] = cam.point_height(head, stand[["gt_x", "gt_y"]].values)

per_track = stand.dropna(subset=["head_h"]).groupby("track_id")["head_h"].agg(["median", "size"])
per_track = per_track[per_track["size"] >= bg.MIN_REF_FRAMES]["median"]
lo, hi = HEAD_RANGE
outside = lambda s: ((s < lo) | (s > hi)).mean()
print(f"\n2. Standing head height (hip ≥ {bg.UPRIGHT_HIP_DEG}°, ankles visible; head = nose or eyes/ears, one per track)")
print(f"  per track ({len(per_track)} tracks, ≥ {bg.MIN_REF_FRAMES} frames): median {per_track.median():.2f} m, "
      f"{outside(per_track):.0%} outside {lo}–{hi} m")
print(f"  per frame ({stand['head_h'].notna().sum()}): median {stand['head_h'].median():.2f} m, {outside(stand['head_h'].dropna()):.0%} outside")
gt_h = stand["head_h_gt"].dropna()
print(f"  cross-check, annotated position as ground point ({len(gt_h)} frames): median {gt_h.median():.2f} m, {outside(gt_h):.0%} outside")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
hb = np.arange(0.8, 2.61, 0.05)
panels = [
    (stand["head_h"].dropna(), COLORS["ankle"], "Per frame  ·  ankle ground point"),
    (per_track, COLORS["box"], f"Per track median  ·  ≥ {bg.MIN_REF_FRAMES} frames"),
    (gt_h, COLORS["proportion"], "Per frame  ·  annotated ground point (geometry only)"),
]
for ax, (vals, color, title) in zip(axes, panels):
    ax.axvspan(lo, hi, color=GRID, alpha=0.5, lw=0)
    ax.hist(vals.clip(hb[0], hb[-1]), bins=hb, color=color, rwidth=0.9)
    ax.axvline(vals.median(), color=INK, lw=1, ls="--")
    ax.set_title(f"{title}\nmedian {vals.median():.2f} m  ·  {outside(vals):.0%} outside {lo}–{hi} m (grey)", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("head point height (m)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
axes[0].set_ylabel("count", color=MUTED)
fig.suptitle(f"{cam_id} standing head height (hip ≥ {bg.UPRIGHT_HIP_DEG}°, ankles visible): camera geometry check  ·  "
             "nose / eyes sit ~0.1 m below the top of the head", x=0.04, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(out_dir / "head_height.png", dpi=150, facecolor="white")

# ================= 3. effect on tracks =================
# Same detections check_tracks.py uses (ByteTrack track_ids, inside the study area), each
# placed by a different method; a method that can't place a detection falls back to box.
ground = pd.read_csv(cfg["detections_dir"] / f"detections_{cam_id}_ground_all_master.csv", usecols=["frame", "det", "in_study_area"])
g3 = gp.merge(ground, on=["frame", "det"])
g3 = g3[(g3["track_id"] >= 0) & g3["in_study_area"]].sort_values(["track_id", "frame"])
choices = {
    "box": ("box",),
    "ankle → box": ("ankle", "box"),
    "ankle → proportion → box": ("ankle", "proportion", "box"),
    "cascade (with held)": ("cascade",),
}
# Where both ends of a step are matched to annotated people, the annotation says whether the
# step stays on one person (a jump there is a placement error) or crosses to another (an ID
# switch, which a jump should catch).
person = pairs["person_id"].reindex(g3.index)
prev_person = person.groupby(g3["track_id"]).shift()
known = person.notna() & prev_person.notna()
same_person, switch = known & (person == prev_person), known & (person != prev_person)
print(f"\n3. Jumps faster than {MAX_SPEED_MS:g} m/s at {fps:g} fps ({g3['track_id'].nunique()} ByteTrack tracks inside the study area)")
print(f"   steps with both ends matched: {int(same_person.sum())} on one person, {int(switch.sum())} are ID switches")
jump_rows = []
for label, order in choices.items():
    x, y = np.full(len(g3), np.nan), np.full(len(g3), np.nan)
    for meth in order:
        fill = np.isnan(x)
        x[fill], y[fill] = g3[f"{meth}_x"].to_numpy()[fill], g3[f"{meth}_y"].to_numpy()[fill]
    t = g3.assign(px=x, py=y)
    gr = t.groupby("track_id")
    speed = np.hypot(gr["px"].diff(), gr["py"].diff()) / (gr["frame"].diff() / fps)
    jumps = speed > MAX_SPEED_MS
    n_tracks = t.loc[jumps, "track_id"].nunique()
    false_j, caught = int((jumps & same_person).sum()), int((jumps & switch).sum())
    jump_rows.append({"positions": label, "jumps": int(jumps.sum()), "tracks_with_jumps": n_tracks, "steps": int(speed.notna().sum()),
                      "false_jumps_same_person": false_j, "id_switches_caught": caught, "id_switches_known": int(switch.sum())})
    print(f"  {label:<26} {int(jumps.sum()):>4} jumps in {n_tracks:>3} tracks  |  false jumps on one person {false_j:>3}, "
          f"ID switches caught {caught:>3} of {int(switch.sum())}")
print("  (check_tracks.py on the same ByteTrack tracks: 306 jumps in 137 tracks; the BoT-SORT run had 364 in 146)")
pd.DataFrame(jump_rows).to_csv(out_dir / "jumps_by_method.csv", index=False)

print(f"\nSaved placement_error.csv, placement_error_detections.csv, jumps_by_method.csv,")
print(f"placement_error_vs_distance.png and head_height.png to {out_dir}")
