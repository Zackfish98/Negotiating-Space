"""Writes pose3d_test.ipynb from the cells below, and (with --run) runs the same cells in order in
one Python process, so Outputs/ and the report can be produced without a Jupyter kernel.
Edit the cells here, then: python build_notebook.py        (notebook only)
                           python build_notebook.py --run  (notebook + run)"""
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
# 3D pose lift test (step 1 of 3)

**Question:** does lifting our 2D COCO-17 keypoints to 3D (MotionBERT-Lite, in-the-wild checkpoint) give
posture measures we can trust more than 2D, on our own footage at our frame rate? Step 2 would be a pipeline
step (`4.2_lift_pose3d.py`), step 3 the 5.0 features refined to "3D when available". **This is only the test.**

| Check | Asks |
|---|---|
| A. Upright | Do upright (Standing) people come out vertical in the ground frame? |
| B. Hip angle 2D vs 3D | Where does 2D get the hip angle wrong, by facing (toward / away / side)? |
| C. Frame rate | How much does the lift change at 4.8 and 2.4 fps vs 9.6 fps? |
| D. Bone lengths | Are 3D body proportions steadier than 2D (an identity cue for the tracker)? |
| E. Leaning preview | Tilt and a rough balance offset, 3D vs 2D, for a handful of people |
| F. Visual | Skeletons from the camera direction and from the side |

Model: MotionBERT (Walter0807/MotionBERT, Apache-2.0), `FT_MB_lite_MB_ft_h36m_global_lite` (64.1 MB), in
`vendor/` and `checkpoint/` here (git-ignored). Run the cells top to bottom. Outputs go to `Outputs/` (git-ignored).
""")

md("## 0. Setup")
code("""
%matplotlib inline
import sys, json, math, time, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

def find_repo_root(start=Path.cwd()):
    for p in [start, *start.parents]:
        if (p / "project_config.py").exists():
            return p
    raise SystemExit("Open this notebook from inside the Negotiating-Space repo")

ROOT = find_repo_root()
TEST = ROOT / "Test" / "pose3d_test"
for p in (TEST, ROOT, ROOT / "Detection" / "features", ROOT / "Detection" / "calibration", ROOT / "Naming_Behaviors"):
    sys.path.insert(0, str(p))
import pose3d_utils as pu
import body_geometry as bg
from project_config import load_config, load_calibration
""")

md("### Settings\n\nEverything you might change lives here.")
code("""
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
CLIP_ID = "nycmancolumbuspark_20261202_cam01c_01aa"
DATE = "2026-12-02"  # the clip's date (7.1's per-day episode files)
FPS_STEPS = [1, 2, 4]  # every n-th processed frame: 9.6, 4.8, 2.4 fps (part C)
DEVICE = "mps"  # Apple GPU; falls back to CPU
FLIP = True  # test-time flip averaging, as MotionBERT's config
MAX_GAP_S = 1.0  # gaps in a track up to this are interpolated; longer gaps split it
MIN_SEG_FRAMES = 10  # segments shorter than this are not lifted
UPRIGHT_HIP_DEG, STILL_SPEED = 160, 0.2  # fallback "upright and still" if no Standing episodes
FACING_TOWARD_DEG, FACING_AWAY_DEG = 45, 135  # torso facing vs the direction to the camera
DIST_BANDS = [0, 10, 20, 99]  # m from the camera's nadir
N_VISUAL = 8
OUT = TEST / "Outputs"
OUT.mkdir(exist_ok=True)
TODAY = datetime.date.today().isoformat()
""")

md("## 1. Data and lift")
code("""
cfg = load_config(SITE, CAMERA)
calib = load_calibration(CAMERA, SITE)
frame_size = tuple(json.load(open(cfg["calib_dir"] / "study_area_px.json"))["frame_size"])
cam = bg.bundle_camera(calib, frame_size)
det = pd.read_csv(cfg["detections_dir"] / f"{CLIP_ID}_tracks.csv")
det = det[det.track_id >= 0].sort_values(["track_id", "frame"]).reset_index(drop=True)
FPS = float(det.process_fps.iloc[0])
feat = pd.read_csv(cfg["features_dir"] / f"{CLIP_ID}_features_frames.csv",
                   usecols=["track_id", "clip_frame", "hip_angle", "speed", "position_x", "position_y", "in_stop", "moving"])
feat = feat.rename(columns={"clip_frame": "frame"})
print(f"{CLIP_ID}: {len(det)} tracked detections, {det.track_id.nunique()} tracks, processed at {FPS:.2f} fps")
print(f"camera {cam.height:.2f} m high, world z {'up' if cam.up > 0 else 'down (flipped to up)'}")
""")
code("""
model, dev = pu.load_model(DEVICE)

def lift_clip(step=1):
    \"\"\"Lift every track (every step-th processed frame). Returns world joints (N, 17, 3), the 2D H36M
    keypoints (N, 17, 3), rows (track_id, frame, t_s), runtime (s), handedness.\"\"\"
    fps = FPS / step
    keep = (np.round(det.t_s * FPS).astype(int) % step) == 0
    Pw, K2, meta, t_run, handed = [], [], [], 0.0, 1.0
    for tid, g in det[keep].groupby("track_id"):
        t = g.t_s.to_numpy()
        for idx in pu.segments(t, fps, MAX_GAP_S, MIN_SEG_FRAMES):
            s = g.iloc[idx]
            h = pu.coco_to_h36m(pu.track_keypoints(s, cam))
            grid, hk, measured = pu.fill_gaps(t[idx], h, fps)
            t0 = time.perf_counter()
            P = pu.lift(model, dev, pu.crop_scale(hk), FLIP)
            t_run += time.perf_counter() - t0
            W, handed = pu.to_ground(cam, P, hk[:, 0, :2])
            Pw.append(W[measured]); K2.append(hk[measured])
            meta.append(pd.DataFrame({"track_id": tid, "frame": s.frame.to_numpy(), "t_s": s.t_s.to_numpy()}))
    return np.concatenate(Pw), np.concatenate(K2), pd.concat(meta, ignore_index=True), t_run, handed

t0 = time.perf_counter()
P3, K2, M, model_s, HANDED = lift_clip(1)
total_s = time.perf_counter() - t0
M = M.merge(feat, on=["track_id", "frame"], how="left")
np.savez_compressed(OUT / f"lift_{CLIP_ID}_9.6fps.npz", P3=P3, K2=K2, track_id=M.track_id, frame=M.frame)
print(f"lifted {len(M)} frames of {M.track_id.nunique()} tracks on {dev}: model {model_s:.0f} s, total {total_s:.0f} s")
""")

md("""
### Episodes from 7.1 (per day) mapped back to this clip's tracks
""")
code("""
RD = cfg["site_dir"] / "rule_results"
TAG = f"{SITE}_{DATE.replace('-', '')}_{CAMERA}"
day = pd.read_csv(RD / "day" / f"{TAG}_day.csv")

def episode_rows(name):
    \"\"\"Rows of M inside passing episodes of a behavior (7.1, per day) that lie in this clip.\"\"\"
    f = RD / f"{TAG}_{name}_episodes.csv"
    if not f.exists():
        return None
    e = pd.read_csv(f)
    e = e[(e.status == "evaluated") & (e.confidence >= 0.5) & (e.clip_id == CLIP_ID)]
    sel = []
    for r in e.itertuples():
        t0, t1 = r.clip_t_s, r.clip_t_s + (r.window_end_s - r.window_start_s)
        tids = day[(day.person_id == r.person_id) & (day.clip_id == CLIP_ID)].track_id
        m = M.track_id.isin(tids) & (M.t_s >= t0) & (M.t_s < t1)
        sel.append(M[m].assign(episode=f"{r.person_id}:{r.episode_id}"))
    return pd.concat(sel) if sel else M.iloc[:0].assign(episode=None)

STAND, SIT = episode_rows("standing_v2"), episode_rows("sitting_v3")
if STAND is None or not len(STAND):
    STAND = M[(M.hip_angle >= UPRIGHT_HIP_DEG) & (M.speed < STILL_SPEED)].assign(episode=lambda d: d.track_id.astype(str))
print(f"Standing rows {len(STAND)} in {STAND.episode.nunique()} episodes; Sitting rows {0 if SIT is None else len(SIT)} in {0 if SIT is None else SIT.episode.nunique()} episodes")
""")

md("## A. Upright check\n\nUpright, still people: the 3D pelvis→thorax and ankles→pelvis lines against world vertical.")
code("""
iA = STAND.index.to_numpy()
PA = P3[iA]
torso = pu.tilt_from_vertical(PA[:, 0], PA[:, 8])
legs = pu.tilt_from_vertical((PA[:, 3] + PA[:, 6]) / 2, PA[:, 0])
up_ok = (PA[:, 8, 2] > PA[:, 0, 2]).mean()
dist = cam.dist_from_nadir(STAND[["position_x", "position_y"]].to_numpy(float))
A = pd.DataFrame({"track_id": STAND.track_id, "frame": STAND.frame, "torso_tilt_3d": torso, "leg_tilt_3d": legs, "dist_m": dist})
A["band"] = pd.cut(A.dist_m, DIST_BANDS, labels=["<10 m", "10-20 m", ">=20 m"])
A.to_csv(OUT / "A_upright.csv", index=False)
A_summary = A.groupby("band", observed=True)[["torso_tilt_3d", "leg_tilt_3d"]].median().round(1)
A_summary["n"] = A.groupby("band", observed=True).size()

# sign / handedness check: thorax above pelvis (z up), and walkers face the way they walk
fwd = pu.facing(P3, HANDED)
W_ = M[(M.speed > 0.8)].copy()
mv = []
for tid, g in M.groupby("track_id"):
    p = g[["position_x", "position_y"]].to_numpy(float)
    v = np.full_like(p, np.nan); v[5:-5] = p[10:] - p[:-10]
    mv.append(pd.DataFrame(v, index=g.index, columns=["vx", "vy"]))
mv = pd.concat(mv)
w = W_.index[(np.hypot(mv.loc[W_.index, "vx"], mv.loc[W_.index, "vy"]) > 1.0).to_numpy()]
cosw = (fwd[w, 0] * mv.loc[w, "vx"] + fwd[w, 1] * mv.loc[w, "vy"]) / np.hypot(mv.loc[w, "vx"], mv.loc[w, "vy"])
walk_agree = float((cosw > 0).mean())
print(f"thorax above pelvis in {up_ok:.1%} of upright frames; walkers facing their direction of travel in {walk_agree:.1%} of {len(w)} frames")
print(f"torso tilt from vertical: median {np.median(torso):.1f} deg (p25 {np.percentile(torso,25):.1f}, p75 {np.percentile(torso,75):.1f}, p90 {np.percentile(torso,90):.1f})")
print(f"leg tilt from vertical:   median {np.nanmedian(legs):.1f} deg (p25 {np.nanpercentile(legs,25):.1f}, p75 {np.nanpercentile(legs,75):.1f}, p90 {np.nanpercentile(legs,90):.1f})")
print(A_summary)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(torso, bins=np.arange(0, 46, 1), alpha=.7, label="torso (pelvis→thorax)"); ax[0].hist(legs, bins=np.arange(0, 46, 1), alpha=.5, label="legs (ankles→pelvis)")
ax[0].set_xlabel("tilt from world vertical (deg)"); ax[0].legend(); ax[0].set_title("A. Upright people, 3D")
A.boxplot(column="torso_tilt_3d", by="band", ax=ax[1], showfliers=False); ax[1].set_title("torso tilt by distance"); ax[1].set_ylabel("deg"); plt.suptitle("")
plt.tight_layout(); plt.savefig(OUT / "A_upright.png", dpi=130); plt.show()
""")

md("## B. Hip angle, 2D vs 3D, by facing")
code("""
hip3 = pu.hip_angle_3d(P3)
to_cam = np.column_stack([cam.nadir[0] - M.position_x, cam.nadir[1] - M.position_y])
to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
face_deg = np.degrees(np.arccos(np.clip((fwd[:, :2] * to_cam).sum(1), -1, 1)))
facing_cls = np.where(face_deg < FACING_TOWARD_DEG, "toward", np.where(face_deg > FACING_AWAY_DEG, "away", "side"))
rows = []
for name, E in (("standing", STAND), ("sitting", SIT)):
    if E is None or not len(E):
        continue
    for ep, g in E.groupby("episode"):
        i = g.index.to_numpy()
        if g.hip_angle.notna().sum() < 3:
            continue
        rows.append({"behavior": name, "episode": ep, "n": len(i), "hip_2d": np.nanmedian(g.hip_angle), "hip_3d": np.nanmedian(hip3[i]),
                     "facing": pd.Series(facing_cls[i]).mode().iloc[0], "dist_m": np.nanmedian(cam.dist_from_nadir(g[["position_x", "position_y"]].to_numpy(float)))})
B = pd.DataFrame(rows)
B["diff"] = B.hip_3d - B.hip_2d
B.to_csv(OUT / "B_hip_angle_2d_vs_3d.csv", index=False)
B_summary = B.groupby(["behavior", "facing"]).agg(episodes=("diff", "size"), hip_2d=("hip_2d", "median"), hip_3d=("hip_3d", "median"),
                                                 abs_diff=("diff", lambda d: d.abs().median())).round(1)
print(B_summary)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, name in enumerate(("standing", "sitting")):
    d = B[B.behavior == name]
    for f, c in (("toward", "C0"), ("away", "C1"), ("side", "C2")):
        dd = d[d.facing == f]; ax[k].scatter(dd.hip_2d, dd.hip_3d, s=14, c=c, label=f"{f} ({len(dd)})")
    ax[k].plot([40, 180], [40, 180], "k--", lw=.8); ax[k].set_xlabel("hip angle 2D (deg)"); ax[k].set_ylabel("hip angle 3D (deg)"); ax[k].set_title(f"B. {name} episodes"); ax[k].legend()
plt.tight_layout(); plt.savefig(OUT / "B_hip_angle_2d_vs_3d.png", dpi=130); plt.show()
""")

md("## C. Frame-rate sensitivity\n\nThe model was trained at 50 fps (Human3.6M, sample stride 1); we process at 9.6 fps.")
code("""
C_rows, runtimes = [], {1: model_s}
key1 = pd.Series(np.arange(len(M)), index=pd.MultiIndex.from_arrays([M.track_id, M.frame]))
torso_len = np.linalg.norm(P3[:, 8] - P3[:, 0], axis=1)
for step in FPS_STEPS[1:]:
    Ps, _, Ms, rt, _ = lift_clip(step)
    runtimes[step] = rt
    j = key1.reindex(pd.MultiIndex.from_arrays([Ms.track_id, Ms.frame])).to_numpy()
    ok = ~np.isnan(j); j = j[ok].astype(int); Ps = Ps[ok]
    err = np.linalg.norm(Ps - P3[j], axis=2).mean(1) / torso_len[j]  # mean joint distance, in torso lengths
    dh = np.abs(pu.hip_angle_3d(Ps) - hip3[j])
    C_rows.append({"fps": round(FPS / step, 1), "frames": len(j), "joint_err_torso_lengths_median": np.median(err),
                   "joint_err_p90": np.percentile(err, 90), "hip_angle_diff_median_deg": np.nanmedian(dh), "hip_angle_diff_p90_deg": np.nanpercentile(dh, 90),
                   "model_s": rt})
C = pd.DataFrame(C_rows).round(3)
C.to_csv(OUT / "C_frame_rate.csv", index=False)
print(C.to_string(index=False))
""")

md("## D. Bone-length stability (an identity cue?)\n\nCoefficient of variation per track of each bone as a share of the four bones' sum, 3D vs 2D.")
code("""
def shares(L):
    tot = sum(L.values())
    return {b: v / tot for b, v in L.items()}

conf_ok = (K2[:, [0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 14, 15], 2] >= pu.KP_CONF_MIN).all(1)
S3, S2 = shares(pu.bone_lengths(P3)), shares(pu.bone_lengths(np.concatenate([K2[:, :, :2], np.zeros((len(K2), 17, 1))], 2)))
D_rows = []
for tid, g in M[conf_ok].groupby("track_id"):
    if len(g) < 50:
        continue
    i = g.index.to_numpy()
    for b in pu.BONES:
        D_rows.append({"track_id": tid, "bone": b, "n": len(i), "cv_3d": np.std(S3[b][i]) / np.mean(S3[b][i]), "cv_2d": np.std(S2[b][i]) / np.mean(S2[b][i])})
D = pd.DataFrame(D_rows)
D.to_csv(OUT / "D_bone_cv.csv", index=False)
D_summary = D.groupby("bone")[["cv_3d", "cv_2d"]].median().round(3)
D_summary["tracks"] = D.groupby("bone").size()
print(D_summary)
D.boxplot(column=["cv_3d", "cv_2d"], by="bone", figsize=(11, 3.6), showfliers=False, layout=(1, 2)); plt.suptitle("D. bone share CV per track (lower = steadier)")
plt.tight_layout(); plt.savefig(OUT / "D_bone_cv.png", dpi=130); plt.show()
""")

md("## E. Leaning preview (exploratory, no thresholds)")
code("""
torso_all = pu.tilt_from_vertical(P3[:, 0], P3[:, 8])
legs_all = pu.tilt_from_vertical((P3[:, 3] + P3[:, 6]) / 2, P3[:, 0])
bal3 = pu.balance_offset_3d(P3)
img_up = np.array([0.0, -1.0])
def tilt_2d(a, b):
    d = b - a
    return np.degrees(np.arccos(np.clip((d @ img_up) / np.linalg.norm(d, axis=1), -1, 1)))
torso_2d = tilt_2d(K2[:, 0, :2], K2[:, 8, :2])
still = (M.speed < STILL_SPEED).to_numpy() & ((M.hip_angle >= 125) | M.hip_angle.isna()).to_numpy()
cand = pd.DataFrame({"track_id": M.track_id, "torso3": torso_all, "still": still})[still].groupby("track_id").torso3.agg(["median", "size"])
pick = cand[cand["size"] >= 20].sort_values("median", ascending=False).head(6).index
E = []
for tid in pick:
    i = M.index[(M.track_id == tid).to_numpy() & still]
    E.append({"track_id": tid, "frames": len(i), "torso_tilt_3d": np.median(torso_all[i]), "torso_tilt_2d": np.median(torso_2d[i]),
              "leg_tilt_3d": np.nanmedian(legs_all[i]), "balance_offset_3d": np.nanmedian(bal3[i]),
              "dist_m": np.nanmedian(cam.dist_from_nadir(M.loc[i, ["position_x", "position_y"]].to_numpy(float)))})
E = pd.DataFrame(E).round(3)
E.to_csv(OUT / "E_leaning_preview.csv", index=False)
print(E.to_string(index=False))
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(torso_2d[still], torso_all[still], s=2, alpha=.2, c="grey", label="all still frames")
for tid in pick:
    i = M.index[(M.track_id == tid).to_numpy() & still]; ax.scatter(torso_2d[i], torso_all[i], s=6, label=f"track {tid}")
ax.plot([0, 60], [0, 60], "k--", lw=.8); ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_xlabel("torso tilt 2D (deg from image vertical)"); ax.set_ylabel("torso tilt 3D (deg)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "E_leaning_preview.png", dpi=130); plt.show()
""")

md("## F. Visual check\n\nLeft of each pair: seen from the camera's direction (upright). Right: from the side (depth along the view vs height), where leans toward / away from the camera show up.")
code("""
BONE_PAIRS = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
def views(P, at):
    v = np.array([at[0] - cam.nadir[0], at[1] - cam.nadir[1]]); v /= np.linalg.norm(v)  # horizontal view direction
    across = np.array([-v[1], v[0]])
    return np.column_stack([P[:, :2] @ across, P[:, 2]]), np.column_stack([P[:, :2] @ v, P[:, 2]])
people = []
for E_, lab in ((STAND, "standing"), (SIT, "sitting")):
    if E_ is not None and len(E_):
        people += [(lab, t) for t in E_.track_id.value_counts().index[:3]]
people.append(("walking", M[M.speed > 1.0].track_id.value_counts().index[0]))
if len(pick):
    people.append(("lean candidate", pick[0]))
people = people[:N_VISUAL]
for lab, tid in people:
    i = M.index[M.track_id == tid].to_numpy()
    sel = i[np.linspace(0, len(i) - 1, 3).astype(int)]
    fig, axs = plt.subplots(1, 6, figsize=(15, 3.2))
    for k, r in enumerate(sel):
        at = M.loc[r, ["position_x", "position_y"]].to_numpy(float)
        if not np.isfinite(at).all():
            at = cam.nadir + np.array([5.0, 5.0])
        front, side = views(P3[r], at)
        for ax, V, ttl in ((axs[2 * k], front, "camera direction"), (axs[2 * k + 1], side, "side (→ away from camera)")):
            for a, b in BONE_PAIRS:
                ax.plot(V[[a, b], 0], V[[a, b], 1], "-", c="C3" if a in (11, 12, 13, 4, 5, 6) or b in (11, 12, 13, 4, 5, 6) else "C0")
            ax.set_aspect("equal"); ax.set_title(f"t={M.loc[r, 't_s']:.0f} s, {ttl}", fontsize=7); ax.tick_params(labelsize=6)
    fig.suptitle(f"F. track {tid} ({lab}); red = left side", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / f"F_track{tid}_{lab.replace(' ', '_')}.png", dpi=120); plt.show()
print(f"saved {len(people)} skeleton sheets to {OUT}")
""")

md("## Report")
code("""
def md_table(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    fmt = lambda v: f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)
    return "\\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])

rep = OUT / f"pose3d_test_report_{TODAY}.md"
L = [f"# 3D pose lift test: {CLIP_ID}  ({TODAY})", "",
     "## Model and settings",
     f"- MotionBERT-Lite in-the-wild checkpoint (`FT_MB_lite_MB_ft_h36m_global_lite`, 16.0 M parameters, Apache-2.0), on {dev}, flip averaging {FLIP}",
     f"- Input: 4.0's COCO-17 keypoints, undistorted with BundleCamera._undistort, converted to H36M-17 (pelvis = mid-hip, thorax = mid-shoulder, spine = their midpoint, head = ear/eye midpoint pushed up); confidences passed through; per-segment crop_scale (MotionBERT's in-the-wild default); gaps <= {MAX_GAP_S} s interpolated, segments >= {MIN_SEG_FRAMES} frames, chunks of 243 frames",
     "- Output: root-relative (pelvis at 0) in the crop's normalized units: no absolute scale; lengths below are ratios or in torso lengths. Rotated upright: ray rotation (virtual crop camera -> optical axis), then R^T into the camera's ground frame, z up",
     f"- Runtime on this Mac: {len(M)} frames of {M.track_id.nunique()} tracks in {total_s:.0f} s ({model_s:.0f} s in the model)", "",
     "## A. Upright check",
     f"- Sign checks: thorax above pelvis in {up_ok:.1%} of upright frames; walkers face their direction of travel in {walk_agree:.1%} of {len(w)} moving frames",
     f"- {len(STAND)} upright frames ({STAND.episode.nunique()} Standing episodes): torso tilt median {np.median(torso):.1f} deg (p75 {np.percentile(torso,75):.1f}, p90 {np.percentile(torso,90):.1f}); legs median {np.nanmedian(legs):.1f} deg (p75 {np.nanpercentile(legs,75):.1f}, p90 {np.nanpercentile(legs,90):.1f})",
     "", md_table(A_summary), "",
     "## B. Hip angle, 2D vs 3D (episode medians)", "", md_table(B_summary), "",
     "## C. Frame rate (vs the 9.6 fps lift; joint error in torso lengths)", "", md_table(C), "",
     "## D. Bone-share CV per track (lower = steadier)", "", md_table(D_summary), "",
     "## E. Leaning preview (exploratory)", "", md_table(E), "",
     f"## F. Visual\\n- {len(people)} skeleton sheets: " + ", ".join(f"track {t} ({l})" for l, t in people), "",
     "## Findings, go / no-go and features: written by hand below after reading the numbers", ""]
rep.write_text("\\n".join(L))
print(f"wrote {rep}")
""")


def notebook():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "AffectiveVision", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for kind, src in CELLS:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    (HERE / "pose3d_test.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote pose3d_test.ipynb")


if __name__ == "__main__":
    notebook()
    if "--run" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import os
        os.chdir(HERE)
        ns = {}
        for kind, src in CELLS:
            if kind == "code":
                exec(compile("\n".join(l for l in src.splitlines() if not l.startswith("%")), "<cell>", "exec"), ns)
