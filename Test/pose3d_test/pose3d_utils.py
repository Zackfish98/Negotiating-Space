"""Helpers for the 3D pose lift test (pose3d_test.ipynb). Test only: nothing in the pipeline imports this.

Lifts our 2D COCO-17 keypoints (4.0's tracks) to 3D with MotionBERT-Lite (in-the-wild "global"
checkpoint, Apache-2.0, vendor/ and checkpoint/ here, both git-ignored), then rotates each skeleton
upright into the site's ground frame with the calibration bundle's camera (BundleCamera.R).

Pipeline per track:
  1. keypoints undistorted with BundleCamera._undistort (rescales to the fitted size and removes the
     GoPro lens distortion), confidences passed through unchanged
  2. COCO-17 -> H36M-17 (coco_to_h36m)
  3. split into contiguous segments: gaps up to MAX_GAP_S interpolated (x, y and confidence linearly),
     longer gaps split; segments shorter than MIN_SEG_FRAMES skipped
  4. normalized as MotionBERT's in-the-wild default (crop_scale over the segment: the segment's 2D box
     -> [-1, 1]), lifted in chunks of up to 243 frames, with test-time flip averaging (as its config)
  5. root-relative (pelvis at 0); MotionBERT's output is in the normalized units of the crop, so the
     skeleton has no absolute scale: lengths are reported as ratios or in units of body size
  6. rotated into the ground frame: the crop is a virtual camera looking along the ray through the
     person, so the pose is first turned from that ray to the optical axis (R_ray), then by R^T into the
     camera's ground frame, then z flipped if the bundle's world z points down (cam.up), so z is up
"""
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MB_DIR = HERE / "vendor" / "MotionBERT"
CKPT = HERE / "checkpoint" / "FT_MB_lite_MB_ft_h36m_global_lite_best_epoch.bin"
for p in (ROOT, ROOT / "Detection" / "features", ROOT / "Detection" / "calibration"):
    sys.path.insert(0, str(p))

# H36M-17 order: 0 pelvis, 1 r_hip, 2 r_knee, 3 r_ankle, 4 l_hip, 5 l_knee, 6 l_ankle, 7 spine, 8 thorax,
# 9 nose, 10 head, 11 l_shoulder, 12 l_elbow, 13 l_wrist, 14 r_shoulder, 15 r_elbow, 16 r_wrist
H36M = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax", "nose", "head",
        "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]
FLIP_L, FLIP_R = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]  # MotionBERT's flip_data
COCO_DIRECT = {1: 12, 2: 14, 3: 16, 4: 11, 5: 13, 6: 15, 9: 0, 11: 5, 12: 7, 13: 9, 14: 6, 15: 8, 16: 10}
KP_CONF_MIN = 0.5
MAX_GAP_S = 1.0
MIN_SEG_FRAMES = 10
CLIP_LEN = 243


# ------------------------------------------------------------------ 2D in
def track_keypoints(df, cam):
    """(T, 17, 3) COCO keypoints, undistorted (fitted-size pixels), confidence unchanged."""
    xy = np.stack([df[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(float) for k in range(17)], axis=1)
    c = np.stack([df[f"kp{k}_c"].to_numpy(float) for k in range(17)], axis=1)
    und = cam._undistort(xy.reshape(-1, 2)).reshape(xy.shape)
    return np.concatenate([und, c[..., None]], axis=2)


def coco_to_h36m(k):
    """COCO-17 (T, 17, 3) -> H36M-17 (T, 17, 3). Direct joints copied; pelvis = mid-hip, thorax =
    mid-shoulder, spine = mid(pelvis, thorax), head = the ear (else eye) midpoint pushed up from the
    thorax by half the thorax-to-ears distance (COCO has no head top). Confidence of a built joint =
    the lowest of the joints it is built from."""
    T = len(k)
    out = np.zeros((T, 17, 3))
    for h, c in COCO_DIRECT.items():
        out[:, h] = k[:, c]

    def mid(a, b):
        p = (k[:, a, :2] + k[:, b, :2]) / 2
        return np.concatenate([p, np.minimum(k[:, a, 2:], k[:, b, 2:])], axis=1)

    out[:, 0] = mid(11, 12)
    out[:, 8] = mid(5, 6)
    out[:, 7, :2] = (out[:, 0, :2] + out[:, 8, :2]) / 2
    out[:, 7, 2] = np.minimum(out[:, 0, 2], out[:, 8, 2])
    ears, eyes = mid(3, 4), mid(1, 2)
    use_ears = (ears[:, 2] >= eyes[:, 2])[:, None]
    face = np.where(use_ears, ears, eyes)
    out[:, 10, :2] = face[:, :2] + 0.5 * (face[:, :2] - out[:, 8, :2])
    out[:, 10, 2] = np.minimum(face[:, 2], out[:, 8, 2])
    return out


def segments(t, fps, max_gap_s=MAX_GAP_S, min_frames=MIN_SEG_FRAMES):
    """Index arrays of contiguous stretches (a gap over max_gap_s splits)."""
    br = np.r_[True, np.diff(t) > max_gap_s + 0.5 / fps]
    sid = np.cumsum(br)
    return [np.flatnonzero(sid == s) for s in np.unique(sid) if (sid == s).sum() >= min_frames]


def fill_gaps(t, kp, fps):
    """Resample a segment onto a regular grid at fps, interpolating x, y and confidence linearly over
    missing processed frames. Returns (grid times, (G, 17, 3), measured mask)."""
    grid = np.round(np.arange(t[0], t[-1] + 0.5 / fps, 1.0 / fps), 6)
    out = np.empty((len(grid), 17, 3))
    for j in range(17):
        for c in range(3):
            out[:, j, c] = np.interp(grid, t, kp[:, j, c])
    measured = np.isin(np.round(grid * fps).astype(int), np.round(t * fps).astype(int))
    return grid, out, measured


def crop_scale(x):
    """MotionBERT's crop_scale (scale_range [1, 1]): the 2D box of joints with conf > 0 -> [-1, 1]."""
    out = x.copy()
    v = x[x[..., 2] > 0][:, :2]
    if len(v) < 4:
        return np.zeros_like(x)
    lo, hi = v.min(0), v.max(0)
    s = max(hi - lo)
    xs, ys = (lo[0] + hi[0] - s) / 2, (lo[1] + hi[1] - s) / 2
    out[..., :2] = (x[..., :2] - [xs, ys]) / s
    out[..., :2] = (out[..., :2] - 0.5) * 2
    return np.clip(out, -1, 1)


# ------------------------------------------------------------------ model
def load_model(device="mps"):
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(MB_DIR))
    from lib.model.DSTformer import DSTformer
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4,
                  norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=CLIP_LEN, num_joints=17, att_fuse=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("module.", ""): v for k, v in ck["model_pos"].items()}, strict=True)
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    return m.to(device).eval(), device


def lift(model, device, x2d, flip=True):
    """(G, 17, 3) normalized 2D -> (G, 17, 3) 3D, root-relative, in chunks of CLIP_LEN."""
    import torch
    outs = []
    with torch.no_grad():
        for s in range(0, len(x2d), CLIP_LEN):
            x = torch.tensor(x2d[s:s + CLIP_LEN][None], dtype=torch.float32, device=device)
            y = model(x)
            if flip:
                xf = x.clone()
                xf[..., 0] *= -1
                xf[..., FLIP_L + FLIP_R, :] = xf[..., FLIP_R + FLIP_L, :]
                yf = model(xf)
                yf[..., 0] *= -1
                yf[..., FLIP_L + FLIP_R, :] = yf[..., FLIP_R + FLIP_L, :]
                y = (y + yf) / 2
            outs.append(y[0].cpu().numpy())
    p = np.concatenate(outs)
    return p - p[:, :1]  # root-relative


# ------------------------------------------------------------------ to the ground frame
def ray_rotation(cam, px):
    """Rotation turning the optical axis (0, 0, 1) onto the camera ray through pixel px (undistorted)."""
    d = cam.K_inv @ np.array([px[0], px[1], 1.0])
    d /= np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, d), float(z @ d)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def to_ground(cam, p3d, root_px):
    """Camera-oriented (G, 17, 3) -> ground frame with z up. root_px: (G, 2) pelvis pixels (the ray
    each frame's virtual crop camera looks along). Also returns the frame's handedness (+1 / -1)."""
    flip = np.diag([1.0, 1.0, float(cam.up)])
    T = flip @ cam.R.T
    out = np.empty_like(p3d)
    for i in range(len(p3d)):
        out[i] = (T @ ray_rotation(cam, root_px[i]) @ p3d[i].T).T
    return out, float(np.sign(np.linalg.det(T)))


# ------------------------------------------------------------------ measures
def angle(a, b, c):
    """Angle at b (deg) between b->a and b->c; works in 2D or 3D, per row."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def tilt_from_vertical(a, b):
    """Angle (deg) of the line a->b from world vertical (z up), 3D rows."""
    d = b - a
    return np.degrees(np.arccos(np.clip(np.abs(d[..., 2]) / np.linalg.norm(d, axis=-1), -1, 1)))


def hip_angle_3d(P):
    """Shoulder-hip-knee angle, mean of left and right (H36M joints), like the 2D hip_angle."""
    return (angle(P[:, 11], P[:, 4], P[:, 5]) + angle(P[:, 14], P[:, 1], P[:, 2])) / 2


def facing(P, handed):
    """Horizontal unit vector the torso faces: (left shoulder - right shoulder) x up, sign fixed by the
    frame's handedness."""
    lr = P[:, 11] - P[:, 14]
    f = np.cross(lr, np.array([0.0, 0.0, 1.0])) * handed
    f[:, 2] = 0
    return f / np.linalg.norm(f, axis=1, keepdims=True)


BONES = {"thigh": [(1, 2), (4, 5)], "shin": [(2, 3), (5, 6)], "upper_arm": [(14, 15), (11, 12)], "torso": [(0, 8)]}


def bone_lengths(P):
    """Per frame, mean of left/right where there are two: {bone: (G,)}."""
    return {b: np.mean([np.linalg.norm(P[:, i] - P[:, j], axis=-1) for i, j in pairs], axis=0) for b, pairs in BONES.items()}


# segment mass shares (Dempster via Winter): head+neck, trunk, upper arm, forearm+hand, thigh, leg+foot
MASS = [("head", (8, 10), 0.081), ("trunk", (0, 8), 0.497), ("l_uarm", (11, 12), 0.028), ("r_uarm", (14, 15), 0.028),
        ("l_farm", (12, 13), 0.022), ("r_farm", (15, 16), 0.022), ("l_thigh", (4, 5), 0.100), ("r_thigh", (1, 2), 0.100),
        ("l_leg", (5, 6), 0.061), ("r_leg", (2, 3), 0.061)]


def weight_point(P):
    """Segment-midpoint centre of mass (G, 3), segment-weighted (shares above, renormalized)."""
    w = np.array([m for *_, m in MASS])
    mids = np.stack([(P[:, a] + P[:, b]) / 2 for _, (a, b), _ in MASS], axis=1)
    return (mids * w[None, :, None]).sum(1) / w.sum()


def balance_offset_3d(P, foot_frac=0.15):
    """Rough, exploratory: horizontal distance from the weight point to the feet area (each ankle with a
    disk of half a foot length, foot length = foot_frac x body height), divided by body height.
    Positive = outside the feet. Body height = head z - lowest ankle z."""
    cm = weight_point(P)
    h = P[:, 10, 2] - np.minimum(P[:, 3, 2], P[:, 6, 2])
    r = foot_frac * h / 2
    d = np.minimum(np.linalg.norm((cm - P[:, 3])[:, :2], axis=1), np.linalg.norm((cm - P[:, 6])[:, :2], axis=1))
    return (d - r) / h
