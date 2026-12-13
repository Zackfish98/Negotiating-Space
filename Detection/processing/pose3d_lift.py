"""3D pose lift: 4.0's 2D COCO-17 keypoints -> 3D skeletons upright in the site's ground frame
(imported by 4.2_lift_pose3d.py, never run). Settled in Test/pose3d_test/ (report 2026-12-12).

Model: MotionBERT-Lite, in-the-wild "global" checkpoint (Apache-2.0), kept in models/motionbert/
(git-ignored: the MotionBERT code at commit 705d3a9 and FT_MB_lite_MB_ft_h36m_global_lite_best_epoch.bin).

Per track:
  1. keypoints undistorted with the calibration bundle's camera (BundleCamera._undistort: rescales to
     the fitted size and removes the lens distortion); confidences passed through unchanged
  2. COCO-17 -> Human3.6M-17 (coco_to_h36m)
  3. split into segments: gaps up to max_gap_s interpolated (x, y and confidence linearly), longer gaps
     split; segments shorter than min_frames are not lifted
  4. normalized as MotionBERT's in-the-wild default (crop_scale: the segment's 2D box -> [-1, 1]),
     lifted in chunks of up to 243 frames, with test-time flip averaging
  5. root-relative (pelvis at 0), in the crop's normalized units: no absolute scale, so use angles and
     ratios, not lengths in meters
  6. rotated into the ground frame: from the virtual crop camera (looking along the ray through the
     pelvis) to the optical axis, then by R^T into the bundle's ground frame, then z flipped if the
     bundle's world z points down, so z is up. x, y are the site's ground axes; `handed` (+1 / -1) is
     the sign of that frame (a cross product with z needs it to point the right way, e.g. torso facing)

Checks it passed on cam01c 01aa: thorax above pelvis in 100% of upright frames, walkers face their
travel direction in 99%. Per-frame tilt scatter ~10 deg: features should use window or episode
medians, never single frames.
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # Negotiating-Space/
MODEL_DIR = ROOT / "models" / "motionbert"
MB_CODE = MODEL_DIR / "MotionBERT"
CHECKPOINT = MODEL_DIR / "FT_MB_lite_MB_ft_h36m_global_lite_best_epoch.bin"

# H36M-17 order
H36M = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax",
        "nose", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]
FLIP_L, FLIP_R = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]  # MotionBERT's flip_data
COCO_DIRECT = {1: 12, 2: 14, 3: 16, 4: 11, 5: 13, 6: 15, 9: 0, 11: 5, 12: 7, 13: 9, 14: 6, 15: 8, 16: 10}
CLIP_LEN = 243  # the model's longest input


def track_keypoints(df, cam):
    """(T, 17, 3) COCO keypoints of 4.0's kp<k>_x/_y/_c columns, undistorted (fitted-size pixels)."""
    xy = np.stack([df[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(float) for k in range(17)], axis=1)
    c = np.stack([df[f"kp{k}_c"].to_numpy(float) for k in range(17)], axis=1)
    und = cam._undistort(xy.reshape(-1, 2)).reshape(xy.shape)
    return np.concatenate([und, c[..., None]], axis=2)


def coco_to_h36m(k):
    """COCO-17 (T, 17, 3) -> H36M-17 (T, 17, 3). Direct joints copied; pelvis = mid-hip, thorax =
    mid-shoulder, spine = mid(pelvis, thorax), head = the ear (else eye) midpoint pushed up from the
    thorax by half the thorax-to-ears distance (COCO has no head top). A built joint's confidence is
    the lowest of the joints it is built from."""
    out = np.zeros((len(k), 17, 3))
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
    face = np.where((ears[:, 2] >= eyes[:, 2])[:, None], ears, eyes)
    out[:, 10, :2] = face[:, :2] + 0.5 * (face[:, :2] - out[:, 8, :2])
    out[:, 10, 2] = np.minimum(face[:, 2], out[:, 8, 2])
    return out


def segments(t, fps, max_gap_s, min_frames):
    """Index arrays of contiguous stretches of times t (a gap over max_gap_s splits)."""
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


def load_model(device="mps"):
    """MotionBERT-Lite with the global checkpoint. Returns (model, device actually used)."""
    if not CHECKPOINT.exists() or not (MB_CODE / "lib" / "model" / "DSTformer.py").exists():
        raise SystemExit(f"MotionBERT not found in {MODEL_DIR}: it needs the MotionBERT code "
                         f"(github.com/Walter0807/MotionBERT) as MotionBERT/ and {CHECKPOINT.name} "
                         "(huggingface.co/walterzhu/MotionBERT); see README step 4.2")
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(MB_CODE))
    from lib.model.DSTformer import DSTformer
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4,
                  norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=CLIP_LEN, num_joints=17, att_fuse=True)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("module.", ""): v for k, v in ck["model_pos"].items()}, strict=True)
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    return m.to(device).eval(), device


def lift(model, device, x2d, flip=True):
    """(G, 17, 3) normalized 2D -> (G, 17, 3) 3D, camera-oriented, root-relative, in chunks of CLIP_LEN."""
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
    return p - p[:, :1]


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


def handedness(cam):
    """+1 / -1: the sign of the ground frame the skeletons are written in (see to_ground)."""
    return float(np.sign(np.linalg.det(np.diag([1.0, 1.0, float(cam.up)]) @ cam.R.T)))


def to_ground(cam, p3d, root_px):
    """Camera-oriented (G, 17, 3) -> ground frame, z up. root_px: (G, 2) undistorted pelvis pixels."""
    T = np.diag([1.0, 1.0, float(cam.up)]) @ cam.R.T
    out = np.empty_like(p3d)
    for i in range(len(p3d)):
        out[i] = (T @ ray_rotation(cam, root_px[i]) @ p3d[i].T).T
    return out
