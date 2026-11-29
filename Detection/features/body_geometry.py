"""Where a person is on the ground, and how high a body point is above it.

Every ground-based feature calls these; none computes positions on its own.

    cam = wildtrack_camera(cfg, tag="master")     # K, R, t from the dataset's calibration
    offset = ankle_offset_frac(detections)        # ankle → ground gap, learned per camera
    g = ground_points(track, cam, fps, offset, image_h)  # adds position_x/y, position_source, uncertainty_m

Positions come out in the camera's ground frame (WILDTRACK: its local frame in meters), or
in the site's CRS when the camera is given an alignment (wildtrack_camera with a tag).
Own sites: cam = bundle_camera(calib), from the calibration bundle (lens + fitted camera),
working directly on raw (distorted) detection pixels.
"""
import math
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import cv2

# ---------- settings ----------
KP_CONF_MIN = 0.5
UPRIGHT_HIP_DEG = 160  # proportion method and standing reference only above this hip angle
STOP_SPEED = 0.2  # m/s; "held" only when the track was slower than this ...
HOLD_WINDOW_S = 2.0  # ... over this much time
MIN_REF_FRAMES = 3  # frames needed to learn a track's body proportion
HIP_H_STANDING = 0.9  # m, hip height used by project_at_height
HIP_H_SEATED = 0.5
IMAGE_EDGE_PX = 2  # box bottom this close to the image's bottom edge = feet cut off; no box fallback
DIST_BANDS = [0, 10, 20]  # m from the camera's nadir: 0–10, 10–20, 20+
# median placement error (m) per source and distance band, from test_positioning_wildtrack.py
# (WILDTRACK C1, 4,639 matched detections; n per cell in the comments)
UNCERTAINTY_M = {
    "ankle": (0.15, 0.25, 0.25),  # n = 369, 2957, 1158
    "proportion": (0.18, 0.34, 0.53),  # n = 18, 47, 10
    "held": (0.16, 0.18, 0.28),  # n = 1, 8, 3
    "box": (1.08, 3.01, 5.16),  # n = 51, 9, 5
}
PROVISIONAL = {"held"}  # too few test cases (n = 12) to trust; kept until a longer test

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 13, 14, 15, 16


# ---------- camera ----------
class Camera:
    """Pinhole camera over a flat ground plane z = 0.
    K, R, t map world points (in `world_unit` meters, e.g. 0.01 for cm) to pixels."""

    def __init__(self, K, R, t, world_unit=1.0, align=None):
        """align: optional 3x3 affine taking the camera's ground frame (m) to the site's CRS;
        every ground point in and out is then in the CRS."""
        self.K, self.R, self.t, self.unit = K, R, np.asarray(t, float).ravel(), world_unit
        self.center = -R.T @ self.t * world_unit  # camera position, m
        self.height = abs(self.center[2])  # above the ground
        self.up = np.sign(self.center[2])  # +1 if the world's z points up, -1 if down
        self.nadir = self.center[:2]  # ground point directly below the camera
        H_g2i = K @ np.column_stack([R[:, 0], R[:, 1], self.t])  # ground (world units) → pixels
        self.H = np.diag([world_unit, world_unit, 1.0]) @ np.linalg.inv(H_g2i)  # pixels → ground (m)
        self.K_inv = np.linalg.inv(K)
        self.A = np.eye(3) if align is None else np.asarray(align, float) / align[2, 2]
        self.A_inv = np.linalg.inv(self.A)
        self.H = self.A @ self.H
        self.nadir = self._apply(self.A, self.nadir)[0]
        self.handed = self.up * np.sign(np.linalg.det(self.A[:2, :2]))  # +1: x→y turns counterclockwise seen from above

    @staticmethod
    def _apply(M, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return xy @ M[:2, :2].T + M[:2, 2]

    def dist_from_nadir(self, xy):
        return np.hypot(*(np.asarray(xy, float).reshape(-1, 2) - self.nadir).T)

    def to_ground(self, px):
        """Pixels (N, 2) → ground points (N, 2) in m, through the ground homography."""
        px = np.asarray(px, float).reshape(-1, 2)
        out = np.full(px.shape, np.nan)
        ok = ~np.isnan(px).any(1)
        if ok.any():
            out[ok] = cv2.perspectiveTransform(px[ok].reshape(-1, 1, 2), self.H).reshape(-1, 2)
        return out

    def project_at_height(self, px, h):
        """Pixels of a point h m above the ground → the ground point directly below it.
        ground = nadir + (p0 - nadir) * (H - h) / H, p0 = the pixel through the ground homography."""
        p0 = self.to_ground(px)
        return self.nadir + (p0 - self.nadir) * (self.height - h) / self.height

    def point_height(self, px, ground_xy):
        """Height (m) where the camera ray through each pixel passes the vertical line above ground_xy."""
        px = np.asarray(px, float).reshape(-1, 2)
        g = self._apply(self.A_inv, ground_xy)  # back to the camera's ground frame
        rays = (self.R.T @ self.K_inv @ np.column_stack([px, np.ones(len(px))]).T).T  # world directions
        c = self.center
        dxy = rays[:, :2]
        s = ((g - c[:2]) * dxy).sum(1) / (dxy * dxy).sum(1)  # ray parameter closest to the line (in xy)
        z = c[2] + s * rays[:, 2]
        return z * self.up


def read_wildtrack_calibration(cfg):
    """K, R, t (t in cm) for this camera from WILDTRACK's calibration files."""
    root, name = cfg["dataset_root"], cfg["calib_name"]

    def read(path, tag):
        node = ET.parse(path).getroot().find(tag)
        data = node.find("data") if node.find("data") is not None else node
        return np.array([float(v) for v in data.text.split()])

    K = read(root / "calibrations/intrinsic_zero" / f"intr_{name}.xml", "camera_matrix").reshape(3, 3)
    rvec = read(root / "calibrations/extrinsic" / f"extr_{name}.xml", "rvec")
    tvec = read(root / "calibrations/extrinsic" / f"extr_{name}.xml", "tvec")
    R, _ = cv2.Rodrigues(rvec)
    return K, R, tvec


def wildtrack_camera(cfg, tag=None):
    """WILDTRACK camera. With a tag, ground points are in the site CRS: the alignment is
    S = H_{cam}_{tag} @ inv(H_calib), since our homography = S @ WILDTRACK's ground homography."""
    K, R, t = read_wildtrack_calibration(cfg)
    if tag is None:
        return Camera(K, R, t, world_unit=0.01)
    H_calib = Camera(K, R, t, world_unit=0.01).H
    S = np.load(cfg["calib_dir"] / f"H_{cfg['camera']}_{tag}.npy") @ np.linalg.inv(H_calib)
    return Camera(K, R, t, world_unit=0.01, align=S)


class BundleCamera(Camera):
    """Own-site camera from a calibration bundle (calibration_master.json, step 3.0).

    Detections are in raw pixels as recorded (lens-distorted, any resolution). Each call first
    rescales them to the bundle's fitted_image_size and undistorts them with the bundle's lens,
    then uses the pinhole model: K = the undistorted camera matrix x the fitted focal correction,
    R, t recovered from the bundle's homography. Ground mapping uses the bundle's H exactly, so
    ground points match 4.0 / apply_homography; point heights use K, R, t."""

    def __init__(self, calib, frame_size=None):
        lens = calib.get("lens") or {}
        if lens.get("new_K") is None:
            raise ValueError("the calibration bundle has no lens (new_K): rebuild it with 3.0_build_homography.py")
        K = np.array(lens["new_K"], float).copy()
        f = float(lens.get("focal_scale_fitted") or 1.0)
        K[0, 0] *= f
        K[1, 1] *= f
        H = np.asarray(calib["H"], float)
        M = np.linalg.inv(K) @ np.linalg.inv(H)  # = s [r1 r2 t]
        lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        if (lam * M[:, 2])[2] < 0:  # ground origin must be in front of the camera
            lam = -lam
        r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
        U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
        R = U @ Vt  # nearest rotation
        super().__init__(K, R, t, world_unit=1.0)
        if self.center[2] < 0:
            warnings.warn("BundleCamera: camera came out below the ground; check the bundle's handedness")
        self.H = H / H[2, 2]  # keep the bundle's exact ground mapping
        self.calib = calib
        self.fitted_size = tuple(calib["fitted_image_size"])
        self.frame_size = tuple(frame_size) if frame_size else self.fitted_size

    def _undistort(self, px):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
        from homography_utils import undistort_points

        px = np.asarray(px, float).reshape(-1, 2)
        out = np.full(px.shape, np.nan)
        ok = np.isfinite(px).all(axis=1)
        if ok.any():
            q = px[ok] * [self.fitted_size[0] / self.frame_size[0], self.fitted_size[1] / self.frame_size[1]]
            lens = self.calib["lens"]
            out[ok] = undistort_points(q, lens) if lens.get("D") is not None else q
        return out

    def to_ground(self, px):
        return super().to_ground(self._undistort(px))

    def point_height(self, px, ground_xy):
        return super().point_height(self._undistort(px), ground_xy)


def bundle_camera(calib, frame_size=None):
    """Camera for an own site from its calibration bundle (see BundleCamera)."""
    return BundleCamera(calib, frame_size)


def image_height(cfg):
    """Pixel height of this camera's frames (read from the first frame file)."""
    first = next(iter(sorted(cfg["frames_dir"].glob("*.*"))), None)
    if first is None:
        raise SystemExit(f"No frames in {cfg['frames_dir']}. Is the working drive mounted?")
    return cv2.imread(str(first)).shape[0]


# ---------- keypoint helpers ----------
def kp(df, k):
    """(x, y) pixels for keypoint k, NaN where confidence < KP_CONF_MIN."""
    xy = df[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(dtype=float, copy=True)
    xy[df[f"kp{k}_c"].to_numpy(dtype=float) < KP_CONF_MIN] = np.nan
    return xy


def mid(a, b):
    """Midpoint of two keypoints; the one that's confident if only one is; NaN if neither."""
    with warnings.catch_warnings():  # neither confident → NaN, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([a, b]), axis=0)


def angle(a, b, c):
    u, v = a - b, c - b
    with np.errstate(invalid="ignore"):
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def hip_angle(df):
    a = np.column_stack([
        angle(kp(df, L_SHOULDER), kp(df, L_HIP), kp(df, L_KNEE)),
        angle(kp(df, R_SHOULDER), kp(df, R_HIP), kp(df, R_KNEE)),
    ])
    return mid(a[:, 0:1], a[:, 1:2]).ravel()


def head_pixels(track):
    """Head point per frame: the nose, or the eyes/ears midpoint, chosen once per track (nose
    if it's confident in at least half the frames) so heights don't mix the two."""
    nose = kp(track, NOSE)
    face = mid(mid(kp(track, L_EYE), kp(track, R_EYE)), mid(kp(track, L_EAR), kp(track, R_EAR)))
    return nose if (~np.isnan(nose[:, 0])).mean() >= 0.5 else face


def occluded_bottom(frame_boxes):
    """True where a box's bottom edge overlaps another box that's lower in the image (closer
    to the camera). frame_boxes: (N, 4) x1, y1, x2, y2 for one frame."""
    b = np.asarray(frame_boxes, float)
    x1, y1, x2, y2 = b[:, 0:1], b[:, 1:2], b[:, 2:3], b[:, 3:4]
    lower = y2.T > y2  # other box's bottom is lower
    covers = (y1.T < y2) & (y2.T > y2)  # other box spans this bottom edge's height
    x_overlap = (np.minimum(x2, x2.T) - np.maximum(x1, x1.T)) > 0
    hit = lower & covers & x_overlap
    np.fill_diagonal(hit, False)
    return hit.any(1)


def ankle_offset_frac(dets):
    """Median gap from ankle to box bottom, as a fraction of box height, on unoccluded
    detections with a confident ankle. dets needs frame, x1..y2 and keypoints."""
    occ = np.zeros(len(dets), bool)
    for _, idx in dets.groupby("frame").indices.items():
        occ[idx] = occluded_bottom(dets.iloc[idx][["x1", "y1", "x2", "y2"]].values)
    ankle_y = mid(kp(dets, L_ANKLE), kp(dets, R_ANKLE))[:, 1]
    h = (dets["y2"] - dets["y1"]).to_numpy()
    gap = (dets["y2"].to_numpy() - ankle_y) / h
    ok = ~occ & ~np.isnan(gap)
    return float(np.median(gap[ok])), int(ok.sum())


# ---------- ground point cascade ----------
def method_pixels(df, offset_frac, ratio=None):
    """Ground-contact pixel per method (NaN where a method can't apply):
    box = box bottom-center; ankle = ankle midpoint + offset; proportion = hips extended
    along the shoulder→hip line by the track's hip-to-ankle / shoulder-to-hip ratio, + offset,
    only when upright (hip angle ≥ UPRIGHT_HIP_DEG)."""
    h = (df["y2"] - df["y1"]).to_numpy()
    box = np.column_stack([(df["x1"] + df["x2"]) / 2, df["y2"]]).astype(float)
    ankle = mid(kp(df, L_ANKLE), kp(df, R_ANKLE))
    ankle[:, 1] += offset_frac * h
    sh, hp = mid(kp(df, L_SHOULDER), kp(df, R_SHOULDER)), mid(kp(df, L_HIP), kp(df, R_HIP))
    prop = np.full_like(box, np.nan)
    if ratio is not None and not math.isnan(ratio):
        prop = hp + ratio * (hp - sh)
        prop[:, 1] += offset_frac * h
        prop[~(hip_angle(df) >= UPRIGHT_HIP_DEG)] = np.nan
    return {"box": box, "ankle": ankle, "proportion": prop}


def body_ratio(df):
    """A track's hip-to-ankle ÷ shoulder-to-hip length (pixels), median over frames with
    visible ankles and hip angle ≥ UPRIGHT_HIP_DEG. NaN with fewer than MIN_REF_FRAMES."""
    sh, hp = mid(kp(df, L_SHOULDER), kp(df, R_SHOULDER)), mid(kp(df, L_HIP), kp(df, R_HIP))
    an = mid(kp(df, L_ANKLE), kp(df, R_ANKLE))
    r = np.linalg.norm(an - hp, axis=1) / np.linalg.norm(hp - sh, axis=1)
    ok = ~np.isnan(r) & (hip_angle(df) >= UPRIGHT_HIP_DEG)
    return float(np.median(r[ok])) if ok.sum() >= MIN_REF_FRAMES else math.nan


def uncertainty(source, dist):
    """Typical placement error (m) for a source at this distance from the camera's nadir."""
    if source not in UNCERTAINTY_M or np.isnan(dist):
        return math.nan
    return UNCERTAINTY_M[source][int(np.searchsorted(DIST_BANDS, dist, side="right")) - 1]


def ground_point(det_px, history, t_now, cut_off=False):
    """One detection through the cascade. det_px: {method: (x, y) ground point or NaN},
    already through the homography. history: list of (t, x, y, source) for this track's
    earlier frames. cut_off: the box touches the image's bottom edge. Returns (x, y, source).
      1 ankle  2 proportion  3 held (last measured point, if the track moved slower than
      STOP_SPEED over the last HOLD_WINDOW_S)  4 box, except when cut off  5 NaN, source "none"."""
    for source in ("ankle", "proportion"):
        p = det_px[source]
        if not np.isnan(p).any():
            return p[0], p[1], source
    recent = [h for h in history if h[3] in ("ankle", "proportion", "held") and t_now - h[0] <= HOLD_WINDOW_S]
    if len(recent) >= 2:
        (t0, x0, y0, _), (t1, x1, y1, _) = recent[0], recent[-1]
        if t1 > t0 and math.hypot(x1 - x0, y1 - y0) / (t1 - t0) < STOP_SPEED:
            return x1, y1, "held"
    if cut_off:
        return math.nan, math.nan, "none"
    p = det_px["box"]
    return p[0], p[1], "box"


def ground_points(track, cam, fps, offset_frac, image_h):
    """Run the cascade over one track (rows sorted by frame). Returns the track with
    position_x, position_y, position_source, uncertainty_m (+ uncertainty_provisional), cut_off and per-method ground points (m)."""
    f = track.sort_values("frame").copy()
    px = method_pixels(f, offset_frac, body_ratio(f))
    g = {m: cam.to_ground(p) for m, p in px.items()}
    for m, p in g.items():
        f[f"{m}_x"], f[f"{m}_y"] = p[:, 0], p[:, 1]
    f["cut_off"] = f["y2"].to_numpy() >= image_h - IMAGE_EDGE_PX
    cut = f["cut_off"].to_numpy()
    out, history = [], []
    for i, t in enumerate(f["frame"].to_numpy() / fps):
        x, y, src = ground_point({m: p[i] for m, p in g.items()}, history, t, cut[i])
        history.append((t, x, y, src))
        out.append((x, y, src))
    f["position_x"], f["position_y"], f["position_source"] = zip(*out) if out else ([], [], [])
    dist = cam.dist_from_nadir(f[["position_x", "position_y"]].to_numpy(dtype=float))
    f["uncertainty_m"] = [uncertainty(s, d) for s, d in zip(f["position_source"], dist)]
    f["uncertainty_provisional"] = f["position_source"].isin(PROVISIONAL)
    return f
