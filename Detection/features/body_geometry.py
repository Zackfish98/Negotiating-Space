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
HOLD_WINDOW_S = 2.0  # ... over this much time, at the start of the hold (not a cap: the hold's own points keep it going)
STILL_M = 0.6  # held / held_back only while the torso stays within this of the measured point it holds
#                (Sitting's stationary test); this, not a time limit, ends a hold
SHOULDER_H_SEATED = 1.0  # m, shoulder height assumed when projecting shoulder pixels for the stillness test
SHOULDER_WIDTH_M = 0.39  # body-scale distance: typical shoulder breadth (biacromial) ...
HEAD_WIDTH_M = 0.15  # ... and ear-to-ear head breadth (recorded only, not used by any rule)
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
    "held_back": (0.16, 0.18, 0.28),  # as held (same point, held backward)
    "box": (1.08, 3.01, 5.16),  # n = 51, 9, 5
}
PROVISIONAL = {"held", "held_back"}  # too few test cases (n = 12) to trust; kept until a longer test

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
    px, src = foot_point(df, offset_frac)  # the shared definition (4.0 uses it too)
    ankle = np.where((src == "ankle")[:, None], px, np.nan)
    box = np.column_stack([(df["x1"] + df["x2"]) / 2, df["y2"]]).astype(float)
    box[src == "untrusted"] = np.nan  # body cut off: never the box (ground_points also guards)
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


def legs_hidden(df):
    """True where the pose shows the body cut off: a confident shoulder or hip but no confident knee
    or ankle (legs behind a bench back, table, planter). The box then ends at the object, not the
    floor, so the box bottom must not be used as the ground point."""
    conf = lambda k: df[f"kp{k}_c"].to_numpy(dtype=float) >= KP_CONF_MIN  # noqa: E731
    upper = conf(L_SHOULDER) | conf(R_SHOULDER) | conf(L_HIP) | conf(R_HIP)
    legs = conf(L_KNEE) | conf(R_KNEE) | conf(L_ANKLE) | conf(R_ANKLE)
    return upper & ~legs


def foot_point(df, offset_frac):
    """The one foot-point definition (4.0 tracking and 5.0 features). Per detection:
    (pixels (N, 2), source): "ankle" = confident ankle midpoint + offset_frac x box height (the
    per-camera ankle-to-ground gap, ankle_offset_frac, learned from the clip's detections);
    "box" = box bottom-centre, only where the pose doesn't show the body cut off (legs_hidden);
    "untrusted" = cut off (a confident shoulder / hip but no confident knee / ankle): the box ends
    at the object hiding the legs, so there is no ground point (pixels NaN). Far people whose pose
    fails entirely keep the box."""
    h = (df["y2"] - df["y1"]).to_numpy(float)
    ankle = mid(kp(df, L_ANKLE), kp(df, R_ANKLE))
    ankle[:, 1] += offset_frac * h
    box = np.column_stack([(df["x1"] + df["x2"]) / 2, df["y2"]]).astype(float)
    has_ankle = np.isfinite(ankle).all(1)
    cut = legs_hidden(df)
    px = np.where(has_ankle[:, None], ankle, np.where(cut[:, None], np.nan, box))
    src = np.where(has_ankle, "ankle", np.where(cut, "untrusted", "box"))
    return px, src


def torso_ground(df, cam):
    """Hip and shoulder midpoints projected to the ground from fixed assumed heights (seated: hips
    HIP_H_SEATED, shoulders SHOULDER_H_SEATED), for the stillness test only. (hip_g, shoulder_g)."""
    hip = mid(kp(df, L_HIP), kp(df, R_HIP))
    sh = mid(kp(df, L_SHOULDER), kp(df, R_SHOULDER))
    return cam.project_at_height(hip, HIP_H_SEATED), cam.project_at_height(sh, SHOULDER_H_SEATED)


def torso_moved(hip_g, sh_g, i, j):
    """How far the torso moved between frames i and j (m): the hip midpoint if confident in both,
    else the shoulder midpoint; NaN if neither is shared."""
    for g in (hip_g, sh_g):
        if np.isfinite(g[i]).all() and np.isfinite(g[j]).all():
            return float(np.hypot(*(g[i] - g[j])))
    return math.nan


def body_scale(df, cam):
    """Recorded only (no rule uses it): distance to the camera (m) from the person's apparent size,
    and the shoulder height (m) that distance implies. Distance = focal x typical breadth / breadth in
    pixels (undistorted), from shoulder width (SHOULDER_WIDTH_M) and ear-to-ear width (HEAD_WIDTH_M);
    turning sideways only shrinks a width, so the smaller of the two estimates is kept.
    Returns (distance_m, shoulder_h_m, ground_x, ground_y): the shoulder point at that distance along
    its camera ray, and the ground point under it."""
    n = len(df)
    if not hasattr(cam, "_undistort"):
        return (np.full(n, np.nan),) * 4
    und = lambda a: cam._undistort(a)  # noqa: E731
    f_px = float(cam.K[0, 0])
    ests = []
    for (a, b), W in (((L_SHOULDER, R_SHOULDER), SHOULDER_WIDTH_M), ((L_EAR, R_EAR), HEAD_WIDTH_M)):
        w = np.linalg.norm(und(kp(df, a)) - und(kp(df, b)), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ests.append(np.where(w > 2, f_px * W / w, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmin(np.column_stack(ests), axis=1)
    sh = und(mid(kp(df, L_SHOULDER), kp(df, R_SHOULDER)))
    rays = (cam.R.T @ cam.K_inv @ np.column_stack([sh, np.ones(n)]).T).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    P = cam.center + d[:, None] * rays
    xy = cam._apply(cam.A, P[:, :2])
    return d, P[:, 2] * cam.up, xy[:, 0], xy[:, 1]


def ground_points(track, cam, fps, offset_frac, image_h):
    """Run the cascade over one track (rows sorted by frame). Returns the track with
    position_x, position_y, position_source, uncertainty_m (+ uncertainty_provisional), cut_off,
    legs_hidden, body_scale_distance_m / _shoulder_h / _x / _y (recorded only) and per-method ground points (m).

    Box guard: where legs_hidden, the box bottom is never used (as where the box is cut off by the
    image edge). Holds: "held" (forward) and "held_back" (the first ankle / proportion point after an
    unmeasured stretch, held backward over it) last only while the torso stays within STILL_M of
    where it was at the measured point it holds (torso_moved)."""
    f = track.sort_values("frame").copy()
    px = method_pixels(f, offset_frac, body_ratio(f))
    g = {m: cam.to_ground(p) for m, p in px.items()}
    for m, p in g.items():
        f[f"{m}_x"], f[f"{m}_y"] = p[:, 0], p[:, 1]
    f["cut_off"] = f["y2"].to_numpy() >= image_h - IMAGE_EDGE_PX
    f["legs_hidden"] = legs_hidden(f)
    no_box = f["cut_off"].to_numpy() | f["legs_hidden"].to_numpy()
    hip_g, sh_g = torso_ground(f, cam)
    out, history, anchor = [], [], None  # anchor: index of the last ankle / proportion frame
    for i, t in enumerate(f["frame"].to_numpy() / fps):
        x, y, src = ground_point({m: p[i] for m, p in g.items()}, history, t, no_box[i])
        if src in ("ankle", "proportion"):
            anchor = i
        elif src == "held" and not (anchor is not None and torso_moved(hip_g, sh_g, anchor, i) <= STILL_M):
            x, y = (math.nan, math.nan) if no_box[i] else g["box"][i]
            src = "none" if no_box[i] else "box"
        history.append((t, x, y, src))
        out.append([x, y, src])
    # held_back: walk back from each ankle / proportion frame over the unmeasured frames before it
    for i in range(len(out)):
        if out[i][2] not in ("ankle", "proportion") or i == 0 or out[i - 1][2] != "none":
            continue
        j = i - 1
        while j >= 0 and out[j][2] == "none" and torso_moved(hip_g, sh_g, i, j) <= STILL_M:
            out[j] = [out[i][0], out[i][1], "held_back"]
            j -= 1
    f["position_x"], f["position_y"], f["position_source"] = zip(*out) if out else ([], [], [])
    f["body_scale_distance_m"], f["body_scale_shoulder_h"], f["body_scale_x"], f["body_scale_y"] = body_scale(f, cam)
    dist = cam.dist_from_nadir(f[["position_x", "position_y"]].to_numpy(dtype=float))
    f["uncertainty_m"] = [uncertainty(s, d) for s, d in zip(f["position_source"], dist)]
    f["uncertainty_provisional"] = f["position_source"].isin(PROVISIONAL)
    return f


# ---------------------------------------------------------------------------------------------
# Estimated ground point for detections whose legs are hidden (4.0; ground_source "estimated").
# People hidden behind people: the camera (~2.5 m high, 24-30 deg down) sees their upper body over
# the person in front. Their distance comes from their apparent size (shoulder and ear-to-ear width),
# calibrated per clip on the detections whose ankles ARE seen (SizeDistanceFit), and their ground point
# lies on the line of sight through the visible upper body at that distance. The estimator is a class
# with fit() / distance() so a 3D-skeleton version can replace it (Test/pose3d_test check G).
# ---------------------------------------------------------------------------------------------
MIN_SHOULDER_PX = 10  # shoulder width under this (side-on or far): no shoulder estimate (as feature_registry)
SIDE_ON_RATIO = 0.55  # shoulder width / torso length (shoulder-to-hip midpoints) under this = side-on
#                       (front-on ~0.8: 0.39 m shoulders over ~0.5 m torso); else ears: shoulders / ears < 1.6
SIDE_ON_EAR_RATIO = 1.6
EST_MIN_FIT = 200  # trusted detections needed to fit a clip (fewer: no estimates for that clip)
EST_BEHIND_M = 0.3  # an estimate must lie at least this much farther from the camera than a trusted
#                     person whose box covers its lower body (they are in front) ...
EST_REJECT_SIGMA = 3.0  # ... clamped there, or dropped if that moves it more than this x its uncertainty
EST_ACROSS_M = 0.15  # uncertainty across the line of sight (the ray through the shoulders fixes it sideways)


def _rays(cam, px_und):
    """World directions (N, 3) of the rays through undistorted pixels."""
    px_und = np.asarray(px_und, float).reshape(-1, 2)
    return (cam.R.T @ cam.K_inv @ np.column_stack([px_und, np.ones(len(px_und))]).T).T


def range_above(cam, px_und, ground_xy):
    """Distance (m) from the camera to the point on each pixel's ray closest to the vertical line above
    ground_xy: how far away a body point seen at px is, for a person standing at ground_xy."""
    rays = _rays(cam, px_und)
    g = cam._apply(cam.A_inv, ground_xy)
    dxy = rays[:, :2]
    s = ((g - cam.center[:2]) * dxy).sum(1) / (dxy * dxy).sum(1)
    return s * np.linalg.norm(rays, axis=1)


def point_at_range(cam, px_und, r):
    """Ground point (N, 2) directly under the point at distance r (m) along each pixel's ray, and the
    horizontal unit direction of the ray (N, 2) and its cosine to the horizontal (N,)."""
    rays = _rays(cam, px_und)
    u = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    P = cam.center + np.asarray(r, float)[:, None] * u
    h = np.linalg.norm(u[:, :2], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d2 = u[:, :2] / h[:, None]
    return cam._apply(cam.A, P[:, :2]), d2, h


def upper_body(df, cam):
    """Per detection, undistorted: shoulder width, ear-to-ear width, torso length (px), the shoulder
    and ear midpoints, and facing: "front" / "side" / "unknown" (shoulder width against torso length,
    else against ear width)."""
    und = cam._undistort
    ls, rs = und(kp(df, L_SHOULDER)), und(kp(df, R_SHOULDER))
    le, re = und(kp(df, L_EAR)), und(kp(df, R_EAR))
    hip = und(mid(kp(df, L_HIP), kp(df, R_HIP)))
    sh_mid, ear_mid = (ls + rs) / 2, (le + re) / 2
    w_sh = np.linalg.norm(ls - rs, axis=1)
    w_ear = np.linalg.norm(le - re, axis=1)
    torso = np.linalg.norm(sh_mid - hip, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        by_torso, by_ear = w_sh / torso, w_sh / w_ear
    facing = np.where(np.isfinite(by_torso), np.where(by_torso < SIDE_ON_RATIO, "side", "front"),
                      np.where(np.isfinite(by_ear), np.where(by_ear < SIDE_ON_EAR_RATIO, "side", "front"), "unknown"))
    return {"w_sh": w_sh, "w_ear": w_ear, "sh_mid": sh_mid, "ear_mid": ear_mid, "facing": facing}


class SizeDistanceFit:
    """How big a person looks against how far away they are, fitted per clip on trusted detections:
    log(width_px) = a - b log(range_m), for shoulder width (front-on only) and ear-to-ear width.
    distance() inverts it; its log-residual spread (robust: 1.4826 x MAD) becomes the uncertainty,
    so the error grows in proportion to the distance."""

    CUES = ("shoulder", "head")

    def __init__(self):
        self.fit_ = {}

    @staticmethod
    def _robust_line(x, y):
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        for _ in range(3):  # least squares, then refit without points over 3 robust sigmas
            A = np.column_stack([np.ones(len(x)), x])
            coef = np.linalg.lstsq(A, y, rcond=None)[0]
            res = y - A @ coef
            s = 1.4826 * np.median(np.abs(res - np.median(res)))
            ok = np.abs(res) <= 3 * s
            if ok.all():
                break
            x, y = x[ok], y[ok]
        return coef, s, len(x)

    def _cue_px(self, ub):
        """{cue: (width px, midpoint px, usable)}."""
        return {"shoulder": (ub["w_sh"], ub["sh_mid"], (ub["w_sh"] >= MIN_SHOULDER_PX) & (ub["facing"] != "side")),
                "head": (ub["w_ear"], ub["ear_mid"], ub["w_ear"] >= 2)}

    def fit(self, df, cam, ground_xy):
        """df: trusted detections (ankle ground point ground_xy). Returns a report dict per cue."""
        ub = upper_body(df, cam)
        self.fit_ = {}
        for cue, (w, m, ok) in self._cue_px(ub).items():
            r = range_above(cam, m, ground_xy)
            sel = ok & np.isfinite(r) & (r > 0) & np.isfinite(w)
            if sel.sum() < EST_MIN_FIT:
                continue
            (a, nb), s, n = self._robust_line(np.log(r[sel]), np.log(w[sel]))
            self.fit_[cue] = {"a": a, "b": -nb, "sigma_log": s, "n": n, "n_offered": int(sel.sum())}
        return self.fit_

    def distance(self, df, cam, ub=None):
        """(range m, sigma of log range, the midpoint px the range is along) per detection; NaN where
        no cue is usable. Shoulder and head estimates are combined by inverse variance in log space."""
        ub = upper_body(df, cam) if ub is None else ub
        n = len(df)
        num, den = np.zeros(n), np.zeros(n)
        along = np.full((n, 2), np.nan)
        for cue, (w, m, ok) in self._cue_px(ub).items():
            f = self.fit_.get(cue)
            if f is None:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                lr = (f["a"] - np.log(w)) / f["b"]
            s_lr = f["sigma_log"] / f["b"]
            use = ok & np.isfinite(lr)
            num[use] += lr[use] / s_lr ** 2
            den[use] += 1 / s_lr ** 2
            fill = use & ~np.isfinite(along[:, 0])
            along[fill] = m[fill]  # the ray: shoulders when usable (first cue), else ears
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(den > 0, np.exp(num / den), np.nan)
            s = np.where(den > 0, 1 / np.sqrt(den), np.nan)
        return r, s, along


def estimate_ground(df, cam, estimator, ub=None):
    """Ground point (N, 2), its covariance R (N, 2, 2) and its along-the-line-of-sight sigma (N,) (m),
    from the estimator's distance. NaN where it can't estimate."""
    r, s_log, along = estimator.distance(df, cam, ub)
    xy, d2, cos_h = point_at_range(cam, along, r)
    sig_along = r * s_log * cos_h  # horizontal part of the range error
    n = len(df)
    R = np.full((n, 2, 2), np.nan)
    ok = np.isfinite(xy).all(1) & np.isfinite(sig_along)
    u = d2[ok]
    v = np.column_stack([-u[:, 1], u[:, 0]])
    R[ok] = (sig_along[ok, None, None] ** 2 * np.einsum("ni,nj->nij", u, u)
             + EST_ACROSS_M ** 2 * np.einsum("ni,nj->nij", v, v))
    xy[~ok] = np.nan
    return xy, R, np.where(ok, sig_along, np.nan)


def covers_lower_body(boxes):
    """(N, N) bool: box j covers the lower body of box i (j is lower in the image, so nearer the camera,
    reaches above i's bottom edge, and overlaps at least a third of i's width)."""
    b = np.asarray(boxes, float)
    x1, y1, x2, y2 = (b[:, k:k + 1] for k in range(4))
    w = x2 - x1
    xo = np.minimum(x2, x2.T) - np.maximum(x1, x1.T)
    c = (y2.T > y2) & (y1.T < y2) & (xo >= w / 3)
    np.fill_diagonal(c, False)
    return c


def behind_occluders(est_xy, est_sig, trusted_xy, boxes, frames, cam):
    """The person in front: an estimate must be farther from the camera than every trusted person whose
    box covers its lower body (+ EST_BEHIND_M). Clamped onto that distance along its line of sight, or
    dropped if that moves it more than EST_REJECT_SIGMA x its uncertainty. Returns (xy, n_clamped,
    n_dropped)."""
    xy = est_xy.copy()
    d_est = cam.dist_from_nadir(xy)
    d_tr = cam.dist_from_nadir(trusted_xy)
    n_c = n_d = 0
    for idx in pd.Series(np.arange(len(frames))).groupby(np.asarray(frames)).indices.values():
        has_est = np.isfinite(d_est[idx])
        if not has_est.any():
            continue
        cov = covers_lower_body(boxes[idx])
        for a in np.flatnonzero(has_est):
            front = cov[a] & np.isfinite(d_tr[idx])
            if not front.any():
                continue
            need = d_tr[idx][front].max() + EST_BEHIND_M
            i = idx[a]
            if d_est[i] >= need:
                continue
            if need - d_est[i] > EST_REJECT_SIGMA * est_sig[i]:
                xy[i] = np.nan
                n_d += 1
            else:
                xy[i] = cam.nadir + (xy[i] - cam.nadir) * (need / d_est[i])  # pushed back along the line of sight
                n_c += 1
    return xy, n_c, n_d


def validate_estimates(df, cam, ground_xy, frames, fps, block_s=30.0):
    """Item-3 check, no new labels: on trusted detections (ankles seen), hide the legs and estimate.
    Two folds by 30-s blocks of time (fit on one, test on the other). Returns a table of errors (m)
    with distance from the nadir and facing, and the two fits."""
    fold = (np.asarray(frames) / fps // block_s).astype(int) % 2
    ub = upper_body(df, cam)
    rows, fits = [], []
    for k in (0, 1):
        tr, te = fold != k, fold == k
        est = SizeDistanceFit()
        fits.append(est.fit(df[tr], cam, ground_xy[tr]))
        sub = {key: (v[te] if hasattr(v, "__len__") and len(v) == len(df) else v) for key, v in ub.items()}
        xy, _, sig = estimate_ground(df[te], cam, est, sub)
        err = np.hypot(*(xy - ground_xy[te]).T)
        rows.append(pd.DataFrame({"err_m": err, "sigma_m": sig, "dist_m": cam.dist_from_nadir(ground_xy[te]),
                                  "facing": sub["facing"]}))
    return pd.concat(rows, ignore_index=True), fits
