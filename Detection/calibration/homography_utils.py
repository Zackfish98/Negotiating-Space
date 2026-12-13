"""Shared Stage 02 calibration functions.

3.0_build_homography.py uses all of this. Downstream code (Stage 02 conversion, test notebooks)
only needs two calls:

    from project_config import load_calibration
    from homography_utils import apply_homography
    calib = load_calibration("cam01a", site="nycmancolumbuspark")
    ground_xy = apply_homography(points_px, calib, frame_size=(w, h))

apply_homography rescales pixels from the frame's resolution to the resolution H was
fitted at, undistorts them if the bundle has lens intrinsics, then applies H. Never apply H
to pixels any other way.

Coordinate conventions
- Field solve: camera foot at (0, 0), camera at height h; point heights z (0 = ground).
- Ground distances are laser readings between two points (3D distance, so a raised point
  such as a bench top is handled).
- Slant distances run from the point (+ laser_offset_m) up to the lens.
- Bundle frame ("local"): origin = first point of the first cluster, +x toward its second
  point, right-handed, z up, meters.
"""
from itertools import combinations, product

import cv2
import numpy as np
from scipy.optimize import least_squares

SIGMA_LASER_M = 0.01  # typical laser reading error (weights + the ±1 cm noise test)
SIGMA_PX = 2.0  # typical click error on the reference frame (pixels)
SPREAD_FLAG_M = 0.3  # flag anything whose 95% range under noise is wider than this
N_NOISE_RUNS = 200


# =============================== small helpers ===============================
def transform(xy, M):
    """Apply a 3x3 homography to (n, 2) points."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(xy, np.asarray(M, dtype=np.float64)).reshape(-1, 2)


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _range95(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.percentile(x, 97.5) - np.percentile(x, 2.5))


def _r95(disp):
    """95th percentile of a displacement (radius), in meters."""
    return float(np.percentile(np.asarray(disp, dtype=np.float64), 95))


# =================================== lens ===================================
def load_lens_profile(path):
    """Lens profile JSON from Data/Lens_Profiles/ (OpenCV fisheye K, D at a resolution)."""
    import json

    p = json.load(open(path))
    p["K"] = np.array(p["K"], dtype=np.float64)
    p["D"] = np.array(p["D"], dtype=np.float64).reshape(-1)
    return p


def lens_setup(profile, K=None, D=None):
    """Undistortion setup from a profile: K, D at calib size and the undistorted camera
    matrix new_K (OpenCV fisheye, 'undistort_balance' from the profile). Pixels on the
    undistorted reference frame and in H are in new_K's pixel space."""
    K = profile["K"] if K is None else np.asarray(K, dtype=np.float64)
    D = profile["D"] if D is None else np.asarray(D, dtype=np.float64).reshape(-1)
    size = tuple(int(v) for v in profile["resolution"])
    balance = float(profile.get("undistort_balance", 0.5))
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, size, np.eye(3), balance=balance
    )
    return {
        "name": profile.get("name"),
        "mode": profile.get("mode"),
        "model": profile.get("model", "opencv_fisheye"),
        "calib_size": list(size),
        "K": K,
        "D": D,
        "new_K": new_K,
        "balance": balance,
    }


def undistort_image(img, lens):
    size = (img.shape[1], img.shape[0])
    if list(size) != list(lens["calib_size"]):
        raise ValueError(f"Image is {size}, lens profile is for {lens['calib_size']}")
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(
        lens["K"], lens["D"], np.eye(3), lens["new_K"], size, cv2.CV_16SC2
    )
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR)


def undistort_points(points_px, lens):
    """Raw pixels (at the lens calib size) -> undistorted pixels (new_K space)."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.fisheye.undistortPoints(
        pts, np.asarray(lens["K"]), np.asarray(lens["D"]), R=np.eye(3), P=np.asarray(lens["new_K"])
    )
    return out.reshape(-1, 2)


def distort_points(points_und, lens):
    """Undistorted pixels (new_K space) -> raw pixels. Inverse of undistort_points."""
    p = np.asarray(points_und, dtype=np.float64).reshape(-1, 2)
    n = (np.linalg.inv(np.asarray(lens["new_K"])) @ np.column_stack([p, np.ones(len(p))]).T).T
    n = (n[:, :2] / n[:, 2:3]).reshape(-1, 1, 2)
    return cv2.fisheye.distortPoints(n, np.asarray(lens["K"]), np.asarray(lens["D"])).reshape(-1, 2)


# =========================== applying a calibration ===========================
def apply_homography(points_px, calib, frame_size):
    """Pixels on a frame of size frame_size=(w, h) -> ground meters in the bundle's crs.

    1. rescale from frame_size to calib['fitted_image_size']
    2. undistort, if the bundle carries lens distortion (lens.D)
    3. apply calib['H']
    Rows with NaN stay NaN."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    fw, fh = calib["fitted_image_size"]
    w, h = frame_size
    if abs(w / h - fw / fh) > 0.01:
        raise ValueError(
            f"Frame {w}x{h} has a different aspect ratio from the calibration's {fw}x{fh}; "
            "cropped footage needs its own calibration."
        )
    out = np.full_like(pts, np.nan)
    ok = np.isfinite(pts).all(axis=1)
    if not ok.any():
        return out
    p = pts[ok] * [fw / w, fh / h]
    lens = calib.get("lens") or {}
    if lens.get("D") is not None and lens.get("K") is not None:
        p = undistort_points(p, lens)
    out[ok] = transform(p, calib["H"])
    return out


# ============================ homography fitting ============================
def collinear_triples(pts, names=None, tol=0.02):
    """Triples whose triangle area is tiny relative to their longest side squared."""
    pts = np.asarray(pts, dtype=np.float64)
    names = names or [str(i) for i in range(len(pts))]
    bad = []
    for i, j, k in combinations(range(len(pts)), 3):
        a, b, c = pts[i], pts[j], pts[k]
        area = abs(np.cross(b - a, c - a)) / 2
        longest = max(np.sum((b - a) ** 2), np.sum((c - a) ** 2), np.sum((c - b) ** 2))
        if longest == 0 or area / longest < tol:
            bad.append((names[i], names[j], names[k]))
    return bad


def check_point_layout(pts, names=None, label="points"):
    """Needs >= 4 points and some 4 of them with no three in a line. Returns warnings."""
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    names = names or [str(i) for i in range(n)]
    if n < 4:
        raise ValueError(f"Need at least 4 {label} for a homography, have {n}")
    bad = collinear_triples(pts, names)
    if n == 4 and bad:
        raise ValueError(f"{label}: three of the four points are in a line: {bad}")
    if not any(
        not collinear_triples(pts[list(q)]) for q in combinations(range(n), 4)
    ):
        raise ValueError(f"{label}: no 4 points without three in a line: {bad}")
    return [f"{label}: nearly in a line: {'-'.join(t)}" for t in bad]


def fit_homography(ground_pts, pixel_pts, names=None):
    """Least-squares homography pixels -> ground (all points, cv2 method 0; the fit
    previously inside homography_calibration_manual.py). With more than 4 points, also
    leave-one-out: refit without each point and measure its error in meters."""
    g = np.asarray(ground_pts, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 2)
    names = names or [str(i) for i in range(len(g))]
    warnings = check_point_layout(p, names, "picked pixels") + check_point_layout(
        g, names, "ground points"
    )
    H, _ = cv2.findHomography(p, g, method=0)
    H = H / H[2, 2]
    resid = np.linalg.norm(transform(p, H) - g, axis=1)
    loo = {}
    if len(g) > 4:
        for i in range(len(g)):
            keep = [j for j in range(len(g)) if j != i]
            try:
                check_point_layout(p[keep])
                Hi, _ = cv2.findHomography(p[keep], g[keep], method=0)
                loo[names[i]] = float(np.linalg.norm(transform(p[i : i + 1], Hi)[0] - g[i]))
            except ValueError:
                loo[names[i]] = None
    return {
        "H": H,
        "residuals_m": dict(zip(names, resid.astype(float).tolist())),
        "loo_m": loo,
        "warnings": warnings,
    }


def implied_camera(H_p2g, K):
    """Camera pose implied by H (pixels -> ground) and a pinhole K: decompose
    K^-1 H^-1 = s [r1 r2 t]. Returns camera xyz in the ground frame (z > 0 means above
    ground in a right-handed frame; z < 0 means the ground frame is mirrored) and how
    consistent H is with K (|r1|/|r2| ~ 1 and r1 ⟂ r2 for a perfect fit)."""
    G = np.linalg.inv(np.asarray(H_p2g, dtype=np.float64))  # ground -> pixels
    M = np.linalg.inv(np.asarray(K, dtype=np.float64)) @ G
    m1, m2, m3 = M[:, 0], M[:, 1], M[:, 2]
    lam = 2.0 / (np.linalg.norm(m1) + np.linalg.norm(m2))
    if m3[2] * lam < 0:  # ground origin must be in front of the camera
        lam = -lam
    r1, r2, t = lam * m1, lam * m2, lam * m3
    ratio = float(np.linalg.norm(m1) / np.linalg.norm(m2))
    angle = float(np.degrees(np.arccos(np.clip(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1, 1))))
    r1n = r1 / np.linalg.norm(r1)
    r2n = r2 - (r2 @ r1n) * r1n
    r2n /= np.linalg.norm(r2n)
    R = np.column_stack([r1n, r2n, np.cross(r1n, r2n)])
    C = -R.T @ t
    return {"xyz": C.tolist(), "axis_ratio": ratio, "axis_angle_deg": angle}


# ======================== field geometry (laser only) ========================
def parse_measurements(meas):
    """field_measurements.json -> geometry problem. Clusters = groups of points linked by
    ground distances (the 'cluster' labels are only used for names; a mismatch is warned)."""
    pts = meas["points"]
    ids = list(pts)
    warnings = []
    z = {i: float(pts[i].get("height_m") or 0.0) for i in ids}
    for i in ids:
        if pts[i].get("height_assumed"):
            warnings.append(f"{i}: height {z[i]:.2f} m is assumed, not measured")
    offset = meas.get("laser_offset_m")
    if offset is None:
        warnings.append("laser_offset_m not recorded: slant distances assumed to start at ground level")
        offset = 0.0
    meas_list = []
    for a, b, d in meas.get("ground_distances", []):
        for q in (a, b):
            if q not in pts:
                raise ValueError(f"ground distance uses unknown point {q}")
        meas_list.append(("ground", a, b, float(d)))
    for a, d in meas.get("slant_to_camera", {}).items():
        if a not in pts:
            raise ValueError(f"slant distance uses unknown point {a}")
        meas_list.append(("slant", a, None, float(d)))

    # connected components of the ground-distance graph
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for t, a, b, _ in meas_list:
        if t == "ground":
            parent[find(a)] = find(b)
    comps = []
    for i in ids:
        r = find(i)
        for c in comps:
            if find(c[0]) == r:
                c.append(i)
                break
        else:
            comps.append([i])
    names = []
    for k, c in enumerate(comps):
        labels = {pts[i].get("cluster") for i in c}
        names.append(labels.pop() if len(labels) == 1 and None not in labels else f"C{k + 1}")
        if len({pts[i].get("cluster") for i in c}) > 1:
            warnings.append(f"points {c} are linked by ground distances but labelled as different clusters")
    comp_of = {i: k for k, c in enumerate(comps) for i in c}
    for k, c in enumerate(comps):
        n_slant = sum(1 for t, a, *_ in meas_list if t == "slant" and comp_of[a] == k)
        if n_slant < min(3, len(c)):
            warnings.append(f"cluster {names[k]} has only {n_slant} slant distances: weakly tied to the camera")
    return {
        "ids": ids,
        "z": z,
        "offset": float(offset),
        "meas_list": meas_list,
        "values": np.array([m[3] for m in meas_list]),
        "comps": comps,
        "comp_names": names,
        "comp_of": comp_of,
        "h_measured": meas.get("camera_height_measured_m"),
        "warnings": warnings,
    }


def _comp_positions(c, vec):
    """Canonical per-cluster positions: first point on +x at distance r, others free."""
    pos = {c[0]: np.array([vec[0], 0.0])}
    for j, i in enumerate(c[1:]):
        pos[i] = np.array(vec[1 + 2 * j : 3 + 2 * j])
    return pos


def _canonical_vec(c, pos):
    """camera-centred positions -> canonical vector (rotation gauge removed, mirror fixed)."""
    P = np.array([pos[i] for i in c])
    a = np.arctan2(P[0, 1], P[0, 0])
    P = P @ _rot(-a).T
    if len(c) > 1 and P[1, 1] < 0:
        P[:, 1] *= -1
    return np.concatenate([[P[0, 0]], P[1:].ravel()])


def _laser_pred(G, pos, h_of):
    z, off = G["z"], G["offset"]
    out = []
    for t, a, b, _ in G["meas_list"]:
        if t == "ground":
            out.append(np.sqrt(np.sum((pos[a] - pos[b]) ** 2) + (z[a] - z[b]) ** 2))
        else:
            out.append(np.sqrt(np.sum(pos[a] ** 2) + (h_of(G["comp_of"][a]) - z[a] - off) ** 2))
    return np.array(out)


def _meas_idx(G, k):
    return [n for n, (t, a, *_) in enumerate(G["meas_list"]) if G["comp_of"][a] == k]


def _free_comp(G, k, values, init=None):
    """One cluster on its own: its own camera height. Returns h, vec, residuals (its meas)."""
    c = G["comps"][k]
    idx = _meas_idx(G, k)
    sub = dict(G, meas_list=[G["meas_list"][n] for n in idx])
    vals = values[idx]

    def f(x):
        pos = _comp_positions(c, x[1:])
        return (_laser_pred(sub, pos, lambda _k: x[0]) - vals) / SIGMA_LASER_M

    starts = [init] if init is not None else _free_starts(G, k, values)
    lo = np.full(2 * len(c), -np.inf)
    lo[0] = 0.0
    best = None
    for x0 in starts:
        r = least_squares(f, x0, bounds=(lo, np.inf), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    h = float(best.x[0])
    vec = _canonical_vec(c, _comp_positions(c, best.x[1:]))
    return h, vec, best.fun * SIGMA_LASER_M


def _layout(G, k, values):
    """Horizontal layout of one cluster from its ground distances (any rotation)."""
    c = G["comps"][k]
    if len(c) == 1:
        return np.zeros((1, 2))
    z = G["z"]
    pairs = [
        (c.index(a), c.index(b), np.sqrt(max(values[n] ** 2 - (z[a] - z[b]) ** 2, 1e-6)))
        for n, (t, a, b, _) in enumerate(G["meas_list"])
        if t == "ground" and G["comp_of"][a] == k
    ]
    scale = np.mean([d for *_, d in pairs])
    rng = np.random.default_rng(0)
    best = None
    for _ in range(8):
        f = lambda v: [np.linalg.norm(v.reshape(-1, 2)[i] - v.reshape(-1, 2)[j]) - d for i, j, d in pairs]
        r = least_squares(f, rng.normal(0, scale, 2 * len(c)))
        if best is None or r.cost < best.cost:
            best = r
    return best.x.reshape(-1, 2)


def _free_starts(G, k, values):
    c = G["comps"][k]
    Q = _layout(G, k, values)
    slants = [values[n] for n, (t, a, *_) in enumerate(G["meas_list"]) if t == "slant" and G["comp_of"][a] == k]
    reach = np.mean(slants) if slants else 10.0
    starts = []
    for rad in (0.0, 0.5 * reach, reach):
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False) if rad else [0.0]:
            cam = Q.mean(axis=0) + rad * np.array([np.cos(ang), np.sin(ang)])
            vec = _canonical_vec(c, {i: Q[j] - cam for j, i in enumerate(c)})
            for h in (0.5, 2.0, 5.0):
                starts.append(np.concatenate([[h], vec]))
    return starts


def _shared(G, values, h_fixed=None, inits=None):
    """All clusters with one camera height (or a fixed one). Rotations between clusters
    are free (no measurement constrains them), so each cluster stays canonical."""
    comps = G["comps"]
    sizes = [2 * len(c) - 1 for c in comps]
    hm = G["h_measured"]

    def unpack(x):
        h = h_fixed if h_fixed is not None else x[0]
        o = 0 if h_fixed is not None else 1
        pos = {}
        for c, s in zip(comps, sizes):
            pos.update(_comp_positions(c, x[o : o + s]))
            o += s
        return h, pos

    def f(x):
        h, pos = unpack(x)
        r = (_laser_pred(G, pos, lambda _k: h) - values) / SIGMA_LASER_M
        if hm is not None and h_fixed is None:
            r = np.append(r, (h - hm) / SIGMA_LASER_M)
        return r

    best = None
    for x0 in inits:
        if h_fixed is not None:
            x0 = x0[1:]
        lo = np.full(len(x0), -np.inf)
        if h_fixed is None:
            lo[0] = 0.0
        r = least_squares(f, x0, bounds=(lo, np.inf), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    h, pos = unpack(best.x)
    vecs = [_canonical_vec(c, pos) for c in comps]
    x = np.concatenate([[h]] + vecs)
    res = (_laser_pred(G, unpack(x if h_fixed is None else x[1:])[1], lambda _k: h) - values)
    return float(h), vecs, res


def _pos_from_vecs(G, vecs):
    pos = {}
    for c, v in zip(G["comps"], vecs):
        pos.update(_comp_positions(c, v))
    return pos


def solve_site_geometry(meas, n_runs=N_NOISE_RUNS, seed=0):
    """Laser-only solve of point positions and camera (x, y, height).

    - free: each cluster on its own (its own camera height)
    - joint: one camera height for all clusters (+ camera_height_measured_m as a
      constraint, if given); free solve vs measured height is reported
    - forced: joint solve with the height fixed at each cluster's free height, to show
      which cluster disagrees
    - residual (miss) per measurement, redundancy (spare measurements) per solve
    - noise test: ±1 cm on every measurement, n_runs times; 95% range of camera height
      and point positions, flagged above SPREAD_FLAG_M.
    Positions are camera-centred; each cluster is in its own canonical orientation (its
    first point on +x), because laser distances alone cannot fix rotation between
    clusters that share no ground distance."""
    G = parse_measurements(meas)
    vals = G["values"]
    K = len(G["comps"])
    free = []
    for k in range(K):
        h, vec, res = _free_comp(G, k, vals)
        n_meas = len(_meas_idx(G, k))
        free.append({"h": h, "vec": vec, "residuals": res, "redundancy": n_meas - 2 * len(G["comps"][k])})
    inits = []
    for h0 in [f["h"] for f in free] + [np.mean([f["h"] for f in free])]:
        inits.append(np.concatenate([[h0]] + [f["vec"] for f in free]))
    h, vecs, res = _shared(G, vals, inits=inits)
    joint = {
        "h": h,
        "vecs": vecs,
        "pos": _pos_from_vecs(G, vecs),
        "residuals": res,
        "redundancy": len(vals) + (G["h_measured"] is not None) - (sum(2 * len(c) - 1 for c in G["comps"]) + 1),
    }
    if G["h_measured"] is not None:
        hf, _, _ = _shared(dict(G, h_measured=None), vals, inits=inits)
        joint["h_free_without_measured"] = hf
    forced = []
    if K > 1:
        for k, f_ in enumerate(free):
            hk, vk, rk = _shared(G, vals, h_fixed=f_["h"], inits=inits)
            forced.append({"label": f"height fixed at cluster {G['comp_names'][k]}'s free height", "h": hk, "residuals": rk})
    # ---- noise test ----
    rng = np.random.default_rng(seed)
    free_h = [[] for _ in range(K)]
    joint_h, joint_disp = [], {i: [] for i in G["ids"]}
    base_x = np.concatenate([[joint["h"]]] + joint["vecs"])
    for _ in range(n_runs):
        v = vals + rng.uniform(-SIGMA_LASER_M, SIGMA_LASER_M, len(vals))
        for k in range(K):
            free_h[k].append(_free_comp(G, k, v, init=np.concatenate([[free[k]["h"]], free[k]["vec"]]))[0])
        hj, vj, _ = _shared(G, v, inits=[base_x])
        joint_h.append(hj)
        # each cluster's mirror side is a free choice for laser distances alone:
        # compare against the nominal solution on whichever side is closer
        for c, v in zip(G["comps"], vj):
            pc = _comp_positions(c, v)
            d0 = [np.linalg.norm(pc[i] - joint["pos"][i]) for i in c]
            d1 = [np.linalg.norm(pc[i] * [1, -1] - joint["pos"][i]) for i in c]
            for i, a, b in zip(c, d0, d1):
                joint_disp[i].append(a if sum(d0) <= sum(d1) else b)
    sens = {
        "noise": f"uniform ±{SIGMA_LASER_M * 100:.0f} cm on every laser measurement, {n_runs} runs",
        "spread": "width of the central 95% range (heights); 95th-percentile displacement (points)",
        "free_h_range95": {G["comp_names"][k]: _range95(free_h[k]) for k in range(K)},
        "free_h_minmax": {G["comp_names"][k]: [float(np.min(free_h[k])), float(np.max(free_h[k]))] for k in range(K)},
        "joint_h_range95": _range95(joint_h),
        "joint_point_r95_m": {i: _r95(d) for i, d in joint_disp.items()},
    }
    flags = []
    for name, w in sens["free_h_range95"].items():
        if w > SPREAD_FLAG_M:
            flags.append(f"cluster {name} alone: camera height poorly determined (95% range {w:.2f} m)")
    if sens["joint_h_range95"] > SPREAD_FLAG_M:
        flags.append(f"joint camera height poorly determined (95% range {sens['joint_h_range95']:.2f} m)")
    for i, r in sens["joint_point_r95_m"].items():
        if 2 * r > SPREAD_FLAG_M:
            flags.append(f"{i}: position poorly determined (moves up to {r:.2f} m)")
    sens["flags"] = flags
    return dict(G, free=free, joint=joint, forced=forced, sensitivity=sens)


def geometry_report(geom):
    """Plain-text report of solve_site_geometry()."""
    G = geom
    L = []
    names = G["comp_names"]
    L.append("FIELD GEOMETRY (laser only)")
    for w in G["warnings"]:
        L.append(f"  ! {w}")
    L.append("  Clusters (linked by ground distances): " + "; ".join(f"{n}: {', '.join(c)}" for n, c in zip(names, G["comps"])))
    L.append("")
    L.append("  Each cluster on its own:")
    for k, f in enumerate(G["free"]):
        s = G["sensitivity"]
        mm = s["free_h_minmax"][names[k]]
        L.append(
            f"    {names[k]}: camera height {f['h']:.2f} m  (±1 cm noise: {mm[0]:.2f}–{mm[1]:.2f} m, 95% range {s['free_h_range95'][names[k]]:.2f} m)"
            f"  spare measurements: {f['redundancy']}"
        )
        if f["redundancy"] <= 0:
            L.append("      (no spare measurements: every reading fits exactly, so a bad one cannot show up here)")
    J = G["joint"]
    L.append("")
    L.append(f"  One shared camera height: {J['h']:.2f} m  (95% range {G['sensitivity']['joint_h_range95']:.2f} m, spare measurements: {J['redundancy']})")
    if G["h_measured"] is not None:
        L.append(f"    measured camera height {G['h_measured']:.2f} m; free solve without it lands at {J['h_free_without_measured']:.2f} m "
                 f"({J['h_free_without_measured'] - G['h_measured']:+.2f} m)")
    header = "    measurement            measured   miss@joint" + "".join(f"  miss@h={fo['h']:.2f}" for fo in G["forced"])
    L.append("")
    L.append("  Miss per measurement (predicted - measured, cm):")
    L.append(header)
    order = np.argsort(-np.abs(J["residuals"]))
    for n in range(len(G["meas_list"])):
        t, a, b, d = G["meas_list"][n]
        lab = f"{a}-{b}" if t == "ground" else f"{a}-camera"
        row = f"    {t:<6} {lab:<14} {d:8.3f}   {J['residuals'][n] * 100:+8.1f}"
        row += "".join(f"  {fo['residuals'][n] * 100:+10.1f}" for fo in G["forced"])
        L.append(row)
    worst = order[0]
    t, a, b, _ = G["meas_list"][worst]
    L.append(f"  Largest miss at the shared height: {t} {a}{'-' + b if b else '-camera'} ({J['residuals'][worst] * 100:+.1f} cm)")
    L.append("")
    L.append("  Point positions under ±1 cm noise (95th-percentile movement, m): "
             + ", ".join(f"{i} {r:.2f}" for i, r in G["sensitivity"]["joint_point_r95_m"].items()))
    for fl in G["sensitivity"]["flags"]:
        L.append(f"  FLAG: {fl}")
    return L


# ================= joining clusters through the picked pixels =================
def _world(G, vecs, phis, mirrors):
    pos = {}
    for k, (c, v) in enumerate(zip(G["comps"], vecs)):
        p = _comp_positions(c, v)
        if k > 0:
            T = _rot(phis[k - 1]) @ np.diag([1.0, mirrors[k - 1]])
            p = {i: T @ q for i, q in p.items()}
        pos.update(p)
    return pos


def _Hn_from(x8):
    return np.append(x8, 1.0).reshape(3, 3)


PX_SCALE = 1000.0  # pixels are divided by this inside the solve (conditioning)


def solve_joint_clusters(geom, picks, values=None, exclude=None, init=None, n_phi=36):
    """Clusters with no ground distances between them: solve each extra cluster's
    rotation around the camera (and its mirror side) together with H, the camera height
    and all point positions. Cost = laser misses (1 cm scale) + pixel misses (2 px scale)
    of the picked points (undistorted pixels). exclude = a point whose pixel is left out
    (held-out test). Returns positions (camera-centred), h, H pixels -> ground."""
    G = geom
    vals = G["values"] if values is None else values
    K = len(G["comps"])
    ids_px = [i for i in G["ids"] if i in picks and i != exclude]
    px = np.array([picks[i] for i in ids_px], dtype=np.float64) / PX_SCALE
    sizes = [2 * len(c) - 1 for c in G["comps"]]
    hm = G["h_measured"]
    if 2 * len(ids_px) < 8 + (K - 1):
        raise ValueError(f"Too few picked points ({len(ids_px)}) to join {K} clusters")

    def unpack(x, mirrors):
        h = x[0]
        o = 1
        vecs = []
        for s in sizes:
            vecs.append(x[o : o + s])
            o += s
        phis = x[o : o + K - 1]
        Hn = _Hn_from(x[o + K - 1 :])
        return h, vecs, phis, Hn

    def f(x, mirrors):
        h, vecs, phis, Hn = unpack(x, mirrors)
        pos = _world(G, vecs, phis, mirrors)
        r = (_laser_pred(G, _pos_from_vecs(G, vecs), lambda _k: h) - vals) / SIGMA_LASER_M
        W = np.array([pos[i] for i in ids_px])
        proj = transform(W, Hn)
        rp = ((proj - px) * PX_SCALE / SIGMA_PX).ravel()
        r = np.concatenate([r, rp])
        if hm is not None:
            r = np.append(r, (h - hm) / SIGMA_LASER_M)
        return r

    if init is not None:
        starts = [(init["x"], init["mirrors"])]
    else:
        J = G["joint"]
        cands = []
        for mirrors in product([1.0, -1.0], repeat=K - 1):
            for phis in product(np.linspace(-np.pi, np.pi, n_phi, endpoint=False), repeat=K - 1):
                pos = _world(G, J["vecs"], phis, mirrors)
                W = np.array([pos[i] for i in ids_px])
                Hn, _ = cv2.findHomography(W, px, method=0)
                if Hn is None:
                    continue
                Hn = Hn / Hn[2, 2]
                e = np.sqrt(np.mean(np.sum((transform(W, Hn) - px) ** 2, axis=1))) * PX_SCALE
                cands.append((e, np.concatenate([[J["h"]]] + J["vecs"] + [list(phis), Hn.ravel()[:8]]), mirrors))
        cands.sort(key=lambda c: c[0])
        starts = [(c[1], c[2]) for c in cands[:4]]
    best = None
    for x0, mirrors in starts:
        lo = np.full(len(x0), -np.inf)
        lo[0] = 0.0
        r = least_squares(lambda x: f(x, mirrors), x0, bounds=(lo, np.inf), x_scale="jac")
        if best is None or r.cost < best[0].cost:
            best = (r, mirrors)
    r, mirrors = best
    h, vecs, phis, Hn = unpack(r.x, mirrors)
    pos = _world(G, vecs, phis, mirrors)
    Hg2p = np.diag([PX_SCALE, PX_SCALE, 1.0]) @ Hn
    Hp2g = np.linalg.inv(Hg2p)
    Hp2g /= Hp2g[2, 2]
    laser_res = _laser_pred(G, _pos_from_vecs(G, vecs), lambda _k: h) - vals
    px_res = {i: float(np.linalg.norm(transform([pos[i]], Hg2p)[0] - picks[i])) for i in G["ids"] if i in picks}
    return {
        "h": float(h),
        "pos": pos,
        "phis_deg": np.degrees(phis).tolist(),
        "mirrors": list(mirrors),
        "H_p2g": Hp2g,
        "laser_residuals": laser_res,
        "pixel_residuals_px": px_res,
        "x": r.x,
        "cost": float(r.cost),
    }


# ============================ final frame + checks ============================
def to_local_frame(pos, cam_xy, H_p2g, origin_id, xaxis_id, mirror=False):
    """Rigid move (optionally mirrored first) so origin_id is at (0, 0) and xaxis_id on +x.
    Returns new positions, camera xy, H and the 3x3 ground transform T (new = T @ old)."""
    M = np.diag([1.0, -1.0, 1.0]) if mirror else np.eye(3)
    p = {i: (M[:2, :2] @ q) for i, q in pos.items()}
    o = p[origin_id]
    d = p[xaxis_id] - o
    R = _rot(-np.arctan2(d[1], d[0]))
    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = -R @ o
    T = T @ M
    newpos = {i: transform([q], T)[0] for i, q in pos.items()}
    cam = transform([cam_xy], T)[0]
    H = T @ H_p2g
    return newpos, cam, H / H[2, 2], T


def compare_lens_profiles(world, picks_und, lens_main, profiles, h_laser, cam_xy):
    """For each candidate lens (main + alternatives): re-undistort the picks with it, refit
    H to the same ground positions, and report the camera implied by that lens + H.
    A lens that matches the footage should put the camera near the laser camera."""
    ids = [i for i in world if i in picks_und]
    raw = distort_points(np.array([picks_und[i] for i in ids]), lens_main)
    g = np.array([world[i] for i in ids])
    rows = []
    for label, prof in profiles:
        ln = lens_setup(prof)
        und = undistort_points(raw, ln)
        H, _ = cv2.findHomography(und, g, method=0)
        H /= H[2, 2]
        rms = float(np.sqrt(np.mean(np.sum((transform(und, H) - g) ** 2, axis=1))))
        cam = implied_camera(H, ln["new_K"])
        rows.append({
            "profile": label,
            "fx": float(ln["K"][0, 0]),
            "H_fit_rms_m": rms,
            "implied_height_m": float(cam["xyz"][2]),
            "implied_xy_offset_m": float(np.linalg.norm(np.array(cam["xyz"][:2]) - cam_xy)),
            "axis_ratio": cam["axis_ratio"],
            "axis_angle_deg": cam["axis_angle_deg"],
            "laser_height_m": float(h_laser),
        })
    return rows


def grid_lines(xmin, xmax, ymin, ymax, step=1.0, n=40):
    lines = []
    for x in np.arange(np.floor(xmin), xmax + step, step):
        lines.append(np.column_stack([np.full(n, x), np.linspace(ymin, ymax, n)]))
    for y in np.arange(np.floor(ymin), ymax + step, step):
        lines.append(np.column_stack([np.linspace(xmin, xmax, n), np.full(n, y)]))
    return lines


def draw_frame_check(img, H_p2g, picks, world, cam_xy, title, path, margin=3.0):
    """Picked pixels (red), solved ground points projected back (green) and a 1 m ground
    grid around the points, on the (undistorted) reference frame."""
    out = img.copy()
    H_g2p = np.linalg.inv(H_p2g)
    W = np.array(list(world.values()))
    xmin, ymin = W.min(axis=0) - margin
    xmax, ymax = W.max(axis=0) + margin
    # only draw grid on the camera's side (in front of the camera)
    sign_ref = np.sign((H_g2p @ np.append(W.mean(axis=0), 1))[2])
    ov = out.copy()
    for ln in grid_lines(xmin, xmax, ymin, ymax):
        hom = np.column_stack([ln, np.ones(len(ln))]) @ H_g2p.T
        ok = np.sign(hom[:, 2]) == sign_ref
        if ok.sum() < 2:
            continue
        p = (hom[ok, :2] / hom[ok, 2:3]).astype(np.int32)
        cv2.polylines(ov, [p], False, (255, 255, 255), 2)
    out = cv2.addWeighted(ov, 0.45, out, 0.55, 0)
    for i, w in world.items():
        q = transform([w], H_g2p)[0]
        cv2.drawMarker(out, tuple(int(v) for v in q), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
        if i in picks:
            p = tuple(int(v) for v in picks[i])
            cv2.circle(out, p, 9, (0, 0, 255), -1)
            cv2.putText(out, i, (p[0] + 12, p[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    cv2.putText(out, title, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
    cv2.putText(out, "red = picked, green = solved position projected, grid = 1 m", (30, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    cv2.imwrite(str(path), out)


def draw_plan_check(geom, world, cam_xy, laser_res, title, path, H_p2g=None, img_size=None, max_range=30.0):
    """Plan: points by cluster, camera, ground distances and slant lines with their misses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    G = geom
    fig, ax = plt.subplots(figsize=(9, 9))
    if H_p2g is not None and img_size is not None:
        w, h = img_size
        us, vs = np.meshgrid(np.linspace(0, w - 1, 50), np.linspace(0, h - 1, 50))
        hom = np.column_stack([us.ravel(), vs.ravel(), np.ones(us.size)]) @ np.asarray(H_p2g).T
        ref = np.sign((np.asarray(H_p2g) @ [w / 2, h - 1, 1])[2])
        ok = np.sign(hom[:, 2]) == ref
        gpts = hom[ok, :2] / hom[ok, 2:3]
        gpts = gpts[np.hypot(*(gpts - cam_xy).T) < max_range]
        if len(gpts) > 3:
            from scipy.spatial import ConvexHull

            hull = gpts[ConvexHull(gpts).vertices]
            ax.fill(hull[:, 0], hull[:, 1], color="grey", alpha=0.08, label=f"camera view (≤{max_range:.0f} m)")
    colors = plt.cm.tab10.colors
    for k, c in enumerate(G["comps"]):
        P = np.array([world[i] for i in c])
        ax.scatter(P[:, 0], P[:, 1], s=50, color=colors[k], zorder=3, label=f"cluster {G['comp_names'][k]}")
        for i in c:
            ax.annotate(i, world[i], xytext=(5, 5), textcoords="offset points", fontsize=10)
    for n, (t, a, b, d) in enumerate(G["meas_list"]):
        pa = world[a]
        pb = world[b] if t == "ground" else cam_xy
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], "-" if t == "ground" else ":", color="k" if t == "ground" else "grey", lw=0.8)
        mid = (pa + pb) / 2
        ax.annotate(f"{laser_res[n] * 100:+.1f} cm", mid, fontsize=7, color="crimson", ha="center")
    ax.scatter(*cam_xy, marker="^", s=150, c="black", zorder=4, label="camera")
    ax.set_aspect("equal")
    ax.minorticks_on()
    ax.grid(which="minor", color="grey", alpha=0.15, lw=0.5)
    ax.grid(which="major", color="grey", alpha=0.3, lw=0.7)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title + "\nsolid = ground distance, dotted = slant to camera, red = miss (predicted - measured)", fontsize=9)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============== camera-model solve (ground distances, no camera tape) ===============
def _R_cam(pitch, roll):
    """World (x right, y forward, z up; camera foot at origin looking along +y) -> camera
    (x right, y down, z forward). pitch > 0 looks down."""
    base = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ base


def _cam_K(K, f):
    K2 = np.asarray(K, float).copy()
    K2[0, 0] *= f
    K2[1, 1] *= f
    return K2


def camera_ground_points(px, K, h, pitch, roll, z=None):
    """Where each (undistorted) pixel's line of sight meets the plane at height z."""
    R = _R_cam(pitch, roll)
    rays = (R.T @ (np.linalg.inv(K) @ np.column_stack([px, np.ones(len(px))]).T)).T
    z = np.zeros(len(px)) if z is None else np.asarray(z, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (z - h) / rays[:, 2]
    return np.array([0.0, 0.0])[None, :] + lam[:, None] * rays[:, :2], lam


def camera_homography(K, h, pitch, roll):
    """Pixels (undistorted) -> ground (camera-foot frame) for that camera."""
    R = _R_cam(pitch, roll)
    t = -R @ np.array([0.0, 0.0, h])
    G = np.asarray(K, float) @ np.column_stack([R[:, 0], R[:, 1], t])
    H = np.linalg.inv(G)
    return H / H[2, 2]


def solve_camera_model(picks, dists, K, heights=None, fit_focal=True, focal_sigma=0.15, init=None):
    """Fit camera height, tilt (pitch), roll and a focal correction so that the picked points
    (where their lines of sight hit the ground) reproduce the tape distances.
    picks: {name: undistorted pixel}; dists: [(a, b, metres)]; K: undistorted camera matrix.
    Every measurement counts, including ones not linked to the rest by tape (a bench or a
    tile looks shorter the farther away it is)."""
    names = sorted(picks)
    ix = {n: i for i, n in enumerate(names)}
    px = np.array([picks[n] for n in names], float)
    z = np.array([(heights or {}).get(n, 0.0) for n in names])
    D = [(ix[a], ix[b], float(d)) for a, b, d in dists]

    def unpack(x):
        return x[0], x[1], x[2], (np.exp(x[3]) if fit_focal else 1.0)

    def res(x, D=D, px=px):
        h, p, r, f = unpack(x)
        g, lam = camera_ground_points(px, _cam_K(K, f), h, p, r, z)
        out = []
        for i, j, d in D:
            if lam[i] <= 0 or lam[j] <= 0 or not np.isfinite(g[[i, j]]).all():
                out.append(1e3)
            else:
                out.append((np.sqrt(np.sum((g[i] - g[j]) ** 2) + (z[i] - z[j]) ** 2) - d) / SIGMA_LASER_M)
        if fit_focal:
            out.append(x[3] / focal_sigma)
        return np.array(out)

    lo = [0.3, 0.0, -0.5] + ([-0.7] if fit_focal else [])  # focal correction 0.5x - 2x
    hi = [30.0, np.pi / 2, 0.5] + ([0.7] if fit_focal else [])
    if init is None:
        best = None
        for h0 in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0):
            for p0 in np.radians(np.arange(5, 80, 5)):
                for r0 in np.radians((-6, 0, 6)):
                    x0 = np.array([h0, p0, r0] + ([0.0] if fit_focal else []))
                    c = np.sum(res(x0) ** 2)
                    if best is None or c < best[0]:
                        best = (c, x0)
        starts = [best[1]]
    else:
        starts = [np.asarray(init, float)]
    sol = None
    for x0 in starts:
        r_ = least_squares(res, x0, bounds=(lo, hi), x_scale="jac")
        if sol is None or r_.cost < sol.cost:
            sol = r_
    h, p, r, f = unpack(sol.x)
    Kf = _cam_K(K, f)
    g, _ = camera_ground_points(px, Kf, h, p, r, z)
    resid = (res(sol.x)[: len(D)] * SIGMA_LASER_M).tolist()
    return {
        "x": sol.x, "height_m": float(h), "pitch_deg": float(np.degrees(p)), "roll_deg": float(np.degrees(r)),
        "focal_scale": float(f), "K_used": Kf, "H_p2g": camera_homography(Kf, h, p, r),
        "pos": {n: g[ix[n]] for n in names}, "residuals_m": resid,
        "redundancy": len(D) - (4 if fit_focal else 3),
    }


def draw_site_plan(calib, world, dists, out, title, study_area_px=None, frame_size=None,
                   max_range=30.0, grid=1.0):
    """Plan view of the calibration: 1 m grid, camera, what it sees, the study area, the
    reference points and the tape measurements. No people."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK2, GRID = "#52514e", "#e4e3df"
    fig, ax = plt.subplots(figsize=(9, 9))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    cam = np.asarray(calib["camera_xyz_m"][:2], float)
    w, h = frame_size or calib["fitted_image_size"]
    us, vs = np.meshgrid(np.linspace(0, w - 1, 60), np.linspace(0, h - 1, 60))
    g = apply_homography(np.column_stack([us.ravel(), vs.ravel()]), calib, (w, h))
    ok = np.isfinite(g).all(axis=1) & (np.hypot(*(g - cam).T) < max_range)
    # keep points in front of the camera (same side as the frame's bottom centre)
    ref = apply_homography([[w / 2, h - 1]], calib, (w, h))[0]
    fwd = ref - cam
    ok &= ((g - cam) @ fwd) > 0
    if ok.sum() > 3:
        from scipy.spatial import ConvexHull

        pts = g[ok]
        hull = pts[ConvexHull(pts).vertices]
        ax.fill(hull[:, 0], hull[:, 1], color="#2a78d6", alpha=0.07, label=f"camera view (≤{max_range:.0f} m)")
    if study_area_px is not None:
        poly = np.array(study_area_px["polygon"], float)
        sw, sh = study_area_px["frame_size"]
        dense = np.vstack([np.linspace(poly[k], poly[(k + 1) % len(poly)], 25) for k in range(len(poly))])
        sa = apply_homography(dense, calib, (sw, sh))
        from shapely.geometry import Point as _Pt, Polygon as _Poly

        sa = sa[np.isfinite(sa).all(axis=1) & (((sa - cam) @ fwd) > 0)]  # drop anything behind the camera
        clipped = _Poly(sa).buffer(0).intersection(_Pt(*cam).buffer(max_range, 128)) if len(sa) > 2 else None
        if clipped is not None and not clipped.is_empty:
            geoms = getattr(clipped, "geoms", [clipped])
            sa = np.vstack([np.array(g.exterior.coords) for g in geoms])
            for k, g in enumerate(geoms):
                xy = np.array(g.exterior.coords)
                ax.plot(xy[:, 0], xy[:, 1], color="#eb6834", lw=2, label=f"study area (within {max_range:.0f} m)" if k == 0 else None)
    for a, b, d in dists:
        if a in world and b in world:
            pa, pb = world[a], world[b]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=INK2, lw=0.8, ls="--")
            m = (pa + pb) / 2
            ax.annotate(f"{d:g} m", m, fontsize=7, color=INK2, ha="center")
    P = np.array(list(world.values()))
    ax.scatter(P[:, 0], P[:, 1], s=28, color="#e34948", zorder=3, label="reference points")
    for n, q in world.items():
        ax.annotate(n, q, xytext=(4, 4), textcoords="offset points", fontsize=9, fontweight="bold")
    ax.scatter(*cam, marker="^", s=160, color="#0b0b0b", zorder=4,
               label=f"camera ({calib['camera_xyz_m'][2]:.2f} m high)")
    ax.annotate("", xy=cam + fwd / np.linalg.norm(fwd) * 4, xytext=cam,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
    ax.set_aspect("equal")
    frame_pts = [P, cam[None, :]] + ([sa] if study_area_px is not None and len(sa) > 2 else [])
    allx = np.concatenate([q[:, 0] for q in frame_pts])
    ally = np.concatenate([q[:, 1] for q in frame_pts])
    ax.set_xlim(allx.min() - 4, allx.max() + 4)
    ax.set_ylim(ally.min() - 4, ally.max() + 4)
    ax.set_xticks(np.arange(np.floor(ax.get_xlim()[0]), ax.get_xlim()[1], grid), minor=True)
    ax.set_yticks(np.arange(np.floor(ax.get_ylim()[0]), ax.get_ylim()[1], grid), minor=True)
    ax.grid(which="minor", color=GRID, lw=0.5)
    ax.grid(which="major", color=GRID, lw=0.9)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_xlabel(f"x (m)   [{calib.get('crs_note', calib.get('crs', ''))}]", fontsize=8, color=INK2)
    ax.set_ylabel("y (m)", color=INK2)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ============================== WILDTRACK import ==============================
def wildtrack_calibration(dataset_root, calib_name):
    """K, R, tvec (cm) from WILDTRACK's calibration XMLs (same reading as
    homography_calibration_imported.py)."""
    import xml.etree.ElementTree as ET

    def read(path, tag):
        node = ET.parse(path).getroot().find(tag)
        data = node.find("data") if node.find("data") is not None else node
        return np.array([float(v) for v in data.text.split()])

    K = read(dataset_root / "calibrations/intrinsic_zero" / f"intr_{calib_name}.xml", "camera_matrix").reshape(3, 3)
    rvec = read(dataset_root / "calibrations/extrinsic" / f"extr_{calib_name}.xml", "rvec")
    tvec = read(dataset_root / "calibrations/extrinsic" / f"extr_{calib_name}.xml", "tvec")
    R, _ = cv2.Rodrigues(rvec)
    return K, R, tvec


# ============================== study area ==============================
def in_study_area_px(foot_px, study_area, frame_size=None):
    """True per foot point that lies inside the study area outline (raw pixels as recorded,
    the same pixel space as detections). foot_px: (n, 2). If the frame size differs from
    study_area["frame_size"], the points are rescaled to it first."""
    pts = np.asarray(foot_px, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(study_area["polygon"], dtype=np.float32).reshape(-1, 1, 2)
    if frame_size is not None:
        sw, sh = study_area["frame_size"]
        pts = pts * [sw / frame_size[0], sh / frame_size[1]]
    return np.array([np.isfinite(p).all() and cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0
                     for p in pts], dtype=bool)


def study_area_ground(calib, study_area, step_px=10):
    """The study area outline in site meters: each edge is densified every step_px raw
    pixels (undistortion bends straight pixel edges), projected with apply_homography, and
    returned as a shapely Polygon. Points behind the camera's horizon are dropped."""
    from shapely.geometry import Polygon as _Poly

    poly = np.asarray(study_area["polygon"], dtype=np.float64)
    dense = []
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_px)))
        dense.append(np.linspace(a, b, n, endpoint=False))
    g = apply_homography(np.vstack(dense), calib, tuple(study_area["frame_size"]))
    g = g[np.isfinite(g).all(axis=1)]
    return _Poly(g).buffer(0)


def shape_ground(calib, pixels, frame_size, closed, step_px=10):
    """A traced shape (raw pixels) in site meters, as study_area_ground does: edges densified every
    step_px pixels (undistortion bends straight pixel edges), projected with apply_homography.
    closed: a polygon (shapely Polygon) or a line (shapely LineString). Points behind the horizon
    are dropped; None if too few are left."""
    from shapely.geometry import LineString as _Line, Polygon as _Poly

    pts = np.asarray(pixels, dtype=np.float64)
    n_edges = len(pts) if closed else len(pts) - 1
    dense = []
    for k in range(n_edges):
        a, b = pts[k], pts[(k + 1) % len(pts)]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_px)))
        dense.append(np.linspace(a, b, n, endpoint=False))
    if not closed:
        dense.append(pts[-1:])
    g = apply_homography(np.vstack(dense), calib, tuple(frame_size))
    g = g[np.isfinite(g).all(axis=1)]
    if closed:
        return _Poly(g).buffer(0) if len(g) >= 3 else None
    return _Line(g) if len(g) >= 2 else None


def write_study_area_ground(site, camera):
    """Write <camera>/study_area_ground.geojson from study_area_px.json and the current
    calibration bundle. Returns the path, or None if either input is missing."""
    import json as _json

    from shapely.geometry import mapping
    from project_config import load_calibration, load_config

    cfg = load_config(site, camera)
    sa_path = cfg["calib_dir"] / "study_area_px.json"
    if not sa_path.exists() or not (cfg["calib_dir"] / "calibration_master.json").exists():
        return None
    calib = load_calibration(camera, site)
    poly = study_area_ground(calib, _json.load(open(sa_path)))
    out = cfg["calib_dir"] / "study_area_ground.geojson"
    _json.dump({
        "type": "FeatureCollection",
        "crs_note": calib.get("crs_note", calib.get("crs")),
        "features": [{
            "type": "Feature", "geometry": mapping(poly),
            "properties": {"name": "study area", "source": "study_area_px.json",
                           "calibration_version": calib.get("version"), "calibration_status": calib.get("status"),
                           "area_m2": round(float(poly.area), 1)},
        }, {
            "type": "Feature", "geometry": {"type": "Point", "coordinates": list(calib["camera_xyz_m"][:2])},
            "properties": {"name": "camera", "height_m": calib["camera_xyz_m"][2]},
        }],
    }, open(out, "w"), indent=1)
    return out
