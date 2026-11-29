"""One function per feature in features.csv, registered by name and scale.

Each feature function takes `frames` (one track's rows, already passed through
measure_frames, sorted by frame) and `ctx` (a dict: fps, boundary, and for episode
features the rule's condition) and returns a value or NaN. Body measurements in
meters (torso facing, head height, hip position) need the camera model and the
ground points from body_geometry.ground_points; without them they stay NaN.

    from feature_registry import REGISTRY, measure_frames
    f = REGISTRY["speed_median"]
    value = f["fn"](frames, ctx)

Scales follow features.csv: track (whole track), window (a slice of a track's frames,
04 picks window_s per rule), episode (merged windows that meet a rule; built in 04),
segment (not defined yet).
"""
import math
import warnings
import numpy as np
import pandas as pd
from shapely.geometry import Point
import body_geometry as bg

# ---------- settings (match features.csv definitions) ----------
STOP_SPEED = 0.2  # m/s; below this a frame is still
STOP_MIN_S = 2.0  # a stop lasts at least this long
EDGE_DIST_M = 1.5  # first/last point this close to the boundary = enters/exits
KP_CONF_MIN = 0.5  # keypoints below this confidence are ignored
SPEED_WINDOW_S = 2.0  # speed = displacement over at least this much time
SMOOTH_N = 3  # centered rolling median on positions before speed / path length
FOLDED_KNEE_DEG = 130  # hip-knee-ankle angle under this = folded leg
MAX_GAP_S = 1.0  # a gap longer than this between frames ends a stop
SHOULDER_H, HIP_H = 1.4, bg.HIP_H_STANDING  # m; torso lines are projected to the ground from these heights
MIN_SHOULDER_PX = 10  # shoulder width in pixels under this (side-on or far) = no torso facing
MIN_POSE_FRAMES = 3  # track-level pose values need at least this many frames with a value, else NaN
MIN_TRAVEL_M = 1.0  # torso vs travel only where displacement over SPEED_WINDOW_S is at least this
SEATED_HIP_MAX_DEG = 130  # a hip condition that tops out below this is seated (Sitting <= 125, Standing >= 130)

# COCO keypoint indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 13, 14, 15, 16

REGISTRY = {}
_warned = set()


def feature(name, scale, experimental=False):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "scale": scale, "experimental": experimental, "doc": (fn.__doc__ or "").strip()}
        return fn

    return deco


def not_available(name, why):
    """Placeholder: returns NaN and says why, once per run."""
    if name not in _warned:
        print(f"[registry] {name}: not computed. {why}")
        _warned.add(name)
    return math.nan


# ---------- per-frame measurements ----------
def _kp(frames, k):
    """(x, y) pixels for keypoint k, NaN where confidence < KP_CONF_MIN."""
    xy = frames[[f"kp{k}_x", f"kp{k}_y"]].to_numpy(dtype=float, copy=True)
    xy[frames[f"kp{k}_c"].to_numpy(dtype=float) < KP_CONF_MIN] = np.nan
    return xy


def _angle(a, b, c):
    """Angle at b (degrees) between b→a and b→c, per row. NaN if any point is missing."""
    u, v = a - b, c - b
    with np.errstate(invalid="ignore"):
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _displacement_rate(t, x, y):
    """Displacement over a window of at least SPEED_WINDOW_S, divided by its elapsed time.
    Centered (half a window each side); at the track's ends the window extends inward
    until it spans SPEED_WINDOW_S. NaN if the whole track is shorter than that.
    Returns (rate, dx, dy) where dx, dy are the window's displacement."""
    n = len(t)
    rate, dxs, dys = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if n < 2 or t[-1] - t[0] < SPEED_WINDOW_S:
        return rate, dxs, dys
    half = SPEED_WINDOW_S / 2
    for i in range(n):
        lo_t, hi_t = t[i] - half, t[i] + half
        if lo_t < t[0]:
            lo_t, hi_t = t[0], t[0] + SPEED_WINDOW_S
        elif hi_t > t[-1]:
            lo_t, hi_t = t[-1] - SPEED_WINDOW_S, t[-1]
        lo = np.searchsorted(t, lo_t - 1e-9)
        hi = np.searchsorted(t, hi_t + 1e-9) - 1
        if t[hi] - t[lo] < SPEED_WINDOW_S - 1e-9:  # gap in the track: widen to reach the span
            while hi < n - 1 and t[hi] - t[lo] < SPEED_WINDOW_S - 1e-9:
                hi += 1
            while lo > 0 and t[hi] - t[lo] < SPEED_WINDOW_S - 1e-9:
                lo -= 1
        dt = t[hi] - t[lo]
        dxs[i], dys[i] = x[hi] - x[lo], y[hi] - y[lo]
        rate[i] = np.hypot(dxs[i], dys[i]) / dt
    return rate, dxs, dys


def _runs(mask, t):
    """Index arrays of consecutive True entries; a time gap over MAX_GAP_S splits a run."""
    mask = np.asarray(mask, bool)
    breaks = np.r_[True, (mask[1:] != mask[:-1]) | (np.diff(t) > MAX_GAP_S)]
    run_id = np.cumsum(breaks)
    return [np.flatnonzero(run_id == r) for r in np.unique(run_id[mask])]


def _duration(t, fps):
    """Time a run of frames covers: first to last timestamp plus one frame."""
    return t[-1] - t[0] + 1 / fps


def measure_frames(track, fps, cam=None):
    """Per-frame measurements for one track (rows sorted by frame). Adds:
    t_s, sx, sy (smoothed ground position, m), speed (m/s), in_stop, moving,
    hip_angle (deg), knee_angle_l / knee_angle_r (deg), and with a camera model:
    torso_offset (deg), facing_x/y (unit vector), head_h (m), standing_ref (m), hip_gx/gy_stand and _seat (m)."""
    f = track.sort_values("frame").copy()
    f["t_s"] = f["frame"] / fps
    t = f["t_s"].to_numpy()

    # ground position: centered rolling median of SMOOTH_N, on frames with a position
    # position_x/y: the 5.0 cascade point (body_geometry.ground_points), not 4.0's box-bottom ground_x/y
    pos = f["position_x"].notna().to_numpy()
    f["sx"], f["sy"], f["speed"] = np.nan, np.nan, np.nan
    travel = np.full((len(f), 2), np.nan)
    if pos.any():
        p = f[pos]
        sx = p["position_x"].rolling(SMOOTH_N, center=True, min_periods=1).median().to_numpy()
        sy = p["position_y"].rolling(SMOOTH_N, center=True, min_periods=1).median().to_numpy()
        rate, dx, dy = _displacement_rate(t[pos], sx, sy)
        f.loc[pos, "sx"], f.loc[pos, "sy"], f.loc[pos, "speed"] = sx, sy, rate
        travel[pos] = np.column_stack([dx, dy])

    # stops: runs of frames with speed < STOP_SPEED lasting >= STOP_MIN_S
    # (duration = t_last - t_first + 1/fps; a gap over MAX_GAP_S ends a stop)
    slow = (f["speed"] < STOP_SPEED).to_numpy()
    in_stop = np.zeros(len(f), bool)
    for idx in _runs(slow, t):
        if _duration(t[idx], fps) >= STOP_MIN_S:
            in_stop[idx] = True
    f["in_stop"] = in_stop
    # moving = at walking-or-faster speed outside a stop; slow frames too short to be a stop
    # (e.g. beside a gap) are neither, and are left out of speed features
    f["moving"] = ~in_stop & (f["speed"] >= STOP_SPEED).to_numpy()

    # pose angles in image pixels (2D: distorted by viewpoint)
    ls, rs, lh, rh = _kp(f, L_SHOULDER), _kp(f, R_SHOULDER), _kp(f, L_HIP), _kp(f, R_HIP)
    lk, rk, la, ra = _kp(f, L_KNEE), _kp(f, R_KNEE), _kp(f, L_ANKLE), _kp(f, R_ANKLE)
    with warnings.catch_warnings():  # rows with neither side visible → NaN, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        f["hip_angle"] = np.nanmean(np.column_stack([_angle(ls, lh, lk), _angle(rs, rh, rk)]), axis=1)
    f["knee_angle_l"], f["knee_angle_r"] = _angle(lh, lk, la), _angle(rh, rk, ra)

    for c in ("torso_offset", "facing_x", "facing_y", "head_h", "standing_ref", "hip_gx_stand", "hip_gy_stand", "hip_gx_seat", "hip_gy_seat"):
        f[c] = np.nan
    if cam is None:
        return f

    # torso facing vs travel, on the ground plane: shoulders projected from SHOULDER_H, hips
    # from HIP_H. v = right - left; seen from above, a person faces v turned 90° counterclockwise
    # (cam.handed flips it for a mirrored ground frame). Shoulder and hip lines are averaged.
    def unit(v):
        with np.errstate(invalid="ignore"):
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    v_sh = unit(cam.project_at_height(rs, SHOULDER_H) - cam.project_at_height(ls, SHOULDER_H))
    v_hip = unit(cam.project_at_height(rh, HIP_H) - cam.project_at_height(lh, HIP_H))
    v = np.where(np.isnan(v_hip), 0, v_hip) + v_sh  # hips missing → shoulders alone
    facing = cam.handed * np.column_stack([-v[:, 1], v[:, 0]])
    shown = unit(facing)
    shown[~(np.linalg.norm(rs - ls, axis=1) >= MIN_SHOULDER_PX)] = np.nan
    f["facing_x"], f["facing_y"] = shown[:, 0], shown[:, 1]
    with np.errstate(invalid="ignore"):  # missing keypoints or no motion → NaN
        cos = (facing * travel).sum(1) / (np.linalg.norm(facing, axis=1) * np.linalg.norm(travel, axis=1))
        off = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        off[~(np.linalg.norm(rs - ls, axis=1) >= MIN_SHOULDER_PX)] = np.nan  # side-on or too far
        off[~(np.linalg.norm(travel, axis=1) >= MIN_TRAVEL_M)] = np.nan  # not travelling far enough to have a direction
    f["torso_offset"] = off

    # head height (m) above the ground point, and the person's own standing height before each
    # frame: median over earlier frames that are upright with visible ankles (>= bg.MIN_REF_FRAMES)
    if "position_x" in f:
        f["head_h"] = cam.point_height(bg.head_pixels(f), f[["position_x", "position_y"]].to_numpy(dtype=float))
        ref_ok = (f["hip_angle"] >= bg.UPRIGHT_HIP_DEG).to_numpy() & ~np.isnan(bg.mid(la, ra)[:, 0]) & f["head_h"].notna().to_numpy()
        h = f["head_h"].to_numpy()
        ref = np.full(len(f), np.nan)
        for i in range(len(f)):
            earlier = h[:i][ref_ok[:i]]
            if len(earlier) >= bg.MIN_REF_FRAMES:
                ref[i] = np.median(earlier)
        f["standing_ref"] = ref

    # hip midpoint on the ground, from an assumed standing and seated hip height
    hip = bg.mid(lh, rh)
    for name, hh in (("stand", bg.HIP_H_STANDING), ("seat", bg.HIP_H_SEATED)):
        g = cam.project_at_height(hip, hh)
        f[f"hip_gx_{name}"], f[f"hip_gy_{name}"] = g[:, 0], g[:, 1]
    return f


def _inside(frames):
    return frames[frames["in_study_area"]] if "in_study_area" in frames else frames


def _nanmedian(s):
    s = pd.Series(s).dropna()
    return float(s.median()) if len(s) else math.nan


def _pose_median(s):
    """Median of a track-level pose value; NaN with fewer than MIN_POSE_FRAMES frames that have one."""
    s = pd.Series(s).dropna()
    return float(s.median()) if len(s) >= MIN_POSE_FRAMES else math.nan


# ================= track scale =================
@feature("speed_median", scale="track")
def speed_median(frames, ctx):
    """Median ground speed of the foot point over moving frames (stops excluded) inside the study area; 0.0 when the track has positions but no moving frames, NaN only when positions are missing; moving = speed >= 0.2 m/s outside stops, slower frames too short to be a stop are left out"""
    f = _inside(frames)
    if f["speed"].notna().sum() == 0:  # no positions (or too few to measure a speed)
        return math.nan
    if not f["moving"].any():
        return 0.0
    return _nanmedian(f.loc[f["moving"], "speed"])


@feature("speed_cv", scale="track")
def speed_cv(frames, ctx):
    """Standard deviation divided by mean of moving-frame speed; how steady the pace is"""
    f = _inside(frames)
    s = f.loc[f["moving"], "speed"].dropna()
    if len(s) < 2 or s.mean() == 0:
        return math.nan
    return float(s.std() / s.mean())


@feature("path_straightness", scale="track")
def path_straightness(frames, ctx):
    """Straight-line distance first to last point divided by path length walked, inside the study area"""
    f = _inside(frames)
    if len(f) < 2:
        return math.nan
    x, y = f["sx"].to_numpy(), f["sy"].to_numpy()
    walked = np.hypot(np.diff(x), np.diff(y)).sum()
    if walked == 0:
        return math.nan
    return float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / walked)


def _stops(frames, fps):
    """Durations (s) of each stop inside the study area: t_last - t_first + 1/fps, split at gaps over MAX_GAP_S."""
    f = _inside(frames)
    t = f["t_s"].to_numpy()
    return [_duration(t[idx], fps) for idx in _runs(f["in_stop"].to_numpy(), t)]


@feature("stop_count", scale="track")
def stop_count(frames, ctx):
    """Number of stops; a stop is speed < 0.2 m/s for at least 2 s"""
    if _inside(frames)["speed"].notna().sum() == 0:
        return math.nan
    return len(_stops(frames, ctx["fps"]))


@feature("stationary_time_max", scale="track")
def stationary_time_max(frames, ctx):
    """Duration of the longest stop (speed < 0.2 m/s for at least 2 s)"""
    if _inside(frames)["speed"].notna().sum() == 0:
        return math.nan
    stops = _stops(frames, ctx["fps"])
    return float(max(stops)) if stops else 0.0


def _edge_dist(frames, ctx, i):
    f = _inside(frames)
    if not len(f):
        return math.nan
    r = f.iloc[i]
    return ctx["boundary"].exterior.distance(Point(r["position_x"], r["position_y"]))


@feature("enters_site", scale="track")
def enters_site(frames, ctx):
    """First observed point lies within 1.5 m of the study-area boundary"""
    d = _edge_dist(frames, ctx, 0)
    return math.nan if math.isnan(d) else bool(d <= EDGE_DIST_M)


@feature("exits_site", scale="track")
def exits_site(frames, ctx):
    """Last observed point lies within 1.5 m of the study-area boundary"""
    d = _edge_dist(frames, ctx, -1)
    return math.nan if math.isnan(d) else bool(d <= EDGE_DIST_M)


@feature("hip_angle_median", scale="track")
def hip_angle_median(frames, ctx):
    """Median shoulder-hip-knee angle (mean of left and right, confident keypoints only); ~180 = upright

    Measured in image pixels: a 2D angle in the image is distorted by viewpoint
    (a camera looking down foreshortens the torso and thighs)."""
    return _pose_median(_inside(frames)["hip_angle"])


@feature("torso_heading_alignment", scale="track", experimental=True)
def torso_heading_alignment(frames, ctx):
    """Median angle between torso facing (shoulder and hip lines; left/right keypoint order gives front vs back) and direction of travel; head direction ignored

    EXPERIMENTAL. On the ground plane: shoulders projected from 1.4 m and hips from 0.9 m
    (project_at_height), facing = normal to their averaged left→right line. Frames where
    shoulder width is under MIN_SHOULDER_PX pixels, or displacement over SPEED_WINDOW_S is
    under MIN_TRAVEL_M, are left out. NaN without a camera model."""
    return _pose_median(_inside(frames)["torso_offset"])


@feature("route_similarity", scale="track")
def route_similarity(frames, ctx):
    """Similarity of the path to the nearest reviewed Traveling_Through route cluster"""
    return not_available("route_similarity", "Needs reviewed Traveling_Through route clusters, which don't exist yet.")


@feature("initial_cue", scale="track")
def initial_cue(frames, ctx):
    """Behavior label Zach gives a track in the first frame; reusable by any behavior"""
    return not_available("initial_cue", "Manual label; no cue file exists yet.")


@feature("mobility_device", scale="track")
def mobility_device(frames, ctx):
    """Device attached to the person: none / wheelchair / bicycle / scooter"""
    return not_available("mobility_device", "Needs an object detector trained for wheelchairs and scooters.")


# ================= window scale (04 slices windows of each rule's window_s) =================
@feature("hip_angle_window", scale="window")
def hip_angle_window(frames, ctx):
    """Median shoulder-hip-knee angle in the window (mean of left and right, confident keypoints only); ~180 = upright

    Image pixels, so distorted by viewpoint (see hip_angle_median)."""
    return _nanmedian(frames["hip_angle"])


@feature("folded_leg_count", scale="window")
def folded_leg_count(frames, ctx):
    """Number of legs (0-2) whose median hip-knee-ankle angle is under 130 degrees

    A leg with no confident hip, knee and ankle in the window doesn't count either way;
    NaN if neither leg is visible."""
    medians = [_nanmedian(frames["knee_angle_l"]), _nanmedian(frames["knee_angle_r"])]
    seen = [m for m in medians if not math.isnan(m)]
    if not seen:
        return math.nan
    return sum(m < FOLDED_KNEE_DEG for m in seen)


@feature("height_ratio_to_standing", scale="window")
def height_ratio_to_standing(frames, ctx):
    """Current skeleton height divided by the person's own earlier standing height, corrected for distance to camera

    Head height (m, nose or eyes/ears above the cascade ground point, through the camera
    model, so distance is corrected) as the window's median, divided by the person's
    standing height from before the window (median over earlier frames with hip angle
    >= 160 and visible ankles, at least 3). NaN without either."""
    if not len(frames):
        return math.nan
    ref = frames["standing_ref"].iloc[0]
    h = _nanmedian(frames["head_h"])
    return h / ref if ref > 0 else math.nan


@feature("support_contact", scale="window")
def support_contact(frames, ctx):
    """Whether the person rests weight on something: none / object / surface"""
    return not_available("support_contact", "Needs object detection and a site-surfaces layer.")


# ================= episode scale (episodes are built in 04 from each rule) =================
@feature("posture_duration", scale="episode")
def posture_duration(frames, ctx):
    """Length of a continuous episode meeting the behavior's required conditions; recorded as output, no cap

    t_last - t_first + 1/fps, as for stops."""
    return _duration(frames["t_s"].to_numpy(), ctx["fps"]) if len(frames) else math.nan


def _meets_hip(a, cond):
    """True where hip angles meet a rule's hip_angle_window condition {op, value}."""
    op, v = cond["op"], cond["value"]
    if op == "between":
        return (a >= v[0]) & (a <= v[1])
    if op in (">", ">="):
        return a >= v
    if op in ("<", "<="):
        return a <= v
    raise ValueError(op)


@feature("posture_hold_ratio", scale="episode")
def posture_hold_ratio(frames, ctx):
    """Share of episode frames meeting the behavior's hip-angle condition

    ctx["hip_condition"] is the rule's hip_angle_window condition (op, value). Frames
    without a confident hip angle are left out of the share; NaN if none have one."""
    a = frames["hip_angle"].dropna()
    if not len(a):
        return math.nan
    return float(_meets_hip(a, ctx["hip_condition"]).mean())


@feature("episode_displacement", scale="episode", experimental=True)
def episode_displacement(frames, ctx):
    """Max distance from the episode's start position, measured from the body (hip midpoint projected to ground), not the box bottom

    Hip midpoint projected to the ground from an assumed hip height (seated 0.5 m when the
    rule's hip condition tops out below SEATED_HIP_MAX_DEG, else standing 0.9 m), over the
    episode's frames that meet the hip condition, smoothed like the track (rolling median
    of SMOOTH_N). Start = the first such frame. NaN with fewer than 2 such frames.

    TABLED (Zach, 2026-11-15): the max drifts past 0.6 m on long standing stops (WILDTRACK
    track 147: 0.96 m over 125 s). Kept as is until more footage settles the definition."""
    cond = ctx["hip_condition"]
    top = cond["value"][1] if cond["op"] == "between" else (cond["value"] if cond["op"] in ("<", "<=") else math.inf)
    which = "seat" if top < SEATED_HIP_MAX_DEG else "stand"
    f = frames[_meets_hip(frames["hip_angle"], cond)]
    p = f[[f"hip_gx_{which}", f"hip_gy_{which}"]].dropna()
    if len(p) < 2:
        return math.nan
    p = p.rolling(SMOOTH_N, center=True, min_periods=1).median().to_numpy()
    return float(np.hypot(*(p - p[0]).T).max())


@feature("seat_context", scale="episode")
def seat_context(frames, ctx):
    """What is under the person: furniture / improvised / ground / none / unknown"""
    return not_available("seat_context", "Needs object detection and a sit-able surfaces layer.")


# ================= segment scale =================
@feature("dwell_radius", scale="segment")
def dwell_radius(frames, ctx):
    """How far a person roams from their own central point over a longer span; the 'in one place' cue for higher behaviors (e.g. Gathering)"""
    return not_available("dwell_radius", "'Segment' and 'longer span' aren't defined yet; registered for Gathering later.")
