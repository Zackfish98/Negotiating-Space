"""One function per feature in features.csv, registered by name and scale.

Each feature function takes `frames` (one track's rows, already passed through
measure_frames, sorted by frame) and `ctx` (a dict: fps, boundary, and for episode
features the rule's condition) and returns a value or NaN. Body measurements in
meters (torso facing, head height, hip position) need the camera model and the
ground points from body_geometry.ground_points; without them they stay NaN.

    from feature_registry import REGISTRY, measure_frames
    f = REGISTRY["speed_median"]
    value = f["fn"](frames, ctx)

Scales follow features.csv: track (whole track), window (a slice of a track's frames; 7.1
picks window_s per rule), episode (merged windows that meet a rule; built in 7.1), segment (a
stretch of one track bounded by episodes or track ends, e.g. the approach before an episode or
the stretch after it; built in 7.3). Track-scale functions also run on a segment's frames.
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
# window features that have a per-frame column (measure_frames): a rule's posture condition is
# tested frame by frame on these (posture_hold_ratio, episode_displacement)
FRAME_COLUMN = {"hip_angle_window": "hip_angle", "leg_tilt_window": "leg_tilt", "torso_tilt_window": "torso_tilt"}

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
    torso_offset (deg), facing_x/y (unit vector), head_h (m), shoulder_h (m), standing_ref (m), hip_gx/gy_stand and _seat (m),
    leg_tilt / torso_tilt (deg, 0-90: ankle midpoint -> hip midpoint, hip midpoint -> shoulder midpoint,
    against true vertical at that spot; see _tilts)."""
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

    for c in ("torso_offset", "facing_x", "facing_y", "head_h", "shoulder_h", "standing_ref", "hip_gx_stand", "hip_gy_stand",
              "hip_gx_seat", "hip_gy_seat", "leg_tilt", "torso_tilt"):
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
        # shoulder height (m): shoulder midpoint above the ground point, as head_h (bg.mid: the
        # confident shoulder alone if only one is confident, as head_pixels does for eyes / ears)
        f["shoulder_h"] = cam.point_height(bg.mid(ls, rs), f[["position_x", "position_y"]].to_numpy(dtype=float))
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

    # leg and torso tilt against true vertical (bg.mid: one side alone if only one is confident)
    ankle, shoulder = bg.mid(la, ra), bg.mid(ls, rs)
    f["leg_tilt"] = _tilts(cam, ankle, hip)
    f["torso_tilt"] = _tilts(cam, hip, shoulder)
    return f


def _tilts(cam, low, high):
    """Angle (deg, 0-90) between each segment low -> high (pixels, N x 2) and true vertical through
    its lower point; NaN where either end is missing.

    Points are undistorted first (cam._undistort when the camera has one: the frame_size ->
    fitted_size rescale and the lens). Vertical lines in the world meet at the vertical vanishing
    point v = K @ R[:, 2] (the image of the world's z direction), so the vertical through pixel p
    is the line p -> v (direction v[:2] when v is at infinity, |v[2]| ~ 0). The tilt is the
    undirected acute angle, so leaning toward either side reads the same."""
    und = getattr(cam, "_undistort", None)
    a = und(low) if und else np.asarray(low, float).reshape(-1, 2)
    b = und(high) if und else np.asarray(high, float).reshape(-1, 2)
    v = cam.K @ cam.R[:, 2]
    if abs(v[2]) < 1e-9 * max(1.0, np.abs(v[:2]).max()):
        w = np.broadcast_to(v[:2], a.shape)
    else:
        w = v[:2] / v[2] - a
    u = b - a
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.abs((u * w).sum(1)) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
        return np.degrees(np.arccos(np.clip(cos, 0, 1)))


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
    """Straight-line distance first to last point divided by path length walked, inside the study area

    Only frames with a ground position count (sx / sy known); a gap is bridged by the straight line
    between the positions on either side. (Before 2026-12-13 one frame without a position made the
    whole value NaN: 36% of cam01c's evaluated Traveling Through results.) NaN with fewer than 2
    positions or no distance walked."""
    f = _inside(frames)
    p = f[["sx", "sy"]].to_numpy(dtype=float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 2:
        return math.nan
    walked = np.hypot(*np.diff(p, axis=0).T).sum()
    if walked == 0:
        return math.nan
    return float(np.hypot(*(p[-1] - p[0])) / walked)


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
    """Similarity of the path to traveler routes from the camera position's route map (7.2, built from Traveling Through tracks at >= 0.8 confidence computed without the route signal); a degree 0-1 (changed 2026-12-11, approved by Zach)

    ctx["route_map"] is a route_map.RouteMap (7.2). Works on a whole track or any slice of one
    (an approach or an after-segment). 5.0 and 7.1 have no route map in ctx, so it stays unknown
    there and the map can't feed on itself; 7.3 loads it."""
    rm = ctx.get("route_map")
    if rm is None:
        return not_available("route_similarity", "No route map in this step (built by Naming_Behaviors/7.2, read in 7.3).")
    return rm.similarity(_inside(frames))


@feature("initial_cue", scale="track")
def initial_cue(frames, ctx):
    """Behavior label Zach gives a track in the first frame; reusable by any behavior"""
    return not_available("initial_cue", "Manual label; no cue file exists yet.")


@feature("mobility_device", scale="track")
def mobility_device(frames, ctx):
    """Device attached to the person: none / wheelchair / bicycle / scooter"""
    return not_available("mobility_device", "Needs an object detector trained for wheelchairs and scooters.")


# ================= window scale (7.1 slices windows of each rule's window_s) =================
@feature("hip_angle_window", scale="window")
def hip_angle_window(frames, ctx):
    """Median shoulder-hip-knee angle in the window (mean of left and right, confident keypoints only); ~180 = upright

    Image pixels, so distorted by viewpoint (see hip_angle_median)."""
    return _nanmedian(frames["hip_angle"])


@feature("leg_tilt_window", scale="window")
def leg_tilt_window(frames, ctx):
    """Window median angle between the line from the ankle midpoint to the hip midpoint and true vertical at that spot (through the camera model); confident keypoints only

    Median of the frame column leg_tilt (measure_frames, _tilts) over frames where it is known;
    NaN if none (or without a camera model)."""
    return _nanmedian(frames["leg_tilt"]) if "leg_tilt" in frames else math.nan


@feature("torso_tilt_window", scale="window")
def torso_tilt_window(frames, ctx):
    """Window median angle between the line from the hip midpoint to the shoulder midpoint and true vertical at that spot (through the camera model); confident keypoints only

    Median of the frame column torso_tilt (measure_frames, _tilts) over frames where it is known;
    NaN if none (or without a camera model)."""
    return _nanmedian(frames["torso_tilt"]) if "torso_tilt" in frames else math.nan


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


@feature("shoulder_height_ratio_local", scale="window")
def shoulder_height_ratio_local(frames, ctx):
    """Window median shoulder height (m, shoulder midpoint above the person's ground point, through the camera model) divided by the typical shoulder height of upright people (hip angle >= 160, ankle visible) at that spot, from the camera position's height map (radius widens until enough people); NaN without a map

    ctx["height_map"] is a height_map.HeightMap (built by 7.0). The spot is the window's median
    position_x/y; the reference is looked up there."""
    hm = ctx.get("height_map")
    if hm is None:
        return not_available("shoulder_height_ratio_local", "No height map for this camera position: run Naming_Behaviors/7.0_assemble_day_and_references.py.")
    if not len(frames) or "shoulder_h" not in frames:
        return math.nan
    h = _nanmedian(frames["shoulder_h"])
    ref = hm.lookup(_nanmedian(frames["position_x"]), _nanmedian(frames["position_y"]))[0]
    return h / ref if ref > 0 and not math.isnan(h) else math.nan


@feature("visible_leg_count", scale="window")
def visible_leg_count(frames, ctx):
    """Number of legs (0-2) with confident hip, knee and ankle in at least half the window's frames

    A leg's knee angle (hip-knee-ankle) exists only where all three are confident."""
    if not len(frames):
        return math.nan
    n = len(frames)
    return sum(int(frames[c].notna().sum() >= 0.5 * n) for c in ("knee_angle_l", "knee_angle_r"))


@feature("support_contact", scale="window")
def support_contact(frames, ctx):
    """Whether the person rests weight on something: none / object / surface"""
    return not_available("support_contact", "Needs object detection and a site-surfaces layer.")


# ================= episode scale (episodes are built in 7.1 from each rule) =================
@feature("posture_duration", scale="episode")
def posture_duration(frames, ctx):
    """Length of a continuous episode meeting the behavior's required conditions; recorded as output, no cap

    t_last - t_first + 1/fps, as for stops."""
    return _duration(frames["t_s"].to_numpy(), ctx["fps"]) if len(frames) else math.nan


def _meets_hip(a, cond):
    """True where values meet a condition {op, value} (no tolerance): a posture condition's feature
    (hip angle, tilt), or the hip condition's fallback on the shoulder ratio. NaN never meets."""
    op, v = cond["op"], cond["value"]
    if op == "between":
        return (a >= v[0]) & (a <= v[1])
    if op in (">", ">="):
        return a >= v
    if op in ("<", "<="):
        return a <= v
    raise ValueError(op)


def _posture_condition(ctx):
    """The behavior's posture condition: ctx["posture_condition"] (a rule condition: one feature in
    FRAME_COLUMN, or an any_of / all_of group of them), else ctx["hip_condition"] {op, value}
    (older callers) as a hip_angle_window condition."""
    pc = ctx.get("posture_condition")
    return pc if pc is not None else dict(ctx["hip_condition"], feature="hip_angle_window")


def _is_hip(cond):
    return cond.get("feature") == "hip_angle_window"


def _cond_holds(frames, c):
    """(holds, known) per frame for one condition or group (no tolerance). any_of: holds if any
    member holds, known if any is known; all_of: holds if all hold, known if all are known."""
    if "feature" in c:
        col = FRAME_COLUMN[c["feature"]]
        a = frames[col].to_numpy(float) if col in frames else np.full(len(frames), np.nan)
        known = ~np.isnan(a)
        return np.asarray(_meets_hip(pd.Series(a), c), bool) & known, known
    kind = "any_of" if "any_of" in c else "all_of"
    parts = [_cond_holds(frames, m) for m in c[kind]]
    H = np.array([h for h, _ in parts]).reshape(len(parts), len(frames))
    K = np.array([k for _, k in parts]).reshape(len(parts), len(frames))
    return (H.any(0), K.any(0)) if kind == "any_of" else (H.all(0), K.all(0))


def _holds(frames, ctx):
    """(holds, known) per frame. A frame holds the posture if its per-frame values (FRAME_COLUMN)
    meet the behavior's posture condition (_posture_condition). When that is the hip_angle_window
    condition and a frame's hip angle is unknown, the frame holds if its shoulder ratio
    (shoulder_h / the height map's reference at its position) meets the rule's fallback condition
    (ctx["fallback_condition"], ctx["height_map"]; skipped if either is missing). known = the
    frame has the values the condition needs or, for the fallback, a shoulder ratio."""
    pc = _posture_condition(ctx)
    holds, known = _cond_holds(frames, pc)
    fb, hm = ctx.get("fallback_condition"), ctx.get("height_map")
    if _is_hip(pc) and fb is not None and hm is not None and "shoulder_h" in frames and len(frames):
        r = hm.frame_ratios(frames)
        use = ~known & ~np.isnan(r)
        holds[use] = np.asarray(_meets_hip(pd.Series(r[use]), fb), bool)
        known = known | use
    return holds, known


@feature("posture_hold_ratio", scale="episode")
def posture_hold_ratio(frames, ctx):
    """Share of episode frames meeting the behavior's posture condition

    ctx["posture_condition"] is the behavior's posture condition (its hip_angle_window condition,
    or a tilt condition / any_of / all_of group; see _holds); older callers pass ctx["hip_condition"]
    (op, value). Where a frame's hip angle is unknown and the hip condition has a fallback
    (ctx["fallback_condition"], with the height map in ctx), the frame's shoulder ratio is tested
    against the fallback instead. Frames with neither are left out of the share; NaN if none have one."""
    if not len(frames):
        return math.nan
    holds, known = _holds(frames, ctx)
    return float(holds[known].mean()) if known.any() else math.nan


@feature("episode_displacement", scale="episode", experimental=True)
def episode_displacement(frames, ctx):
    """Max distance from the episode's start position, measured from the body (hip midpoint projected to ground), not the box bottom

    Hip midpoint projected to the ground from an assumed hip height (seated 0.5 m when the
    behavior's posture condition is a hip_angle_window condition topping out below
    SEATED_HIP_MAX_DEG, else standing 0.9 m), over the episode's frames that hold the behavior's
    posture condition (_holds; with the shoulder-ratio fallback where the hip angle is unknown), smoothed like the track (rolling median of
    SMOOTH_N). Where a holding frame's hips aren't visible, the track's ground position
    (position_x/y) stands in; episode_displacement_source says which were used. Start = the
    first holding frame. NaN with fewer than 2 such frames.

    TABLED (Zach, 2026-11-15): the max drifts past 0.6 m on long standing stops (WILDTRACK
    track 147: 0.96 m over 125 s). Kept as is until more footage settles the definition."""
    p, _ = _displacement_points(frames, ctx)
    if len(p) < 2:
        return math.nan
    p = pd.DataFrame(p).rolling(SMOOTH_N, center=True, min_periods=1).median().to_numpy()
    return float(np.hypot(*(p - p[0]).T).max())


def _displacement_points(frames, ctx):
    cond = _posture_condition(ctx)
    which = "stand"
    if _is_hip(cond):
        top = cond["value"][1] if cond["op"] == "between" else (cond["value"] if cond["op"] in ("<", "<=") else math.inf)
        which = "seat" if top < SEATED_HIP_MAX_DEG else "stand"
    if not len(frames):
        return np.empty((0, 2)), np.array([], object)
    holds, _ = _holds(frames, ctx)
    f = frames[holds]
    hip = f[[f"hip_gx_{which}", f"hip_gy_{which}"]].to_numpy(float)
    gnd = f[["position_x", "position_y"]].to_numpy(float)
    use_hip = ~np.isnan(hip).any(1)
    p = np.where(use_hip[:, None], hip, gnd)
    src = np.where(use_hip, "hip", "ground")
    ok = ~np.isnan(p).any(1)
    return p[ok], src[ok]


def episode_displacement_source(frames, ctx):
    """Which positions episode_displacement used: "hip", "ground", "mixed" or "none"."""
    _, src = _displacement_points(frames, ctx)
    kinds = set(src.tolist())
    return "none" if not kinds else (kinds.pop() if len(kinds) == 1 else "mixed")


@feature("seat_context", scale="episode")
def seat_context(frames, ctx):
    """What is under the person: furniture / improvised / ground / none / unknown"""
    return not_available("seat_context", "Needs object detection and a sit-able surfaces layer.")


# ================= segment scale =================
@feature("dwell_radius", scale="segment")
def dwell_radius(frames, ctx):
    """How far a person roams from their own central point over a longer span; the 'in one place' cue for higher behaviors (e.g. Gathering)"""
    return not_available("dwell_radius", "'Segment' and 'longer span' aren't defined yet; registered for Gathering later.")
