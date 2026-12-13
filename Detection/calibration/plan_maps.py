"""Plan maps: one shared base drawing for every map of a camera position (unnumbered helper).

All maps of one camera use the same extent (scene_extent), grid, palette and legend place, so
they line up when laid side by side:

    map 1  Scene     3.0 / 3.1  homography/scene.png              frame with the ground grid + plan
    map 2  People    4.1        checks/<clip_id>/people_plan.png  every detection's foot point
    map 3  Movement  4.1        checks/<clip_id>/tracks_plan.png  tracks, jumps, stitch joins
    map 4  Behavior  8.1        (draw_behavior, from 8.0's tables)

Every map also shows the site's elements when Data/Sites/<site>/site_elements.geojson exists (3.3):
outline, light fill by type, name.

Use:
    import plan_maps as pm
    calib, sa = pm.load_calibration(CAMERA, SITE), pm.load_study_area_ground(cfg)
    ext = pm.scene_extent(calib, sa)
    fig, ax = plt.subplots(); pm.draw_base(ax, calib, sa, extent=ext)

Reads only saved files (calibration_master.json, study_area_*.json/geojson,
homography/reference_frame.png); never fits anything. homography_utils.draw_site_plan (plan.png)
is left as it is; this module draws the same things in a shared style.
"""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import matplotlib

if not any(m in sys.modules for m in ("ipykernel", "matplotlib_inline")):
    matplotlib.use("Agg")  # scripts write files; in a notebook keep its inline backend, or no map is shown
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_calibration, load_config  # noqa: E402,F401
import homography_utils as hu  # noqa: E402

MAX_RANGE = 30.0  # camera view drawn up to this distance (m)
GRID = 1.0  # plan grid (m)
STYLE = {  # as in plan.png
    "bg": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df",
    "view": "#2a78d6", "area": "#eb6834", "point": "#e34948", "outside": "#b5b4b0",
    "jump": "#c62828", "short": "#9e9d99",
}
ELEMENT_COLOR = {  # site elements (3.3): light fill + outline by type
    "bench": "#8c6d46", "table": "#b07aa1", "planter": "#59a14f", "path": "#8f8f8a",
    "entrance": "#d1495b", "zone": "#4e79a7", "other": "#a39d97",
}
# legend bottom-left, just under the plan so it never covers the camera or the people
LEGEND = dict(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, fontsize=8, frameon=False)


# ------------------------------ inputs ------------------------------
def load_study_area_ground(cfg):
    """Study area polygon in meters (shapely), from <camera>/study_area_ground.geojson; None if missing."""
    from shapely.geometry import shape

    p = cfg["calib_dir"] / "study_area_ground.geojson"
    return shape(json.load(open(p))["features"][0]["geometry"]) if p.exists() else None


def site_elements_path(calib):
    """Data/Sites/<site>/site_elements.geojson for this bundle's site (the bundle sits in <site>/<camera>/)."""
    p = calib.get("path")
    return Path(p).parents[1] / "site_elements.geojson" if p else None


def load_site_elements(path):
    """[(properties, shapely geometry)] from a site_elements.geojson; [] if there is none."""
    from shapely.geometry import shape

    if path is None or not Path(path).exists():
        return []
    return [(f["properties"], shape(f["geometry"])) for f in json.load(open(path))["features"]]


def draw_site_elements(ax, elements, zorder=3):
    """Outline, light fill by type and name label for each site element (lines: a thicker stroke)."""
    label = "site elements (3.3)"
    for p, g in elements:
        col = ELEMENT_COLOR.get(p.get("type"), ELEMENT_COLOR["other"])
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon":
                xy = np.array(part.exterior.coords)
                ax.fill(xy[:, 0], xy[:, 1], color=col, alpha=0.18, lw=0, zorder=zorder)
                ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.2, zorder=zorder, label=label)
            else:
                xy = np.array(part.coords)
                ax.plot(xy[:, 0], xy[:, 1], color=col, lw=2.2, alpha=0.8, zorder=zorder, label=label)
            label = None  # one legend entry for all of them
        poly = g.geom_type.endswith("Polygon")
        c = g.representative_point() if poly else g.interpolate(0.5, normalized=True)
        ax.annotate(p.get("name", ""), (c.x, c.y), xytext=(0, 0 if poly else 4), textcoords="offset points", fontsize=7,
                    color=STYLE["ink2"], ha="center", va="center" if poly else "bottom", zorder=zorder + 2)


def load_study_area_px(cfg):
    p = cfg["calib_dir"] / "study_area_px.json"
    return json.load(open(p)) if p.exists() else None


def bundle_points(calib):
    """{name: (x, y)} ground positions of the reference points stored in the bundle."""
    return {n: np.asarray(p["ground_xy_m"], float) for n, p in (calib.get("points") or {}).items()
            if p.get("ground_xy_m") is not None}


def bundle_measurements(calib):
    """[(a, b, measured_m)] tape measurements stored in the bundle."""
    return [(m["a"], m["b"], m["measured_m"]) for m in calib.get("measurement_residuals_m") or []]


# ------------------------------ geometry ------------------------------
def _cam_fwd(calib, frame_size=None):
    cam = np.asarray(calib["camera_xyz_m"][:2], float)
    w, h = frame_size or calib["fitted_image_size"]
    ref = hu.apply_homography([[w / 2, h - 1]], calib, (w, h))[0]  # ground under the frame's bottom centre
    return cam, ref - cam


def view_polygon(calib, max_range=MAX_RANGE, frame_size=None):
    """What the camera sees on the ground, up to max_range m (shapely Polygon), or None."""
    from scipy.spatial import ConvexHull
    from shapely.geometry import Point, Polygon

    cam, fwd = _cam_fwd(calib, frame_size)
    w, h = frame_size or calib["fitted_image_size"]
    us, vs = np.meshgrid(np.linspace(0, w - 1, 60), np.linspace(0, h - 1, 60))
    g = hu.apply_homography(np.column_stack([us.ravel(), vs.ravel()]), calib, (w, h))
    ok = np.isfinite(g).all(axis=1) & (np.hypot(*(g - cam).T) < max_range) & (((g - cam) @ fwd) > 0)
    if ok.sum() < 4:
        return None
    pts = g[ok]
    return Polygon(pts[ConvexHull(pts).vertices]).intersection(Point(*cam).buffer(max_range, 128))


def _clip_to_range(poly, calib, max_range=MAX_RANGE):
    from shapely.geometry import Point

    if poly is None or poly.is_empty:
        return None
    cam = np.asarray(calib["camera_xyz_m"][:2], float)
    c = poly.intersection(Point(*cam).buffer(max_range, 128))
    return None if c.is_empty else c


def scene_extent(calib, study_area_ground, margin=2.0):
    """(xmin, xmax, ymin, ymax) shared by every map of this camera position: the study area +
    the camera position (+ the camera's view up to 30 m when there is no study area), plus margin."""
    cam = np.asarray(calib["camera_xyz_m"][:2], float)
    shp = _clip_to_range(study_area_ground, calib) if study_area_ground is not None else view_polygon(calib)
    xs, ys = [cam[0]], [cam[1]]
    if shp is not None:
        x0, y0, x1, y1 = shp.bounds
        xs += [x0, x1]
        ys += [y0, y1]
    return (min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin)


# ------------------------------ base map ------------------------------
def draw_base(ax, calib, study_area_ground=None, points=None, measurements=None, show_view=True,
              extent=None, title=None, show_elements=True):
    """1 m grid, camera view (<= 30 m), study area outline, site elements (3.3's site_elements.geojson,
    when it exists and show_elements), camera marker with height and facing arrow, optional reference points ({name: (x, y)}) and tape measurements ([(a, b, m)]),
    axis note (origin, axes, georeference), equal aspect, legend bottom-left. Returns the extent."""
    S = STYLE
    ext = extent or scene_extent(calib, study_area_ground)
    ax.set_facecolor(S["bg"])
    cam, fwd = _cam_fwd(calib)
    if show_view:
        v = view_polygon(calib)
        for k, g in enumerate(getattr(v, "geoms", [v]) if v is not None else []):
            xy = np.array(g.exterior.coords)
            ax.fill(xy[:, 0], xy[:, 1], color=S["view"], alpha=0.07, lw=0,
                    label=f"camera view (≤{MAX_RANGE:.0f} m)" if k == 0 else None)
    sa = _clip_to_range(study_area_ground, calib) if study_area_ground is not None else None
    for k, g in enumerate(getattr(sa, "geoms", [sa]) if sa is not None else []):
        xy = np.array(g.exterior.coords)
        ax.plot(xy[:, 0], xy[:, 1], color=S["area"], lw=2, zorder=4, label="study area" if k == 0 else None)
    if show_elements:
        draw_site_elements(ax, load_site_elements(site_elements_path(calib)))
    if points:
        for a, b, d in measurements or []:
            if a in points and b in points:
                pa, pb = np.asarray(points[a]), np.asarray(points[b])
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=S["ink2"], lw=0.8, ls="--", zorder=5)
                ax.annotate(f"{d:g} m", (pa + pb) / 2, fontsize=7, color=S["ink2"], ha="center", zorder=5)
        P = np.array(list(points.values()), float)
        ax.scatter(P[:, 0], P[:, 1], s=28, color=S["point"], zorder=6, label="reference points")
        for n, q in points.items():
            ax.annotate(n, q, xytext=(4, 4), textcoords="offset points", fontsize=9, fontweight="bold", zorder=6)
    ax.scatter(*cam, marker="^", s=160, color=S["ink"], zorder=7, label=f"camera ({calib['camera_xyz_m'][2]:.2f} m high)")
    ax.annotate("", xy=cam + fwd / np.linalg.norm(fwd) * 3, xytext=cam,
                arrowprops=dict(arrowstyle="->", color=S["ink2"], lw=1.2), zorder=7)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks(np.arange(np.floor(ext[0]), ext[1], GRID), minor=True)
    ax.set_yticks(np.arange(np.floor(ext[2]), ext[3], GRID), minor=True)
    ax.grid(which="minor", color=S["grid"], lw=0.5)
    ax.grid(which="major", color=S["grid"], lw=0.9)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(S["grid"])
    ax.tick_params(colors=S["ink2"], labelsize=8)
    note = calib.get("crs_note") or calib.get("crs", "")
    if calib.get("crs") == "local" and "georeference" not in note.lower():
        note += ". Georeference later."
    ax.set_xlabel(f"x (m)   [{note}]", fontsize=8, color=S["ink2"])
    ax.set_ylabel("y (m)", fontsize=8, color=S["ink2"])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=S["ink"])
    return ext


def new_figure(n_panels=1, panel_in=8.0):
    fig, axes = plt.subplots(1, n_panels, figsize=(panel_in * n_panels, panel_in))
    fig.patch.set_facecolor(STYLE["bg"])
    return fig, np.atleast_1d(axes)


def save(fig, out, dpi=150):
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close(fig)
    return out


# ------------------------------ map 1: scene ------------------------------
def draw_frame_panel(ax, img_und, calib, extent, points_px=None, study_area_px=None):
    """The undistorted reference frame with the 1 m ground grid (inside extent) projected onto it,
    the picked points and the study area: what the homography does, shown on the image."""
    S = STYLE
    ax.imshow(img_und[:, :, ::-1])
    h, w = img_und.shape[:2]
    Hinv = np.linalg.inv(calib["H"])
    cam, fwd = _cam_fwd(calib)
    for ln in hu.grid_lines(extent[0], extent[1], extent[2], extent[3], GRID, n=80):
        ln = ln[((ln - cam) @ fwd) > 0.5]  # in front of the camera only
        if len(ln) < 2:
            continue
        hom = np.column_stack([ln, np.ones(len(ln))]) @ Hinv.T
        ok = hom[:, 2] > 0 if np.mean(hom[:, 2]) > 0 else hom[:, 2] < 0
        p = hom[ok, :2] / hom[ok, 2:3]
        if len(p) > 1:
            ax.plot(p[:, 0], p[:, 1], color="white", lw=0.6, alpha=0.6)
    if study_area_px is not None and calib.get("lens", {}).get("D") is not None:
        poly = np.array(study_area_px["polygon"], float)
        sw, sh = study_area_px["frame_size"]
        fw, fh = calib["fitted_image_size"]
        dense = np.vstack([np.linspace(poly[k], poly[(k + 1) % len(poly)], 40) for k in range(len(poly))])
        und = hu.undistort_points(dense * [fw / sw, fh / sh], calib["lens"])
        und = np.vstack([und, und[:1]])
        ax.plot(und[:, 0], und[:, 1], color=S["area"], lw=2, label="study area")
    if points_px:
        P = np.array(list(points_px.values()), float)
        ax.scatter(P[:, 0], P[:, 1], s=22, color=S["point"], edgecolor="white", lw=0.6, zorder=5, label="reference points")
        for n, q in points_px.items():
            ax.annotate(n, q, xytext=(5, -5), textcoords="offset points", fontsize=8, fontweight="bold", color="white")
    ax.plot([], [], color="white", lw=0.8, label=f"{GRID:g} m ground grid")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    leg = ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor="#333333", edgecolor="#333333", framealpha=0.85)
    for t in leg.get_texts():
        t.set_color("white")


def write_scene(site, camera, out=None):
    """Map 1: homography/scene.png. Left: undistorted reference frame + projected 1 m grid, picked
    points, study area. Right: the plan (draw_base) with points and measurements, no people.
    Returns the path, or None without a calibration bundle."""
    import cv2

    cfg = load_config(site, camera)
    if not (cfg["calib_dir"] / "calibration_master.json").exists():
        return None
    calib = load_calibration(camera, site)
    sa_g, sa_px = load_study_area_ground(cfg), load_study_area_px(cfg)
    ext = scene_extent(calib, sa_g)
    pts = bundle_points(calib)
    pts_px = {n: p["pixel"] for n, p in (calib.get("points") or {}).items() if p.get("pixel") is not None}
    ref_name = "reference_frame.png"
    pj = cfg["homography_dir"] / "homo_pick_points.json"
    if pj.exists():
        ref_name = json.load(open(pj)).get("reference_frame", ref_name)
    img = cv2.imread(str(cfg["homography_dir"] / ref_name))
    title = f"{site} / {camera}: calibration v{calib.get('version')} ({calib.get('status')})"
    if img is not None:
        fw, fh = calib["fitted_image_size"]
        fig = plt.figure(figsize=(15, 6.2))
        fig.patch.set_facecolor(STYLE["bg"])
        gs = fig.add_gridspec(1, 2, width_ratios=[fw / fh * 1.15, 1], wspace=0.08)
        ax_img, ax_plan = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        draw_frame_panel(ax_img, img, calib, ext, pts_px, sa_px)
        ax_img.set_title("Reference frame (undistorted) with the ground grid", loc="left", fontsize=10, color=STYLE["ink"])
    else:
        fig, (ax_plan,) = new_figure(1)
    draw_base(ax_plan, calib, sa_g, pts, bundle_measurements(calib), extent=ext)
    ax_plan.set_title("Plan: camera, view, study area, points (no people)", loc="left", fontsize=10, color=STYLE["ink"])
    ax_plan.legend(**LEGEND)
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold", color=STYLE["ink"])
    return save(fig, out or cfg["homography_dir"] / "scene.png")


# ------------------------------ map 4: behavior (8.0, placeholder) ------------------------------
def draw_behavior(ax, behavior_name, results, behavior_dir, calib=None, study_area_ground=None, extent=None):
    """Map 4 hook for 8.0 (not built yet). Draws draw_base (when calib is given), then:
    - if Behaviors/<Name>/map.py exists and defines draw(ax, results), calls it on top;
    - otherwise each person's position (results: columns position_x, position_y, confidence 0-1)
      coloured by confidence."""
    if calib is not None:
        draw_base(ax, calib, study_area_ground, extent=extent, title=behavior_name)
    hook = Path(behavior_dir) / "map.py"
    if hook.exists():
        spec = importlib.util.spec_from_file_location(f"behavior_map_{behavior_name}", hook)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "draw"):
            return mod.draw(ax, results)
    sc = ax.scatter(results["position_x"], results["position_y"], c=results["confidence"], cmap="Blues",
                    vmin=0, vmax=1, s=10, zorder=6)
    plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label=f"{behavior_name} confidence")
    return sc
