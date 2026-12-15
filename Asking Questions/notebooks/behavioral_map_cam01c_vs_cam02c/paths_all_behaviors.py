"""Paths GIF with every behavior (behavioral-map style): output 5 of behavioral_map_cam01c_vs_cam02c.ipynb (walking + Traveling Through
lines) with each stationary behavior's episodes drawn on top as dots for every window. Same SETTINGS and strict
selection as the notebook; bmap_time.py is not changed (draw_paths_panel is wrapped here only).

Episodes are drawn if they overlap the window, inside the camera's detectable area; the ones that overlap the newest
STEP_MIN minutes get a dark ring (same "newest" idea as the lines).
Run from anywhere inside the repo:  python3 paths_all_behaviors.py
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import bmap_time as bt

# ---- the notebook's SETTINGS (cell 3), unchanged
S = dict(SITE="nycmancolumbuspark", CAMERAS=["cam01c", "cam02c"], BASE_CAMERA="cam01c",
         BEHAVIORS=["sitting", "standing", "traveling_through"], STATUSES=["evaluated"], MIN_CONFIDENCE=0.5,
         COUNTED_ONLY=True, INCLUDE_IMAGE_ONLY=False, INCLUDE_CENSORED=True, RULE_VERSIONS="latest",
         TIME_MATCH="span", WINDOW_MIN=30, STEP_MIN=2, N_BLOCKS=3, BLOCKS_OVERRIDE=None, THIN_SHARE=0.5,
         JOIN_GAP_S=120, TT_PATH_MIN_CONF=0.8, ROUTE_MAP_TRAVELERS=["cam02c"], PATH_ALPHA=0.10, PATH_LW=0.6,
         PATH_BREAK_S=5, DOMINANT_RATIO=3, ARROW_EVERY=2, STREAM_DENSITY=1.2, FLOW_LW_MAX=3.5, MIN_WALK_M=1.5,
         WALK_ALPHA=0.08, MOVE_DRAW="lines", TT_RASTER_M=0.1, PATH_ALPHA_PER_REC_MIN=True, HEX_M=1.0, DOT_S=18)
STYLE = dict(MOVE_DRAW="lines", OTHER_COLOR="#b59b6e", TT_COLOR="#2166ac", OTHER_ALPHA=0.5, TT_ALPHA=0.5,
             OTHER_LW=0.35, TT_LW=1.1, TT_RASTER_M=0.1, PATH_ALPHA_PER_REC_MIN=True, MIN_WALK_M=1.5)
FRAME_S, LAST_FRAME_S, PATHS_DPI = 1.0, 3.0, 90

# ---- the extra layer: every stationary behavior in 8.0's tables (Traveling Through is already the blue lines)
DOT_BEHAVIORS = ["sitting", "standing", "leaning", "behavior_switch"]
DOT_STYLE = {  # colour, marker, size, zorder
    "sitting": (bt.COLOR["sitting"], "o", 22, 6.8),
    "standing": (bt.COLOR["standing"], "o", 22, 6.5),
    "leaning": ("#e7298a", "s", 22, 6.6),
    "behavior_switch": ("#e6ab02", "D", 34, 6.9),
}
LABEL = {"sitting": "sitting episode", "standing": "standing episode", "leaning": "leaning episode",
         "behavior_switch": "behavior switch (posture change)"}

bt.set_style(**STYLE)
B = bt.load(S)
DOTS = bt.ru.select(B["I"], behaviors=DOT_BEHAVIORS, cameras=S["CAMERAS"], dates=None, statuses=S["STATUSES"],
                    min_confidence=S["MIN_CONFIDENCE"], counted_only=S["COUNTED_ONLY"],
                    include_image_only=S["INCLUDE_IMAGE_ONLY"], include_censored=S["INCLUDE_CENSORED"],
                    rule_versions=S["RULE_VERSIONS"]).dropna(subset=["x", "y"])
if S["TIME_MATCH"] == "clip_seconds" and B["MATCH"]:
    m = B["MATCH"]
    keep = (DOTS.camera != m["base"]).to_numpy() | np.array(
        [bool(bt.intersect_spans(a, b, m["spans"])) for a, b in zip(DOTS.start_s, DOTS.end_s)], bool)
    DOTS = DOTS[keep]
DOTS = DOTS[bt.inside_detect(DOTS, B["DETECT"])]
counts = DOTS.groupby(["camera", "behavior"]).size().unstack(fill_value=0).reindex(columns=DOT_BEHAVIORS, fill_value=0)
print("episodes drawn (strict selection, inside detectable area):\n", counts)
MISSING = [b for b in DOT_BEHAVIORS if counts[b].sum() == 0]

_orig_panel = bt.draw_paths_panel
_counts = {}


import levels_lib as ll  # noqa: E402  (the L2 dots: the behavioral map's own layer)
L2D = ll._data()
CAP = L2D["S"]["DOT_CAP_S"]
L2_KINDS = [("undecided", ll.STATIONARY, 6.0), ("standing", ll.STAND, 6.3), ("sitting", ll.SIT, 6.6)]
L2_LABEL = {"undecided": "stationary, posture not decided", "standing": "standing (stationary run, mostly a Standing episode)",
            "sitting": "sitting (stationary run, mostly a Sitting episode)"}


def panel_with_behaviors(ax, B_, S_, cam, a, b, alpha_k=1.0, recent_s=None, view="detect"):
    """The paths panel, then the behavioral map's (L2) stationary dots, sized by time (ring = cut by the window or a
    clip; dashed edge = chained across cam02c clips), then behavior switches as diamonds."""
    n = _orig_panel(ax, B_, S_, cam, a, b, alpha_k, recent_s, view)
    l2 = L2D["dots"]
    l2 = l2[(l2.camera == cam) & (l2.level == "L2") & (l2.end > a) & (l2.start < b)]
    _counts[cam] = {}
    for kind, col, z in L2_KINDS:
        _counts[cam][kind] = ll.draw_dots(ax, l2[l2.kind == kind], col, a, b, CAP, z)
        ax.scatter([], [], s=60, color=col, alpha=0.6, edgecolors="white", linewidths=0.4, label=L2_LABEL[kind])
    sw = DOTS[(DOTS.camera == cam) & (DOTS.behavior == "behavior_switch") & (DOTS.end_s > a) & (DOTS.start_s < b)]
    _counts[cam]["behavior_switch"] = len(sw)
    col, mk, sz, z = DOT_STYLE["behavior_switch"]
    ax.scatter(sw.x, sw.y, s=sz, marker=mk, color=col, alpha=0.9, edgecolors="#111111", linewidths=0.6, zorder=z,
               label=LABEL["behavior_switch"])
    return n


bt.draw_paths_panel = panel_with_behaviors
_orig_text = None


def frame(a, b, recent_s, title):
    fig, recs = bt._paths_frame(B, S, a, b, recent_s, title, "detect")
    for ax, c in zip(fig.axes, S["CAMERAS"]):
        k = _counts.get(c, {})
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, fontweight="bold", pad=28)
        ax.text(0, 1.032, "stationary runs: " + " · ".join(f"{x} {k.get(x, 0)}" for x in ("sitting", "standing", "undecided"))
                + f" · behavior switches {k.get('behavior_switch', 0)}",
                transform=ax.transAxes, fontsize=7.5, color="#555555", va="bottom")
    note = ("Behaviors on top of the paths: the behavioral map's (L2) stationary runs, each drawn once and sized by "
            "its seconds in the window (ring = cut by the window or a clip; dashed edge = chained across cam02c clips), "
            f"plus behavior switches (8.0, evaluated, conf ≥ {S['MIN_CONFIDENCE']}). Lines: the newest {S['STEP_MIN']} min darker.")
    if MISSING:
        note += f" No {', '.join(MISSING)} episodes pass the strict selection, so none are drawn."
    import textwrap
    # more room at the bottom for the longer legend: taller figure, legend in 4 columns, footnotes above it
    w, h = fig.get_size_inches()
    fig.set_size_inches(w, h * 1.14)
    fig.subplots_adjust(top=0.88, bottom=0.33)
    leg = fig.legends[0]
    handles, labels = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
    leg.remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.6, frameon=False)
    for t in fig.texts:
        if t.get_text().startswith(("Line alpha", "Traveling Through as density")):
            t.set_position((0.01, 0.205))
    fig.text(0.01, 0.265, "\n".join(textwrap.wrap(note, 200)), fontsize=8, color="#333333", va="top")
    return fig


SPAN = bt.both_recorded_span(B["clips"], S["CAMERAS"], S["JOIN_GAP_S"])
BLOCKS = bt.equal_blocks(SPAN, S["N_BLOCKS"], S["BLOCKS_OVERRIDE"])
STARTS = [bt.fmt_s(a) for s, a, b in bt.window_list(S, SPAN, BLOCKS) if s == "morph"]
TAG = bt.tag(S)
frames_dir = bt.FRAMES / "paths_all_behaviors"
frames_dir.mkdir(parents=True, exist_ok=True)
only = sys.argv[1:]  # optional: one or more HH:MM starts for a quick look
pngs = []
for s in (only or STARTS):
    a = int(bt.bl.clock_s(s) // 60 * 60)
    b = a + S["WINDOW_MIN"] * 60
    share, _ = bt.clip_share(B["clips"], "cam02c", a, b)
    title = (f"Paths and all behaviors over time, {bt.VIEW_TITLE['detect']}, {S['WINDOW_MIN']}-min window\n"
             f"{bt.fmt(a)}–{bt.fmt(b)}  ·  recorded " + ", ".join(f"{c} {bt.rec_seconds(B['clips'], c, a, b) / 60:.1f} min"
             for c in S["CAMERAS"]) + (f"  ·  cam02c: {share:.0%} of clips extrapolated" if np.isfinite(share) else ""))
    fig = frame(a, b, S["STEP_MIN"] * 60, title)
    p = frames_dir / f"paths_all_{TAG}_{bt.fmt(a).replace(':', '')}.png"
    fig.savefig(p, dpi=PATHS_DPI, facecolor="white")
    plt.close(fig)
    pngs.append(p)
    print("frame", p.name)
if not only:
    gif = HERE / f"{TAG}_paths_all_behaviors_morph_detect.gif"
    bt.write_gif(pngs, gif, FRAME_S, LAST_FRAME_S)
    print(f"wrote {gif.name} ({gif.stat().st_size / 1e6:.1f} MB), {len(pngs)} frames")
