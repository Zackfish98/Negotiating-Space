"""Re-render every detect-view figure and GIF of this folder from the existing data files (no rebuild), e.g. after a
drawing change in bmap_time.py / levels_lib.py. Same settings as the two notebooks. Run from this folder:
python3 regen_detect_outputs.py  (then python3 paths_all_behaviors.py for the all-behaviors paths GIF)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bmap_time as bt
import levels_lib as ll

STYLE = dict(MOVE_DRAW="lines", OTHER_COLOR="#b59b6e", TT_COLOR="#2166ac", OTHER_ALPHA=0.5, TT_ALPHA=0.5,
             OTHER_LW=0.35, TT_LW=1.1, TT_RASTER_M=0.1, PATH_ALPHA_PER_REC_MIN=True, MIN_WALK_M=1.5)
bt.set_style(**STYLE)
Q = json.loads((bt.DATA / "settings.json").read_text())
STARTS, WIN = Q["morph_starts"], Q["WINDOW_MIN"]
TAG = "nycmancolumbuspark_cam01c_cam02c"
OUT = bt.RESULTS
log = lambda m: print(m, flush=True)
PARTS = set(sys.argv[1:]) or {"behavior", "levels", "paths"}

# behavioral map notebook: outputs 3 (detect GIF), 4 (blocks + clipmatched)
if "behavior" in PARTS:
    bt.make_gif(STARTS, WIN, "detect", OUT / f"{TAG}_behavioral_morph_detect.gif", frames_dir=bt.FRAMES, frame_s=1.0, last_s=3.0)
    log("behavioral_morph_detect.gif")
    fig = bt.blocks_figure(view="detect")
    fig.savefig(OUT / f"{TAG}_behavioral_map_blocks_detect.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
    CM = OUT / "results" / "data_clipmatched"
    if (CM / "settings.json").exists():
        fig = bt.blocks_figure(view="detect", data_dir=str(CM), title_note=" · TIME_MATCH clip_seconds (cam01c only inside cam02c's clips)")
        fig.savefig(OUT / f"{TAG}_behavioral_map_blocks_detect_clipmatched.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log("blocks")

# levels notebook: output 1 (GIFs), 2-3 (stills)
if "levels" in PARTS:
    for level, heat in (("L0", False), ("L0", True), ("L1", False), ("L2", False)):
        name = f"{TAG}_levels_{level}{'_heat' if heat else ''}_morph_detect.gif"
        ll.make_level_gif(level, STARTS, WIN, OUT / name, heat=heat, frame_s=1.0, last_s=3.0, dpi=90)
        log(name)
    A0, B0 = (bt.bl.clock_s(x) for x in Q["span"]["windows_from_to"])
    fig = ll.render_level("L0", A0, (B0 - A0) / 60, points_only=True,
                          title="L0 points only (WILDTRACK-style plan check: every foot point, no stays, no heat), detectable area")
    fig.savefig(OUT / f"{TAG}_levels_L0_points_session_detect.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
    fig = ll.levels_figure(A0, B0, f"Levels L0 → L1 → L2, {bt.fmt(A0)}–{bt.fmt(B0)} (the span both cameras recorded), detectable area")
    fig.savefig(OUT / f"{TAG}_levels_session_detect.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    for a_, b_ in Q["blocks"]:
        a, b = bt.bl.clock_s(a_), bt.bl.clock_s(b_)
        fig = ll.levels_figure(a, b, f"Levels L0 → L1 → L2, block {a_}–{b_}, detectable area")
        fig.savefig(OUT / f"{TAG}_levels_blocks_detect_{a_.replace(':', '')}.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    # the behavioral map = L2: whole span and the 3 equal blocks
    fig = ll.render_level("L2", A0, (B0 - A0) / 60,
                          title="Behavioral map (L2 postural behavior), the span both cameras recorded, detectable area (cam01c = its whole study area; dashed = both cameras detect)")
    fig.savefig(OUT / f"{TAG}_levels_L2_session_detect.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
    blk = [tuple(bt.bl.clock_s(x) for x in ab) for ab in Q["blocks"]]
    fig = ll.level_blocks_figure("L2", blk, f"Behavioral map (L2 postural behavior) in {len(blk)} equal blocks of the time both cameras recorded, detectable area")
    fig.savefig(OUT / f"{TAG}_levels_L2_blocks_detect.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log("levels stills")

# behavioral map notebook: outputs 2 (session detect) and 5 (paths), which need the loaded tables
if "paths" in PARTS:
    S = {k: Q[k] for k in ("SITE", "CAMERAS", "BASE_CAMERA", "BEHAVIORS", "STATUSES", "MIN_CONFIDENCE", "COUNTED_ONLY",
                           "INCLUDE_IMAGE_ONLY", "INCLUDE_CENSORED", "RULE_VERSIONS")}
    S.update(TIME_MATCH="span", WINDOW_MIN=WIN, STEP_MIN=Q["STEP_MIN"], N_BLOCKS=3, BLOCKS_OVERRIDE=None, THIN_SHARE=0.5,
             JOIN_GAP_S=120, TT_PATH_MIN_CONF=0.8, ROUTE_MAP_TRAVELERS=["cam02c"], PATH_ALPHA=0.10, PATH_LW=0.6,
             PATH_BREAK_S=5, DOMINANT_RATIO=3, ARROW_EVERY=2, STREAM_DENSITY=1.2, FLOW_LW_MAX=3.5, MIN_WALK_M=1.5,
             WALK_ALPHA=0.08, MOVE_DRAW="lines", TT_RASTER_M=0.1, PATH_ALPHA_PER_REC_MIN=True, HEX_M=1.0, DOT_S=18)
    B = bt.load(S)
    fig, _ = bt.session_figure(B, S, "detect")
    fig.savefig(OUT / f"{TAG}_behavioral_map_session_detect.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    fig = bt.paths_figure(B, S, "detect")
    fig.savefig(OUT / f"{TAG}_paths_session_detect.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    bt.make_paths_gif(B, S, STARTS, OUT / f"{TAG}_paths_morph_detect.gif", frames_dir=bt.FRAMES, frame_s=1.0, last_s=3.0, dpi=90)
    log("session + paths. DONE")
