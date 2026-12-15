"""Rebuild the levels data files (results/data/levels_*) with levels_morph.ipynb's SETTINGS, then the agreement table.
Same as the notebook's cells 3-5 and 8, without Jupyter."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bmap_time as bt, levels_lib as ll
Q = json.loads((HERE / "results" / "data" / "settings.json").read_text())
S = dict(SITE="nycmancolumbuspark", CAMERAS=["cam01c", "cam02c"], BASE_CAMERA="cam01c", HEX_M=1.0, POINT_S=2,
         POINT_ALPHA=0.25, DWELL_RADIUS_M=0.6, L0_HEAT=True, MIN_STAY_S=5, GAP_S=3, PATH_BREAK_S=5,
         TT_PATH_MIN_CONF=0.8, L2_MATCH_SHARE=0.5, CHAIN_CAM02C=True, CHAIN_RADIUS_M=0.6, DOT_CAP_S=15 * 60,
         BASE_ALPHA=0.7, PATH_ALPHA_PER_REC_MIN=True, PATH_ALPHA=0.10, MOVE_ALPHA=0.10, PATH_LW=0.6, MOVE_DRAW="lines",
         TT_RASTER_M=0.1)
bt.set_style(MOVE_DRAW="lines", OTHER_COLOR="#b59b6e", TT_COLOR="#2166ac", OTHER_ALPHA=0.5, TT_ALPHA=0.5,
             OTHER_LW=0.35, TT_LW=1.1, TT_RASTER_M=0.1, PATH_ALPHA_PER_REC_MIN=True)
CTX = ll.load(S)
BUILT = ll.build(CTX)
for k, v in BUILT["report"].items():
    if k not in ("chains", "reverse_check"):
        print(k, ":", v)
AG = ll.agreement(BUILT, CTX)
TAG = "nycmancolumbuspark_cam01c_cam02c"
AG.to_csv(ll.OUT / f"{TAG}_levels_agreement.csv", index=False)
fig = ll.agreement_figure(AG, S["CAMERAS"])
fig.savefig(ll.OUT / f"{TAG}_levels_agreement.png", dpi=170, bbox_inches="tight", facecolor="white")
print("DONE")
