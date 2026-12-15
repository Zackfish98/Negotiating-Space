# Claude Code prompt: make Traveling Through stand out from other moving

Paste everything below the line into Claude Code, run from the Negotiating-Space repo root.

---

In `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/`, Traveling Through paths and other moving paths can't be
told apart in the levels maps (`levels_lib.py`), the whole-session behavioral map or the paths GIF (`bmap_time.py`).

**Why (fix the cause, not just the hex codes):**
- The colours are close: `MOVING = "#5b7085"` (slate blue-grey), `TT = "#2166ac"`, `PATH_COLOR = "#08306b"` (navy), all
  in the blue family.
- They're thin lines at low alpha (~0.1). Where many stack, alpha compositing drives every colour toward the same dark
  grey, so the busiest routes, the ones that matter, lose their hue first. Navy at low alpha over grey hexes simply
  reads as grey.

Change only the drawing in `levels_lib.py` and `bmap_time.py` (both belong to this question; no shared code changes).
Read both drawing paths first: `draw_lines` and the level panels and legends in `levels_lib.py`; `session_figure`,
`draw_paths_panel` / `_paths_frame` and `legend_and_bars` in `bmap_time.py`.

## Rules

1. **Hue means a named category; no hue means uncategorised moving.**
   - Other moving (L1 "moving", L2 "moving, not Traveling Through", the paths GIF's "other walking"): **neutral grey**,
     no blue cast: `MOVING = "#8c8c8c"`, `PATH_LW × 0.7`, low alpha, as now. Recent pieces in the paths GIF: `#4d4d4d`.
   - **Traveling Through is the only blue**, on every map: one colour family (`Blues`, from `#9ecae1` to `#08306b`),
     with `TT = "#2166ac"` as the legend swatch. cam02c's route-map flow lines keep `TT` too.
   - Stationary orange, sitting green and standing purple stay as they are. Standing (`#7570b3`) is dots and Traveling
     Through is lines, so they stay apart. Check one figure in greyscale and say whether TT is still distinct from
     standing and from grey moving.
2. **Draw Traveling Through as a density layer, not stacked alpha lines**, so its hue survives where paths pile up:
   - Rasterise each path (break at gaps > `PATH_BREAK_S`, as now) onto a fine plan grid (`TT_RASTER_M`, default 0.1 m),
     counting each path **once** per cell (sample segments every ≤ half a cell and de-duplicate per path, or
     `cv2.polylines` into a per-path mask). The result is paths per cell.
   - Draw with `imshow` on the plan extent, cmap `Blues` cut to its saturated part (start at about 0.35, so one path
     is already clearly blue, never pale grey), transparent where the count is 0 (masked array). A slight blur (one
     cell) is fine for smoothness.
   - Normalise per recorded minute, like `PATH_ALPHA_PER_REC_MIN`: **paths per cell per 10 recorded minutes**, so cam02c
     isn't fainter just because it records a third of the time. Use one fixed scale (q99 over every morph window and both
     cameras, as `fixed_scales` does) for every frame of a GIF and for the stills, plus a small colour bar
     "Traveling Through: paths per 0.1 m cell per 10 recorded min".
   - Draw order: grey moving lines → TT density → dots on top (unchanged).
   - The paths GIF's "newest minutes" for Traveling Through: on top of the density, crisp lines in `#08306b`, alpha 0.9,
     `PATH_LW × 1.4`, so "now" still pops.
3. **Legends:** swatches that match what's drawn: a grey line ("moving, not Traveling Through" / "other walking"), a blue
   gradient patch or line ("Traveling Through, darker = more paths"). L1's legend says just "moving (not yet split)".
   The `levels` blocks legend currently lists "moving (L1) / not Traveling Through (L2)" with a near-blue swatch; make
   it grey.
4. Settings: add `TT_RASTER_M`, `TT_DRAW = "density"` (or `"lines"`, the old way, for comparison) to both notebooks'
   SETTINGS, commented.

## Re-render

Everything that draws travelers or moving lines:
- levels: the L1 and L2 GIFs, block stills and session still;
- behavioral map: whole-session `whole` / `detect`;
- the paths GIF and its session still.

Don't rebuild data files that don't depend on colour.

## Finish

Show me one before/after pair (the L2 panel of block 13:36–13:56 for both cameras, old vs new) and the greyscale check
result. List files changed and re-rendered. Clear notebook outputs before I commit; don't commit or push.
