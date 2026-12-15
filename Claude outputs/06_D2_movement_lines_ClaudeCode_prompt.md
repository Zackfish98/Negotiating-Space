# Claude Code prompt: draw movement as D2 (sand hairlines vs blue Traveling Through) everywhere

Paste everything below the line into Claude Code, run from the Negotiating-Space repo root.

---

In `Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c/`, change how movement is drawn in every map, to the
style Zach picked from mock-ups ("D2"). This replaces the Traveling Through density layer from the last change
(keep that code behind a setting).

**Why:** the density fill covered about half the plaza at full saturation and buried the behaviors. Thin lines told
apart by hue alone (grey vs blue at similar alpha) end up at the same lightness and can't be distinguished. D2 separates
them by **hue (warm vs cool) and weight**, and keeps both readable under the behaviors.

Only `bmap_time.py`, `levels_lib.py` and the two notebooks in this folder change. No shared code. Read all the drawing
functions first: `session_figure`, `draw_window_panel`, `legend_and_bars`, `draw_paths_panel` / `_paths_frame` in
`bmap_time.py`, and the level panels, legends and `draw_lines` in `levels_lib.py`.

## The style (one definition, used everywhere)

Put these constants once at the top of `bmap_time.py` and import them in `levels_lib.py`:

| Layer | Colour | Line width | Alpha |
|---|---|---|---|
| Other movement (moving, not Traveling Through) | sand `#b59b6e` | 0.35 | 0.5 |
| Traveling Through | blue `#2166ac` | 1.1 | 0.7 |
| Recent pieces (paths GIF only) | other: `#7d6540`; TT: `#08306b` | ×1.4 | 0.9 |

- **Other movement is lines, not hexes.** Drop the grey "other movement" hexes and their colour bar from the session
  maps and the behavioral morph. Draw the `OTHER` rows as lines per `person_id` (`path_pieces`, break at gaps >
  `PATH_BREAK_S`, drop pieces shorter than `MIN_WALK_M` = 1.5 m).
- **Traveling Through is lines** (the `paths.csv.gz` pieces of the selected travelers, conf ≥ `TT_PATH_MIN_CONF`).
  Draw **all** of them, not a sample. If a frame looks saturated, lower TT alpha (setting `TT_ALPHA`), never drop paths.
  Keep `PATH_ALPHA_PER_REC_MIN` scaling for both layers, so cam02c isn't fainter for recording a third of the time.
  Cap the alpha at 0.9.
- **Draw order:** sand lines → blue TT lines → sitting hexes → standing dots → sitting dots (behaviors always on top).
  Round caps on TT lines.
- cam02c's travelers stay drawn from its 7.2 route map (flow lines), in the same blue at the TT line weight, scaled by
  flow as now. Its own few TT paths (33 at conf ≥ 0.8) can be drawn as lines on top. The caption already explains why.
- Settings in both notebooks: `MOVE_DRAW = "lines"` (D2, default) or `"density"` (last change's TT density + grey
  hexes, for comparison); `OTHER_COLOR`, `TT_COLOR`, `OTHER_ALPHA`, `TT_ALPHA`, `OTHER_LW`, `TT_LW`, each commented.

## Where it applies

1. **Behavioral map** (`behavioral_map_cam01c_vs_cam02c.ipynb`): whole-session maps (`whole`, `detect`), the behavioral
   morph GIFs and block stills (replace the traveler and other-movement hex layers in `draw_window_panel` with the two line
   layers, per window), and the paths GIF and its session still (sand replaces grey for other walking).
2. **Levels** (`levels_morph.ipynb`):
   - **L1:** moving trajectories in **sand**. At L1 nothing is "Traveling Through" yet, so all moving is the
     uncategorised colour.
   - **L2:** moving that is Traveling Through turns **blue**; the rest stays sand. Same widths and alphas as above, so
     what L2 adds shows up as blue appearing on top of L1's sand.
   - L1's stationary dots stay orange. Check one L1 frame: sand lines vs orange dots are told apart by lightness and
     form (lines vs dots). Say if they don't hold up, but don't change the orange.
3. **Legends:** a sand line "moving, not Traveling Through" (L1 legend: "moving"), a blue line "Traveling Through
   (conf ≥ 0.8, all paths)", cam02c's "traveler flow (route map)". Remove colour bars for layers that are no longer hexes.

## Re-render

Every figure and GIF listed above, with `MOVE_DRAW = "lines"`. Don't rebuild data files.

## Finish

Show me the whole-session `detect` map (both cameras) and the L2 panel of block 13:36–13:56 for both cameras. Say
whether all-paths TT at `TT_ALPHA` 0.7 overpowers the behaviors; if it does, give the alpha you settled on. List files
changed and re-rendered. Clear notebook outputs before I commit; don't commit or push.
