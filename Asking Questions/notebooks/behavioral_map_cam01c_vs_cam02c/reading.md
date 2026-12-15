*Written by Claude Code after the run of 2026-12-14 (8.0 tables of 2026-12-14, strict selection, `TIME_MATCH = "span"`). Re-read the maps before reusing it with new tables.*

The maps now show each camera on everything it can detect: cam01c on its **whole study area** (363 m²) and cam02c on the part of it cam02c sees (186 m², which is the overlap). **Every agreement number below is computed inside the overlap only** (`view == "overlap"` in `hex_windows.parquet`), where both cameras see the same ground.

Rates are seconds of the layer per recorded minute. Example: 150 sit-seconds per recorded minute means about 2.5 people sitting there at any moment. That rate holds up even though cam02c's tracks restart every clip.

## What cam01c shows outside the overlap

Before this change, cam01c was cut to the overlap and lost a lot. 41–58% of each layer lies outside it: 41% of sit-seconds, 50% of stand-seconds, 58% of other movement and 43% of traveler-seconds.

- **The west edge** (x −7 to −3, y 4–9) is cam01c's biggest standing place: 197 standing and 65 sitting episodes. cam02c can't see it at all.
- **The western lane's west side.** The west lane runs along x ≈ −1, right on the overlap's west edge, so half of it was cut off before.
- **The northern routes** (y 15–20), where the lanes continue north and curve north-east.

91% of cam01c's travelers touch the overlap somewhere, so the lanes are shared. The standing and sitting on the west edge belong to cam01c alone.

## What changes over the afternoon (both cameras recorded 13:35–14:35)

- **Standing thins out and moving-about grows (cam01c).** Over the 15 morph windows, inside the overlap:
  - standing falls from about 210 to 155 stand-seconds per recorded minute;
  - other movement rises from about 230 to 310 person-seconds;
  - sitting creeps up from about 135 to 155 sit-seconds.

  On cam01c's whole study area, most of the rise in other movement is on the west edge (184 to 246 person-seconds) and around the east lane (64 to 103). cam02c doesn't show the standing drop (175–190 throughout) or the rise in other movement (about 260 throughout), so the shift is only firm for cam01c.
- **Travelling through eases off (cam01c).** Both lanes carry less from the 13:36–14:06 window to the 14:04–14:34 one: the west lane about 45 to 37 traveler-seconds per recorded minute, the east lane 39 to 28. They keep their places.
- **Where people sit doesn't move.** The same clusters hold in every frame: (1–2, 8–10), (0–2, 0–2), (7–8, 0–1) and, for cam01c only, the west edge.

## Blocks: three equal parts of the time both cameras recorded

The blocks are 13:36–13:56, 13:56–14:15 and 14:15–14:35 (20, 19 and 20 min). In each one cam01c recorded its full time and cam02c 5.9–6.9 minutes, its usual third. So nothing is thin and nothing is faded.

Per-hex agreement inside the overlap, block by block:

| block | standing | other movement | sitting | traveling |
|---|---|---|---|---|
| 13:36–13:56 | 0.76 | 0.37 | −0.07 | 0.01 |
| 13:56–14:15 | 0.73 | 0.55 | −0.09 | −0.05 |
| 14:15–14:35 | −0.03 | 0.43 | 0.08 | −0.02 |

## Late in the session

- **The third block is where cam02c's clock is unsure.** cam02c's last anchor is clip 215, about 14:12, so every cam02c clip in 14:15–14:35 is extrapolated, against 61% and 44% in the first two blocks.
- **Standing agreement collapses in that block:** 0.73–0.76 before, −0.03 in it. Standing places hardly move over 20 minutes, so a camera clock running off would explain this better than people changing where they stand. Treat cam02c after about 14:15 as unchecked.
- **A 4th clock anchor after 14:20 would settle it.** The card lists it under "needs".
- **After 14:35, cam02c's clips are only in the whole-session figures and the data files.** cam01c had stopped recording and every one of those clips is extrapolated.

## Sampling cam01c at cam02c's moments (`TIME_MATCH = "clip_seconds"`)

This keeps only the cam01c seconds that fall inside a cam02c clip. It changes nothing visible. cam01c's block rates move by at most 5% (sitting 234 against 238, standing 359 against 347, and so on). The per-hex agreement in the overlap moves by about 0.02 or less, and the third-block collapse stays.

So the differences between the cameras don't come from the two sampling different moments. Compare `…_blocks_detect.png` with `…_blocks_detect_clipmatched.png`.

## The paths GIF (walking and travelling through)

- **cam01c: the two north–south lanes are the whole story.** They are x ≈ −1 and x ≈ 4–5, with a fan of crossings north of y 12 heading north-east. The lanes are in every frame and fade a little after about 14:00.
- **Other walking (grey) for cam01c** is short wandering pieces around the stands on the west edge and near the cameras, at (0–3, −1 to 2). Some of it is people shifting in place: the 1.5 m minimum drops most of that, but not all.
- **cam02c is mostly grey, as expected.** Its clips last about 10 s, so few crossings are long enough to score as Traveling Through: 10–33 confident paths per window, against about 150 for cam01c. Its grey fragments still fall along the same two lanes.
- **Over the afternoon** there's no new route. The newest minutes (drawn darker) move between the same lanes and the west edge.
- **Line strength is fair between the cameras.** cam02c's lines are scaled per recorded minute (`PATH_ALPHA_PER_REC_MIN`), so a camera that records a third of the time isn't drawn three times fainter.

## Comparing the two cameras (inside the overlap)

- **Standing places agree well before about 14:15** (0.73–0.87, hex by hex).
- **Other movement agrees fairly** (about 0.4–0.55), with similar totals.
- **Sitting clusters sit in the same places but don't line up hex by hex** (correlation about 0). cam02c's sitting clusters are about 0.5–1 m from cam01c's, for example at (1, 9–10) against (1–2, 8–9). The cameras are 0.75 m apart in height and both calibrations are provisional, so a foot-point offset is likely. Compare the clusters by eye, or with bigger hexes, rather than per hex.
- **Travelling through doesn't compare:** cam02c has about a third of cam01c's traveler-seconds and no shared pattern. Use cam01c for pathways.

## What to trust

- **Firm:** where people stand and sit (cluster positions); cam01c's lanes and how they change; everything cam01c shows outside the overlap. It has one camera's view there, but its whole recording.
- **Fair:** the time trends for cam01c (standing down, other movement up). These are 30-minute windows, so neighbouring frames share 28 of their minutes. Read the trend across the whole GIF, not jumps between frames.
- **Weak:** anything cam02c shows after about 14:15 (an extrapolated clock, and standing agreement collapses there).
- **Not compared, by design:** cam02c durations and people counts (clip-tracks). Its dots are clip-tracks, so one long sit can show as several dots. Read the colours, not how many dots.

## Level by level (`levels_morph.ipynb`)

Each level sorts the one below it: L0 is everyone's foot points (from camera_depth_distance's rows); L1 splits the
same rows into moving and stationary; L2 names the staying (8.0's Sitting / Standing episodes) and the moving (Traveling
Through paths). The agreement numbers are **inside the overlap only**, per 30-minute window, on recorded seconds (no
chaining).

- **L0 and L1 agree well and steadily.** Where people are: per-hex correlation 0.62–0.71 across the windows; where they
  stay: 0.66–0.75 (a little higher than L0, since moving people blur the presence map). Both cameras call about the same
  share of time moving (cam01c 16–19 %, cam02c 15–16 %). The geometric stays and L1's stationary runs are nearly the same
  thing: 95 % of L0 stay time is also stationary in L1.
- **L2 is where it breaks, and not evenly.** Standing places agree best of anything early (0.79–0.88 in the windows up
  to about 13:50) and then fall to 0.36 by the 14:04–14:34 window, the part where cam02c's clock is extrapolated (see
  *Late in the session*). Sitting places don't line up hex by hex at all (−0.04 to 0.10): the same clusters, offset
  0.5–1 m between the cameras (see *Comparing the two cameras*).
- **How much L2 leaves undecided.** cam01c: 34 % of its stationary time early, rising to about 50 % by the last window;
  854 of its 1,859 stationary runs have no Sitting / Standing episode at all (the rules didn't evaluate those people,
  or their episodes are too short or not confident enough for the strict selection). cam02c: 11–18 %; 153 of its 800 runs
  have no episode. cam02c decides more, mostly as standing (65–73 % of its stationary time, against 27–43 % for cam01c).
- **cam02c's dots are chained estimates.** Alone, no cam02c stay lasts more than ~20 s (one clip). Chaining a stay to
  the next clip's stay that starts within 0.6 m joins 62–82 % of its stationary time into chains (L0 82 %, L1 79 %,
  L2 62 %); the longest chain is 27.6 min. This counts the ~22 s gaps between clips in, and two people taking turns at
  one spot would be merged.
- **cam01c's dots are split too.** The same rule applied to cam01c (next piece within 0.6 m and 35 s; not drawn) would
  chain 81 % of its stationary runs (89 % of their time); its longest run grows from 25 to 63 min, its longest sit from
  14 to 31 min and its longest stand from 23 to 53 min. So cam01c's big dots are underestimates, about as much as
  cam02c's unchained ones would be.
- **What to trust:** L0 and L1 maps from both cameras (firm; they agree); standing places before about 14:15 (firm);
  sitting places by cluster, not per hex (fair); every dot size (weak: both cameras split long stays, and cam02c's are
  chained estimates); anything at L2 from cam02c after about 14:15 (weak, extrapolated clock).
