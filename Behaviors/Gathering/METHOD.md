# Gathering: method (draft v0)

June Yoon, 2026-12-13. Code: `Naming_Behaviors/7.4_group_behaviors.py` (`find_groups()`), every number in the
GATHERING block of its SETTINGS. Check by eye: `Naming_Behaviors/7.4_gathering_replay.py`.
Built and tuned on the handoff export only (cam01c, 2026-12-02); not yet checked against footage.

## What it finds

Stationary conversational groups: two or more people, stopped or slow, whose bodies face a shared spot,
within 2.1 m of the group centre, kept as one group while they stay. Moving groups (walking together,
"similar speed" in description.md) are **not** covered yet.

## How (four passes)

1. **Who**: placed people (`uncertainty_m <= 1`) who are stopped (`in_stop`) or slow (`speed < 0.3 m/s`)
   and have a facing (smoothed over 5 frames).
2. **Each frame**: each person's gaze range is the segment 0.2-2.5 m in front of the body. People whose
   gaze ranges all come within 1 m of each other are a candidate; members must be within 2.1 m of its centre.
3. **Pieces**: a frame's group continues a piece seen within 3 s that shares a person or whose centre is within 1 m.
4. **Groups**: pieces that overlap or follow within **180 s** with centres within 2.1 m are one group
   (no shared-person condition). Groups under 10 s are dropped. Recordings (01, 02) are never joined.

`confidence` = the group's detected share: the fraction of its lifetime's frames in which it was actually found.

## Settings and why

| Setting | Value | Why |
|---|---|---|
| MAX_UNCERTAINTY_M | 1.0 | HANDOFF.md |
| SLOW_SPEED_MS | 0.3 | At bench H-I most missed moments (2,074) had people milling, median 0.16 m/s, not `in_stop`. 0.3 and 0.4 gave the same result |
| GAZE_NEAR_M / GAZE_FAR_M | 0.2 / 2.5 | A single point 0.75 m ahead lands behind the other person when two stand close. 0.2-2.5 m joined the left spot (2 groups to 1) and C-D (5 to 3) in clip 01aa |
| GAZE_LINK_M | 1.0 | Not sensitive (below) |
| GROUP_RADIUS_M | 2.1 | description.md |
| LINK_GAP_S / LINK_CENTRE_M | 3 / 1.0 | 5 s gives the same final groups |
| MERGE_GAP_S | 180 | Below |
| MERGE_CENTRE_M | 2.1 | In 01aa, 1.0-1.5 m left the left spot in 2-3 groups even at 60 s; 2.1 m joined it |
| MIN_DURATION_S | 10 | My pick; only affects short groups |

## Choosing the merge rule (recording 01, 13:32-14:35, 63 min)

Groups / longest / most people at once, by spot. Left = around (-4.1, 5.8); A-B, C-D, F-G, H-I = the benches.

| Merge gap | Shared person | Total | Left | A-B | C-D | H-I | F-G |
|---|---|---|---|---|---|---|---|
| 20 s | no | 35 | 1 / 63 min / 11 | 1 / 63 min / 7 | 2 / 51 min | 15 / 12 min | 11 / 4 min |
| 60 s | no | 20 | 1 / 63 min | 1 / 63 min | 1 / 63 min | 5 / 23 min | 7 / 5 min |
| 60 s | yes | 23 | 1 / 63 min | 1 / 63 min | 2 / 47 min | 7 / 23 min | 7 / 5 min |
| 120 s | no | 14 | 1 / 63 min | 1 / 63 min / 9 | 1 / 63 min | 2 / 51 min | 6 / 5 min |
| **180 s** | **no** | **13** | 1 / 63 min | 1 / 63 min | 1 / 63 min | **1 / 63 min** | 5 / 11 min |
| 180 s | yes | 20 | 1 / 63 min | 1 / 63 min | 2 / 47 min | 5 / 33 min | 6 / 9 min |
| 240 s | no | 10 | same as 180 s for all five spots; only the short groups elsewhere join | | | | |

- Left and A-B are one 63-min group under every rule (matches what I remember on site).
- A shared-person condition cuts C-D and H-I, but person_ids break after a median 1.9 s (HANDOFF.md), so a
  missing shared id mostly means a tracking break, not new people. Not used.
- 180 s is the shortest gap at which the five spots stop changing; 240 s changes only the short groups elsewhere.

**Sensitivity** (180 s, no shared person): GAZE_LINK_M 0.6-1.2 m x SLOW_SPEED_MS 0.2-0.3 m/s gives 12-13
groups with the same structure every time (left, A-B, C-D, H-I one group each; F-G five). Only the edges move:
group-person rows change by about 10-15 %, most people at once by about 1. Members moving 0.2-0.3 m/s: 2.3 % of rows.

## Limits

- **H-I is mostly bridged**: confidence 0.41, i.e. about 59 % of its 63 min it was not detected.
- Some short groups have very low confidence (F-G, other spots): pieces seconds long joined across minutes.
- `n_members` counts person_ids, which break often: it is far above the real number of people (306 for the left
  spot's group, which has a median of 4 people at once). Use people per frame from `group_frames.csv`.
- Only stationary groups. Only cam01c, one day. Recording 02 (1 min) is left out of the tuning.

## For Zach

1. **Footage checks** (cam01c, 2026-12-02), see the list at the end.
2. **Possible links**: could 4.0's possible links (with their confidence) be exported like the handoff? They would
   let membership and join/leave be measured; now person_id breaks make them unreliable.
3. **Decide with the Describing Behavior skill**: minimum duration (10 s now); moving groups in or out; whether a
   low-confidence group should count; whether 180 s is acceptable as the "same group" gap.
4. **Site elements (3.3)**: not used. The method works without anchors.

### Footage checks

| Group | Where | When | Question |
|---|---|---|---|
| g00001 | left spot | 14:33:19 (most people at once: 11) | One group, or two groups side by side? |
| g00001, g00002 | left, A-B | any 2-3 points across 13:32-14:35 | The same people the whole hour? |
| g00003 | H-I | 13:41:44-13:43:51 (longest gap, 126 s) | Did the group stay while undetected? |
| g00004 | C-D | 14:23:49-14:24:14 (longest gap, 25 s) | Same group before and after? |
| g00010 | F-G | 13:59:15-14:01:44 (confidence 0.01) | A group at all? |

## How to run

1. `Naming_Behaviors/7.4_group_behaviors.py`: SETTINGS as usual, press Run. Writes the contract files to `rule_results/`.
2. `Naming_Behaviors/7.4_gathering_replay.py`: same SITE / CAMERA / DATE, press Run. Writes
   `..._group_replay.html` beside them (numbers only). Open it in a browser.
