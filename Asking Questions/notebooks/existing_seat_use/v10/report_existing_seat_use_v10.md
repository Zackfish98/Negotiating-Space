# Negotiating Space v10 Report — Existing Seat Use

2026-12-14 · Rachel Shin

At the central chess table of Columbus Park (bench-left1), the seats were used as places between the two benches, facing the table. People standing to watch stayed next to the seated people, and passers-by did not cut across the set but went around it on both sides. All three held on both cameras, ESP32 and GoPro. How deeply the footage can explain these patterns was set less by the camera than by how it recorded. The GoPro, recording continuously with a clock, answers how long people stay and how the crowd changes; the ESP32, recording 10–20 s clips, answers position, posture and who is together at the same moment. What people are doing can only be answered by hand labels on both cameras.

## Question and scope

Research question: How are existing seats used, how do people remain nearby and share the space with pedestrians, and how far can the available footage explain these patterns?

v10 restarts the scope instead of substituting earlier pilots. It processes all 267 ESP32 videos and excludes only the 23 in the `testing` folder.

| Folder | Videos | Encoded length (s) | Processed frames |
| --- | --- | --- | --- |
| cam02b_1123 | 97 | 1,887 | 17,953 |
| cam02_c1202 | 135 | 1,455 | 14,554 |
| cam02_a1127 | 35 | 437 | 4,373 |

- Every frame was decoded in order; 0 frames were missing.
- People and pose: YOLOv8m-pose (confidence 0.20) at 10 Hz. Furniture candidates: YOLOv8m (confidence 0.25) at 1 Hz.
- The dates in the folder names (1123, 1127, 1202) are unverified labels. No continuity between clips and no wall-clock time are assumed.
- The GoPro (cam01a/b/c) is read only from the existing Section 8 report tables and is reported separately from the ESP32.

## The chess table at a glance

Overlaying the three ESP32 days on one plan shows a three-layer structure. A band of sitting lies between the front and back benches on the table side (red); a ring of people standing lies behind the front bench and at the table ends (blue). The paths of 834 passers-by (grey) split into two corridors outside it, at x ≈ −3 to −1 m and x ≈ 2.5 to 3.5 m.

![Plan of the bench-left1 chess table: frame density of strict sitting (red) and standing (blue), passer-by paths (grey), front bench A–B, back bench (estimated) and table](full_run/ground/anatomy_bench_left1.png)

The origin is the A foot of the front bench; units are metres. The back bench and the table are estimated from the projected feet of the back bench (site elements, step 3.3, are not drawn yet).

## Claim 1. The seats are used facing the table, and people resting alone and people playing share the same seats

Seated people sat on the table side, not the backrest side. In the hand labels, half of the seated people were resting and a third were playing.

| Evidence | What it shows | Value |
| --- | --- | --- |
| Position | Sitting episodes at the set cluster in front of the front-bench seat (y 0–1.1 m) and the back-bench seat (y 1.1–2 m) | 113 / 40 (of 167 at the set) |
| Simultaneity | Time with at least one person sitting at the set | 29–31% of frames (similar on all three days) |
| Simultaneity | Time with two or more people sitting at once | 5–6% of frames |
| Meaning (hand labels, 24 seated) | Resting / playing a game / using the table | 12, 50% (95% CI 31–69%) / 8, 33% (18–53%) / 8, 33% |
| Meaning (hand labels, 24 seated) | With others (shared observation, talking, cooperative play) | 14, 58% (39–76%) |

The same seats served both as places to rest alone and as places to play. Two or more people sitting at once was rare, so the seats were almost never full during these recordings.

## Claim 2. Standing people stay next to the seated people, and they are mostly watching or with others

On 12/02, seated and standing people were at the set together 27% of the time on the ESP32 and 62% on the GoPro. More than half of the standing people were watching. On the ESP32, standing episodes outnumbered sitting episodes by more than two to one (397 vs 167), but on the GoPro it was the reverse, so this report does not claim that more people stand than sit.

| Evidence | What it shows | Value |
| --- | --- | --- |
| Position | Share of strict Standing episodes at the set; they cluster behind the front bench (camera side) and at the table ends | 397 of 565 (70%) |
| Simultaneity | Time with only standing people (nobody sitting) | 8–56% of frames (11/27 8%, 11/23 26%, 12/02 56%) |
| Simultaneity | Time with seated and standing people together | 27% of frames on 12/02 (one seated person with 2–3 standing is the most common) |
| Grouping (DBSCAN, 2.1 m) | Share of stationary groups located at the set | 175 of 218 groups lasting ≥ 3 s (80%) |
| Meaning (hand labels, 22 standing) | Watching (observing) | 12, 55% (95% CI 35–73%) |
| Meaning (hand labels, 22 standing) | With others | 15, 68% (47–84%) |

The standing people were not passing through; they stayed at the table. Six of the 22, however, come from 11/27, a quiet day on which everyone was labelled as solitary. On crowded days such as 12/02, the legs of standing people were often hidden, so their positions were missing (41% of standing postures), and the number of people standing nearby is undercounted.

## Claim 3. Passers-by do not cut across the set but go around it on both sides

Of 834 passers-by on the ESP32, 1–2% crossed the floor of the set; on the GoPro, 0–1%. On both cameras they kept 1.4–2.9 m from stationary people. On the ESP32, paths moved further from the set as the crowd grew (figure below), but on the GoPro they stayed at about 2 m, so that part is left out of the claim.

![Passers-by within 6 m of the set: closest approach to the set (left) and to the nearest stationary person (right) by the number of stationary people near the set, 11/23 and 12/02](full_run/ground/pedestrians_distance_by_crowd.png)

| Date | Stationary people within 3 m of the set | Passers-by | Closest approach to the set (median) | Share coming within 1.5 m | Closest stationary person (median) |
| --- | --- | --- | --- | --- | --- |
| 11/23 | 0 | 43 | 1.1 m | 60% | 2.9 m |
| 11/23 | 1–2 | 151 | 2.0 m | 36% | 2.5 m |
| 12/02 | 1–2 | 57 | 1.2 m | 65% | 1.4 m |
| 12/02 | 3–4 | 193 | 2.1 m | 37% | 1.7 m |
| 12/02 | 5 or more | 72 | 3.0 m | 15% | 2.2 m |

- Passer-by: a track within one clip with a median speed of at least 0.5 m/s and at least 2 m travelled. The table includes only those passing within 6 m of the set. Cells with fewer than 5 passers-by and 11/27 (too few people for a consistent pattern) are left out.
- As the crowd grew, the gap between passers-by and the nearest stationary person did not shrink. People went around the crowd rather than squeezing through it; the standing ring effectively enlarges the floor the set occupies.
- Alternative explanations: at crowded moments, people passing close to the set may have been hidden by the crowd and not tracked, which would produce the same pattern. Through-traffic may also have gone elsewhere at busy times. Telling these apart needs a hand check of traffic around the crowd.
- Passers-by per recorded minute (whole view): 11/23 6.4, 11/27 12.4, 12/02 22.4.

## Interpretation: triangulation around the chess game

Taken together, the centre of this table is not the seats themselves but the game played on them. Standing people surround the seated players' game, and passers-by go around that crowd. Seen on the GoPro, the crowd lasts for minutes while its members keep changing.

William H. Whyte called "triangulation" the way an external stimulus — musicians, street performers — creates a social bond between strangers ([summary of The Social Life of Small Urban Spaces](https://archive.informalscience.org/sites/default/files/VSA-a0a1u5-a_5730.pdf)). Here the chess game is that stimulus, and the seats are the device that produces it. Measured only by the number of people sitting, the demand for seating at this spot looks small; it should include the people watching and the floor they occupy.

This is a frame for understanding what was observed here, not a general law tested on three days and about 63 minutes of recording.

## Looking again by camera: does the GoPro show the same?

The same analyses were run again on the GoPro Section 8 tables (`report_utils`, strict settings): same days (11/23, 12/02), same coordinate frame, same bench-left1 zone. "The seats are used between the benches, and passers-by do not cut across the set" was replicated. "More people stand than sit" and "the bigger the crowd, the further people go around" were not.

### Layer 1. The research question: is each claim replicated?

| Claim | ESP32 | GoPro | Verdict |
| --- | --- | --- | --- |
| 1. Seated people are between the two benches, on the table side | 153 of 167 at the set (front 113 / back 40) | 11/23: 106 of 119 (front 33 / back 73); 12/02: 158 of 169 (front 43 / back 115) | Replicated; the front/back split is reversed between cameras |
| 1. Sitting at the same time | Someone sitting 29–31%, two or more 5–6% | Someone sitting 63–75%, two or more 17–19% (per second) | Same direction; GoPro level more than twice as high |
| 2. More people stand than sit | Episodes at the set: standing 397 / sitting 167 | 11/23 standing 37 / sitting 119; 12/02 107 / 169 | **Not replicated** |
| 2. Standing people stay next to seated people | 27% of the time on 12/02 | 62% on 12/02, 11% on 11/23 | Replicated, stronger on the GoPro |
| 3. Passers-by do not cut across the set | Crossing 1–2% | 0–1% | Replicated |
| 3. The bigger the crowd, the further people go around | 12/02: 1.2 → 2.1 → 3.0 m | 11/23: 1.8 → 2.4 → 2.1 m; 12/02: 2.0 → 2.1 m | **Not replicated** |
| 3. Gap between passers-by and stationary people | 1.4–2.9 m | 1.5–2.6 m | Replicated |

- The two claims that were not replicated most likely reflect ESP32 limits. In 10–20 s clips, a seated person rarely reaches the strict rule's minimum duration, and traffic inside a crowd is hidden more from a low viewpoint.
- The two cameras' clocks are not synchronized, and the ESP32 recording times are unknown. They may have recorded different times of the same day, so part of the difference may be time of day.
- Only visible on the GoPro: groups at the set on 12/02 lasted a median of 16.5 s, with the 90th percentile at about 3 minutes. The median maximum size was 7 people, and a median of 9.5 different people passed through one group; 94% of groups changed membership. These are open crowds that people join and leave, not fixed groups. Per-person time at the set reached 59–77 s at the 90th percentile and 12–18 minutes at most.

### Layer 2. Does the depth of observation depend on the camera?

It does, but the difference came from how each camera recorded more than from the sensor. The share of people placed on the ground and the share of instances the rules could evaluate were similar. What differed sharply was how long one person could be followed.

| Measure (same days) | GoPro 11/23 | ESP32 11/23 | GoPro 12/02 | ESP32 12/02 |
| --- | --- | --- | --- | --- |
| Recorded (min) | 49.9 | 31.5 | 64.0 | 24.3 |
| Longest unbroken view | 8.9 min (chapter); people continue across chapters | 23 s | 8.9 min | 18 s |
| Wall-clock time | Yes | No | Yes | No |
| Share ever placed on the ground | 75% (people) | 82% (tracks) | 60% | 72% |
| Share of sitting/standing evaluated by the rules | 86% | 89% | 87% | 86% |
| Time at the set, 90th percentile / max | 59 s / 706 s | 19 s / 21 s | 77 s / 1,078 s | 11 s / 13 s |

| Rubric level | ESP32 | GoPro (tables only) | What sets the depth |
| --- | --- | --- | --- |
| L0 count, location | Yes | Yes | Mounting height (occlusion); both low (1.6–1.8 m / 2.5–2.8 m) |
| L0 time | No | Yes | Recording: continuous recording with a clock |
| L1 movement, trajectory | Yes (20 s pieces) | Yes (per person) | Recording and identity across clips |
| L2 posture | Yes | Yes | Resolution, viewpoint; evaluation rates similar |
| L2 group status | Yes (durations cut) | Yes (with durations) | Recording |
| L2 group dynamics | No | Yes (94% membership change) | Recording and identity across clips |
| L2 social participation / L3 activity | Hand labels only (VLM failed) | Not possible here (no raw footage) | Resolution, viewpoint (faces, hands, board), labels |

In short, what set the depth of observation in this study was less "which sensor" than "how long, and with what clock, it recorded". With continuous recording and timestamps, the ESP32 could also have reached the time dimension of Level 2. Level 3 (what people are doing) was not reached automatically by either camera.

Scripts and results: `gopro_compare_v10.py`, `camera_depth_v10.py`, `full_run/gopro/`.

## How far the current footage can explain

The ESP32 footage answers "where, in what posture, and with whom at the same moment". "Doing what" can only be answered by a human eye, and "for how long, changing how" cannot yet be answered.

| Rubric level | Item | Reached | Evidence |
| --- | --- | --- | --- |
| L0 Spatial presence | Count, location | Yes | Ground coordinates (same frame as the GoPro); calibration cross-check 10–30 cm |
| L0 Spatial presence | Time | Partly | Time within a clip only; no wall clock or links between clips |
| L1 Movement | Moving/stationary, trajectory | Yes | Speeds and trajectories in metres; 834 passers-by analysed |
| L2 Posture | Sitting, standing | Yes | 1,013 strict episodes from the shared rules; 10 of 12 video spot checks correct |
| L2 Group status | Co-presence, group count, size, location | Yes | DBSCAN; conclusions hold at eps 1.5 m, large-group size is sensitive to the distance |
| L2 Group status | Group duration | No | Cut by 10–20 s clips (78% of 12/02 groups touch a clip edge) |
| L2 Group dynamics | Formation, joining, arriving together | No | Needs tracks linked across clips and wall-clock time |
| L2 Social participation / L3 Activity | Watching, playing, talking, etc. | Hand labels only | 70 hand labels; Qwen3-VL-4B agreed with them only 30–47% |
| L3 Human–Human | Talking, looking | Weak | Many seated people face away; 11 of 24 seated were unclear even by hand |

Most of the limits come from the equipment rather than the analysis: short clips, low resolution and a low mounting height (1.6–1.8 m) that causes occlusion. They therefore become design criteria for the next recording: continuous recording, timestamps and a height of 4–6 m.

# Appendix: methods and supporting data

The processing, calibration and full figures behind the claims above.

## Processing results

All 267 videos were processed through the ground-coordinate stage. The stages still blocked are linking across days and the official Section 8 tables.

| Stage | Result |
| --- | --- |
| Inventory, decoding | 267 done, 0 frames missing |
| Person and pose detection | All scheduled samples done |
| ESP32 calibration | cam02a/b/c provisional calibrations done (table below) |
| Per-clip view alignment | 267 done: 226 from the first frame, 2 from the middle frame, 39 (late afternoon on 12/02) from the nearest clip |
| Tracking | Repository 4.0 method (ground coordinates + hue + stitching) on all 267, 0 errors |
| Features, Sitting/Standing rules | 5.0 positions + shared rules, unchanged |
| Linking days and clips | Blocked — needs real recording times and continuity |
| Official ESP32 Section 8 tables | Not built — no dates or times are invented |

**ESP32 calibration (2026-12-14, provisional)**

| Position | Folder | Held-out error | Camera position (x, y) · height |
| --- | --- | --- | --- |
| cam02b | cam02b_1123 | 1.4 cm | (4.4, −3.7) m · 1.7 m |
| cam02a | cam02_a1127 | 1.9 cm | (4.7, −3.6) m · 1.6 m |
| cam02c | cam02_c1202 | 4.9 cm | (4.3, −3.6) m · 1.8 m |

- Reference points: A and B are the backrest-side feet of the front bench of bench-left1. Origin A, +x toward B, so the frame is the same as the GoPro's.
- Scale: the 1.75 m bench (tape) and spans of 3–5 pavers (0.208 m each, not tape).
- Lens: the stock lens of the Hosyond ESP32-CAM OV2640 (about 66°), assumed distortion-free; provisional until a checkerboard calibration.
- Validation: the camera positions of the three days agree within 40 cm. Back-bench feet not used in the calibration agree within 10–30 cm across the three calibrations.
- The ESP32 was not at the GoPro spot but about 7 m east of it.
- The mount sagged or turned within each day (11/27 up to about 90 px and 2°; 11/23 about 37 px early on), so every clip was aligned to its reference frame before mapping to the ground.

Source videos, shared code and earlier notebooks are unchanged. Added: `align_clips_v10.py` and `ground_tracking_v10.py` in this folder, and the cam02a/b/c entries in the site settings.

## ESP32 observations

The three folders differ strongly in crowd size and posture mix. cam02_c1202 is a crowded scene with 13.9 people per frame on average; in cam02b_1123, 54% of the people whose posture could be judged were sitting.

| Measure | cam02b_1123 | cam02_c1202 | cam02_a1127 |
| --- | --- | --- | --- |
| Detected person samples | 59,599 | 202,647 | 16,584 |
| Mean people per frame | 3.3 | 13.9 | 3.8 |
| Sitting-pose samples | 27,156 | 36,154 | 3,533 |
| Upright-pose samples | 22,916 | 84,691 | 7,804 |
| Posture unknown | 16% | 40% | 32% |
| Sitting among judged postures | 54% | 30% | 31% |
| Bench candidate boxes | 12,273 | 6,699 | 3,059 |
| Seated hip inside a bench/chair box | 2,882 | 3,680 | 388 |
| Frames with two or more people | 94% | 99.5% | 88% |
| Confirmed tracklets | 1,687 | 4,987 | 566 |

How to read it:

- Numbers are detections per frame. One person is counted many times; tracklets are not unique visitors.
- Folder differences mix resolution, viewpoint, scene, time of day, occlusion and compression; they are not a camera-accuracy comparison.
- Among sitting-pose samples, the share with the hip inside a bench/chair box is about 10–11% in all three folders. This is a candidate image association, not seat occupancy; boxes can be missed, overlap or be hidden.
- Two or more people detected refers to the whole view, not to sharing a bench or being a group.
- At least one furniture candidate was detected in all 267 clips.

## Shared rule results

With ground coordinates, 1,458 of 1,672 ESP32 episodes were evaluated, and 1,013 passed the strict filter (evaluated, confidence ≥ 0.5). The earlier image-only v10 run had 0.

| Folder | Recorded (min) | Strict Sitting | Strict Standing | Of which at the bench-left1 set (Sitting / Standing) |
| --- | --- | --- | --- | --- |
| cam02b_1123 | 31.5 | 123 | 53 | 68 / 34 |
| cam02_a1127 | 7.3 | 30 | 17 | 19 / 6 |
| cam02_c1202 | 24.3 | 295 | 495 | 80 / 357 |

![Positions of strict Sitting (red) and Standing (blue) episodes by day; the black line A–B is the front bench of bench-left1](full_run/ground/esp32_strict_positions_plan.png)

- The 214 episodes not evaluated are 168 below the minimum duration and 46 that could not be evaluated, mostly because hidden legs left the folded-leg count or the displacement uncomputable.
- "At the bench-left1 set" means x −0.8 to 2.6 m, y −1 to 3 m, a provisional zone until bench polygons are drawn in site elements (3.3).
- Sitting episodes cluster in front of the front-bench seat (y 0–1.1 m, 113) and the back-bench seat (y 1.1–2 m, 40). Standing episodes cluster behind the front bench (camera side) and at the right end of the table.
- 12 episodes were checked on video: 10 sitting/standing labels were right and 1 was ambiguous; in the other, the label was right but the legs were hidden by the bench and the position was placed about 4 m too far.
- Median episode lengths are 10–17.5 s; they reflect the clip length (10–20 s), not dwell time.
- The sitting rule projects the hip at a seated height (0.5 m), so a person still standing at the start of an episode can show a large displacement and get confidence 0. This is the shared rule as designed.

## Simultaneous use of the bench-left1 set

On all three days, someone was sitting at the table (strict) about 30% of the time, and two or more people were sitting at once only 5–6% of the time. What separated the days was the standing people: on 12/02, one seated person with two or three people standing beside them was the most common scene.

![Share of frames (%) by the number of people sitting (vertical) and standing (horizontal) at the bench-left1 set at the same moment, by day](full_run/ground/copresence_bench_left1.png)

| Measure (share of frames) | 11/23 | 11/27 | 12/02 |
| --- | --- | --- | --- |
| Anyone at the set | 77% | 71% | 99% |
| At least one person sitting | 31% | 30% | 29% |
| Two or more sitting | 5% | 6% | 5% |
| Sitting and standing together | 1% | 3% | 27% |
| Standing only (nobody sitting) | 26% | 8% | 56% |
| People at once: median / 90th percentile / max | 1 / 2 / 4 | 1 / 2 / 3 | 3 / 5 / 6 |

- Method: in every processed frame, the tracks inside the set zone (x −0.8 to 2.6, y −1 to 3 m) were counted and split into sitting and standing when the moment fell inside a strict Sitting or Standing episode. People outside the strict filter count only toward the total, as "other".
- These are undercounts. Untracked detections (about 20%) are missing, and so are rows without a ground position — on 12/02, 41% of non-seated postures (legs hidden by the crowd) — so standing people are especially undercounted. Seated postures almost always had a position, but sitting that did not reach the strict minimum duration and confidence is missing.
- Script and results: `copresence_v10.py`, `full_run/ground/copresence_summary.csv`, `copresence_frames.csv.gz`.

## Group status (Scenario 1 · Level 2, DBSCAN)

On 12/02, 94% of processed frames had a group of stationary people within 2.1 m of each other, with a median group size of 4. On 11/23 it was 20% and on 11/27 48%, mostly groups of two. On all three days, most groups lasting at least 3 s were at the bench-left1 set.

![Centres of DBSCAN groups (eps 2.1 m, stationary people, lasting ≥ 3 s); marker size = group size, colour = duration](full_run/ground/groups_dbscan.png)

| Measure (eps 2.1 m, stationary people) | 11/23 | 11/27 | 12/02 |
| --- | --- | --- | --- |
| Frames with a group (co-presence) | 20% | 48% | 94% |
| Mean groups per frame | 0.20 | 0.48 | 1.30 |
| Share of people in a group | 22% | 50% | 64% |
| Largest group size: median / 90th percentile | 2 / 3 | 2 / 4 | 4 / 5 |
| Groups lasting ≥ 3 s (at bench-left1) | 26 (20) | 21 (12) | 171 (143) |
| Groups lasting ≥ 3 s with 5 or more people | 0% | 5% | 49% |
| Median group duration | 4.6 s | 6.1 s | 5.6 s |
| Groups touching a clip start or end | 35% | 90% | 78% |

- Method: DBSCAN (eps, min_samples 2) on ground positions in every frame. eps 2.1 m is the socialization distance in `Behaviors/Gathering/description.md`. Only people moving slower than 0.5 m/s were included. Within a clip, groups sharing at least half their members were linked to measure duration.
- Sensitivity: at eps 1.5 m, the order between days and the concentration at bench-left1 stay the same, but 12/02 groups of five or more fall from 49% to 16%; the size of that day's large groups depends on the distance threshold.
- Limits: neither orientation (GCFF) nor interaction is used, so this is spatial co-presence, not social groups. Durations are cut by the clip length, and group dynamics such as formation and dissolution are only visible within clips. People without a position (41% of standing postures on 12/02) are missing, so group sizes are underestimated.
- Script and results: `groups_dbscan_v10.py`, `full_run/ground/groups_summary.csv`, `groups_frames_*.csv.gz`, `groups_tracks_*.csv`.

## Social participation and activity (Scenario 1 Social Participation, Scenario 2 · Level 3, Qwen3-VL)

Hand labels of 70 people in the bench-left1 zone show that, of the 22 strictly standing, 12 were watching (observing) and 9 were in shared observation. Qwen3-VL-4B agreed with the hand labels only 30–47% of the time, so its labels are not used as results.

**Hand labels (70 people, one labeller)**

| Pipeline state | Social participation | Individual activity |
| --- | --- | --- |
| Strict standing (22) | Shared observation 9 · solitary activity 7 · associative interaction 5 · cooperative 1 | Observing 12 · resting 4 · other 3 · walking through 2 · game 1 |
| Strict sitting (24) | Solitary activity 10 · cooperative 8 · associative interaction 6 | Resting 12 · game 8 · other 2 · unclear 2 |
| Other (24) | Solitary activity 12 · shared observation 5 · cooperative 5 · associative interaction 2 | Observing 7 · resting 6 · other 6 · game 4 · walking through 1 |

- By day: 12/02 centred on the game, with 13 cooperative (playing chess) and 11 in shared observation; 11/23 had 13 in associative interaction (talking and the like); on 11/27 all 22 were solitary.
- In the human–human field, 11 seated people are unclear: they sit facing away, and their faces are not visible on the ESP32.
- With one labeller, there is no inter-rater agreement yet.

**Qwen3-VL-4B-Instruct (on a Mac; all 70 answered as JSON)**

| Field | Agreement with hand labels | Always answering the most common label | Main errors |
| --- | --- | --- | --- |
| Social participation | 30% | 41% | 44 of 70 answered as shared observation; never chose cooperative |
| Individual activity | 31% | 31% | 59 of 70 answered as observing; 12 of 13 game players seen as observing |
| Human–human | 46% | 36% | 12 of 13 talking seen as watching another person |
| Human–environment | 47% | 39% | All 23 bench sitters right, but all 14 table users also called bench seat |

- The model classified most people as "watching". For social participation it did worse than always answering the most common label.
- Files: `vlm/outputs/compare_Qwen3-VL-4B-Instruct.txt`, `labels_Qwen3-VL-4B-Instruct.csv`, `hand_labels.csv`.

## GoPro baseline

The GoPro has a provisional metric frame, so strict counts of people can be made. Camera positions differed by day, so the three rows are not added up.

| Date | Camera | Recorded (min) | People sitting | People standing |
| --- | --- | --- | --- | --- |
| 2026-12-02 | cam01c | 64.0 | 294 | 345 |
| 2026-11-23 | cam01a | 49.9 | 284 | 108 |
| 2026-11-19 | cam01b | 52.2 | 21 | 34 |

Strict filter: status evaluated, confidence ≥ 0.5, counted only, image-only excluded, temporal censoring included, latest rule version. All episodes are `partial_features`. Without a site_elements seat inventory or GoPro raw footage, people cannot be assigned to individual seats.
