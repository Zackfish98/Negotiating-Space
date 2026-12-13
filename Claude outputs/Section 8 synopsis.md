# Negotiating Space: synopsis for building section 8 (8.0 Report, 9.0 Flags)

*Written 2026-12-12, at the end of the chat where step 7 was finished. Starting point for a new chat
about 8.0 and 9.0.*

## How work is done in this project

- Repo: `/Users/temp/Documents/GitHub/Negotiating-Space`. Obsidian vault: `/Users/temp/Documents/Obsidian Vault`
  (behavioral profiles `BP) <Behavior>.md`).
- Claude does not edit the repo or vault from chat. Changes go out as **Claude Code prompts** that
  Zach runs. Prompts are kept in `Claude outputs/`.
- Rule changes (meaning, thresholds, flags) go through the **Describing Behavior skill**. Each
  shipped change bumps the version in the profile, `rules.json` and `description.md`, and adds a log line.
- Scripts follow the `build_homography.py` pattern: a SETTINGS block, press Run, no Terminal input.
  Main steps are X.0; minor scripts are X.1, X.2.

## Pipeline as it stands

| Step | What | Notes |
|---|---|---|
| 4.0 | detect (YOLOv8-pose), track on the ground plane, stitch | shared foot point with 5.0; untrusted detections (legs cut off) hold the last trusted position and match by box overlap + hue; join reasons: open, obstruction, exit, stop, same_spot |
| 4.1 | check tracks | maps + report in `<camera>/checks/<clip>/` |
| 4.2 | 3D pose lift (MotionBERT-Lite) | angles and ratios only; 5.0 doesn't read it yet |
| 4.3 | join-check clips | labelled clips + `checklist.csv` for checking joins by eye |
| 5.0 / 5.1 | features / feature checks | registry `Detection/features/features.csv` |
| 7.0 | **assembles the day** (`person_id` across continuous chapters, clock time) + **height map** | day table: `Data/Sites/<site>/rule_results/day/<site>_<date>_<camera>_day.csv` (columns include `counted`, `image_only`, `position_quality_*`) |
| 7.1 | single rules, per person per day | skips layered behaviors (`builds_on`) |
| 7.2 | route map (from Traveling Through ≥ 0.8, scored without the route signal) | per camera position |
| 7.3 | layered behaviors (BehaviorSwitch) + Traveling Through re-scored with routes | |
| **8.0** | **reports: to build** | docstring is stale (still says it writes to `Naming_Behaviors/Outputs/`, per camera) |
| **9.0** | **flags + review: to build** | |

Rule results: `Data/Sites/<site>/rule_results/` (file names carry site, date, camera). The reference
maps (`<camera>/height_map/`, `<camera>/route_map/`) are git-ignored.

## Behaviors (all draft)

| Behavior | Version | Unit | Notes |
|---|---|---|---|
| Traveling Through | v1 | one per person (track rule) | flags: slow_pace, seated_moving, interruption, partial_view |
| Sitting | v3 | episodes (5 s windows merged) | hidden-legs fallback: shoulders vs the local standing height (height map) ≤ 0.8, confidence capped at 0.7; flags: hidden_legs, squat_no_seat, ground_sitting |
| Standing | v2 | episodes | same fallback, shoulders ≥ 0.9; flags: hidden_legs, hunch |
| BehaviorSwitch | v2 | one per stop (7.3) | "seems to be traveling through, then stops and switches" to Standing/Sitting. Back-to-back postures within 2 m are one stop; posture sequence recorded; outcome paused / ended / unclear; the approach is the walk before the stop |

Folders also exist for Leaning, Gathering, Running and Strolling (stubs or in progress).

## 8.0: decided

- **For Zach, exploratory.** A tool for understanding the data and finding what he wants to get at, not a polished export.
- **Format:** a **notebook**, the first default version. Reports will change depending on what he's looking at.
- **What it shows:** numbers and instances of behaviors, as **tables, graphs and maps of movement**.
- **Instances for Sitting:** the **number of people who sat, plus when and where they sat**.
- **Two views:**
  - a **timeline** with all behaviors together in **15-minute chunks**, comparable across recordings and days
  - the same events **isolated**, one behavior at a time
- **Overlaps and disagreements are shown**, not resolved (e.g. Sitting and Standing at once, posture flicker). They feed 9.0.
- **Scope:** **per location**, all days stitched together, then **split per day**. Camera positions cam01a/b/c share one ground frame (origin at bench corner A, +x toward B; positions agree within about 0.1–0.3 m).
- **Location:** reads `Data/Sites/<site>/rule_results/` and writes to `Data/Sites/<site>/reports/`. Images are allowed in 8.0.
- **Headcounts:** only people with `counted = True` (image-only people are kept but not counted). Fragments must never inflate headcounts.
- **Time-based measures** (behavior-minutes per place, occupancy) and place-based readings ("someone walked here before this stop") are **on hold**; revisit if needed.
- **Flags sorted by kind:**
  - *findings* (`slow_pace`, `squat_no_seat`, `ground_sitting`, BehaviorSwitch outcomes and posture sequences) → reported in 8.0
  - *data quality* (`partial_view`) → a quality summary
  - *check the call* (`hidden_legs`, `hunch`, `seated_moving`, all confusions) → 9.0
- **Later:** merging rule and learned (`model.pt`) versions of a behavior.

## 8.0: open

- **Zach is writing a full list of how and what he wants from the reports.** Build from that.
- A starting set of views proposed earlier, to react to:
  - counts per behavior per 15-minute chunk, per day
  - duration distributions for Sitting and Standing
  - a map of where each behavior happens
  - Traveling Through paths over the route map
  - BehaviorSwitch posture sequences and outcomes
  - a table of disagreements
- What an instance is for the other behaviors (proposal: Traveling Through = per person, BehaviorSwitch = per stop).
- Whether plain durations (how long sits last) belong in the reports, given time-based measures are on hold.

## 9.0: decided

- Queues only **check-the-call** flags, plus disagreements (posture flicker cases belong here).
- Review is set up for **CVAT**.
- **Answers:** a small tweak becomes labelled examples / calibration (`threshold_source: calibrated`); a major change in understanding goes back through the Describing Behavior skill. Answers never silently change a rule.
- **One reviewer per case:** people fork the repo and build their own analysis.
- Image retention isn't a concern yet (initial calibration of the chain).
- Open question carried from the 9.0 docstring: how flag answers thread back into each behavior's folder.

## Can the counts be trusted yet? Not fully

**Step 1, check by eye (done, 2026-12-12)**, `cam01c/checks/join_check_2026-12-12/checklist.csv`:
- stop joins: 9 of 10 right
- held stretches: 10 of 10 right, but one switched between two people sitting side by side
- chapter links: 30 of 30 right

Zach's notes showed long sitters split into many person_ids (the all-day sitter had 8), because of breaks inside chapters.

**Step 2, fixes (run 2026-12-12):**
- same-spot rejoin (stationary piece, ≤ 0.6 m, ≤ 30 s, hue)
- holds that stick to one person
- estimated ground points for people hidden behind people

Second check, `cam01c/checks/join_check_2026-12-12_2/checklist.csv`:
- **same_spot: 10 of 10 right**
- held-switch case: now right
- estimated-point "what-if" joins: **7 of 10 right, 3 wrong** (merged different people)

Estimated points failed the accuracy bar: hold-out validation gave a **median error of 2.4 m, p90 5.3 m** (the bar was a p90 under about 2 m). So `ESTIMATED_IN_STITCHING = False`: estimates guide tracking with a large uncertainty but don't join tracks.

After the re-run:
- 01aa: 1,021 tracks (from 1,081)
- the day: 7,360 persons, 4,029 counted

Whether Zach's same-person groups now each come out as one person_id was in Claude Code's report, which isn't saved in the repo.

**Step 3, hand count in CVAT (not started).** This is what puts an error band on 8.0's counts.
- Template from earlier: `Data/Sites/nycmancolumbuspark/cam01a/review/label_S1_2fps/` (README + pre-fill).
- cam01c has no quiet period (23–29 people per frame). Proposed stretches:
  - 01ae 0:00–2:00 (lightest)
  - 01ad 2:00–4:00 (middle)
  - 01ab 6:00–8:00 (busiest)
- Plan:
  - **full identity labelling** on 01ad 2:00–4:00 at 1 fps, giving fragments per person, merges and misses
  - **sitters only** on all three, giving people who sat: pipeline vs hand count, plus "can't tell"
- A scoring notebook in `Test/count_check/`. The prompt for this is in the previous chat; ask for it again if needed.

## Other open threads

- **Crowds:** about a third of detections have legs hidden by other people. The camera at about 2.5 m, looking 24–30° down, is the root cause. **Capture higher** next time (4–6 m, steeper).
  - Group dynamics (being built separately) could carry people through crowds ("groups as containers").
  - 3D check G (distance from body size, 2D vs 3D skeleton) has not been run; it may improve estimated points.
- **BehaviorSwitch** is still barely measurable: few tracks include the walk-in before a stop.
- **01aa, 14–19 s:** no detections and all tracks restart; probably a camera bump. The background-shift result wasn't reviewed. Calibration is marked provisional (v2).
- `dwell_radius` is left as it is (Gathering is being worked out elsewhere).
- **Sitting legs-hidden cases with no foot point** stay "can't tell" (accepted misses). Show them next to sit counts.
