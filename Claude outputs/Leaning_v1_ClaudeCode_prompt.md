# Claude Code prompt: ship Leaning v1 (draft)

Paste everything below the line into Claude Code, run from the Negotiating-Space repo root.

---

Ship the new behavior **Leaning v1 (draft)**, defined with the Describing Behavior skill on 2026-12-12. Make exactly the changes below, nothing else. **Do not commit or push** (behavior definitions stay off the public repo). After writing, validate both JSON files with `python -c "import json; json.load(open(...))"`, check that every new `features.csv` row has 8 fields with the csv module, and show me a `git status` / `git diff --stat`.

## 1. Create `Behaviors/Leaning/rules.json`

```json
{
  "behavior": "leaning",
  "version": 1, "status": "draft", "created": "2026-12-12", "updated": "2026-12-12",
  "profile": "Obsidian Vault/BP) Leaning.md",
  "scope": "individual",
  "window_s": 5,
  "episodes": {"merge_windows": true, "min_duration_s": 8, "max_duration_s": null, "output_duration": true},
  "conditions": [
    {"any_of": [
      {"feature": "leg_tilt_window", "op": ">=", "value": 15, "tolerance": 5,
       "basis": {"type": "words", "text": "legs not directly vertical when stationary; which direction does not matter; a lean of 15-20 degrees is an initial cue"},
       "threshold_source": "deliberated", "threshold_note": "against the camera model's true vertical at that spot; fades across 10-20; improved in training"},
      {"feature": "torso_tilt_window", "op": ">=", "value": 15, "tolerance": 5,
       "basis": {"type": "words", "text": "torso similarly bent from normal standing position"},
       "threshold_source": "deliberated", "threshold_note": "same as the legs; an upright torso is within ~10 deg; improved in training"}
     ],
     "role": "required",
     "any_of_note": "either tilt cue passes; confidence from the stronger one"},
    {"feature": "balance_offset", "op": ">", "value": 0.05, "tolerance": 0.03, "role": "required",
     "basis": {"type": "words", "text": "would not otherwise be able to support themselves if an object was not there; a body not being able to support itself stationary in a prolonged position"},
     "threshold_source": "deliberated",
     "threshold_note": "past the ankles plus a foot-length allowance (no toe/heel keypoints); ~8 cm on an average adult, clears keypoint jitter; forearm leans on railings land near the edge at medium confidence; improved in training",
     "fallback": {"all_of": [
        {"feature": "torso_tilt_window", "op": ">=", "value": 15, "tolerance": 5},
        {"feature": "support_contact", "op": "==", "value": ["object", "surface"], "tolerance": 0}
       ],
       "confidence_cap": 0.5,
       "basis": {"type": "words", "text": "when the feet are hidden, torso tilt plus contact stand in; training will help understand it"},
       "threshold_source": "deliberated",
       "threshold_note": "cap below Sitting/Standing's 0.7: without the balance check a lean can't be told from a hunch; inert until support_contact can see rails, walls and planters"}},
    {"feature": "episode_displacement", "op": "<=", "value": 0.6, "tolerance": 0.2, "role": "required",
     "basis": {"type": "words", "text": "stationary; the same rule for moving position as sitting and standing"},
     "threshold_source": "deliberated", "threshold_note": "a couple of feet from episode start; measured from body, not box"},
    {"feature": "posture_duration", "op": ">=", "value": 8, "tolerance": 0, "role": "required",
     "basis": {"type": "words", "text": "a bit more of a settle; we can get more nuanced later"},
     "threshold_source": "deliberated", "threshold_note": "longer than Sitting/Standing's 5 s"},
    {"feature": "posture_hold_ratio", "op": ">=", "value": 0.7, "tolerance": 0.1, "role": "supporting",
     "basis": {"type": "words", "text": "held in that position over time"},
     "threshold_source": "deliberated", "threshold_note": "the posture condition here is the tilt cue"},
    {"feature": "support_contact", "op": "==", "value": ["object", "surface"], "tolerance": 0, "role": "supporting",
     "basis": {"type": "words", "text": "without having to rely on tagging the objects themselves; the object only confirms"},
     "threshold_source": "deliberated"}
  ],
  "exclusions": [
    {"feature": "mobility_device", "op": "==", "value": ["wheelchair", "bicycle", "scooter"],
     "basis": {"type": "words", "text": "none of these would count"},
     "threshold_note": "canes and walkers left to training: the rate of the movement and body position will be more of a cue"},
    {"feature": "person_support", "op": "==", "value": true,
     "basis": {"type": "words", "text": "leaning on another person does not count"},
     "threshold_note": "about 0.5 m, touching distance; starting value, we will see"},
    {"when": "hip_angle_window < 125 and folded_leg_count >= 1",
     "basis": {"type": "words", "text": "sliding deep down a wall is in the sitting position"},
     "threshold_note": "Sitting's edge; bent knees required so a deep forward lean on a low railing (hips past 125, legs straight) is not excluded"}
  ],
  "confusions": [
    {"looks_like": "sitting", "name": "not_complete_sit", "when": "hip_angle_window between 125 and 160 and folded_leg_count >= 1", "action": "flag",
     "note": "if someone's bum is being used as the support it is sitting; perches inferred from hip and knee bend"},
    {"looks_like": "standing", "name": "hunch", "when": "tilt cue passes and balance_offset within tolerance of 0.05", "action": "flag",
     "note": "tilted but the weight is barely past the feet"}
  ],
  "flags": [
    {"name": "hidden_legs", "when": "leaning and visible_leg_count < 2", "note": "feet hidden; fallback used if available; lower confidence; review"},
    {"name": "fallback_used", "when": "balance_offset unknown and fallback passes", "note": "confidence capped at 0.5; review"}
  ],
  "outputs": ["posture_duration"],
  "confidence": {"required_all": true, "supporting_weight": 0.5},
  "needs_features": ["leg_tilt_window", "torso_tilt_window", "balance_offset", "person_support", "episode_displacement", "posture_duration", "posture_hold_ratio", "support_contact", "mobility_device", "hip_angle_window", "folded_leg_count", "visible_leg_count"],
  "notes": [
    "any_of is an addition to the base schema: a required group where one member must pass (the two tilt cues)",
    "fallback here uses all_of (two features together), extending Sitting/Standing's single-feature fallback",
    "exclusions may use a 'when' expression (like confusions) when two features decide together",
    "all tilt is measured against the camera model's true vertical, the same correction as the shoulder fallback",
    "leans toward or away from the camera are mostly invisible in 2D; a 3D lift of the pose would recover them",
    "purpose: catch times when someone could potentially use a seat but doesn't have one; tagged regardless of setting, the context of the place is incorporated in the analysis after 8.0",
    "Sitting's leaning look-alike is to be replaced by a 'not complete sit' flag (separate revision, Sitting v4)"
  ]
}
```

## 2. Create `Behaviors/Leaning/config.json`

```json
{
  "name": "leaning",
  "type": "rule",
  "status": "draft",
  "perception": ["detection", "tracking", "pose", "homography", "objects"],
  "features_needed": ["leg_tilt_window", "torso_tilt_window", "balance_offset", "person_support", "episode_displacement", "posture_duration", "posture_hold_ratio", "support_contact", "mobility_device", "hip_angle_window", "folded_leg_count", "visible_leg_count"],
  "builds_on": [],
  "outputs": {"simplified": "rules.json", "neural": null}
}
```

## 3. Create `Behaviors/Leaning/description.md`

```markdown
# Leaning

> Someone resting on an object they would not otherwise be able to support themselves without: legs not directly vertical and/or the torso bent from normal standing, held with a bit more of a settle. The body tells you; the object doesn't need to be tagged.

- Version 1 · draft · type: rule
- Rule: [rules.json](rules.json)
- Full profile (meaning, reasoning, log): Obsidian `BP) Leaning`
```

## 4. Edit `Detection/features/features.csv`

**a.** Change one definition (line 16). Old row:

```
posture_hold_ratio,ratio 0-1,episode,pose,planned,Share of episode frames meeting the behavior's hip-angle condition,sitting,2026-11-15
```

New row:

```
posture_hold_ratio,ratio 0-1,episode,pose,planned,Share of episode frames meeting the behavior's posture condition (hip angle for Sitting/Standing; tilt cue for Leaning),sitting,2026-11-15
```

**b.** Append these four rows at the end (keep the file's existing line endings):

```
leg_tilt_window,degrees,window,pose+homography,planned,"Window median angle between the line from the ankle midpoint to the hip midpoint and true vertical at that spot (through the camera model); confident keypoints only",leaning,2026-12-12
torso_tilt_window,degrees,window,pose+homography,planned,"Window median angle between the line from the hip midpoint to the shoulder midpoint and true vertical at that spot (through the camera model); confident keypoints only",leaning,2026-12-12
balance_offset,ratio of body height,window,pose+homography,planned,"Window median distance from the estimated weight point (segment midpoints weighted by standard shares of body weight) to the nearest edge of the feet area (ankles plus a foot-length allowance; no toe or heel keypoints), divided by the person's height, against true vertical through the camera model; positive = outside the feet; only sees leans across the camera's view",leaning,2026-12-12
person_support,bool,window,track+pose,planned,"Another tracked person is within about 0.5 m, on the side the person's weight point leans toward",leaning,2026-12-12
```

## 5. Create `/Users/temp/Documents/Obsidian Vault/BP) Leaning.md`

Set `family:` to whatever value `BP) Standing.md` uses in its frontmatter (open it first; if it has none, leave the line out). Don't touch `Cards/Behavioral Profiles Index.md`; weekly housekeeping rebuilds it.

```markdown
---
se-contexts:
  - Behavioral Profiles
behavior: leaning
family: <same as BP) Standing.md>
status: draft
version: 1
created: 2026-12-12
updated: 2026-12-12
rules_json: Negotiating-Space/Behaviors/Leaning/rules.json
---

# Leaning

## In my words
Someone leaning on an object that they would not otherwise be able to support themselves on if the object was not there. Leaning can take many forms; the body shows it: legs not directly vertical when stationary (which direction does not matter, but a lean of 15-20 degrees is an initial cue), and/or the torso similarly bent from a normal standing position. A body not being able to support itself stationary in a prolonged position like that, with a bit more of a settle. This helps in understanding behavior without having to rely on tagging the objects themselves.

Goal: to catch times when someone could potentially use a seat but doesn't have one. Tagging something as leaning is helpful regardless of setting; the context of the place informs why the person might be leaning, in the analysis after 8.0.

## What it isn't / look-alikes
- Standing with a hand or hip on a railing when they could stand without it: Standing. "Would not otherwise be able to support themselves" is the cutoff on the standing side.
- If someone's bum is being used as the support, it is no longer leaning and is now sitting. A perch is flagged on Sitting as a "not complete sit": times when the sitting is occurring but maybe not that comfortably.
- Back against a wall, sliding down deep: in the sitting position (Sitting, with "squat, no seat").
- Bending over to tie a shoe: doesn't count.
- Leaning on another person (two people leaning on each other, a child on a parent), a cane or a walker: none of these count.

## Examples and counterexamples
- Counts: back against a wall with the feet out; a shoulder against a pole; forearms on a railing with the torso tipped forward.
- Doesn't: hand resting on a railing while standing upright; tying a shoe; perching on a ledge (Sitting); leaning on a person.

## Conceptual Underpinning of Rule
An understanding of a body not being able to support itself stationary in a prolonged position: if the object weren't there, the person couldn't hold the position. Reading this from the body helps in understanding behavior without having to rely on tagging the objects themselves.

## Precedents

## The rule
| Basis | Feature | Condition | Why this threshold |
|---|---|---|---|
| words: legs not directly vertical, 15-20 deg | leg_tilt_window | >= 15 deg, tol 5 (either tilt cue) | his number; true vertical via camera model |
| words: torso similarly bent from normal standing | torso_tilt_window | >= 15 deg, tol 5 (either tilt cue) | "similarly"; upright torso within ~10 deg; improved in training |
| words: would not otherwise be able to support themselves | balance_offset | > 0.05 of body height past ankles + foot allowance, tol 0.03 | clears jitter; railing leans at medium confidence; improved in training |
| words: hidden feet (fallback) | torso_tilt_window + support_contact | >= 15 deg and object/surface; cap 0.5 | can't tell a lean from a hunch without the balance check |
| words: stationary, as Sitting/Standing | episode_displacement | <= 0.6 m, tol 0.2 | a couple of feet |
| words: a bit more of a settle | posture_duration | >= 8 s | longer than Sitting/Standing's 5 s |
| words: held over time | posture_hold_ratio | >= 0.7 (supporting) | as Sitting/Standing |
| words: object only confirms | support_contact | object / surface (supporting) | |

Time window: 5 s, episodes merged, min 8 s. Exclusions: mobility device (wheelchair, bicycle, scooter); person_support; hips past Sitting's 125 deg edge with knees bent (deep wall slide). Look-alikes flagged: not complete sit (hips 125-160 and a folded leg), hunch (tilted but weight barely past the feet). Flags: hidden legs, fallback used.

## Gap between understanding and rule
- Leans toward or away from the camera are mostly invisible in 2D (needs: 3D pose lift, a 3D balance_offset)
- Forearm leans on railings sit near the balance edge; possible second path "torso forward, hips not pushed back" (needs: a counterbalance feature)
- The bum isn't seen touching anything; perches are inferred from hip and knee bend
- Hidden-feet fallback is inert until support_contact can see rails, walls and planters (needs: support_contact, site surfaces)
- Canes and walkers: the rate of the movement and body position will be more of a cue; trained later
- Why someone leans: the context of the place, incorporated in the analysis after 8.0

## Features
- Used: episode_displacement, posture_duration, posture_hold_ratio (definition generalized to "posture condition"), support_contact, mobility_device, hip_angle_window, folded_leg_count, visible_leg_count
- New: leg_tilt_window, torso_tilt_window, balance_offset, person_support

## Notes / Open Questions
- Built from scratch on the pose keypoints: no trained model of balance exists off the shelf; training on annotations comes on top.
- The pose model has ankles but no toes or heels: "past the feet" means past the ankles plus a foot allowance.
- person_support's 0.5 m is a starting value: we will see.
- Schema additions: any_of (either tilt cue), all_of fallback, exclusion by 'when' expression.
- Separate revisions: Sitting v4 (its leaning look-alike becomes the "not complete sit" flag); Standing's leaning look-alike could point to this rule; BehaviorSwitch lists Leaning as a future switch target.

## Log
- v1 · 2026-12-12 · first definition
```
