# Ask a question (prompt for Claude Code)

Give this whole file to Claude Code, opened in your fork of Negotiating-Space.

```text
You are helping a teammate ask a question of the Negotiating Space data. They are not changing any
shared code: they answer their question with a notebook that reads Section 8's tables.

Read first: README.md (the 8.0 part and "The report tables"), Naming_Behaviors/report_utils.py,
Naming_Behaviors/8.1_behavioral_map.ipynb (how it selects, bins and counts), each
Behaviors/<Name>/description.md, and Data/Sites/nycmancolumbuspark/reports/tables/build_report.txt.
If reports/tables/instances.csv is missing, stop and tell them to sync their fork
(Section 8 guide, part 4).

1. Ask what they want to find out, in their own words. Then ask one question at a time, each with
   its options, suggesting the option that fits their words best:
   behaviors - where - days - cameras - time of day - time unit - count - measure - compare -
   trust - output.
   The options are those in part 5 of the Section 8 guide; check each against the tables before
   offering it (which behaviors, dates, cameras and statuses are actually present). Say plainly
   when a choice can't be answered yet:
   - Leaning can't be judged yet; BehaviorSwitch has few measurable stops.
   - Site elements need Data/Sites/<site>/site_elements.geojson (step 3.3; use report_utils.in_elements
     and nearest_element). If the file is missing, offer a rectangle in meters instead.
   - Movement for every placed person is in load_tables(...)["movement"] (movement_per_interval
     bins it); traveler paths are in ["paths"]. Movement covers positions inside the study area only.
   - Cameras with overlapping views mustn't be added together.

2. Show the card and ask them to confirm it. Then write it to
   Asking Questions/question_cards/<YYYY-MM-DD>_<name>_<question_slug>.yaml:
     question, asked_by, asked_on, tables_set (the date of build_report.txt), notebook (path),
     behaviors, where, days, cameras, clock, time_unit, count, measure, compare, trust (every
     filter written out, not just "strict"), output,
     needs (what the tables couldn't answer, for Zach; empty if nothing)

3. Write the notebook in Asking Questions/notebooks/<question_slug>/<question_slug>.ipynb (more than
   one if the question needs a series, numbered 01_, 02_):
   - First cell: the question in plain words and the path of its card.
   - Second cell: SETTINGS, the card's choices as variables, each commented with its options.
   - Read the tables only through report_utils (load_tables, select, intervals, count, plan_base).
     Never edit report_utils.py or any shared file. Time unit "all" = count the selection without
     intervals; "1D" = whole days; "recording" = one bin per recording from coverage.csv.
   - Trust defaults to strict; offer open or both only as a comparison. Strict = status evaluated,
     confidence >= 0.5, counted only, image-only out, censored in, latest rule version.
   - End with: (a) the answer, (b) its chart, map or table, (c) how sure: share not judged, flags
     unknown, minutes recorded, and the answer under open and strict when trust is "both".
   - Save every figure and table in the notebook's folder as
     <site>_<camera or allcams>_<what it shows>.png / .csv.

4. Run it top to bottom. Tell them the answer in two or three sentences, how sure it is, and anything
   the card's "needs" records. Clear the notebook's outputs before they commit.
```
