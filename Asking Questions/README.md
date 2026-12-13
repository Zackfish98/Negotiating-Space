# Asking Questions

Every question about the results lives here: one folder per question, not per person.

```
Asking Questions/
├── ASK_A_QUESTION.md     how to ask with Claude Code
├── question_cards/       one card per question asked (filed by Claude Code; askers don't organise these)
└── notebooks/<question>/ the notebook (or series of notebooks) that answers it, and its results
```

**One folder per question.** `notebooks/<question>/` is named for what it asks
(`notebooks/where_people_sit_at_lunch/`, not `notebooks/zach/`). It holds the notebook or the
series of notebooks for that question and their results, saved as
`<site>_<camera>_<what it shows>.png` / `.csv` (for example
`nycmancolumbuspark_cam01c_sitting_per_15min.png`).

## Two ways to ask

- **With Claude Code:** follow `ASK_A_QUESTION.md`. It files a card in `question_cards/` and
  builds the notebook in `notebooks/<question>/`.
- **Directly:** copy `../Naming_Behaviors/8.1_behavioral_map.ipynb` into `notebooks/<question>/`
  and set it to **strict** first, in its SETTINGS:

  ```python
  STATUSES = ["evaluated"]
  MIN_CONFIDENCE = 0.5
  COUNTED_ONLY = True
  INCLUDE_IMAGE_ONLY = False
  ```

**Strict is the default.** Its values are provisional: they will change once the rules are
checked against hand counts. Say in your results which settings you used.

## Rules

- **Read only `Data/Sites/<site>/reports/tables/`** (8.0's tables), and only through
  `Naming_Behaviors/report_utils.py` (`load_tables`, `select`, `intervals`, `count`, …), so
  every question counts the same way. What each column means: README.md, *The report tables*.
- **Don't edit shared code** (`report_utils.py`, the numbered scripts, `Behaviors/`). If you
  need something it doesn't do, write it in your question's folder and ask for it to be added.
- **Clear notebook outputs before committing.** Plots are rebuilt from the tables, and outputs
  can contain images of people. Saved `.png` / `.csv` results are maps and numbers only.

Results change when a new set of tables arrives. The `rule_version` column says which rule
scored each row; `instance_id` and `person_id` change between sets of tables, so compare counts
and maps, never ids.
