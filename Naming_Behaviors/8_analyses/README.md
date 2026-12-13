# 8_analyses: your own questions

Every analysis of the results lives here, one folder per person: `8_analyses/<name>/`.
Start from a copy of `../8.1_behavioral_map.ipynb` or `../8.2_quality.ipynb`.

- **Read only `Data/Sites/<site>/reports/tables/`** (8.0's tables), and only through
  `Naming_Behaviors/report_utils.py` (`load_tables`, `select`, `intervals`, `count`, …), so
  everyone counts the same way.
- **Don't edit shared code** (`report_utils.py`, the numbered scripts, `Behaviors/`). If you
  need something it doesn't do, write it in your own folder and ask for it to be added.
- **Clear notebook outputs before committing.** Plots are rebuilt from the tables, and outputs
  can contain images of people.

Results change when a new set of tables arrives. The `rule_version` column says which rule
scored each row.
