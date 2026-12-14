# VLM labels for the bench-left1 set (Scenario 1 Social Participation, Scenario 2 L3 Activity)

1. `build_vlm_samples.py` (done 2026-12-14): 70 people in the bench-left1 zone, per day stratified by the pipeline's
   state (strict sitting / strict standing / other), one per clip+track. `samples/` shows people: git-ignored.
2. `run_qwen3vl.py` on the Mac (mps). Start with `--limit 5` to check speed and output, then the full run.
3. Hand check: open `samples/label_tool.html` in a browser (local file, nothing uploaded), label at least 30 samples before looking at the model answers, Export -> save as `samples/hand_labels.csv`.
4. `compare_vlm.py --model <name>`: agreement with the hand check, labels by pipeline state and by DBSCAN group size.
The model labels are not results until the hand check says how often they are right.
