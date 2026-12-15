#!/bin/zsh
# Hero maps re-run after the stage 3 overnight run (HANDOFF_hero_maps.md §5), unattended.
# usage: hero_maps_chain.sh <stage3 runner python pid>
# 1. waits for the runner to exit; 2. gate: 7.0-7.3 (cam02c + cam01c) and 8.0 done in that run, 8.0 tables newer than
# the run's start; 3. the five steps in order, each logged; stops at the first failure (nothing is worked around).
# Writes Outputs/stage3/hero_maps/chain.log and status.txt (ok / stopped: why).
cd "$(dirname $0)/../.." || exit 1
ROOT=$(pwd)
PY=/opt/anaconda3/envs/AffectiveVision/bin/python
JUP=/opt/anaconda3/envs/AffectiveVision/bin/jupyter
OUT="$ROOT/Test/detection_stitching_test/Outputs/stage3/hero_maps"
mkdir -p "$OUT"
LOG="$OUT/chain.log"
BM="Asking Questions/notebooks/behavioral_map_cam01c_vs_cam02c"
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
stop() { say "STOPPED: $*"; echo "stopped: $*" > "$OUT/status.txt"; exit 1; }

say "waiting for the stage 3 runner (pid $1) to finish"
while kill -0 $1 2>/dev/null; do sleep 60; done
say "runner finished"

# gate
$PY - <<'EOF' >> "$LOG" 2>&1 || stop "gate failed: 7.0-7.3 or 8.0 did not succeed in tonight's run (see chain.log)"
import json, os, datetime, sys
S = json.load(open("Test/detection_stitching_test/Outputs/stage3/state.json"))
need = [f"{k}|{c}|camera" for c in ("cam02c", "cam01c") for k in ("7.0", "7.1", "7.2", "7.3")] + ["8.0|all|tables"]
missing = [k for k in need if k not in S["done"]]
start = datetime.datetime.fromisoformat(S["started"]).timestamp()
t = "Data/Sites/nycmancolumbuspark/reports/tables/"
stale = [f for f in ("instances.csv", "build_report.txt", "movement.csv.gz") if os.path.getmtime(t + f) < start]
print("gate: missing", missing, "stale", stale)
sys.exit(1 if missing or stale else 0)
EOF
say "gate passed: 7.0-7.3 (both cameras) and 8.0 succeeded; 8.0 tables newer than the run's start"
echo "running" > "$OUT/status.txt"

run_nb() {  # execute in place (headless), keep a copy of the executed notebook, then clear outputs
  local nb="$1" tag="$2"
  say "step $tag: $nb"
  caffeinate -i $JUP nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 \
    --ExecutePreprocessor.kernel_name=python3 "$nb" >> "$LOG" 2>&1 || {
      cp "$nb" "$OUT/failed_$tag.ipynb" 2>/dev/null
      $JUP nbconvert --clear-output --inplace "$nb" >> "$LOG" 2>&1
      stop "step $tag failed: $nb (executed copy with the error: $OUT/failed_$tag.ipynb)"; }
  cp "$nb" "$OUT/executed_$tag.ipynb"
  $JUP nbconvert --clear-output --inplace "$nb" >> "$LOG" 2>&1
  say "step $tag ok"
}
run_py() {
  local f="$1" tag="$2"
  say "step $tag: python3 $f"
  caffeinate -i $PY "$f" > "$OUT/step_$tag.txt" 2>&1 || stop "step $tag failed: $f (output: $OUT/step_$tag.txt)"
  cat "$OUT/step_$tag.txt" >> "$LOG"
  say "step $tag ok"
}
date '+%s' > "$OUT/started_epoch"
run_nb "Asking Questions/camera_depth_distance/00_setup.ipynb" 1
run_nb "$BM/behavioral_map_cam01c_vs_cam02c.ipynb" 2
run_py "$BM/rebuild_levels.py" 3
run_py "$BM/regen_detect_outputs.py" 4
run_py "$BM/paths_all_behaviors.py" 5
say "all five steps ok"
echo "ok" > "$OUT/status.txt"
