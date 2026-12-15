#!/bin/zsh
# Battery guard for an unattended run: every 120 s read `pmset -g batt`; on battery at <= 10% stop the given PIDs
# (only those) and write Outputs/RUN_STATUS.md. Exits when the watched run (first PID) ends.
# usage: battery_guard.sh <run pid> [more pids...]
OUT="$(dirname $0)/Outputs"; LOG="$OUT/battery_guard.log"
while kill -0 $1 2>/dev/null; do
  b=$(pmset -g batt 2>/dev/null)
  pct=$(echo "$b" | grep -o '[0-9]*%' | head -1 | tr -d '%')
  if [ -z "$pct" ]; then echo "$(date '+%F %T') guard could not read the battery" >> "$LOG";
  else
    echo "$(date '+%F %T') ${pct}% $(echo "$b" | grep -o 'discharging\|charging\|charged\|AC attached' | head -1)" >> "$LOG"
    if echo "$b" | grep -q discharging && [ "$pct" -le 10 ]; then
      kill "$@" 2>/dev/null
      { echo "# Run status"; echo; echo "Stopped by the battery guard at $(date '+%F %T'), battery ${pct}% (discharging)."; echo;
        echo "Finished units are cached in Outputs/cache (stage 1 runs, seg/head crops, stage 2 measurements, stage 2b cuts)."; echo;
        echo "Resume: cd Test/detection_stitching_test && caffeinate -i python3 build_notebook.py --run"; } > "$OUT/RUN_STATUS.md.tmp"
      mv "$OUT/RUN_STATUS.md.tmp" "$OUT/RUN_STATUS.md"
      exit 0
    fi
  fi
  sleep 120
done
