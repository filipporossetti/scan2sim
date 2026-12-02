#!/bin/bash
# What is running, on which GPU, and what each scene has delivered so far.
#
# Usage: bash status.sh [-w]      (-w = refresh every 30 s)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
OUT="$SCAN2SIM_ROOT/output"

progress(){                 # last announced stage, and progress inside it
  local t; t=$(tail -c 20000 "$1" | tr '\r' '\n')
  echo "$t" | grep -a "^\[[0-9][0-9]:.*===" | tail -1 | sed 's/.*=== //;s/ ===.*//'
  echo "$t" | grep -aoE "Processed file \[[0-9]+/[0-9]+\]" | tail -1
  echo "$t" | grep -aoE "Matching block \[[0-9]+/[0-9]+" | tail -1
  echo "$t" | grep -aoE "Registering image #[0-9]+ \([0-9]+\)" | tail -1
  echo "$t" | grep -aoE "[0-9]+/(18000|30000|3001) \[[^]]*\]" | tail -1
}

show(){
  echo "=== $(date '+%H:%M:%S') ==="
  local found=0 f s age state d
  for f in "$OUT"/*/pipeline.log "$OUT"/*/isaac_scene.log "$OUT"/*/splat_inria.log; do
    [ -f "$f" ] || continue
    s=$(basename "$(dirname "$f")"); age=$(( $(date +%s) - $(stat -c %Y "$f") ))
    [ "$age" -gt 86400 ] && continue          # only what moved in the last day
    state="idle"; [ "$age" -lt 180 ] && state="RUNNING"
    printf "\n  [%s] %-20s %-16s updated %s ago\n" "$state" "$s" "$(basename "$f")" \
      "$( [ $age -lt 60 ] && echo "${age}s" || echo "$((age/60))min" )"
    progress "$f" | grep -av "^$" | sed 's/^/      /'
    grep -a "!! FAILED" "$f" | tail -1 | sed 's/^/      /'
    grep -aq "########## DONE" "$f" && echo "      COMPLETE"
    found=1
  done
  [ "$found" = 0 ] && echo "  no pipeline active in the last 24 h"

  echo; echo "  --- deliverables ---"
  for d in "$OUT"/*/; do
    s=$(basename "$d"); local row=""
    for k in 1_mesh 2_gaussians 3_overlay 4_urdf 5_isaac_usd; do
      [ -n "$(ls -A "$d$k" 2>/dev/null)" ] && row+=" ${k%%_*}" || row+=" -"
    done
    [ "$row" = " - - - - -" ] || printf "      %-24s%s\n" "$s" "$row"
  done

  echo; echo "  --- processes ---"
  ps -eo args | grep -E "[c]olmap |[t]rain\.py|[m]esh_extract|[e]xport_isaac|[r]ender_isaac" \
    | cut -c1-90 | sed 's/^/      /'
  ps -eo args | grep -qE "[c]olmap |[t]rain\.py|[m]esh_extract|[e]xport_isaac" || echo "      none running"
  echo "  --- GPU ---"
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/      /'
}

if [ "$1" = "-w" ]; then while true; do clear; show; sleep 30; done; else show; fi
