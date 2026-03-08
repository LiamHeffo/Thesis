#!/bin/bash
# post.sh

#!/usr/bin/env bash
set -euo pipefail

# -------------------------- CONFIG ---------------------------------
JOB="cst"                         # e4 job name used in hist filenames
HIST_DIR="hist"                   # where Eilmer writes the hist files
AWK_SCRIPT="cp.awk"               # your awk post-processor
GNUPLOT_SCRIPT="pressure_sensor.gnuplot"

SHOT_LABEL="Donner_Thesis_Ethylene"      # output base name
S_START=26                        # starting S-index (S26, S27, ...)

# Block order is fixed; cell lists are parametrised per block.
# If a block's cell list is left empty, the script will auto-discover
# available cells for that block from ${HIST_DIR}/cst-blk-<blk>-cell-*.dat.*
BLK_ORDER=(2 3 4 5 6 7)

# Specify cells per block (space-separated). Leave "" to auto-discover.
declare -A CELLS
CELLS[2]=""
CELLS[3]=""
CELLS[4]=""
CELLS[5]=""
CELLS[6]=""
CELLS[7]=""

# Toggle whether to call e4shared first (set to 0 to skip)
RUN_E4=${RUN_E4:-1}
# -------------------------------------------------------------------

# Optional: run e4shared post-processing first
if [[ "$RUN_E4" -eq 1 ]]; then
  e4shared --post --job="$JOB" --vtk-xml --tindx-plot=all \
           --add-vars="mach,pitot,total-p,total-h"
fi

mkdir -p "$HIST_DIR"

# --- helpers ---
die() { echo "ERROR: $*" >&2; exit 1; }

latest_suffix() {
  # Usage: latest_suffix "/path/to/base.dat"
  # Returns the largest numeric suffix for files matching base.dat.*
  local base="$1"
  # shellcheck disable=SC2086
  local list
  list=$(ls -1 ${base}.* 2>/dev/null || true)
  [[ -z "$list" ]] && return 1
  echo "$list" | sed -E 's/.*\.([0-9]+)$/\1/' | sort -n | tail -1
}

discover_cells_for_block() {
  # Echo unique cell numbers available for this block, sorted ascending
  local blk="$1"
  local pat="${HIST_DIR}/${JOB}-blk-${blk}-cell-*.dat.*"
  local list
  list=$(ls -1 $pat 2>/dev/null || true)
  [[ -z "$list" ]] && return 1
  echo "$list" | sed -E "s#^.*${JOB}-blk-${blk}-cell-([0-9]+)\.dat\.[0-9]+#\1#" \
               | sort -n | uniq
}

# --- main loop ---
s_idx="$S_START"

for blk in "${BLK_ORDER[@]}"; do
  # Determine cell list: use configured list or auto-discover
  cell_list="${CELLS[$blk]-}"
  if [[ -z "${cell_list// }" ]]; then
    if ! cell_list=$(discover_cells_for_block "$blk"); then
      echo "Warning: no hist files found for block ${blk}; skipping."
      continue
    fi
  fi

  # Sort ascending numerically
  # shellcheck disable=SC2086
  readarray -t cells_sorted < <(printf "%s\n" $cell_list | tr ' ' '\n' | sort -n)

  for cell in "${cells_sorted[@]}"; do
    [[ -z "${cell// }" ]] && continue
    base="${HIST_DIR}/${JOB}-blk-${blk}-cell-${cell}.dat"

    if ! suf=$(latest_suffix "$base"); then
      echo "Warning: no files matching ${base}.* ; skipping."
      continue
    fi

    in_file="${base}.${suf}"
    out_file="${HIST_DIR}/${SHOT_LABEL}-S${s_idx}.dat"

    echo ">> blk=${blk} cell=${cell}  ->  ${in_file}  ==>  ${out_file}"
    awk -f "$AWK_SCRIPT" "$in_file" > "$out_file"

    s_idx=$((s_idx + 1))
  done
done

# Finally, plot
if [[ -f "$GNUPLOT_SCRIPT" ]]; then
  gnuplot "$GNUPLOT_SCRIPT"
else
  echo "Note: ${GNUPLOT_SCRIPT} not found; skipping gnuplot."
fi


