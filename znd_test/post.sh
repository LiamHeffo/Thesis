#!/bin/bash
# post.sh

#!/usr/bin/env bash
set -euo pipefail

# -------------------------- CONFIG ---------------------------------
JOB="cstv2"                         # e4 job name used in hist filenames
HIST_DIR="hist"                   # where Eilmer writes the hist files
AWK_SCRIPT="cp.awk"               # your awk post-processor
GNUPLOT_SCRIPT="pressure_sensor.gnuplot"

SHOT_LABEL="HYPULSE-shot-82"      # output base name
S_START=0                        # starting S-index (S26, S27, ...)

# Block order is fixed; cell lists are parametrised per block.
# If a block's cell list is left empty, the script will auto-discover
# available cells for that block from ${HIST_DIR}/cst-blk-<blk>-cell-*.dat.*
BLK_ORDER=(1 2 3 4 5 6 7 8 9 10 11)

# Specify cells per block (space-separated). Leave "" to auto-discover.
declare -A CELLS
CELLS[1]=""
CELLS[2]=""
CELLS[3]=""
CELLS[4]=""
CELLS[5]=""
CELLS[6]=""
CELLS[7]=""
CELLS[8]=""
CELLS[9]=""
CELLS[10]=""
CELLS[11]=""

# Toggle whether to call e4shared first (set to 0 to skip)
RUN_E4=${RUN_E4:-1}
# -------------------------------------------------------------------

# --- Identify theoretical TOF history cells from config (last six after wrap) ---
# Resolve path relative to this script's directory (robust to where you invoke it)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
CONFIG_JSON="${SCRIPT_DIR}/config/cstv2.config"
# Fallback to CWD if needed
if [[ ! -f "$CONFIG_JSON" && -f "./config/cstv2.config" ]]; then
  CONFIG_JSON="./config/cstv2.config"
fi

declare -a TOF_BC=()
if [[ -f "$CONFIG_JSON" ]]; then
  # Extract "index block cell" triples
  mapfile -t _triples < <(awk '
    /"history-cell-[0-9]+"/ && /\[/ {
      # e.g.  "history-cell-25": [2, 38],
      gsub("[\",]", "", $0);
      # tokens: history-cell-25: [2, 38]
      for (i=1;i<=NF;i++) {
        if ($i ~ /history-cell-[0-9]+/) {
          split($i, a, /-/); idx=a[length(a)];
        }
        if ($i ~ /^\[/) {
          gsub("\\[","",$i); blk=$i;
          gsub(",","",$(i+1)); cell=$(i+1);
          break;
        }
      }
      if (idx != "" && blk != "" && cell != "") {
        printf("%d %d %d\n", idx, blk, cell);
      }
    }
  ' "$CONFIG_JSON" | sort -n -k1,1)

  # Find first wrap (cell decreases), then take the last six
  prev_cell=""; wrap_i=""
  for line in "${_triples[@]}"; do
    read -r idx blk cell <<<"$line"
    if [[ -n "${prev_cell}" && "$cell" -lt "$prev_cell" && -z "${wrap_i}" ]]; then
      wrap_i="$idx"; break
    fi
    prev_cell="$cell"
  done

  if [[ -n "${wrap_i}" ]]; then
    mapfile -t _tail < <(printf "%s\n" "${_triples[@]}" | awk -v w="$wrap_i" '$1>=w{print}' | tail -n 6)
  else
    mapfile -t _tail < <(printf "%s\n" "${_triples[@]}" | tail -n 6)
  fi

  for line in "${_tail[@]}"; do
    read -r idx blk cell <<<"$line"
    TOF_BC+=("${blk}:${cell}")
  done

  echo "[post.sh] Detected TOF history cells: ${TOF_BC[*]}"
else
  echo "[post.sh] WARNING: cannot find cstv2.config (looked for ${SCRIPT_DIR}/config/cstv2.config and ./config/cstv2.config). Skipping TOF tagging."
fi

# Nounset-safe check for (blk,cell)
is_tof_cell() {
  local _b="${1-}"; local _c="${2-}"
  [[ -n "${_b}" && -n "${_c}" ]] || return 1
  local _key="${_b}:${_c}"
  local pair
  for pair in "${TOF_BC[@]}"; do
    [[ "${pair}" == "${_key}" ]] && return 0
  done
  return 1
}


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
    if is_tof_cell "$blk" "$cell"; then
      out_file="${HIST_DIR}/${SHOT_LABEL}-S${s_idx}_TOF-b${blk}-c${cell}.dat"
    else
      out_file="${HIST_DIR}/${SHOT_LABEL}-S${s_idx}.dat"
    fi


    echo ">> blk=${blk} cell=${cell}  ->  ${in_file}  ==>  ${out_file}"
    awk -f ./helper_files/"$AWK_SCRIPT" "$in_file" > "$out_file"

    s_idx=$((s_idx + 1))
  done
done

# Finally, plot
if [[ -f "$GNUPLOT_SCRIPT" ]]; then
  gnuplot "$GNUPLOT_SCRIPT"
else
  echo "Note: ${GNUPLOT_SCRIPT} not found; skipping gnuplot."
fi





