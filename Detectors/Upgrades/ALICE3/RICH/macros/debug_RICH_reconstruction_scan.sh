#!/usr/bin/env bash
set -Eeuo pipefail
# Plot existing scan results using the standalone reconstruction debug script.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# ==================== USER PLOT CONFIGURATION ====================
SIM_DIR=""; TAG_PREFIX=scan; SELECT=available; MODE=both; OUT=""
# Empty values inherit the settings in debug_RICH_reconstruction.sh.
AERO_P_MAX=""; AERO_P_BINS=""   # e.g. 10; 50
GAS_P_MAX=""; GAS_P_BINS=""     # e.g. 5; 25
MAX_EVENTS=""; MIN_ENTRIES_RMS=""
MIN_HOUGH_PHOTONS=""          # Empty inherits standalone default (4); 1 = original selection
NO_PDF=false; DRY_RUN=false
# For lower edges, other histogram ranges and style, edit the AXIS_RULES
# and USER PLOT CONFIGURATION blocks of debug_RICH_reconstruction.sh.
# ================================================================
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: ./debug_RICH_reconstruction_scan.sh [simulation_directory] [options]
  --cases available|all|01,02,...,07   Default: available (existing complete cases)
  --tag-prefix TAG                    Input tag prefix (default scan)
  --mode both|aerogel|gas             Default both
  --output DIR                       Fresh output parent (relative to the working directory or absolute)
  --aerogel-p-max N                   Aerogel momentum upper edge [GeV/c]
  --aerogel-p-bins N                  Aerogel momentum bins
  --gas-p-max N                       Gas momentum upper edge [GeV/c]
  --gas-p-bins N                      Gas momentum bins
  --max-events N                      First N stored events (0 = all)
  --min-entries-rms N                 Minimum entries per residual slice
  --min-hough-photons N               Minimum Hough-selected clusters for aerogel angle (inherits default 4; 1 = original)
  --no-pdf                            PNG instead of PDF
  --dry-run                           Print selected commands; create nothing
  --help, -h                          Show help
Default simulation directory: alice3_rich_test_generation, relative to the working directory.
Default output: <simulation>_debug_reconstruction_scan_<prefix> (sibling), timestamp if it exists.
Unspecified plot settings are inherited from debug_RICH_reconstruction.sh.
Only reads existing reconstruction ROOT files. Never repeats reconstruction.
HELP
}
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0;;
    --no-pdf) NO_PDF=true;;
    --dry-run) DRY_RUN=true;;
    --cases|--tag-prefix|--mode|--output|--aerogel-p-max|--aerogel-p-bins|--gas-p-max|--gas-p-bins|--max-events|--min-entries-rms|--min-hough-photons)
      [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
      case "$1" in
        --cases) SELECT=$2;; --tag-prefix) TAG_PREFIX=$2;; --mode) MODE=$2;; --output) OUT=$2;;
        --aerogel-p-max) AERO_P_MAX=$2;; --aerogel-p-bins) AERO_P_BINS=$2;;
        --gas-p-max) GAS_P_MAX=$2;; --gas-p-bins) GAS_P_BINS=$2;;
        --max-events) MAX_EVENTS=$2;; --min-entries-rms) MIN_ENTRIES_RMS=$2;;
        --min-hough-photons) MIN_HOUGH_PHOTONS=$2;;
      esac; shift;;
    -*) fail "Unknown option: $1";;
    *) [[ -z $SIM_DIR ]] || fail 'Specify only one simulation directory'; SIM_DIR=$1;;
  esac; shift
done
[[ $SELECT == available || $SELECT == all || $SELECT =~ ^0[1-7](,0[1-7])*$ ]] || fail 'Invalid --cases'
[[ $MODE == both || $MODE == aerogel || $MODE == gas ]] || fail 'Invalid --mode'
[[ $TAG_PREFIX =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'Invalid tag prefix'
for n in "$AERO_P_BINS" "$GAS_P_BINS" "$MIN_ENTRIES_RMS"; do
  [[ -z $n || ( $n =~ ^[0-9]+$ && $n =~ [1-9] ) ]] || fail 'Bins and RMS minimum must be positive integers'
done
for n in "$AERO_P_MAX" "$GAS_P_MAX"; do
  [[ -z $n || ( $n =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ && $n =~ [1-9] ) ]] || fail 'Momentum upper edge must be positive'
done
[[ -z $MIN_HOUGH_PHOTONS || ( $MIN_HOUGH_PHOTONS =~ ^[0-9]+$ && $MIN_HOUGH_PHOTONS =~ [1-9] && ${#MIN_HOUGH_PHOTONS} -le 9 ) ]] || fail "Minimum Hough photons must be a positive integer (1 = original selection)"
[[ -z $MAX_EVENTS || $MAX_EVENTS =~ ^[0-9]+$ ]] || fail 'Invalid event limit'
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
[[ -d $SIM_DIR ]] || fail "Simulation directory not found: $SIM_DIR"
SIM_DIR=$(cd -- "$SIM_DIR" && pwd -P)
PLOT="$SCRIPT_DIR/debug_RICH_reconstruction.sh"
[[ -f $PLOT ]] || fail "Missing $PLOT"
# Exact tag names from scan_RICH_reconstruction.sh.
CASES=(
 '01|truth_vertex_both'
 '02|truth_midpoint_both'
 '03|geometric_both'
 '04|truth_midpoint_single'
 '05|geometric_single'
 '06|geometric_both_gate3'
 '07|geometric_both_allrings'
)
ACTIVE=()
for entry in "${CASES[@]}"; do
  IFS='|' read -r id name <<< "$entry"
  [[ $SELECT == available || $SELECT == all || ,$SELECT, == *,$id,* ]] || continue
  tag="${TAG_PREFIX}_${id}_${name}"
  missing=()
  for radiator in aerogel gas; do
    [[ $MODE == both || $MODE == "$radiator" ]] || continue
    f="$SIM_DIR/o2sim_recoRCH_${radiator}_${tag}.root"
    if [[ ! -f $f || ! -s $f ]]; then missing+=("$f"); fi
  done
  if ((${#missing[@]})); then
    if [[ $SELECT == available ]]; then printf '[skip] %s: missing required ROOT input(s)\n' "$tag"; continue; fi
    fail "Missing or empty ${missing[*]}"
  fi
  ACTIVE+=("$tag")
done
((${#ACTIVE[@]})) || fail 'No completed cases found for this prefix and mode'
if [[ -z $OUT ]]; then
  OUT="$(dirname -- "$SIM_DIR")/$(basename -- "$SIM_DIR")_debug_reconstruction_scan_${TAG_PREFIX}"
  if [[ -e $OUT || -L $OUT ]]; then
    base="${OUT}_$(date +%Y%m%d_%H%M%S)"; OUT=$base; i=1
    while [[ -e $OUT || -L $OUT ]]; do OUT="${base}_$i"; ((i+=1)); done
  fi
else
  [[ $OUT == /* ]] || OUT="$PWD/$OUT"
fi
[[ ! -e $OUT && ! -L $OUT ]] || fail "Output already exists: $OUT"
ARGS=(--mode "$MODE")
if [[ -n $AERO_P_MAX ]]; then ARGS+=(--aerogel-p-max "$AERO_P_MAX"); fi
if [[ -n $AERO_P_BINS ]]; then ARGS+=(--aerogel-p-bins "$AERO_P_BINS"); fi
if [[ -n $GAS_P_MAX ]]; then ARGS+=(--gas-p-max "$GAS_P_MAX"); fi
if [[ -n $GAS_P_BINS ]]; then ARGS+=(--gas-p-bins "$GAS_P_BINS"); fi
if [[ -n $MAX_EVENTS ]]; then ARGS+=(--max-events "$MAX_EVENTS"); fi
if [[ -n $MIN_ENTRIES_RMS ]]; then ARGS+=(--min-entries-rms "$MIN_ENTRIES_RMS"); fi
if [[ -n $MIN_HOUGH_PHOTONS ]]; then ARGS+=(--min-hough-photons "$MIN_HOUGH_PHOTONS"); fi
if [[ $NO_PDF == true ]]; then ARGS+=(--no-pdf); fi
printf '[plot scan] Input: %s\n[plot scan] Output: %s\n[plot scan] Cases: %s; mode: %s\n' "$SIM_DIR" "$OUT" "${#ACTIVE[@]}" "$MODE"
if [[ $DRY_RUN == false ]]; then
  command -v root-config >/dev/null || fail 'Load your O2/ROOT environment first'
  mkdir -p -- "$(dirname -- "$OUT")"; mkdir -- "$OUT"
fi
for tag in "${ACTIVE[@]}"; do
  cmd=(bash "$PLOT" "$SIM_DIR" --tag "$tag" --output "$OUT/reconstruction_debug_${tag}" "${ARGS[@]}")
  printf '\n[plot scan] %s\n  ' "$tag"; printf '%q ' "${cmd[@]}"; printf '\n'
  if [[ $DRY_RUN == false ]]; then "${cmd[@]}"; fi
done
printf '\n[plot scan] %s: %s cases.\n' "$([[ $DRY_RUN == true ]] && echo 'Dry run' || echo 'Completed')" "${#ACTIVE[@]}"
