#!/usr/bin/env bash
set -Eeuo pipefail
# Run beside the latest external run_RICH_reconstruction.sh and debug_RICH_reconstruction.sh.
# Reuses the same simulation, digitized tracks and clusters for every case.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# ================= USER CONFIGURATION =================
SIM_DIR=""; MAX_EVENTS=0; CLUSTERS=o2sim_clustersRCH.root
TAG_PREFIX=scan; DEBUG=true; DRY_RUN=false
FORCE=false          # true = replace existing outputs for selected cases only
# Enable/disable individual cases here (or select with --cases).
RUN_01=true  # truth association, true emission point, both surfaces
RUN_02=true  # truth association, midpoint, both surfaces
RUN_03=true  # geometric association, midpoint, both surfaces
RUN_04=true  # truth association, midpoint, one surface sufficient
RUN_05=true  # geometric association, midpoint, one surface sufficient
RUN_06=false # optional: case 03 with 3 sigma hypothesis gate
RUN_07=false # optional: case 03 with all gas rings
# Keep these fixed across the scan.
SIGMA=5
HOUGH_WIDTH_SIGMA=4; HOUGH_STEP_MRAD=1; HOUGH_MIN_MRAD=40; HOUGH_MAX_MRAD=240
GAS_TIME_WINDOW_NS=0; GAS_ANNULUS_EDGES_CM=0,0.32,0.70,1.05,1.40,2.00
COVERAGE=16; N_AEROGEL=1.03; N_GAS=1.0006; N_RESIN=1.41
# ======================================================
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: ./scan_RICH_reconstruction.sh [simulation_directory] [options]
  Default directory: alice3_rich_test_generation (relative to the working directory)
  --cases LIST        Comma-separated case IDs (e.g. 02,03,05); all = 01..07
  --max-events N      First N events per case (default 0 = all)
  --clusters FILE    Existing cluster file (relative to simulation directory or absolute)
  --tag-prefix TAG   Prefix for all output tags (default scan)
  --no-debug         Skip standalone debug plots
  --force            Remove existing selected-case reconstruction outputs and debug folders before rerunning
  --dry-run          Print commands without executing or creating files
  --help, -h         Show help
Default cases (01..05):
  01 truth / true emission / both references
  02 truth / midpoint / both references
  03 geometric / midpoint / both references
  04 truth / midpoint / single reference sufficient
  05 geometric / midpoint / single reference sufficient
Optional cases:
  06 like 03, with 3 sigma hypothesis gate (aerogel only)
  07 like 03, with all polar rings (gas only)
No simulation, digitization, or clusterization is repeated. Existing results
are protected by default. Use --force to replace them or a new --tag-prefix to keep them.
HELP
}
SELECT=""
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0;;
    --no-debug) DEBUG=false;;
    --force) FORCE=true;;
    --dry-run) DRY_RUN=true;;
    --cases|--max-events|--clusters|--tag-prefix)
      [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
      case "$1" in
        --cases) SELECT=$2;; --max-events) MAX_EVENTS=$2;;
        --clusters) CLUSTERS=$2;; --tag-prefix) TAG_PREFIX=$2;;
      esac; shift;;
    -*) fail "Unknown option: $1";;
    *) [[ -z $SIM_DIR ]] || fail 'Specify only one simulation directory'; SIM_DIR=$1;;
  esac; shift
done
[[ $MAX_EVENTS =~ ^[0-9]+$ ]] || fail 'Invalid event limit'
[[ $FORCE == true || $FORCE == false ]] || fail 'FORCE must be true or false'
[[ $TAG_PREFIX =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'Invalid tag prefix'
if [[ -n $SELECT ]]; then
  [[ $SELECT == all || $SELECT =~ ^0[1-7](,0[1-7])*$ ]] || fail 'Use --cases 01,02,...,07 or all'
  for id in 01 02 03 04 05 06 07; do
    if [[ $SELECT == all || ,$SELECT, == *,$id,* ]]; then printf -v "RUN_$id" true; else printf -v "RUN_$id" false; fi
  done
fi
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
RECO="$SCRIPT_DIR/run_RICH_reconstruction.sh"
PLOT="$SCRIPT_DIR/debug_RICH_reconstruction.sh"
# id|name|association|emission|both references|angular gate sigma|gas same ring
CASES=(
 '01|truth_vertex_both|truth|true|true|0|true'
 '02|truth_midpoint_both|truth|midpoint|true|0|true'
 '03|geometric_both|geometric|midpoint|true|0|true'
 '04|truth_midpoint_single|truth|midpoint|false|0|true'
 '05|geometric_single|geometric|midpoint|false|0|true'
 '06|geometric_both_gate3|geometric|midpoint|true|3|true'
 '07|geometric_both_allrings|geometric|midpoint|true|0|false'
)
ACTIVE=()
for entry in "${CASES[@]}"; do
  id=${entry%%|*}; flag=RUN_$id
  [[ ${!flag} == true || ${!flag} == false ]] || fail "$flag must be true or false"
  if [[ ${!flag} == true ]]; then ACTIVE+=("$entry"); fi
done
((${#ACTIVE[@]})) || fail 'No cases selected'
if [[ $DRY_RUN == false ]]; then
  [[ -d $SIM_DIR ]] || fail "Simulation directory not found: $SIM_DIR"
  SIM_DIR=$(cd -- "$SIM_DIR" && pwd -P)
  [[ -f $RECO ]] || fail "Missing $RECO"
  if [[ $DEBUG == true ]]; then [[ -f $PLOT ]] || fail "Missing $PLOT"; fi
  cluster_path=$CLUSTERS; [[ $cluster_path == /* ]] || cluster_path="$SIM_DIR/$cluster_path"
  [[ -s $cluster_path && -f $cluster_path ]] || fail "Missing or empty $cluster_path"
  for f in o2sim_geometry.root o2sim_Kine.root o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root; do
    [[ -s $SIM_DIR/$f ]] || fail "Missing or empty $SIM_DIR/$f"
  done
  for exe in o2-rich-reconstruct-aerogel o2-rich-reconstruct-gas; do command -v "$exe" >/dev/null || fail "Missing $exe (load the O2 environment)"; done
  if [[ $DEBUG == true ]]; then command -v root-config >/dev/null || fail 'Missing root-config (load the O2 environment)'; fi
  # Check all selected output paths before the first reconstruction.
  for entry in "${ACTIVE[@]}"; do
    IFS='|' read -r id name association emission both gate ring <<< "$entry"
    tag="${TAG_PREFIX}_${id}_${name}"
    for radiator in aerogel gas; do
      for f in "o2sim_recoRCH_${radiator}_${tag}.root" "o2sim_recoRCH_${radiator}_${tag}.root.partial" "reconstruction_${radiator}_${tag}.log"; do
        path="$SIM_DIR/$f"
        if [[ -e $path || -L $path ]]; then
          [[ $FORCE == true ]] || fail "Output exists: $path (use --force, select other cases or use a new --tag-prefix)"
          [[ ! -d $path || -L $path ]] || fail "Expected an output file, found directory: $path"
          [[ ! $path -ef $cluster_path ]] || fail "Refusing to remove cluster input: $path"
        fi
      done
    done
    if [[ $DEBUG == true ]]; then
      out="${SIM_DIR%/}_debug_reconstruction_scan_${TAG_PREFIX}/reconstruction_debug_${tag}"
      if [[ -e $out || -L $out ]]; then
        [[ $FORCE == true ]] || fail "Output exists: $out (use --force or a new --tag-prefix)"
        # Do not remove a plot directory containing the chosen cluster input.
        for p in "$(realpath -- "$cluster_path")" "$(realpath -s -- "$cluster_path")"; do
          [[ $p != "$out" && $p != "$out/"* ]] || fail "Refusing to remove debug output containing the cluster input: $out"
        done
      fi
    fi
  done
fi
run(){ printf '  '; printf '%q ' "$@"; printf '\n'; if [[ $DRY_RUN == false ]]; then "$@"; fi; }
printf '[scan] Simulation: %s\n[scan] Clusters: %s\n[scan] Selected cases: %s; max events: %s (0 = all)\n' "$SIM_DIR" "$CLUSTERS" "${#ACTIVE[@]}" "$MAX_EVENTS"
for entry in "${ACTIVE[@]}"; do
  IFS='|' read -r id name association emission both gate ring <<< "$entry"
  tag="${TAG_PREFIX}_${id}_${name}"
  printf '\n[case %s] %s\n' "$id" "$tag"
  if [[ $FORCE == true ]]; then
    echo '[force] Replacing existing outputs for this case only'
    for radiator in aerogel gas; do
      for f in "o2sim_recoRCH_${radiator}_${tag}.root" "o2sim_recoRCH_${radiator}_${tag}.root.partial" "reconstruction_${radiator}_${tag}.log"; do
        run rm -f -- "$SIM_DIR/$f"
      done
    done
    if [[ $DEBUG == true ]]; then
      run rm -rf -- "${SIM_DIR%/}_debug_reconstruction_scan_${TAG_PREFIX}/reconstruction_debug_${tag}"
    fi
  fi
  run bash "$RECO" "$SIM_DIR" --clusters "$CLUSTERS" --tag "$tag" --max-events "$MAX_EVENTS" \
    --association "$association" --emission "$emission" --require-both-references "$both" \
    --association-nsigma "$gate" --gas-same-ring "$ring" \
    --single-photon-resolution-mrad "$SIGMA" --hough-width-sigma "$HOUGH_WIDTH_SIGMA" \
    --hough-step-mrad "$HOUGH_STEP_MRAD" --hough-min-mrad "$HOUGH_MIN_MRAD" --hough-max-mrad "$HOUGH_MAX_MRAD" \
    --gas-time-window-ns "$GAS_TIME_WINDOW_NS" --gas-annulus-edges-cm "$GAS_ANNULUS_EDGES_CM" \
    --coverage-samples "$COVERAGE" --n-aerogel "$N_AEROGEL" --n-gas "$N_GAS" --n-resin "$N_RESIN" --no-debug
  if [[ $DEBUG == true ]]; then
    run bash "$PLOT" "$SIM_DIR" --tag "$tag" --max-events 0 --output "${SIM_DIR%/}_debug_reconstruction_scan_${TAG_PREFIX}/reconstruction_debug_${tag}"
  fi
done
printf '\n[scan] %s: %s cases.\n' "$([[ $DRY_RUN == true ]] && echo 'Dry run' || echo 'Completed')" "${#ACTIVE[@]}"
