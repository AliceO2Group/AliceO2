#!/bin/sh
# Portable entry point, following the ALICE3 Fluence shell conventions.
# Execute directly or with sh/bash; source from bash, zsh or ksh93.
# The implementation uses Bash 3.2+ (including the macOS system Bash).
# For other sourcing shells, set RICH_SCRIPT_PATH to this file's full path.
# Only exported environment settings are passed to the workflow.
(
  set -eu
  _rich_script_path=${RICH_SCRIPT_PATH:-}
  if [ -z "$_rich_script_path" ]; then
    if [ -n "${BASH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${BASH_SOURCE[0]}"')
    elif [ -n "${ZSH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${(%):-%x}"')
    elif [ -n "${KSH_VERSION:-}" ]; then
      _rich_script_path=$(eval 'printf "%s" "${.sh.file}"' 2>/dev/null || true)
      [ -n "$_rich_script_path" ] || _rich_script_path=$0
    else
      _rich_script_path=$0
    fi
  fi
  case "$_rich_script_path" in
    */*) ;;
    *)
      if [ -f "$_rich_script_path" ]; then
        _rich_script_path=./$_rich_script_path
      else
        _rich_script_path=$(command -v "$_rich_script_path" 2>/dev/null || true)
      fi;;
  esac
  # In a generic POSIX shell, $0 is not the sourced filename.
  case "${_rich_script_path##*/}" in
    sh|-sh|dash|-dash|ash|-ash|bash|-bash|zsh|-zsh|ksh|-ksh|ksh93|-ksh93) _rich_script_path=;;
  esac
  [ -f "$_rich_script_path" ] || _rich_script_path=
  if [ -z "$_rich_script_path" ]; then
    printf '%s\n' 'ERROR: cannot locate this RICH script; execute it or set RICH_SCRIPT_PATH to its full path.' >&2
    exit 1
  fi
  # Do not propagate the explicit override to nested RICH scripts.
  unset RICH_SCRIPT_PATH
  if ! command -v bash >/dev/null 2>&1; then
    printf '%s\n' 'ERROR: Bash 3.2 or newer is required.' >&2
    exit 1
  fi
  # Feed the implementation through a separate descriptor, preserving stdin
  # and avoiding command-line length limits for embedded C++/Python code.
  exec bash -c 'source /dev/fd/3' "$_rich_script_path" "$@" 3<<'RICH_BASH_BODY'
set -Eeuo pipefail
# Canonical RICH launcher. Run in the compiled O2 environment.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DEBUG_OUT=""; INVOCATION_DIR=$PWD
# By default reuse clusters; --clusterize explicitly creates clusters from digits.
# Relative input paths are interpreted from the invocation directory.
# Reconstruction controls (CLI options override these defaults).
SIM_DIR=""; ASSOCIATION=geometric; SIGMA=5; MAX_EVENTS=0; EMISSION=midpoint
REQUIRE_BOTH_REFERENCES=true
ASSOCIATION_NSIGMA=0  # 0 disables the mass-hypothesis gate
HOUGH_WIDTH_SIGMA=4; HOUGH_STEP_MRAD=1; HOUGH_MIN_MRAD=40; HOUGH_MAX_MRAD=240
HOUGH_PRESELECTION=${HOUGH_PRESELECTION:-true}; HOUGH_COARSE_XY=${HOUGH_COARSE_XY:-100}; HOUGH_COARSE_Z=${HOUGH_COARSE_Z:-50}; HOUGH_COARSE_TIME=${HOUGH_COARSE_TIME:-3}
HOUGH_MAX_ANGLE=${HOUGH_MAX_ANGLE:-280}; HOUGH_TIME_NSIGMA=${HOUGH_TIME_NSIGMA:-2}
ML_ENVELOPE_XY=${ML_ENVELOPE_XY:-100}; ML_ENVELOPE_Z=${ML_ENVELOPE_Z:-30}; ML_ENVELOPE_TIME=${ML_ENVELOPE_TIME:-3}
GAS_TIME_SIGMA_MODEL=${GAS_TIME_SIGMA_MODEL:-combined}
GAS_SAME_RING=true; GAS_TIME_WINDOW_NS=0
GAS_ANNULUS_EDGES_CM=0,0.32,0.70,1.05,1.40,2.00
COVERAGE=16; TAG=""; DEBUG=true; CLUSTERS=o2sim_clustersRCH.root
DIGITS=digits_full.root; REUSE=true
N_AEROGEL=1.03; N_GAS=1.0006; N_RESIN=1.41
ANGULAR_FILE=""; GAS_ORIGIN_CUT=0; GAS_TIME_NSIGMA=${GAS_TIME_NSIGMA:-2}; GAS_SPTR_FILE=""; GAS_SPTR_NS=""
KEEP_DCR_IN_TRUTH=false; HOUGH_UNIQUE_CHANNELS=false; AVAILABILITY_DIGITS=""; AVAILABILITY_REFERENCE=track-time
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: ./run_RICH_reconstruction.sh [simulation_directory] [options]
  Default directory: alice3_rich_test_generation (working directory)
  --association truth|geometric       Both reconstructions (default geometric)
  --single-photon-resolution-mrad N   Aerogel single-photon resolution (default 5)
  --emission midpoint|true           Aerogel emission point (default midpoint; true requires truth)
  --require-both-references true|false  Require same track at both surfaces (default true)
  --single-photon-resolution-file FILE  Ring [tile] angular sigma in rad (overrides fixed)
  --gas-origin-mode real|ideal         No radius cut / legacy 107 cm MC cut
  --gas-origin-cut-cm N                Custom MC production radius cut (0 off)
  --gas-time-nsigma N                  Gas timing cut in combined photon/track sigma units (default 2; 0 off)
  --gas-time-sigma-model combined|sptr  Default combined
  --gas-sptr-file FILE                 Optional gas timing sigma table, ns
  --gas-sptr-ns N                      Optional fixed gas timing sigma, ns
  --keep-dcr-in-truth                  Include pure dark pulses in truth association
  --hough-unique-channels              One pulse per SiPM for Hough transform
  --availability-digits FILE          Digit file created with --save-pulse-stream
  --availability-reference track-time|gate-start
  --association-nsigma N              Aerogel hypothesis gate (default 0 = off)
  --hough-preselection true|false     Default true; false restores original Hough selection
  --hough-coarse-xy-cm N              Default 100 (0 off)
  --hough-coarse-z-cm N               Default 50, directional (0 off)
  --hough-coarse-time-ns N            Default 3 (0 off)
  --hough-max-angle-mrad N            Default 280 (0 off)
  --hough-time-nsigma N               Default 2, combined photon/track sigma (0 off)
  --ml-envelope-xy-cm N               Default 100 (0 unlimited)
  --ml-envelope-z-cm N                Default 30 (0 unlimited)
  --ml-envelope-time-ns N             Default 3 (0 unlimited)
  --hough-width-sigma N               Full window width (default 4)
  --hough-step-mrad N                 Scan step (default 1)
  --hough-min-mrad N                  First lower edge (default 40)
  --hough-max-mrad N                  Exclusive last lower edge (default 240)
  --gas-same-ring true|false          Restrict gas to same polar ring (default true)
  --gas-time-window-ns N              Gas time gate (default 0 = off)
  --gas-annulus-edges-cm CSV           Six gas annulus edges (default 0,0.32,0.70,1.05,1.40,2.00)
  --max-events N                      First N events for both reconstructions (default 0 = all)
  --coverage-samples N                Gas static coverage sampling (default 16; 0 = off)
  --digits FILE                       Input digits for clusterization (default digits_full.root)
  --reuse-clusters                    Use existing clusters (default)
  --clusterize                        Create clusters from digits first
  --debug-output DIR                  Plot destination (default sibling of generation)
  --clusters FILE                     Cluster input/output (default o2sim_clustersRCH.root)
  --n-aerogel N                       Aerogel effective index (default 1.03)
  --n-gas N                           Gas effective index (default 1.0006)
  --n-resin N                         Resin/active Si index (default 1.41)
  --tag TAG                           Output suffix for additional runs (e.g. geometric)
  --no-debug                          Skip PDF debug plots
  --help, -h                          Show this help
Reuses clusters unless --clusterize is given, then runs aerogel and gas
reconstruction separately, and plots both unless --no-debug is given.
Relative filenames are resolved within the simulation directory.
Existing results are never overwritten. Use --tag to keep multiple configurations.
HELP
}
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0;;
        --no-debug) DEBUG=false;;
        --reuse-clusters) REUSE=true;;
        --clusterize) REUSE=false;;
        --debug-output) [[ $# -ge 2 ]] || fail "Missing --debug-output"; DEBUG_OUT=$2; shift;;
        --keep-dcr-in-truth) KEEP_DCR_IN_TRUTH=true;;
        --hough-unique-channels) HOUGH_UNIQUE_CHANNELS=true;;
        --hough-preselection|--hough-coarse-xy-cm|--hough-coarse-z-cm|--hough-coarse-time-ns|--hough-max-angle-mrad|--hough-time-nsigma|--ml-envelope-xy-cm|--ml-envelope-z-cm|--ml-envelope-time-ns|--gas-time-sigma-model|--association|--single-photon-resolution-mrad|--emission|--max-events|--coverage-samples|--clusters|--digits|--n-aerogel|--n-gas|--n-resin|--tag|--require-both-references|--association-nsigma|--hough-width-sigma|--hough-step-mrad|--hough-min-mrad|--hough-max-mrad|--gas-same-ring|--gas-time-window-ns|--gas-annulus-edges-cm|--single-photon-resolution-file|--gas-origin-cut-cm|--gas-origin-mode|--gas-time-nsigma|--gas-sptr-file|--gas-sptr-ns|--availability-digits|--availability-reference)
            [[ $# -ge 2 ]] || fail "Missing value for $1"
            case "$1" in
                --hough-preselection) HOUGH_PRESELECTION=$2;;
                --hough-coarse-xy-cm) HOUGH_COARSE_XY=$2;;
                --hough-coarse-z-cm) HOUGH_COARSE_Z=$2;;
                --hough-coarse-time-ns) HOUGH_COARSE_TIME=$2;;
                --hough-max-angle-mrad) HOUGH_MAX_ANGLE=$2;;
                --hough-time-nsigma) HOUGH_TIME_NSIGMA=$2;;
                --ml-envelope-xy-cm) ML_ENVELOPE_XY=$2;;
                --ml-envelope-z-cm) ML_ENVELOPE_Z=$2;;
                --ml-envelope-time-ns) ML_ENVELOPE_TIME=$2;;
                --gas-time-sigma-model) GAS_TIME_SIGMA_MODEL=$2;;
                --association) ASSOCIATION=$2;;
                --single-photon-resolution-mrad) SIGMA=$2;;
                --emission) EMISSION=$2;;
                --max-events) MAX_EVENTS=$2;;
                --coverage-samples) COVERAGE=$2;;
                --clusters) CLUSTERS=$2;;
                --digits) DIGITS=$2;;
                --n-aerogel) N_AEROGEL=$2;;
                --n-gas) N_GAS=$2;;
                --n-resin) N_RESIN=$2;;
                --tag) TAG=$2;;
                --require-both-references) REQUIRE_BOTH_REFERENCES=$2;;
                --association-nsigma) ASSOCIATION_NSIGMA=$2;;
                --hough-width-sigma) HOUGH_WIDTH_SIGMA=$2;;
                --hough-step-mrad) HOUGH_STEP_MRAD=$2;;
                --hough-min-mrad) HOUGH_MIN_MRAD=$2;;
                --hough-max-mrad) HOUGH_MAX_MRAD=$2;;
                --gas-same-ring) GAS_SAME_RING=$2;;
                --gas-time-window-ns) GAS_TIME_WINDOW_NS=$2;;
                --gas-annulus-edges-cm) GAS_ANNULUS_EDGES_CM=$2;;
                --single-photon-resolution-file) ANGULAR_FILE=$2;;
                --gas-origin-cut-cm) GAS_ORIGIN_CUT=$2;;
                --gas-origin-mode) case "$2" in real) GAS_ORIGIN_CUT=0;; ideal) GAS_ORIGIN_CUT=107;; *) fail 'Invalid gas origin mode';; esac;;
                --gas-time-nsigma) GAS_TIME_NSIGMA=$2;;
                --gas-sptr-file) GAS_SPTR_FILE=$2;;
                --gas-sptr-ns) GAS_SPTR_NS=$2;;
                --availability-digits) AVAILABILITY_DIGITS=$2;;
                --availability-reference) AVAILABILITY_REFERENCE=$2;;
            esac
            shift;;
        -*) fail "Unknown option: $1";;
        *) [[ -z "$SIM_DIR" ]] || fail 'Specify only one simulation directory'; SIM_DIR=$1;;
    esac
    shift
done
[[ $ASSOCIATION == truth || $ASSOCIATION == geometric ]] || fail 'Invalid --association'
[[ $EMISSION == midpoint || $EMISSION == true ]] || fail 'Invalid --emission'
[[ $EMISSION != true || $ASSOCIATION == truth ]] || fail 'True emission requires truth association'
[[ $SIGMA =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ && $SIGMA =~ [1-9] ]] || fail 'Resolution must be a positive number in mrad'
[[ $MAX_EVENTS =~ ^[0-9]+$ && $COVERAGE =~ ^[0-9]+$ && $TAG =~ ^[a-zA-Z0-9_-]*$ ]] || fail 'Invalid event limit, coverage or tag'
for v in "$REQUIRE_BOTH_REFERENCES" "$GAS_SAME_RING" "$HOUGH_PRESELECTION"; do
    [[ $v == true || $v == false ]] || fail 'Boolean options require true or false'
done
[[ $GAS_TIME_SIGMA_MODEL == combined || $GAS_TIME_SIGMA_MODEL == sptr ]] || fail "Invalid gas time sigma model"
for v in "$HOUGH_COARSE_XY" "$HOUGH_COARSE_Z" "$HOUGH_COARSE_TIME" "$HOUGH_MAX_ANGLE" "$HOUGH_TIME_NSIGMA" "$ML_ENVELOPE_XY" "$ML_ENVELOPE_Z" "$ML_ENVELOPE_TIME" "$ASSOCIATION_NSIGMA" "$HOUGH_WIDTH_SIGMA" "$HOUGH_STEP_MRAD" "$HOUGH_MIN_MRAD" "$HOUGH_MAX_MRAD" "$GAS_TIME_WINDOW_NS" "$GAS_TIME_NSIGMA" "$N_AEROGEL" "$N_GAS" "$N_RESIN"; do
    [[ $v =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || fail "Invalid numeric parameter: $v"
done
for v in "$HOUGH_WIDTH_SIGMA" "$HOUGH_STEP_MRAD"; do [[ $v =~ [1-9] ]] || fail 'Hough step and width must be positive'; done
awk -v lo="$HOUGH_MIN_MRAD" -v hi="$HOUGH_MAX_MRAD" 'BEGIN {exit !(hi+0>lo+0)}' || fail 'Hough maximum must exceed minimum'
awk -v a="$N_AEROGEL" -v g="$N_GAS" -v r="$N_RESIN" 'BEGIN {exit !(a+0>1 && g+0>=1 && r+0>=1)}' || fail "Invalid refractive indices"
awk -v edges="$GAS_ANNULUS_EDGES_CM" 'BEGIN {n=split(edges,a,","); if(n!=6)exit 1; for(i=1;i<=n;i++){if(a[i]!~/^([0-9]+([.][0-9]*)?|[.][0-9]+)$/)exit 1; if(i==1 && a[i]+0!=0)exit 1; if(i>1 && a[i]+0<=a[i-1]+0)exit 1;} exit 0}' || fail "Expected six strictly increasing gas annulus edges starting at zero"
awk -v w="$GAS_TIME_WINDOW_NS" -v n="$GAS_TIME_NSIGMA" 'BEGIN {exit !(w==0 || n==0)}' || fail "For a fixed gas time window, set --gas-time-nsigma 0"
AERO_EXTRA=(--hough-preselection "$HOUGH_PRESELECTION" --hough-coarse-xy-cm "$HOUGH_COARSE_XY" --hough-coarse-z-cm "$HOUGH_COARSE_Z" --hough-coarse-time-ns "$HOUGH_COARSE_TIME" --hough-max-angle-mrad "$HOUGH_MAX_ANGLE" --hough-time-nsigma "$HOUGH_TIME_NSIGMA" --ml-envelope-xy-cm "$ML_ENVELOPE_XY" --ml-envelope-z-cm "$ML_ENVELOPE_Z" --ml-envelope-time-ns "$ML_ENVELOPE_TIME"); GAS_EXTRA=(--time-sigma-model "$GAS_TIME_SIGMA_MODEL")
[[ -z $ANGULAR_FILE ]] || AERO_EXTRA+=(--single-photon-resolution-file "$ANGULAR_FILE")
[[ $KEEP_DCR_IN_TRUTH == false ]] || { AERO_EXTRA+=(--keep-dcr-in-truth); GAS_EXTRA+=(--keep-dcr-in-truth); }
[[ $HOUGH_UNIQUE_CHANNELS == false ]] || AERO_EXTRA+=(--hough-unique-channels)
[[ -z $GAS_SPTR_FILE ]] || GAS_EXTRA+=(--sptr-file "$GAS_SPTR_FILE")
[[ -z $GAS_SPTR_NS ]] || GAS_EXTRA+=(--sptr-ns "$GAS_SPTR_NS")
[[ -z $AVAILABILITY_DIGITS ]] || GAS_EXTRA+=(--availability-digits "$AVAILABILITY_DIGITS" --availability-reference "$AVAILABILITY_REFERENCE")
GAS_EXTRA+=(--gas-origin-cut-cm "$GAS_ORIGIN_CUT" --time-nsigma "$GAS_TIME_NSIGMA")
GAS_RING_ARGS=()
if [[ $GAS_SAME_RING == false ]]; then GAS_RING_ARGS+=(--all-rings); fi
# Avoid shell integer overflow on very large user input.
[[ ${#COVERAGE} -le 3 ]] && (( 10#$COVERAGE <= 128 )) || fail 'Coverage samples must be between 0 and 128'
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ -z $DEBUG_OUT || $DEBUG_OUT == /* ]] || DEBUG_OUT="$INVOCATION_DIR/$DEBUG_OUT"
for exe in o2-rich-reconstruct-aerogel o2-rich-reconstruct-gas; do
    command -v "$exe" >/dev/null || fail "Missing $exe: load the updated O2 environment first."
done
if [[ $REUSE == false ]]; then command -v o2-rich-clusterize >/dev/null || fail 'Missing o2-rich-clusterize'; fi
if [[ $DEBUG == true ]]; then command -v root-config >/dev/null || fail 'Missing root-config'; [[ -f $SCRIPT_DIR/debug_RICH_reconstruction.sh ]] || fail 'Missing debug script'; fi
[[ -d "$SIM_DIR" ]] || fail "Simulation directory not found: $SIM_DIR"
cd -- "$SIM_DIR"
for f in o2sim_geometry.root o2sim_Kine.root o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root; do
    [[ -s "$f" && -f "$f" ]] || fail "Missing or empty $f. Run digitization and clusterization first."
done
SUFFIX=${TAG:+_$TAG}
AERO="o2sim_recoRCH_aerogel${SUFFIX}.root"; GAS="o2sim_recoRCH_gas${SUFFIX}.root"
DEBUG_OUT=${DEBUG_OUT:-"$(dirname -- "$PWD")/$(basename -- "$PWD")_debug_reconstruction${SUFFIX}"}
ALOG="reconstruction_aerogel${SUFFIX}.log"; GLOG="reconstruction_gas${SUFFIX}.log"

[[ "$CLUSTERS" != "$AERO" && "$CLUSTERS" != "$GAS" ]] || fail "Cluster filename must differ from reconstruction outputs"
outputs=("$AERO" "$AERO.partial" "$GAS" "$GAS.partial" "$ALOG" "$GLOG")
if [[ $DEBUG == true ]]; then outputs+=("$DEBUG_OUT"); fi
if [[ $REUSE == false ]]; then
    [[ -s "$DIGITS" && -f "$DIGITS" ]] || fail "Missing or empty digit file: $DIGITS"
    outputs+=("$CLUSTERS" "$CLUSTERS.partial" "clusterization${SUFFIX}.log")
else
    [[ -s "$CLUSTERS" && -f "$CLUSTERS" ]] || fail "Missing or empty cluster file: $CLUSTERS"
fi
for f in ${outputs[@]+"${outputs[@]}"}; do
    [[ ! -e "$f" && ! -L "$f" ]] || fail "Output already exists: $f. Use --tag for a new run."
done
printf '[reconstruction] Simulation: %s\n[reconstruction] Association: %s; emission: %s; sigma: %s mrad; max events: %s (0 = all)\n' "$PWD" "$ASSOCIATION" "$EMISSION" "$SIGMA" "$MAX_EVENTS"
printf '[reconstruction] Require both crossings: %s; hypothesis gate: %s sigma; Hough: %s sigma, %s mrad step, [%s,%s) mrad lower edges\n' "$REQUIRE_BOTH_REFERENCES" "$ASSOCIATION_NSIGMA" "$HOUGH_WIDTH_SIGMA" "$HOUGH_STEP_MRAD" "$HOUGH_MIN_MRAD" "$HOUGH_MAX_MRAD"
printf '[reconstruction] Gas same ring: %s; time window: %s ns; annuli: %s cm\n' "$GAS_SAME_RING" "$GAS_TIME_WINDOW_NS" "$GAS_ANNULUS_EDGES_CM"
printf '[reconstruction] Refractive indices: aerogel=%s; gas=%s; resin=%s\n' "$N_AEROGEL" "$N_GAS" "$N_RESIN"
if [[ $REUSE == false ]]; then
    echo '[clusterization] One digit per cluster'
    o2-rich-clusterize --input "$DIGITS" --output "$CLUSTERS" 2>&1 | tee "clusterization${SUFFIX}.log"
    [[ -s "$CLUSTERS" ]] || fail "Missing cluster output: $CLUSTERS"
else
    printf '[clusterization] Reusing %s\n' "$CLUSTERS"
fi
echo '[1/2] Aerogel reconstruction (Hough transform)'
o2-rich-reconstruct-aerogel --clusters "$CLUSTERS" --association "$ASSOCIATION" \
    --emission "$EMISSION" --single-photon-resolution-mrad "$SIGMA" \
    --require-both-references "$REQUIRE_BOTH_REFERENCES" --association-nsigma "$ASSOCIATION_NSIGMA" \
    --hough-width-sigma "$HOUGH_WIDTH_SIGMA" --hough-step-mrad "$HOUGH_STEP_MRAD" \
    --hough-min-mrad "$HOUGH_MIN_MRAD" --hough-max-mrad "$HOUGH_MAX_MRAD" \
    --n-aerogel "$N_AEROGEL" --n-gas "$N_GAS" --n-resin "$N_RESIN" \
    ${AERO_EXTRA[@]+"${AERO_EXTRA[@]}"} --max-events "$MAX_EVENTS" --output "$AERO" 2>&1 | tee "$ALOG"
[[ -s "$AERO" ]] || fail "Missing reconstruction output: $AERO"
echo '[2/2] Gas reconstruction'
o2-rich-reconstruct-gas --clusters "$CLUSTERS" --association "$ASSOCIATION" \
    --require-both-references "$REQUIRE_BOTH_REFERENCES" \
    --time-window-ns "$GAS_TIME_WINDOW_NS" --annulus-edges-cm "$GAS_ANNULUS_EDGES_CM" ${GAS_RING_ARGS[@]+"${GAS_RING_ARGS[@]}"} \
    --max-events "$MAX_EVENTS" --coverage-samples "$COVERAGE" \
    ${GAS_EXTRA[@]+"${GAS_EXTRA[@]}"} --output "$GAS" 2>&1 | tee "$GLOG"
[[ -s "$GAS" ]] || fail "Missing reconstruction output: $GAS"
if [[ $DEBUG == true ]]; then
    echo '[debug] Reconstruction plots'
    PLOT_ARGS=("$PWD" --output "$DEBUG_OUT")
    [[ -z $TAG ]] || PLOT_ARGS+=(--tag "$TAG")
    bash "$SCRIPT_DIR/debug_RICH_reconstruction.sh" ${PLOT_ARGS[@]+"${PLOT_ARGS[@]}"}
fi
printf '\nResults saved in %s\n' "$PWD"
ls -lh -- "$AERO" "$GAS" "$ALOG" "$GLOG"
if [[ $DEBUG == true ]]; then printf 'Plot directory: %s\n' "$DEBUG_OUT"; fi
RICH_BASH_BODY
)
