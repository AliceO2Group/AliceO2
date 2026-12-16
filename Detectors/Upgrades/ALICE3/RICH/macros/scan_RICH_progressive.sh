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
# Place alongside scan_RICH_progressive_core.sh, debug_RICH_progressive_scan.sh
# and the latest external debug_RICH_reconstruction.sh. Load O2 first.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$SCRIPT_DIR/rich_paths.sh"

# ======================= USER CONFIGURATION =======================
# Stages executed when running this script without arguments.
RUN_DRY_RUN=true
RUN_SMOKE_BASELINE=true
RUN_SMOKE_READOUT=true
RUN_PHYSICS=true

# Separate output directories; no overwriting or renaming needed.
OUT_ROOT=""  # Empty: timestamped scan root beside generation

# Detector, reconstruction and plotting settings for every stage.
RICH_DIR=${RICH_DIR:-}
SIM_DIR=${RICH_SIM_DIR:-alice3_rich_test_generation}
OUT=""                         # Empty: sibling <simulation>_progressive_<preset>
PLOT_OUT=""                    # Empty: <scan>_plots
PRESET=smoke                    # smoke | physics
CASES="00,01,02,03,04,05,06,07,09,11,12,13,16,18,20"
# Cases 08 (DCR only) and 10 (ALCOR only) are excluded: native library is not used by them.
# Optional cases: 14 = sector gate; 15 = sector SPTR; 18 = unique Hough; 19 = availability.
# Physics baseline 13; matched reference 20.
# Use CASES=baseline for only 00..05, or select any comma-separated IDs.
RUN_DEBUG=true
READOUT_PLOTS=true
RECONSTRUCTION_PLOTS=true
SAVE_PULSE_STREAM=false         # Case 19 enables it automatically for continuous data.
DRY=false
INSTALL_DEPS=false              # Opt in via --install-deps; never install by default

SEED=12345
MAX_EVENTS=0                    # Reconstruction/plots only, NOT digitization!
SPTR=0.100                      # ns
MIP=0.100                       # ns
ANGULAR=6                       # mrad (cases 00..04)
ANGULAR_FILE=""                 # Empty: standard single_resolution_2x2.txt (rad)
DCR_SMOKE=0.1                   # MHz per SiPM
PREHISTORY_SMOKE=50             # ns; smoke test only, not equilibrium
DCR_PHYSICS=4                   # MHz per SiPM
PREHISTORY_PHYSICS=2000         # ns; check convergence separately
DCR_FILE=""                     # Optional override table in MHz per SiPM
GATE_WIDTH=2                    # ns, full width
GATE_OFFSET=0                   # ns
GATE_PRE_FRACTION=0.25          # Fraction before nominal arrival
EVENT_TAIL=100                  # ns
COLLISION_SPACING=25            # ns
COLLISION_RATE=0                # MHz; 0 = fixed spacing
COLLISION_TIMES_FILE=""         # Optional explicit timeline
MAX_PULSES=5000000

ELECTRONICS_CONFIG=""           # Empty: standard electronics_ALCOR_example.txt
ELECTRONICS_PARAMS=(
    tdcCount=4
    interpolation=64
    slowNs=15
    recoveryNs=15
    thresholdPE=0.5
    waveformMethod=library_hybrid
    libraryHistories=100000       # Requested nonempty histories; native memory cap may reduce this
)
TRIGGER_MODE=veto               # Trigger-based cases: veto | reset
TRIGGER_WIDTH=$GATE_WIDTH       # ns
TRIGGER_OFFSET=$GATE_OFFSET     # ns
GATE_WIDTH_FILE=""              # Case 14: supply at least one gate table
GATE_OFFSET_FILE=""
SPTR_FILE=""                    # Case 15: table in ns

ASSOCIATION=geometric
EMISSION=midpoint               # Crossing of the aerogel median plane
BOTH_REFERENCES=true
GAS_SAME_RING=true
GAS_ORIGIN_CUT=107              # cm; case 16 truth diagnostic
HOUGH_TIME_NSIGMA=${HOUGH_TIME_NSIGMA:-2} # aerogel Hough timing, combined sigma
GAS_TIME_NSIGMA=${GAS_TIME_NSIGMA:-2} # gas timing, combined sigma for all cases

MIN_HOUGH_PHOTONS=4             # Plot selection only
MIN_ENTRIES_RMS=30
AERO_P_MAX=10
AERO_P_BINS=50
GAS_P_MAX=5
GAS_P_BINS=25
TIME_MIN=-5                    # Readout histogram range [ns]
TIME_MAX=40
PYTHON=${PYTHON_BIN:-python3}
# ==================================================================
fail(){ printf 'ERROR: %s\n' "$*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: ./scan_RICH_progressive.sh
  Without arguments: run all stages enabled in USER CONFIGURATION.
Usage: ./scan_RICH_progressive.sh [simulation_directory] [options]
  With arguments: run a single scan using the selected preset and cases.
  --smoke            0.1 MHz/SiPM, 50 ns prehistory (single-scan default)
  --physics          4 MHz/SiPM, 2000 ns prehistory; use a few events first
  --cases LIST       Override the preset case list (IDs or baseline/readout/reco/all)
                     Cases 08 and 10 are excluded from this library-only scan.
  --hough-time-nsigma N  Aerogel Hough timing (default 2 sigma; 0=off)
  --gas-time-nsigma N    Gas timing (default 2 sigma; 0=off)
  --output DIR       Fresh output directory (default <simulation>_progressive_<preset>)
  --plot-output DIR  Separate plot directory (default <scan>_plots)
  --rich-dir DIR     Override RICH source directory
  --no-debug         Run scan only
  --no-readout       Skip Python readout plots
  --no-reconstruction-plots  Skip ROOT reconstruction plots
  --dry-run          Print scan commands and intended plotting command; create nothing
  --install-deps     Allow installation of missing Awkward for readout plots
                     Default: report the missing package and stop
  --list             List cases from the existing scanner
  --help             Show this help
All physics and plot parameters are editable in the USER CONFIGURATION block.
Existing hits and track-reference ROOT files are required. No Geant4 run is repeated.
Relative command-line paths are relative to the invocation directory.
HELP
}
SCAN="$SCRIPT_DIR/scan_RICH_progressive_core.sh"
DEBUG="$SCRIPT_DIR/debug_RICH_progressive_scan.sh"
PLOT="$SCRIPT_DIR/debug_RICH_reconstruction.sh"
run_stage() (
  POSITIONAL=false
  while (($#)); do
    case $1 in
      --help|-h) usage; exit 0;;
      --list) [[ -f $SCAN ]] || fail "Missing $SCAN"; bash "$SCAN" --list; exit 0;;
      --smoke) PRESET=smoke;;
      --physics) PRESET=physics;;
      --no-debug) RUN_DEBUG=false;;
      --no-readout) READOUT_PLOTS=false;;
      --no-reconstruction-plots) RECONSTRUCTION_PLOTS=false;;
      --dry-run) DRY=true;;
      --cases|--output|--rich-dir|--plot-output|--hough-time-nsigma|--gas-time-nsigma)
        [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
        case $1 in --cases) CASES=$2;; --output) OUT=$2;; --plot-output) PLOT_OUT=$2;; --rich-dir) RICH_DIR=$2;; --hough-time-nsigma) HOUGH_TIME_NSIGMA=$2;; --gas-time-nsigma) GAS_TIME_NSIGMA=$2;; esac; shift;;
      -*) fail "Unknown option $1";;
      *) $POSITIONAL && fail 'Specify only one simulation directory'; SIM_DIR=$1; POSITIONAL=true;;
    esac
    shift
  done
  for v in "$RUN_DEBUG" "$READOUT_PLOTS" "$RECONSTRUCTION_PLOTS" "$SAVE_PULSE_STREAM"; do
    [[ $v == true || $v == false ]] || fail 'Boolean settings must be true or false'
  done
  case $PRESET in
    smoke) DCR=$DCR_SMOKE; PREHISTORY=$PREHISTORY_SMOKE;;
    physics) DCR=$DCR_PHYSICS; PREHISTORY=$PREHISTORY_PHYSICS;;
    *) fail 'PRESET must be smoke or physics';;
  esac
  abs(){ if [[ $1 == /* ]]; then printf '%s' "$1"; else printf '%s/%s' "$PWD" "$1"; fi; }
  SIM_DIR=$(abs "$SIM_DIR"); if [[ -d $SIM_DIR ]]; then SIM_DIR=$(CDPATH= cd -- "$SIM_DIR" && pwd -P); fi; [[ -n $RICH_DIR ]] || RICH_DIR=$(rich_assets_dir)
  RICH_DIR=$(abs "$RICH_DIR")
  OUT=$(abs "${OUT:-${SIM_DIR%/}_progressive_$PRESET}")
  PLOT_OUT=$(abs "${PLOT_OUT:-${OUT%/}_plots}")
  [[ -f $SCAN ]] || fail "Missing $SCAN"
  [[ ! -e $OUT && ! -L $OUT ]] || fail "Output already exists: $OUT (use --output with a new directory)"
  if $RUN_DEBUG; then
    [[ ! -e $PLOT_OUT && ! -L $PLOT_OUT ]] || fail "Plot output already exists: $PLOT_OUT"
    [[ -f $DEBUG ]] || fail "Missing $DEBUG"
    $READOUT_PLOTS || $RECONSTRUCTION_PLOTS || fail 'Both plot stages disabled; use --no-debug instead'
    if ! $DRY; then
      if $RECONSTRUCTION_PLOTS; then
        [[ -f $PLOT ]] || fail "Missing $PLOT"
        command -v root-config >/dev/null || fail 'Load ROOT environment'
      fi
      if $READOUT_PLOTS && [[ $CASES != baseline && ! $CASES =~ ^0[0-5](,0[0-5])*$ ]]; then
        [[ -f $RICH_DIR/simulation/debug_RICH_readout.py ]] || fail 'Missing v3 readout plotting script'
        if ! "$PYTHON" -c "import awkward" 2>/dev/null; then
          printf '[setup] Awkward is missing or cannot be imported using %s.\n' "$PYTHON" >&2
          printf '[setup] Existing readout fallback requirement: %s\n' 'awkward>=1.10,<2' >&2
          printf '[setup] Proposed command: ' >&2
          printf '%q ' "$PYTHON" -m pip install 'awkward>=1.10,<2' >&2
          printf '\n[setup] WARNING: pip may change installed packages and dependencies.\n' >&2
          # Do not downgrade/reinstall an already installed but broken package.
          if "$PYTHON" -B - <<'PYTHON_AWKWARD'
from importlib.metadata import PackageNotFoundError, version
import sys
try:
    print('[setup] Installed Awkward version: ' + version('awkward'))
except PackageNotFoundError:
    sys.exit(42)
PYTHON_AWKWARD
          then
            fail 'Awkward is installed but cannot be imported; repair the environment manually or use --no-readout'
          else
            status=$?
            [[ $status == 42 ]] || fail 'Could not verify Awkward installation status; no packages changed'
          fi
          $INSTALL_DEPS || fail 'No packages changed; repeat with --install-deps, install manually or use --no-readout'
          echo '[setup] --install-deps explicitly enabled; installing missing Awkward...'
          "$PYTHON" -m pip install "awkward>=1.10,<2"
        fi
        "$PYTHON" -c 'import numpy, matplotlib, uproot, awkward' || fail 'Install readout plotting dependencies or use --no-readout'
      fi
    fi
  fi
  ARGS=("$SIM_DIR" --rich-dir "$RICH_DIR" --output "$OUT" --cases "$CASES"
        --seed "$SEED" --max-events "$MAX_EVENTS" --sptr-ns "$SPTR" --mip-ns "$MIP"
        --angular-mrad "$ANGULAR" --dcr-mhz "$DCR" --prehistory-ns "$PREHISTORY"
        --gate-width-ns "$GATE_WIDTH" --gate-offset-ns "$GATE_OFFSET" --gate-pre-fraction "$GATE_PRE_FRACTION" --event-tail-ns "$EVENT_TAIL"
        --collision-spacing-ns "$COLLISION_SPACING" --collision-rate-mhz "$COLLISION_RATE" --max-pulses "$MAX_PULSES"
        --trigger-mode "$TRIGGER_MODE" --trigger-width-ns "$TRIGGER_WIDTH" --trigger-offset-ns "$TRIGGER_OFFSET"
        --association "$ASSOCIATION" --emission "$EMISSION" --require-both-references "$BOTH_REFERENCES"
        --gas-same-ring "$GAS_SAME_RING" --gas-origin-cut-cm "$GAS_ORIGIN_CUT"
        --hough-time-nsigma "$HOUGH_TIME_NSIGMA" --gas-time-nsigma "$GAS_TIME_NSIGMA")
  add_file(){ if [[ -n $2 ]]; then ARGS+=("$1" "$2"); fi; }
  add_file --angular-file "$ANGULAR_FILE"
  add_file --dcr-file "$DCR_FILE"
  add_file --sptr-file "$SPTR_FILE"
  add_file --gate-width-file "$GATE_WIDTH_FILE"
  add_file --gate-offset-file "$GATE_OFFSET_FILE"
  add_file --collision-times-file "$COLLISION_TIMES_FILE"
  add_file --electronics-config "$ELECTRONICS_CONFIG"
  for param in ${ELECTRONICS_PARAMS[@]+"${ELECTRONICS_PARAMS[@]}"}; do ARGS+=(--electronics-param "$param"); done
  if $SAVE_PULSE_STREAM; then ARGS+=(--save-pulse-stream); fi
  if $DRY; then ARGS+=(--dry-run); fi
  PARGS=("$OUT" --output "$PLOT_OUT" --rich-dir "$RICH_DIR" --python "$PYTHON" --plot-script "$PLOT"
         --max-events "$MAX_EVENTS" --min-hough-photons "$MIN_HOUGH_PHOTONS" --min-entries-rms "$MIN_ENTRIES_RMS"
         --aerogel-p-max "$AERO_P_MAX" --aerogel-p-bins "$AERO_P_BINS" --gas-p-max "$GAS_P_MAX" --gas-p-bins "$GAS_P_BINS"
         --time-min "$TIME_MIN" --time-max "$TIME_MAX")
  if ! $READOUT_PLOTS; then PARGS+=(--no-readout); fi
  if ! $RECONSTRUCTION_PLOTS; then PARGS+=(--no-reconstruction); fi
  printf '\n[RICH] Preset: %s\n[RICH] Cases: %s\n[RICH] Simulation: %s\n[RICH] Output: %s\n' "$PRESET" "$CASES" "$SIM_DIR" "$OUT"
  printf '[RICH] DCR-enabled cases: library_hybrid, %s MHz/SiPM, prehistory %s ns\n' "$DCR" "$PREHISTORY"
  printf '[RICH] Digitization processes ALL input events, irrespective of MAX_EVENTS.\n'
  if [[ $PRESET == physics ]]; then
    printf '[WARNING] Library replay still processes dark discriminator edges and TDC occupancy; high DCR and long continuous timelines may be expensive. Use a small simulation first.\n' >&2
  fi
  if [[ -n $DCR_FILE ]]; then printf '[NOTE] Sector DCR table overrides the scalar where specified.\n'; fi
  printf '\n[1/2] Progressive scan\n'
  bash "$SCAN" ${ARGS[@]+"${ARGS[@]}"}
  if $RUN_DEBUG; then
    printf '\n[2/2] Debug plots\n'
    if $DRY; then
      # The debug launcher needs an existing manifest; print the future call only.
      printf '  '; printf '%q ' bash "$DEBUG" ${PARGS[@]+"${PARGS[@]}"}; printf '\n'
    else
      bash "$DEBUG" ${PARGS[@]+"${PARGS[@]}"}
    fi
  else printf '\n[2/2] Debug plots disabled\n'; fi
  if $DRY; then printf '\nDry run complete; nothing created.\n'; else printf '\nCompleted. Results: %s\n' "$OUT"; fi
)

# Remove only the installation authorization flag before selecting the
# original single-scan or no-argument multi-stage workflow.
SCAN_ARGS=()
while (($#)); do
  case "$1" in
    --install-deps) INSTALL_DEPS=true;;
    *) SCAN_ARGS+=("$1");;
  esac
  shift
done
set -- ${SCAN_ARGS[@]+"${SCAN_ARGS[@]}"}

# With explicit arguments, keep the original single-scan interface.
if (($#)); then
  run_stage "$@"
  exit 0
fi

# Without arguments, run the enabled stages in the original order.
# Relative paths are resolved from the invocation directory.
if [[ -z $OUT_ROOT ]]; then
  [[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
  if [[ -d $SIM_DIR ]]; then SIM_DIR=$(CDPATH= cd -- "$SIM_DIR" && pwd -P); fi
  OUT_ROOT="$(dirname -- "${SIM_DIR%/}")/progressive_validation_runs_$(date +%Y%m%d_%H%M%S)"
fi
for v in "$RUN_DRY_RUN" "$RUN_SMOKE_BASELINE" "$RUN_SMOKE_READOUT" "$RUN_PHYSICS"; do
  [[ $v == true || $v == false ]] || fail 'Stage flags must be true or false'
done
[[ ! -e $OUT_ROOT && ! -L $OUT_ROOT ]] || fail "Output exists: $OUT_ROOT"

if $RUN_DRY_RUN; then
  echo '=== 1. Dry run ==='
  run_stage --smoke --dry-run --output "$OUT_ROOT/smoke_plan" --plot-output "${OUT_ROOT}_plots/smoke_plan"
fi
if $RUN_SMOKE_BASELINE; then
  echo '=== 2. Smoke test: baseline ==='
  run_stage --smoke --cases baseline --output "$OUT_ROOT/smoke_baseline" --plot-output "${OUT_ROOT}_plots/smoke_baseline"
fi
if $RUN_SMOKE_READOUT; then
  echo '=== 3. Smoke test: pulse readout, library DCR, electronics and trigger veto ==='
  run_stage --smoke --cases 06,07,09,11,12,13 --output "$OUT_ROOT/smoke_readout" --plot-output "${OUT_ROOT}_plots/smoke_readout"
fi
if $RUN_PHYSICS; then
  echo '=== 4. Physics test: all cases selected in the master configuration ==='
  run_stage --physics --output "$OUT_ROOT/physics" --plot-output "${OUT_ROOT}_plots/physics"
fi
printf '\nAll enabled stages completed. Output parent: %s\n' "$OUT_ROOT"
RICH_BASH_BODY
)
