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
# External progressive validation for RICH_library_hybrid (library-only DCR cases).
# Existing simulation and track-reference ROOT files are read-only inputs.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$SCRIPT_DIR/rich_paths.sh"
# ======================== USER CONFIGURATION ========================
RICH_DIR=${RICH_DIR:-}
SIM_DIR=""; OUT=""; SELECT=baseline; DRY=false
SEED=12345; MAX_EVENTS=0; SPTR=0.100; MIP=0.100; ANGULAR=5
DCR=4; GATE=2; GATE_OFFSET=0; GATE_PRE_FRACTION=0.25; PREHISTORY=2000; TAIL=100; SPACING=25; RATE=0; MAX_PULSES=5000000
TRIGGER=veto; TRIGGER_WIDTH=$GATE; TRIGGER_OFFSET=0; GAS_RADIUS=107; GAS_NSIGMA=2
HOUGH_TIME_NSIGMA=${HOUGH_TIME_NSIGMA:-2}
ANGULAR_FILE=""; SPTR_FILE=""; DCR_FILE=""; WIDTH_FILE=""; OFFSET_FILE=""; TIMES_FILE=""; ELECTRONICS=""
SAVE_STREAM=false; ELECTRONICS_PARAMS=(--electronics-param libraryHistories=100000)
ASSOCIATION=geometric; EMISSION=midpoint; BOTH=true; GAS_SAME_RING=true
# ===================================================================
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: scan_RICH_progressive_core.sh [simulation_directory] [options]
  --rich-dir DIR          Calibration/helper source (default local RICH_assets or RICH source tree)
  --output DIR            Fresh scan directory (default <simulation>_progressive_scan (sibling))
  --cases LIST            baseline (00..05, default), readout (06,07,09,11,12), reco (13,16,18), all, or comma-separated IDs
  --list                  Show all cases and exit
  --dry-run               Print commands only; no files or directories created
  --max-events N          Reconstruction only (0=all); digitization always all simulated events
  --seed N                Digitizer seed (12345)
  --sptr-ns N             Constant SPTR (0.100 ns)
  --mip-ns N              MIP timing resolution (0.100 ns)
  --angular-mrad N        Fixed angular resolution (5 mrad, cases 00..04)
  --angular-file FILE     Angular table in rad (default RICH/calibration/single_resolution_2x2.txt)
  --sptr-file FILE        Timing table in ns (required for case 15)
  --dcr-mhz N             Total primary DCR per SiPM (4 MHz)
  --dcr-file FILE         Optional sector DCR table, MHz/SiPM (all DCR-enabled cases)
  --gate-width-ns N       Full acquisition gate width (2 ns)
  --gate-offset-ns N      Acquisition gate centre offset (0 ns; can be negative)
  --gate-pre-fraction N   Time gate fraction before nominal arrival time (default 0.25; range 0..1)
  --gate-width-file FILE  Sector width table (case 14)
  --gate-offset-file FILE Sector offset table (case 14; at least one table required)
  --prehistory-ns N       DCR warm-up (2000 ns)
  --event-tail-ns N       Observation tail (100 ns)
  --collision-spacing-ns N Fixed spacing (25 ns)
  --collision-rate-mhz N  Poisson collision rate (0=fixed)
  --collision-times-file FILE External timeline (exclusive with nonzero rate)
  --electronics-config FILE Default RICH/calibration/electronics_ALCOR_example.txt
  --electronics-param key=value Repeatable override (libraryHistories default 100000)
                           waveformMethod must be library_hybrid in this scanner
  --trigger-mode veto|reset  Trigger and sector variants (default veto)
  --trigger-width-ns N    Case 13 trigger width (2 ns)
  --trigger-offset-ns N   Case 13 trigger offset (0 ns)
  --gas-origin-cut-cm N   Case 16 (107 cm)
  --hough-time-nsigma N   Aerogel Hough timing (default 2 sigma; 0=off)
  --gas-time-nsigma N     Gas timing selection (default 2 sigma; 0=off)
  --max-pulses N          Native memory guard (5000000)
  --save-pulse-stream     Save pre-gate history for all advanced cases (potentially large)
  --association truth|geometric  Default geometric, kept fixed across cases
  --emission true|midpoint       Default midpoint (median plane)
  --require-both-references true|false  Default true
  --gas-same-ring true|false    Default true
  --help
Paths supplied on CLI are relative to the invocation directory. The default
simulation directory is relative to the working directory. No original files overwritten.
Case 19 automatically saves the continuous history for availability studies.
'all' includes optional cases 14/15 only if their tables were supplied.
Cases 08 and 10 are excluded: their native response models do not use the library.
Case 17 is redundant and replaced by case 13.
The same gas timing selection is applied to all cases (2 sigma by default).
Case 13 is the realistic baseline; 20 is the matched no-DCR reference.
All waveform cases force library_hybrid.
HELP
}
CASES=(
'00|ideal|ideal|0|Ideal, no dead areas/PDE/smearing, keep reentries'
'01|active|active|0|Dead regions only'
'02|pde|pde|0|Dead regions + PDE'
'03|timing|timing|0|Add timing smearing, keep reentries'
'04|baseline|baseline|0|Original full digitization, reject reentries'
'05|angular_table|baseline|0|Sector angular resolution, reuse 04 digits/clusters'
'06|pulse|pulse|1|Separate pulses, no DCR or response or gate'
'07|gate|gate|1|Add acquisition gate centred on beta=1 flight time'
'09|sipm|sipm|1|DCR + SiPM library-hybrid response'
'11|sipm_plus_alcor|combined|1|DCR + SiPM library-hybrid + ALCOR response'
'12|continuous|continuous|1|Continuous readout with full SiPM + ALCOR response, without trigger veto/reset'
'13|trigger|trigger|1|Continuous readout with full SiPM + ALCOR response and trigger veto/reset (realistic baseline), compare 12'
'14|sector_gate|sector_gate|1|Sector-dependent acquisition and trigger gates, compare 13'
'15|sector_sptr|sector_sptr|1|Sector-dependent SPTR, compare 13'
'16|gas_ideal|trigger|1|Additional MC production-radius cut in gas, compare 13'
'18|unique_hough|trigger|1|One pulse per SiPM for Hough, compare 13 (optional)'
'19|availability|trigger|1|Gas dynamic availability at track time, compare 13'
'20|continuous_no_dcr|continuous_no_dcr|1|Continuous readout with acquisition gate, without DCR or electronics response, compare 13'
)
list(){ for x in ${CASES[@]+"${CASES[@]}"}; do IFS='|' read -r id name key adv desc <<< "$x"; printf '%s %-23s %s\n' "$id" "$name" "$desc"; done; }
while (($#)); do
 case $1 in
 --help|-h) usage; exit 0;; --list) list; exit 0;; --dry-run) DRY=true;; --save-pulse-stream) SAVE_STREAM=true;;
 --rich-dir|--output|--cases|--max-events|--seed|--sptr-ns|--mip-ns|--angular-mrad|--angular-file|--sptr-file|--dcr-mhz|--dcr-file|--gate-width-ns|--gate-offset-ns|--gate-pre-fraction|--gate-width-file|--gate-offset-file|--prehistory-ns|--event-tail-ns|--collision-spacing-ns|--collision-rate-mhz|--collision-times-file|--electronics-config|--electronics-param|--trigger-mode|--trigger-width-ns|--trigger-offset-ns|--gas-origin-cut-cm|--hough-time-nsigma|--gas-time-nsigma|--max-pulses|--association|--emission|--require-both-references|--gas-same-ring)
 [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
 case $1 in
 --rich-dir) RICH_DIR=$2;; --output) OUT=$2;; --cases) SELECT=$2;; --max-events) MAX_EVENTS=$2;; --seed) SEED=$2;;
 --sptr-ns) SPTR=$2;; --mip-ns) MIP=$2;; --angular-mrad) ANGULAR=$2;; --angular-file) ANGULAR_FILE=$2;; --sptr-file) SPTR_FILE=$2;;
 --dcr-mhz) DCR=$2;; --dcr-file) DCR_FILE=$2;; --gate-width-ns) GATE=$2;; --gate-offset-ns) GATE_OFFSET=$2;; --gate-pre-fraction) GATE_PRE_FRACTION=$2;; --gate-width-file) WIDTH_FILE=$2;; --gate-offset-file) OFFSET_FILE=$2;;
 --prehistory-ns) PREHISTORY=$2;; --event-tail-ns) TAIL=$2;; --collision-spacing-ns) SPACING=$2;; --collision-rate-mhz) RATE=$2;; --collision-times-file) TIMES_FILE=$2;;
 --electronics-config) ELECTRONICS=$2;; --electronics-param)
    [[ $2 != waveformMethod=* || $2 == waveformMethod=library_hybrid ]] || fail 'This scan requires waveformMethod=library_hybrid'
    ELECTRONICS_PARAMS+=(--electronics-param "$2");;
 --trigger-mode) TRIGGER=$2;; --trigger-width-ns) TRIGGER_WIDTH=$2;; --trigger-offset-ns) TRIGGER_OFFSET=$2;; --gas-origin-cut-cm) GAS_RADIUS=$2;; --hough-time-nsigma) HOUGH_TIME_NSIGMA=$2;; --gas-time-nsigma) GAS_NSIGMA=$2;; --max-pulses) MAX_PULSES=$2;;
 --association) ASSOCIATION=$2;; --emission) EMISSION=$2;; --require-both-references) BOTH=$2;; --gas-same-ring) GAS_SAME_RING=$2;; esac; shift;;
 -*) fail "Unknown option $1";; *) [[ -z $SIM_DIR ]] || fail 'Only one simulation directory'; SIM_DIR=$1;; esac; shift
done
[[ $SELECT == baseline || $SELECT == readout || $SELECT == reco || $SELECT == all || $SELECT =~ ^(0[0-9]|1[0-9]|20)(,(0[0-9]|1[0-9]|20))*$ ]] || fail 'Invalid --cases'
case $SELECT in baseline) SELECT=00,01,02,03,04,05;; readout) SELECT=06,07,09,11,12;; reco) SELECT=13,16,18;; esac
if [[ ,$SELECT, == *,08,* || ,$SELECT, == *,10,* ]]; then fail 'Cases 08 and 10 do not use the native DCR library and are excluded from this scan'; fi
if [[ ,$SELECT, == *,17,* ]]; then fail 'Case 17 is now redundant; use case 13'; fi
for v in "$MAX_EVENTS" "$SEED" "$MAX_PULSES"; do [[ $v =~ ^[0-9]+$ ]] || fail "Invalid integer $v"; done
for v in "$DCR" "$GATE" "$SPTR" "$MIP" "$ANGULAR" "$PREHISTORY" "$TAIL" "$SPACING" "$RATE" "$TRIGGER_WIDTH" "$GAS_RADIUS" "$GAS_NSIGMA" "$HOUGH_TIME_NSIGMA"; do [[ $v =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || fail "Invalid nonnegative number $v"; done
for v in "$GATE_OFFSET" "$TRIGGER_OFFSET"; do [[ $v =~ ^-?([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || fail "Invalid offset $v"; done
awk -v g="$GATE" -v a="$ANGULAR" -v s="$SPACING" -v t="$TRIGGER_WIDTH" -v m="$MAX_PULSES" 'BEGIN{exit !(g>0&&a>0&&s>0&&t>0&&m>0)}' || fail 'Gate, angular sigma, spacing, trigger width and pulse limit must be positive'
[[ $ASSOCIATION == truth || $ASSOCIATION == geometric ]] || fail 'Invalid association'
[[ $EMISSION == midpoint || ( $EMISSION == true && $ASSOCIATION == truth ) ]] || fail 'True emission requires truth association'
[[ $TRIGGER == veto || $TRIGGER == reset ]] || fail 'Invalid trigger mode'
for v in "$BOTH" "$GAS_SAME_RING"; do [[ $v == true || $v == false ]] || fail 'Expected true/false'; done
[[ -z $TIMES_FILE ]] || awk -v r="$RATE" 'BEGIN{exit !(r==0)}' || fail 'Do not combine external times and collision rate'
abs(){ if [[ $1 == /* ]]; then printf '%s' "$1"; else printf '%s/%s' "$PWD" "$1"; fi; }
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}; SIM_DIR=$(abs "$SIM_DIR"); if [[ -d $SIM_DIR ]]; then SIM_DIR=$(CDPATH= cd -- "$SIM_DIR" && pwd -P); fi; [[ -n $RICH_DIR ]] || RICH_DIR=$(rich_assets_dir)
RICH_DIR=$(abs "$RICH_DIR")
OUT=${OUT:-${SIM_DIR%/}_progressive_scan}; OUT=$(abs "$OUT")
ANGULAR_FILE=${ANGULAR_FILE:-$RICH_DIR/calibration/single_resolution_2x2.txt}; ELECTRONICS=${ELECTRONICS:-$RICH_DIR/calibration/electronics_ALCOR_example.txt}
for var in ANGULAR_FILE SPTR_FILE DCR_FILE WIDTH_FILE OFFSET_FILE TIMES_FILE ELECTRONICS; do [[ -z ${!var} ]] || printf -v "$var" '%s' "$(abs "${!var}")"; done
ACTIVE=(); NEED_CONT_STREAM=false; NEED_ANG=false; NEED_ELEC=false
for entry in ${CASES[@]+"${CASES[@]}"}; do
 IFS='|' read -r id name key adv desc <<< "$entry"
 [[ $SELECT == all || ,$SELECT, == *,$id,* ]] || continue
 if [[ $id == 14 && -z $WIDTH_FILE && -z $OFFSET_FILE ]]; then [[ $SELECT == all ]] && { echo '[skip 14] No sector gate table'; continue; }; fail 'Case 14 requires a gate-width or gate-offset file'; fi
 if [[ $id == 15 && -z $SPTR_FILE ]]; then [[ $SELECT == all ]] && { echo '[skip 15] No SPTR table'; continue; }; fail 'Case 15 requires --sptr-file'; fi
 ACTIVE+=("$entry"); [[ $id != 19 ]] || NEED_CONT_STREAM=true; [[ $id < 05 ]] || NEED_ANG=true
 case $key in sipm|combined|continuous|trigger|sector_gate|sector_sptr) NEED_ELEC=true;; esac
done
INPUTS=(o2sim_HitsRCH.root o2sim_Kine.root o2sim_geometry.root o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root)
RECO=$SCRIPT_DIR/run_RICH_reconstruction.sh
if ! $DRY; then
 [[ ! -e $OUT && ! -L $OUT ]] || fail "Output exists: $OUT (choose a new --output)"
 for f in ${INPUTS[@]+"${INPUTS[@]}"}; do [[ -s $SIM_DIR/$f ]] || fail "Missing $SIM_DIR/$f; run original digitization/track reference stage first"; done
 for exe in o2-rich-digitize o2-rich-clusterize o2-rich-reconstruct-aerogel o2-rich-reconstruct-gas; do command -v "$exe" >/dev/null || fail "Load updated O2 environment: missing $exe"; done
 [[ -f $RECO ]] || fail "Missing reconstruction launcher $RECO"
 $NEED_ANG && { [[ -s $ANGULAR_FILE ]] || fail "Missing $ANGULAR_FILE"; } || true
 $NEED_ELEC && { [[ -s $ELECTRONICS ]] || fail "Missing $ELECTRONICS"; } || true
 for var in SPTR_FILE DCR_FILE WIDTH_FILE OFFSET_FILE TIMES_FILE; do [[ -z ${!var} || -s ${!var} ]] || fail "Missing ${!var}"; done
fi
run(){ printf '  '; printf '%q ' "$@"; printf '\n'; if ! $DRY; then "$@"; fi; }
logged(){ local log=$1; shift; printf '  '; printf '%q ' "$@"; printf '  # log: %s\n' "$log"; if ! $DRY; then { printf '(cd %q && ' "$PWD"; printf '%q ' "$@"; printf ') # log: %s\n' "$log"; } >> "$OUT/commands.log"; "$@" 2>&1 | tee "$log"; fi; }
# Use a single private workspace; same digitization config shared across reco variants.
run mkdir -p -- "$OUT/data"
if ! $DRY; then printf 'id\tname\tdigit_key\tadvanced\n' > "$OUT/cases.tsv"; printf '%s\n' "$SIM_DIR" > "$OUT/source_simulation.txt"; printf '%s\n' "$RICH_DIR" > "$OUT/rich_source.txt"; fi
DONE=,
for entry in ${ACTIVE[@]+"${ACTIVE[@]}"}; do
 IFS='|' read -r id name key adv desc <<< "$entry"
 data="$OUT/data/$key"; case_dir="$OUT/${id}_${name}"
 echo; echo "[case $id] $desc"
 DARGS=(--seed "$SEED" --sptr-ns "$SPTR" --mip-ns "$MIP")
 case $key in
 ideal) DARGS+=(--no-dead-regions --no-pde --no-smearing --keep-reentries);;
 active) DARGS+=(--no-pde --no-smearing --keep-reentries);;
 pde) DARGS+=(--no-smearing --keep-reentries);;
 timing) DARGS+=(--keep-reentries);;
 baseline) :;;
 *) DARGS+=(--pulse-mode --max-pulses "$MAX_PULSES" --event-tail-ns "$TAIL")
    [[ $key == pulse ]] || DARGS+=(--gate-width-ns "$GATE" --gate-offset-ns "$GATE_OFFSET" --gate-pre-fraction "$GATE_PRE_FRACTION")
    case $key in sipm|combined|continuous|trigger|sector_gate|sector_sptr)
       DARGS+=(--dcr-mhz "$DCR" --prehistory-ns "$PREHISTORY"); [[ -z $DCR_FILE ]] || DARGS+=(--dcr-file "$DCR_FILE");; esac
    # Apply the method and response model AFTER all config/parameter overrides.
    # No DCR-enabled case can silently fall back to the full-waveform method.
    case $key in sipm|combined|continuous|trigger|sector_gate|sector_sptr)
       DARGS+=(--electronics-config "$ELECTRONICS" ${ELECTRONICS_PARAMS[@]+"${ELECTRONICS_PARAMS[@]}"} --waveform-method library_hybrid)
       if [[ $key == sipm ]]; then DARGS+=(--response-model sipm); else DARGS+=(--response-model sipm_plus_alcor); fi;; esac
    case $key in continuous|trigger|sector_gate|sector_sptr|continuous_no_dcr) DARGS+=(--continuous --collision-spacing-ns "$SPACING" --collision-rate-mhz "$RATE"); [[ -z $TIMES_FILE ]] || DARGS+=(--collision-times-file "$TIMES_FILE");; esac
    if [[ $key == trigger || $key == sector_gate || $key == sector_sptr ]]; then DARGS+=(--trigger-mode "$TRIGGER" --trigger-width-ns "$TRIGGER_WIDTH" --trigger-offset-ns "$TRIGGER_OFFSET"); fi
    if [[ $key == sector_gate ]]; then [[ -z $WIDTH_FILE ]] || DARGS+=(--gate-width-file "$WIDTH_FILE" --trigger-width-file "$WIDTH_FILE"); [[ -z $OFFSET_FILE ]] || DARGS+=(--gate-offset-file "$OFFSET_FILE" --trigger-offset-file "$OFFSET_FILE"); fi
    [[ $key != sector_sptr ]] || DARGS+=(--sptr-file "$SPTR_FILE")
    if $SAVE_STREAM || [[ $key == trigger && $NEED_CONT_STREAM == true ]]; then DARGS+=(--save-pulse-stream); fi;;
 esac
 if [[ $DONE != *,$key,* ]]; then
   run mkdir -p -- "$data"
   for f in "${INPUTS[@]:0:3}"; do run ln -s -- "$SIM_DIR/$f" "$data/$f"; done
   if $DRY; then printf '  (cd %q && ' "$data"; printf '%q ' o2-rich-digitize --output digits.root ${DARGS[@]+"${DARGS[@]}"}; printf ')\n'; printf '  (cd %q && o2-rich-clusterize --input digits.root --output clusters.root)\n' "$data";
   else
     (cd -- "$data"; logged digitization.log o2-rich-digitize --output digits.root ${DARGS[@]+"${DARGS[@]}"}; [[ -s digits.root ]] || fail 'Missing digit output'; logged clusterization.log o2-rich-clusterize --input digits.root --output clusters.root; [[ -s clusters.root ]] || fail 'Missing cluster output')
   fi
   DONE+="$key,"
 else echo "[reuse] $data/digits.root and clusters.root"; fi
 run mkdir -p -- "$case_dir"
 for f in "${INPUTS[@]:1}"; do run ln -s -- "$SIM_DIR/$f" "$case_dir/$f"; done
 for f in digits.root clusters.root; do run ln -s -- "$data/$f" "$case_dir/$f"; done
 RARGS=(--reuse-clusters --clusters clusters.root --association "$ASSOCIATION" --emission "$EMISSION" --require-both-references "$BOTH" --gas-same-ring "$GAS_SAME_RING" --max-events "$MAX_EVENTS" --single-photon-resolution-mrad "$ANGULAR" --no-debug)
 [[ $id < 05 ]] || RARGS+=(--single-photon-resolution-file "$ANGULAR_FILE")
 # Apply the same gas timing selection to all configurations.
 GAS_CASE_NSIGMA=$GAS_NSIGMA
 RARGS+=(--hough-time-nsigma "$HOUGH_TIME_NSIGMA" --gas-time-nsigma "$GAS_CASE_NSIGMA" --gas-time-sigma-model combined)
 case $id in 16) RARGS+=(--gas-origin-cut-cm "$GAS_RADIUS");; 18) RARGS+=(--hough-unique-channels);; 19) RARGS+=(--availability-digits digits.root --availability-reference track-time);; esac
 logged "$case_dir/run_reconstruction.log" bash "$RECO" "$case_dir" ${RARGS[@]+"${RARGS[@]}"}
 if ! $DRY; then
   for f in o2sim_recoRCH_aerogel.root o2sim_recoRCH_gas.root; do [[ -s $case_dir/$f ]] || fail "Missing $case_dir/$f"; done
   printf '%s\tcombined\n' "$GAS_CASE_NSIGMA" > "$case_dir/gas_timing.tsv"
   printf '%s\t%s\t%s\t%s\n' "$id" "$name" "$key" "$adv" >> "$OUT/cases.tsv"; touch "$case_dir/COMPLETE"
 fi
done
printf '\n%s: %s cases; directory %s\n' "$([[ $DRY == true ]] && echo 'Dry run' || echo 'Completed')" "${#ACTIVE[@]}" "$OUT"
RICH_BASH_BODY
)
