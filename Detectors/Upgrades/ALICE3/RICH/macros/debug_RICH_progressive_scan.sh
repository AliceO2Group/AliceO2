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
# Read the manifest of scan_RICH_progressive.sh; never regenerate digits or reco.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$SCRIPT_DIR/rich_paths.sh"
SCAN=""; OUT=""; CASES=available; MODE=both; DRY=false; READOUT=true; RECO=true
PYTHON=${PYTHON_BIN:-python3}; RICH_DIR=${RICH_DIR:-}; PLOT="$SCRIPT_DIR/debug_RICH_reconstruction.sh"
ARGS=(); READOUT_ARGS=(); MAX_EVENTS=0
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: debug_RICH_progressive_scan.sh SCAN_DIRECTORY [options]
  --cases available|00,01,...,20   Default: available (completed cases)
  --output DIR                     Fresh output directory (default <scan>_plots, sibling)
  --rich-dir DIR                   Override local calibration/helper source
  --plot-script FILE               Existing external debug_RICH_reconstruction.sh
  --python PATH                    Interpreter with numpy, matplotlib, uproot, awkward
  --mode both|aerogel|gas           Reconstruction plots (default both)
  --no-readout                     Skip new readout plots
  --no-reconstruction              Skip reconstruction plots
  --max-events N                   Limit reconstruction/event-level readout plots (0=all)
  --min-hough-photons N             Plot-only threshold (default inherited = 4)
  --min-entries-rms N              Minimum entries per RMS bin
  --aerogel-p-max N --aerogel-p-bins N --gas-p-max N --gas-p-bins N
  --time-min N --time-max N         Readout time histogram range [ns]
  --no-pdf                         PNG instead of PDF
  --dry-run                        Print commands; no outputs created
  --help
Module-level readout losses and saved-stream diagnostics always cover the whole
stored digitization. Old reconstruction plots may warn about changed histogram
semantics for advanced pulse files; inspect the log rather than assuming failure.
HELP
}
while (($#)); do
 case $1 in
 --help|-h) usage; exit 0;; --dry-run) DRY=true;; --no-readout) READOUT=false;; --no-reconstruction) RECO=false;;
 --no-pdf) ARGS+=(--no-pdf); READOUT_ARGS+=(--png);;
 --cases|--output|--rich-dir|--plot-script|--python|--mode|--max-events|--min-hough-photons|--min-entries-rms|--aerogel-p-max|--aerogel-p-bins|--gas-p-max|--gas-p-bins|--time-min|--time-max)
 [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
 case $1 in
 --cases) CASES=$2;; --output) OUT=$2;; --rich-dir) RICH_DIR=$2;; --plot-script) PLOT=$2;; --python) PYTHON=$2;; --mode) MODE=$2;; --max-events) MAX_EVENTS=$2;;
 --time-min|--time-max) READOUT_ARGS+=("$1" "$2");; *) ARGS+=("$1" "$2");; esac; shift;;
 -*) fail "Unknown option $1";; *) [[ -z $SCAN ]] || fail 'Only one scan directory'; SCAN=$1;; esac; shift
done
[[ -n $SCAN && -d $SCAN ]] || fail 'Specify existing scan directory'; SCAN=$(CDPATH= cd -- "$SCAN" && pwd -P)
[[ -s $SCAN/cases.tsv ]] || fail 'Missing cases.tsv'; [[ $CASES == available || $CASES =~ ^(0[0-9]|1[0-9]|20)(,(0[0-9]|1[0-9]|20))*$ ]] || fail 'Invalid cases'
[[ $MODE == both || $MODE == aerogel || $MODE == gas ]] || fail 'Invalid mode'; [[ $MAX_EVENTS =~ ^[0-9]+$ ]] || fail 'Invalid event limit'
$READOUT || $RECO || fail 'Both plot stages disabled'
RICH_DIR=${RICH_DIR:-$(rich_assets_dir)}; RICH_DIR=$(CDPATH= cd -- "$RICH_DIR" && pwd -P)
READOUT_PLOT=$RICH_DIR/simulation/debug_RICH_readout.py
OUT=${OUT:-${SCAN%/}_plots}; [[ $OUT == /* ]] || OUT="$PWD/$OUT"; [[ ! -e $OUT && ! -L $OUT ]] || fail "Output exists: $OUT"
ACTIVE=(); FOUND=,; NEED_READOUT=false
while IFS=$'\t' read -r id name key adv; do
 [[ $id != id ]] || continue
 [[ $id =~ ^(0[0-9]|1[0-9]|20)$ && $name =~ ^[a-zA-Z0-9_-]+$ && $key =~ ^[a-zA-Z0-9_-]+$ && $adv =~ ^[01]$ ]] || fail 'Invalid scan manifest row'
 [[ $CASES == available || ,$CASES, == *,$id,* ]] || continue
 c="$SCAN/${id}_${name}"; [[ -f $c/COMPLETE ]] || { [[ $CASES == available ]] && continue; fail "Incomplete case $id"; }
 if $RECO; then for f in aerogel gas; do [[ $MODE == both || $MODE == "$f" ]] || continue; [[ -s $c/o2sim_recoRCH_${f}.root ]] || fail "Missing $c/o2sim_recoRCH_${f}.root"; done; fi
 if $READOUT && [[ $adv == 1 ]]; then [[ -s $c/digits.root ]] || fail "Missing $c/digits.root"; NEED_READOUT=true; fi
 ACTIVE+=("$id|$name|$adv"); FOUND+="$id,"
done < "$SCAN/cases.tsv"
if [[ $CASES != available ]]; then IFS=, read -ra IDS <<< "$CASES"; for id in ${IDS[@]+"${IDS[@]}"}; do [[ $FOUND == *,$id,* ]] || fail "No completed case $id"; done; fi
[[ ${ACTIVE[0]+x} ]] || fail 'No completed cases selected'
if ! $DRY; then
 if $RECO; then [[ -f $PLOT ]] || fail "Missing $PLOT (place beside script or use --plot-script)"; command -v root-config >/dev/null || fail 'Load ROOT environment'; fi
 if $NEED_READOUT; then [[ -f $READOUT_PLOT ]] || fail "Missing $READOUT_PLOT"; "$PYTHON" -c 'import numpy, matplotlib, uproot, awkward' || fail 'Install readout plotting dependencies in chosen Python'; fi
fi
run(){ printf '  '; printf '%q ' "$@"; printf '\n'; if ! $DRY; then "$@"; fi; }
run mkdir -p -- "$OUT"
for x in ${ACTIVE[@]+"${ACTIVE[@]}"}; do
 IFS='|' read -r id name adv <<< "$x"; c="$SCAN/${id}_${name}"; dst="$OUT/${id}_${name}"
 echo "[plots $id] $name"
 run mkdir -p -- "$dst"
 if $RECO; then run bash "$PLOT" "$c" --mode "$MODE" --output "$dst/reconstruction" --max-events "$MAX_EVENTS" ${ARGS[@]+"${ARGS[@]}"}; fi
 if $READOUT && [[ $adv == 1 ]]; then
   extra=(); [[ ! -s $c/o2sim_recoRCH_gas.root ]] || extra+=(--gas-reconstruction "$c/o2sim_recoRCH_gas.root")
   run "$PYTHON" "$READOUT_PLOT" "$c/digits.root" --output "$dst/readout" --max-events "$MAX_EVENTS" ${READOUT_ARGS[@]+"${READOUT_ARGS[@]}"} ${extra[@]+"${extra[@]}"}
 fi
done
printf '\nPlots: %s\n' "$OUT"
RICH_BASH_BODY
)
