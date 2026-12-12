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
# Internal wrapper. Default (all new effects off) calls the original digitization path.
# User options override these defaults; arbitrary native digitizer flags may follow.
# RESPONSE_MODEL: off | sipm (waveform only) | alcor (delta signals) | sipm_plus_alcor (both).
SIM_DIR=.; TAG=readout; DCR_MHZ=0; RESPONSE_MODEL=off; ELECTRONICS_CONFIG=""; GATE_NS=0; SPTR_NS=0.100
CONTINUOUS=false; SPACING_NS=25; PREHISTORY_NS=0; TAIL_NS=100; SEED=12345
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo 'Usage: run_RICH_readout.sh [simulation_directory] [--tag TAG] [native digitizer options]'
  echo 'Native options override values at the top. Output digits_TAG.root and digitization_TAG.log.'
  o2-rich-digitize --help; exit 0
fi
if [[ $# -gt 0 && $1 != -* ]]; then SIM_DIR=$1; shift; fi
EXTRA=(); while (($#)); do
  case $1 in
    --tag) [[ $# -ge 2 ]] || { echo 'Missing tag' >&2; exit 1; }; TAG=$2; shift 2;;
    --output|--input-dir|--prefix) echo 'Use wrapper directory/tag instead of --output, --input-dir or --prefix' >&2; exit 1;;
    *) EXTRA+=("$1"); shift;;
  esac
done
[[ $TAG =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tag' >&2; exit 1; }
command -v o2-rich-digitize >/dev/null
cd -- "$SIM_DIR"
OUT="digits_${TAG}.root"; LOG="digitization_${TAG}.log"
for f in "$OUT" "$OUT.partial" "$LOG"; do [[ ! -e $f && ! -L $f ]] || { echo "Already exists: $f" >&2; exit 1; }; done
FLAGS=(); [[ $CONTINUOUS != true ]] || FLAGS+=(--continuous)
[[ -z $ELECTRONICS_CONFIG ]] || FLAGS+=(--electronics-config "$ELECTRONICS_CONFIG")
o2-rich-digitize --output "$OUT" --seed "$SEED" --sptr-ns "$SPTR_NS" \
  --dcr-mhz "$DCR_MHZ" --response-model "$RESPONSE_MODEL" \
  --gate-width-ns "$GATE_NS" --collision-spacing-ns "$SPACING_NS" --prehistory-ns "$PREHISTORY_NS" \
  --event-tail-ns "$TAIL_NS" ${FLAGS[@]+"${FLAGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$LOG"
RICH_BASH_BODY
)
