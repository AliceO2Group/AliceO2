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
# Run from the parent directory, alongside run_RICH_digitization.sh.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SIM_DIR=""; DIGITS=digits_full.root; FORCE=false
fail(){ echo "ERROR: $*" >&2; exit 1; }
usage(){ cat <<'HELP'
Usage: ./run_RICH_clusterization.sh [simulation_directory] [options]
  Default directory: alice3_rich_test_generation (relative to the working directory)
  --digits FILE   Input digit file within simulation directory (default digits_full.root)
  --force, -f     Replace existing cluster output and its log only
  --help, -h      Show this help
Creates o2sim_clustersRCH.root and clusterization.log; all events are processed.
HELP
}
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0;;
        --force|-f) FORCE=true;;
        --digits) [[ $# -ge 2 ]] || fail 'Missing --digits value'; DIGITS=$2; shift;;
        -*) fail "Unknown option: $1";;
        *) [[ -z "$SIM_DIR" ]] || fail 'Specify only one simulation directory'; SIM_DIR=$1;;
    esac
    shift
done
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
[[ $SIM_DIR == /* ]] || SIM_DIR="$PWD/$SIM_DIR"
command -v o2-rich-clusterize >/dev/null || fail 'Load the updated O2 environment first (o2-rich-clusterize not found).'
[[ -d "$SIM_DIR" ]] || fail "Simulation directory not found: $SIM_DIR"
cd -- "$SIM_DIR"
[[ -s "$DIGITS" && -f "$DIGITS" ]] || fail "Missing or empty digit file: $DIGITS"
OUT=o2sim_clustersRCH.root
LOG=clusterization.log
[[ ! -e "$OUT.partial" && ! -L "$OUT.partial" ]] || fail "$OUT.partial exists; check for an unfinished or concurrent run."
for f in "$OUT" "$LOG"; do
    if [[ -e "$f" || -L "$f" ]]; then
        [[ $FORCE == true ]] || fail "$f already exists. Move it or rerun with --force."
        [[ -f "$f" && ! -L "$f" ]] || fail "Refusing to replace non-regular file or symlink: $f"
        [[ ! "$f" -ef "$DIGITS" ]] || fail "Output $f is also the input digit file."
    fi
done
# Protect input even if an output is absent and input was given by a relative alias.
if [[ $FORCE == true ]]; then rm -f -- "$OUT" "$LOG"; fi
printf '[clusterization] Simulation: %s\n[clusterization] Input: %s\n' "$PWD" "$DIGITS"
o2-rich-clusterize --input "$DIGITS" --output "$OUT" 2>&1 | tee "$LOG"
[[ -s "$OUT" ]] || fail "Clusterizer did not produce $OUT"
printf '\nResults saved in %s\n' "$PWD"
ls -lh -- "$OUT" "$LOG"
RICH_BASH_BODY
)
