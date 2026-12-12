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

# Usage: ./run_RICH_digitization.sh [--force|-f] [simulation_directory]
# Run inside the O2 environment. Relative paths are relative to the working directory.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
FORCE=false
SIM_DIR=""
TRACK_ARGS=()
RUN_TRACKS=true
while (( $# > 0 )); do
    case "$1" in
        --force|-f) FORCE=true ;;
        --skip-tracks) RUN_TRACKS=false ;;
        --track-time-resolution-ps|--aerogel-time-resolution-ps|--photoplane-time-resolution-ps|--track-seed)
            [[ $# -ge 2 ]] || { echo "ERROR: missing value for $1" >&2; exit 1; }
            opt=$1; [[ $opt != --track-seed ]] || opt=--seed
            TRACK_ARGS+=("$opt" "$2"); shift ;;
        --no-track-smearing) TRACK_ARGS+=(--no-smearing) ;;
        --help|-h)
            echo "Usage: $0 [--force|-f] [simulation_directory]"
            echo '  Default directory: alice3_rich_test_generation'
            echo '  --force, -f: replace existing digitization ROOT files and logs.'
            echo '  --track-time-resolution-ps PS: both reference surfaces (default 50).'
            echo '  --aerogel-time-resolution-ps PS / --photoplane-time-resolution-ps PS: independent resolutions.'
            echo '  --track-seed N: auxiliary smearing seed (default 12345).'
            echo '  --no-track-smearing: auxiliary ideal true times.'
            echo '  --skip-tracks: run only the original four tests (legacy simulation).'
            exit 0 ;;
        --*) echo "ERROR: unknown option $1" >&2; exit 1 ;;
        *)
            [[ -z "$SIM_DIR" ]] || { echo 'ERROR: specify only one simulation directory.' >&2; exit 1; }
            SIM_DIR=$1 ;;
    esac
    shift
done
SIM_DIR=${SIM_DIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
if [[ "$SIM_DIR" != /* ]]; then
    SIM_DIR="$PWD/$SIM_DIR"
fi

command -v o2-rich-digitize >/dev/null || {
    echo 'ERROR: o2-rich-digitize not found. Load the O2 environment first.' >&2
    exit 1
}
if [[ "$RUN_TRACKS" == true ]]; then
    command -v o2-rich-track-digitize >/dev/null || {
        echo 'ERROR: o2-rich-track-digitize not found. Load the updated O2 environment.' >&2; exit 1;
    }
fi
cd -- "$SIM_DIR"
for file in o2sim_HitsRCH.root o2sim_Kine.root o2sim_geometry.root; do
    [[ -s "$file" ]] || { echo "ERROR: missing or empty $file" >&2; exit 1; }
done

# Protect existing results unless overwriting is explicitly requested.
for name in ideal active PDE full; do
    for file in "digits_${name}.root" "digitization_${name}.log"; do
        if [[ -e "$file" || -L "$file" ]]; then
            if [[ "$FORCE" != true ]]; then
                echo "ERROR: $file already exists. Move it or rerun with --force." >&2
                exit 1
            fi
            [[ ! -d "$file" || -L "$file" ]] || { echo "ERROR: $file is a directory." >&2; exit 1; }
        fi
    done
    # A partial file may indicate an unfinished or concurrent digitization.
    if [[ -e "digits_${name}.root.partial" || -L "digits_${name}.root.partial" ]]; then
        echo "ERROR: digits_${name}.root.partial exists. Check that no digitization is running before moving it." >&2
        exit 1
    fi
done

# Protect the new auxiliary outputs as well, before starting any test.
TRACK_OUTPUTS=(o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root digitization_tracks.log)
if [[ "$RUN_TRACKS" == true ]]; then
    for file in ${TRACK_OUTPUTS[@]+"${TRACK_OUTPUTS[@]}"}; do
        if [[ -e "$file" || -L "$file" ]]; then
            [[ "$FORCE" == true ]] || { echo "ERROR: $file already exists. Move it or rerun with --force." >&2; exit 1; }
            [[ ! -d "$file" || -L "$file" ]] || { echo "ERROR: $file is a directory." >&2; exit 1; }
        fi
        if [[ -e "$file.partial" || -L "$file.partial" ]]; then
            echo "ERROR: $file.partial exists. Check that no digitization is running before moving it." >&2; exit 1
        fi
    done
fi

# The digitizer itself refuses to overwrite files; remove only the outputs
# of the test about to run, leaving all original simulation files untouched.
prepare_output() {
    local name=$1
    if [[ "$FORCE" == true ]]; then
        rm -f -- "digits_${name}.root" "digitization_${name}.log"
    fi
}

echo '[1/4] Ideal digitization'
prepare_output ideal
o2-rich-digitize \
    --no-dead-regions \
    --no-pde \
    --no-smearing \
    --keep-reentries \
    --output digits_ideal.root \
    2>&1 | tee digitization_ideal.log

echo '[2/4] Dead-region rejection'
prepare_output active
o2-rich-digitize \
    --no-pde \
    --no-smearing \
    --keep-reentries \
    --output digits_active.root \
    2>&1 | tee digitization_active.log

echo '[3/4] Dead regions + PDE'
prepare_output PDE
o2-rich-digitize \
    --no-smearing \
    --keep-reentries \
    --output digits_PDE.root \
    2>&1 | tee digitization_PDE.log

echo '[4/4] Full digitization'
prepare_output full
o2-rich-digitize \
    --output digits_full.root \
    2>&1 | tee digitization_full.log

if [[ "$RUN_TRACKS" == true ]]; then
    echo '[Auxiliary] Track reference digitization (aerogel and photoplane)'
    if [[ "$FORCE" == true ]]; then rm -f -- ${TRACK_OUTPUTS[@]+"${TRACK_OUTPUTS[@]}"}; fi
    o2-rich-track-digitize ${TRACK_ARGS[@]+"${TRACK_ARGS[@]}"} 2>&1 | tee digitization_tracks.log
fi

printf '\n=== Digitization summaries ===\n'
for name in ideal active PDE full; do
    printf '\n--- %s ---\n' "$name"
    grep -E 'Modules:|Event [0-9]+:|Total:|Output:' "digitization_${name}.log"
done
printf '\nResults saved in %s\n' "$PWD"
ls -lh digits_{ideal,active,PDE,full}.root

if [[ "$RUN_TRACKS" == true ]]; then
    printf '\n--- Auxiliary track references ---\n'
    grep -E '^\[RICH tracks\]' digitization_tracks.log
    ls -lh o2sim_RCHTracksAerogel.root o2sim_RCHTracksPhotoPlane.root
fi
RICH_BASH_BODY
)
