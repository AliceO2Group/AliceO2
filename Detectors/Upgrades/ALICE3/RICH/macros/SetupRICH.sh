#!/bin/sh
# Install the RICH study helpers into the current working directory.
# Like SetupFluenceStudyGeant.sh, run all work in a subshell.
(
  set -eu
  force=0; dry=0
  case ${RICH_SETUP_PATH:-} in
    ?*) setup_path=$RICH_SETUP_PATH;;
    *)
      if [ -n "${BASH_VERSION:-}" ]; then
        setup_path=$(eval 'printf "%s" "${BASH_SOURCE[0]}"')
      elif [ -n "${ZSH_VERSION:-}" ]; then
        setup_path=$(eval 'printf "%s" "${(%):-%x}"')
      elif [ -n "${KSH_VERSION:-}" ]; then
        setup_path=$(eval 'printf "%s" "${.sh.file}"' 2>/dev/null || true)
        [ -n "$setup_path" ] || setup_path=$0
      else
        setup_path=$0
      fi;;
  esac
  # In POSIX shells without source-file introspection use execution or override.
  case "$setup_path" in
    */*) ;;
    *) if [ -f "$setup_path" ]; then setup_path=./$setup_path; else setup_path=$(command -v "$setup_path" 2>/dev/null || printf '%s' "$setup_path"); fi;;
  esac
  for arg in "$@"; do
    case "$arg" in
      --force) force=1;;
      --dry-run) dry=1;;
      --help|-h)
        printf '%s\n' 'Usage: source /path/to/RICH/macros/SetupRICH.sh [--force] [--dry-run]' \
          '       sh /path/to/RICH/macros/SetupRICH.sh [--force] [--dry-run]' \
          'Copies helpers and calibration assets into the current directory.' \
          '--force: back up differing files before replacing them.' \
          'For POSIX dot sourcing without pathname introspection, set RICH_SETUP_PATH first.'
        exit 0;;
      *) printf 'ERROR: unknown option %s\n' "$arg" >&2; exit 1;;
    esac
  done
  src=$(CDPATH= cd -- "$(dirname -- "$setup_path")" && pwd -P)
  dst=$(pwd -P)
  [ -f "$src/rich_paths.sh" ] && [ -d "$src/../calibration" ] || {
    echo 'ERROR: cannot locate RICH/macros. Execute SetupRICH.sh or set RICH_SETUP_PATH to its full path before sourcing.' >&2; exit 1;
  }
  # Use the canonical ALICE3 field macro (already registered for O2 tests).
  field="$src/../../macros/ALICE3Field.C"
  [ -s "$field" ] || { printf 'ERROR: missing canonical ALICE3 field macro %s\n' "$field" >&2; exit 1; }
  # Two passes: verify every source and destination before copying anything.
  check_or_copy() {
    from=$1; to=$2; executable=$3
    [ -f "$from" ] || { printf 'ERROR: missing source %s\n' "$from" >&2; exit 1; }
    if [ -L "$to" ] || [ -d "$to" ]; then
      printf 'ERROR: refusing to replace symlink or directory %s\n' "$to" >&2; exit 1
    fi
    if [ -f "$to" ] && cmp -s "$from" "$to"; then
      if [ "$phase" = copy ] && [ "$dry" -eq 0 ] && [ "$executable" = yes ]; then chmod a+rx -- "$to"; fi
      return
    fi
    if [ -e "$to" ] && [ "$force" -ne 1 ]; then
      printf 'ERROR: differing file %s (use --force to back up and replace)\n' "$to" >&2; exit 1
    fi
    if [ "$phase" = check ]; then return; fi
    printf '%s -> %s\n' "$from" "$to"
    [ "$dry" -eq 0 ] || return 0
    mkdir -p -- "$(dirname -- "$to")"
    if [ -e "$to" ]; then
      backup="$to.bak.$(date +%Y%m%d_%H%M%S)"; i=0
      while [ -e "$backup" ] || [ -L "$backup" ]; do i=$((i+1)); backup="$to.bak.$(date +%Y%m%d_%H%M%S).$i"; done
      cp -p -- "$to" "$backup"
    fi
    cp -- "$from" "$to"
    [ "$executable" = no ] || chmod a+rx -- "$to"
  }
  for dir in "$dst/RICH_assets" "$dst/RICH_assets/calibration" "$dst/RICH_assets/simulation" "$dst/RICH_assets/reconstruction" "$dst/RICH_assets/reconstruction/ml"; do
    if [ -L "$dir" ] || { [ -e "$dir" ] && [ ! -d "$dir" ]; }; then
      printf 'ERROR: unsafe asset directory %s\n' "$dir" >&2; exit 1
    fi
  done
  for phase in check copy; do
    for name in run_RICH_generation.sh run_RICH_digitization.sh run_RICH_clusterization.sh run_RICH_reconstruction.sh debug_RICH_digitization.sh debug_RICH_reconstruction.sh scan_RICH_reconstruction.sh debug_RICH_reconstruction_scan.sh scan_RICH_progressive.sh scan_RICH_progressive_core.sh debug_RICH_progressive_scan.sh run_RICH_ml_validation.sh debug_RICH_ml.sh rich_paths.sh; do
      check_or_copy "$src/$name" "$dst/$name" yes
    done
    check_or_copy "$field" "$dst/ALICE3Field.C" no
    for file in "$src/../calibration/"*; do
      [ -f "$file" ] || continue
      check_or_copy "$file" "$dst/RICH_assets/calibration/$(basename -- "$file")" no
    done
    check_or_copy "$src/../simulation/debug_RICH_readout.py" "$dst/RICH_assets/simulation/debug_RICH_readout.py" no
    for name in rich_ml.py run_ml_validation.py debug_rich_ml.py requirements.txt; do
      check_or_copy "$src/../reconstruction/ml/$name" "$dst/RICH_assets/reconstruction/ml/$name" no
    done
    check_or_copy "$src/README.md" "$dst/README_RICH.md" no
  done
  if [ "$dry" -eq 1 ]; then echo 'Dry run: no files changed.'; else printf 'RICH helpers ready in %s\n' "$dst"; fi
)
