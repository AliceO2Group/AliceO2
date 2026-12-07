#!/usr/bin/env bash
set -Eeuo pipefail
# Run from the parent directory, alongside run_RICH_digitization.sh.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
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
