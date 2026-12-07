#!/usr/bin/env bash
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
  --event-tail-ns "$TAIL_NS" "${FLAGS[@]}" "${EXTRA[@]}" 2>&1 | tee "$LOG"
