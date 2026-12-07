#!/usr/bin/env bash
set -Eeuo pipefail
# Standalone response calibration; no ROOT/O2 needed. Same C++ implementation as digitization.
# --response-model off|sipm|alcor|sipm_plus_alcor (default: sipm_plus_alcor).
RICH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TMP=$(mktemp -d); trap 'rm -rf -- "$TMP"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -I"$RICH/base/include" -I"$RICH/simulation/include" \
  "$RICH/simulation/src/ElectronicsResponse.cxx" "$RICH/simulation/src/scanRICHElectronics.cxx" -o "$TMP/scanRICHElectronics"
"$TMP/scanRICHElectronics" "$@"
