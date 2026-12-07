#!/usr/bin/env bash
# Locate resources without embedding the machine-specific O2 checkout path.
rich_assets_dir() {
  if [[ -d "$SCRIPT_DIR/RICH_assets/calibration" ]]; then
    printf '%s\n' "$SCRIPT_DIR/RICH_assets"
  elif [[ -d "$SCRIPT_DIR/../calibration" ]]; then
    (cd -- "$SCRIPT_DIR/.." && pwd -P)
  else
    printf 'ERROR: RICH assets missing; run SetupRICH.sh again.\n' >&2
    return 1
  fi
}
