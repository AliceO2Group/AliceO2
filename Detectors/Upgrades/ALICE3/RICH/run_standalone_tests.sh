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
CDPATH= cd -- "$(dirname -- "$0")"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/rich-standalone.XXXXXXXX"); trap 'rm -rf -- "$tmp"' EXIT
cxx=${CXX:-g++}
for test in testRICHResponse testRICHReadout testRICHElectronics; do
  "$cxx" -std=c++17 -O2 -Ibase/include -Isimulation/include simulation/test/${test}.cxx simulation/src/Digitizer.cxx simulation/src/ElectronicsResponse.cxx base/src/Segmentation.cxx -o "$tmp/$test"
  "$tmp/$test"
done
for test in testRICHReconstruction testRICHGasReconstruction; do
  "$cxx" -std=c++17 -O2 -Ireconstruction/include reconstruction/test/${test}.cxx reconstruction/src/CherenkovReconstruction.cxx -o "$tmp/$test"
  "$tmp/$test"
done
while IFS= read -r -d '' script; do
  sh -n "$script"
  if grep -q '^RICH_BASH_BODY$' "$script"; then
    awk '/^  exec bash -c .*RICH_BASH_BODY/ {body=1; next} /^RICH_BASH_BODY$/ {body=0; next} body' "$script" | bash -n
  else
    bash -n "$script"
  fi
done < <(find . -name '*.sh' -print0)
python3 - <<'PY'
import ast
from pathlib import Path
for p in Path('.').rglob('*.py'):
    ast.parse(p.read_text(),filename=str(p))
print('PASS: Python source syntax')
PY
RICH_BASH_BODY
)
