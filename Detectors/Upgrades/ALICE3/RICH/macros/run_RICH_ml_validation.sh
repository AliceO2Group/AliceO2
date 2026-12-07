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
# Prepare, train and test ML on two completed progressive configurations.
set -Eeuo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
source "$SCRIPT_DIR/rich_paths.sh"
ASSETS=$(rich_assets_dir)
PYTHON=${PYTHON_BIN:-python3}
REQUIREMENTS="$ASSETS/reconstruction/ml/requirements.txt"

# Installation is opt-in. Remove the wrapper-only flag before passing the
# remaining arguments to the original Python scan resolver and ML driver.
INSTALL_DEPS=false
ML_ARGS=()
while (($#)); do
  case "$1" in
    --install-deps) INSTALL_DEPS=true;;
    --) ML_ARGS+=("$@"); break;;
    *) ML_ARGS+=("$1");;
  esac
  shift
done
set -- ${ML_ARGS[@]+"${ML_ARGS[@]}"}

# Help does not need a scan or any ML packages.
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "If no scan directory is supplied, use the newest compatible completed physics scan."
      echo "  --install-deps  Explicitly allow pip to install missing/outdated ML packages."
      echo "                  Default: report problems and stop without installing anything."
      echo "                  Never installs in --dry-run or --help mode."
      exec "$PYTHON" "$ASSETS/reconstruction/ml/run_ml_validation.py" "$@"
      ;;
  esac
done

# Resolve the scan before installing packages or creating any ML outputs.
# Reuse the Python driver's own manifest and ROOT-file checks.
AUTO_SCAN=$("$PYTHON" -B - "$ASSETS/reconstruction/ml" "$@" <<'PYTHON_SCAN'
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from run_ml_validation import read_cases

# Parse the driver's options so their values are never mistaken for a scan path.
p = argparse.ArgumentParser(add_help=False)
p.add_argument('scan', nargs='?')
p.add_argument('--reference-case', default='20', choices=['04','05','06','07','20'])
p.add_argument('--electronics-case', default='17', choices=['09','11','12','13','14','15','17','18','19'])
for option in ('output', 'plot-output', 'modes', 'jobs', 'estimators', 'depth',
               'seed', 'theta-sigma', 'time-sigma', 'time-sigma-model',
               'timing-model', 'pmax', 'pbin', 'threshold', 'target-policy'):
    p.add_argument('--' + option)
p.add_argument('--dry-run', action='store_true')
a = p.parse_args(sys.argv[2:])


def resolve_scan(path):
    path = path.resolve()
    if not (path / 'cases.tsv').is_file() and (path / 'physics' / 'cases.tsv').is_file():
        path = path / 'physics'
    return path


def check_scan(path):
    return read_cases(path, a.reference_case, a.electronics_case, a.modes or "aerogel,gas,aerogelplusgas")


def info(message):
    print(message, file=sys.stderr, flush=True)


if a.scan is not None:
    scan = resolve_scan(Path(a.scan))
    try:
        check_scan(scan)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f'ERROR: Invalid ML input scan {scan}: {exc}')
    info(f'[ML] Explicit physics scan: {scan}')
    # Keep the original argument list for explicit selection.
    sys.exit(0)

sim = Path(os.environ.get('RICH_SIM_DIR') or 'alice3_rich_test_generation').resolve()
match_source = bool(os.environ.get('RICH_SIM_DIR')) or sim.is_dir()
default = sim.with_name(sim.name + '_progressive_physics')
candidates = {default}
# The no-argument progressive launcher creates timestamped master directories
# with a physics/ child. The explicit --physics launcher creates a sibling
# *_progressive_physics directory. Also accept custom masters with physics/.
for parent in {Path.cwd().resolve(), sim.parent}:
    if not parent.is_dir():
        continue
    for child in parent.iterdir():
        if not child.is_dir():
            continue
        if (child / 'physics' / 'cases.tsv').is_file():
            candidates.add((child / 'physics').resolve())
        if (child.name.endswith('_progressive_physics') or child.name == 'physics') and (child / 'cases.tsv').is_file():
            candidates.add(child.resolve())

valid = []
for scan in sorted(candidates):
    if not (scan / 'cases.tsv').is_file():
        continue
    try:
        cases = check_scan(scan)
        if match_source:
            source_file = scan / 'source_simulation.txt'
            if not source_file.is_file():
                raise ValueError('missing source_simulation.txt; cannot verify generation')
            source = Path(source_file.read_text().strip()).resolve()
            if source != sim:
                raise ValueError(f'belongs to a different generation: {source}')
        # Rank by the time at which both required cases were complete, not by
        # directory mtime (which can change when plotting or inspecting data).
        completed = max((directory / 'COMPLETE').stat().st_mtime_ns
                        for _, _, directory in cases)
        valid.append((completed, str(scan)))
    except (OSError, ValueError, KeyError) as exc:
        info(f'[ML] Skipping {scan}: {exc}')

if not valid:
    info(f'ERROR: No completed compatible physics scan for cases {a.reference_case} and {a.electronics_case}.')
    if match_source:
        info(f'[ML] Required source generation: {sim}')
    info('Run scan_RICH_progressive.sh --physics --cases '
         f'{a.reference_case},{a.electronics_case}, or supply a completed scan directory explicitly.')
    sys.exit(1)

scan = max(valid)[1]
info(f'[ML] Automatically selected physics scan: {scan}')
info(f'[ML] Reference case: {a.reference_case}; electronics case: {a.electronics_case}')
print(scan)
PYTHON_SCAN
)
if [[ -n "$AUTO_SCAN" ]]; then
  set -- "$AUTO_SCAN" "$@"
fi

# Dry-run validates the scan and prints commands but does not install packages.
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then
    exec "$PYTHON" "$ASSETS/reconstruction/ml/run_ml_validation.py" "$@"
  fi
done

# Check the selected Python environment without modifying its packages by
# default. Only explicitly authorized, missing/outdated requirements are passed
# to pip. A broken import alone does not trigger an automatic reinstall.
"$PYTHON" -B - "$REQUIREMENTS" "$INSTALL_DEPS" <<'PYTHON_CHECK'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import shlex
import subprocess
import sys

requirements, allow_install = sys.argv[1:]
specs = []
for line in Path(requirements).read_text().splitlines():
    spec = line.split('#', 1)[0].strip()
    if not spec:
        continue
    match = re.fullmatch(r'([A-Za-z0-9_]+)(?:>=(\d+))?', spec)
    if match is None:
        sys.exit(f'ERROR: Unsupported ML requirement {spec!r}; check {requirements} manually.')
    name, minimum = match.groups()
    specs.append((name, int(minimum) if minimum is not None else None, spec))


def check():
    needed, broken = [], []
    print(f'[setup] Checking ML dependencies in {sys.executable}', flush=True)
    for name, minimum, spec in specs:
        try:
            installed = version(name)
        except PackageNotFoundError:
            print(f'  MISSING: {name} (requires {spec})', flush=True)
            needed.append(spec)
            continue
        # Preserve the existing major-version thresholds (>=5, >=2, >=2).
        major = re.match(r'^(\d+)(?:\.|$)', installed)
        if minimum is not None and major is None:
            print(f'  UNVERIFIED: {name} {installed} (requires {spec})', flush=True)
            broken.append(name)
            continue
        if minimum is not None and int(major.group(1)) < minimum:
            print(f'  OUTDATED: {name} {installed} (requires {spec})', flush=True)
            needed.append(spec)
            continue
        result = subprocess.run([sys.executable, '-B', '-c', f'import {name}'],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            print(f'  IMPORT FAILED: {name} {installed} (requires {spec})', flush=True)
            if result.stderr.strip():
                print(result.stderr.rstrip(), flush=True)
            broken.append(name)
        else:
            print(f'  OK: {name} {installed} (requires {spec})', flush=True)
    return needed, broken


needed, broken = check()
if needed:
    command = [sys.executable, '-m', 'pip', 'install', *needed]
    print('[setup] Missing or outdated requirements: ' + ', '.join(needed), flush=True)
    print('[setup] Proposed command: ' + shlex.join(command), flush=True)
    print('[setup] WARNING: pip may replace installed versions and change transitive dependencies.', flush=True)
    if allow_install != 'true':
        print('[setup] No packages installed or changed. To opt in, repeat the same command with --install-deps.', flush=True)
        print('[setup] Alternatively, run the proposed command in a dedicated Python environment.', flush=True)
        sys.exit(1)
    print('[setup] --install-deps explicitly enabled; running the command above.', flush=True)
    subprocess.run(command, check=True)
    needed, broken = check()
if needed or broken:
    if broken:
        print('[setup] Packages requiring manual investigation: ' + ', '.join(broken), flush=True)
        print('[setup] No automatic forced reinstall is attempted for failed imports.', flush=True)
    sys.exit('ERROR: ML dependencies are not ready; resolve the issues above and retry.')
print('[setup] All ML dependencies are ready.', flush=True)
PYTHON_CHECK
exec "$PYTHON" "$ASSETS/reconstruction/ml/run_ml_validation.py" "$@"
RICH_BASH_BODY
)
