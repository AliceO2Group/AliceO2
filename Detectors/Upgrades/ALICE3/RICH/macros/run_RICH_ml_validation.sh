#!/usr/bin/env bash
# Prepare, train and test ML on two completed progressive configurations.
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$SCRIPT_DIR/rich_paths.sh"
ASSETS=$(rich_assets_dir)
PYTHON=${PYTHON_BIN:-python3}
REQUIREMENTS="$ASSETS/reconstruction/ml/requirements.txt"

# Help does not need a scan or any ML packages.
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo "If no scan directory is supplied, use the newest compatible completed physics scan."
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

# Install missing or outdated ML dependencies in the selected Python environment.
check_ml_dependencies() {
  "$PYTHON" - <<'PYTHON_CHECK'
import numpy, pandas, uproot, awkward, xgboost, matplotlib
from importlib.metadata import version
for package, minimum in (("uproot", 5), ("awkward", 2), ("xgboost", 2)):
    installed = version(package)
    if int(installed.split(".", 1)[0]) < minimum:
        raise RuntimeError(f"{package}>={minimum} required; found {installed}")
PYTHON_CHECK
}

if ! check_ml_dependencies >/dev/null 2>&1; then
  echo "[setup] Installing missing or outdated ML dependencies..."
  "$PYTHON" -m pip install -r "$REQUIREMENTS"
fi
check_ml_dependencies
exec "$PYTHON" "$ASSETS/reconstruction/ml/run_ml_validation.py" "$@"
