#!/usr/bin/env bash
# Redraw ML diagnostics from saved test predictions and training importances.
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$SCRIPT_DIR/rich_paths.sh"
ASSETS=$(rich_assets_dir)
PYTHON=${PYTHON_BIN:-python3}

# Accept explicit ML directories as before; otherwise locate the latest
# completed ML validation (not a progressive scan or an individual model).
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      echo 'Usage: debug_RICH_ml.sh [ml_directory] [--output DIRECTORY]'
      echo 'Without ml_directory, select the newest completed ML validation.'
      exit 0
      ;;
  esac
done
ML_DIR=$("$PYTHON" -B - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser(add_help=False)
p.add_argument('ml_directory', nargs='?')
p.add_argument('--output')
a = p.parse_args()
# Explicit paths retain the original behavior, including the ability to
# recover plots after an interrupted plotting stage.
if a.ml_directory is not None:
    sys.exit(0)

sim = Path(os.environ.get('RICH_SIM_DIR') or 'alice3_rich_test_generation').resolve()
match_source = bool(os.environ.get('RICH_SIM_DIR'))
required = ('predictions.csv', 'manifest.json', 'physical_metrics_vs_p.csv',
            'training_target_metrics_vs_p.csv', 'physical_confusion.csv',
            'training_target_confusion.csv')
species = ('Elec', 'Muon', 'Pion', 'Kaon', 'Prot')

def check(root):
    cfg = json.loads((root / 'manifest.json').read_text())
    if not isinstance(cfg.get('scan'), str) or not cfg.get('cases') or not cfg.get('modes'):
        raise ValueError('not an ML validation manifest')
    train = set(json.loads((root / 'train_events.json').read_text()))
    test = set(json.loads((root / 'test_events.json').read_text()))
    if not train or not test or train & test:
        raise ValueError('invalid event partition')
    if match_source:
        source = Path(cfg['scan']) / 'source_simulation.txt'
        if not source.is_file() or Path(source.read_text().strip()).resolve() != sim:
            raise ValueError('different or unknown source generation')
    for case in cfg['cases']:
        for mode in cfg['modes']:
            work = root / (case['role'] + '_' + case['id']) / mode
            files = [work / 'test' / name for name in required]
            files += [work / 'model' / 'manifest.json']
            files += [work / 'model' / (sp + '_importance.csv') for sp in species]
            for f in files:
                if not f.is_file() or f.stat().st_size == 0:
                    raise ValueError(f'missing or empty input: {f}')
    return (root / 'COMPLETE').stat().st_mtime_ns

valid = []
for parent in {Path.cwd().resolve(), sim.parent}:
    if not parent.is_dir():
        continue
    for root in parent.iterdir():
        if not root.is_dir() or not (root / 'COMPLETE').is_file() or not (root / 'manifest.json').is_file():
            continue
        try:
            valid.append((check(root), str(root.resolve())))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f'[ML debug] Skipping {root}: {exc}', file=sys.stderr)
if not valid:
    sys.exit('ERROR: No completed ML validation found. Run run_RICH_ml_validation.sh first, or provide the ML output directory explicitly.')
root = max(valid)[1]
print(f'[ML debug] Automatically selected ML results: {root}', file=sys.stderr)
print(root)
PY
)
if [[ -n "$ML_DIR" ]]; then
  set -- "$ML_DIR" "$@"
fi
exec "$PYTHON" "$ASSETS/reconstruction/ml/debug_rich_ml.py" "$@"
