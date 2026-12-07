#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT
cxx=${CXX:-g++}
for test in testRICHResponse testRICHReadout testRICHElectronics; do
  "$cxx" -std=c++17 -O2 -Ibase/include -Isimulation/include simulation/test/${test}.cxx simulation/src/Digitizer.cxx simulation/src/ElectronicsResponse.cxx base/src/Segmentation.cxx -o "$tmp/$test"
  "$tmp/$test"
done
for test in testRICHReconstruction testRICHGasReconstruction; do
  "$cxx" -std=c++17 -O2 -Ireconstruction/include reconstruction/test/${test}.cxx reconstruction/src/CherenkovReconstruction.cxx -o "$tmp/$test"
  "$tmp/$test"
done
while IFS= read -r -d '' script; do bash -n "$script"; done < <(find . -name '*.sh' -print0)
python3 - <<'PY'
import ast
from pathlib import Path
for p in Path('.').rglob('*.py'):
    ast.parse(p.read_text(),filename=str(p))
print('PASS: Python source syntax')
PY
