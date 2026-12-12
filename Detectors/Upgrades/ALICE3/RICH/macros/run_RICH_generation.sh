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
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: $0 [events] [workers] [rich|simplified|full-simple|full] or --inspect-only [directory]"
  echo "Defaults: 200 events, 1 worker, full, 2 T ALICE3 field. Set OUTDIR, RICH_FIELD=off, or FIELD_MACRO to override."
  exit 0
fi

# Run inside an O2 environment built with ENABLE_UPGRADES=ON.
# Usage: ./run_RICH_test_fast_v4.sh [number_of_events] [number_of_workers] [rich|simplified|full-simple|full]
# Or: ./run_RICH_test_fast_v4.sh --inspect-only [output_directory]
# This variant forces O2 simulation shared memory OFF.
# Auxiliary reference layers enabled by default. Override with environment variables:
# ENABLE_AEROGEL_TRACK_REF=true/false ENABLE_PHOTOPLANE_TRACK_REF=true/false
# AEROGEL_TRACK_REF_THICKNESS_CM=0.001 PHOTOPLANE_TRACK_REF_THICKNESS_CM=0.001
# TRACK_REF_MIN_MOMENTUM_GEV=0.010; INSPECT_TRACK_REFERENCES=false for legacy files only.
ENABLE_AEROGEL_TRACK_REF=${ENABLE_AEROGEL_TRACK_REF:-true}
ENABLE_PHOTOPLANE_TRACK_REF=${ENABLE_PHOTOPLANE_TRACK_REF:-true}
AEROGEL_TRACK_REF_THICKNESS_CM=${AEROGEL_TRACK_REF_THICKNESS_CM:-0.001}
PHOTOPLANE_TRACK_REF_THICKNESS_CM=${PHOTOPLANE_TRACK_REF_THICKNESS_CM:-0.001}
TRACK_REF_MIN_MOMENTUM_GEV=${TRACK_REF_MIN_MOMENTUM_GEV:-0.010}
INSPECT_TRACK_REFERENCES=${INSPECT_TRACK_REFERENCES:-true}
for value in "$ENABLE_AEROGEL_TRACK_REF" "$ENABLE_PHOTOPLANE_TRACK_REF" "$INSPECT_TRACK_REFERENCES"; do
  [[ $value == true || $value == false ]] || { echo "Reference flags must be true or false." >&2; exit 1; }
done
# Save these settings for the read-only Python inspection.
export INSPECT_TRACK_REFERENCES TRACK_REF_MIN_MOMENTUM_GEV
if [[ ${1:-} == --inspect-only ]]; then
  cd "${2:-${OUTDIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}}"
  echo "[INFO] Inspecting existing simulation in $PWD (no simulation will run)"
else
NEVENTS=${1:-200}
NWORKERS=${2:-1}
SEED=${SEED:-12345}
GEOMETRY=${3:-full}
OUTDIR=${OUTDIR:-${RICH_SIM_DIR:-alice3_rich_test_generation}}
# Keep even secondaries that did not produce hits, for optical diagnostics.
PRUNE_KINE=${PRUNE_KINE:-false}

[[ $NEVENTS =~ ^[1-9][0-9]*$ && $NWORKERS =~ ^[1-9][0-9]*$ ]] || { echo 'Events and workers must be positive integers.' >&2; exit 1; }
[[ $PRUNE_KINE == true || $PRUNE_KINE == false ]] || { echo 'PRUNE_KINE must be true or false.' >&2; exit 1; }

for cmd in o2-sim-run5; do
  command -v "$cmd" >/dev/null || { echo "Missing $cmd: load an upgrade-enabled O2 environment." >&2; exit 1; }
done
: "${O2_ROOT:?Load your O2 environment first}"

# ALICE3 uses the JIT field hook, not the Run-3 nominal field setting.
RICH_FIELD=${RICH_FIELD:-2T}
FIELD_ARGS=()
case "$RICH_FIELD" in
  2T|2t|on)
    DEFAULT_FIELD_MACRO=$SCRIPT_DIR/ALICE3Field.C
    if [[ -d $SCRIPT_DIR/../calibration && -s $SCRIPT_DIR/../../macros/ALICE3Field.C ]]; then DEFAULT_FIELD_MACRO=$SCRIPT_DIR/../../macros/ALICE3Field.C; fi
    FIELD_MACRO=${FIELD_MACRO:-$DEFAULT_FIELD_MACRO}
    [[ -s $FIELD_MACRO ]] || { echo "Missing field macro: $FIELD_MACRO" >&2; exit 1; }
    FIELD_MACRO=$(CDPATH= cd -- "$(dirname -- "$FIELD_MACRO")" && pwd -P)/$(basename -- "$FIELD_MACRO")
    export ALICE3_SIM_FIELD=ON
    ;;
  off|0|0T)
    unset ALICE3_SIM_FIELD ALICE3_MAGFIELD_MACRO
    FIELD_ARGS=(--field 0)
    ;;
  *) echo "Invalid RICH_FIELD: $RICH_FIELD (use 2T or off)" >&2; exit 1;;
esac
# Force simulation shared memory OFF for this run.
export ALICE_NOSIMSHM=1

mkdir -p "$OUTDIR"
cd "$OUTDIR"
# Never silently overwrite a previous simulation or its logs.
if [[ -e simulation.log || -e o2sim_Kine.root || -e o2sim_HitsRCH.root ]]; then
  echo "Output already exists in $PWD. Set OUTDIR to a new folder." >&2
  exit 1
fi

# Save the actual field macro with the generated data for reproducibility.
if [[ -n ${ALICE3_SIM_FIELD:-} ]]; then
  if [[ ! $FIELD_MACRO -ef ALICE3Field.C ]]; then cp -- "$FIELD_MACRO" ALICE3Field.C; fi
  export ALICE3_MAGFIELD_MACRO="$PWD/ALICE3Field.C"
fi
printf 'RICH_FIELD=%s\nALICE3_MAGFIELD_MACRO=%s\n' "$RICH_FIELD" "${ALICE3_MAGFIELD_MACRO:-}" > simulation_field.txt
echo "[INFO] Magnetic field: $RICH_FIELD (${ALICE3_MAGFIELD_MACRO:-disabled})"

# ALICE3 geometry selection; no digitization or reconstruction.
# The snapshot's default G4 physics list is FTFP_BERT_EMV+optical.
# CKOV is explicitly enabled. Keep the default geometry and optical tables.
# Use ideal geometry: no CCDB alignment retrieval for this standalone hit test.
CONFIG="GlobalSimProcs.CKOV=1;Stack.storeSecondaries=true;Stack.pruneKine=${PRUNE_KINE};align-geom.mDetectors=none"
CONFIG+=";RICHBase.enableAerogelTrackReference=${ENABLE_AEROGEL_TRACK_REF};RICHBase.enablePhotoPlaneTrackReference=${ENABLE_PHOTOPLANE_TRACK_REF}"
CONFIG+=";RICHBase.aerogelTrackReferenceThickness=${AEROGEL_TRACK_REF_THICKNESS_CM};RICHBase.photoPlaneTrackReferenceThickness=${PHOTOPLANE_TRACK_REF_THICKNESS_CM};RICHBase.trackReferenceMinMomentum=${TRACK_REF_MIN_MOMENTUM_GEV}"

# Simplified layouts of the non-RICH tracking and timing detectors.
SIMPLE_CONFIG="TRKBase.layoutMLOT=0;TRKBase.layoutVD=1;FT3Base.layoutFT3=0;IOTOFBase.segmentedInnerTOF=false;IOTOFBase.segmentedOuterTOF=false"
MODULE_ARGS=()
case "$GEOMETRY" in
  rich)
    MODULE_ARGS=(-m RCH A3IP HALL MAG A3MAG)
    ;;
  simplified)
    MODULE_ARGS=(-m TRK FT3 TF3 RCH A3IP HALL MAG A3MAG)
    CONFIG+=";${SIMPLE_CONFIG}"
    ;;
  full-simple)
    CONFIG+=";${SIMPLE_CONFIG}"
    ;;
  full)
    # Use the current O2 default layouts, with the Fluence module exclusions.
    MODULE_ARGS=(--skipModules ECL FCT FD3 HALL MAG)
    # Only override the passive magnet geometry; keep the latest detector defaults.
    CONFIG+=";Alice3PassiveBase.mMagnetLayout=MagThickRadius"
    ;;
  *)
    echo "Unknown geometry mode: $GEOMETRY (use rich, simplified, full-simple or full)" >&2
    exit 1
    ;;
esac

echo "[INFO] Geometry mode: $GEOMETRY"
echo "[INFO] ALICE_NOSIMSHM=${ALICE_NOSIMSHM} (shared memory disabled)"
echo "[INFO] Running with N events = ${NEVENTS}, N workers = ${NWORKERS}"
echo "[INFO] Track references: aerogel=$ENABLE_AEROGEL_TRACK_REF, photoplane=$ENABLE_PHOTOPLANE_TRACK_REF; p > $TRACK_REF_MIN_MOMENTUM_GEV GeV/c"
printf '%s\n' "$CONFIG" > simulation_config.txt

o2-sim-run5 \
  --detectorList ALICE3 \
  ${FIELD_ARGS[@]+"${FIELD_ARGS[@]}"} \
  ${MODULE_ARGS[@]+"${MODULE_ARGS[@]}"} \
  -e TGeant4 \
  -g pythia8pp \
  -n "$NEVENTS" \
  -j "$NWORKERS" \
  --seed "$SEED" \
  -o o2sim \
  --configKeyValues "$CONFIG" \
  2>&1 | tee simulation.log

fi

for file in o2sim_HitsRCH.root o2sim_Kine.root; do
  [[ -s $file ]] || { echo "Missing or empty $file; check simulation.log and worker logs." >&2; exit 1; }
done

# No ROOT or Cling needed. Use Python standard library only.
# Use the system interpreter, not the potentially non-relocatable O2 Python.
# Isolate only the inspection subprocess; leave the simulation environment intact.
if [[ -z ${INSPECT_PYTHON:-} ]]; then
  if [[ -x /usr/bin/python3 ]]; then INSPECT_PYTHON=/usr/bin/python3; else INSPECT_PYTHON=$(command -v python3); fi
fi
[[ -x $INSPECT_PYTHON ]] || { echo "Missing inspection Python: $INSPECT_PYTHON" >&2; exit 1; }
echo "[INFO] Inspection Python: $INSPECT_PYTHON"
cat > inspect_RICH_hits.py <<'PYTHON'
# Read the primitive split TTree branches of the current O2 RCHHit/MCTrack
# files. This is intentionally a narrow reader, not a general ROOT reader.
import collections
import math
import os
import pathlib
import struct
import sys
import zlib

OPTICAL_PDG = 50000050
CKOV = 37  # TMCProcess::kPCerenkov


def read_split_branches(filename, wanted):
    blob = pathlib.Path(filename).read_bytes()
    if blob[:4] != b'root':
        raise ValueError(f'{filename}: not a ROOT file')
    pos = struct.unpack_from('>i', blob, 8)[0]
    result = {key: [] for key in wanted}
    while pos + 18 <= len(blob):
        n = struct.unpack_from('>i', blob, pos)[0]
        if n < 0:
            pos -= n
            continue
        if n == 0 or pos + n > len(blob):
            raise ValueError(f'{filename}: invalid TKey at {pos}')
        _, version, objlen, _, keylen, _ = struct.unpack_from('>ihiIhh', blob, pos)
        q = pos + (34 if version > 1000 else 26)
        strings = []
        for _ in range(3):
            size = blob[q]; q += 1
            if size == 255:
                size = struct.unpack_from('>I', blob, q)[0]; q += 4
            strings.append(blob[q:q+size].decode('utf-8', errors='replace')); q += size
        cls, name, tree = strings
        if cls == 'TBasket' and tree == 'o2sim' and name in wanted:
            basket_version, _, _, count, last, _ = struct.unpack_from('>hiiiiB', blob, q)
            if basket_version != 3:
                raise ValueError(f'{name}: unsupported TBasket version {basket_version}')
            raw = blob[pos+keylen:pos+n]
            if len(raw) != objlen:
                blocks = []; j = 0
                while j < len(raw):
                    if raw[j:j+2] != b'ZL':
                        raise ValueError(f'{name}: unsupported compression; use a general ROOT reader for this file')
                    clen = int.from_bytes(raw[j+3:j+6], 'little')
                    ulen = int.from_bytes(raw[j+6:j+9], 'little')
                    if clen <= 0 or j+9+clen > len(raw):
                        raise ValueError(f'{name}: invalid compression block')
                    block = zlib.decompress(raw[j+9:j+9+clen])
                    if len(block) != ulen:
                        raise ValueError(f'{name}: decompression size mismatch')
                    blocks.append(block); j += 9+clen
                raw = b''.join(blocks)
            end = last-keylen
            if len(raw) != objlen or not 0 <= end <= len(raw):
                raise ValueError(f'{name}: invalid basket size')
            tail = raw[end:]
            if len(tail) != 4*(count+2):
                raise ValueError(f'{name}: unsupported entry-offset layout')
            offsets = struct.unpack(f'>{count+2}i', tail)
            if offsets[0] != count+1 or offsets[-1] != 0:
                raise ValueError(f'{name}: unexpected entry offsets')
            starts = [v-keylen for v in offsets[1:-1]] + [end]
            if starts[0] != 0 or any(a>b for a,b in zip(starts,starts[1:])):
                raise ValueError(f'{name}: invalid entry offsets')
            for a,b in zip(starts,starts[1:]):
                if (b-a)%struct.calcsize('>'+wanted[name]):
                    raise ValueError(f'{name}: invalid primitive array length')
                result[name].append(list(v[0] for v in struct.iter_unpack('>'+wanted[name], raw[a:b])))
        pos += n
    if any(not v for v in result.values()):
        raise ValueError(f'{filename}: missing required split branches: {[k for k,v in result.items() if not v]}')
    return result


def inspect():
    hkeys = {'mTrackID':'i', 'mE':'f', 'mHitValue':'f', 'mDetectorID':'h', 'mTime':'f',
             **{'mPos.fCoordinates.f'+a:'f' for a in 'XYZ'}}
    tkeys = {'mPdgCode':'i','mProp':'i','mMotherTrackId':'i',
             **{'mStartVertexCoordinates'+a:'f' for a in 'XYZ'}}
    refnames = ('RCHAerogelTrackHit', 'RCHPhotoPlaneTrackHit') if os.environ.get('INSPECT_TRACK_REFERENCES','true') == 'true' else ()
    refkeys = {**hkeys, **{'mMomentum.fCoordinates.f'+a:'f' for a in 'XYZ'}}
    wanted = {'RCHHit.'+k:v for k,v in hkeys.items()}
    wanted.update({name+'.'+k:v for name in refnames for k,v in refkeys.items()})
    allhits = read_split_branches('o2sim_HitsRCH.root', wanted)
    refs = {name:{k:allhits[name+'.'+k] for k in refkeys} for name in refnames}
    h = {k:v for k,v in allhits.items() if k.startswith('RCHHit.')}
    if not refnames: print('WARNING: Auxiliary track reference inspection explicitly disabled.')
    t = read_split_branches('o2sim_Kine.root', {'MCTrack.'+k:v for k,v in tkeys.items()})
    h = {k.split('.',1)[1]:v for k,v in h.items()}
    t = {k.split('.',1)[1]:v for k,v in t.items()}
    counts = {len(v) for v in [*h.values(),*t.values(),*(v for ref in refs.values() for v in ref.values())]}
    if len(counts) != 1:
        raise ValueError('Inconsistent event counts across branches')
    nevents = counts.pop()
    totals = collections.Counter(); processes = collections.Counter(); wavelengths = []; energies = []; printed = 0
    reference_totals = {name:collections.Counter() for name in refnames}
    reference_min = {name:math.inf for name in refnames}
    reference_species = {name:collections.Counter() for name in refnames}
    ref_failures = 0
    # Prefer the actual simulation setting when inspecting an existing run.
    threshold = float(os.environ.get('TRACK_REF_MIN_MOMENTUM_GEV','0.010'))
    config_file = pathlib.Path('simulation_config.txt')
    if config_file.is_file():
        for item in config_file.read_text().strip().split(';'):
            if item.startswith('RICHBase.trackReferenceMinMomentum='):
                threshold = float(item.split('=',1)[1])
    for ev in range(nevents):
        hits = {k:v[ev] for k,v in h.items()}; tracks = {k:v[ev] for k,v in t.items()}
        if len({len(v) for v in hits.values()}) != 1 or len({len(v) for v in tracks.values()}) != 1:
            raise ValueError(f'Event {ev}: inconsistent vector lengths')
        pdg = tracks['mPdgCode']; proc = [(p >> 1)&63 for p in tracks['mProp']]
        opt = sum(p==OPTICAL_PDG for p in pdg)
        ckov = sum(p==OPTICAL_PDG and q==CKOV for p,q in zip(pdg,proc))
        nopt = nckov = invalid = 0; photon_ids = set()
        for i,tid in enumerate(hits['mTrackID']):
            if not 0 <= tid < len(pdg):
                invalid += 1; continue
            if pdg[tid] != OPTICAL_PDG: continue
            nopt += 1; nckov += proc[tid]==CKOV; photon_ids.add(tid); processes[proc[tid]] += 1
            e = hits['mE'][i]*1e9
            if math.isfinite(e) and e>0: energies.append(e); wavelengths.append(1239.841984/e)
            if printed < 10:
                printed += 1
                xyz = tuple(round(hits['mPos.fCoordinates.f'+a][i],5) for a in 'XYZ')
                vertex = tuple(round(tracks['mStartVertexCoordinates'+a][tid],5) for a in 'XYZ')
                print(f'Photon hit: event={ev} track={tid} mother={tracks["mMotherTrackId"][tid]} process={proc[tid]} sensorID={hits["mDetectorID"][i]} xyz_cm={xyz} production_xyz_cm={vertex} E_eV={e:.6g} lambda_nm={1239.841984/e if e>0 else float("nan"):.6g} time_raw={hits["mTime"][i]:.6g} eloss_GeV={hits["mHitValue"][i]:.6g}')
        row = dict(mc_tracks=len(pdg), stored_optical=opt, stored_Cherenkov=ckov, RCH_hits=len(hits['mTrackID']), optical_hits=nopt, Cherenkov_hits=nckov, unique_optical_hit_tracks=len(photon_ids), invalid_labels=invalid)
        totals.update(row)
        print(f'Event {ev}: '+', '.join(f'{k}={v}' for k,v in row.items()))
        label_sets = {}
        for name, branches in refs.items():
            r = {k:v[ev] for k,v in branches.items()}
            if len({len(v) for v in r.values()}) != 1:
                raise ValueError(f'Event {ev}: inconsistent {name} vector lengths')
            seen = set(); counts_ref = collections.Counter()
            for i,tid in enumerate(r['mTrackID']):
                counts_ref['hits'] += 1
                if tid in seen: counts_ref['duplicates'] += 1
                seen.add(tid)
                if not 0 <= tid < len(pdg): counts_ref['invalid_labels'] += 1; continue
                reference_species[name][pdg[tid]] += 1
                if pdg[tid] == OPTICAL_PDG: counts_ref['optical_hits'] += 1
                p = math.sqrt(sum(r['mMomentum.fCoordinates.f'+a][i]**2 for a in 'XYZ'))
                if not math.isfinite(p) or p < threshold - max(1e-9,threshold*1e-7): counts_ref['below_threshold'] += 1
                if math.isfinite(p): reference_min[name] = min(reference_min[name],p)
                if not all(math.isfinite(r['mPos.fCoordinates.f'+a][i]) for a in 'XYZ') or not math.isfinite(r['mTime'][i]): counts_ref['invalid_state'] += 1
                if r['mHitValue'][i] != 0: counts_ref['nonzero_energy_deposit'] += 1
            label_sets[name] = seen
            reference_totals[name].update(counts_ref)
            ref_failures += sum(counts_ref[k] for k in ('duplicates','invalid_labels','optical_hits','below_threshold','invalid_state','nonzero_energy_deposit'))
            print(f'  {name}: '+', '.join(f'{k}={counts_ref[k]}' for k in ('hits','duplicates','invalid_labels','optical_hits','below_threshold','invalid_state','nonzero_energy_deposit')))
        if len(label_sets)==2:
            print(f'  Reference tracks matched by MC label: {len(label_sets[refnames[0]] & label_sets[refnames[1]])}')
    print('\n=== Summary ==='); print('Events:',nevents)
    for key,value in totals.items(): print(f'{key}: {value}')
    print('Optical hit creation processes:', dict(processes))
    if energies: print(f'Photon energy range: {min(energies):.6g} -- {max(energies):.6g} eV\nWavelength range: {min(wavelengths):.6g} -- {max(wavelengths):.6g} nm')
    print('PASS: Cherenkov photon hits found in RICH.' if totals['Cherenkov_hits'] else 'WARNING: No truth-identified Cherenkov hits found.')
    if totals['invalid_labels']: print('WARNING: Invalid hit track IDs found.')
    if refnames:
        print('\n=== Auxiliary track reference summary ===')
        for name in refnames:
            print(name, dict(reference_totals[name]))
            if math.isfinite(reference_min[name]): print(f'  Minimum crossing momentum: {reference_min[name]:.8g} GeV/c (configured cut {threshold:g})')
            print('  PDG species:', dict(reference_species[name]))
            if not reference_totals[name]['hits']: print('  WARNING: No reference hits (disabled plane or insufficient acceptance/statistics).')
        print('Auxiliary reference basic-check failures:', ref_failures)
        print('Charge, detailed geometry and smeared time are checked by the digitization debug program.')
        if ref_failures: raise ValueError('Auxiliary reference basic checks failed')


try:
    inspect()
except (OSError, ValueError, struct.error, zlib.error, IndexError) as exc:
    print(f'Inspection failed: {exc}', file=sys.stderr)
    sys.exit(1)
PYTHON
(
  unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
  if [[ $(uname -s) == Darwin ]]; then
    unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
  fi
  "$INSPECT_PYTHON" -I inspect_RICH_hits.py
) 2>&1 | tee rich_hits_summary.log
printf '\nOutputs in %s\n' "$PWD"
ls -lh o2sim*.root
RICH_BASH_BODY
)
