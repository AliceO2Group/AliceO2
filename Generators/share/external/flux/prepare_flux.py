#!/usr/bin/env python3
"""Validate LHC FLUKA boundary particles and prepare event records for O2's extgen."""
import argparse
import collections
import csv
import itertools
import json
import math
from pathlib import Path
import shutil


# FLUKA manual, section 5.1 (https://www.fluka.eu/Fluka/www/html/content/manuals/online/5.1.html).
PDG = dict(enumerate([
    0, 2212, -2212, 11, -11, 12, -12, 22, 2112, -2112, -13, 13,
    130, 211, -211, 321, -321, 3122, -3122, 310, 3112, 3222, 3212,
    111, 311, -311, 0, 14, -14, 0, 0, -3222, -3212, -3112,
    3322, -3322, 3312, -3312, 3334, -3334, 0, -15, 15, 16, -16,
    411, -411, 421, -421, 431, -431, 4122, 4232, 4132, 4322,
    4312, 4332, -4122, -4232, -4132, -4322, -4312, -4332,
]))
PDG.update({-3: 1000010020, -4: 1000010030, -5: 1000020030, -6: 1000020040})
HEADER = ['PrimID', 'PID', 'PLA', 'X', 'Y', 'Z', 'TXX', 'TYY', 'TZZ', 'LTRACK']


def pdg_code(pid):
    if pid in PDG and PDG[pid]:
        return PDG[pid]
    # Custom heavy-ion encoding: Z + A*1000.
    a, z = divmod(pid, 1000)
    if 4 < a <= 300 and 0 < z <= min(a, 118):
        return 1000000000 + z * 10000 + a * 10
    raise ValueError(f'unsupported or ambiguous FLUKA PID {pid}')


def prepare(input_path, output, events=1, skip_events=0, skip_pids=(-7, 82201)):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    input_path = Path(input_path).resolve()
    counts, rejected_counts = collections.Counter(), collections.Counter()
    ions, seen, event_ids = set(), set(), []
    bounds = [2000., 2000., 3000.]
    n_input = n_accepted = 0
    provenance_header = ['event', 'PrimID', 'primary', 'source_line', 'PID', 'LTRACK',
                         'pdg', 'px_GeV', 'py_GeV', 'pz_GeV', 'x_cm', 'y_cm', 'z_cm']
    body_path = output / 'events.body'
    with input_path.open(newline='') as source, body_path.open('w') as body, \
            (output / 'primaries.csv').open('w', newline='') as provenance, \
            (output / 'rejected.csv').open('w', newline='') as rejected:
        reader = csv.reader(source)
        if next(reader, None) != HEADER:
            raise ValueError(f'expected CSV header {",".join(HEADER)}')
        pw, rw = csv.writer(provenance), csv.writer(rejected)
        pw.writerow(provenance_header)
        rw.writerow(['source_line', 'reason'] + HEADER)
        rows = enumerate(reader, start=2)
        for ordinal, (key, group) in enumerate(itertools.groupby(rows, key=lambda item: int(item[1][0]))):
            if key in seen:
                raise ValueError(f'PrimID {key} is not contiguous; sort the input by PrimID first')
            seen.add(key)
            if ordinal < skip_events:
                for _ in group:
                    pass
                continue
            if events and len(event_ids) >= events:
                break
            event = len(event_ids)
            particles = []
            for line, row in group:
                if len(row) != 10:
                    raise ValueError(f'line {line}: expected 10 columns, got {len(row)}')
                pid, generation = int(row[1]), int(row[9])
                values = list(map(float, row[2:9]))
                if not all(map(math.isfinite, values)) or values[0] < 0:
                    raise ValueError(f'line {line}: invalid momentum, position, or direction')
                momentum, x, y, z, dx, dy, dz = values
                norm = math.sqrt(dx*dx + dy*dy + dz*dz)
                if abs(norm - 1.) > 1.e-6:
                    raise ValueError(f'line {line}: direction cosine norm {norm} differs from 1')
                n_input += 1
                counts[pid] += 1
                if pid in skip_pids:
                    rw.writerow([line, 'explicitly excluded PID'] + row)
                    rejected_counts[pid] += 1
                    continue
                try:
                    pdg = pdg_code(pid)
                except ValueError as exc:
                    raise ValueError(f'line {line}: {exc}') from exc
                if pdg >= 1000000000:
                    ions.add(pdg)
                # Normalization only removes rounding in the supplied direction cosines.
                px, py, pz = (momentum * d / norm for d in (dx, dy, dz))
                primary = len(particles)
                record = [pdg, px, py, pz, x, y, z]
                particles.append(record)
                pw.writerow([event, key, primary, line, pid, generation] + record)
                for axis, coordinate in enumerate((x, y, z)):
                    bounds[axis] = max(bounds[axis], abs(coordinate) + 1.)
                n_accepted += 1
            event_ids.append(key)
            body.write(f'{key} {len(particles)}\n')
            for record in particles:
                body.write(' '.join(str(v) for v in record) + '\n')
    if not event_ids:
        raise ValueError('no events selected')
    with (output / 'events.dat').open('w') as destination, body_path.open() as body:
        destination.write('ALICE3_FLUX_V1\n')
        destination.write(f'{len(event_ids)} {len(ions)} ' + ' '.join(map(str, bounds)) + '\n')
        for ion in sorted(ions):
            destination.write(f'{ion}\n')
        shutil.copyfileobj(body, destination)
    body_path.unlink()
    report = dict(input=str(input_path), events=len(event_ids), prim_ids=event_ids,
                  input_particles=n_input, accepted_particles=n_accepted,
                  skipped_particles=n_input-n_accepted, pid_counts=dict(counts),
                  skipped_pid_counts=dict(rejected_counts), ion_pdgs=sorted(ions),
                  world_half_lengths_cm=bounds, skip_events=skip_events,
                  time_assumption='All boundary particles start at t=0; no times supplied.')
    (output / 'input_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--events', type=int, default=1, help='populated PrimID groups; 0 selects all')
    parser.add_argument('--skip-events', type=int, default=0, help='skip this many populated groups')
    parser.add_argument('--skip-pids', type=int, nargs='*', default=[-7, 82201],
                        help='explicit exclusions, recorded in rejected.csv; empty enables strict validation')
    args = parser.parse_args()
    if args.events < 0 or args.skip_events < 0:
        parser.error('event counts must be nonnegative')
    try:
        report = prepare(args.input, args.output, args.events, args.skip_events, args.skip_pids)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Flux preparation failed: {exc}\n')
    print(f"Prepared {report['events']} events, {report['accepted_particles']} particles; "
          f"excluded {report['skipped_particles']} (see rejected.csv).")


if __name__ == '__main__':
    main()
