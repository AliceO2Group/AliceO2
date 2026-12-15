# dpl-tune

Tunes the runtime configuration of a DPL workflow from a short probe run.
It runs the workflow on a few input files with `--resources-monitoring`, reads
the driver's `performanceMetrics.json`, and proposes the DPL options that
should raise the throughput within a memory budget.
Python 3 standard library only.

## What it tunes, and from which metrics

| option | changed when | metrics used |
|---|---|---|
| `--aod-memory-rate-limit` | the devices are mostly idle and few TFs are in flight | `total-timeframes-in-flight`, `table-bytes-*-created`, `total_wall_time_ms` |
| `--pipeline dev:N` | one device is the slowest by at least 1.3x and can be pipelined, or the devices within 1.3x of it can all be, and pipelining them together gains 1.3x | `total_wall_time_ms`, `cpuUsedAbsolute` |
| `--readers` | the AOD reader becomes the slowest device | `total_wall_time_ms`, `aod-file-read-info` |
| `--timeframes-rate-limit` | analysis: an explicit limit would cap the TFs in flight; reconstruction: the limit binds while the devices are idle (measured, or inferred when the TFs in flight are not in the metrics), or the probe exceeds the budget | `total-timeframes-in-flight`; reconstruction: `performed_computations` of the reader, `total-timeframes-consumed`, else the busy times along the topology's critical path |
| `--shm-segment-size` | only raised, to twice the in-flight data | sampled shared memory, `arrow-bytes-delta`, `total_bytes_out` |

The steady state is taken from the first to the last completed TF
(`total-timeframes-consumed`). The throughput is modelled as limited by the
slowest lane, by the CPU (CPU seconds per TF over the cores) or by the TFs in
flight (Little's law); each step is checked against the memory budget.
`tuning.md` gives each change with the numbers behind it.

By default the tuned configuration is then run on the probe inputs
(verification). If it fails (non-zero exit, fewer TFs, a hang, memory above the
budget) the riskiest change is backed off and the run repeated; if it is not
faster, the changes are withdrawn. `--no-verify` skips this.

## Usage

Dump the topology with the usual command line, adding
`--dump-workflow --dump-workflow-file` to the last executable of the pipe:

```bash
o2-analysis-a ... | o2-analysis-b ... -b --aod-file @inputs.txt \
  --dump-workflow --dump-workflow-file workflow.json
```

The JSON is run again by piping it into that last executable, so only that one
can be the driver (`o2-dpl-run` only if it was the last stage).

Probe, tune and verify, for a budget of 2 GB per core on 8 cores:

```bash
dpl-tune tune workflow.json --inputs inputs.txt --probe-files 1 \
  --mem-budget 2G --per-core --cores 8 -o out \
  [--env env.sh] [--stage configuration.json ...] [--set=--max-tf=8] [--lock FILE]
```

- `--env` is sourced before each run (e.g. the environment of a reproducer),
  `--stage` copies files into each run directory, `--clone-dir` clones a whole directory.
- `--set=OPT=VALUE` overrides an option wherever it already appears.
- `--lock FILE` runs each DPL run under an exclusive `flock()` on FILE, waiting
  while another process (e.g. `lockf` or `flock` on the same file) holds it.
- Every run uses `-b` and a fresh run directory (`out/probe`, `out/verify*`).

Tune from an existing `performanceMetrics.json` (e.g. from a Grid job), without running:

```bash
dpl-tune tune [workflow.json] --from-metrics performanceMetrics.json \
  [--mem-samples mem.tsv] --mem-budget 16G --cores 8 -o out \
  [--driver "exe --aod-memory-rate-limit ... --shm-segment-size ..."]
```

Run a topology, with or without a tuning, to compare them:

```bash
dpl-tune run workflow.json --inputs inputs.txt --files 4 -o run-base
dpl-tune run workflow.json --inputs inputs.txt --files 4 --tuning out/tuning.json -o run-tuned
```

`run` writes `summary.json` (exit code, wall time, TFs, TF/s, peak memory) in the run directory.

Install with `pip install ./Framework/Core/scripts/dpl-tune/` to get a
`dpl-tune` command, or run `python3 dpl_tune.py` directly.

`python3 -m unittest` in this directory runs the tests, on a synthetic
reconstruction (no O2 needed).

## Outputs

- `tuning.md`: the changes with the numbers behind them, the observations, the
  prediction, a per-device table.
- `tuning.json`: the same, machine readable (`knobs`, `changes`, `extra_args`, `analysis`).
- `workflow.tuned.json`: the topology with the options applied to every data processor.
- `run-tuned.sh`: the driver command running `workflow.tuned.json`.
- `probe/`, `verify*/`: the run directories (`run.log`, `performanceMetrics.json`, `mem.tsv`).

## Limitations

- **Memory on macOS**: `performanceMetrics.json` has no RSS/PSS on macOS, so
  the memory of every process is sampled once per second (`phys_footprint`,
  plus the resident size of the shared-memory segment). The sum is an upper
  bound: shared pages are counted once per process touching them. On Linux PSS
  is read from `/proc/<pid>/smaps_rollup`, which counts them once.
- **Reconstruction**: `--timeframes-rate-limit` and `--shm-segment-size` need
  the TFs in flight, which O2 writes to `performanceMetrics.json` only since
  "DPL: dump the rate limiting and drop metrics". With an older O2 the driver's
  `total-timeframes-in-flight` is negative (only the AOD reader counts the TFs
  read), so it is ignored, and whether the configured limit binds is inferred
  with Little's law: the busy times per TF along the critical path of the
  topology, a lower bound of the latency, against the limit times the observed
  s/TF. The memory per TF is then the shm segment size over the limit, an
  upper bound, unless the shm or `total_bytes_out` metrics give it; the
  segment is scaled with the limit. `tuning.md` says when the limit is inferred.
  A TF source (e.g. the CTF reader) waits in its callback for the TF rate
  limit, so its CPU time, not its wall time, is used as its busy time.
  `performed_computations` is published at most every 5 s, so the TFs in
  flight are sampled coarsely. `tuning.md` lists dropped computations and
  messages, missing resource offers and whether the TF limit binds.
- **Readers guard**: in the O2 versions tested, `--readers` > 1 combined with
  `--aod-memory-rate-limit` deadlocked (the readers wait for AOD memory offers
  that never come). When a verification with both fails, the extra readers are
  backed off first. `--no-readers-guard` disables this once O2 is fixed.
- The extrapolated shared memory is a lower bound; the verification run
  measures the real peak against the budget.
- The output content is not compared: check it separately.
