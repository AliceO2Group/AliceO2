# ALICE 3 RICH simulation and validation macros

Load an upgrade-enabled O2 environment containing the updated RICH executables.
These scripts do not need a hardcoded O2 checkout, user home or storage path.

## Setup

From the directory where you want to run the study:

```sh
source /path/to/O2/Detectors/Upgrades/ALICE3/RICH/macros/SetupRICH.sh
```

Also supported: execute `SetupRICH.sh` by its path, or `sh /path/to/SetupRICH.sh`.
Bash and zsh can automatically locate a sourced script. In a POSIX shell without
source-file introspection use execution, or set `RICH_SETUP_PATH` to the full
setup pathname before dot-sourcing it. Setup runs in a subshell and does not
change your shell environment or working directory. `--dry-run` previews copies;
`--force` backs up differing files with `.bak.<timestamp>` before replacing them.
Existing identical files are skipped. The setup script itself is not copied.

The copied scripts use Bash (Bash 4+ for progressive scans). Setup copies the
calibration files and readout plotting helper into `RICH_assets/`, so the
working directory can be used without access to the original source checkout.
The canonical reconstruction launcher is `macros/run_RICH_reconstruction.sh`;
there is no separate duplicate launcher under `reconstruction/`.

## Standard workflow

```sh
./run_RICH_generation.sh 1000 1 full
./run_RICH_digitization.sh
./debug_RICH_digitization.sh
./run_RICH_clusterization.sh
./run_RICH_reconstruction.sh
```

All default inputs use `alice3_rich_test_generation`. The digitization launcher
creates the four baseline digit files and both auxiliary track-reference files;
clusterization uses `digits_full.root`. Reconstruction reuses the cluster file
by default and generates the full standalone debug plots. Use `--no-debug` to
skip them or `--clusterize` to explicitly create clusters from digits first.
`./debug_RICH_reconstruction.sh` can plot existing reconstruction files without
rerunning reconstruction. All scripts accept an explicit simulation directory;
`export RICH_SIM_DIR=my_generation` also changes the default for the whole chain.
For generation only, `OUTDIR` is a higher-priority override (set RICH_SIM_DIR
instead if you want every stage to follow the same directory).

Default layout (ROOT data/logs remain where existing readers expect them):

```text
working_directory/
  alice3_rich_test_generation/                     simulation, digits, clusters, reconstruction ROOT files
  alice3_rich_test_generation_debug_digitization/   digitization plots
  alice3_rich_test_generation_debug_reconstruction/ reconstruction plots
  alice3_rich_test_generation_progressive_physics/  progressive scan ROOT files and logs
  alice3_rich_test_generation_progressive_physics_plots/   progressive plots
  RICH_assets/                                    calibration and plotting support
  *.sh
  ALICE3Field.C
```

Explicit relative paths are resolved from the invocation directory, except
reconstruction's input filenames (`--clusters`, `--digits`, calibration inputs)
which retain their existing interpretation relative to the simulation directory.
Plots default to sibling directories of the input data directory, including
when a custom simulation directory is used. Debug-only scripts append a timestamp
if the default plot directory already exists; combined reconstruction and scans
protect existing outputs. Use `--tag`, `--output` or `--debug-output` as appropriate.

## Magnetic field

Default `RICH_FIELD=2T` uses `ALICE3_SIM_FIELD=ON` and
`ALICE3_MAGFIELD_MACRO=<absolute path to the saved ALICE3Field.C>`. Setup copies
`ALICE3/macros/ALICE3Field.C` from the actual source tree. No duplicate ROOT
macro is kept under RICH, since O2 requires ROOT macro test registration. The macro defines +2 T
in the central region and the return field in the magnet. The generation script
copies the selected macro to the simulation folder and records `simulation_field.txt`.
To deliberately generate at zero field, use `RICH_FIELD=off`; this unsets both
ALICE3 field environment variables and explicitly passes `--field 0`.
`FIELD_MACRO=/path/to/another.C` overrides the field macro in 2T mode.

## Reconstruction scans and progressive validation

```sh
./scan_RICH_reconstruction.sh
./debug_RICH_reconstruction_scan.sh
./scan_RICH_progressive.sh --physics --dry-run
./scan_RICH_progressive.sh --physics
./scan_RICH_progressive.sh --physics --cases 12,13,16,17,18,20 --output my_scan
./debug_RICH_progressive_scan.sh my_scan --output my_scan_new_plots
```

Without arguments, the progressive master retains its enabled smoke/physics
stages, placing ROOT outputs under `progressive_validation_runs_<timestamp>/`
and plots under the sibling `progressive_validation_runs_<timestamp>_plots/`,
with the same stage names. Both roots are next to the generation directory. A single explicit scan defaults to
`<simulation>_progressive_<preset>` and `<scan>_plots`; override separately with
`--output` and `--plot-output`. `--rich-dir` optionally selects an alternative
RICH calibration/plot-helper source. Copied local assets are used otherwise.
Progressive digitization/clusterization still runs over all simulation events;
`MAX_EVENTS` limits reconstruction and plotting as before. Python plotting
requires numpy, matplotlib, uproot and awkward in `PYTHON_BIN` (default python3).

The reconstruction scan writes plots to `<simulation>_debug_reconstruction_scan_<prefix>/`, with one subdirectory per case. The debug-only scan uses the same layout, timestamped if necessary.

The same reconstruction launcher is used by standalone and both scan workflows.
All existing HTM environment overrides remain available, for example:

```sh
export HOUGH_TIME_NSIGMA=2
export HOUGH_COARSE_Z=50
./run_RICH_reconstruction.sh --tag htm2sigma
```

See each script's `--help`. The detector geometry, response libraries,
digitization, clusterization and C++/Python reconstruction algorithms are
unchanged from the HTM timing/spatial selection version.

## ML validation (two configurations, event-level holdout)

After a physics progressive scan has completed cases 20 and 12:

```sh
./run_RICH_ml_validation.sh alice3_rich_test_generation_progressive_physics
```

The optional input can also be the master scan directory containing `physics/`.
The default reference is case 20 (continuous, gate enabled, no DCR/electronics),
compared with case 12 (continuous, same gate, full SiPM + ALCOR response).
Use `--reference-case 05` or `--electronics-case 13` to change the comparison.
The script reuses the saved reconstruction ROOT files; it never regenerates,
digitizes or reconstructs. It checks matching kinematics hashes and identical
reconstruction event lists. The first half of sorted event IDs trains the models,
and the second half tests them (one extra test event for odd event counts).
Both configurations use exactly the same partition, and all tracks from an event
remain on the same side. Each case and mode has its own five trained classifiers.
This is an event-level holdout of one simulation, not two independent continuous
readout streams. Adjacent events can still have correlated detector backgrounds.

Default modes: aerogel, gas, aerogelplusgas. Select e.g. `--modes aerogelplusgas`.
Default ML features retain the existing legacy approach with combined track and
photon timing sigma, 2-sigma angular and time features, four azimuthal regions,
straight-line propagation and no HTM features. Existing target-policy defaults
are preserved (aerogel threshold for aerogel/combined, physical for gas).
Use `--help` to see overrides; `--dry-run` prints commands without writing output.
Training requires every species to have positive and negative examples; increase
the simulated statistics if this check fails. No test events are used for tuning.

Outputs are `<physics_scan>_ml` (feature ROOT files, event lists, models, test
predictions, metrics and logs) and `<physics_scan>_ml_plots` (plots). Both are
siblings of the physics scan directory (or of its master scan root). Override with `--output` / `--plot-output`.
Replot saved ML results without training:

```sh
./debug_RICH_ml.sh alice3_rich_test_generation_progressive_physics_ml
```

Diagnostics include per-species PID efficiency/purity/unassigned fraction versus
momentum, row-normalized confusion matrices, score distributions, feature
importance, event-multiplicity centrality proxy plots and paired comparison PDFs.
The Python interpreter is `PYTHON_BIN` or `python3`. The ML requirements are in
`RICH_assets/reconstruction/ml/requirements.txt` after setup. Install missing
packages in your chosen Python environment; setup does not install dependencies.
