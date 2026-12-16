# ALICE 3 RICH simulation and validation macros

For the package architecture and an inventory of its components, see the main `Detectors/Upgrades/ALICE3/RICH/README.md` in the O2 source tree.

Load an upgrade-enabled O2 environment containing the updated RICH executables.

## Setup

From the directory where you want to run the study:

```sh
source /path/to/O2/Detectors/Upgrades/ALICE3/RICH/macros/SetupRICH.sh
```

Setup runs in a subshell and does not change your shell environment or working directory.
`--dry-run` previews copies;
`--force` backs up differing files with `.bak.<timestamp>` before replacing them.
Existing identical files are skipped. The setup script itself is not copied.

The copied workflow scripts can be executed directly with `./`.
They require Bash (3.2 or newer by design) and the corresponding O2, ROOT and Python dependencies.
Setup copies the calibration files, readout plotting helper and ML utilities into `RICH_assets/`, so the working directory can be used without access to the original source checkout.
To refresh existing copies after updating O2, rerun setup with `--force`.

## Standard workflow

```sh
./run_RICH_generation.sh 1000 1 full
./run_RICH_digitization.sh
./debug_RICH_digitization.sh
./run_RICH_clusterization.sh
./run_RICH_reconstruction.sh
```

All default inputs use `alice3_rich_test_generation`.
The digitization launcher creates four baseline digit files:

| Output | Digitization configuration |
| --- | --- |
| `digits_ideal.root` | No dead-region rejection, PDE or timing smearing; keep photon reentries. |
| `digits_active.root` | Add dead-region rejection. |
| `digits_PDE.root` | Add PDE. |
| `digits_full.root` | Add timing smearing and reject photon reentries (standard digitization). |

These four configurations use the standard event-based digitizer, without the advanced DCR/electronics response.
The launcher also creates `o2sim_RCHTracksAerogel.root` and `o2sim_RCHTracksPhotoPlane.root`, containing the auxiliary MC track references at the aerogel median plane and photodetector plane. Use `--skip-tracks` to omit this step or `--no-track-smearing` to retain the true reference times.
Clusterization uses `digits_full.root` by default; `debug_RICH_digitization.sh` compares the four digitization outputs and validates the track references.
Reconstruction reuses the cluster file by default and generates the full standalone debug plots.
Use `--no-debug` to skip them or `--clusterize` to explicitly create clusters from digits first.
`./debug_RICH_reconstruction.sh` can plot existing reconstruction files without rerunning reconstruction. All scripts accept an explicit simulation directory;
`export RICH_SIM_DIR=my_generation` also changes the default for the whole chain.
For generation only, `OUTDIR` is a higher-priority override (set RICH_SIM_DIR instead if you want every stage to follow the same directory).

Default layout (ROOT data/logs remain where existing readers expect them):

```text
working_directory/
  alice3_rich_test_generation/                             simulation, digits, clusters, reconstruction ROOT files
  alice3_rich_test_generation_debug_digitization/          digitization plots
  alice3_rich_test_generation_debug_reconstruction/        reconstruction plots
  alice3_rich_test_generation_progressive_physics/         progressive scan ROOT files and logs
  alice3_rich_test_generation_progressive_physics_plots/   progressive plots
  RICH_assets/                                             calibration and plotting support
  *.sh
  ALICE3Field.C
```

Explicit relative paths are resolved from the invocation directory, except reconstruction's input filenames (`--clusters`, `--digits`, calibration inputs) which retain their existing interpretation relative to the simulation directory.
Plots default to sibling directories of the input data directory, including when a custom simulation directory is used.
Debug-only scripts append a timestamp if the default plot directory already exists; combined reconstruction and scans protect existing outputs.
Use `--tag`, `--output` or `--debug-output` as appropriate.

## Magnetic field

Default `RICH_FIELD=2T` uses `ALICE3_SIM_FIELD=ON` and `ALICE3_MAGFIELD_MACRO=<absolute path to the saved ALICE3Field.C>`.
Setup copies `ALICE3/macros/ALICE3Field.C` from the actual source tree.
The generation script copies the selected macro to the simulation folder and records `simulation_field.txt`.
To deliberately generate at zero field, use `RICH_FIELD=off`; this unsets both ALICE3 field environment variables and explicitly passes `--field 0`.
`FIELD_MACRO=/path/to/another.C` overrides the field macro in 2T mode.

## Reconstruction scans and progressive validation

```sh
./scan_RICH_reconstruction.sh
./debug_RICH_reconstruction_scan.sh
./scan_RICH_progressive.sh --physics --dry-run
./scan_RICH_progressive.sh --physics
./scan_RICH_progressive.sh --physics --cases 12,13,16,18,20 --output my_scan
./debug_RICH_progressive_scan.sh my_scan --output my_scan_new_plots
```

### Reconstruction-only scan

`scan_RICH_reconstruction.sh` reuses the same clusters, simulation and auxiliary track references for every case; it does not repeat generation, digitization or clusterization. Its case IDs are independent of those of the progressive scan.

| Case | Reconstruction configuration |
| --- | --- |
| 01 | Truth association, true photon emission point, both track references required. |
| 02 | Truth association, aerogel median-plane reference, both track references required. |
| 03 | Geometric association, aerogel median-plane reference, both track references required. |
| 04 | As 02, but a single track reference is sufficient. |
| 05 | As 03, but a single track reference is sufficient. |
| 06 | As 03, with a 3-sigma angular hypothesis gate in aerogel (optional). |
| 07 | As 03, allowing all polar rings in gas reconstruction (optional). |

Cases 01–05 run by default; use `--cases all` to include 06 and 07, or specify individual IDs.

### Progressive scan stages

Without arguments, `scan_RICH_progressive.sh` executes the following enabled stages in order:

| Stage | Cases | Purpose |
| --- | --- | --- |
| Dry run (`smoke_plan`) | Master case list | Print the commands without creating outputs. |
| Baseline smoke test (`smoke_baseline`) | 00–05 | Validate the basic digitization and reconstruction configurations. |
| Readout smoke test (`smoke_readout`) | 06, 07, 09, 11, 12, 13 | Validate pulse readout, acquisition gates, DCR, electronics and trigger veto/reset. |
| Physics scan (`physics`) | Master case list | Run the selected detector-response and reconstruction studies with the physics preset. |

The smoke preset uses 0.1 MHz primary DCR per SiPM and 50 ns prehistory; it is a functional test, not an equilibrium response study. The physics preset uses 4 MHz per SiPM and 2000 ns prehistory by default (prehistory convergence should be checked separately).
Both presets reuse the existing simulation and track-reference files; no Geant4 generation is repeated.
The stage switches and physics settings are in the USER CONFIGURATION block of the master script. `--smoke` or `--physics` runs a single scan; `--dry-run` previews it without writing output.

The multi-stage workflow places ROOT outputs under `progressive_validation_runs_<timestamp>/` and plots under the sibling `progressive_validation_runs_<timestamp>_plots/`, with the same stage names.
Both roots are next to the generation directory (the dry run creates no directory).
A single explicit scan defaults to `<simulation>_progressive_<preset>` and `<scan>_plots`; override separately with `--output` and `--plot-output`. `--rich-dir` optionally selects an alternative RICH calibration/plot-helper source. Copied local assets are used otherwise.

### Progressive scan configurations

Use `./scan_RICH_progressive.sh --list` to display the available cases.

| Case | Configuration |
| --- | --- |
| 00 | Ideal digitization: no dead regions, PDE or timing smearing; keep reentries. |
| 01 | Add dead-region rejection. |
| 02 | Add PDE. |
| 03 | Add timing smearing; keep reentries. |
| 04 | Full standard digitization, rejecting reentries. |
| 05 | Use the sector-dependent single-photon angular resolution table; reuse case 04 digits/clusters. |
| 06 | Separate-pulse readout without DCR, electronics response or acquisition gate. |
| 07 | Add the acquisition gate, referenced to the nominal beta=1 arrival time. |
| 09 | Add DCR and the SiPM waveform response (`library_hybrid`), with event-based readout. |
| 11 | Add the ALCOR response to case 09. |
| 12 | Continuous readout with DCR and full SiPM + ALCOR response, without trigger veto/reset. |
| 13 | Continuous readout with DCR, full SiPM + ALCOR response and trigger veto/reset (realistic baseline; compare 12). |
| 14 | As 13, with sector-dependent acquisition and trigger gate tables (optional). |
| 15 | As 13, with a sector-dependent SPTR table (optional). |
| 16 | As 13, with an additional MC production-radius selection for gas photons. |
| 18 | As 13, with one pulse per SiPM channel for Hough reconstruction. |
| 19 | As 13, recording dynamic gas channel availability at track time (optional diagnostic). |
| 20 | Continuous readout with an acquisition gate, without DCR or electronics response (matched reference to 13). |

The default master case list is `00,01,02,03,04,05,06,07,09,11,12,13,16,18,20`.
Cases 14 and 15 require the corresponding calibration tables.
Case 19 automatically enables continuous pulse-stream storage, which may increase disk usage; it adds availability information rather than an additional photon rejection.
Cases 08 and 10 are excluded from this library-only scan.

Select the desired cases with `--cases` (individual IDs, `baseline` = 00–05, `readout` = 06,07,09,11,12, `reco` = 13,16,18, or `all`). With `all`, cases 14 and 15 are skipped if their required tables are not supplied.
Digitization and clusterization are shared between cases with the same digitization key (e.g. 13, 16, 18 and 19).
Progressive digitization/clusterization still runs over all simulation events.
`MAX_EVENTS` limits reconstruction and plotting as before.
Python plotting requires numpy, matplotlib, uproot and awkward in `PYTHON_BIN` (default python3).
No packages are installed by default.
If Awkward is missing, the script prints the proposed installation command and stops; install it manually or explicitly opt in with `--install-deps`.
The existing readout fallback installs `awkward>=1.10,<2` only if missing and explicitly authorized with `--install-deps`.
An installed but unimportable package must be repaired manually. Use `--no-readout` to skip readout plots.

The reconstruction scan writes plots to `<simulation>_debug_reconstruction_scan_<prefix>/`, with one subdirectory per case.
The debug-only scan uses the same layout, timestamped if necessary.

The same reconstruction launcher is used by standalone and both scan workflows.
All existing HTM environment overrides remain available, for example:

```sh
export HOUGH_TIME_NSIGMA=2
export HOUGH_COARSE_Z=50
./run_RICH_reconstruction.sh --tag htm2sigma
```

The shell workflows apply a combined photon/track timing cut of 2 sigma by default to aerogel Hough candidates and gas candidates. The gas timing selection is the same in every progressive case, including cases 12 and 13. The timing window scales with the corresponding resolution; this is separate from the electronics acquisition gate.

The progressive master, progressive core and standalone reconstruction launchers accept `--hough-time-nsigma N` and `--gas-time-nsigma N` to control the aerogel Hough and gas timing selections, respectively (default 2 sigma; 0 disables the corresponding sigma-scaled cut).

For example:

```sh
./scan_RICH_progressive.sh --physics --cases 13,20 --hough-time-nsigma 2 --gas-time-nsigma 3 --output my_scan
```

Alternatively, the default values can be modified in the USER CONFIGURATION block of the progressive master using `HOUGH_TIME_NSIGMA` and `GAS_TIME_NSIGMA`, or overridden through the corresponding environment variables.
For a fixed gas timing window in the standalone reconstruction launcher, use `--gas-time-window-ns N --gas-time-nsigma 0`.
The native C++ executables use a default timing selection of 3 sigma for both aerogel Hough and gas reconstruction.

See each script's `--help` for further options.

## ML validation (two configurations, event-level holdout)

After a physics progressive scan has completed cases 20 and 13:

```sh
./run_RICH_ml_validation.sh alice3_rich_test_generation_progressive_physics
```

The optional input can also be the master scan directory containing `physics/`.
The default comparison is between case 20 (continuous readout with acquisition gate, without DCR or electronics response) and case 13 (realistic continuous-readout baseline, including DCR, full SiPM + ALCOR response and trigger veto/reset).
Both configurations use the same gas timing selection (2 sigma by default).
For gas and combined ML modes, both cases must have enabled combined timing with identical N-sigma values; the launcher checks the saved timing provenance and the Python driver verifies the ROOT timing metadata during execution.
Use `--reference-case` or `--electronics-case` to select alternative compatible configurations.

The script reuses the saved reconstruction ROOT files; it never regenerates, digitizes or reconstructs.
It checks matching kinematics hashes, identical reconstruction event lists and consistent gas timing settings.
The first half of sorted event IDs trains the models, and the second half tests them (one extra test event for odd event counts).
Both configurations use exactly the same partition, and all tracks from an event remain on the same side.
Each case and mode has its own five trained classifiers.

This is an event-level holdout of one simulation, not two independent continuous-readout streams. Adjacent events can still have correlated detector backgrounds.

Default modes: `aerogel`, `gas`, `aerogelplusgas`. Select e.g. `--modes aerogelplusgas`.
Default ML features retain the existing legacy approach with combined track and photon timing sigma, 2-sigma angular and time features, four azimuthal regions, straight-line propagation and no HTM features.
Existing target-policy defaults are preserved (aerogel threshold for aerogel/combined, physical for gas).
Use `--help` to see overrides; `--dry-run` prints commands without writing output.
Training requires every species to have positive and negative examples; increase the simulated statistics if this check fails. No test events are used for tuning.

Outputs are `<physics_scan>_ml` (feature ROOT files, event lists, models, test predictions, metrics and logs) and `<physics_scan>_ml_plots` (plots).
Both are siblings of the physics scan directory (or of its master scan root). Override with `--output` / `--plot-output`.
Replot saved ML results without training:

```sh
./debug_RICH_ml.sh alice3_rich_test_generation_progressive_physics_ml
```

Diagnostics include per-species PID efficiency/purity/unassigned fraction versus momentum, row-normalized confusion matrices, score distributions, feature importance, event-multiplicity centrality proxy plots and paired comparison PDFs.
The Python interpreter is `PYTHON_BIN` or `python3`.
The ML requirements are in `RICH_assets/reconstruction/ml/requirements.txt` after setup.
Install missing packages in your chosen Python environment; setup does not install dependencies.
The ML launcher reports missing or incompatible requirements without changing the environment by default.
Use `--install-deps` to explicitly allow the proposed pip installation (which may also change transitive dependencies).
