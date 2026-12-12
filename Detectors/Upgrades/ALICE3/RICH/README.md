# ALICE 3 RICH

This package contains the geometry, simulation, digitization and standalone reconstruction tools for the ALICE 3 RICH detector, together with utilities for detector-response studies, reconstruction validation and machine-learning-based particle identification (PID).

The digitization, clusterization and reconstruction executables can be run sequentially on simulation output. The study scripts provide examples and validation workflows. In particular, the current reconstruction uses auxiliary Monte Carlo (MC) track references rather than extrapolated reconstructed tracks.

## Package structure

| Directory | Contents |
| --- | --- |
| [`base/`](base/) | Detector geometry and configurable parameters, SiPM segmentation, digitization geometry and resolution tables. |
| [`DataFormatsRICH/`](DataFormatsRICH/) | ROOT-persistable `Digit` and `Cluster` data formats. |
| [`simulation/`](simulation/) | Detector simulation, photon digitization, auxiliary track-reference digitization, SiPM and electronics response, continuous readout and dedicated validation tools. |
| [`reconstruction/`](reconstruction/) | Clusterization, aerogel and gas Cherenkov reconstruction, candidate selection, ROOT I/O and reconstruction diagnostics. |
| [`reconstruction/ml/`](reconstruction/ml/) | Feature extraction, classifier training, PID evaluation and ML diagnostics. |
| [`calibration/`](calibration/) | Input and example tables for detector response, timing, acquisition gates and angular resolution. |
| [`macros/`](macros/) | Setup, workflow launchers, parameter scans and plotting scripts. See the [detailed workflow instructions](macros/README.md). |

## Simulation and digitization

- `Detector`, `RICHRing`, `GeometryTGeo` and `RICHBaseParam`: detector geometry, configuration and sensitive elements used by the O2 simulation. The simulation includes Cherenkov photon production and transport and auxiliary charged-particle references at the aerogel median plane and photodetector plane.
- `Segmentation`, `DigitizationGeometry` and `Digitizer`: mapping of simulated photon hits to SiPM channels, active-area/dead-region selection, photon detection efficiency (PDE) and single-photon time resolution (SPTR).
- `ElectronicsResponse`, `Readout` and `ContinuousPulseSpool`: configurable dark count rate (DCR), SiPM waveform response, ALCOR response, continuous pulse processing and acquisition gates. The response modes are `off`, `sipm`, `alcor` and `sipm_plus_alcor`. Gate widths and offsets can be configured globally or by detector sector.
- `digitizeRICHTracks.cxx`: independent digitization of the auxiliary MC track references, including configurable timing smearing. These references are not realistic reconstructed tracks; they provide inputs for the present simulation-based reconstruction studies. Next step will be replacing this with full O2 tracking.

## Reconstruction and particle identification

- `Clusterer` / `clusterizeRICH.cxx`: conversion of digits to clusters.
- `CherenkovReconstruction`, `CandidateSelection` and `reconstructRICHAerogel.cxx`: aerogel photon association, Cherenkov angle reconstruction and timing/spatial selection, including Hough-transform-based selection.
- `GasReconstruction` and `reconstructRICHGas.cxx`: gas photon selection and Cherenkov reconstruction, including timing and spatial information.
- `debugRICHReconstruction.cxx`: ROOT-based reconstruction diagnostics.
- [`reconstruction/ml/rich_ml.py`](reconstruction/ml/rich_ml.py): feature extraction, XGBoost training and PID evaluation for aerogel, gas and combined aerogel+gas configurations.
- [`reconstruction/ml/run_ml_validation.py`](reconstruction/ml/run_ml_validation.py): paired ML validation of selected progressive-scan configurations using the same event-level training/test split. Existing reconstruction output is reused; no new detector simulation is performed.
- [`reconstruction/ml/debug_rich_ml.py`](reconstruction/ml/debug_rich_ml.py): plots from saved ML results, without retraining.

## O2 executables

| Executable | Purpose |
| --- | --- |
| `o2-sim` | Generate events and simulate particle transport through the detector. |
| `o2-rich-digitize` | Convert RICH photon hits into digits; configure detector response and readout. |
| `o2-rich-track-digitize` | Produce auxiliary aerogel and photodetector-plane track-reference files. |
| `o2-rich-clusterize` | Convert digits into clusters. |
| `o2-rich-reconstruct-aerogel` | Reconstruct the aerogel Cherenkov signal. |
| `o2-rich-reconstruct-gas` | Reconstruct the gas Cherenkov signal. |
| `o2-rich-reco-debug` | Produce reconstruction diagnostics. |


## Study workflow

The main workflow is:

```text
O2 simulation (hits, kinematics, geometry)
  |-- Photon digitization --> Digits --> Clusterization --> Clusters
  |                                                          |
  `-- Auxiliary MC track-reference digitization -------------+
                                                             |
                                        Aerogel / gas reconstruction
                                                             |
                                               Validation and ML PID
```

To prepare a study in a separate working directory, with a working O2 environment loaded:

```sh
sh /path/to/O2/Detectors/Upgrades/ALICE3/RICH/macros/SetupRICH.sh
./run_RICH_generation.sh 1000 1 full
./run_RICH_digitization.sh
./run_RICH_clusterization.sh
./run_RICH_reconstruction.sh
```

`SetupRICH.sh` copies the workflow scripts, calibration assets, ML utilities and the canonical ALICE 3 magnetic-field macro into the study directory and makes the copied shell scripts executable. For inputs, output layouts, field settings, scan cases and available options, see [`macros/README.md`](macros/README.md).

### Workflow scripts (`macros/`)

| Script | Purpose |
| --- | --- |
| `SetupRICH.sh` | Prepare a self-contained study directory with the required scripts and assets. |
| `run_RICH_generation.sh` | Run O2 simulation with the selected geometry and field configuration. |
| `run_RICH_digitization.sh` | Produce ideal, active-area, PDE and full baseline digit files, plus auxiliary track-reference files. |
| `run_RICH_clusterization.sh` | Clusterize the selected digit file. |
| `run_RICH_reconstruction.sh` | Run aerogel and gas reconstruction and, by default, produce debug plots. |
| `debug_RICH_digitization.sh` | Validate existing photon digitization and track-reference outputs. |
| `debug_RICH_reconstruction.sh` | Plot existing reconstruction output. |
| `scan_RICH_reconstruction.sh` | Compare reconstruction configurations using existing simulation data. |
| `debug_RICH_reconstruction_scan.sh` | Plot existing reconstruction-scan results. |
| `scan_RICH_progressive.sh` | Run progressive response, readout and reconstruction studies with predefined or selected cases. |
| `scan_RICH_progressive_core.sh` | Internal driver implementing the progressive scan cases. |
| `debug_RICH_progressive_scan.sh` | Plot existing progressive-scan output. |
| `run_RICH_ml_validation.sh` | Train and evaluate ML classifiers using completed progressive scan cases. |
| `debug_RICH_ml.sh` | Replot saved ML results without training. |
| `rich_paths.sh` | Shared path and asset-location helper. |

### Additional response utilities (`simulation/`)

| Utility | Purpose |
| --- | --- |
| `run_RICH_readout.sh` | Run the photon digitizer with configurable readout and response options. |
| `debug_RICH_readout.py` | Inspect and plot digitizer readout diagnostics. |
| `run_RICH_electronics_scan.sh` | Compile and run the standalone numerical electronics-response scanner (`scanRICHElectronics.cxx`). |
| `plot_RICH_electronics_scan.py` | Plot the output of the electronics scan. |
| `debug_RICH_digitization.sh` | Source-tree digitization diagnostic utility; the workflow entry point is the version in `macros/`. |

The CSV files in [`simulation/example_electronics_scan/`](simulation/example_electronics_scan/) are numerical smoke-test examples. See the [example README](simulation/example_electronics_scan/README.txt).

## Calibration and configuration

| File in `calibration/` | Purpose |
| --- | --- |
| `sptr_ns_example.txt` | Single-photon time resolution in ns. |
| `dcr_MHz_per_SiPM_example.txt` | Total dark count rate in MHz per SiPM. |
| `dcr_MHz_mm2_example.txt` | Legacy DCR density in MHz/mm²; use `--dcr-density-file`, not `--dcr-file`. |
| `gate_width_ns_example.txt`, `gate_offset_ns_example.txt` | Acquisition-gate width and offset in ns. |
| `electronics_ALCOR_example.txt` | Example electronics-response configuration. |
| `single_resolution_2x2.txt` | Single-photon angular-resolution input (rad). |

Refer to the native executable help for the table formats and available overrides. The photon digitizer also supports a wavelength-dependent PDE input (`--pde-file`). The example inputs are intended for configuring studies, not as a statement of final detector performance.

## Dependencies and validation

- The shell scripts require Bash (3.2 or newer by design) and are intended for Linux and macOS with the corresponding dependencies installed.
- ML dependencies are listed in [`reconstruction/ml/requirements.txt`](reconstruction/ml/requirements.txt). Readout plots require NumPy, Matplotlib, Uproot and Awkward. Select the Python interpreter with `PYTHON_BIN`. The ML and progressive-scan launchers do not install packages by default; `--install-deps` explicitly opts into the supported installation step. A separate Python environment is recommended for package installation.
- The standalone C++ tests cover photon response, readout, electronics and aerogel/gas reconstruction. The test runner also checks shell and Python syntax. It requires a C++17-capable compiler (`CXX`, default `g++`) and Python 3, but not a built O2/ROOT installation:

  ```sh
  sh /path/to/O2/Detectors/Upgrades/ALICE3/RICH/run_standalone_tests.sh
  ```

- The ML-specific tests are in [`reconstruction/ml/test_rich_ml.py`](reconstruction/ml/test_rich_ml.py). They require the corresponding Python dependencies.

For practical run instructions and progressive/ML validation examples, continue with the [workflow README](macros/README.md).
