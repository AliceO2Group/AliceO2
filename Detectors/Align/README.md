# ALICE barrel alignment

The DPL workflow `o2-barrel-alignment-workflow` is meant for the alignment of the ALICE barrel detectors (ITS/ITS3, TRD and TOF; TPC currently can be used as a fixed reference detectors, only Vdrift cab be calibrated locally)
by refitting reconstructed tracks with General Broken Lines (GBL) and producing the input of Millepede-II.
It is also used to convert the solution of the external `pede` solver back to CCDB alignment objects. The package also provides
`o2-barrel-mille-replay`, a stand-alone tool validating a solution on the recorded Mille data without re-reading the
reconstruction output ([doc/MilleReplay.md](doc/MilleReplay.md)).

Contents: [Workflow](#workflow) · [Options](#workflow-options) · [Detectors and track sources](#selecting-detectors-and-their-combinations) ·
[What defines an alignment](#what-defines-an-alignment) · [Validation and diagnostics](#validation-and-diagnostics) ·
[Scripts](#helper-scripts) · [2025 alignment](#the-2025-alignment)

## Workflow

The alignment is done in three stages. The workflow executable is used in stages 1 and 3 (selected by `--output`); the solution (stage 2) is done by the external `pede` solver of Millepede-II.

| stage | command (essentials) | result |
|---|---|---|
| 1. recording | `--output MilleData,MilleSteer` on reconstructed data | `mp2data.bin` (GBL trajectories with global derivatives) and the steering files `mp2param.txt` (parameters), `mp2con.txt` (constraints), `mp2tree.txt` (volume hierarchy) |
| 2. solving | `pede` (Millepede-II) with a steering file listing these files | `millepede.res` |
| 3. conversion | `--output MilleRes` (reads no data) | `result.json`, `<DET>_alignment.root` objects, from which CCDB objects are made by `scripts/makeCDB.sh` |

Notes on the stages:

- The data and the steering files are independent: `mp2data.bin` is normally recorded once with a wide-open DOF
  configuration, and only the steering files are regenerated (`--output MilleSteer`, no data read) for each restricted
  configuration to be tried in `pede`. Stat-weighted mean constraints need then `AlignParams.statInFile`
  ([doc/DOFConfig_rules.md](doc/DOFConfig_rules.md#weighting-the-mean-by-statistics)).
- The hierarchy (alignable volumes, which DOFs are free, constraints between parent and children) is built identically in
  stages 1 and 3 from the geometry, the initial CCDB alignment and `AlignParams.dofConfigJson`. The geometry/alignment
  loaded in stage 3 must be the one with which the data were recorded.
- The mean interaction vertex is a calibration DOF and must be left free in every fit of the collision data,
  otherwise it biases the records with a primary-vertex constraint ([doc/DOFConfig_rules.md](doc/DOFConfig_rules.md#mean-vertex)).
- Run the workflow with `< /dev/null` and a private `--session`, otherwise it may hang at the start in the background.
  If its output is piped to other commands, add `--run` before the first non-workflow element:
  `o2-barrel-alignment-workflow ... --run | tee my.log`.

Parameters of the alignment itself are set via `--configKeyValues "AlignParams.<name>=<value>;..."`; the full list with
the default values and comments is in [include/O2Align/Params.h](include/O2Align/Params.h). Main groups: track selection
(`minPt`, `tgLCut`, `minITSClsTrack`, ...), primary-vertex constraint (`useMultiTrackPVConstraint`,
`usePVConstraintMinTracks`, `MVTimeSlotsJson`), GBL fit (`corrType`, `maxChi2Ndf`, `meanPtB0`, extra cluster errors),
per-detector selections (`TRD*`, `minTPC*`, `minTOFClusters`, cosmics `cosm*`), and the JSON inputs `dofConfigJson`,
`misAlgJson`, `VDTimeSlotsJson`.

### Workflow options

| Option | Default | Meaning |
|---|---|---|
| `--disable-mc` | off | MC labels are read and propagated unless this is given |
| `--track-sources` | all | comma-separated list of track sources, e.g. `ITS,ITS-TPC,ITS-TPC-TRD`; `cosmic-ext` switches to the `TrackCosmicsExtended` input (see [doc/Cosmics.md](doc/Cosmics.md)). Only `ITS, TPC, ITS-TPC, ITS-TPC-TRD, ITS-TPC-TOF, ITS-TPC-TRD-TOF, MFT` are accepted |
| `--detectors` | `ITS` | detectors participating in the alignment and the accepted combinations of them, see below |
| `--with-its3` | off | ITS3 alignment mode |
| `--output` | empty | comma-separated list of `VerboseGBL, MilleData, MilleSteer, MilleRes, MisRes, WeakModesDiag, WeakModesDiagIni, Regularize`. `MilleData` and `VerboseGBL` imply reading the data; `MilleRes`, `WeakModesDiag`, `WeakModesDiagIni` and `Regularize` read no data (a dummy source is inserted). `Regularize` cannot be combined with `VerboseGBL`/`MilleData` |
| `--disable-root-input` | off | do not add the root-files input reader |
| `--configKeyValues` | empty | semicolon-separated `key=value` list of `ConfigurableParam` settings (`AlignParams.*`, `pvertexer.*`, ...); applied after the built-in primary-vertex defaults, so it overrides them |

The alignment device itself adds `--nthreads` (number of OpenMP threads of the track refit and cosmic-leg
junction Jacobians, default 1).

Options added by shared O2 helpers, not described here (use `--help full`): the HBF utils options
(`--hbfutils-config`, ...), the TPC correction-map options (needed when `TPC` is among the
detectors) and the ITS configuration option.

Meaning of the `--output` items not mentioned above:

| item | what it does | doc |
|---|---|---|
| `VerboseGBL` | verbose printout of the GBL fits (reads data) | [doc/DebugInfo.md](doc/DebugInfo.md) |
| `AlignParams.debugTracksFraction>0` | writes a fraction of the tracks with GBL points, residuals and kinks to `debug_alg*.root` (`gbltrack` tree) | [doc/DebugInfo.md](doc/DebugInfo.md) |
| `WeakModesDiag` (with `MilleRes`) | amplitudes of the global deformation modes in the result → `weakModes.json/.root`, plotted by `scripts/drawWeakModes.C` | [doc/WeakModes.md](doc/WeakModes.md) |
| `WeakModesDiagIni` | the same for the initial (CCDB) alignment relative to the ideal geometry, no `millepede.res` needed | [doc/WeakModes.md](doc/WeakModes.md) |
| `Regularize` | rewrites the alignment so that every TGeo parent carries the common rigid motion of its children, sensors unchanged | [doc/Regularization.md](doc/Regularization.md) |
| `MisRes` (with `misAlgJson`) | writes the `mis` tree of the points with an injected shift into the debug file | [doc/MisalignmentTest.md](doc/MisalignmentTest.md) |

### Selecting detectors and their combinations

`--detectors` takes a comma-separated list whose items are either a single detector or several
detectors joined by hyphens. Allowed detectors are `ITS`, `TPC`, `TRD`, `TOF`, `MFT` (standalone only). The list is
interpreted in two ways:

1. **Participating detectors**: the union of all items. Only these have their clusters/tracklets
   loaded, their volumes in the hierarchy and their measurements added to the tracks.
2. **Accepted combinations**: every item gives one combination. After the refit, a track is kept
   only if the set of detectors that actually provided its points is *exactly* one of the listed
   combinations; other tracks are discarded (the track as a whole, not just the detector's data).
   This makes it possible to reject a track on the basis of one detector while still keeping
   tracks built with the others.

Example: `--detectors ITS,ITS-TRD,TOF-ITS` uses ITS, TRD and TOF as alignable detectors, and builds GBL
tracks made of contributions from the ITS alone, ITS+TRD, or by ITS+TOF. An ITS-TPC-TRD-TOF track will be fitted as ITS-TRD as this is the first combination matching the request while the ITS+TRD+TOF is not in the list. The TPC in any combinations will be simply ignored.
The tracks mentioned in the `--detectors` option must be of course a subset of the `--track-sources` tracks: every combination must be a subset of the detectors of at least one `--track-sources` entry, otherwise the workflow warns, and is fatal if it processes data.

Plain lists (`--detectors ITS,TPC`) thus accept only tracks having exactly the ITS, or exactly the
TPC, points; to also accept the tracks with both, add `ITS-TPC`.

Detector specifics:

- **TRD**: points follow the tracklet definition of the O2 Kalman update (z = pad-row centre, pad tilt, angular pull), see
  [doc/TRD.md](doc/TRD.md). Since 2026-11-14 `AlignParams.TRDNonRCCorrDzDtgl` defaults to the O2 value (1.4, was 0) and
  `AlignParams.TRDUseAngularPull` to 3; `mp2data.bin` recorded before that has to be regenerated for TRD.
- **Cosmics** (`--track-sources cosmic-ext`): no vertex, the two legs of the cosmic are joined in one GBL trajectory,
  [doc/Cosmics.md](doc/Cosmics.md).
- **TPC**: only the drift calibration is aligned (see below).
- **MFT**: standalone forward tracks constrained by the vertex refitted with ITS, see [doc/MFT.md](doc/MFT.md). With `MFT` the
  ITS clusters are always loaded; `--track-sources` must contain `MFT` and the sources with ITS of the vertex contributors (e.g.
  `ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF,ITS,MFT`), `ITS` itself being required only with the PV constraint
  (`AlignParams.usePVConstraintMinTracks > 0`, the default). If ITS is in no `--detectors` combination its DOFs are all fixed,
  if there is no barrel combination the mean vertex is not aligned. The MFT alignment with the 2026 data (LHC26ab, B0 and
  B+ runs: samples, data preparation, constraints, B0 / B+ tension, final configuration) is described in
  [doc/MFT2026.md](doc/MFT2026.md).

## What defines an alignment

### Volume hierarchy and DOFs

All detectors are branches of one tree of alignable volumes; the root has no DOFs, so detectors are never constrained
against each other. Each volume can carry rigid-body DOFs (TX, TY, TZ, RX, RY, RZ in its local frame) and/or calibration
DOF sets (mean vertex, TPC drift, ITS3 deformation modes). A child's motion is expressed relative to its parent, hence a
displacement of a sensor can be shared between its levels (chip, module, stave, half-barrel, ...); the fit fixes the split by
constraints.

`AlignParams.dofConfigJson` is the only place where DOFs are freed or fixed. It is a list of rules matching volume names
(`defaults` first, then `rules` applied in order), each with a clause per kind of DOF or constraint. Everything is
documented in [doc/DOFConfig_rules.md](doc/DOFConfig_rules.md):

| topic | section of DOFConfig_rules.md |
|---|---|
| free/fixed rigid-body DOFs, priors | [Rigid-Body DOFs](doc/DOFConfig_rules.md#rigid-body-dofs), [Measurements of DOFs](doc/DOFConfig_rules.md#measurements-of-rigid-body-and-calibration-dofs) |
| mean interaction vertex, time slots | [Mean Vertex](doc/DOFConfig_rules.md#mean-vertex) |
| hierarchical parent/children constraints | [Automatic vs. optional constraints](doc/DOFConfig_rules.md#automatic-vs-optional-constraints-at-a-parentchildren-boundary), [`pinChildrenMean`](doc/DOFConfig_rules.md#pinning-the-common-mode-of-children), [stat weighting](doc/DOFConfig_rules.md#weighting-the-mean-by-statistics) |
| non-rigid null directions of the track χ² | [`globalModes`, `groupModes`](doc/DOFConfig_rules.md#constraining-global-deformation-modes), [`rayModes`](doc/DOFConfig_rules.md#constraining-ray-modes) |
| aligning a subtree as one body | [Subtree as one rigid body](doc/DOFConfig_rules.md#aligning-a-subtree-as-one-rigid-body) |
| volume names of ITS, TRD, TOF | [Alignable match strings](doc/DOFConfig_rules.md#its-alignable-match-strings) (full list in [doc/alignables.txt](doc/alignables.txt); local frames: see above) |
| alignment relative to the TPC | [Relative alignment wrt the TPC](doc/DOFConfig_rules.md#relative-alignment-wrt-the-tpc) |

The local frames in which the DOFs of each level are defined are drawn, parent → child and in the lab orientation, in
[doc/local_frames_ITS.pdf](doc/local_frames_ITS.pdf), [doc/local_frames_TRD.pdf](doc/local_frames_TRD.pdf) and
[doc/local_frames_TOF.pdf](doc/local_frames_TOF.pdf): the DOF axes (TX, TY, TZ) are solid, the TGeo axes of the same
volume dashed. They differ in orientation only for the TRD chambers (DOF frame: X radial, Y rφ, Z along the beam) and in
position for the ITS chips (DOF frame = embedded sensor layer). The plots are produced by
[scripts/drawLocalFrames.C](scripts/drawLocalFrames.C), which needs `libO2Align` loaded (the `Sensor*` classes define the frames):

```bash
root -l -e 'gSystem->Load("libO2Align")' -e '.L drawLocalFrames.C+' \
     -e 'drawLocalFrames("o2sim_geometry-aligned.root", {"TRD/sm02/st4/pl1","TRD/sm00/st1/pl1"})'
```

The arguments are the geometry file, the list of volumes whose whole chain from the top is drawn, and optionally the camera
azimuth and elevation in degrees; the volume lists of the three PDFs are in the header of the macro.

Example configurations used in production are in `doc/*.json` (e.g. [ITS_RB_v21.json](doc/ITS_RB_v21.json) for the full ITS,
[ITSEnvTRDTOFch4_RB.json](doc/ITSEnvTRDTOFch4_RB.json) for TRD/TOF on a fixed ITS,
[ITS_RB_HBonly_v3c.json](doc/ITS_RB_HBonly_v3c.json) for half-barrels only).

### Weak modes

Coherent deformations (radial scaling, twist, sagitta, ...) are absorbed by the track parameters and are not determined
by the data, so pede takes arbitrary values for them. They are fixed by explicit equations (`globalModes`, `groupModes`,
`rayModes`) and quantified after the fit by `WeakModesDiag`. See [doc/WeakModes.md](doc/WeakModes.md) for the list of modes
and the interpretation of the diagnostic plots, and [doc/studying_sagitta.md](doc/studying_sagitta.md) for a
data-driven estimate of the curvature bias from the q/pT spectrum (`scripts/getSagitta.C`).

### Calibration

Besides the rigid-body DOFs, a volume can carry calibration DOF sets (`"calib"` clause of the DOF configuration). They
differ from the rigid-body DOFs in being time dependent: the run is divided into consecutive time slots, and every
calibration DOF gets **one Millepede label per slot** (the slot ID is encoded in the volume ID of the label), i.e. each
slot is fitted independently. Rigid-body DOFs are never time-sliced.

The slots have to be defined before the data are recorded, as a JSON list of intervals `{"run", "ID", "tsS", "tsE"}`
(start and end in ms), passed per calibration type:

| calibration | slots file | without the file |
|---|---|---|
| mean vertex | `AlignParams.MVTimeSlotsJson` | one slot for the whole run |
| TPC drift | `AlignParams.VDTimeSlotsJson` | one slot for the whole run |

[scripts/CreateTimeSlots.C](scripts/CreateTimeSlots.C) produces such a file from the `TFIDInfo` records (`tfidTree` of a root
file, or a text file with one root file per line) as intervals of a fixed duration, never crossing a run boundary:

```bash
root -l -b -q 'CreateTimeSlots.C+("o2_tfidinfo.root","MVSlots.json",900)'   # arguments: input, output, interval in s, optional max ID
```

The slots must be the same in the recording and in the conversion stage, and the number of slots times the number of
free calibration DOFs is the number of added pede parameters, so the slot duration is a trade-off between the time
resolution and the statistics per slot. Stage 3 writes one record per slot to `result.json` (under `calib` for the mean vertex, under `tpcDrift` for the TPC drift).

The calibrations implemented:

- **Mean vertex** (`PVT/meanVertex`, type `meanvertex`): position X, Y, Z and the slopes dX/dZ, dY/dZ of the beam line. The
  fitted values are corrections to the `MeanVertexObject` of the CCDB valid at the start of the slot. It has to be free in
  every fit of the collision data, since the primary-vertex constraint of the records otherwise pulls the tracks to a
  wrong vertex. Options, priors and output: [DOFConfig_rules.md#mean-vertex](doc/DOFConfig_rules.md#mean-vertex).
- **TPC drift** (`TPC_envelope`, type `tpcvdrift`): `VDRIFT`, a relative correction to the drift velocity, and `DRIFTOFF`, an
  offset of the drift length in cm (equivalent to a t0 shift). With `s = +1 (-1)` on the A (C) side and `l` the drift length
  the cluster is displaced along Z by `dz = -s * l * VDRIFT - s * DRIFTOFF`, so the two are separated by the lever arm in
  `l`. `DRIFTOFF` is degenerate with a common Z shift of the TPC sectors (and with a `TZ` DOF of the envelope, should it be
  made alignable). The fitted correction is relative to the drift calibration already in the correction maps; therefore the
  workflow requests the per-TF `TPC/TPCCORRMAP` (from `o2-tpc-scaler`) and the drift CCDB objects whenever TPC clusters are
  used. Configuration: [DOFConfig_rules.md#tpc-drift](doc/DOFConfig_rules.md#tpc-drift), e.g. `"free": ["VDRIFT"]` fits the
  drift velocity alone.

### ITS3 deformation modes

ITS3 half-cylinders can be given inextensional deformation modes (`"calib": {"type": "inextensional", ...}`) or Legendre
modes. Configuration and the format of the injected values for the closure test:

```json
{
  "defaults": { "rigidBody": "fixed" },
  "rules": [
    {
      "match": "ITS3Layer1/ITS3CarbonForm0",
      "calib": {
        "type": "inextensional",
        "order": 2,
        "free": ["a_2", "b_2", "c_2", "d_2", "alpha", "beta"]
      }
    }
  ]
}
```

```json
[
  {
    "id": 2,
    "inextensional": {
      "modes": { "2": [0.0008, -0.0005, 0.0006, -0.0007] },
      "alpha": 0.0004,
      "beta": -0.0003
    }
  }
]
```

### Regularization

A hierarchical fit may put a common shift of the children into the children and leave the parent with the compensation.
`--output Regularize` moves it to the parents, robustly, without moving any sensor; see
[doc/Regularization.md](doc/Regularization.md) for the formalism, parameters (`regularizeParents`, `regularizeMinChildren`) and logs.

## Validation and diagnostics

| tool | purpose | doc |
|---|---|---|
| closure test (`AlignParams.misAlgJson`) | inject a known misalignment into the data and check that the fit returns it; the result is given relative to the injected one | [doc/MisalignmentTest.md](doc/MisalignmentTest.md) |
| `o2-barrel-mille-replay` | applies a `millepede.res` to the recorded Mille data, emulates pede's local fit and rejections, reports χ² and the pressure on every parameter, per input file | [doc/MilleReplay.md](doc/MilleReplay.md) |
| pede output | reading `millepede.log`/`.his` | [doc/pede_hints.md](doc/pede_hints.md) |
| debug trees | per-track residuals before/after the GBL fit, kinks | [doc/DebugInfo.md](doc/DebugInfo.md) |
| `scripts/runCheckResid.sh` | ITS leave-one-out residual study (`o2-check-resid-workflow`) | `checkResid` skill, [doc/DebugInfo.md](doc/DebugInfo.md) |
| weak-mode diagnostic | amplitude of the unconstrained deformations | [doc/WeakModes.md](doc/WeakModes.md) |
| `macro/milleSplit*` | rigid-body consistency of the IB chips (y vs z rows of the same chip) from the Mille data | [doc/milleSplit.md](doc/milleSplit.md) |

Closure test example (ITS3 layer 0, half-barrel 0):

```bash
o2-barrel-alignment-workflow --with-its3 --track-sources ITS --output MilleData,MilleSteer --configKeyValues "AlignParams.minPt=0.1;AlignParams.dofConfigJson=doc/misalign_dof_ITS3_L0HB0.json;AlignParams.misAlgJson=doc/misalign_ITS3_L0HB0.json" -b --run
```

The example files for ITS3 layer 0 and for ITS layer 3 (`doc/misalign_*.json`) are described in the document above.

## Helper scripts

The scripts in [scripts/](scripts) are driven by environment variables (`ALG*`, defined and checked in
`setenv_align.sh`); they are installed to `$O2_ROOT/share/Detectors/Align/scripts`.

| script | does |
|---|---|
| `o2data2mille.sh` | for each data set in `ALGDataList`, runs the workflow script `ALGWFScript` (stage 1) and merges the `mp2data_*.bin` |
| `solPede.sh`, `batSolPede.sh` | stage 2 and 3: pede over existing Mille data (`ALGMPSteer`), conversion of the solution, CCDB objects; the start geometry is `ALGStartGeom` |
| `makeCDB.sh` | `<DET>_alignment.root` → CCDB directory structure |
| `label_mille_results.py` | attaches volume names to the parameters of `millepede.res` |
| `runCheckResid.sh` | checkResid study with the alignment under test |
| `CreateTimeSlots.C` | time-slot JSON for `MVTimeSlotsJson`/`VDTimeSlotsJson` |
| `drawWeakModes.C`, `getSagitta.C`, `drawHBShift.C`, `TRDTOFResid.C`, `MFTResid.C` | plots of the diagnostics above |
| `skimCosmExt.sh/.C` | selection of cosmics for the `cosmic-ext` input |

## Building

The package is a regular O2 module (`Detectors/Align`), built and installed with O2 (`aliBuild build O2` or the
`cmake`/`ninja install` of the O2 build directory); no separate environment script is needed beyond the O2 one.
Millepede-II (`Mille` CMake package, `pede` executable) must be available.

There is no test suite; the closure test above is the functional check. Conventions, architecture notes and the
documentation rules for developers are in [CLAUDE.md](CLAUDE.md); the reasons for each constraint and code change are in
[doc/history.md](doc/history.md); open items in [doc/todo.md](doc/todo.md).

## The 2025 alignment

[doc/align2025.md](doc/align2025.md) is the detailed description of the 2025 fine alignment: the chain from `V10n` to
`bestReg_solB2v4tR2` (full-ITS rigid-body fits and their constraints, edge fits, the correction of the fake ITS sagitta
seen by B = 0 data, TRD/TOF refit on the fixed ITS, regularization), the data and recording conditions, and the half-barrel
retune for PbPb 2024 and 2025 ([doc/HBLevel_adjustment.md](doc/HBLevel_adjustment.md)). Related observations:
[doc/TRDTOFobservations.md](doc/TRDTOFobservations.md).
