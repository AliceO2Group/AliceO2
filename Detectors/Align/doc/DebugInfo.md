# Debug output of tracks and points

The data-processing stage can write, for a random fraction of the tracks, everything needed to look at a track fit in detail:
the track parameters at the reference point and, for each point of the GBL trajectory, the measurement, the residuals before and
after the GBL fit and the kinks. The records are `DbgTrack` and `DbgPoint` ([AlignmentDbg.h](../include/O2Align/AlignmentDbg.h)).


## Activation

```bash
... --configKeyValues "AlignParams.debugTracksFraction=0.05;..."
```

| Parameter | Default | Meaning |
|---|---|---|
| `AlignParams.debugTracksFraction` | `-1` | fraction of the tracks written to the `gbltrack` tree. `<=0`: none, `>=1`: all |

- The selection is random, one draw per track, with a generator seeded by the lane number, so that a run is reproducible and the lanes
  do not select the same tracks.
- The output file is `debug_alg.root`, or `debug_alg_<lane>.root` if the workflow runs with more than one lane (`--pipeline
  barrel-alignment:N`), in the working directory. Nothing is created when there is nothing to write: the file exists only if
  `debugTracksFraction>0` or if a misalignment is injected with `--output MisRes` (it then holds the `mis` tree, see
  [MisalignmentTest.md](MisalignmentTest.md#debug-output)). The `MilleRes` stage never creates it.
- The cost is paid only by the selected tracks. The tracks are selected before the GBL points are built, whether or not they are
  eventually accepted.
- Tracks rejected by the `maxChi2Ndf` cut of the GBL fit are written too, with `accepted=false`: they are often the ones to look at.
  Tracks whose GBL trajectory could not be built or fitted at all (too few points, a failed propagation, a failed fit) are not written.

Reading it needs the library dictionary:

```cpp
gSystem->Load("libO2Align");
TFile f("debug_alg.root");
auto t = (TTree*)f.Get("gbltrack");   // branch "t" of class o2::align::DbgTrack, one entry per track
t->Draw("points.dyFit*1e4", "(points.flags&1) && t.accepted");  // fitted dy residuals of the measured points, in um
```

## `gbltrack` tree: `DbgTrack`

`DbgTrack` derives from `o2::track::TrackPar` (float): its parameters are the track state at the **reference point**, the innermost
point of the trajectory (the vertex point if the track has one, otherwise the innermost cluster), as refitted by the KF before the
GBL fit. It is the seed of the GBL linearization; the GBL correction is not applied to it.

| Member | Meaning |
|---|---|
| (`TrackPar`) | `X`, `alpha`, `Y`, `Z`, `snp`, `tgl`, `q/pt` at the reference point, e.g. `t.getX()`, `t.getPt()`, `t.getSnp()`; the parameters are in the tracking frame `alpha` |
| `gid` | `GlobalTrackID` of the track |
| `kfFit` | KF refit: `chi2`, `ndf`, `chi2Ndf`. The KF itself accumulates only the chi2; the ndf is computed here as the number of measured coordinates (2 per point, 1 for a point with the Z taken from the track, the vertex point included) minus 5 |
| `gblFit` | GBL fit: `chi2`, `ndf`, `chi2Ndf`. Filled also for the rejected tracks. For a track of a composed trajectory (see below) this is the fit of the **whole** trajectory, shared by all its tracks |
| `accepted` | the GBL fit passed the `maxChi2Ndf` cut and the trajectory went to the Millepede output |
| `composed` | the track was fitted in a composed trajectory with the other tracks of its vertex (`useMultiTrackPVConstraint` 1 to 4); otherwise it is a single-track trajectory |
| `bz` | nominal field, kG (0 for B=0 data) |
| `tfCounter`, `firstTForbit`, `runNumber` | timing info of the TF |
| `inputPar` | (`TrackPar`) the input track of the reconstruction before any refit, e.g. `t.inputPar.getPt()`; for cosmics the downward seed |
| `kfInnerPar` | (`TrackPar`) the state after the inward KF refit, before the eventual vertex update; w/o vertex it equals the reference state. With `AlignParams.CollGBLSeedITSOnly` (collisions) this refit uses the ITS points only, starting from the outward refit state at the outermost ITS point, and `kfFit` counts only these points |
| `gblRefCorr[5]` | the GBL correction to the reference state at the reference point, in the GBL order (q/pt, snp, tgl, Y, Z): the fitted q/pt is `t.getQ2Pt() + t.gblRefCorr[0]` (converted from GBL's curvature parameter q/p and tgl); zero at B=0 (no curvature parameter) or if not available |
| `points` | `std::vector<DbgPoint>`, the points of the GBL trajectory in the order GBL sees them (from the innermost outward) |

### MFT tracks

The MFT tracks (`t.gid.getSource()` is `MFT`) use the forward model in the same layout: `X` is the z of the reference point,
`alpha` is 0 and the 5 parameters are (x, y, φ, tanλ, q/pt) in place of (Y, Z, snp, tgl, q/pt), likewise in `inputPar` and
`kfInnerPar`; `gblRefCorr` is in the order (q/pt, φ, tanλ, x, y). Their points have `x` = z of the point, `alpha` = 0, `snp` = φ,
the measured `y`, `z` being the global x, y; the kinks are along φ and tanλ. The extra scatterer-only point is at the
X/X0-weighted mean z of its step, see [MFT.md](MFT.md). Their `kfFit` is that of the KF refit over the MFT clusters only, w/o the
vertex point: ndf = 2 n<sub>cls</sub> − 5 (− 4 at B=0, q/pt not being constrained).

### `mftdca`: the DCA of every MFT track to every candidate vertex

A separate tree, independent of the `gbltrack` one and of `AlignParams.debugTracksFraction`'s `FwdTrack`-to-GBL bookkeeping, but
using the same random sampling (`AlignmentSpec::selectForDebug`): one row per (MFT track, candidate vertex) pair tested in
`assignMFTTracksToVertices`, pass or fail, i.e. it also covers the tracks that end up in `nMFTTrcNoPVAcc` with no vertex point at
all. Useful e.g. to check a systematic offset between the ITS (vertex) and MFT frames from the `dcaX`/`dcaY` distributions (their
mean), rather than just the inflated `dca` one.

| field | |
|---|---|
| `gid` | the MFT track's `GlobalTrackID` |
| `ivref` | the candidate vertex reference index (of that TF) |
| `pass` | the candidate passed `MFTMaxDCAPV`/`MFTMaxDCAChi2PV` |
| `retained` | `ivref` is the vertex the track was finally attached to (`vtxRef`), i.e. the smallest-chi2 passing one, or, if none passed, the closest candidate (informative only) |
| `dca`, `dcaX`, `dcaY` | the transverse distance (cm) at z of the vertex, and its global X, Y components (track − vertex) |
| `chi2` | the DCA chi2 with the track and vertex covariances |
| `phi`, `tanl`, `pt` | the track's `kfInnerPar` (the state w/o the vertex) |
| `vtxX`, `vtxY`, `vtxZ` | the candidate vertex position |

## `DbgTrack::points`: `DbgPoint`

One `DbgPoint` per **GBL point**, which is not the same as one per cluster:

- a point with a measurement (`HasMeas`) is a cluster, or the vertex point if it is measured;
- the vertex point of a track in a composed trajectory (`IsVertex` w/o `HasMeas`) carries no measurement of its own, the common
  vertex position enters through the inner transformation;
- when a step to a point spans a wide radial gap with a lot of material (the ITS-TPC transition, see `splitMSThreshold` and
  `splitMSStepMinDX`), an extra scatterer-only point is inserted at the midpoint. It has `det=-1`, only `x`, `alpha`, `snp` and
  the kink fields are meaningful;
- the exception: a cluster at the position (alpha and X) of the previous one, e.g. with the ideal TPC map the clusters of one
  pad row on both sides of the central electrode, is a further measurement on the GBL point of that one. Its `DbgPoint` has
  `SamePoint` and shares the GBL point (label, fitted state, kink) of the last preceding `DbgPoint` without `SamePoint`.

| Member | Meaning |
|---|---|
| `det` | detector index of [Detector.h](../include/O2Align/Detector.h): 0 = PVT (the vertex), 1 = ITS, 2 = TPC, 3 = TRD, 4 = TOF, 5 = MFT; -1 for the scatterer-only points |
| `sens` | sensor ID within the detector (the volume ID of the Millepede label), -1 for the vertex |
| `lr` | detector-specific layer-like index (ITS layer, TPC pad row group, ...) |
| `flags` | `HasMeas` (1): has a measurement; `HasKink` (2): has a scatterer, the kinks are defined; `IsVertex` (4): the primary vertex; `ITSOverlap` (8): the cluster is on an ITS overlap; `SamePoint` (16): a further measurement on the GBL point of the previous entry |
| `x`, `alpha` | position of the point in its tracking frame (`x` along the local radial direction) and the rotation angle of that frame |
| `y`, `z` | the measured coordinates in the tracking frame (0 if no measurement) |
| `sigY`, `sigZ` | cluster errors, including the extra errors (`extraClsErr*`) |
| `sigYZ` | cluster Y-Z covariance (cm²) |
| `snp` | sin of the track azimuthal angle in the tracking frame at the point, from the linearization track |
| `dyPre`, `dzPre` | residual that was fed to GBL: measurement minus the linearization track (see below) |
| `dyFit`, `dzFit` | residual after the GBL fit: measurement minus the fitted track |
| `dyUnb`, `dzUnb` | unbiased (leave-one-out) residual: measurement minus the GBL fit of the trajectory without this measurement |
| `sigYUnb`, `sigZUnb` | errors of `dyUnb`, `dzUnb` (cluster and track contributions); 0 if they could not be computed |
| `kinkY`, `kinkZ` | fitted kink of the scatterer at the point, along the tracking-frame `snp` and `tgl` |
| `pullKinkY`, `pullKinkZ` | kink divided by its fitted error |

The methods `getLabX()`, `getLabY()`, `getLabR()` give the lab-frame coordinates `x cosα - y sinα`, `x sinα + y cosα` and `sqrt(x²+y²)`
of the measured point; the lab `Z` is `z`. `hasMeas()` and `hasKink()` test the flags.

### How to interpret the values

**Residuals.** All residuals are *measurement minus track* in cm, in the tracking frame of the point.

- `dyPre`, `dzPre` are relative to the *seed track* of the GBL: the KF state at the reference point (the innermost point, from the
  inward fit), extrapolated outward to the measurement plane of each point. The seed is not updated by the measurements along the way
  (`useStableRef` only affects the reference used by the propagator to evaluate the material and the field along the steps). They
  are therefore the residuals with respect to the extrapolation of the innermost state, not track residuals in the usual sense: they
  grow with the lever arm and the extrapolation error (the RMS in the first tests was 0.9 mm in Y and 1.4 mm in Z for the ITS), and
  can reach many cm at the large radii (e.g. TOF). They are the input to the fit: if a misalignment is injected, it is included in them.
- `dyFit`, `dzFit` are the residuals with respect to the GBL-fitted track. They are *biased*: the point itself pulls the fit, so their
  RMS is below the cluster error (about 0.5 σ for ITS tracks with ~7 points), as for any residual to a fit that includes the point.
  Their mean as a function of position (sensor, phi, z, ...) is what shows the misalignment that the fit could not absorb.
- `dyUnb`, `dzUnb` are the leave-one-out residuals, obtained exactly from the biased ones since the GBL fit is linear: with V the
  measurement covariance (`sigY`, `sigZ`, `sigYZ`) and C the fitted covariance of the offsets at the point,
  r_unb = V (V − C)⁻¹ r_fit, of covariance V (V − C)⁻¹ V = V + the covariance of the fit without the point. Their pulls
  `dyUnb/sigYUnb` should have unit RMS. They are the residuals to use for one-out studies (e.g. per sensor), as those of
  checkResid; for the tracks of a composed trajectory the fit left out of is that of the whole composed trajectory.
  They are not fully equivalent to the one-out residuals of a Kalman fit: the GBL fit has the scatterers (kinks) as free parameters,
  and if the misalignment is not absorbed by the alignment parameters, it can be partly compensated by non-zero (asymmetric) kinks.
  Then `dyFit`, `dzFit` (and hence `dyUnb`, `dzUnb`) are biased towards zero, and the mean fitted kink is non-zero. A non-zero mean of
  `kinkY/Z` or of `pullKinkY/Z` (as a function of the same variables) signals that the residuals under-estimate the misalignment.
- Residuals of the same point in a composed trajectory belong to a fit with the common vertex of all its tracks.

**Kinks.** The kink is the change of direction at the scatterer, which stands for the material crossed since the previous point
(thin scatterer at the point). `kinkY` and `kinkZ` are the fitted values (not GBL's "residual", which has the opposite sign) along the
`snp` and `tgl` of the tracking frame, in rad. They are expected to be zero on average and to have the width given by the
multiple scattering of the crossed material: θ0 = 0.0136/(βp)·|z|·√(x/X0)·(1 + 0.038 ln(x'·z²/β²)) (Highland, PDG form), x/X0 the material
since the previous scatterer. In the log term x' is that x/X0 (default), max(x/X0, `AlignParams.msLogMinX2X0`), or a fixed
`AlignParams.msLogX2X0` > 0 (the floor is then ignored); `msLogX2X0` < 0 drops the log term. In all cases with a log term, also the
default one, x' is at least 1e-6 (applied before the factor z²/β²): use max(x', 1e-6) to recompute θ0 of very thin scatterers.
The pull should have unit RMS if the material and the cluster errors are right: a pull RMS above 1 means that the scattering is underestimated or that the points around it are not well described. The pulls are
given in the diagonal basis of the scatterer, which is the `snp`/`tgl` basis here.

**Fit quality.** `kfFit.chi2Ndf` is the chi2 per ndf of the KF refit; `gblFit.chi2Ndf` should be close to 1 for good tracks. For the tracks of a
composed trajectory all tracks have the same `gblFit`.

## Examples

Distribution of the fitted residuals of the accepted tracks, in um, versus the ITS layer:

```cpp
t->Draw("points.dyFit*1e4:points.lr", "(points.flags&1) && t.accepted && points.det==1", "colz");
```

Mean fitted residual in the ITS sensors (a candidate misalignment) and its dependence on the sensor ID:

```cpp
t->Draw("points.dyFit*1e4:points.sens", "(points.flags&1) && t.accepted && points.det==1 && points.lr==3", "prof");
```

Kink pulls of the accepted tracks, the points with an available kink only:

```cpp
t->Draw("points.pullKinkY", "(points.flags&2) && points.pullKinkY!=0 && t.accepted");
```

The `Scan` of one track with its points:

```cpp
t->Scan("points.det:points.sens:points.x:points.dyPre:points.dyFit:points.kinkY", "Entry$==0", "", 1);
```

Tracks of poor fit and their worst point:

```cpp
t->Scan("t.gid.asString():t.gblFit.chi2Ndf:Max$(abs(points.dyFit/points.sigY))", "!t.accepted");
```

## The `mis` tree

With `--output MisRes` and `AlignParams.misAlgJson`, one entry per point to which a misalignment was injected is written to the same
file: the shifted residual `dy,dz`, the injected shift `ddy,ddz`, the detector `det`, sensor `sens`, `z` and `phi`. See
[MisalignmentTest.md](MisalignmentTest.md).

## TRD / TOF and MFT residual histograms

[scripts/TRDTOFResid.C](../scripts/TRDTOFResid.C) fills from `gbltrack` (a file, or a text file with one root file per line) the `dPre`, `dUnb`
or `dFit` residuals of the measured TRD and TOF points into an `o2::HistoManager`: per TRD chamber and per TOF sector and Z slice dY vs `snp`
and dZ vs the track `tgl`, with `FitSlicesY` mean/sigma histograms (IDs `Sect*10000 + Lr*1000 + St*100 + iYZ*10`, `+1` mean, `+2` sigma;
Lr 0-5 TRD layer, 6 TOF). `TRDTOFResid(inp, out, geom, resType, ...)` books/fills/fits, `drawTRDTOFResid(cfgKeyValues, pdf)` superimposes
several managers listed in the `checkresid.ext_*` keys, as `o2-check-resid-workfow --draw-external-only` does, one pdf page per sector and layer.
A slice fit with its mean outside the fit window or an unphysical sigma is replaced by the profile mean and spread. The pdf starts with one page per
TRD layer and one for TOF with the mean and sigma of dY and dZ vs sector (IDs `200000 + Lr*1000 + St*100 + iYZ*10`, `+1`/`+2`), one pad per TRD
stack or TOF Z slice, with a vertical range common to all the summaries of the same type and detector.

[scripts/MFTResid.C](../scripts/MFTResid.C) is its forward counterpart, with the same two functions (`MFTResid(inp, out, geom, resType, ...)`,
`drawMFTResid(cfgKeyValues, pdf, ...)`) and the same `checkresid.ext_*` keys. The MFT residuals being in the global (X, Y), it fills every
histogram for 4 components, `icomp` 0: `dr`, 1: `rdphi` (the radial and azimuthal ones, which the alignment modes act along: a `Delta_z` of a
ladder gives `dr = Delta_z/|tg(lambda)|` alone, the RZ of a half-disk a constant `rdphi`), 2: `dX`, 3: `dY` (the measured, nearly uncorrelated and
equally resolved coordinates, for the residual itself -- widths, pulls, comparison with the dca page). `resFrame` selects which are booked and
filled in the single pass over the tree: 0 the rotated pair, 1 the global pair, 2 (the default) all four. Per ladder they are filled vs
`1/|tg(lambda)|` of the track -- the
lever arm separating a radial displacement of a half-disk from a longitudinal one, its per-ladder limits taken from a pre-scan of the tree -- and,
per half-disk, vs the azimuth of the cluster over all its ladders, where a transverse shift of the disk shows as a cos/sin
modulation and its rotation about the beam as a constant. It adds the mean and sigma vs ladder of each half-disk and the distributions of the mean
residual over the chips and over the ladders. `drawMFTResid` draws one set of pages per frame some manager has (4 rows: the mean and sigma of its
two components), the mean distributions being one page with a column per component. IDs: `1000 + ((half*5 + disk)*34 + ladder)*100 + icomp*10` per ladder,
`100000 + (half*5 + disk)*100 + icomp*10` vs azimuth, `200000 + ...` the per-ladder summaries, `300000 + level*100 + icomp*10` the mean
distributions (`+1` mean, `+2` sigma as above).

From the `mftdca` tree of the same file it also fills the `dcaX`, `dcaY` of the MFT tracks to the candidate vertices and their profiles vs the z of
that vertex over `+-zPVRange` (10 cm): IDs `400000 + icomp*10` (distribution, `+-dcaRange`, drawn with a log Y) and `400100 + icomp*10` (profile),
`icomp` 0 for X, 1 for Y, the four drawn on one page. Their mean is the ITS (vertex) to MFT frame offset, the slope vs Z_PV the apparent
longitudinal mismatch. Every row of the tree is free of any vertex bias -- it is written in `assignMFTTracksToVertices`, from the KF refit over the
MFT clusters alone, before `buildMFTVertexTrajectories` updates with the vertex the reference state of the tracks it puts in a composed trajectory
or gives a vertex point to -- so by default (`dcaSel = 0`) **all** the pairs are kept: selecting on `pass` or `retained` would be selecting on the
dca itself (`dcaSel = 1` keeps the closest candidate of the tracks compatible with none, i.e. only `|dca| > MFTMaxDCAPV`, and `dcaSel = 2` the
retained pair, i.e. only `|dca| < MFTMaxDCAPV`). `zPVRange <= 0` skips the tree.

`trkSel` (the last argument) selects the tracks of `gbltrack`: 0 all, 1 only those with a vertex point, 2 only those without. The GBL seed
of a track with a vertex point is the KF state updated with the ITS vertex (made to pass through it for a composed trajectory), so its `dPre`
residuals are taken wrt a line anchored on the vertex and carry the vertex-to-MFT mismatch, with a much larger spread than those of the tracks
without vertex, whose `dPre` is MFT-internal. The share of the two classes depends on the geometry (`MFTMaxDCAPV`), so `dPre` histograms
filled with `trkSel = 0` for two geometries do not compare like with like. The histogram names do not depend on `trkSel`.

The helpers of the two macros that are not detector-specific (input, slice fitting with the profile fallback, median/MAD vertical ranges, the page
of abutting pads) are in [scripts/ResidHistoUtils.h](../scripts/ResidHistoUtils.h).
