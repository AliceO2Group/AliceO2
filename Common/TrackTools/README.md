# TrackTools

**TrackTools** is a home for reusable C++ track utilities in ALICE O2. Its purpose is to make common, physics-motivated track calculations available consistently to reconstruction, O2Physics analyses and calibration. More utilities can be added without changing the role of the package.

**TrackGeometry** is the first component. It evaluates reconstructed tracks at requested detector radii and, for the TPC, estimates geometrically crossed, dead, edge-excluded and available pad rows and corresponding track lengths. It also finds where a track crosses the TPC sector boundaries and how long it runs in the dead zone there, which is the basis of the **geometrical selection at the sector boundaries** (section [Sector-boundary crossings and the geometrical selection](#sector-boundary-crossings-and-the-geometrical-selection)). This README documents **TrackGeometry**, not the scope of all future TrackTools components.

## TrackGeometry: physics motivation

**Shorter usable tracks generally mean worse tracking and PID performance:** less dE/dx information and poorer PID resolution, reduced reconstruction efficiency, potentially greater fit/PID biases and fake associations, and larger differences between data, simulation and reconstruction passes. We need to **quantify these effects track by track**, not merely describe them. TrackGeometry supplies common geometry-derived observables that analysts can use to study and select the *usable* portion of a track while separating geometric acceptance from reconstruction and calibration effects.

A concrete Run 3 example is the **TPC sector-edge pad treatment**. In some early reconstruction passes, two pads at a sector boundary were treated as edge pads rather than one as in the earlier treatment. Edge-pad positions and amplitudes are intrinsically less reliable. Inflated cluster-position uncertainties reduce their contribution to the track fit, and excluding these pads from dE/dx shortens the segment available for PID. Charging-up and steep space-charge distortion gradients can amplify such effects. Later reconstruction changes appear to have alleviated part of the problem, but the exact treatment **must be checked for each production pass**; the library does not presume a correction date.

The practical analysis question is therefore: *how many TPC pad rows, or how much track length, remain available if we exclude inactive regions and an adjustable guard near the **physical active-pad edge**?* A two-pad versus one-pad scenario can be studied by choosing guard widths appropriate to the detector geometry and reconstruction settings; **pad count is not itself a universal width in centimetres**. TrackGeometry provides the quantities for both selections, so one can correlate their effects with efficiency, fake rate, dE/dx resolution, PID biases and data/MC or pass-to-pass differences.

A related, complementary measurement is the TPC cluster bitmask in TrackQA: eight bits summarize the 152 pad rows in eight groups of 19; in the current definition a bit is set when **more than five associated clusters** occur in that group. It can support studies of segment PID and potentially overlapping/split tracks, but it does **not** supply exact per-row reconstructed-cluster occupancy. TrackGeometry predicts geometric row availability; the bitmask describes coarse reconstructed-cluster information. Their comparison is useful precisely because the two are different observables.

The same shared C++ component can return a track state and sector coordinate at an arbitrary **reachable** cylindrical radius, relevant to TPC, TRD and TOF studies. TPC-specific Mapper-based row/length acceptance is the first detector specialization; TRD/TOF detector-specific gap or strip acceptance is not implied by the generic query.

The goal is to compute these observables **quickly and with controlled accuracy**, from the standard O2 track representation rather than reproducing tracking formulae in every analysis. In particular:

- **L — stack-local linear approximation:** the candidate **fast** evaluator for repeated TPC row/length selections.
- **H — analytic helix:** constant-field reference against which the L approximation can be quantified.
- **K — O2 Propagator:** an independent transport reference for the TPC row calculation, requiring properly initialized O2 field conditions. Generic **K0** supplies constant-field O2 transport to a chosen radius.

The practical objective is to establish the phase space where **L is both accurate enough and faster end-to-end**; H-derived endpoint construction must be included in its timing. The implementation supplies the comparison methods; this README does not claim an unmeasured speedup or universal accuracy threshold.

A query at a TRD/TOF radius does **not** automatically calculate TRD chamber acceptance, TOF strip acceptance or arrival time; detector sector counts and phase conventions must be configured explicitly.

## Input and functionality

The preferred input is an existing full `o2::track::TrackPar`: local fitted parameters `(y, z, snp, tgl, q/pT)` at its reference plane `(x, alpha)`. It represents both primary and displaced/secondary tracks; do not replace a secondary's complete state with a primary-vertex approximation. The header also provides a reduced-primary adapter for older applications. All constant-field calls take an **explicit signed `Bz` in kG**, supplied from the data-taking conditions (GRP/CCDB) by the caller.

Include the single component header in a configured O2 environment:

```cpp
#include "TrackTools/TrackGeometry.h"
```

| Capability | Current C++ interface |
|---|---|
| Full track at a reachable cylindrical radius, H | `o2::recohelpers::getParametersAtRadiusH(track, radiusCm, signedBzKG)` |
| Same, constant-field O2 reference K0 | `o2::recohelpers::getParametersAtRadiusK0(track, radiusCm, signedBzKG)` |
| Position/momentum azimuth, inclination, fractional sector coordinate | `statePhiPos(state)`, `statePhiMom(state)`, `stateTgl(state)`, `stateDSector(state, nSectors, sectorPhaseRad)` |
| TPC available rows/length: linear L | `o2::tpc::recohelpers::sectorEdgeStackLinear(track, signedBzKG, cfg)` |
| Same: helix reference H | `o2::tpc::recohelpers::sectorEdgeHelixRows(track, signedBzKG, cfg)` |
| Same: initialized O2 Propagator K | `o2::tpc::recohelpers::sectorEdgeO2PropagatorRows(track, signedBzKG, cfg)` |
| Multiple full local states | `localTrackParametersAtRadiusHBatch`, `localTrackParametersAtRadiusK0Batch`, and `localSectorEdge{HelixRows,StackLinear,O2PropagatorRows}Batch` |
| Sector-boundary crossings of one track, with their passage through the dead zone | `o2::tpc::recohelpers::tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp)`; full local state: `tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp)` |
| Short crossing functions (one number per call, for `TTree::Draw`) | `tpcCrossingN`, `tpcCrossingRadius`, `tpcCrossingAngle` (by index), `...InRange` (by radius range), the same with suffix `Local`; `tpcRowsBelowRadius` |
| Crossings of many tracks in one call (Python, numpy arrays) | `tpcCrossingsPrimaryBatch`, `tpcCrossingsLocalBatch` → `TPCCrossingsBatchResult` |
| Dead-zone stretches at the boundaries (constant bands only) | `boundaryCross(track, bzKG, cfg)` with `BoundaryCrossConfig` → `BoundaryCrossResult` |
| Rows with a cluster from the compressed 16/32/64-bit row masks | `nrowsCrossed16/32/64(mask, rowMin, rowMax)`, `nrowsCrossedR16/32/64(mask, rMinCm, rMaxCm)` (to be renamed `nrowsMask...`) |
| Short row and sector functions of the primary seed | `tpcNcl{H,L,K}`, `tpcDead{H,L,K}`, `tpcCrossed{H,L,K}`, `tpcMaxRadius{H,L,K}`, `tpcStatus{H,L,K}`, `tpcDSectorAtR` |

The current candidate exposes the full-`TrackPar` H/L/K TPC row functions. It also retains primary-compatible overloads; the latter are **input adapters**, not separate geometry models. L is a TPC stack approximation, **not** a generic TRD/TOF straight-line propagator.

For a TPC evaluation, `TPCSectorEdgeResult` provides four matching sets of quantities:

| Classification | Predicted pad rows | Approximate trajectory length | Per-row mask |
|---|---|---|---|
| Crossed | `nRowsCrossed` | `lengthCrossedCm` | `crossedMask` |
| Dead: outside Mapper's physical active-pad boundary | `nRowsDead` | `lengthDeadCm` | `deadMask` |
| Excluded: *inside* that boundary, within the configured edge guard | `nRowsExcluded` | `lengthExcludedCm` | `excludedMask` |
| Available: inside the boundary and beyond the guard | `nRowsAvailable` | `lengthAvailableCm` | `availableMask` |

The partition is `Crossed = Dead + Excluded + Available` for row membership and counts; lengths satisfy the corresponding sum up to floating-point roundoff. The masks encode 152 global pad-row indices, subdivided into **IROC (0–62), OROC1 (63–96), OROC2 (97–126), OROC3 (127–151)**, so per-stack counts can be calculated from the appropriate bits. Length estimates are geometric row-thickness contributions, not material-integrated paths.

`TPCSectorEdgeConfig` specifies `guardLowerCm` and `guardUpperCm` (inward distances from the **active-pad edge**, not the nominal sector boundary), `zMaxCm` and `maxSnp` (the *radial-frame* inclination limit, distinct from the local `TrackPar::getSnp()`). The input track's reference radius and the first outward trajectory branch govern which rows are reachable. `stateDSector` returns a **fractional periodic sector coordinate**, not the physical distance to an active pad; supply the actual detector sector count and phase for non-TPC use.

**Check results before using them:** `TrackParametersAtRadius::valid()` for radius queries and `result.status == o2::tpc::recohelpers::SectorEdgeStatus::OK` for row/length queries. The geometry-predicted row opportunities must not be confused with measured associated clusters or the subset of clusters used for PID.

## C++ example 1 — compare two edge exclusions and make independent selections

This is a typical use inside an O2 or O2Physics track loop. `track` is the actual fitted `o2::track::TrackPar`; `signedBzKG`, both guard widths and the cut threshold come from the **run/analysis configuration**. The two output counters are kept separately. Using **two configurations** on the same track makes it possible to compare selections across reconstruction passes or systematic variations.

```cpp
#include "TrackTools/TrackGeometry.h"

// Call this in an O2/O2Physics track loop. The run configuration supplies
// signedBzKG, both guard widths and minAvailableRows.
void countEdgeSelections(const o2::track::TrackPar& track,
                         float signedBzKG,
                         float guard0Cm, float guard1Cm,
                         int minAvailableRows,
                         unsigned& nRejected0, unsigned& nRejected1)
{
  namespace tg = o2::tpc::recohelpers;
  tg::TPCSectorEdgeConfig cfg0;
  cfg0.guardLowerCm = cfg0.guardUpperCm = guard0Cm;
  cfg0.zMaxCm = 250.f; // set from desired longitudinal acceptance
  cfg0.maxSnp = 0.9f;  // radial-frame trajectory stopping criterion

  auto cfg1 = cfg0;
  cfg1.guardLowerCm = cfg1.guardUpperCm = guard1Cm;

  // Two independent predictions for the same complete TrackPar.
  // Use L for selections after verifying its accuracy in your phase space.
  const auto result0 = tg::sectorEdgeStackLinear(track, signedBzKG, cfg0);
  const auto result1 = tg::sectorEdgeStackLinear(track, signedBzKG, cfg1);
  if (result0.status != tg::SectorEdgeStatus::OK ||
      result1.status != tg::SectorEdgeStatus::OK) {
    return; // Handle non-OK tracks separately in your analysis.
  }

  const int nRowsCut0 = result0.nRowsAvailable;
  const int nRowsCut1 = result1.nRowsAvailable;
  const float lengthCut0Cm = result0.lengthAvailableCm;
  const float lengthCut1Cm = result1.lengthAvailableCm;

  if (nRowsCut0 < minAvailableRows) {
    ++nRejected0; // Edge treatment 0: independent selection.
  }
  if (nRowsCut1 < minAvailableRows) {
    ++nRejected1; // Edge treatment 1: independent selection.
  }
  // The same two results allow length-based cuts on lengthCut{0,1}Cm.
  (void)lengthCut0Cm;
  (void)lengthCut1Cm;
}
```

Changing the guard changes **Excluded/Available**, not the physical Mapper **Dead** classification. For a systematic comparison, keep both decisions rather than overwriting the first. If L accuracy for your sample has not yet been established, call `sectorEdgeHelixRows` on the same full track and compare available rows, available length, row masks and selection decisions.

## C++ example 2 — interactive ROOT, one question at a time

This is a **real, user-executed ROOT/Cling session** using the full-5D candidate header, not pseudocode or a compiled macro. It shows the workflow that can then be moved almost unchanged into an O2Physics track loop: start with one track, inspect `dSector`, vary the active-pad-edge guard, read out the available rows and lengths, apply two cuts, and compare L with H.

Start a **fresh ROOT session** in the O2 environment from the O2 repository root. Use the public `include/TrackTools/` layout; the same `#include "TrackTools/TrackGeometry.h"` works in compiled O2 applications.

```bash
ROOT_INCLUDE_PATH="$PWD/Common/TrackTools/include${ROOT_INCLUDE_PATH:+:$ROOT_INCLUDE_PATH}" root -l
```

The header-only `O2::TrackTools` CMake target installs the public header under `TrackTools/`. The following expressions are entered **one line at a time** at the ROOT prompt; no multiline `std::cout` statement is required.

### 1. Construct a complete local O2 track and query the 85 cm surface

```cpp
#include "TrackTools/TrackGeometry.h"
#include <iostream>
namespace geo = o2::recohelpers;
namespace tpc = o2::tpc::recohelpers;

const float bzKG = 5.f;
auto track = geo::makeTrackParFromLocalParameters(80.f, 0.12f, -9.5f, 17.f, 0.06f, 0.25f, 0.30f);
auto at85 = geo::getParametersAtRadiusH(track, 85.f, bzKG);
at85.valid()
geo::stateDSector(at85, 18, 0.f)
at85.gz
geo::statePhiMom(at85)
```

Actual ROOT results:

```text
(bool) true
(float) 0.0319329f       // fractional sector coordinate at R=85 cm
(float) 18.1262f         // global z at R=85 cm [cm]
(float) 0.178010f        // global momentum azimuth [rad]
```

`bzKG=+5` is a **synthetic demo setting**, not a production field default. In production obtain the signed field and conditions from the actual run. The initial state is local `(x, alpha, y, z, snp, tgl, q/pT)` and may represent a displaced track; it is not silently reset to the primary vertex. For other detectors use the actual sector count and phase, not necessarily the TPC's `18, 0` convention.

### 2. Define two edge-guard configurations

```cpp
tpc::TPCSectorEdgeConfig cfg0;
cfg0.guardLowerCm = 0.5f;
cfg0.guardUpperCm = 0.5f;
cfg0.zMaxCm = 250.f;
cfg0.maxSnp = 0.9f;
auto cfg1 = cfg0;
cfg1.guardLowerCm = 1.5f;
cfg1.guardUpperCm = 1.5f;
```

Guard distances are **centimetres inward from the Mapper active-pad boundary**, not distances from the nominal 20° sector boundary. The numbers demonstrate a guard scan, not certified conversions of one versus two physical pad widths.

### 3. Calculate available rows and useful length under each guard

```cpp
auto l0 = tpc::sectorEdgeStackLinear(track, bzKG, cfg0);
auto l1 = tpc::sectorEdgeStackLinear(track, bzKG, cfg1);
int(l0.status)
int(l1.status)
l0.nRowsAvailable
l1.nRowsAvailable
l0.lengthAvailableCm
l1.lengthAvailableCm
```

Actual ROOT results:

```text
(int) 0
(int) 0
(unsigned short) 143
(unsigned short) 134
(float) 153.057f
(float) 146.054f
```

For the same reconstructed track, increasing the guard decreases the predicted available rows from **143 to 134**, and the available length from **153.057 to 146.054 cm**. A real analysis should retain non-OK statuses separately rather than treating failed geometry evaluations as accepted rows.

### 4. Make independent analysis selections

```cpp
const int minRows = 140;
bool reject0 = int(l0.status) != 0 || l0.nRowsAvailable < minRows;
bool reject1 = int(l1.status) != 0 || l1.nRowsAvailable < minRows;
reject0
reject1
```

Actual ROOT results:

```text
(bool) false   // 0.5-cm guard: ACCEPT, 143 >= 140
(bool) true    // 1.5-cm guard: REJECT, 134 < 140
```

This is the direct use case for an O2Physics task: compute `nRowsCut0` and `nRowsCut1` from two configurations of the **same fitted `TrackPar`**, then keep both acceptance decisions. `minRows=140` is an **illustrative** threshold to make the difference visible, not a recommended universal analysis cut. Available-length cuts work analogously using `lengthAvailableCm`.

### 5. Quantify how much the fast L method differs from H

```cpp
auto h1 = tpc::sectorEdgeHelixRows(track, bzKG, cfg1);
int(h1.status)
int(h1.nRowsAvailable) - int(l1.nRowsAvailable)
h1.lengthAvailableCm - l1.lengthAvailableCm
```

Actual ROOT results:

```text
(int) 0
(int) 6
(float) 4.58417f
```

For this **near-edge, deliberately demanding example**, H and L differ by **6 available rows and 4.58417 cm**. Thus agreement of H and L must be checked in the analysis phase space before substituting the faster approximation for a cut. No blanket speedup or precision claim follows from a single-track demonstration.

For a generic detector-surface query, the same full-state API also evaluated a state at an illustrative radius of 300 cm in the compiled demonstration:

```cpp
auto at300 = geo::getParametersAtRadiusH(track, 300.f, bzKG);
at300.valid()
```

The 300-cm point is an example cylinder, **not** a claim that TRD/TOF-specific acceptance is implemented. A user can next vary `y`, signed `q/pT`, `tgl`, `guardLowerCm`, `guardUpperCm`, or the requested radius interactively and inspect the resulting quantities. Because these are ordinary C++ calls, they transfer to compiled O2 or O2Physics code without a second geometry implementation.

## Sector-boundary crossings and the geometrical selection

### What is computed

In Run 3 the TPC is tracked sector by sector, so a track that crosses a sector boundary is continued by an extrapolation. Near the boundary there is a dead zone without pads. In the TPC time series, tracks that cross a boundary at a small angle often lose the connection to the next sector or to the ITS, and the loss grows with the occupancy. TrackGeometry provides the geometry of these crossings for every track, from its parameters and the signed field only.

- **Crossing:** a point where the outward arc of the track crosses a nominal sector boundary, the half-plane φ = k·20°. The arc starts at the vertex (primary seed) or at the helix point closest to the beam axis (full state, `...Local`), and ends at |z| = `zMaxCm`, at |radial snp| = `maxSnp` (or the turning point), or at R = 300 cm.
- **Passage:** the radial range [`rPassInCm`, `rPassOutCm`] around a crossing where the track stays within ±1 cm of the boundary line.
- **Counted crossing:** a crossing whose passage reaches the TPC range 80–250 cm. The short functions and the batch result count and index only these. A low-pT track that crosses a boundary near the vertex and has left the band before 80 cm is not counted.
- **Angle α:** the signed angle between the track and the boundary at the crossing, in (−π/2, π/2). The radial length spent in a band of full width W is about ΔR ≈ W / |tan α|, so **1/|tan α| measures how long the track runs along the boundary.** For a primary track sin α = R / (2 R_curv), so small angles are normal at high pT.
- **Rows before / in the passage / after** (batch result): the pad rows below the crossing radius, the rows passed within ±1 cm of the boundary, and the rows passed after the passage until the track stops. They are geometric row counts, not clusters.

### The geometrical selection

The immediate mitigation for physics analyses: **keep a track if it crosses no sector boundary, or crosses it steeply.**

```text
keep  if  nCross == 0  or  1/|tan α| < maxInvTanAlpha   (for every counted crossing)
```

- **It removes the region where tracks break,** the shallow crossings with a long path along the dead zone.
- **It uses only the track parameters and the field,** so the same selection can be applied to MC and to data.
- **`maxInvTanAlpha` is an analysis parameter.** The value 5 was used for the first look at the TPC time series. Vary it for systematic studies, and measure the fraction of tracks it removes as a function of pT in your own sample.
- **For one counted crossing,** "every counted crossing" is the single crossing. The first studies looked at the first counted crossing only (`tpcCrossingAngle(0, ...)`); tracks with two counted crossings are kept here only if both are steep.

### C++ and O2Physics

One crossing search per track, then a loop over its counted crossings:

<!-- tracktools-example: selection-cpp -->
```cpp
#include "TrackTools/TrackGeometry.h"
#include <cmath>

// Geometrical selection at the TPC sector boundaries: true if the track crosses no sector boundary with a passage in
// the TPC (80-250 cm), or crosses every such boundary steeply, 1/|tan(alpha)| < maxInvTanAlpha.
// Input: the primary seed (momentum azimuth phi at the vertex, tan(lambda), signed q/pT, vertex z [cm]) and the signed
// field of the run [kG]. Invalid input, or more crossings than stored, gives false: count these tracks separately.
inline bool passTPCSectorBoundarySelection(float phi, float tgl, float qpt, float vzCm, float bzKG, float maxInvTanAlpha,
                                           float zMaxCm = 250.f, float maxSnp = 0.9f)
{
  namespace tpc = o2::tpc::recohelpers;
  const auto list = tpc::tpcCrossingsPrimary(phi, tgl, qpt, bzKG, vzCm, zMaxCm, maxSnp);
  if (list.status != 0 || list.n > tpc::kBoundaryCrossCapacity) {
    return false;
  }
  for (int i = 0; i < list.n; ++i) {
    const auto& c = list.crossing[i];
    if (!tpc::crossingReachesRange(c, tpc::kTPCCrossingRMinCm, tpc::kTPCCrossingRMaxCm)) {
      continue; // passage outside the TPC: not counted
    }
    if (!(1.f / std::abs(c.tanAlpha) < maxInvTanAlpha)) {
      return false; // shallow crossing
    }
  }
  return true;
}
```

In an O2Physics task the seed comes from the tracks propagated to the primary vertex and the field from the run conditions (illustration):

```cpp
// bzKG: signed nominal field of the run [kG], e.g. GRPMagField::getNominalL3Field() from GLO/Config/GRPMagField (CCDB)
for (const auto& track : tracks) { // aod::Tracks, parameters at the primary vertex
  const auto& collision = track.collision();
  const bool keep = passTPCSectorBoundarySelection(track.phi(), track.tgl(), track.signed1Pt(), collision.posZ(),
                                                   bzKG, maxInvTanAlpha);
  // ... fill the analysis with and without the selection, for the systematic comparison
}
```

The primary seed is for tracks from the primary vertex. For secondaries and TPC-only tracks use the full local state with `tpcCrossingsLocal(x, alpha, y, z, snp, tgl, qpt, bzKG, zMaxCm, maxSnp)`, in the same loop.

### ROOT `TTree::Draw`

Every short function takes all its parameters explicitly: signed field [kG], vertex z [cm], `zMaxCm`, `maxSnp`. On the TPC time series (primary seed of ITS–TPC tracks; this run has −5 kG), the selection on the first counted crossing is:

```cpp
treeTimeSeries->Draw("ncl", "phiITSTPCAtVertex>-900 && "
  "(o2::tpc::recohelpers::tpcCrossingN(phiITSTPCAtVertex,tgl,qpt_ITSTPC,-5,vertex_z,250,0.9)==0 || "
  "1/abs(tan(o2::tpc::recohelpers::tpcCrossingAngle(0,phiITSTPCAtVertex,tgl,qpt_ITSTPC,-5,vertex_z,250,0.9)))<5)");
```

On an AO2D track table at the innermost update point, with the full state:

```cpp
O2track_iu->Draw("o2::tpc::recohelpers::tpcCrossingNLocal(fX,fAlpha,fY,fZ,fSnp,fTgl,fSigned1Pt,-5,250,0.9)");
```

Each short function repeats the crossing search of its track. For many quantities of the same tracks use the batch functions below or the C++ loop above.

### Python (PyROOT), many tracks in one call

<!-- tracktools-example: selection-python -->
```python
import numpy as np
import ROOT

ROOT.gInterpreter.Declare('#include "TrackTools/TrackGeometry.h"')
tpc = ROOT.o2.tpc.recohelpers


def geometric_selection(phi, tgl, qpt, vz, bzKG, maxInvTanAlpha, zMaxCm=250., maxSnp=0.9):
    """True for tracks that cross no TPC sector boundary (passage in 80-250 cm), or cross every one steeply,
    1/|tan(alpha)| < maxInvTanAlpha. Arrays of the primary seed; bzKG: signed field of the run [kG]."""
    phi, tgl, qpt, vz = (np.ascontiguousarray(a, dtype=np.float32) for a in (phi, tgl, qpt, vz))
    n, nSlots = len(phi), 8  # 8 = kBoundaryCrossCapacity: all stored crossings; for very large arrays work in chunks
    r = tpc.tpcCrossingsPrimaryBatch(phi, tgl, qpt, vz, n, bzKG, zMaxCm, maxSnp, 80., 250., 300., 1., nSlots)
    nCross = np.asarray(r.nCrossings)
    tanAlpha = np.asarray(r.tanAlpha).reshape(nSlots, n)  # crossing j of track i at [j*n + i]; NaN: no crossing
    steep = np.all(np.isnan(tanAlpha) | (1. / np.abs(tanAlpha) < maxInvTanAlpha), axis=0)
    return (np.asarray(r.status) == 0) & ((nCross == 0) | steep)
```

The same batch result also gives, per counted crossing, the radius, z, angle, passage radii, boundary, direction and the rows before, in the passage and after (`TPCCrossingsBatchResult`). `tpcCrossingsLocalBatch` does the same for full local states. In the dEdxAI development code the same functions are registered as AliasDataFrame aliases (`addBoundaryCrossAliases`, aliases `tpcCrossN`, `tpcCrossTanAlpha0`, ...).

### Compressed row masks

The TPC time series stores which of the 152 pad rows have a cluster in compressed masks of 16, 32 and 64 bits. `nrowsCrossed16/32/64(mask, rowMin, rowMax)` count the rows with a cluster in a row interval, and `nrowsCrossedR16/32/64(mask, rMinCm, rMaxCm)` in a radial interval, with the same projection as the crossing rows. Compared with the geometric rows before, in and after a crossing, they show whether the track was continued, ended at the crossing, or started after it. **In `TTree::Draw` use only the 16- and 32-bit masks:** Draw passes a 64-bit mask as a double, so rows 126–151 are lost, and the result depends on the platform.

### Distinctions and known limitations

- **No crossing does not mean no dead-zone exposure.** A track that enters the ±1 cm band without crossing the boundary line is not a crossing. Use `boundaryCross` for the dead-zone exposure, with constant bands only: `BoundaryCrossConfig::kDeadCm` and `y0Cm` must have c1 = c2 = 0. Bands that change with radius can give a wrong stretch with status 0, and this is not yet checked.
- **Geometric rows are not clusters.** Rows before, in the passage and after are predictions; the clusters of the track are a separate observable.
- **The three row counts overlap.** Rows before include the passage rows below the crossing, and rows after include the rows of later passages; they are not a partition of the track.
- **Radial, not 3D, lengths.** The lengths of `boundaryCross` (`dRExactCm`, ...) are radial intervals, not path lengths.
- **Primary seed and full state.** The primary seed assumes a track from the vertex at x = y = 0. For a full state the search starts at the helix point closest to the beam axis, so a secondary is extended back beyond its production point; crossings of that extension below 80 cm are not counted.
- **Invalid input.** Only non-finite values and q/pT ≈ 0 are flagged as invalid. A placeholder such as φ = −999 for a missing seed is used as an angle: select valid seeds first (on the TPC time series, `phiITSTPCAtVertex > -900`).
- **Rows** are sampled at the inner-row reference radius; the next version moves them to the pad-row centre (counts at interval ends can change by one row).
- **Names:** `nrowsCrossed...` will be renamed `nrowsMask...` in the next version; do not adopt these names yet.

## Tests included with TrackGeometry

The portable O2/PyROOT tests call the same C++ header. They are intended to be runnable without AliasDataFrame or dfdraw. In the O2 checkout, after loading the matching O2/ROOT environment:

```sh
cd O2/Common/TrackTools                 # replace with your actual checkout path
python -m pytest -q -ra test/python
```

The portable test sources supplied with TrackTools include:

- `test/python/conftest.py`: load the same ROOT environment and `TrackGeometry.h` used by C++.
- `test/python/test_full_state_radius.py`: full 5D H/K0 radius evaluation, independent straight-line truth for displaced tracks, field/charge-sign and invalid-input checks.
- `test/python/test_sector_rows_primary_baseline.py`: TPC Mapper's 152-row accounting, mask partitions, guard monotonicity and the recorded row-centre expected failure.
- `test/python/test_full_state_tpc_rows.py` **in the extended full-5D test set**: full-state H/L, reduced-primary adapter equivalence, displaced tracks, first-outward start radius, scalar/batch parity and field-initialized K smoke checks. It is not part of this O2 checkout; it stays in the development tree.

With the header of this version: **12 passed, 1 expected failure** (Linux aarch64, ROOT 6.36.10). These tests cover the functions of the first version; the new crossing and row-mask functions are tested by the ROOT macro:

```sh
cd O2/Common/TrackTools/test             # replace with your actual checkout path
root -l -b -q testTrackGeometry.C
```

The macro uses the header next to it (`../include/TrackTools/TrackGeometry.h`) and exits with status 1 if any check fails. It checks the short crossing functions, the batch functions and the full-state crossings against the crossing list and against each other, the rows below a radius, and the row masks (layout, test vectors, random masks): about 2.5 million checks, 0 failed, in this version. These are consistency and regression checks of the implementation; the independent numerical comparison of `boundaryCross` is done in the development tree, not in O2. CTest only loads the macro (`ctest -R testTrackGeometry`); its checks run when it is executed as above.

Test counts belong to the exact source revision. The row-centre finding is an expected failure, not a passing geometry oracle.

For developers in the canonical **dEdxAI** source tree (`AI/dEdxAI` of the TPC notes), the TrackGeometry tests are `tests/o2reco/test_track_geometry.py` and the same macro in `o2reco/cpp/test/`; the canonical runner `run_tests.sh` runs them and writes the reviewer evidence. Attach its actual output, O2 build status and source revision to the PR/CRR when available. An expected failure for the Mapper row-centre condition is **not** a passing physical validation. The detailed K and row-centre investigations belong in technical review evidence; use method K only with initialized O2 field conditions and appropriate validation.

## Python and AliasDataFrame example

The **optional dEdxAI Python demonstration** calls the C++ TrackGeometry implementation through PyROOT and plots useful TPC geometry observables with AliasDataFrame/dfdraw. These development packages are **not** dependencies of the C++ header or the portable O2 tests.

```python
import importlib
import examples.tracktools_synthetic_5d_demo as demo
importlib.reload(demo)

adfSynthetic = demo.make_synthetic_track_geometry_adf(n_tracks=1000)
adfCounts = demo.make_synthetic_row_counts_adf(adfSynthetic)

sel = ('(input_mode=="5D_full")&(method=="H")&'
       '(state_status==0)&(rows_status==0)&'
       '(observable=="Available")&(stack!="TPC")')

adfCounts.draw(
    "count:dSector85", selection=sel,
    type="scatter", color="qpt", marker="o",
    facet_by=["isPrimary", "stack"], ncols=4,
    auto_title=True, share_y="none"
)
```

![Geometrically available TPC rows versus dSector85, split by TPC stack and primary/secondary truth](docs/figures/trackgeometry_synthetic_5d_available_rows.png)

*Figure — Synthetic TrackGeometry illustration.* The vertical axis `count` is the **number of geometrically Available pad rows**, not observed clusters; the horizontal axis `dSector85` is the **fractional sector coordinate at R = 85 cm** (not an edge distance); colour encodes signed `q/pT` [(GeV/c)⁻¹]. Each column is one TPC stack and the facets separate true origin-produced primaries (`isPrimary=1`) and displaced secondaries (`isPrimary=0`). The example uses H, full 5D input, a synthetic **+5 kG** field, and **1.5 cm guards** on both active-pad edges. It is a **constructed 50/50 mixture** of 500 primaries transported from `(0,0,0)` to reference radii 78–82 cm, and 500 displaced secondaries sampled around reference `x` positions 79, 80, 81, 105, 145 and 195 cm with ±1.5 cm smearing, broad local `y,z` and random signed curvature. Conditioning on a successful *outward* R=85 cm state removes most secondaries starting at larger radii; it is not a realistic detector-production spectrum. The figure illustrates geometry dependence, **not H–L precision, L timing or measured Ncl**.

To investigate those comparisons in Python, keep the same `adfSynthetic` sample and inspect H versus L available-row and length differences in the data; an H-only scatter plot is not a substitute for the L validation benchmark.

---

**Component status.** `TrackGeometry.h` is the implemented component covered above. The K evaluator depends on `Propagator::propagateToR`, whose final step and choice of crossing were corrected together with this version (Boost test `Detectors/Base/test/testPropagateToR.cxx`). The physical pad-row-centre convention and the guard against dead-zone bands that change with radius are planned for the next version. For the exact current revision, test logs and identified follow-up work, consult the associated PR/CRR rather than treating this user manual as a debugging report.
