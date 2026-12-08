<!-- doxy
\page refDetectorsVertexing DCAFitter
/doxy -->

# DCAFitterN

Templated class to fit the Point of Closest Approach (PCA) of secondary vertex with N prongs. Allows minimization of either absolute or weighted Distances of Closest Approach (DCA) of N tracks to their common PCA.

For every N (prongs) a separate specialization must be instantiated, e.g.
```cpp
using Track = o2::track::TrackParCov;
o2::vertexing::DCAFitterN<2,Track> ft2; // 2-prongs fitter
// or, to set at once some parameters
float bz = 5.;           // field in kGauss
bool useAbsDCA = true;   // use abs. DCA minimizaition instead of default weighted
bool propToDCA = true;   // after fit, create a copy of tracks at the found PCA
o2::vertexing::DCAFitterN<3,Track> ft3(bz, useAbsDCA, propToDCA); // 3-prongs fitter
```
One can also use predefined aliases ``o2::vertexing::DCAFitter2`` and ``o2::vertexing::DCAFitter3``;
The main processing method is
```cpp
o2::vertexing::DCAFitterN<N,Track>::process(const Track& trc1,..., cons Track& trcN);
```

The typical use case is (for e.g. 3-prong fitter):
```cpp
using Vec3D    =  ROOT::Math::SVector<double,3>; // this is a type of the fitted vertex
o2::vertexing::DCAFitter3 ft;
ft.setBz(5.0);
ft.setPropagateToPCA(true); // After finding the vertex, propagate tracks to the DCA. This is default anyway
ft.setMaxR(200);            // do not consider V0 seeds with 2D circles crossing above this R. This is default anyway
ft.setMaxDZIni(4);          // do not consider V0 seeds with tracks Z-distance exceeding this. This is default anyway
ft.setMaxDXYIni(4);         // do not consider V0 seeds with tracks XY-distance exceeding this. This is default anyway
ft.setMinParamChange(1e-3); // stop iterations if max correction is below this value. This is default anyway
ft.setMinRelChi2Change(0.9);// stop iterations if chi2 improves by less that this factor
ft.setMaxChi2(10);          // discard vertices with chi2/Nprongs (or sum{DCAi^2}/Nprongs for abs. distance minimization)

Track tr0,tr1,tr2;                  // decide candidate tracks
int nc = ft.process(tr0,tr1,tr2);   // one can have up to 2 candidates, though the 2nd (if any) will have worse quality
if (nc) {
   Vec3D vtx = ft.getPCACandidate(); // same as ft.getPCACandidate(0);
   LOG(info) << "found vertex " << vtx[0] << ' ' << vtx[1] << ' ' << vtx[2];
   // access the track's X parameters at PCA
   for (int i=0;i<3;i++) {
    LOG(info) << "Track " << i << " at PCA for X = " << ft.getTrackX(i);
   }
   // access directly the tracks propagated to the DCA
   for (int i=0;i<3;i++) {
     const auto& track = ft.getTrack(i);
     track.print();
   }
}
```

By default the propagation is done with bZ provided by the user and w/o material corrections applied.
One can request the propagation with full local field and/or material corrections by setting
```
ft.setUsePropagator(true); // use must take care of initialization of the propagator (loading geometry and magnetic field)
ft.setMatCorrType(o2::base::Propagator::MatCorrType::USEMatCorrLUT); // of USEMatCorrTGeo
```

Note that if material correction is not default USEMatCorrNone, then the propagator will be used even if not requested (hence must be initialized by the user).

To get the most precise results one can request `ft.setRefitWithMatCorr(true)`: in this case when `propagateTracksToVertex()` is called, the tracks will be propagated
to the V0 with requested material corrections, one new V0 minimization will be done and only after that the final propagation to final V0 position will be done.
Since this is CPU consiming, it is reccomended to disable propagation to V0 by default (`ft.setPropagateToPCA(false)`) and call separately `ft.propagateTracksToVertex()`
after preliminary checks on the V0 candidate.
This refit uses the collinear mode and the `maxChi2` cut of the `process` call which found the candidate, even if they were changed
after it, and it does not apply the seeding cut `maxDZIni` on the prongs Z difference.

By default the final V0 position is defined as
1) With `useAbsDCA = true`: simple average of tracks position propagated to respective `X_dca` parameters and rotated to the lab. frame.
2) With `useAbsDCA = false`: weighted (by tracks covariances) average of tracks position propagated to respective `X_dca` parameters and rotated to the lab. frame.

Extra method `setWeightedFinalPCA(bool)` is provided for the "mixed" mode: if `setWeightedFinalPCA(true)` is set with `useAbsDCA = true` before the `process` call, the minimization will be done neglecting the track covariances,
but the final V0 position will be calculated using weighted average. One can also recalculate the V0 position by the weighted average method by calling explicitly
`ft.recalculatePCAWithErrors(int icand=0)`, w/o prior call of `setWeightedFinalPCA(true)`: this will update the position returned by the `getPCACandidate(int cand = 0)`.

The covariance matrix of the V0 position is calculated as an inverted sum of tracks inversed covariances at respective `X_dca` points.

See ``O2/Common/DCAFitter/test/testDCAFitterN.cxx`` for more extended example.
Currently only 2 and 3 prongs permitted, thought this can be changed by modifying ``DCAFitterN::NMax`` constant.

## Collinear prongs: decay of a massless parent

For the decay of a massless parent (e.g. photon conversion) the prongs are collinear at the decay point. The DCA alone
constrains the vertex position along the flight direction only weakly (the error scales as 1/opening angle). The fitter
provides several treatments, selected with `ft.setCollinearMode(mode)` (an `int` overload is provided for configurable parameters,
values outside the `CollinearMode` range fall back to `CollinearSeed`):

| mode | description |
|---|---|
| `CollinearOff` | standard fit (default) |
| `CollinearSeed` | standard fit, seeded at the tangency point of the prong circles; same as `ft.setCollinear(true)` |
| `CollinearPenalty` | `CollinearSeed` + the chi2 penalty `w_phi*dPhi^2 + w_tgl*dTgl^2` on the difference of the prong directions at their PCA |
| `CollinearConstrained` | fit of the vertex with both prongs constrained to have the same position and direction at the vertex |
| `CollinearConstrainedOpt` | `CollinearConstrained` + a final line search of the vertex position along the flight maximizing the likelihood |

In the `SVertexer` (and the `SVStudy`, `TrackMCStudy`, `MatchITSTPCQC` users) the mode applied to the TPC-only photon candidates
(`svertexer.mTPCTrackPhotonTune=true`) is set by `svertexer.mCollinearType`: 1 = `CollinearSeed` (default, legacy), 2 = `CollinearPenalty`,
3 = `CollinearConstrained`, 4 = `CollinearConstrainedOpt`; with `mTPCTrackPhotonTune` set, other values give a fatal error.
With `CollinearConstrained(Opt)` the V0
momentum (and the cuts using it) is that of the neutral parent of the constrained fit, the mass hypotheses use the prongs momenta.
The chi2 cut for these candidates is `svertexer.mTPCTrackMaxChi2`, except for `CollinearConstrained(Opt)`, whose weighted chi2 (ndf=3)
is cut at `svertexer.mCollinearMaxChi2`. This chi2 is meaningful only with the material corrections (`svertexer.matCorr`,
`usePropagator`, `refitWithMatCorr`): without them the covariances of the TPC-only prongs at the conversion point miss the
multiple scattering and the chi2 is typically ~30 times larger.

`CollinearPenalty` and `CollinearConstrained(Opt)` are defined for 2 prongs only (for N>2 they act as `CollinearSeed`).
Both use the fact that in the solenoidal field the directions of opposite-charge prongs change in opposite senses along the
path, `dsnp/dX = curvature`: requiring the same direction fixes the vertex position along the flight direction.

`CollinearPenalty`: the weights are `w_phi = 1/(sig2_phi0 + sig2_phi1)` and `w_tgl = 1/(sig2_tgl0 + sig2_tgl1)` from the prong
covariances at the seed (with the abs. DCA minimization the penalty is scaled by the mean position variance to the units of
that chi2). The vertex covariance `calcPCACovMatrix` includes the information along the common direction brought by the penalty;
it is built from the slope-driven track information also when `setOldMode(true)` is set.

`CollinearConstrained` (only the weighted minimization is used, `setUseAbsDCA` has no effect): both prongs are rotated to a common
frame (the parent azimuth at the seed) and propagated to a common X. The fit parameters are the vertex X offset, the common
`y, z, snp, tgl` and the individual `q/pT` of both prongs; with 10 measured parameters this gives `ndf = 3`. It is solved by
Gauss-Newton iterations, using the full prong covariances (including e.g. the snp-q/pT correlations). The prongs must have
opposite charges and the field must be non-zero, otherwise the candidate is rejected with the `FailCollinear` status. Then:
- `getPCACandidate` and `calcPCACovMatrix` return the fitted vertex and its full covariance;
- `createParentTrackParCov` (`createParentTrackPar`) returns the neutral parent with the fitted direction and `1/pT = 1/(pT0+pT1)`,
  with the covariance from the constrained fit, i.e. including the position-direction correlations;
- `getTrack(i)` still returns the unconstrained prongs propagated to the vertex;
- with the propagator or material corrections enabled, the prongs are propagated with them at every iteration, restarting from the
  original tracks;
- as in other modes, `getChi2AtPCACandidate` returns chi2/NProngs.

`CollinearConstrainedOpt`: the Gauss-Newton solution is the stationary point of the chi2 with the prong covariances frozen at the
vertex, while these covariances depend on the vertex X (they grow when the prongs are extrapolated inward, and include the
multiple scattering of the material crossed). After the `CollinearConstrained` fit, the vertex X is moved to the minimum of
`-2 ln L(X) = d^T S^-1 d + ln det S`, with `d` the difference of the prongs `y, z, snp, tgl` at X and `S` the sum of their 4x4
covariances (the `q/pT` marginalized), which is the constrained-fit chi2 minimized over the other 6 parameters plus the
normalization term. Without the `ln det S` term the minimum is biased inward. The search is done on a grid (step 0.25 cm) within
+-3 cm of the Gauss-Newton vertex, the window being re-centred at its edge (up to 3 times) when the minimum is found there, then
refined by a parabola. With material corrections (`setMatCorrType`, CPU only) the original prongs are stepped inward over the
window in their own frames with the material corrections and the const. Bz (no 3D field query, also with `setUsePropagator(true)`),
then rotated and moved analytically to each X of the common frame, so that `S(X)` includes the multiple scattering of the material
between X and the measurements. Otherwise, or if the window goes beyond the starting point of the original prongs, the prongs are
moved analytically (const. Bz) from the Gauss-Newton vertex. These settings are changed by `setCollinearOptParams(halfWin, step, maxRecentre)`. The parameters at the
new X are those of the constrained fit with the X offset fixed to 0, with the full covariance (keeping the X uncertainty).
On MC TPC-only conversions (TGeo material corrections) sigma68 of `R - R_MC` w.r.t. `CollinearConstrained` is reduced by ~14% at
R = 45-55 cm, ~23% at 55-70 cm (~28% with the extra z error of the TPC-only prongs) and ~8% at 70-90 cm, with no significant change
below 45 cm. The CPU time of the fit increases by ~30% (~70% with `refitWithMatCorr`, which repeats the line search).

`getCollinearModeUsed()` returns the mode with which the candidates of the last `process` call were fitted (for N>2 `CollinearPenalty`
and `CollinearConstrained(Opt)` are reported as `CollinearSeed`); the modes `>= CollinearConstrained` provide the constrained parent. Unlike `getCollinearMode()` it is not affected by `setCollinearMode` calls
made after `process`, e.g. when the mode is enabled only for a given `process` call, as in the `SVertexer`.

## Error handling

It may happen that the track propagation to the the proximity of the PCA fails at the various stage of the fit. In this case the fit is abandoned and the failure flag is set, it can be checked using
isPropagationFailure(int cand = 0)` method.

Also, due to the linearization errors the covariance matrix of the track propagated to some point may become non-positive defined.
In this case the relevant correlation coefficient of the cov.matrix is redefined to cure the position part of the cov.matrix and further program flow depends on the user settings for `DCAFitterN::setBadCovPolicy(v)`:

`DCAFitterN::setBadCovPolicy(DCAFitterN::Discard);` : abandon fit (default)

`DCAFitterN::setBadCovPolicy(DCAFitterN::Override);` : continue fit with overridden cov.matrix

`DCAFitterN::setBadCovPolicy(DCAFitterN::OverrideAnFlag);` continue fit with overridden cov.matrix but set the propagation failure flag (can be checked using the same `isPropagationFailure(int cand = 0)` method).

## Fit status
The fitter provides a fit status for each candidate, which can be retrieved using:
```
FitStatus status = ft.getFitStatus(int cand = 0);
```
The possible values are:
```
enum FitStatus : uint8_t {    // part of the DCAFitterN class
     None,                    // no status set (should not be possible!)

     /* Good Conditions */
     Converged, // fit converged
     MaxIter,   // max iterations reached before fit convergence (can still be a good vertex)

     /* Error Conditions */
     NoCrossing,      // no reasonable crossing was found
     RejRadius,       // radius of crossing was not acceptable
     RejTrackX,       // one candidate track x was below the minimum required radius
     RejTrackRoughZ,  // rejected by rough cut on tracks Z difference
     RejChi2Max,      // rejected by maximum chi2 cut
     FailProp,        // propagation of at least prong to PCA failed
     FailInvCov,      // inversion of cov.-matrix failed
     FailInvWeight,   // inversion of Ti weight matrix failed
     FailInv2ndDeriv, // inversion of 2nd derivatives failed
     FailCorrTracks,  // correction of tracks to updated x failed
     FailCloserAlt,   // alternative PCA is closer
     FailCollinear,   // collinear-constrained fit is not applicable (e.g. same-sign prongs or no field) or failed
};
```
This is allows to track where candiate fit was abondended.
```
int nc = ft.process(tr0,tr1,tr2);
auto status = ft.getFitStatus();
if (nc) {
     // status can either be FitStatus::Converged or FitStatus::MaxIter
}
// status can be on of the error conditions
```
A more thorough example is given in `testDCAFitterN.cxx`.
