# MFT alignment

The MFT (forward silicon tracker: 936 ALPIDE chips on 2 × 5 half-disks normal to the beam, at -46 < z < -77 cm) is aligned
with the same GBL + Millepede machinery as the barrel detectors, in the same volume hierarchy and the same Mille output, by a
dedicated forward path ([AlignmentSpecFwd.cxx](../src/AlignmentSpecFwd.cxx)): its tracks are the standalone MFT tracks
(`TrackMFT`, forward model `o2::track::TrackParCovFwd`), never combined with the barrel ones.

```
--track-sources ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF,ITS,MFT --detectors MFT      # MFT only, ITS for the vertex, not aligned
--track-sources ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF,ITS,MFT --detectors ITS,MFT  # ITS (ITS-only tracks) and MFT
```

`MFT` cannot be joined with other detectors in a `--detectors` combination. Cosmics (`cosmic-ext`) are not supported for the MFT.
`--enable-mft-staggering` reads the per-layer MFT clusters, as `--enable-its-staggering` for ITS.

## Implicit ITS

The vertex constraining the MFT tracks is the primary vertex refitted with the ITS tracks of its contributors (`refitPV`, the
same as for the barrel tracks). With `MFT` in `--detectors` the ITS clusters are therefore always loaded and the ITS branch is
built. `--track-sources` is used as given: it must contain `MFT`, `ITS` (the standalone ITS tracks refitted for the vertex) and
the other sources with ITS of the PV contributors (typically `ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF`). Processing data
is fatal if a `--detectors` combination is a subset of the detectors of no `--track-sources` entry, or, with the PV constraint, if
`ITS` is missing. The ITS (barrel) tracks are processed only if `ITS` is in a `--detectors` combination; if it is in none, all
the DOFs of the ITS branch are fixed, whatever `dofConfigJson` frees, since they have no data. The ITS vertex is then the fixed
reference of the MFT telescope and anchors its weak modes (e.g. the shear of the disks proportional to z), which the MFT tracks
alone do not constrain.

## Hierarchy

`MFT` → half `MFT_0/MFT_H_h_h` → half-disk `.../MFT_D_h_d_d` → ladder `.../MFT_L_h_d_l_l` → chip `.../MFT_C_h_d_l_c` (the
alignable entries of `o2::mft::Detector::addAlignableVolumes`, 1229 volumes, the ladder index `l` being the geometry ladder ID).
The chip (`SensorMFT`) is the sensor, its Millepede label carries the chip index of the clusters. The DOFs are those of any volume,
in its local frame: for a chip local `x` and `z` are in the sensor plane (along the rows and the columns) and `y` is normal to it
(≈ global z). Examples of the configuration: [MFT_RB_example.json](MFT_RB_example.json) (half-disks and ladders),
[MFT_RB_all.json](MFT_RB_all.json) (all 6 rigid-body DOFs of every level, from the MFT as a whole to the chips; the hierarchical
mean constraints tie each level to its children, the global MFT motion is anchored by the ITS vertex only).

## Track model and measurements

The measurements and the derivatives use the forward tracking frame of `SensorMFT`, the cyclic permutation
(X, Y, Z)_TRK = (z, x, y)_GLO: the measurement plane is z = const (each cluster at its own z), the measured coordinates are the
global x, y, the track slopes are dx/dz = cos φ / tanλ and dy/dz = sin φ / tanλ. In this frame the rigid-body derivatives and the
leaf-to-root chain of `buildPointGlobals` are those of the barrel. The cluster errors of the dictionary (along the chip rows and
columns) are rotated to the global frame, with the x-y covariance, and `extraClsErrXMFT`, `extraClsErrYMFT` are added.

The track parameters are (x, y, φ, tanλ, q/pt) at a given z; GBL uses (q/pt, φ, tanλ, x, y). The propagation is the helix of
`TrackParFwd` in steps of `maxStepMFT` (cm along z) with Bz of the field map at the middle of each step (a straight line for
|Bz| < 1e-4 kG); the transport jacobians are computed numerically (Ridder, the `ridder*` parameters), without the material. The
material is always taken from TGeo, the material LUT not covering the MFT (`corrType` is ignored); the particle is a pion. The
multiple scattering of a step goes to a thin scatterer on the next point, with the kink variances θ²(1+tan²λ) for φ and
θ²(1+tan²λ)² for tanλ. A step longer than `splitMSStepMinDX` (along z) with a scattering angle above `splitMSThreshold`, and the
step to the last point (which cannot have a scatterer), gets an extra scatterer-only point at the X/X0-weighted mean z of the step
carrying its whole scattering: for the step from the vertex this is the beam pipe.

Track selection: at least `minMFTClsTrack` clusters, full momentum of the reconstructed track ≥ `minPMFT` (ignored at B=0). At B=0
the momentum is that of a pion with pT = `meanPtB0MFT` and rapidity equal to the pseudorapidity of the track,
p = sqrt(pT² + (mT sinh η)²), mT = sqrt(pT² + m²).

KF refit: outward from the reconstructed state at the innermost cluster, then inward from the outermost cluster with the reset
covariance, giving the state at the innermost cluster (`kfInnerPar`), the reference of the GBL trajectory w/o vertex.

## Vertex constraint

The MFT tracks are attached to the vertices by time only (the vertex-track matching), an ambiguous track to several of them; they
are never vertex contributors. A vertex is usable for the MFT tracks if it is so for the barrel ones (`usePVConstraintMinTracks` ITS
tracks in the ITS refit, `PVZCut`). Every MFT track is evaluated against all the usable vertices it is attached to: its inner KF
state is propagated (with the material) to the vertex z and

- the transverse distance at z_v, `dca`, must be ≤ `MFTMaxDCAPV` (cm),
- its chi2 with the covariances of the track and of the vertex projected on the plane z_v, if `MFTMaxDCAChi2PV` > 0, must be ≤ it.

The track is attached to the passing vertex with the smallest chi2 and treated as its contributor; a track compatible with no vertex
is fitted w/o vertex (discarded with `PVContributorsOnly`). The vertex point of an MFT track is its crossing of the plane z = z_v,
measured by the vertex (x, y) with the covariance J Σ_v Jᵀ, J = [[1, 0, -dx/dz], [0, 1, -dy/dz]], the vertex moving the crossing
along the track.

`useMultiTrackPVConstraintMFT` has the modes of `useMultiTrackPVConstraint`, applied to the MFT contributors of a vertex, with
`maxTracksPerMultiTrackPVMFT` in place of `maxTracksPerMultiTrackPV`:

| mode | contributors | other tracks |
|---|---|---|
| 0 | single-track trajectories with the vertex point | w/o vertex |
| 1 | the 1st `maxTracksPerMultiTrackPVMFT` in a composed trajectory, the rest single with the vertex point | w/o vertex |
| 2 | the 1st `maxTracksPerMultiTrackPVMFT` in a composed trajectory, the rest w/o vertex | w/o vertex |
| 3 | the 1st `maxTracksPerMultiTrackPVMFT` in a composed trajectory, nothing else | none (w/o vertex if the vertex is not usable) |
| 4 | all, in composed trajectories of at most `maxTracksPerMultiTrackPVMFT` tracks (round-robin) | w/o vertex |

A composed trajectory needs at least 2 tracks: in modes 1–4 a lone contributor (a group of a single track, e.g. the only MFT
track of the vertex passing the DCA cuts) is fitted as a single track with the vertex point, in mode 3 too.

A composed trajectory has the common vertex position as external parameters (GBL geometric constraint, the kinematic one w/o
field, as for the barrel), the references of its tracks pass (almost) through the vertex (`vtxMultiTrackRefCovScale`). Unlike the
barrel, where the tracks of a composed trajectory define their vertex, the MFT tracks do not determine it: the vertex refitted with
ITS is imposed on these parameters as an external GBL measurement (written to the Mille record). The mean-vertex prior and the
mean-vertex derivatives are not used for the MFT tracks: the MFT is anchored to the vertex as fixed by the ITS refit, also with
`refitVtxFollowsMV`, i.e. the vertex imposed on the MFT tracks does not follow the mean-vertex correction fitted by pede.

The ITS vertex is the same measurement for all the records using it (the single tracks with the vertex point and the composed
trajectories of the vertex). With `scalePVCovMFTWithNUses` (default) its covariance is scaled by their number, for it to count once
per collision.

## Parameters

| `AlignParams.` | default | |
|---|---|---|
| `minMFTClsTrack` | 5 | min number of MFT clusters |
| `minPMFT` | 1 | min full momentum (GeV), ignored at B=0 |
| `meanPtB0MFT` | 0.45 | B=0: pT of the pion defining the momentum |
| `extraClsErrXMFT`, `extraClsErrYMFT` | 0.0003 | extra cluster errors (cm), global x and y |
| `maxStepMFT` | 2 | max propagation step (cm along z) |
| `MFTMaxDCAPV` | 0.1 | max transverse DCA (cm) to the refitted vertex |
| `MFTMaxDCAChi2PV` | -1 | max chi2 of the DCA, ≤0: no cut |
| `useMultiTrackPVConstraintMFT` | 4 | see above |
| `maxTracksPerMultiTrackPVMFT` | 15 | see above |
| `scalePVCovMFTWithNUses` | true | see above |

Shared with the barrel: `usePVConstraintMinTracks`, `PVZCut`, `PVContributorsOnly`, `vtxMultiTrackRefCovScale`, `minGBLPoints`,
`maxChi2Ndf`, `minMS`, `splitMS*`, `ridder*`, `debugTracksFraction`.

## Output and statistics

The MFT trajectories go to the same `mp2data.bin`; the log reports them as `MFT single-track` / `MFT multi-track` GBL summaries.
`ProcessingStats` counts `nMFTTrc` (selected), `nMFTTrcPVSel` (passing the DCA selection), `nMFTPVGBLAcc` (vertices with at least
one successful composed MFT GBL fit, the MFT counterpart of the barrel `nPVGBLAcc`), `nMFTTrcMultiPVAcc`, `nMFTTrcSinglePVAcc`,
`nMFTTrcNoPVAcc` and the points per MFT layer `nMFTLrPoints`. `MilleRes` writes `MFT_alignment.root` (and
`ITS_alignment.root` of the implicit ITS branch, unchanged if ITS is fixed). In the debug tree the MFT tracks follow the forward
convention described in [DebugInfo.md](DebugInfo.md#mft-tracks). In the weak-modes and closure reports the "layer" of an MFT sensor
is its disk.
