# TrackMCStudy output (`trackMCStudy.root`)

The `TrackMCStudy` workflow (`src/TrackMCStudy.cxx`, types in `include/GlobalTrackingStudy/TrackMCStudyTypes.h`,
options in `TrackMCStudyConfig.h`, prefix `trmcconf`) writes the trees below into `trackMCStudy.root`.
All objects live in namespace `o2::trackstudy` unless stated otherwise.

| Tree | One entry per | Needs |
|---|---|---|
| `tracks` | selected charged MC track | always |
| `dec<PDG>` | MC decay of a watched particle | `trmcconf.decayPDG` list (default 310, 3122, 411, 421, 3312, 3334) |
| `mcVtxTree` | MC collision (digitization-context event) | always |
| `clres` | TPC cluster with a usable MC reference | `trmcconf.minTPCRefsToExtractClRes > 0` |
| `itsTree` | well-reconstructed ITS track | `trmcconf.storeITSInfo` (default true) |

## 1. `tracks`

Branch `tr` of type `TrackFamily` (written once per entry of `mSelMCTracks`).
A **family** is the complete record of one selected MC track: its MC truth plus every reconstructed track
that carries its label. Everything else in the output refers to families.

### Which MC tracks get a family

* MC scan: charged, passing `acceptMCCharged` (`minPtMC`, `maxTglMC`, `maxRMC`, `maxPosTglMC`; with
  `requireITSorTPCTrackRefs` it must also have ITS or TPC track references). Daughters of watched decays are
  added through the same function, so they are guaranteed to be present.
* Reconstruction stage: a reconstructed track with a valid MC label whose MC particle was not selected before
  is passed through `acceptMCCharged` and added if it passes. Such families have `mcTrackInfo` flag
  `AddedAtRecStage` set.
* Families with an empty `recTracks` are still written (an unreconstructed MC track is the denominator of any
  efficiency).

### `TrackFamily` content and how the parts relate

```
TrackFamily
 ├─ mcTrackInfo (MCTrackInfo)   MC truth + MC-derived detector response
 ├─ recTracks   (vector<RecTrack>)   all reconstructed tracks with this label, grouped by type
 │     [ ITS-TPC group | ITS-standalone | TPC-standalone | others ]
 ├─ entITSTPC/nEntITSTPC, entITS/nEntITS, entTPC/nEntTPC   -> index ranges inside recTracks
 ├─ entITSFound                 -> index of the ITS track whose own label equals this MC track
 ├─ trackITSProp, trackTPCProp  standalone ITS and TPC tracks propagated to the ITS-TPC matching reference X
 └─ tpcT0                       TPC time0 of the first TPC contributor
```

**`mcTrackInfo` (`MCTrackInfo`)**

* Truth: `label`, `pdg`, `pdgParent` (signed PDG of the MC mother, 0 if none), `track` (`TrackPar` built at the
  MC start vertex), flags (`Primary`, `AddedAtRecStage`).
* Decay bookkeeping: `parentDecID` (index of the decay type in `decayPDG`) and `parentEntry` (entry in that
  decay's list) are set if the track is a charged prong of a watched decay, else -1. This is the link from a
  family to the `dec<PDG>` trees: the entry number in the tree equals `parentEntry` (up to decays dropped by
  the consistency check, see section 2).
* Event info: `bcInTF` (collision BC wrt TF start), `occTPC` and `occITS` (TPC cluster / ITS cluster occupancy
  for that collision), `occTPCV` (TPC occupancy profile over the drift time starting at the collision).
* MC-cluster counters (from the cluster MC labels, independent of any tracking):
  * ITS: `nITSCl`, `pattITSCl` (bit i = cluster on layer i). Helpers: `getNITSClusCont()` (longest run of
    consecutive layers), `getNITSClusForAB()` (consecutive layers from layer 6 down, as seen by the ITS-TPC
    afterburner), `getLowestITSLayer()`, `getHighestITSLayer()`.
  * TPC: `nTPCCl`, `nTPCClASide` (sector < 18), `nTPCClShared` (cluster with more than one valid label),
    `minTPCRow`/`maxTPCRow` and their sectors `minTPCRowSect`/`maxTPCRowSect`, `nUsedPadRows`,
    `maxTPCRowInner` (highest row in the sector of the lowest row).
* `trackRefsTPC`: the MC TPC track references (only with `storeTPCTrackRefs`).

**`recTracks` (`RecTrack`)**: one element per reconstructed track found with this label.

* Collection: loop over the tracks attached to every primary vertex (including the unassigned slot) from the
  global sources that contain ITS or TPC, with `minPt`, `maxTgl` cuts. A track attached to several vertices
  is stored once (first vertex), so `pvID` is the first vertex it was seen with.
* Extra entries added by the loop, so that the family always contains the pieces of its global tracks:
  * for a global track (ITS-TPC, ITS-TPC-TRD, ... TPC-TOF, ...) its standalone ITS and TPC contributors are
    appended as separate `RecTrack` entries if not yet present (their `pvID`/`pvLabel` are copied);
  * if the ITS part of an ITS-TPC track carries a **different** MC label, that standalone ITS track is
    appended to the family of its own MC label (the mismatch is thereby visible from both sides). Such an
    appended entry has no `pvID` (-1).
* Ordering (this defines `entITSTPC`, `entITS`, `entTPC`): group 0 = tracks with both ITS and TPC in their
  GID (ITS-TPC, ITS-TPC-TRD, ITS-TPC-TOF, ...), group 1 = standalone ITS, group 2 = standalone TPC, group 3 = the rest. Within a group, sorted by decreasing GID source
  (the more complete global tracks first). `entX` is the first index of the group, `nEntX` its size; a group
  with `nEntX == 0` has `entX == -1`. `getTrackWithITSTPC(i)`, `getTrackWithITS(i)`, `getTrackWithTPC(i)`
  return the i-th element of each group (a dummy track if absent).
* `entITSFound`: index (in group 1) of the first standalone ITS track whose own ITS label equals the family's
  label. Because standalone ITS contributors of global tracks are appended as group-1 entries (see above), it is
  set even if that ITS track was matched to the TPC track of another particle: it answers "did the ITS tracker
  find this MC track", independently of the matching.
* Per-`RecTrack` content:
  * `gid` (`VtxTrackIndex`, raw GID incl. ambiguity/PV-contributor flags, **same raw value that the
    SVertexer uses**), `track` (`TrackParCov`), `ts` (time and error; for standalone ITS, ROF bracket mean and
    width), `pvID` (index of the attached primary vertex, -1 if unassigned), `pvLabel` (MC event label of that
    vertex, to be compared with the track's own `label.getEventID()` for PV-association correctness);
  * ITS: `nClITS`, `pattITS` (layer pattern; bit 7 flags an ITS-AB tracklet);
  * TPC: `nClTPC`, `nClTPCShared`, `lowestPadRow`, `rowMaxTPC`, `rowCountTPC` (number of distinct rows),
    `padFromEdge` (distance of the innermost cluster from the pad-row edge);
  * `flags`: `FakeITS`, `FakeTPC`, `FakeTRD`, `FakeTOF`, `FakeITSTPC`, `FakeITSTPCTRD`, `FakeGLO` (the
    label of the corresponding part / the whole global track is fake, i.e. disagrees with the family's MC
    track), `HASACSides` (TPC track has clusters on both sides, effectively constrained).
* `trackITSProp` / `trackTPCProp`: filled only if the family has both standalone ITS and TPC tracks
  (`nEntITS > 0 && nEntTPC > 0`, taken from `getTrackWithITS()`/`getTrackWithTPC()`), propagated to the
  ITS-TPC matching reference X (`MatchTPCITSParams::XMatchingRef`). Invalidated otherwise. Together they allow
  studying the ITS-TPC matching quality independently of the matcher decision.

### Typical selections

* ITS-TPC efficiency: `nEntITSTPC > 0` over all families passing MC cuts (use `mcTrackInfo.nITSCl`,
  `nTPCCl`, `maxTPCRow - minTPCRow`).
* ITS-TPC fake matches: `recTracks[entITSTPC].flags & FakeITSTPC`; clones: `nEntITSTPC > 1`.
* "ITS and TPC found but not matched": `nEntITS > 0 && nEntTPC > 0 && nEntITSTPC == 0`.

## 2. `dec<PDG>` (e.g. `dec310`, `dec3122`, `dec3312`, ...)

One tree per PDG code in `trmcconf.decayPDG`; the PDG in the name is positive, while the particle charge
conjugate is stored in the same tree (sign in `pdgPar`). One entry = one MC decay of the watched particle that
was registered at the MC scan. The entry is written whether or not anything was reconstructed.

### Purpose: analysis of V0s whose prongs exist but the secondary vertex was not found

The trees record, for every MC decay, the prongs as full `TrackFamily` objects (see section 1), the matched
reconstructed V0/cascade if the SVertexer found it, and a refit of the matched object. For decays where the
prongs were reconstructed but `found == -1`, the question is **why the SVertexer did not make a V0 of them**.
This is what the new SVertexer pool-rejection records answer.

#### SVertexer pool-rejection records

Commit `459eabdcea1b0df15880e7c4e653bb2d77833a8a` ("SVertexer records pools entry rejections") lets the
SVertexer record, for every track that was considered but **did not enter the positive/negative seed pools**
used for V0 pairing, the reason(s) why.

* **Compile-time switch**: the recording is compiled in only if `_FILL_SV_POOL_REJECTIONS_` is defined in
  `Detectors/Vertexing/include/DetectorsVertexing/SVertexer.h` (currently the line
  `// #define _FILL_SV_POOL_REJECTIONS_` is commented out). Without it `flagPoolRejection()` is empty, the map
  stays empty, and the output branch is present but has empty vectors. Rebuild the SVertexer (and everything
  depending on the header) after enabling it.
* **Where it is written**: `SecondaryVertexingSpec` publishes `GLO/SVREJPOOL` and the secondary-vertex writer
  stores it as branch `PoolRejections` (`std::vector<o2::dataformats::PoolRejRecord>`) of tree `o2sim` in
  `o2_secondary_vertex.root`. The reader republishes it (empty if the branch is absent in older files).
* **Record** `o2::dataformats::PoolRejRecord` (DataFormats/Reconstruction, `DecayNBodyIndex.h`):

  | Member | Meaning |
  |---|---|
  | `gid` | `GlobalTrackID` of the track, raw value including the ambiguity / PV-contributor flags |
  | `vtID` | primary vertex ID for which the track was considered by the SVertexer |
  | `rej` | bit mask, bit `i` set = rejected for reason `SVertexer::PoolRejection` `i` (several bits possible) |

* **Rejection reasons** (`SVertexer::PoolRejection`, bit = `0x1 << reason`):

  | Bit | Name | Reason |
  |---|---|---|
  | 0 | `RejTPCExcluded` | TPC-only tracks excluded by `mExcludeTPCtracks` |
  | 1 | `RejTPCMaxX` | TPC track X larger than `mTPCTrackMaxX` |
  | 2 | `RejTPCTimeCorr` | `correctTPCTrack` failed for the clone of an unconstrained TPC track |
  | 3 | `RejTPCPhotonNCls` | photon tune: too few TPC clusters |
  | 4 | `RejTPCPhotonDPV` | photon tune: Z too far from the vertex |
  | 5 | `RejTPCPhotonRD2` | photon tune: circle too far from the beam line |
  | 6 | `RejPVContributor` | PV contributor while `maxPVContributors < 1` |
  | 7 | `RejMinDCAToPV` | `|DCA|` to the mean vertex below `minDCAToPV` (and not a heavy ionizing particle) |
  | 8 | `RejShortITSOnly` | short ITS-only track (`mITSSAminNclu`, `mRejectITSonlyOBtrack`) |

  Only these cuts are recorded here. A track that is **absent** from the pool records but did not enter a V0
  was rejected later, in the pairing (`checkV0`: DCA-fitter failure, cos(PA), mass window, radius, ...).
  Those pair-level rejections are recorded separately, see "SVertexer V0 pair-rejection records" below.
* **Vector to map**: the vector is a flat list (one record per (track, vertex) written from the SVertexer's
  `unordered_map`). The just-added `PoolRejRecord::vector2map(const std::vector<PoolRejRecord>&)` converts it
  back into the `unordered_map<uint64_t, uint16_t>` keyed by
  `PoolRejRecord::getPoolRejectionKey(gid, vtID) = (uint64_t(vtID) << 32) | gid.getRaw()` with the reason mask
  as value (records with the same key are OR-ed). `PoolRejRecord::rejectionKey2GidIv(key)` is the inverse
  (returns `{GlobalTrackID, vertexID}`). These helpers were moved from `SVertexer` into `PoolRejRecord` so that
  analysis code does not need the Vertexing library.

#### SVertexer V0 pair-rejection records

Commit "SVertexer: optionally record track pool and V0 pair rejections" extends the same mechanism to the
pairing stage: `SVertexer::checkV0` records why a (positive, negative) pool-track pair did not give a V0.

* **Same compile-time switch** `_FILL_SV_POOL_REJECTIONS_`; without it nothing is recorded and the output
  vectors are empty.
* **MC only, and only for likely sibling pairs**: a pair is evaluated only if `mUseMC` and the MC labels of the
  two prongs have the same event ID and source ID and track IDs differing by exactly 1 (daughters of one MC
  particle get consecutive track IDs). Unrelated tracks with adjacent IDs also qualify, and the label fake
  flag is ignored. Pairs which do not satisfy this are never recorded.
* **Where it is written**: `SecondaryVertexingSpec` publishes `GLO/SVREJV0`; the writer stores it as branch
  `V0Rejections` (`std::vector<o2::dataformats::V0RejRecord>`) of tree `o2sim` in `o2_secondary_vertex.root`.
  The reader republishes it, empty if the branch is absent.
* **Record** `o2::dataformats::V0RejRecord` (`DecayNBodyIndex.h`):

  | Member | Meaning |
  |---|---|
  | `gidP` | `GlobalTrackID` of the positive prong, raw value including the flags |
  | `gidN` | `GlobalTrackID` of the negative prong, raw value including the flags |
  | `rej` | `uint32_t` bit mask, bit `i` = `SVertexer::V0Rejection` `i` (several bits possible) |

* **Reasons** (`SVertexer::V0Rejection`, bit = `V0RejBit(reason) = 0x1 << reason`). Bit 0 is not a rejection:

  | Bit | Name | Reason |
  |---|---|---|
  | 0 | `V0Checked` | the pair was evaluated in `checkV0` (set for every checked sibling pair, rejected or not) |
  | 1 | `V0RejTgl` | photon tune: `|tgl(P) - tgl(N)|` too large |
  | 2 | `V0RejD2R` | photon tune: circles distance vs sum of radii |
  | 3 | `V0RejDR` | photon tune: conversion point too far |
  | 4 | `V0RejDCAFitter` | DCAFitter found no candidate |
  | 5 | `V0RejMinR2ToMeanVertex` | V0 too close to the beam line |
  | 6 | `V0RejCausality` | causality cuts wrt the innermost points of the prongs |
  | 7 | `V0RejPropagation` | propagation of the prongs to the V0 failed |
  | 8 | `V0RejPt2` | V0 pT cut |
  | 9 | `V0RejTgLambda` | V0 tgLambda cut |
  | 10 | `V0RejHypothesis` | no V0 mass hypothesis satisfied (and the pair is not needed for a cascade / 3-body) |
  | 11 | `V0RejCascDCAXY` | looser DCAXY / cosPAXY wrt mean vertex for cascade-V0 candidates failed |
  | 12 | `V0RejDCAXY` | DCAXY / cosPAXY wrt mean vertex |
  | 13 | `V0RejCosPA` | **[PV]** cosPA wrt PV: no compatible vertex passed, or the cascade-only V0 cut failed |
  | 14 | `V0RejCosPACascV0` | **[PV]** cosPA wrt PV below `minCosPACascV0` for a candidate usable only as 3-body / cascade |
  | 15 | `V0RejNotUsedAsCascV0` | V0 accepted only as a cascade-V0 candidate but no cascade used it |

  Reasons marked **[PV]** are recorded only if the MC event label of at least one vertex compatible with the
  pair coincides with the event label of the prongs; otherwise a wrong-vertex association would be reported as a
  physics rejection. The mean-vertex cuts (bits 5, 11, 12) are not gated this way.
* **Deferred reasons**: rejections which depend on later checks (the cascade and 3-body candidate paths, bits
  11, 14, 15) are recorded only if the pair is finally rejected. A pair that was accepted as a V0 has only
  `V0Checked` (plus possibly bit 15 if it served only as a cascade V0 and no cascade used it).
* **Interpretation of `rej`**: `rej == 0` for a sibling pair of `found < 0` means that `checkV0` never evaluated
  it (a prong missing in the pools, see pool records, or the pair was never formed, e.g. time compatibility or
  `maxPVContributors` cut in `process`, which is not recorded). `rej == 1` (only `V0Checked`) means the pair
  was evaluated and passed without a recorded rejection reason, i.e. it should have produced a V0.
* **Vector to map**: `V0RejRecord::vector2map(const std::vector<V0RejRecord>&)` builds an
  `unordered_map<uint64_t, uint32_t>` keyed by
  `V0RejRecord::getV0RejectionKey(gidP, gidN) = (uint64_t(gidN.getRaw()) << 32) | gidP.getRaw()`; records with
  the same key are OR-ed. `V0RejRecord::rejectionKey2GidPN(key)` is the inverse (returns `{gidP, gidN}`).
  The SVertexer may evaluate the same GID pair several times (e.g. clones of a TPC track for different
  vertices); the bits of all evaluations are OR-ed.
* **Caveat**: bits were renumbered when `V0Checked` was inserted as bit 0; files written with an older build of
  this branch decode wrongly.

#### How to use it with the `dec<PDG>` trees

`TrackMCStudy` does **not** read `PoolRejections` itself; the join is done offline. The `dec` trees carry the
two quantities that form the key: for each prong family `prod[i]`, take a `RecTrack` from the ITS-TPC group
(or whichever global track the SVertexer used) and form
`key = PoolRejRecord::getPoolRejectionKey(rec.gid, rec.pvID)`; look it up in the map built from the
`PoolRejections` branch of the same TF (`o2_secondary_vertex.root`; you must match TFs yourself, `trackMCStudy.root` has no TF index). Interpretation for a decay with `found < 0`:

1. All prongs have a reconstructed global track, none of them is in the rejection map: both prongs entered
   the pools, the loss happened in the pair finding/fit/cuts. Compare against `sv` of a refit of the true pair
   if needed (the V0 can be refit offline from the prong `TrackParCov`).
2. A prong has a rejection record: the bits say which pool cut removed it (e.g. bit 7 `RejMinDCAToPV` for
   short-lived or low-DCA prongs, bit 8 for short ITS-only tracks).
3. A prong has no global track in `recTracks` (`nEntITSTPC == 0`, ...): the loss is in tracking/matching, not
   in the SVertexer.
4. Both prongs entered the pools (case 1): look up
   `key = V0RejRecord::getV0RejectionKey(gidP, gidN)` (positive / negative prong `RecTrack.gid`) in the map
   built from `V0Rejections`. Missing key: the pair was not evaluated by `checkV0`. Bit 0 set: evaluated, and
   the other bits give the cut(s) which removed it.

Caveats: (a) the key uses the raw GID *with flags*, so use the `RecTrack.gid` of the global track as stored in
`recTracks`, not a standalone contributor; (b) a track attached to several vertices is stored once in the
family (with its first `pvID`), while the SVertexer processes it once per vertex, so the key for other
vertices must be built by hand; (c) tracks of the unassigned slot are not considered by the SVertexer and have
no records; (d) for an ambiguous track rejected by `acceptTrack` the SVertexer remembers the rejection and
does not record it again for later vertices.

### Branches

| Branch | Type | Content |
|---|---|---|
| `pdgPar` | int | signed PDG code of the MC parent |
| `trPar` | `TrackPar` | MC parent kinematics at its production vertex (not at the decay point) |
| `prod` | `vector<TrackFamily>` | one family per **charged** prong, exactly the objects of the `tracks` tree (including `recTracks`, `flags`, MC cluster counters, ...) |
| `found` | int | index of the reconstructed V0 whose prongs all come from this MC decay (-1 if none). For a cascade this is the V0 index of the neutral sub-decay |
| `sv` | `o2::dataformats::V0` | the V0 `found` refitted with the study's DCA fitter; invalid if `found < 0` or refit failed |
| `pdgMother` | int | PDG of the mother decay if this decay is a sub-decay (e.g. 3312 for a Λ from Ξ), else 0 |
| `pdgSub` | int | PDG of the neutral daughter if it also decays in the watched list (e.g. Λ from Ξ/Ω), else 0 |
| `trSub` | `TrackPar` | MC kinematics of that neutral daughter at its production vertex; default-constructed if none |
| `prodSub` | `vector<TrackFamily>` | families of the charged prongs of the sub-decay; empty if none |
| `foundSub` | int | reconstructed V0 matched to the sub-decay, -1 if none |
| `svSub` | `V0` | the sub-decay V0 (for a cascade: the V0 refitted together with the cascade); invalid if absent |
| `foundCasc` | int | index of the reconstructed cascade matched to this decay, -1 if none |
| `casc` | `o2::dataformats::Cascade` | the cascade refitted from `svSub` and the bachelor; invalid if absent |

Relation to the other trees:

* Every element of `prod` and `prodSub` is the same `TrackFamily` that appears in `tracks`; its
  `mcTrackInfo.parentDecID` / `parentEntry` point back to this tree and entry, and `mcTrackInfo.pdgParent`
  equals `pdgPar` (or the sub-decay's PDG for `prodSub`).
* For Ξ/Ω: `trPar` = cascade, `trSub` = Λ, `prod` = bachelor, `prodSub` = proton and pion of the Λ.
  A Λ produced by a Ξ also appears as its own entry in `dec3122` (with `pdgMother` != 0).
* Matching rule: a V0 is "found" if every prong's MC label belongs to the same registered decay (same
  `parentDecID` and `parentEntry`). A cascade is "found" if its bachelor belongs to the mother decay and both
  V0 prongs belong to its registered sub-decay.
* A decay is not written if its prong-pool range is inconsistent (a prong's `pdgParent` differs from `pdgPar`).
  This is a bookkeeping check (an error is logged) and should never trigger.
* Decay selection: all charged prongs must pass `acceptMCCharged`; a neutral prong is allowed only if its
  decay is itself in the watched list, and only one neutral prong is allowed.

## 3. `mcVtxTree`

Branch `mcVtx` of type `MCVertex`, one entry per MC event of the digitization context (all MC collisions of the
TF, reconstructed or not), written at the end of the TF processing.

| Member | Content |
|---|---|
| `pos` | MC vertex position (x, y, z) |
| `ts` | collision time in µs wrt the TF start |
| `ID` | index of the MC event in the TF (equals `label.getEventID()` of its tracks) |
| `nTrackSel` | selected charged primary MC tracks of this event (the `tracks` tree families with `Primary`) |
| `nTrackSel100` | same with pT > 100 MeV |
| `nTrackSelRCBL0` | selected tracks reconstructable by ITS: cluster on layer 0 and at least 4 consecutive ITS layers |
| `nTrackSelRCBL0P` | same, primaries only |
| `nTrackSelRCBL1` | RCBL0 and TPC row span `maxTPCRow - minTPCRow >= nMinTPCRowSpan` (reconstructable in ITS and TPC) |
| `nTrackSelRCBL1P` | same, primaries only |
| `nTrackRecRCBL0` | RCBL0 tracks for which a standalone ITS track with the right label exists (`entITSFound >= 0`) |
| `nTrackRecRCBL1` | RCBL1 tracks that have an ITS-TPC track (`entITSTPC >= 0`) |
| `recVtx` | `vector<RecPV>`: reconstructed primary vertices whose MC label is this event, sorted by decreasing number of contributors. `RecPV` = `PrimaryVertex pv` + `MCEventLabel mcEvLbl` (label with purity/weight) + `int id` (index of the vertex in the TF primary-vertex array, i.e. the vertex ID used by the SVertexer rejection key; -1 in files produced before `RecPV` version 2; the vector is sorted by contributors, so `id` is not the position in it). Several entries mean split vertices, none means unreconstructed |
| `occTPCV` | TPC cluster-occupancy profile in `nOccBinsDrift` consecutive windows (each `nTBPerOccBin` TPC time bins) starting at the collision time |

Used for vertexing efficiency / purity vs. multiplicity (`nTrackSel*`), and for normalizing track efficiencies:
`nTrackRecRCBL1 / nTrackSelRCBL1` per event is the ITS-TPC efficiency of the tracks that could have been
reconstructed. Note that the counters use the family information, so they are filled before this tree is
written but after all `recTracks` have been collected.

## 4. `clres`

Branch `clr` of type `ClResTPC`. One entry per **TPC cluster** that has at least one MC-label contributor
among the selected MC tracks **and** for which an "ideal" track position could be built from MC TPC
track references. Meant for TPC space-charge / distortion-correction residual studies with MC truth.

How the entry is built (`fillMCClusterInfo`):

* TPC clusters are looped in increasing pad row, then sector. For each cluster the MC labels are read; a
  `ClResTPC` is written only for a random fraction `rejectClustersResStat` (default 10%) of the clusters
  (`1 - rejectClustersResStat` is dropped to limit the output size) and only if
  `minTPCRefsToExtractClRes > 0`.
* For each selected contributor, the track references of that MC track in the cluster's sector (kept only
  if the track has at least `minTPCRefsToExtractClRes` usable references, pT > 50 MeV, not running parallel
  to the pad rows) are searched for the nearest one **below** and **above** the cluster X (within
  `maxTPCRefExtrap`; with `requireTopBottomRefs` both must exist). They are propagated to the cluster X
  (Bz-aware, no material) to obtain the true position of the particle at the cluster plane.
* The cluster position `xyz` is the one obtained by transforming (pad, time) with the correction maps at the
  **nominal time of the MC track** (`bcInTF / 8`), i.e. including the distortion/ drift-velocity correction
  but with the true time.

`ClResTPC` members:

| Member | Content |
|---|---|
| `sect`, `row` | sector (0-35) and pad row (0-151) of the cluster |
| `ncont` | number of valid (non-noise) MC labels on the cluster, regardless of selection |
| `flags`, `sigmaTimePacked`, `sigmaPadPacked`, `qmax`, `qtot` | cluster properties from `ClusterNative`; `getSigmaTime()`, `getSigmaPad()` unpack (1/32 units) |
| `occ` | integrated TPC cluster occupancy around the time of the first contributor (nominal time) |
| `occBin` | instantaneous cluster density at the cluster's time bin |
| `contTracks` | `vector<ClResTPCCont>`, one per selected contributor with a valid reference; sorted by increasing `dy^2 + dz^2` so element 0 is the closest to the cluster |

`ClResTPCCont` members (one MC track contributing to the cluster):

| Member | Content |
|---|---|
| `xyz` | corrected cluster position in sector coordinates {x, y, z} |
| `below`, `above` | `{X of the reference point, Y, Z}` of the track reference below / above, with Y, Z propagated to the cluster X; `below[0] <= 1` means the reference does not exist |
| `snp`, `tgl`, `q2pt` | MC track parameters at the cluster, the mean of the available (`below`, `above`) values |
| `corrAttach` | the cluster was attached to this MC track by a reconstructed TPC track of the **same** MC label (set by `flagTPCClusters` when a track is processed), i.e. the attachment was correct |

Derived quantities (member functions): `getNExt()` (number of references used, 0-2), `getYRef()`, `getZRef()`
(true position at the cluster X; mean of the two references, or the single one), `getDY()`, `getDZ()`
(cluster minus truth), `getEY()`, `getEZ()` (Y, Z difference between the two references, an estimate of the
interpolation uncertainty; -999 if one reference only), `getDXMin()`, `getDXMax()` (distance of the cluster in X
to the nearest / furthest reference). `ClResTPC` has `getDY(i)`, ... wrappers for the i-th contributor returning
-999 if absent.

## 5. `itsTree`

One entry per **ITS track** of the TF, written by `processITSTracks` (only if `storeITSInfo`). Meant for ITS
alignment / material studies with MC truth.

Selection of the track: non-fake MC label, at least `minITSClForITSoutput` (default 7) clusters, MC particle
among the selected MC tracks. Entries are written in the order of ascending MC label (all tracks of one MC
particle are adjacent).

| Branch | Type | Content |
|---|---|---|
| `hits` | `vector<ITSHitInfo>` | one element per cluster of the track, ordered from the innermost to the outermost layer used |
| `trIn` | `TrackParCov` | the ITS track (`TrackITS` base) parameters |
| `trOut` | `TrackParCov` | the ITS track parameters at the outer end (`getParamOut()`) |
| `mcTr` | `TrackPar` | MC track parameters at its start vertex, same as `mcTrackInfo.track` in the family |
| `mcPDG` | int | PDG of the MC particle |
| `nTrefs` | int | number of clusters of `hits` for which an MC ITS track reference was found |

`ITSHitInfo` (one hit):

| Member | Content |
|---|---|
| `clus` | `BaseCluster<float>` in the tracking frame; the "count" field is overwritten by the ITS **layer** of the cluster. Position is after the cluster-pattern / dictionary conversion |
| `chipX`, `chipAlpha` | tracking-frame X and alpha of the reference plane of the sensor |
| `tref` | the MC `TrackReference` on the same layer closest in X to the sensor reference plane (default-constructed if none) |
| `trefXT`, `trefYT` | tracking-frame coordinates of `tref` rotated by `chipAlpha` (0 if no reference was found) |

The residual of the cluster wrt. truth is `clus.getY() - trefYT` (same for Z with `tref.Z()`), valid where
`trefXT >= 1`; `trIn`/`trOut` allow comparing the reconstruction with `mcTr` at the track ends. The family of
the same MC track in the `tracks` tree contains the same ITS track as a standalone ITS `RecTrack`.
