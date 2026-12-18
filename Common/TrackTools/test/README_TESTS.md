# O2 TrackTools — tests of TrackGeometry

Two sets of tests execute the C++ `TrackGeometry.h` in a ROOT/O2 environment: the portable PyROOT tests of the first version, and the ROOT macro `testTrackGeometry.C` for the sector-boundary crossings and the compressed row masks. Neither imports `AliasDataFrame`, `dfdraw`, `gbregression`, or the development-repository `o2reco` package.

## Portable PyROOT tests

Python dependencies: `pytest` and `ROOT` (PyROOT supplied by the matching O2/ROOT environment). Run from `O2/Common/TrackTools` after configuring the O2 environment:

```sh
python -m pytest -q -ra test/python
```

If the source header is elsewhere, set `TRACKTOOLS_INCLUDE` to the include-root directory containing `TrackTools/TrackGeometry.h`. If an installed O2 already contains an older `TrackTools/TrackGeometry.h`, put the source include directory first in `ROOT_INCLUDE_PATH`, so that the header under test is the one compiled. The test fixture **fails** if ROOT or the header cannot be loaded; no environment failure is counted as PASS.

Current cases:

- Full 5D `TrackPar` scalar H/K0 reaches the requested radius and yields a defined `dSector`.
- **Nonprimary/displaced 5D H** at `Bz=0` is independently checked against an analytic straight-line/cylinder intersection at three radii, including an outer-TPC secondary. Detects silent resetting to a primary vertex.
- Signed field/charge, explicit field argument, invalid-radius status.
- Current **reduced-primary-only** TPC H/L row classification: 152-bit partition identities, guard monotonicity and basic Mapper cardinality.
- F6 physical row centre is an **expected failure (XFAIL)** pending the Mapper oracle and code fix; it is not treated as a successful geometry test.

Result with the header of this version: 12 passed, 1 expected failure (Linux aarch64, ROOT 6.36.10).

## ROOT macro `testTrackGeometry.C`

Run from `O2/Common/TrackTools/test` in the O2 environment:

```sh
root -l -b -q testTrackGeometry.C
```

The macro uses the header next to it (`../include/TrackTools/TrackGeometry.h`, else the installed `TrackTools/TrackGeometry.h`) and exits with status 1 if any check fails. Its last line is `OUTPUT testTrackGeometry: <n> failed checks -> PASS|FAIL`. Five groups:

- rows below a radius (`tpcRowsBelowRadius`) against a direct count over the row table;
- the short crossing functions and their batch versions against the crossing list (`tpcCrossingsPrimary`);
- `tpcCrossingsPrimaryBatch` against the short functions and the list, including the rows before, in the passage and after;
- crossings of full local states (`tpcCrossingsLocal`) against the primary track they were made from;
- the compressed row masks: bit layout, fixed test vectors, random masks and intervals.

Result with this version: about 2.5 million checks, 0 failed (Linux aarch64; the same code passed on Linux x86). These are **consistency and regression checks** of the implementation, not an independent physical validation. The macro also prints and times `boundaryCross`, but its numerical comparison with an independent oracle is done in the development tree, not here. CTest only loads the macro (`ctest -R testTrackGeometry`); its checks run when it is executed as above.

## Outstanding—not certified by these tests

- Extended full-5D **TPC H/L/K** row/sector-edge tests for displaced secondary tracks are not present in this portable O2 test subset. Add and validate the separate full-state tests before claiming complete coverage.
- K field-map / high-curvature regressions (six previous red cases): `Propagator::propagateToR` was corrected together with this version (Boost test `Detectors/Base/test/testPropagateToR.cxx`); re-check these cases with the K reference before removing this item. Do not widen tolerances or convert them to PASS.
- `boundaryCross` with dead-zone bands that change with radius (not supported; no guard yet) and deep secondaries in the crossing functions.
- Full 152-row Mapper pad-centre oracle, native C++ unit test, real-data parity.

**Never claim that these tests alone validate production secondary-track TPC geometry or all K propagation.** Record the current header SHA256, O2 commit, ROOT/O2 environment and full test transcripts for the PR.
