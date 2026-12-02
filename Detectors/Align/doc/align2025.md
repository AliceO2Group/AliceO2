# The 2025 fine alignment: from V10n to `bestReg_solB2v4tR2` and its PbPb 2024 / 2025 adaptations

Date: 2026-11-30

Compiled from [history.md](history.md), the handovers, the step material (configs, pede inputs, steering, tools and a README per step), collected in a separate folder `alg2025steps`, which can be retrieved from `alien:///alice/cern.ch/user/p/pwg_pp/AlignmentMP2_2025`. Everything here is a summary of what was done and why; the observations behind each step are in `history.md`
under the dates given. Numbers are quoted from there. Statements marked *(inferred)* come from file names and scripts,
not from a written record.

## 0. The result and how it is built

| name | what it is | step folder (`alg2025steps/…`) |
|---|---|---|
| `IBEdge` | ITS reference of the whole sagitta work: V10n + stave-level fits up to `C1v21w3`, then the edge fits `S4R`, `S4RBis`, `IBEdge`; TRD/TOF of `solB1A4`-type fits | `01_C1v21w3`, `02_S4RBis`, `03_IBEdge` |
| `v4tR2` | ITS = IBEdge + direct sagitta correction `v4t` + reduced pede fit with the OB slope pinned | `04_v4t_sagCorr`, `05_v4tR2` |
| `solB2v4tR2` | TRD/TOF refit with the ITS fixed at `v4tR2` (`startFromMilleRes`), B0 + B+ + cosmics, no B− | `06_solB2v4tR2` |
| `bestReg_solB2v4tR2` | `solB2v4tR2` passed through `--output Regularize` (TGeo-parent regularisation); the geometry used as the starting one for everything after | `07_bestReg_solB2v4tR2` |
| `solPb24_tuneHB_bestReg_solB2v4tR2` | ITS half-barrel-level retune (`ITS_RB_HBonly_v3c.json`) on PbPb 2024 (LHC24ar 559544), starting from `bestReg_solB2v4tR2` | `08_Pb24_tuneHB` |
| `solPb25_tuneHB_bestReg_solB2v4tR2` | the same on PbPb 2025 (LHC25as 568664) | `09_Pb25_tuneHB` |

The chain, in one line:

```
V10n ─(stave/half-stave/chip fits, weak-mode gauges, cosmics)→ C1v21w3 ─(edge fits)→ IBEdge
     ─(direct k(φ,t) sagitta correction, frozen at |t|>0.9)→ v4t ─(reduced pede fit: OB slope pinned)→ v4tR2
     ─(TRD/TOF refit, ITS fixed)→ solB2v4tR2 ─(Regularize)→ bestReg_solB2v4tR2
     ─(HB-level retune on the period's own PbPb data)→ solPb24_tuneHB…, solPb25_tuneHB…
```

The ITS geometry is the product of the first four arrows. The TRD/TOF are then aligned against that ITS. The last
arrow does not redo anything below the half-barrel: the stave/module/chip level is carried unchanged from the 2025 pp
fit, and only the 14 half-barrels move (see §6 for why).

## 1. Data used

All inputs are Millepede binaries (`mp2data*.bin`) written by `--output MilleData` with the geometry stated, and
validated through `o2-barrel-mille-replay` ([MilleReplay.md](MilleReplay.md)) and `checkResid` (see the `checkResid`
skill / [DebugInfo.md](DebugInfo.md)).

| set | content | used for |
|---|---|---|
| pp B+ 2025, run LHC25ab 562837 | collisions, 0.5 T | ITS fits, checkResid reference for B± |
| pp B0 2025, run LHC25ab 562862 (+ "Bis" recording) | collisions, B = 0 | the only collision data that see the sagitta as curvature; ITS and TRD/TOF fits |
| pp B− 2025, run LHC25ah 564644 | collisions, −0.5 T | control and noise floor (B+ vs B− difference); in `solB1A4`, **not** in `solB2*` |
| cosmics 2025 (and 2026 for tests) | B = 0 cosmics, golden selection (`cosmiGoldOnly`) | ITS rays that miss the vertex; TRD/TOF |
| PbPb 2025 B+, LHC25as 568664 | `mp2data` files recorded with the `v4tR2` geometry | `09_Pb25_tuneHB` |
| PbPb 2024, LHC24ar 559544 | recorded the same way | `08_Pb24_tuneHB` |

Recording conditions that matter for reading the numbers (all from `history.md`):

- **Multi-track PV records** (`useMultiTrackPVConstraint=2`, later 4): the first `maxTracksPerMultiTrackPV` tracks of a
  vertex are one composed GBL trajectory with a free shared vertex plus the mean-vertex prior; the rest carry no vertex
  point. No stale-PV bias. The mean vertex must be a **free** calibration DOF in every fit; fixed, it pulls the composed
  records (CCDB mean vertex ≈ 1.8 mm off the beam in the ITS frame) and fakes rφ-only chip terms. Rejects drop
  28.5 → 22.3 % by freeing it.
- Production values of the recording ([history.md](history.md), 2026-11-29): `minPt` 0.8, `useMultiTrackPVConstraint` 4,
  `meanPtB0` 0.45, `meanPtB0Cosm` 4, `corrType` 2 (material LUT), `maxChi2Ndf` 15, `extraClsErrY/ZITS` 3e-4,
  `extraClsErrY/ZTRD` 0.05/1.5, `extraClsErrY/ZTOF` 0.5/0.5. The TRD/TOF fits use the re-recording with the LUT
  corrections (`coll_LutPt08ITSSEED` + `cosmHP4LUT`): pede rejects 5 % instead of 32 % with the TGeo-material recording.
- ITS-only recordings (IBEdge recording, ITS points only) are the data of the direct sagitta correction and of the
  `v4tR2` reduced fit. `…ITSSEED` means the GBL seed is the ITS-only refit, so TRD/TOF `pre` residuals are pure ITS
  extrapolations.
- pede binary: results are comparable only between fits with the outlier down-weighting fix (see memory
  `pede-binaries`; χ² ratio 0.894 between fixed and reverted binaries).

## 2. Stage A: from V10n to `C1v21w3` (October 2026 history)

The ITS had to be aligned below the half-barrel while pede's χ² and the leave-one-out checkResid disagreed. The lessons
of this stage became the structure of every later JSON (they are the "logic behind the constraints").

### 2.1 Rules that came out of the first fits (10-04 … 10-12)

- **One representation per physical deformation.** A stave tilt (RX/RY) and a linear ramp of its chips' TY are almost
  indistinguishable (`ITSBarFix`); do not free both.
- **Every fixed parent with free descendants needs `pinChildrenMean`.** Otherwise the common rigid mode of the children
  is unconstrained and runs away with radius (`StavesOnly`: −21 µm at Lr0 to −537 µm at Lr6).
- **Rigid-body constraints do not fix non-rigid modes.** Radial scaling, squashing and twist pass through the mean
  constraint and are nearly null directions of the track χ² (absorbed by q/pT and d0). They must be fixed by explicit
  `globalModes` / `groupModes` equations, not by priors (an O(100 µm) mechanical tolerance cannot cap a 214 µm mode).
  `solA1` showed ε = −5.4·10⁻⁴ radial scaling.
- **Mean vertex** free with priors; use `method inversion` (errors and spectrum), not `sparseMINRES`.
- **Mille data are recorded once with everything free** (`ITS_RB_all.json`), and variants are explored at the
  `MilleSteer`/pede stage. A catch-all `{"match": ".*", "rigidBody": "fixed"}` first, so unmentioned volumes are written
  as `F` lines.
- Free IB half-barrels get a 30 µm prior rather than a hard pin: the two IB half-shells meet at a mechanical gap.

### 2.2 v4 … v21 (10-12 … 11-09), what each added

- **v4**: `rayModes` clause and priors. Ray modes pin the field a track sees per (φ, t) cell
  (`rdphi`, `dz`, `dr` components), i.e. combinations of stave/chip DOFs that the global modes do not cover.
- **v11 (OB chip TX), v13–v15, v17/v18**: OB chip-row offset, HB Y scissor, IB end chips; group modes
  (`globalShift`, `bowing`) per HB and per layer; sensor-projected mode coefficients (default now). v15 kills the OB HB
  scissor at χ² +641k and builds a per-layer OB bow that the data want; v17N/v18 (projected coefficients) preferred.
- **v19**: the IB `tangentialHarmonic` gauge removes the IB/OB n = 2 kink that the v18 OB `rdphi` cells built, at no χ²
  cost once the pede binaries are compared fairly.
- **v20**: OB chip TY, TZ (priors 30 µm, stat-weighted module mean). Chips move along the IP-projective direction
  (ΔZ = tgλ·ΔR), which collision tracks barely constrain; cosmics fix it (cosmEval: cosmics −1.04 M, collisions −1.73 M,
  both samples agree).
- **v21 = v20 + OB chip RX/RY/RZ** (`ITS_RB_v21.json`, fit `solC1v21w3`: cosmics at weight 3): −3.28 M. This is the last
  full-detector rigid-body fit; the JSON is the template for every later reduced fit.

`ITS_RB_v21.json`, read as a design:

| level | free DOFs | constraints / priors | reason |
|---|---|---|---|
| `ITS` | none | `pinChildrenMeanNoCross` TX,TY,TZ,RZ; `rayModes` `dz`,`dr` over the OB (rMin 10 cm, 24 φ × 16 t) | fix the common motion; pin the z/radial ray fields |
| IB HB (Lr0–2) | TX,TY,TZ,RZ, prior 30 µm / 1 mrad | | gap prior |
| OB HB (Lr3–6) | fixed | `pinChildrenMeanNoCross` TX,TY,TZ,RY; `groupModes` `globalShift_x/y` | gauge of the HB scissor (v15/v17) |
| IB stave | TX,TY,TZ,RX,RY | priors on TX, RX | |
| IB chip | all 6 | priors | |
| OB stave / half-stave / module | TX,TY,TZ,RY (module also `weightedMean`) | per-layer `bowing` group modes on staves | the per-layer OB bow the data want |
| OB chip | all 6; priors TX 20 µm, TY/TZ 30 µm, RX/RY/RZ 1 mrad; TX 5 µm at the module-end chips | | |
| IB globalModes | `tangentialHarmonic` | | v19 gauge |
| OB globalModes | `twist`, `radialPolar_r0t0/r0t1/r0t2`, `tangentialPolar_r0t0/r0t2`, `longitudinalPolar_r0t1/r0t2` | | sensor-projected weak-mode gauges (non-rigid modes that pede would otherwise invent) |

### 2.3 Cosmics

B = 0 cosmics are the only ITS data in which tracks cross the layers at a non-radial angle (large d0) and which do not
go through the vertex. They were added at weight 3 in the `C1` fits. They gain 100–150 k in χ² over a collision-only fit
at a small collision cost, i.e. they are compatible with collisions at weight 1 (`kink_cure.md`, 6g–6i). Beyond weight
3 the two samples pull apart. They also anchor the projective component of the OB chip moves.

### 2.4 `S4R`, `S4RBis`, `IBEdge`: stave-end fits (11-10 … 11-16)

Reduced fits (everything fixed except a chosen subset, §4.1; folders `02_S4RBis`, `03_IBEdge`) on top of `C1v21w3`:

- **S4R/S4RBis**: OB stave-end chips free, with an *edge* sample (`AlignParams.tgLCut`, |tgλ| > 1.2, ≥ 4 ITS clusters,
  B± pT > 1.5). It removes the +tgλ edge sigmoid of OB dz and most of the IOB edge kink. The 0.1–0.3 mm slides of the OB
  end modules along the IP ray are held by data (≈ 10 µm per DOF), not by priors; fixing them costs +1.17 M.
- **IBEdge**: IB end chips (chip0/chip8 TX, RY, RZ in all 48 IB staves, 96 chips, 323 parameters with the mean vertex),
  IB edge sample (|z_vtx| ≳ 9 cm or a cluster in chip0/8, B± pT > 1.5, weight 10–15), normal sample at weight 1 and
  cosmics at weight 3. No constraints, original priors (chip TX 30 µm, RZ 3 mrad). It halves the Lr0 dY rise at
  |z| > 12 cm and leaves everything else within 0.5 µm. What stays scales with the rφ incidence (out-of-plane curl of the
  outer ~1 cm of the Lr0 end chips) and cannot be absorbed by rigid chip DOFs.

`IBEdge` also carries a hand-corrected TRD chamber (`TRD/sm14/st1/pl2`) and TRD/TOF alignment of the `solB1A4` type
(§5). It is the reference all sagitta work is measured against.

## 3. Stage B: the fake sagitta of IBEdge, and what was tried (11-22 … 11-24)

### 3.1 The observation

TRD/TOF residuals of `solB1A4` (B0 + cosmics) kept B0 apart from B± by 2.2–2.5 mm (rms over sectors) at the TRD/TOF
radii. Refitting each B0 track with ITS points only as v = a + b·u + k·u·r showed an rφ displacement δrφ = k·r² on the
ray, with k in units of 10⁻⁶ cm⁻¹ (k = 1 ↔ 1.7 µm sagitta over the ITS ↔ 1.3·10⁻³ (GeV/c)⁻¹ at 0.5 T). Properties, on
28 M B0 tracks:

- k = 1.38 ± 0.02 on average (OB points only 1.18), n = 2 harmonic 1.9 with maxima near 170° and 350°, n = 1 0.8, maximum
  7.3 at 350–360°; grows with |tgλ|, larger at positive tgλ; B0 and B0Bis agree bin by bin.
- B± absorb k into q/pT, so only **B0 and cosmics** see it as curvature. Half-cosmics fitted like collision tracks give
  the same k(φ) where populated. Leave-one-layer-out residuals show one smooth r² field over all layers (stave residuals
  ≤ 1–2 µm after adding k), i.e. not a displaced stave.
- The per-TRD-sector `pre` difference B0 − B+ follows the k(φ) map with correlation 0.92, slope 0.9 mm per unit k.
- Geometry-only decomposition (`geoK.C`): the whole k was created in the step V10n → `C1v21w3` (Δk = +1.06, n = 2
  1.41 at −15°), by an rφ move of the OB relative to the IB (n = 2 10–14 µm, n = 1 4 → 13 µm Lr3 → Lr6). `C1v21w3` →
  S4R → IBEdge changed it by ≤ 0.05. So the pede fit with its weak-mode gauges *built* a sagitta that B0 (and TRD/TOF)
  reject.

### 3.2 Why pede cannot be left to correct it

- **Gauge.** A displacement linear in r per ray, a(φ, tgl) + b(φ, tgl)·r, leaves every straight track from the origin
  straight. a is fixed by the free vertex up to a global translation, b is an azimuthal remap φ → φ + b(φ). So a
  correction δrφ(L) = −k·r_L² + b·r_L is equivalent for every b, and which layers carry the sagitta is a **gauge choice**
  (smallest displacement, or the hierarchical constraints), not a data question. B± see b only as a q/pT scale 1 + b′;
  cosmics with d0 ≈ 0 see only the step a(φ) + a(φ+π) and the kink b(φ) − b(φ+π). Only large-d0 cosmics or detectors
  outside the ITS (TRD/TOF) fix b.
- **Weak in the Mille model.** In replay, k is as degenerate as a ray rotation (Hp/Hu ≈ 10⁻⁴); the B0 records' kinks
  with `meanPtB0` = 0.45 absorb a µm-level sagitta. The χ² *requests* differ between datasets: B0 0.82, B+ 2.35, B−
  0.01, cosmics 0.27/0.34. That is how `C1v21w3` could build it from sub-statistical pulls (field-odd B+/B− split
  among them). Hence: **impose the correction externally and pin the weak modes; do not leave it to pede.**

### 3.3 The steps that were kept (relative to the IBEdge recording, replayed on the `_ITS` Mille data)

Intermediate variants that were not the start of the next step (`v0`, `v1`, `v0R`, `v2`, `v2R`, `v3`, `v3R`, `v4`, `v4tR`) are
not described; their lessons are folded into the choices below. Inputs of each kept step are in
`alg2025steps/04_v4t_sagCorr` and `05_v4tR2`.

- **`v4t` (no pede, no config)**: direct correction from the B0 k map, applied as IB stave TX + OB module TX, RY. Hybrid gauge:
  n ≤ 1 of k with β = ⟨r⟩_OB = 33.25 cm (keeps the OB ray rotation and the B0 straight-line directions), n ≥ 2 with
  β = Σr²/Σr over the IB chips = 3.45 cm, so the IB gets only n ≤ 1; k frozen in t beyond |t| = 0.9.
  - *Why direct, not a fit:* §3.2.
  - *Why the hybrid gauge:* the rigid IB staves of three layers sample k(φ) at different φ; a high-n correction makes them
    non-collinear and the B± IB sub-track extrapolation (×30 at 12 cm) shows it as IB−OB par0 jumps of up to −50 µm. The hybrid gauge
    cuts them to ≈ 6 µm. Its price is an OB ray rotation of 44–60 µrad rms at n ≥ 2, which ITS tracks cannot see and
    TRD/TOF can (it improves their B± `pre` residuals: χ²/ndf B+ 24 → 7.5, B0−B+ gap 2.2–2.5 → 0.97 mm).
    Radial/RZ rigid-stave fixes of the IB were rejected (they make dz 3–10× worse).
  - *Why frozen in t:* the map rises to k ≈ 13–19 at |t| ≈ 1.9, but B± reject that part (OB +z dip at Lr4 z > 25 cm), it is
    statistically poor and amplified by r(r−β); max OB |TX| drops 47/43/113/150 → 22/27/67/94 µm and nothing is lost at TRD/TOF.
  - Cost: replay χ² +0.03 % (B0), +0.09 % (B+), +0.15 % (B−): the cheapest correction.
- **`v4tR2` (reduced pede fit on `v4t`)**: free OB module TX, RY and the mean vertex; everything else (IB staves included) fixed at
  v4t. 384 `rdphi` ray-mode equations (`ITS_RB_sagRed3.json`: OB only, two radial ranges Lr3–4 / Lr5–6 split at 30 cm × 24 φ ×
  8 t) with right-hand sides re-centred on v4t, priors TX 10 µm, RY 1 mrad.
  - *Why a reduction:* v4t has a granularity cost (module spans Δt ≈ 1 / 0.5: z-profile rms 0.6 → 2 µm, B± Lr4 +z dip); the
    modules can fix it, the sagitta gauge must not move.
  - *Why two radial ranges:* one range (an earlier `v4tR`) pins only the mean angular displacement Σd/r per cell; the OB slope b
    then moved by 75–140 µm rms at TRD/TOF and a third of the TRD/TOF gain was lost. Two ranges pin the mean ray rotation and
    the OB slope per cell at the v4t values.
  - Result: replay χ² B0 0.91963 / B+ 1.00849 / B− 1.00992 (IBEdge 0.91954 / 1.00792 / 1.00879), TRD/TOF `pre` at the v4t level (gap
    964/902 µm), B0 residuals better than v4t, B± Lr4 +z dip back at the v4t size.
- **Open conclusion** (history 11-24): the B± Lr4 +z dip and the TRD/TOF extrapolation are carried by the same DOF, the per-cell OB
  slope; removing the dip inside the ITS costs TRD/TOF. Either a non-geometric ITS effect at high tgλ (multiple scattering,
  incidence) or a TRD/TOF geometry that absorbed the old ITS direction.

### 3.4 What the validation tests actually test

- **Replay χ²** (ITS-only Mille data, noPV ⟨χ²/ndf⟩): `v4tR2` B0 0.91963 / B+ 1.00849 / B− 1.00992 against IBEdge
  0.91954 / 1.00792 / 1.00879. The sagitta correction costs 0.01–0.1 % in the ITS; it cannot be a validation of the
  correction itself (§3.2).
- **B0 debug of the corrected geometry** validates removal of k.
- **checkResid** (IB stable, dy-vs-φ, dy-vs-Z, IB−OB par0) validates side effects in B±.
- **TRD/TOF `pre`** residuals (B0 − B+ gap, χ²/ndf per sector) validate the OB direction. Partly circular for B0 (the TRD/TOF
  were aligned against IBEdge with B0), so the decisive test is a TRD/TOF **refit** with the ITS fixed (§5).
- **Cosmic top/bottom step**: cosmics do *not* validate any gauge. After applying the corrections the step worsens
  (`v3` neutral, `v4`/`v5` which rotate the OB worse). A closer look shows the large-d0 step is mostly the OB-only cosmic
  k (−0.8…−1.2 µm); it is not an IB-related offset and says nothing about b.

## 4. Stage C: how the reduced fits are made

### 4.1 Reduced fit machinery (`alg2025steps/tools/mkReducedFit.py`)

The Mille data (recorded with every DOF free) and the full-detector steering of a previous fit (`mp2param.txt`,
`mp2con.txt`) are the templates. The reduced fit takes the previous `millepede.res` as starting values, marks everything
as fixed (`F` lines, with the previous solution as value) except a regex-selected free set, and rewrites the constraints:
equations that involve only fixed parameters are dropped, equations over the free subset kept. Then
`pinToStart.py` re-centres the right-hand sides of the ray-cell equations on the starting values, so the fit changes the
field only where the data demand it, and adds priors centred on the starting values (`--prior regex=σ`).

For `v4tR2` (`alg2025steps/05_v4tR2/README.md`):

```
mkReducedFit.py base_millepede_sagCorr4t.res mp2param_template.txt mp2con_template.txt tmp \
   --free '^V (TX|RY) +ITS/ITSULayer[3-6]/.../ITSUModule[0-9]+$' --free 'PVT/meanVertex'
pinToStart.py mp2param_reduced.txt tmp/mp2con_reduced.txt mp2con_reduced.txt \
   --prior '^V TX +ITS/.*ITSUModule[0-9]+$=0.001' --prior '^V RY +ITS/.*ITSUModule[0-9]+$=0.001'
```

and `ITS_RB_sagRed3.json`, the config from which the template constraints are generated:

```json
{ "match": ".*", "rigidBody": "fixed" },
{ "match": "PVT/meanVertex", "calib": { "type": "meanvertex", "free": ["X","Y","Z","SlopeX","SlopeY"] } },
{ "match": "ITS", "rigidBody": "fixed",
  "rayModes": { "nPhi": 24, "nT": 8, "tMax": 2.0, "rMin": 10.0, "rEdges": [30.0], "components": ["rdphi"] } },
{ "match": ".../ITSUModule[0-9]+", "rigidBody": ["TX", "RY"] }
```

### 4.2 The free set and constraints of `v4tR2`, with the logic

- **Free (3419 parameters):** OB module TX and RY, and the mean vertex. **Everything else is fixed at v4t**, including
  the IB stave TX. Reason: the correction was built to be right on the IB (gauge n ≤ 1) and the pede fit must not
  re-open the IB sub-track non-collinearity (`v3R`); the OB module is the level at which the direct correction has a
  granularity cost (a module spans Δt ≈ 1 in Lr3/4, ≈ 0.5 in Lr5/6).
- **384 `rdphi` ray-mode equations**, OB only (`rMin` 10 cm), 2 radial ranges (`rEdges` 30 cm) × 24 φ × 8 t cells over
  |t| < 2, right-hand sides re-centred on v4t. They hold the mean ray rotation and the OB slope of every cell at the
  v4t values, i.e. the **gauge of the sagitta** (§3.2): the fit may rearrange modules within a cell, but not change
  the OB direction the TRD/TOF depend on.
- **Priors**, centred on v4t: module TX 10 µm, RY 1 mrad. Without the TX priors the Lr5/6 end modules drifted by
  13–16 µm rms in a two-file test, with them 3–5 µm.
- **Data**: B0, B0Bis, B+, B+Bis (`_ITS` recordings), solver `MINRES-QLP`. Cosmics and B− commented out of the steering
  (B− is kept for validation).
- **Result:** module TX moves by 0.75/0.91 µm rms on Lr3/4 and 3.2/3.6 µm on Lr5/6. Smoke test: rank 384 of 384, feasible.

## 5. Stage D: TRD/TOF on top of the ITS (`solB1A4` → `solB2v4tR2`)

### 5.1 TRD/TOF path (11-14 … 11-24)

TRD/TOF alignment was iterated in parallel with the ITS work; the main turns:

- **Bugs fixed on the way** that changed the TRD/TOF numbers (11-11 … 11-14): the material before the last point
  dropped from the GBL trajectory; the energy-loss sign of the top leg of cosmics; the TRD tracklet z is the pad-row
  centre (it was taken from the track, which hid TY of the supermodules at ±10 m); pad-tilt correction condition now as in
  O2; cosmics across the central electrode no longer dropped. None of this is ITS physics, but all TRD/TOF solutions
  before these fixes are not comparable with later ones.
- **Mean vertex free** (`solB1A1`): the composed-record rejections dropped from 28.5 to 22.3 %. The MV is fitted to
  (+0.333, −1.813) mm in the IBEdge frame.
- **Chamber DOFs are in the sensor frame of `SensorTRD`** (TX radial, TY rφ, TZ z), not the TGeo frame as first
  assumed; configs `ITSEnvTRDTOFch[2-4]_RB.json`.
- **B on/off tension** is TOF relative to TRD, and is already in IBEdge; B0 and B ≠ 0 ask for opposite layer radial
  patterns of the TRD chambers, and a B≠0 radial excess of several mm in the composed vertex records (a track-model
  effect, proportional to the bending, not a geometry one).
- `ITSEnvTRDTOFch4_RB.json` (used in `solB1A4` and `solB2v4tR2`): ITS fixed entirely; TRD sectors TX,TY,RX,RY,RZ free with
  `pinChildrenMean` + `weightedMean` on TZ (the sector z pinned to the mean of its chambers); chambers TX,TY,RX with
  priors (1 mm, 1 mm, 1 mrad); TOF sectors all 6 DOFs with priors and a `curl` mode; TOF strips fixed; mean vertex free.
  Chosen after `ch3` (radial TZ fixed) because with a free sector the transported mean constraint gives chamber RX/RY
  lever arms of ±240 / ±31 cm and weakly observed tilts could satisfy it.
- `solB1A4` data: B0 + B± + cosmics on the LUT re-recording (rejects 5 %).

### 5.2 `solB2v4tR2`

ITS fixed at `v4tR2` via `startFromMilleRes`, the `solB1A4` constraints, data B0 + B+ + cosmics, **no B−** (B− is the
control). The B− exclusion keeps one polarity as an independent check; the field-odd/even structure of the ITS sagitta
makes B+ and B− redundant for it.

- TOF dY improves with v4tR2 in B0 and B+: z-slice 0 755 → 234 and 700 → 144 µm, slice 4 789 → 696 and 923 → 400 µm.
- Excess rms of chamber means, TRD dY B0 / B+ / B−: `solB1A4` 206/157/215 µm, `solB2v4tR2` 203/174/273 µm.
- `solB2A4` (ITS = IBEdge, B0-only constraints, free sector TZ) is **not** a reference for `solB2v4tR2`: different
  steering, its chambers compensate the missing sector tilt (TX median −3…−5 → +4…+5 mm from stack 0 to 4).
- Known unexplained: the TRD stack-0/4 dY alternates in sign from layer to layer (100–250 µm rms), present in `solB1A4`
  already and field-dependent. It points to the pad tilt with the track z or to a field-dependent z of the tracklets at
  large |tgλ|.

### 5.3 `bestReg_solB2v4tR2` and the global alignment

`bestReg_solB2v4tR2` is `solB2v4tR2` after `--output Regularize` with the aligned geometry as the initial one (readme in
the directory: `--condition-remap file://./=GLO/Config/GeometryAligned,ITS/Calib/Align,TRD/Calib/Align,TOF/Calib/Align`,
`--detectors ITS-TRD-TOF`, `HBFUtils.startTime=1746914681240`, then `makeCDB.sh`). The step transfers to every TGeo
alignable parent the rigid motion robustly (L1/IRLS) fitted to the displacements of its children's bounding-box corners,
sensors kept in place ([Regularization.md](Regularization.md)). It gives parent objects consistent with their sensors, so
that a fit starting from this object does not see unphysical parent/child splits. It requires that the geometry
loaded is the one of the initial alignment.

TRD/TOF envelopes were made rigid-body alignable on 11-25 (`ITSTRDTOF_global_vs_TPC.json`) for a later global alignment
against the TPC; the solutions here predate that and keep the ITS-relative frame.

## 6. Stage E: adaptation to PbPb 2024 and 2025 (`solPb24_tuneHB…`, `solPb25_tuneHB…`)

### 6.1 Why only the half-barrels

Between pp May 2025 (562837) and PbPb Nov 2025 (568664) the ITS changed at the **half-barrel level** (IB top/bottom,
Lr4 HB0 −13 µm ty): it is flat in pT, independent of the alignment (the V10n and IBEdge differences are < 0.5 µm), absent
between 562837 and 564644, and so it happened after 564644 ([HBLevel_adjustment.md](HBLevel_adjustment.md),
memory `pbpb-late-hb-change`). A full refit of everything would mix real changes with the sagitta gauge, so the retune is
**HB-only**, starting from `bestReg_solB2v4tR2` (`STARTGEOM` in `alg2025steps/scripts/batSolPb2*.sh`, which copies `GLO`, `ITS`, `TRD`, `TOF`
and their alignment files), and keeps everything below the HB at the 2025 pp values. Detector list: `ITS` only for
the MilleRes step; TRD and TOF are inherited.

Steps (`solPb.sh`, driven by `batSolPb24.sh` / `batSolPb25.sh`): copy start geometry → `MilleSteer` with the HB config →
pede (`MPSTEER`) → `label_mille_results.py` → `MilleRes,WeakModesDiag` → `drawWeakModes.C` → `makeCDB.sh` → checkResid.
Both runs use `Config=ITS_RB_HBonly_v3c.json`.

| | 2024 | 2025 |
|---|---|---|
| dataset | LHC24ar 559544, 15 `mp2data` files | LHC25as 568664, 15 files |
| steering | `mpSteerPb24_sagv4tR2.txt` | `mpSteerPbMP2_sagv4tr2.txt` (same pede options: `inversion`, `chisqcut 20 5`, `outlierdownweighting 4`, `dwfractioncut 0.15`, `entries 55`, `threads 25 4`) |
| mean-vertex slots | `08_Pb24_tuneHB/MVSlots.json` | `09_Pb25_tuneHB/MV_B0BPBM.json` |
| CCDB timestamp | 1730893186972 | 1746914681240 (default) |
| recording | `badProcPb24.sh`, `ITS_RB_nochip.json` as MilleData config, `maxTracksPerMultiTrackPV=10`, `usePVConstraintMinTracks=20` | `badProcPb25.sh`, `ITS_RB_all.json` |
| pede | 302 213 records, 12 293 rejected, Σχ²/ΣNdf = 22.07 M | 287 199 records, 15 171 rejected, Σχ²/ΣNdf = 19.70 M |

(`ITS_RB_nochip.json` for 2024 and `ITS_RB_all.json` for 2025 are the default `Config` of the two `badProc` scripts *(inferred: they
are the MilleData configs)*; the HB labels used by `v3c` must be present in both.)

### 6.2 The config

`ITS_RB_HBonly_v3c.json` was used for both periods (the earlier HB-only configs `ITS_RB_HBonly*.json`, v2, v2b, v3b, and the
later v3d, v4c were exploratory and are not described, except for the lessons that shaped v3c):

- the first HB-only fit took the helix family d + a·r + c·r² (k ≈ −11, Vtx −9 µm, IB−OB par0 −55 µm): the `sagitta` and
  `tangentialPolar_r0t0` global modes were therefore added to the HBs (closing the family);
- freeing the HB RX, RY with the `NoCross` pin of `ITS` left a common ITS rotation (−97/−23 µrad, a beam-line slope with the free
  mean vertex): hence the transported `pinChildrenMean` on `ITS` in v3c.


### 6.3 `ITS_RB_HBonly_v3c.json`, rule by rule

```json
{ "match": ".*", "rigidBody": "fixed" },
{ "match": "PVT/meanVertex", "calib": { "type": "meanvertex", "free": ["X","Y","Z","SlopeX","SlopeY"] } },
{ "match": "ITS", "rigidBody": "fixed", "pinChildrenMean": ["TX","TY","TZ","RX","RY","RZ"] },
{ "match": "ITS/ITSULayer[0-6]/ITSUHalfBarrel[0-1]", "rigidBody": [all six] },
{ "match": "…HalfBarrel…", "measurement": { "TX","TY","TZ": [0, 0.003] cm = 30 µm, "RX","RY": 3e-5 rad, "RZ": 1e-4 rad } },
{ "match": "…HalfBarrel…", "globalModes": ["radialHarmonic1","tangentialHarmonic1","tangentialPolar_r0t0","sagitta"] }
```

- **Catch-all fixed first**: so every label is written as `F` in `mp2param.txt`; only the 14 HBs × 6 DOFs plus the mean
  vertex vary. The mean vertex (X, Y, Z and slopes) is free because the beam position and the fitted ITS frame differ
  between periods and a fixed vertex would pull the composed records.
- **`pinChildrenMean` on `ITS` with all six DOFs, transported.** The ITS envelope has no DOFs; its constraint fixes the
  common motion of the 14 HBs in the lab frame. The *transported* form is essential: `pinChildrenMeanNoCross` sums the
  local DOFs, and `HalfBarrel1` is rotated by π about z with respect to HB0, so it pinned the top−bottom difference and
  left the lab rotation free (v3b: −97/−23 µrad, a beam-line slope with the mean vertex free). The transported pin
  (`pinChildrenMeanNoLever` is the equivalent without the lever-arm terms, ≤ 0.005 per unit rotation here) holds the
  common lab motion, with the vertex then sitting at the IB common shift.
- **Priors on the HB**, 30 µm, 30 µrad, 100 µrad in RZ: regularisation scaled to the mechanical gap and survey, enough to
  keep the weak top−bottom direction near the start without a hard pin (v3d adds the pin).
- **Global modes** (one equation each over the HBs): `radialHarmonic1`, `tangentialHarmonic1` (n = 1 rφ and radial, the
  HB-scale translation/rotation modes that tracks cannot separate), `tangentialPolar_r0t0` (the layer-averaged rφ shift
  by layer, the "d" of the helix family), and **`sagitta`** (rΔφ = ε·r², the "k"). The last two close the helix family
  d + a·r + c·r² that `solPbHBA0` took. `a·r` is carried by a rotation mode already inside the `pinChildrenMean` RZ.
  The gauge is chosen so that HB-level motion cannot create the sagitta the §3 correction removed.

### 6.4 The fake-sagitta control in the PbPb retune

Two independent measures were used for the PbPb fits:

- `WeakModesDiag` with the `sagitta` mode (rμm at 39.7 cm): `solPbHBA0` −174 µm, `solPbHBA0v2b` removed it (`tangentialPolar_r0t0` +10.5 µm). The rms after the global modes dropped from 8.1 to 1.5 µm once the `sagitta` mode was in the basis.
- `macro/getSagitta.C` (see [studying_sagitta.md](studying_sagitta.md)), the curvature bias estimator from the q/pT
  spectrum of ITS-only tracks (offset δ making the mirrored window counts N(δ+x)/N(δ−x) constant in |q/pT| 0.06–0.85),
  in 1e-4 (GeV/c)⁻¹: IBEdge pp B+ −24 ± 4, B− +30 ± 3 (flips with the field → geometric); PbPb IBEdge −28, v2b −28, v2
  −46, `solPbHBA0` +116 (k ≈ −11); v3b −26 ± 3 (as v2b); v3c has the same residuals as v3b.

## 7. Reading the results, and what is not settled

- `v4tR2` is the best ITS correction among those tried (the k removal itself was measured on a B0 debug of `v0`, 1.36 → 0.07;
  no k debug of `v4tR2` is recorded, but its B0 Lr4 dy at tgλ 1.0–1.6 is 0.7–2.4 µm against 3.5–5.6 in IBEdge),
  leaves the IB at the IBEdge level, keeps TRD/TOF at the `v4t` level (B0−B+ gap 2.2–2.5 mm → 0.96/0.90 mm), and costs
  ≤ 0.1 % of replay χ².
- **What the gauge is:** the OB slope b per (φ, t) cell is pinned at the `v4t` hybrid-gauge values. The ITS data do not
  determine b with the precision TRD/TOF need; the TRD/TOF refit with the ITS fixed is the only test of it, and it is
  partly circular.
- **Open:** (1) the B0/B± disagreement at tgλ ≳ 1 on the +z side (B0 wants the correction, B± reject it); (2) the
  field-dependent layer alternation in TRD stack 0/4 dY; (3) the PbPb-vs-pp change at stave/module level (per-stave rφ
  offsets 1.5–2.4 µm, Lr3 dy slope 5.5 µm/m) which no HB-only config reaches (a stave-level extension, `ITS_RB_v4c.json`, was started after these runs);
- **Pitfalls specific to this chain:**
  - compare pede χ² only between fits with the same binary (down-weighting fix) and the same data set;
  - the geometry loaded for `MilleRes`/`Regularize` must be the one the `mp2data` were recorded with (`v4tR2` ITS-only
    corrections are relative to the **IBEdge** recording, so the MilleRes step for `v4t`/`v4tR2` must start from IBEdge);
  - the mean vertex must be free; run workflows with `< /dev/null` and a private `--session`;
  - `geoChip.C` writes OB chips in TGeo physical-node order, not sensor-ID order — join by position.

## 8. Where things are

- Step-by-step inputs (configs, pede inputs, steering, tools, per-step READMEs): `alg2025steps` (collected in a separate folder, retrievable from `alien:///alice/cern.ch/user/p/pwg_pp/AlignmentMP2_2025`).
- Configs: [ITS_RB_v21.json](ITS_RB_v21.json), [ITS_RB_HBonly_v3c.json](ITS_RB_HBonly_v3c.json),
  [ITSEnvTRDTOFch4_RB.json](ITSEnvTRDTOFch4_RB.json), [ITS_RB_sagRed3.json](ITS_RB_sagRed3.json) and, as named in §6.1/§6.2,
  [ITS_RB_all.json](ITS_RB_all.json), [ITS_RB_nochip.json](ITS_RB_nochip.json), [ITS_RB_v4c.json](ITS_RB_v4c.json),
  [ITSTRDTOF_global_vs_TPC.json](ITSTRDTOF_global_vs_TPC.json).
- Docs: [history.md](history.md) (entries 2026-11-22, 11-24, 11-25, 11-26), [studying_sagitta.md](studying_sagitta.md),
  [HBLevel_adjustment.md](HBLevel_adjustment.md), [Regularization.md](Regularization.md), [MilleReplay.md](MilleReplay.md),
  [DOFConfig_rules.md](DOFConfig_rules.md), [WeakModes.md](WeakModes.md),
  [handovers/ITSsagittaFix.md](handovers/ITSsagittaFix.md), [handovers/kink_cure.md](handovers/kink_cure.md).
- Sagitta tools: `alg2025steps/04_v4t_sagCorr`; reduced-fit machinery: `alg2025steps/tools` (`mkReducedFit.py`, `pinToStart.py`, `mkInputs.sh`).
- Driver scripts: [scripts/](../scripts) (`o2data2mille.sh`, `solPede.sh`, `batSolPede.sh`, `runCheckResid.sh`); the runs
  here used their predecessors (`badProcPb2*.sh`, `batSolPb2*.sh`, `solPb.sh`, `proc0.sh`, `batSolBarrel.sh`), copied to `alg2025steps/scripts`.
