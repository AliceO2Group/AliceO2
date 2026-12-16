# History of the alignment development

Chronological record of the observations that led to each constraint, DOF-config clause and code change, and of
problems found and solved on the way. The functional documentation (`DOFConfig_rules.md`, `WeakModes.md`, code
comments, …) describes only what the code does and how to use it; **why it is there** is recorded here.

How to maintain it: when a development is motivated by an observation, or a bug/degeneracy is found and fixed, add
an entry here (date, what was seen, what was changed) instead of narrating it in a code comment or a feature doc.
Entries are in chronological order; dates are those of the work (see `git log`). Current investigation state, to be
picked up by the next session, lives in `doc/handovers/`; superseded investigation notes in `doc/obsoleteNotes/`.

Run directories quoted below are `/data/devAlg/...` or `/data0/devAlg/tests/...`; configs are `doc/ITS_RB_*.json`.

---

## 2026-10-04 … 10-10: first ITS rigid-body fits, `ITSBarFix`, `StavesOnly`, `savStavesOnlyPinHB`

Context: incremental pede rounds on ITS (runs LHC25ae B=0.5 T and LHC25ab/562862 B=0) gave a factor ~5 in pede
χ²/ndf while `checkResid` residuals developed new patterns or got worse. All tests derive from
`ITS_RB_from_hstaves_IB.json` (the config that produced the Mille data), changing which DOFs are free at the
stave / half-stave / chip level and whether `pinChildrenMean` is used.

- **`ITSBarFix` (IB stave free in all 6 DOFs, IB chip free in TX,TY,TZ):** a strong pattern vs Z, correlated with
  the chip, on IB staves only. RX/RY of a stave transport to a child at offset z as a translation ∝ z, and a chip
  with translation but no rotation is the only thing that can absorb that lever arm, so a stave tilt and a
  linear-in-chip-index ramp of the nine chip TY are numerically almost indistinguishable. The automatic
  children-mean constraint fixes only the 0th moment, not this dipole. Confirmed in `millepede_labeled.res`: chip TY
  ramps almost linearly with chip index on every IB stave (Stave0/Lr0: +114 → −68 µm, chip0 → chip8), with a slope of
  the order of the stave's own RX. ⇒ the rule of thumb *one representation per physical deformation*: do not free
  a stave tilt together with the translation of its chips.
- **`StavesOnly` (only the stave level free, everything above fixed, no `pinChildrenMean`):** OB residuals worse than
  the initial geometry. A fixed parent with free descendants and no `pinChildrenMean` writes no constraint at all
  (`mp2con.txt` was empty), leaving the common rigid mode of all staves of a half-barrel unconstrained: mean stave TX
  and its RMS grew with the layer radius, −21 µm (Lr0) → −537 µm (Lr6), RMS up to 2.5 mm. ⇒ every fixed parent whose
  descendants are free needs `pinChildrenMean` (see the DOF-config documentation).
- **`savStavesOnlyPinHB` (as above + `pinChildrenMean:"all"` at the half-barrel):** the pin worked (Lr6 TX mean −537 →
  −81 µm, RMS 2.5 mm → 64 µm) but checkResid barely improved: a rigid stave captures only the stave-average part of
  the real misalignment, which has sub-stave structure (basis mismatch, not conditioning). pede's χ²/ndf is an
  in-sample number (42 M equations vs 1182 free parameters), so adding free parameters lowers it mechanically; the
  leave-one-out checkResid is the honest estimator and shows the OB geometry got worse because noisy stave
  corrections (poor OB observability) were applied on top of an already good geometry.
- **Rule matching moved from `fnmatch` to `std::regex`** (whole-name `regex_match`, implicit leading `.*`,
  patterns compiled once per rule). Numeric ID fields are written `[0-9]+`, which cannot match `/` and so cannot
  swallow a child level, and which removes the one-/two-digit OB-stave duplication; the old two-digit-only half-stave
  rule had left OB staves 0–9 without any half-stave freedom. All `ITS_RB_*.json` were converted (`?` → `[0-9]`).
  Inapplicable-rule warnings are suppressed unless the pattern has no regex metacharacters (`isLiteralPattern`).
- **Revised config `ITS_RB_from_hstaves_IB.json`:** ITS envelope fixed with its own `pinChildrenMean`
  (TX,TY,TZ,RZ); IB half-barrel freed in TX,TY,TZ,RZ with a 30 µm `measurement` prior (the two IB half-shells meet at
  a mechanical gap, so a hard zero-mean pin would have forbidden exactly the mode a gap-closure error produces; the
  prior regularises but lets the data move it); OB half-barrel fixed + `pinChildrenMean:"all"`; IB stave without
  RX,RY (the degenerate channel of `ITSBarFix`); IB chip TX,TY,TZ; OB stave / half-stave `all`.
- **Mille data production:** generate `MilleData` once with every DOF free (`[{"match": ".*", "rigidBody": "all"}]`,
  or one rule per level for ITS only; `ITS_RB_all.json`), and explore free/fixed/constraint variants downstream at the
  `MilleSteer`/pede stage. Trap found: `Volume::writeParameters` writes parameter lines only for volumes having a
  rigid-body DOF set, so labels of volumes matched by no rule were missing from `mp2param.txt` while their
  derivatives were in the binary, and pede treated them as variable (`solA0`: NVGB = 146016, void). Cure: a catch-all
  `{"match": ".*", "rigidBody": "fixed"}` as the *first* rule (later rules replace the DOF set), so every unmentioned
  volume is written as an `F` line (presigma −1).

## 2026-10-06: pede does not converge on B=0 multi-track vertex records

Multi-track records (all tracks of a vertex in one composed GBL trajectory with a common vertex,
`useMultiTrackPVConstraint>0`) stopped with "Too many rejects" on pp B=0 data (run 562862), unlike single-track
records. Findings (notes kept in `doc/obsoleteNotes/multiTrackGBLVertex_handover.md`): vertex sign conventions and the
zeroed curvature at B=0 are right; the divergence is a free gauge mode (mean vertex vs ITS envelope translations,
fix one of them) combined with an inconsistency in pede's outlier weights; the remaining abort is pede's χ² cut,
most likely from multiple scattering underestimated at B=0 (hence `meanPtB0`, a low imposed pT is safer); and the
per-track reference states did not pass through the common vertex, which `vtxMultiTrackRefCovScale` (KF update with
a scaled vertex covariance) now enforces.

## 2026-10-11: `solA1` (`ITS_RB_v0.json`): the first valid run, radial scaling

`solA1`: NVGB = 4134, 1084 constraints, full rank, all 157872 labels present in `mp2param.txt`; the regex migration
worked in production. checkResid still degraded at the OB, so the cause was not bookkeeping. All 1084 constraints
were satisfied to 1e-8. Decomposing the stave corrections into a coherent r-term plus per-half-barrel harmonics
(ℓ ≤ 2) left almost nothing:

- the stave TY (sensor normal ≈ radial) shows a **uniform radial scaling ε = −5.4·10⁻⁴**, linear in r over all seven
  layers (−13 µm at Lr0, −214 µm at Lr6); the genuinely local stave-by-stave part is 1–2 µm (IB) and 20–55 µm (OB).
  (Local axes: X = rφ, Y = sensor normal, Z = beam, from `SensorITS::defineMatrixL2G` / `getFlatChipAlpha`.)
- Why such modes survive: the hierarchical constraint is a *rigid-body* constraint (6 equations per parent: net
  translation and rotation of the child set); radial scaling, ℓ=2 squashing and twist carry no net rigid component and
  pass through, and no `pinChildrenMean` setting can fix that: it is the wrong operator. A uniform dilation of the
  transverse plane is an almost exact null direction of the track χ² (absorbed by 1/pT and the impact parameter);
  only a fixed external scale breaks it. It hurts checkResid at large radius through the φ-harmonic debris the pin
  forces in, plus a B=0 vs B=+0.5 T split (~15 µm) from the momentum-scale degeneracy.
- The mean vertex had escaped the catch-all (it carries a *calibration* DOF set) and was free with no prior: fitted
  X = +334 µm, Y = −1820 µm, Z = −1808 µm. ⇒ `ITS_RB_v1.json`: explicit `calib` clause freeing only X, Y, Z with priors
  (50 µm in X/Y, 1 mm in Z; the `measurement` must be a rule of its own after the `calib` rule). Also IB chip reduced to
  TX,TZ (the in-plane measured directions): the chip TY, 15–29 µm RMS over silicon known to a few µm, only absorbed noise
  and fed the `ITSBarFix` ramp.
- `mpSteer.txt` used `sparseMINRES`, which gives no parameter errors (error column 0.0000) and no spectrum; also the "×5
  χ²" was iteration 0 → 1 only, with the cut factor changing 20 → 10 across that step. ⇒ use `method inversion`, and
  `diagonalization` once to see the weak modes as the smallest eigenvalues.
- **`globalModes` clause.** First as a stop-gap, `macro/add_global_mode_constraints.py` (appends radial, curl,
  elliptical equations to an existing `mp2con.txt`, using nominal layer radii and φ from the stave index), then as
  `Volume::writeGlobalModeConstraints`, a sibling of `writeRigidBodyConstraints` that projects the analytic mode
  field **u**(x) (translations) and **ω** = ½∇×**u** (rotations) onto each free DOF using the volume's own `getL2G()`.
  Verified on the `v0` free set: 5 equations, rank 1089 (independent of the 1084 mean constraints, i.e. these modes lived
  in their null space); `radialScaling` coefficients ∝ r on stave TY plus TX terms on IB staves (the real IB stave tilt);
  `twist` lands only on OB stave RY; evaluated on `solA1`, Σcp/Σ|c| = +174 µm for `radialScaling`, −1.5 µm `curl`,
  +50/−20 µm the elliptical phases, −0.18 µm `twist` (never a problem). `zScaling` and `bowing` are skipped (with a
  warning) at stave level, since a stave is centred at z = 0 and their coefficient ∝ z.
- Priors cannot replace global-mode constraints: the honest mechanical tolerance (O(100 µm) for an OB stave radius) is
  far too loose to cap a 214 µm mode. Priors belong where external knowledge exists (IB half-barrel gap, beam spot,
  survey).

## 2026-10-12: `inversion` runs, the pin is paid off by lever arms; `ITS_RB_v2.json`

Four runs (`resOp/solA1Iv0`, `Iv1`, and `…GC` with the python constraints), `method inversion`:

- The constraints worked: radial scaling ε −5.4·10⁻⁴ → −5.6·10⁻⁸, at +0.29 % pede χ² (the proof that it was a null
  direction); `v1` ≈ `v0` (+1.0 % χ² for 444 fewer parameters).
- **The hierarchical pin is paid off by a lever-arm cancellation.** Printing one pin equation term by term (OB stave
  TY): half-staves moved −119 and −75 µm (mean −97 µm) and the equation was satisfied to 5·10⁻⁴ µm because each took
  an RZ of ±7.5 mrad, equal and opposite to 6 digits. The pin manufactured a 0.43° rotation to pay for the drift. The
  cancellation partner is RZ (rotation about the sensor normal, ~25 µm of unmeasured normal displacement over the
  stave half-width, weighted by the ~41 cm lever arm) at the envelope, OB half-barrel and OB stave; only IB stave →
  chip had no free rotation and was genuinely constrained, which is why the chip mode appeared as a ramp.
- **What survived** (ε = amplitude/r per layer, coherent across the independently mounted IB and OB, which a real
  deformation cannot be): tangential elliptical u_φ ℓ=2 (ε 1.9–2.5·10⁻⁴, 105 µm at Lr6), a **global rigid tilt about Y
  of −155 ± 20 µrad on all 14 half-barrels**, u_r ℓ=3, ℓ=4, u_φ ℓ=1; plus a localised OB clamshell (relative
  half-barrel motion ΔT_y = +36…+62 µm at Lr3–6, ΔR_x = −200 µrad) and the IB chip TY dipole (span 76/48/26 µm for
  Lr0/1/2, i.e. ∝ 1/r). The 0th moment is constrained, the 1st is not; with IB stave RX removed the mode moved into the
  measured directions as a z² bow of the chips (chip TZ +23 → −10.6 → +12.5 µm).
- **Implemented:**
  1. `pinChildrenMeanNoCross`: the mean equation with the jacobian cross-terms dropped, so only the children's own
     same-named DOF enters and no rotation can pay for it. Do not request both pin forms on one volume (14 of 849
     equations were rank-deficient when both were set at the envelope and the OB half-barrels). It cannot see a global
     rigid shift or tilt (cos φ / sin φ pattern, plain mean 0).
  2. Generic harmonic families `radialHarmonic`/`tangentialHarmonic` (u = ε·r·cos/sin ℓφ, ℓ = 1…4; the factor r is the
     measured shape: ε coherent across layers) and `globalTilt_x/y`; equations indexed by a flat index
     (`Volume::NGlobalEq`), flaggable one by one; propagated to `WeakModes.cxx` and `drawWeakModes.C`.
  3. `ITS_RB_v2.json`: IB chips fixed, IB stave RX/RY restored (the stave tilt is the physical parameter), stave and
     half-stave RZ fixed (buys ~25 µm of unmeasured displacement at a 41 cm lever arm in every constraint),
     `pinChildrenMeanNoCross` at the envelope and the OB half-barrels, the global-mode set at stave level. NVGB 2427,
     803 constraints (21 global modes), full rank.
  Validation of the new equations on `solA1Iv0GC`: Σcp/Σ|c| ≈ 0 where already constrained; −44/+49 µm
  `tangentialHarmonic2`, −41 µm `globalTilt_y`, +34 µm `radialHarmonic3`, −19/+19 µm `radialHarmonic4`.

## 2026-10-12: `solA1Iv2GC` (v2) in checkResid; what needs DOFs distributed in z

- The apparent growth of the OB dy-vs-φ scatter in the first v2 PDF was a binning mismatch (30 φ bins in the V10n
  hman files vs 100 in MP2). At equal binning v2 is better than V10n: dy Lr3–6 11.8/11.1/28.1/7.8 → 8.5/8.5/19.7/6.5 µm,
  dz 11.7/9.7/23.7/13.9 → 3.8/2.9/8.9/2.8 µm; the same in pp B0 and OO B+.
- Inside an OB half-stave, the per-chip dy RMS is still 12–24 µm, dominated by an offset between the two chip rows of a
  module (rows 7–13 vs 0–6: mean −10…−22 µm), reproduced in pp B0 and OO B+ (per-chip correlation 0.73–0.84); no v2 DOF
  can touch it (→ OB chip TX, see 2026-10-22).
- The large-scale Z/tgλ structures (checkResid p.3/4/7/8) are identical for V10n and v2 and in both datasets: the fit
  neither made nor tried to remove them, since below the stave everything is fixed and a rigid stave only makes
  structure constant or linear in z. Fitting every sensor's mean dy, dz on {1, z_loc, tgλ, z_loc·tgλ}: IB: the 3 cm
  sawtooth is an in-plane rotation of each chip, the same on all staves (Lr0 dy/dz_loc −3.5…+2.5 µm/cm for chips 0 → 8);
  end chips carry the stave-end deviations (dy −2.8/−4.9 µm on chip 8 of Lr1/Lr2, dz +5.6/+2.4 µm on chips 0/8 of Lr0);
  a normal displacement Δn gives dz ≈ Δn·tgλ with tgλ up to ±5 at the Lr0 end chips, so normal positions are measured
  at the stave ends and unmeasured at z ≈ 0. OB: features at the module scale (21 cm) on the outer modules, a module
  rotation about the normal (Lr3 dy +25 µm over 14 cm) and a bow-like odd dz vs tgλ (up to +45 µm at tgλ = 2, Lr3);
  only ~200 hits per chip, so per-chip fits are ill-conditioned. Lr5 dz is anomalously broad (RMS 350 µm vs 220–245 µm).
- ⇒ **v3 idea:** free IB chip `TX,TZ,RY` + `TY` with a ~5 µm prior, OB module `TX,TZ,RY` + `TY` with a 30 µm prior, drop
  stave/half-stave RX (a tilt would again be a TY ramp of the children).
- **New weak-mode family.** For a straight track from the vertex z = r·tgλ, so fields r·f(φ, tgλ) (rφ, z, r) are
  absorbed by the track's φ, tgλ, curvature (invisible at B=0), and f(tgλ) by z0, broken only by the vertex. The
  existing modes cover only the t-independent members, which sufficed while every free DOF sat at z = 0. ⇒
  `radialPolar`, `tangentialPolar`, `longitudinalPolar` (u = r^p·(z/r)^k, p ∈ {0,1}, k ≤ 2, duplicates of existing
  modes excluded; 14 equations, `GlobalPolarKMax`; rotation ω checked by finite differences), plus `zScaling`.
  `bowing` (Δr = εz², one ε for all layers) is not a null direction; its null counterpart is `radialPolar_r0t2`. The IB chip
  TY dipole is `radialPolar_r0t1` (Δr ∝ z/r).

## 2026-10-12: v3, two bugs (pede grouping crash, void `WeakModesDiag` fit B)

- **pede crash with long constraints** (`free(): invalid next size`, v3 with up to ~9000 terms per equation). A
  bounds-checked build of Millepede-II 4fd638f67f locates it in `grpcon` (`pede.f90:1902`, `globalParCons(0)`):
  constraints are grouped in the order of their lowest parameter index; a constraint joining several earlier groups
  relabels only its direct neighbours, which can leave an earlier group empty, and the redundancy check then indexes out
  of bounds. A replica of the algorithm gave v2: 436 groups, one empty (survived by luck); v3: 3 groups, two empty.
  Workaround: `Volume::writeGlobalModeConstraints` gives every mode equation the lowest free rigid-body label as an
  anchor with coefficient 1e-12 (not 0: pede's reader silently drops zero factors), so pede processes these equations
  first and forms a single group (`addPedeGroupingAnchor`, `minFreeRigidBodyLabel`). Any other long constraint (ray
  modes) needs the same anchor.
- **`WeakModesDiag` fit B was void** (also in v2): `Eigen::BDCSVD` on a design matrix exactly rank deficient by
  construction (`curl` and `globalTilt` duplicate the rigid rotation columns) returned NaN singular values (v2 rank 12,
  v3 rank 0). `JacobiSVD` gives rank 42/45, the three missing being exactly those duplicates. Metric B values in earlier
  `weakModes.json` are void; metric A was unaffected.
- **v3 fit** (`solA1Iv3`, 10454 parameters, 2010 constraints at rank): χ²/ndf 1.025 vs 1.12, objective −2.8 % vs v2, but
  the corrections grew a lot (sensor displacement RMS rφ IB 6–7 → 12–14 µm, rφ OB 20–45 → 33–85 µm, z OB 7–14 → 30–66 µm;
  Lr5 module TX up to 864 µm) while per-chip checkResid residuals are 2–4 µm (IB). Binning the sensors in (φ, t = z/r)
  cells and dividing by r: 87 % of the variance of dz/r is common to all seven layers (70 % already in v2 at a third of
  the amplitude), i.e. Δz = r·g(φ, t), and rφ/r is common within the IB (0.99) and within the OB (0.97): the **ray
  modes**, a whole function of (φ, t) per component, which short lists of polar/harmonic modes cannot cover. checkResid
  is blind to them by construction. Options considered: per-cell ray constraints, priors at the placement tolerance,
  data breaking the degeneracy (cosmics, tracks not from the vertex).

## 2026-10-12: v4, `rayModes` clause and priors; IB stave RY dropped

- **`rayModes` clause** on the detector envelope: sensors binned in (φ, t = z/r) cells (24 × 16 over |t| ≤ 4 gives 720
  equations); per cell and component (rφ, z, r) one equation says the cell's mean angular displacement seen from the
  vertex vanishes, with every free DOF on the sensor's path to the root entering through the sensor's linearised
  displacement (finite differences of the same `AlignParam` matrix used to apply corrections, so conventions match by
  construction). Cells whose sensors span less than 1 cm in radius (a single layer) are skipped, moving one layer is
  measurable. Must not be combined with global modes lying in the ray span (`curl`, `radialScaling`, harmonics,
  `globalTilt`, p = 1 polar terms): near-degenerate constraint set; v4 keeps only `twist` and the p = 0 polar terms.
- **Priors** (assumed tolerances, not survey numbers): IB chips TX,TZ 10 µm, TY 5 µm; OB modules 30 µm.
- **IB stave RY dropped:** with it free, the fit expressed a common in-plane rotation of a stave's chips as stave RY plus a
  compensating chip-TX ramp (chip TX RMS 32 µm against its 10 µm prior, correlation with RY·z 0.88), the same double
  representation as RX before; without it chip TX RMS 15 µm, χ² slightly lower with 48 fewer parameters.
- Result (`solA1Iv4`): 2655 constraints at rank, one pede group; χ²/ndf 1.030; all-ITS sensor displacement RMS 104 → 42
  µm (v2: 59), OB rφ 13–20 µm, OB module TX RMS 22 µm (max 91); cost 0.6 % of the χ² that v3 gained. Left: an
  anti-correlated Lr3-vs-Lr6 pattern in rφ/r and dr (−0.97, −0.80), zero mean per cell, sagitta-like (∝ r²), absorbed
  by curvature when B ≠ 0 (to be broken by B=0).
- **checkResid on v4:** the OB improves, but the IB and vertex panels get worse than v2 (Lr0 dy vs Z 1.7 → 4.6 µm,
  Vtx dz vs φ 1.8 → 5.4 µm, Lr6 dz vs Z 8.7 → 15.8 µm). The Lr0 dy-vs-Z sawtooth is the new IB chip RY: a common rotation
  per layer of +4.97/+1.15/−2.26·10⁻⁴ rad at Lr0/1/2, whereas the V10n in-chip dy slope that checkResid measures is
  +0.09/+0.02/−0.53 µm/cm. Ruled out: rotation sign/pivot convention (`AlignParam` is right-handed and active, as the
  derivatives), wrong application (`algdump.root` shows the chips rotated exactly as fitted, nothing compensating),
  the IB part of the ray cells (not a null direction since σ(z_vertex) = 4.9/5.4 cm; v5 = v4 + `rMin` 10 cm for `rayModes`
  gave the same χ² and chip parameters; `rMin`/`rMax` keys stay as options). The fit (GBL on Mille data) and the
  reconstruction (KF in checkResid) disagreed at IB chip level — **this was the cluster-x bug of 2026-10-20/21**.

## 2026-10-20 … 10-21: cluster-x fix

`DetectorITS::prepareData` stored the nominal sensor reference x (`getSensorRefX`) as the x of every cluster, the fit
propagating to that x; checkResid/`refitITSTrack` use the cluster's own tracking x. They coincide only if the chip plane
is at constant x, but the V10n IB chips are pitched about the local x (dx_trk/dz_loc = +2.3/+0.6/−1.3 mrad for Lr0/1/2,
up to ~35 µm over a chip), leaving dy = tan φ_inc·θ·z_loc and dz = tan Φ_z·θ·z_loc, absorbed by a common chip RY
(+480/+104/−234 µrad) and the sawtooth. Fix: `double x = trkXYZ.X();` in `prepareData` (ITS3 tiles keep their own branch);
chip RY per layer −37/−58/+26 µrad afterwards, IB dy residuals flat to < 1 µm. Details:
`doc/handovers/handover_patterns_afterFixX.md`.

## 2026-10-21: `milleSplit` first result invalid (mean vertex fixed)

First result of `macro/milleSplit*` on `/data/devAlg/mille{B0,BPlus,BMinus}` (251k/217k/235k records): split − rigid
Δχ² = 88 019 / 101 015 / 95 372 (2592 extra parameters); a single y-only incidence term β (∝ tan φ_inc) per sensor carried
80–95 % of it (β ≈ +8…+18 µm, per-sensor scatter 35–115 µm rms). **Invalid:** the tool kept the mean vertex fixed at (0,0)
while the 2025 beam is at about (+0.3, −1.8) mm, which pulls every vertex by ~40σ transversely and fakes an rφ-only chip
term. Fixed by freeing the mean-vertex calibration globals in every model (see also the memory note on offline Mille
fits). The checkResid view (Lr0 end-chip dy-vs-Z excess, vertex "vortex" at |zv|>12, the missing dz partner of
dy ∝ tan φ_inc) contradicted the premise of the 2026-10-22 end-chip handout (pooled RY "endChipTilt", deleted). A rerun
with the corrected tool, also without chip RZ in the rigid set, is pending.

## 2026-10-21 … 10-24: OB chip-row offset, HB scissor, IB end chips

Summaries only; the full story is in `doc/handovers/handover_OB_22_10_26.md` and
`doc/handovers/ib-endchip-rphi-incidence.md`.

- **v5…v10 (10-21/22):** ITS_RB_v5bow…v10. v10 (OB stave RZ free + per-layer `globalModes`) changed nothing: the extra
  `globalModes` lay inside the `rayModes` span. OB dy-vs-φ patterns are a rφ offset between the two chip rows of an OB
  module. Optional weighting of the automatic constraints by statistics (`useStatWeightedMeanConstraints`,
  `ProcessingStats`, 10-22).
- **v11 (10-22):** OB chip TX freed removes most of the chip-row offset (Lr3–6 rows). Open: chip TZ, TX/module-RY
  degeneracy, B0-only n = 2.
- **OB half-barrel Y scissor (10-23/24):** v12 (transported HB pin replacing the NoCross pins, module RY fixed, chip TZ
  free) was worse: the transported pin must complement the NoCross TX/TY pins, never replace them; OB modules move along
  the ray, so module TY acquires a z pattern with TZ ∝ TY·z/r. v14 pins the translations at the half-barrel with
  `pinChildrenMean` on top of the NoCross pins; the scissor escaped through the module RY cross-term (mean module TX paid
  by a fan of module RY ∝ z; half-stave pin's contributor walk stops at the staves, `collectMeanContributors`). v15 fixes
  module RY (kills the scissor at +641k χ², builds a per-layer OB bow the data want).
- **IB end chips (10-24/25):** a rigid shift + RX tilt of the end chips (Lr0 chip 0, z>0 end). v13/v13b (chip RX freed) did
  not move them: pede's `globalModes` equations, written over all of ITS including the IB, forbade the corresponding IB
  deformation. `ITS_RB_IBv0` restricts `globalModes` to the OB; IBv1…IBv3, v16 (= v15 OB + IBv3) follow. IB chip bowing
  shows up as dz V-shapes vs Z.

## 2026-10-25 … 10-26: group modes, sensor-projected coefficients, regularisation, v17/v18

- `groupModes` clause (per-group mode equations over whole subtrees at any level, named groups) and the `globalShift`
  mode: a bow that cancels between the parts of a flagged set escapes a single global equation (in v15/v16 the OB bowed
  radially by +12/+13 µm on Lr3/Lr4 and −15…−17 µm on Lr6 at the stave ends).
  Details: the OB scissor escaped a stave-level `pinChildrenMean` through module TX + RY, `globalShift` per half-barrel
  closes that route; v17 drops `bowing` from the global list (per-layer group equations would tile it) and uses
  `groupModes` bowing on the staves of each layer (staves free in TX,TY,TZ,RY), with `groupModesRelToRoots` keeping the
  data-measured stave radial offsets free.
- Mode-equation coefficients are by default projected on the displacement a DOF gives to the **sensor box corners of its
  subtree** and are root-relative (`AlignParams.modeSensorProjection`); the older "mode evaluated at the volume's origin"
  weights levels by their number of volumes rather than by the displacement they cause, and is blind to a volume whose
  origin sits at z = 0 (an ITS stave) while its sensors are not. Check: `globalShift_y` over Lr3 HB0 gives coefficient
  sums −7.69, −7.69, −7.71 at stave, half-stave and module level with the sensor projection (level-independent), against
  −7.69, −15.4, −61.6 with the origin evaluation; the latter reproduces `mp2con.txt` files written before the option existed.
- `Regularize` output option (10-25): transfer to each alignable parent the rigid motion robustly fitted to the
  displacements of its children's corners (see `Regularization.md`), motivated by the Layer-3 HB0 staves, all with
  RZ ≈ −22 mrad (a "turbine" pattern) in solA2IBv3.
  In solA2IBv3 transferring the median RZ to the half-barrel as a rotation about the beam axis forced lever-arm
  compensations ω·r ≈ 22 mrad × 19.6 cm onto the staves (±4.7 mm instead of ±1.8 mm); the bounding-box corner fit
  leaves the −21 mrad RZ in the staves and their translations drop to 0.1–0.4 mm (mean child-corner displacement
  179 → 68 µm with all levels selected).
- v17 (module RY free + `groupModes globalShift` per HB + per-layer bowing), v17N/v18 (projected coefficients): the
  scissor is killed; v18 preferred.

## 2026-10-26 … 10-31: multi-track PV modes, cosmics, new GBL, IB/OB kink

- Mode 4 for multi-track PV constraints (10-26); cosmic tracks read and added (10-27/29); misalignment tests
  (`misAlgJson`, 10-29); debug tracks (`debugTracksFraction`, 10-29); a workaround for a GBL `scatDataIndex` bug (10-29)
  was removed again once the fixed GBL was adopted (10-30/31).
- The ITS3 closure test formerly driven by `doMisalignmentLeg/RB` is replaced by `misAlgJson` with `--output MisRes` /
  `MilleRes` (same linearisation-level approximation for the Legendre mode), 10-29.
- v18 OB rdphi cells built an IB/OB n = 2 kink; v19 (IB `tangentialHarmonic` gauge) removes it at the price of pede χ² +51 M
  on the same data; v19s/v19rmc test the DOF set and combined rdphi cells (`rayModes` as an array of equation sets,
  `combineRanges`): OB-only dz,dr cells (rMin 10) plus combined rdphi cells over IB + OB (`rEdges [10]`) with IB
  `tangentialHarmonic` modes pin IB and OB separately against the relative-rotation (n = 2 kink) mode.
- v19 pp B0 checkResid shows an IB/OB kink (dPar2 n = 1, 2 up to ~230 µrad at |tgλ| > 1.2, sub-tracks crossing at
  R ≈ 12 cm). A linear response model of dPar2 to the hit rφ shifts, fitted on V10n/v18/v19/v19rmc, gives the OB
  ray rotation about 12 cm that removes it; applied to v19 as OB chip TX (`cure012`, 10-31) it brings pp dPar2 to
  ≤ 34 µrad but worsens OO B+ by the same amount, so the pp/OO kink difference is not geometric. Tools:
  `macro/kinkMap.C`, `macro/kinkResponse.C`, `macro/makeKinkCure.C`, `doc/resToCCDB.sh`
  (see `doc/handovers/kink_cure.md`). pede with the labels fixed at the cure costs Δχ² = +0.73 M (0.05 per record, equal
  in B0, B+, B−): the Mille data mildly prefer v19 independently of the field, the opposite of the pp checkResid. Removing the PV point
  from the checkResid IB sub-track (`checkresid.addPVAsCluster=false`, 11-01) changes the kink by ≤ 3 µrad for V10n,
  v19 and cure012: the kink is in the clusters, not set by the vertex. On pp B+ 562837, next to B0 562862 (11-03), with
  dPar2 constrained to the common IB/OB q/pT (`kinkMap.C` `curvCorr`, replacing the dPar4 regression), v19 shows no
  B0-like kink and the cure makes it worse: the B0 kink is B = 0 specific, not geometric. The pede Δχ² of the cure is
  ~150× the χ² the kink carries, so it does not test the kink. With more B+ statistics and pp B− 564644 (11-04), v19 is flat in B+ and
  nearly in B−, and cure − v19 is the same shift in all fields: the kink is a field-off (even in B) effect, the same for
  V10n and v19. The v18 kink that led to the v19 IB gauge was judged on B0, so v18 is to be rechecked on B±. v18 on B0/B+/B− (11-05): large B0
  kink, B± as flat as v19. The dPar2 response to the layer shifts differs by field (B0: OB direction from Lr3 − Lr4 only,
  pT fixed; B±: Lr5/Lr6 enter and the common q/pT absorbs curvature-like OB patterns), and folding the v18 − v19 shifts
  with each response reproduces the measured B0 and B± changes; dPar4 at B± flips sign with the field. So the B0 kink can
  be a geometric OB pattern that is not linear in r; the 11-04 "field-off only, non-geometric" reading is withdrawn.
- Cosmics: the ITS road of `TrackCosmicsExtended` is a candidate list (without a TOF time the window is the TPC one, so hits
  from many ROFs; `leg` is the half of the cosmic, not the half-barrel; ~95 % of IB and 5–20 % of OB road hits are off the
  track). `AlignParams.cosmiGoldOnly` (default true) keeps only the hits on the straight line of a golden cosmic
  (`CosmicsITSClean.h`, from the 569489 B=0 study: ~18 gold cosmics per CTF file with TOF required), 11-03.
- Unbiased (leave-one-out) residuals `dyUnb`, `dzUnb` with errors, and the cluster `sigYZ`, added to the `gbltrack` debug points
  (`DbgPoint` v2), 11-05. checkResid needs collision tracks with a PV; B = 0 cosmics crossing both half-barrels at non-radial
  angles test the ray-wise OB patterns (the IB/OB kink candidates) that radial collision tracks are blind to, and with few IB
  hits only one-out residuals are usable for them.
- pede on the B = 0 cosmics alone with the labels fixed at each solution (`/data0/devAlg/tests/cosmEval`, 11-06): all Mille
  solutions gain ~130k (4 %) over v10n, so the cosmics confirm them independently. v16 gains least. cure012 beats v19 by 14k (cut) / 32k (no cut),
  ~0.05–0.12 per record, against +0.05 per record for collisions: the cosmics favour the ray-wise OB rotation that collisions
  disfavour (`doc/handovers/kink_cure.md` 6f).
- Combined pede fit B0 + B+ + B− + cosmics in the v18 configuration (`solC1v18`, 11-06). The cosmics gain 127k over v18,
  mostly via stave-end OB chips outside the collision acceptance and a 4 µm IB + mean-vertex shift. Collision checkResid is
  unchanged to 0.01 µm, and the B0 kink stays, yet its pede χ² was ≈ 52 M above v18. Fixed-label evaluations with one pede
  (05.01.07, one file per field) gave v18 = v19 within 0.004 per record. Cause: the outlier down-weighting fix had been
  reverted on epn224, so v19, v19rmc, the pedeEval and C1v18 ran unfixed, while v18 (epn000) had it (χ² ratio 0.894).
  Refits with 05.01.07 (11-07): v19 is 155k *below* v18, so the IB gauge costs nothing. C1v18 is again ≈ v18 and the B0 kink
  stays; its cosmics gain 123k over v18 at a collision cost of 34k (−89.5k combined), so collisions and cosmics are
  compatible at weight 1 (`kink_cure.md` 6g, 6h). The combined fit in the v19 configuration (C1v19, 11-07) is 158k below
  C1v18 on the same records: its cosmics gain 151k over v19 at a collision cost of 54k (−248k combined vs v18). It keeps the v19 OB z-odd c1·z pattern and the end-of-acceptance B0 kink, while the cosmics
  halve the v19 OB s1·z term (`kink_cure.md` 6i). With the cosmics weighted ×3 (C1v19w3, 11-07) the s1·z term vanishes and
  c1·z drops by 15 %, but the B0 kink is unchanged (within 1.3σ), so the s1·z term is not its cause; the OB chip-level
  scatter grows (Lr5/Lr6 dz rms vs v18 23 µm instead of 13). Relative to C1v19 it gains 89k on cosmics but loses 148k
  on collisions (+59k combined at weight 1): the samples pull apart beyond weight 1, and C1v19 stays preferred.
- OB dz-vs-tgλ structures (11-07): the standard checkResid Lr5/Lr6 are flat (|tgλ|<1.4) while the IOB (IB+PV extrapolation) ones
  reach 100–250 µm at Lr5/Lr6, growing with R; Lr0–2 flat to ±4 µm. First guess was an IB radial error of ~5 µm. A check on the
  `res` tree (same day) found that in B≠0 most of the IOB signal comes from the estimator, not from geometry. The IB(+PV) sub-track
  has no curvature information (median σ(q/pT)/|q/pT| = 37–60%), and z extrapolated over 35 cm is quadratic in q/pT. Its mean is
  therefore biased by −tgλ·σ_C²·R³/24. At fixed pT, the Lr6 slope is −230 µm/unit tgλ for |C_IB/C_OB−1|>0.3 and −50 for <0.3.
  B0 (straight lines) is free of this bias: Lr3..Lr6 = −9/−13/−25/−35 µm/unit tgλ. Lr3/Lr4 follow from IB−OB Δtgλ ≈ +6–7·10⁻⁵·tgλ,
  which is field-independent and so geometric. Details are in the handover's "Tree check" section
  (`doc/obsoleteNotes/handover_OB_dz_tgl_IOB_07_11_26.md`, merged into `kink_cure.md` 6j on 11-09).
  - 11-09: the OB chip DOFs do not remove this IB−OB slope mismatch, they increase it (B0 par3 87 → 108·10⁻⁶ for A2v19 → A2v20,
    121 with cosmics ×3, 113 in C1v21w3; same ordering in B±). The B0 Lr5/Lr6 IOB excess over the Lr3–Lr4 line shrinks by
    ~5 µm/unit tgλ only in the fits with cosmics, i.e. through the projective component (`kink_cure.md` 6j).
  - 11-09, per-chip residual maps (`macro/drawChipResidualMaps.C`, C1v21w3): the chip-to-chip structure at large |Z| is
    mostly statistical (run-to-run correlation 0.1–0.35, χ²/n ≈ 2 at all |Z|). The significant part is stave-common and is
    the same with and without cosmics (A2v20 = C1v20w3). Candidate: the v17+ sensor-projected gauge (per-layer `bowing`,
    OB `radialPolar_r0t0/r0t2`, `longitudinalPolar_r0t1`) pins exactly the stave-common odd-in-tgλ dz shapes
    (`kink_cure.md` 6k).
  - 11-09, reduced refits on top of C1v21w3 (`/data0/devAlg/tests/reducedFit`, all fixed except a chosen subset) do not
    confirm the gauge candidate. Releasing those gauge equations with the OB modules free (S1, S2) changes the sigmoid
    little. Also freeing the end-module chips (S3) moves them by tens of µm and trades the odd part of the sigmoid for an even
    one, while the GBL kinks are only redistributed. The mean kink pulls are ≤ 0.06, so the sigmoid costs pede only a few k χ²
    per 2000 TFs: the fit has almost no lever on it (`kink_cure.md` 6k).
  - 11-10, the same refits on new collision data, with B0 tracks at an assumed 1.5 GeV and B± at pT > 2, with and without
    the B0 collisions (S*R, S*RR), give the same sigmoid and the same end-chip moves (correlation 0.85–0.94). Reducing
    the GBL scattering freedom does not give the sigmoid a χ² weight (`kink_cure.md` 6k).
  - 11-10, `AlignParams.tgLCut` was added to write edge-only Mille data (|tgλ| > 1.2, ≥ 4 ITS clusters, B± pT > 1.5).
    Boosting it with the bulk free (S3R) distorts the bulk. With only the OB stave ends free (S4R) it halves to removes the
    +tgλ edge sigmoid and most of the IOB edge kink. The central IOB dtgλ wave, the B+ vertex dz-vs-tgλ slope and the
    Lr0 |z| > 12 cm dY rise stay (`kink_cure.md` 6k).
  - 11-11, the IB z-stretch on C1v21w3 (ε = −1.2·10⁻⁴) removes the central IOB dtgλ wave but builds a dz(R = 12 cm)
    slope vs Z that the unstretched geometry does not have. The wave pivots near R ≈ 12 cm, so it is not an IB z-scale
    about z = 0 (`kink_cure.md` 6k).
  - 11-12, freeing only the IB end chips (chip0/8 TX, RY, RZ) on S4RBis with IB edge data halves the Lr0 dY rise at |z| > 12 cm
    without degrading other residuals. The fitted rφ shift ramps over the staves of each half barrel, instead of being
    uniform (`kink_cure.md` 6k).
  - 11-12, freeing chips 1/7 too (IBEdge2) gains nothing. What remains at the Lr0 stave ends scales with the rφ incidence:
    it is an out-of-plane displacement of the outer ~1 cm of the Lr0 end chips (≈ 7–14 µm), which TX/RY/RZ cannot
    absorb (`kink_cure.md` 6k).
  - 11-12, fixing the Lr5/6 Module1/5 (S5R) does not remove the Lr5 dz structure that S4R/S4RBis build at z ≈ +41…+47 cm,
    and costs +464k. The structure sits at tgλ ≈ 1.3–1.4, where tracks cross the inner part of the Lr3/4 end modules, so
    the edge correction itself, through the tilt of those modules, is the likely cause (`kink_cure.md` 6k).
  - 11-12, restoring the 30 µm module translation priors (S6R) leaves the 0.1–0.3 mm slides of the OB end modules along
    the IP ray almost unchanged (−10%) and all residuals within 0.5 µm. The slides are held by the data (≈ 10 µm per DOF),
    not by prior softness. Pede pays +34k, almost all of it in the prior term (`kink_cure.md` 6k).
  - 11-12, fixing the end-module translations at C1v21w3 (S7R) costs +1.17M, almost all in the track data, and loses
    the last part of the edge cure (Lr5 dz at tgλ = 1.9: 4 → 16 µm in B0). The 1.3–1.4 band stays, so the slides are
    needed and do not cause it. The cosmics agree: +152k against S4RBis (`kink_cure.md` 6k).
- v10n OB chip out-of-plane (TY) and longitudinal (TZ) corrections (11-07). They are carried unchanged into all our
  solutions, since OB chips are free only in TX, and many look unphysical (|TY|, |TZ| > 100 µm). All chips of a module share
  the same rotation, so only the chip translations scatter. Net chip displacements from the ideal geometry confirm that the
  scatter is real: it is not one level compensating another.
  - Chips without data (2.7k OB chips with < 100 tracks in the C1v19 pp B0 + B+ + B− checkResid samples, mostly at the stave
    ends) carry most of the outliers: their net z deviates from the module median by 210 µm (MAD).
  - For chips with data the within-module scatter is 33–36 µm rms in modules without such chips. It is 75 µm (TY) and
    126 µm (TZ) in modules with some.
  - Per-chip residuals do not correlate with it. The per-chip ⟨dz⟩ has an rms of 11–16 µm (3.5 µm error), and the
    regression on the v10n TZ deviation is 0.00 ± 0.02, also for the 1600 live chips with |TZ| > 100 µm. For TY (from the
    dz-vs-tgλ slope) the regression is ≤ 0.1, up to 0.3 in Lr3 HS0.
  - So the data support the v10n chip offsets of live chips at the 10–15 µm level, except possibly for coherent patterns at
    the acceptance edge, which the interpolation does not see. The values of chips without data cannot be corrected by any
    fit.
- v20 (11-08, `doc/ITS_RB_v20.json`: v19 plus OB chip TY, TZ, with priors of 30 µm and a stat-weighted module mean) was fitted
  with cosmics ×3 (C1v20w3). It is 4.84 M below C1v19w3 and rejects 32k fewer records. The OB dz-vs-tgλ sigmoid shrinks
  and sets in at larger |tgλ|; the Lr6 one, which was leakage of Lr5, disappears.
  - The chips move mainly along the direction projective from the IP, ΔZ = tgλ·ΔR: 30–45 µm rms for live chips and up to
    120 µm for chips without data. Collision tracks barely constrain this direction.
  - The combination the collision tracks measure, ΔZ − tgλ·ΔR, is mostly stave-specific (stave-to-stave rms 25–40 µm at
    |tgλ| > 1.4). That part of the sigmoid is therefore geometry, not a universal incidence bias.
  - The part common to all staves is odd in tgλ, ≈ 20–35 µm at |tgλ| ≈ 1.8, with the same sign at Lr5 and Lr6. It could
    still be a cluster-z incidence bias, since chip TY + TZ absorb any function of tgλ locally.
  - The B0 n = 2 kink is unchanged. The OB s1·z term reappears with the sign opposite to v19 (+26 µm at Lr5/Lr6 vs v18).
  - cosmEval: the cosmics gain 1.04 M (35 %, nocut −2.41 M) and the collisions 1.73 M vs C1v19w3 (−2.77 M combined at weight
    1). Both samples now agree, unlike in C1v19w3, so the chip moves (including the projective component) are supported by
    tracks not pointing to the IP. An independent check (v20 without cosmics) is pending.
  - (`kink_cure.md` 6i.)
  - The v20 steering files (C1v20w3 and A2v20) were regenerated without `AlignParams.statInFile`, so the `weightedMean`
    rule fell back to the equal split. A2v20 (v20, no cosmics): −1.78 M vs A2v19. It reproduces C1v20w3 on the combination
    the collisions measure, c = ΔZ − t0·ΔR (corr ≈ 0.9). Its projective component is half as large: that component in
    C1v20w3 is driven by the cosmics.
  - cosmEval of A2v20: cosmics −345k vs A2v19 without being in the fit, an independent confirmation of c. C1v20w3 gains a
    further 932k on the cosmics for +255k on the collisions (v19: −241k for +202k), so the cosmics fix the projective
    component at a small collision cost.
- v21 = v20 + OB chip RX/RY/RZ (`solC1v21w3`, cosmics ×3): −3.28 M vs C1v20w3, of which −2.92 M collisions and −0.12 M
  cosmics at weight 1. The gain shows in the checkResid widths and φ-uniformity of the OB dz (core σ −1…−3 µm, spread of
  the dz means vs φ halved), not in the layer-averaged means vs tgλ: the OB sigmoid is unchanged (its edges at Lr3/Lr6
  slightly worse). (`kink_cure.md` 6i.)

## 2026-11-11 … 11-13: material before the last point, energy-loss sign of cosmics, jacobian step, charge-less clusters

Context: PbPb cosmics with the field on (run 568041), TPC with TOF points at both ends, unbiased TOF residuals from the
`gbltrack` debug tree. The TOF y pulls were large (⟨pull²⟩ 5.6), twice as large on the bottom leg as on the top one;
cosmics with ITS points had ⟨pull²⟩ ≈ 1.4 with the same TOF hits.

- **Material before the last point dropped.** The last point of a trajectory carries no scatterer (`hasScatterer`
  requires `ip < np - 1`), and the step to it was split only above `splitMSThreshold` (5 mrad, i.e. low momenta), so
  the material on the way to it was lost: for a TOF point the TPC outer wall, the TRD and the TOF. 97 % of the cosmics
  had no scatterer between the last TPC point and the bottom TOF (the track error there 0.13 cm instead of 0.16 cm).
  The step to the last valid point is now always split when it crosses material, the scattering of the whole step on
  the mid point (in the pre-step frame, or in the frame of the last point if the mid point cannot be reached in the
  first); if neither works the step stays unsplit and is counted (`last-step MS lost` in the GBL summary). This also
  acts on collision tracks ending on TOF or TRD.
- **Energy-loss sign of cosmics.** The Propagator takes the sign of the energy-loss correction from the direction of x
  (outward = loss). The top leg of a cosmic is run in the upward parametrisation, so in the KF of the legs it lost
  energy on the way up and in the GBL reference it regained it on the way down. `Track::fitTrack` takes the sign
  (`eLossSign`); the KF of the legs loses energy outward along the bottom leg and regains it back inward and along the
  top leg; every GBL step of a cosmic (time order, top first) is a loss. Collision tracks are unchanged. Bottom-leg TOF
  ⟨pull²⟩ y at 2–5 GeV 5.7 → 5.0, GBL χ²/ndf 1.080 → 1.070.
- **Transport jacobian.** The numerical derivative starts with a perturbation of ±0.05 in snp; at |snp| ≈ 0.85 the
  perturbed track leaves maxSnp after the rotation to the next sector and the whole track was lost. The first step is
  now shrunk (down to `minStep`) before giving up, and a failure at a later extrapolation keeps the best estimate so
  far. Cosmics: propagation failures of the GBL stage 145 → 12 per 60 k TFs.
- **TPC superclusters of clusters without the charge.** Clusters read with qTot = 0 (ClusterNative written before the
  qTot → qTotPacked rename and read by a newer O2) gave a NaN supercluster position and no fit at all; they now get
  equal weights.
- Together, on one cosmics piece (TPC-TOF, ideal map, no selection): GBL fits 10 734 → 11 754, propagation failures
  2106 → 992 (the reference with the charge fix only).

## 2026-11-13: TRD pad tilt, cosmics across the central electrode, fixed DOFs in MilleRes, single-point bottom leg

Found in a code review of `ea32487`; each one checked on the laptop.

- **TRD pad tilt.** `makeTrackletPoint` set the tilt correction to 0 when the track is within one pad length of the
  pad-row centre, i.e. exactly where O2 (`GPUTRDTracker`, `TrackInterpolation`) applies it, and applied it only farther
  away. The condition is now O2's: within one pad length of the row centre and with a track z error σz² < l²/12 (the
  latter excludes 1 of 11 145 tracklets on a cosmics piece with the ideal map). The tilt-corrected y also depends on the z of the pad row, while the z row of the
  derivatives is zeroed for these points (`zFromTrack`): the y row now gets `-tilt * (z row)` where the correction is
  applied (`FrameInfoExt::tiltDz`). Checked by finite differences: the raw tracklet moved by a ±10 µm / ±10 µrad
  correction of each DOF of the chamber and of the supermodule (as `MilleRes` applies it), the measurement redone; all
  12 columns agree with the analytic ones at the track point (100 % of 1500 points within 1 %, TOF strip and
  supermodule as well). Cosmics with TRD on a calibrated TPC (4 pieces, 162 cosmics with TRD): TRD y ⟨pull²⟩ per layer
  1.35 / 1.22 / 0.88 / 1.35 / 1.62 / 1.13 → 1.23 / 1.15 / 0.82 / 1.29 / 1.60 / 1.13.
- **Cosmics crossing the central electrode.** With the ideal TPC map, the clusters of one pad row on both sides of the
  central electrode (sectors s and s + 18) have the same alpha and X. The zero step between them has an identity
  jacobian, rejected as "Near jacobian idendity": the whole cosmic was dropped (≈ 85 per cosmics piece, exactly the
  cosmics that link A and C). Such a frame is now a 2nd measurement on the previous GBL point (`DbgPoint::SamePoint`).
  When such frames end the track, the last GBL point is the first of them: it gets the split of the last step and no
  scatterer (GBL ignores a thin scatterer on the last point). One piece (TPC-TRD-TOF, ideal map): identity errors 83 → 0,
  fits 11 523 → 11 617; 105 same-point measurements, none on the last frame.
- **Fixed DOFs in MilleRes.** pede reports a fixed parameter at its preset value (`startFromMilleRes`), and
  `readMillepedeResults` keeps it, but the writers required a free DOF: a restart with the parents fixed exported the
  children only. Fixed DOFs with a non-zero value now go to `result.json`, the CCDB objects and the weak-mode
  diagnostics; nothing changes without such values. Test (TRD supermodules fixed at TX = 0.05 cm, chambers free):
  `result.json` 521 → 539 entries, the supermodules moved by 0.05 cm in the CCDB object, chambers unchanged.
- **Single-point bottom leg of a cosmic.** The step between the legs is not split, and with one bottom-leg point it is
  also the last step, whose point carries no scatterer: the interior material was lost (and not counted). It now goes
  on the last top-leg point, combined with the scatterer there. Those cosmics (0.6 %): χ²/ndf 5.46 → 4.33, ⟨pull²⟩ of
  the lone point 116 → 60.
- All four together on that piece (w01_0, TPC-TRD-TOF, ideal map): 11 523 → 11 611 fits, identity errors 83 → 0.

## 2026-11-14: TRD tracklet z is the pad-row centre

- `solB0A1` (B0 + B± data, TRD supermodules free, no constraints): `millepede_labeled.res` gave TY of the TRD supermodules
  of −1070…+1088 cm (e.g. sm00 −438, sm17 −839), while TOF came out small. TY of a supermodule is a shift along the beam.
  Cause: the TRD point took its z from the track (`zFromTrack`, since `0ee2cc9`), so the z residual was identically
  zero, its derivatives were zeroed, and a beam-axis displacement was seen only through the pad tilt (dy/dz = tan 2–3°).
  O2 (`TRDGlobalTrackingSpec.cxx`, Kalman update) uses the calibrated tracklet z, i.e. the pad-row centre, with σz² = l²/12.
  The point now has z = row centre (`traXYZ[2]`, which carries the chamber alignment) + `TRDNonRCCorrDzDtgl`·tgl, the z
  derivatives are kept, the tilt term on y is unchanged. `zFromTrack` removed; the KF refit also no longer shrinks σz with a
  no-information z update, and the ndf counts 2 coordinates per TRD point. Not yet rerun on `solB0A1`.
- Cross-check of the tracklet point with the O2 Kalman update (`TRDGlobalTrackingSpec.cxx`): the z of non-row-crossing
  tracklets is corrected with `getZCorrCoeffNRC()` (1.4 per unit tgl) in O2, our default was 0 — harmless with z from the
  track, a z bias once z is the row centre; `AlignParams.TRDNonRCCorrDzDtgl` now defaults to the O2 value (<-990). O2 (default
  `useAngularPull=3`) also increases σy with the angular pull and shifts y by `-pull*getCorrYDy(snp)`; both are now
  applied (`AlignParams.TRDUseAngularPull`, 0 = off). Still different from O2: chamber occupancy, pile-up y correction and error.
- The TRD tracklet error parameters (`trkltResRPhiIdeal`, `trkltResVsTanPhiMisalign`, pile-up ranges) come from the
  `GPU_rec_trd.*` configurable params, not from `AlignParams`: to reproduce the errors of the reconstruction, pass the same
  `GPU_rec_trd.*` keys to the workflow.
- `weakModes.pdf` of `solB0A1` showed TOF amplitudes of up to 4e7 µm (`bowing`, `radialPolar_r*t2`, `twist`), while the TOF
  corrections are a few mm and `rmsDisplacement` is 3.3 mm. TOF is a thin cylinder (r = 370–383 cm), so `bowing`,
  `radialPolar_r0t2`, `radialPolar_r1t2` (and `twist`/`tangentialPolar_r0t1`, `radialPolar_r0t1`/`radialPolar_r1t1`) are
  the same field (correlation ±1.0000, conditioning 6e-17): the fit with a 1e-8 SVD cut returned huge amplitudes cancelling
  each other. The SVD cut is now 1e-3 and the diagonal of the resolution matrix is reported per mode (`resolution`,
  `determined`); modes with resolution < 0.5 are flagged in the log and drawn in grey by `drawWeakModes.C`.


## 2026-11-19: TRD/TOF residuals of `solB0A1`, chamber DOFs for the next iteration

- `solB0A1` (sectors only, ITS fixed, B0+B±+cosmics) vs its start `best/IBEdge`, from the unbiased residuals of `trdTofResid.C`:
  TRD sector z offsets of 1–2 cm (sm03–06 +13…+17 mm, sm13–14 −11…−16 mm, all layers and fields) and the common −0.9 mm dy
  offset are gone; the chamber-in-sector dy-offset spread went 0.4–0.6 → 0.23 mm (stat. error 0.02–0.04 mm, field-consistent,
  corr 0.6–0.8), the per-sector dy-vs-tanφ slopes of sm12–16 (+1…+6 mm) went to ≤ 1 mm. Solution: TRD TX +6.6 mm and RY
  +2.4 mrad in every sector (a 2 mrad rotation about the beam), TY −9.1 mm·sinφ (a tilt), TZ −8.9 mm·sinφ − 4.6 mm·cos2φ with
  no matching rφ term (bottom sectors sm12–15 out by 9–15 mm).
- Left: L4/L5 dy-vs-tanφ slope −0.5…−1.5 mm at B± (radial-like, ≈ −0.5 mm at B0); chamber dz-centre spread 2.5–3.4 mm with
  poor field consistency; chamber dy offsets correlate with ±tan 2°·dz (alternating per layer, corr 0.56 at the start), i.e.
  chamber z enters y through the pad tilt. The apparent in-chamber dz-vs-tgl slope (−1…−2 cm/tgl, also in v10n) is an
  edge-bin effect: the inner tgl bins are flat. TOF: dy vs snp is a step at snp = 0 of ±2.5–3 mm at B± (negative slope at B0),
  end-slice dz offsets of ±1 cm at B± only — non-geometric; TOF sector RY came out +4.3 mrad on average with TX only +1 mm.
- pede rejected 28.5 % of the records (2.6 % in the IBEdge ITS fit, up to 45 % in B0 files), jumping from 28k to 1.46M when
  the cut factor reached 1. Unbiased pulls of accepted tracks: ITS 7–12 % beyond 3σ, TOF y 9–10 % at B± (core 1.1–1.3), TRD y
  core 0.4–0.6. The mean vertex was fixed at the reference (0,0) while the beam is at (+0.34, −1.82) mm.
- Cause of the rejections: the composed (multi-track PV) records. In the `Mille_IBEdgeS4R` debug trees (mode 2) 98 % (B0) / 89 %
  (B+) of the composed records exceed the 3σ χ² quantile (χ²/ndf ≈ 7, rising with ndf), the single tracks 38 % / 12 %; the
  accepted pede records have ⟨ndf⟩ 26–32, i.e. mostly single tracks. Their excess χ² sits in the kinks at ITS layer 0. The
  recorded prior is the CCDB mean vertex, (−0.54, −0.05) mm with σ ≈ 50 µm, while in the IBEdge ITS frame the beam (and the
  refitted vertices) is at ≈ (−0.20, −1.87) mm, which is the IBEdge pede correction (+0.34, −1.82) mm. With the mean-vertex
  labels fixed in `solB0A1` the 37σ pull remains in every composed record. The tail fraction per TRD chamber is uniform and
  uncorrelated with the chamber residuals. The ProcessData check runs (mode 0, per-track prior, no `mvbias`) carry the same pull.
- `solB1A1` (`ITSEnvTRDTOFch_RB.json`, mean vertex free): MV fitted to (+0.333, −1.813) mm per slot as in IBEdge; rejections
  22.3 % (28.5 %): B± 18–20 → 10.5–11.3 %, B0 42–44 → 35–37 %, cosmics 3.7 % in both. The MV pull was the charge-independent
  ±2σ kink pattern at ITS layer 0 of the composed tracks (sign change at φ ≈ −75°/+105°, i.e. a vertex pulled along φ ≈ 100°).
  The rest are single tracks (B0 36 %, B+ 12.5 % with χ²/ndf > 2.5 in the Mille debug trees) with kink pulls² of 10–19 at
  every scatterer (1.4–2.2 for the good ones): multiple scattering underestimated, at B0 that of the tracks softer than
  `meanPtB0` = 0.7 GeV; a composed B0 record with one such track is rejected as a whole.
- `doc/ITSEnvTRDTOFch_RB.json`: mean vertex free; TRD chambers free in TX, TY, TZ, RZ with priors 0 ± 1 mm / 1 mrad; chamber
  RX/RY kept fixed, since with a free sector the transported mean constraint gives them lever arms of ±240 cm (RX → sector TZ)
  and ±31 cm (RY → sector TX), through which weakly observed tilts could satisfy the constraint; TOF sector RX/RY with
  1 mrad priors, TOF strips fixed.

## 2026-11-19: `milleReplay`, and what `solB1A1` did with the TRD chambers

- Regenerating the `gbltrack` debug trees to validate a solution takes hours. `o2-dev-mille-replay` (`src/milleReplay.cxx`) replays the Mille
  binaries with the solution applied, with pede's local fit (Huber/Cauchy down-weighting) and rejections, and accumulates
  per parameter the profiled gradient and curvature, per input file. All the TRD/TOF binaries take about 3 min; the
  rejection fractions match pede's within 0.5 % (B0 file 36.1 vs 36.5 %, cosmics 3.7 vs 3.7 %).
- `ITSEnvTRDTOFch_RB.json` was written assuming the TRD chamber DOFs are in the TGeo chamber frame (`TX` rφ, `TZ` radial).
  They are in the sensor frame of `SensorTRD` (`TX` radial, `TY` rφ, `TZ` z): the freed `RZ` was the tilt about the beam,
  which enters the supermodule TX constraint with the layer lever arm, while the in-plane `RX` stayed fixed.
- `solB1A1` chambers: radial `TX` RMS 1.9 mm (up to 7.6 mm), rφ `TY` 1.4 mm, z `TZ` 2.2 mm (up to 9.8 mm), `RZ` 4.5 mrad
  (up to 19 mrad), with layer-linear means (`TX` −0.7 → +1.4 mm, `TY` −0.6 → +1.7 mm, `RZ` −3.1 → +4.4 mrad from L0 to L5);
  the 1 mm / 1 mrad priors do not hold well-measured chambers. Replayed per dataset, B0 and cosmics ask to undo the layer
  patterns (L0 radial +1.4 / +2.5 mm, L0 `RZ` +3.5 / +3.3 mrad) and B± for more (−0.2…−1.2 mm, −2.6…−2.9 mrad); per chamber,
  B0/cosmics would undo 20–32 % of the radial and `RZ` values, B± add 8–15 %; the rφ `TY` values are accepted by all four
  datasets (regression slope 0.00 ± 0.02). The chamber z `TZ` is rejected by B− only. The fixed in-plane `RX` would gain
  1.4–3k χ² per dataset, with shifts correlated between B0, B+ and cosmics (+0.58, +0.35).
- Common modes in tension between field-free and B≠0 data at the `solB1A1` optimum: TRD sector rφ (B0 +0.6 mm, B± −0.5/−0.9,
  Δχ² 6k/11k), TOF sector rφ (B0 −1.1, B± +1.0/+1.5, Δχ² 11k/15k), TRD sector radial (B− −2.5 mm, cosmics +4.5 mm, Δχ² 6.7k/7.2k),
  TOF strip normal (fixed; B0 −12.8 mm, B± +4…+6). B− chamber-level shifts do not correlate with any other dataset.
- `doc/ITSEnvTRDTOFch2_RB.json`: chambers free only in rφ `TY` and in-plane `RX` (priors 1 mm / 1 mrad), radial and z fixed.
- `macro/drawLocalFrames.C` drew the TGeo physical-node frames, so `doc/local_frames_TRD.pdf` showed the TRD chambers with
  the supermodule axes (X rφ, Z radial), not the sensor frame their DOFs are defined in. It now draws the DOF frame (from
  the `Sensor*` classes) solid and the TGeo frame dashed; the three `doc/local_frames_*.pdf` are regenerated.

## 2026-11-20: the B on/off rφ tension is TOF relative to TRD, and is already in IBEdge

- At `solB1A2` (`ITSEnvTRDTOFch2_RB.json`), single-group replays showed the common TRD and TOF sector rφ shifts requested
  with opposite signs by the B = 0 data (B0 collisions, cosmics) and the B ≠ 0 data, and B+ and B− agreeing (polarity-even).
  The TRD and TOF global rotations are correlated by 0.5–0.8, so a single-group shift mixes them. `o2-dev-mille-replay`
  now writes the profiled curvature matrix between groups (`_groupH.txt`) for joint fits.
- Joint fit of the TRD and TOF global rotations (sector TX = R·δφ, RY = δφ), 4 files per collision dataset, all cosmics:
  - at the IBEdge reference (recording with `applyTRDshift=false`, fitted mean vertex), every dataset asks for the TRD
    pad-shift rotation: +4.9 / +5.1 / +5.3 mm at R = 329.6 cm for B0 / B+ / B−, +6.2 mm for cosmics;
  - TOF relative to that: B0 −0.7 mm, B+ +1.9, B− +1.6, cosmics +0.5 (at R = 385 cm). At `solB1A2`: TRD +0.3 / +0.0 / +0.2 /
    +0.2, TOF −0.8 / +1.4 / +1.1 / −0.3. The tension is a 2.0–2.6 mm polarity-even TOF rφ offset between B on and off,
    present with the same size before the TRD/TOF fit.
- TRD sector TX and RY are well separated (correlation 0.2–0.3, layer lever arm ±32 cm); TOF RY is weakly measured
  (σ 0.3–0.6 mrad per 4 files) but correlated with TX by only 0.0–0.4.
- An ITS rφ mode ∝ r² (a charge-independent track curvature at B ≠ 0) does not explain it. Imposing it shifts the B on
  requests in the ratio (r_TRD/r_TOF)² ≈ 0.74 and the B0 ones by much less. Removing the B on/off difference would need
  +3…+5 µm at ITS L6 for TRD and −28…−40 µm for TOF. The data themselves ask for −11 µm (B0) and −16 µm (cosmics).
- `gbltrack` debug trees of `Mille_IBEdgeS4R` (10 % of the tracks, IBEdge reference). Each collision dataset is a single run
  (B0 562862, B+ 562837, B− 564644), and the tracks have no TPC points. 57 % of the TOF tracks (B+) are ITS+TOF only: at B ≠ 0
  their curvature is fixed by the TOF point itself, so a TOF rφ shift is nearly degenerate with it, and their unbiased TOF
  residual binned in the KF q/pT is self-correlated (a ±6 mm wiggle around q/pT = 0). At B = 0 they measure TOF against ITS
  directly: B0 +0.2…+0.4 mm, cosmics −0.7 mm.
- The TOF measurement is the centre of the main contributing pad (σ 7.5 mm), so the TOF residual of ITS+TRD+TOF tracks is a
  25 mm box smeared by the 3.7 mm (B0) or 4.6 mm (B+) prediction error. At B0 the box is flat (−4.9…+21 mm, centre +8.2).
  At B+ and B− the right edge is the same within ≈ 0.5 mm, but the box carries an extra narrow peak at 0…+5 mm. The medians
  then differ by 3 mm, the 5–95 % centres by 0.3–0.8 mm, and the skew (84−50)−(50−16) is +3 mm. The skew is the same for
  both polarities and at every incidence angle (+2…+4 mm already at |snp| < 0.05, where B0 has +0.1), and it is absent in
  cosmics (run by run ≤ 2 mm). A pad-quantized measurement with a uniformly illuminated pad cannot produce such a peak, so the
  B on/off TOF rφ tension of the least-squares fit is a change of the in-pad residual shape, not a geometry difference. Its
  origin (TOF clusterization or matching at B ≠ 0) is open.
- `dyPre` is not an ITS-only residual: its seed is the inward KF refit over all the points of the track (`refitTracks` →
  `fitTrack`), so TOF and TRD enter it, through the curvature in particular. At TOF it is biased towards zero by the point
  itself (median −0.1 mm for ITS+TRD+TOF at B0, against +8.5 for `dyUnb`) and is 2–3 times wider (68 % half-width
  19–32 mm against 9–10).
- `doc/ITSEnvTRDTOFch3_RB.json`, for the recording with `extraClsErrYTOF=0.5` (TOF σY 0.75 → 0.90 cm). It is
  `ITSEnvTRDTOFch2_RB.json` plus a `curl` equation over the TOF sectors, because per-sector priors cannot hold the common
  TOF rotation: with the full B ≠ 0 statistics its data error is ≈ 25 µm against 0.24 mm from 18 × 1 mm priors. The TOF
  global rotation thus stays at IBEdge, which the B = 0 data accept within ≈ 0.7 mm. TOF sector priors relative to
  IBEdge: rφ 1 mm, z and radial 2 mm, rotations 1 mrad. TRD sectors stay free without priors, to absorb the pad shift.
- Cosmics replayed run by run (123 runs, `solB1A2`, joint TRD/TOF rotation + radial). The TRD and TOF rotations are stable
  (χ²/ndf 82/83 and 123/83). The TRD sector radial is +4.6 mm in every period (LHC25aa +4.9, LHC26aa +4.4), with
  run-to-run scatter beyond the errors (χ²/ndf 336/83, about 1 mm extra), while the single-run collision datasets give
  B0 +1.3, B+ +0.1, B− −2.3 mm. A constant TRD drift-time offset δt moves every tracklet by vd·δt along the drift (radial)
  direction, which a sector radial shift reproduces exactly (4.6 mm ≈ 0.3 µs at vd ≈ 1.5 cm/µs). The radial requests are
  therefore read as the time-zero of each run (cosmic trigger vs collisions), not geometry; the earlier "polarity-odd" TRD
  radial is equally explained by B0, B+ and B− being three different runs. The TOF radial agrees in all datasets (joint
  fit: B0 −0.2 ± 0.2, B+ +0.1 ± 0.2, B− +0.0 ± 0.2, cosmics +0.2 ± 0.04 mm).
- `ITSEnvTRDTOFch3_RB.json`: TRD sector radial (`TZ`) fixed at IBEdge; cosmics not up-weighted.
- Chamber radial (sensor `TX`, fixed in `solB1A2`), replayed with all the collision files and the cosmics split by year:
  - per layer, after removing the common mean: B+ and B− show a layer-linear pattern (L0 −1.0/−1.5, L5 +3.0/+3.6 mm) that
    B0 (L0 +0.6, L5 +0.7, middle layers −0.2…−0.5) and the cosmics (2025 and 2026 alike, +0.4 → −0.4 mm) do not. Being
    polarity-even and absent at B = 0, it is read as a track-model effect at B ≠ 0 (curvature inside TRD: field map or
    energy loss), not geometry;
  - per chamber, after removing the sector and layer means, all dataset pairs correlate. The common part is 0.5–0.7 mm
    rms between collisions and cosmics, and cosmics 2025 vs 2026 (independent samples) correlate by 0.73 (1.0 mm). This is
    a chamber-level radial geometry pattern.
- `ITSEnvTRDTOFch3_RB.json`: chamber radial `TX` freed with a 1 mm prior. The sector radial stays fixed and its chamber
  mean is pinned (`pinChildrenMean` `TZ`), against the time-zero offsets. The per-layer means of L0–L4 are pinned by a
  `groupModes` `radialScaling` per layer, against the B ≠ 0 layer pattern; L5 follows from the sector pins. This needs
  `AlignParams.groupModesRelToRoots=false`, since the group volumes are the chambers themselves.
- Radial sensitivity of the TRD chambers per track (TX/TY information ratio ≈ ⟨tan²ψ⟩): B0 and cosmics 0.010, B± 0.065; the
  chamber error with all the files is 0.22–0.28 mm at B± against 0.43 mm at B0 (3× more tracks). In the debug trees the
  per-layer radial slope d(dy)/d(tanψ) at B± depends on pT. For |q/pT| < 0.7 (rms tanψ 0.12–0.18) the layer deviations go
  from +0.5…+0.8 (L0) to −0.5…−0.9 mm (L5), like the cosmics. For |q/pT| 1.0–1.5 (rms tanψ 0.37) they go from −1.4…−2.0 to
  +3.3…+4.1 mm. The B± layer pattern of the replay is therefore the low-pT tracks, i.e. a momentum-dependent track-model
  effect, while the B± high-pT tracks see the same small layer pattern as the cosmics.
- Summary of the TRD/TOF conclusions so far: [TRDTOFobservations.md](TRDTOFobservations.md).

## 2026-11-20: `solB1A3` (`ITSEnvTRDTOFch3_RB.json`, recording with minPt 1.2, LUT corrections)

- Recording `Mille_IBEdgeS4R/collHPLUT`, `cosmHPLUT`: `corrType=2`, `minPt=1.2` (cosmics 0.6), `meanPtB0=0.45`,
  `meanPtB0Cosm=6`, `extraClsErrY/ZTOF=0.5`, `extraClsErrY/ZTRD=0.05/1.5`. Pede χ²/ndf 0.96.
- Rejections at `solB1A3` (replay, single / PV records): B0 6.5 / 8.7 % (was 22 / 56 %), B± 9 / 24 % (was 5 / 16 %),
  cosmics 12 % (was 3.7–4.6 % with `meanPtB0Cosm=2`).
- Chamber radial: 6.8 % of the chambers beyond 3 mm and 0.9 % beyond 10 mm, up to −38 mm, against the 1 mm prior.
  For these chambers every dataset asks to undo the shift (e.g. sm12/st1/pl4 at −37.9 mm, cosmics +32.5 ± 1.3 mm back;
  sm17/st2/pl5 at −26 mm, all five datasets +19…+33 mm back). The coefficients of the sector `TZ` pins (1/30) and of the
  per-layer `radialScaling` equations (≈ 1) are uniform. With a hard equal-weight mean, every chamber of the equation gets
  the same Lagrange force, and the shift is that force over the chamber's curvature. When the data want a common layer
  shift, the well-measured chambers follow it and the weakly measured ones (dead in collisions, cosmics only) restore the
  mean by moving far the other way. `groupModes` have no statistics weighting.
- The layer radial pattern requested at `solB1A3` (joint fit with the TRD sector TX/RY/RX, layer TY and TOF modes): B0
  +1.2 (L0) → −1.9 mm (L5), cosmics +0.6…+1.6 → −1.7…−2.7, B± −2.1/−2.5 → +3.2/+3.4. B = 0 and B ≠ 0 ask for opposite
  layer patterns, also with `minPt=1.2`. Per chamber (sector and layer means removed), the cosmics of the two years
  correlate (0.75, 1.6 mm rms) and B0 with the 2026 cosmics (0.38), while B± anti-correlate with the cosmics (−0.2…−0.26):
  the B ≠ 0 chamber-radial information is affected too.
- The TRD sector RY (rotation about the beam) went to −3.0 ± 2.8 mrad, compensated by a layer-linear chamber TY
  (L0 −0.88 → L5 +1.21 mm). There is no mean-of-children equation for the sector RX/RY (no matching chamber DOF), so the
  pair is constrained only by the chamber tilt it leaves and by the priors. In the joint fit B0 and cosmics ask for
  +4.8…+7.1 mrad back, B± for −1.2…+1.2.
- Accepted by all datasets: the TRD rotation (pad shift; sector TX mean +6.6 mm; joint requests 0.0…+0.37 mm), the
  sector z offsets (rms 8.7 mm; requests ≤ 0.17 mm), the in-plane chamber RX (≤ 0.16 mrad). TOF: the `curl` holds the
  rotation; requests B0 −0.08, cosmics +0.24/+0.44, B± +2.05/+1.69 mm, the same tension as before. The common TRD radial
  (fixed) is requested as B0 +1.0, B+ −1.4, B− −4.1, cosmics +6.5/+5.9 mm, consistent with time-zero offsets.
- An ITS rφ ∝ r² mode is requested by every dataset with the same sign: d₆ = −13 (B0), −9/−11 (cosmics), −15/−17 µm (B±).
- The ITS rφ ∝ r² mode does not couple to the TRD layer radial pattern. In the joint fit at `solB1A3`, the correlation of
  d₆ with the layer-linear chamber radial mode (L5−L0) is 0.00 at B = 0 and 0.05 at B ≠ 0. Imposing d₆ = −13 µm (the B = 0
  request) changes the B± layer request (+5.3 / +6.3 mm) by 0.02 mm, and −50 µm by 0.1 mm. A charge-independent curvature
  gives a charge-independent residual, while the radial derivative (snp) is odd in q·B at B ≠ 0, so the two cancel over
  the charges. A polarity-even radial request at B ≠ 0 needs a residual odd in q·B, i.e. a curvature *scale* mismatch
  between ITS and TRD (Δκ ∝ κ). Possible sources: ITS radial scaling, the field map between the ITS and TRD radii, or the
  energy loss (in particular with the less precise material LUT, `corrType=2`). The pT dependence measured at IBEdge
  (flat for |q/pT| < 0.7, growing fast above) favours the energy loss, whose Δκ/κ grows at low p (∝ 1/β² for heavier
  particles). The two others would give a pT-independent radial request.
- Per sector at `solB1A3` (joint fit of the sector TX/RY/RX, layer TX and TY of every sector; sectors 2 and 3 have no
  complete layer set in collisions):
  - Layer-linear chamber radial (L5−L0): B0 −3.5, cosmics −3.5, B+ +5.2, B− +5.9 mm on average. B+ − B0 is
    +8.6 ± 2.1 mm (rms over sectors), B− − B0 +9.6 ± 2.1. The B on/off difference is common to all sectors. The
    sector-to-sector variation is shared by the datasets (correlation B0–cosmics 0.66, B0–B+ 0.61, B+–B− 0.87) and is
    geometry.
  - Common radial per sector: correlation 0.93–0.98 between all datasets, the differences being offsets (B+ − B0 −2.6,
    B− − B0 −5.6, cosmics − B0 +4.8 mm, with 0.7–2.9 mm rms over sectors). Only the global offset is the run time-zero;
    the sector-to-sector radial pattern (rms ≈ 4 mm, sectors 10–15 at +5…+10 mm) is shared and must be freed, with only
    the global mean pinned.
- ITS modes at `solB1A3`, from a replay with stave-level and per-half-barrel ITS groups (HB0 = top, HB1 = bottom):
  - ITS transverse radial scaling (each stave moved radially by ε·R): requested ε = −0.35·10⁻⁴ (B0), +0.04…+0.10·10⁻⁴
    (B±, cosmics; top/bottom alike), with errors below 10⁻⁶. It is uncorrelated with the TRD layer-linear radial mode. An
    imposed ε shifts that request by ≈ 0.04 mm per 10⁻⁴ equally at B0 and at B ≠ 0, so it cannot produce the B on/off
    difference (≈ 8 mm would need ε ≈ −2 %).
  - ITS rφ ∝ r² mode per half barrel: B0 −13.3 (top) / −14.9 µm (bottom), cosmics −10.3 / −7.1 µm. At B ≠ 0 the mode is
    degenerate with the track curvature and takes the TOF artefact (−145 / −66 µm); not usable.
  - Free layer rotations per half barrel (rφ displacement, uniform rotation removed), L0…L6: B0 +2.5 +2.6 +2.6 +3.7 +2.7
    −1.0 −3.4 µm (top), the same within 0.7 µm at the bottom; cosmics OB +2.3 +0.9 −0.3 −1.3 (top), +2.0 +0.7 −0.7 −1.3
    (bottom), IB −1.2 (top) and +1.6 (bottom). The pattern is an OB inner-vs-outer relative rotation, common to both halves
    and seen by both B = 0 samples (B0 about twice as large), plus an IB-vs-OB term that differs between B0 (rotation) and
    cosmics (opposite rφ in top and bottom, i.e. a shift in x). It is not a pure r² shape.
- The B ≠ 0 layer-linear TRD radial request grew with the material LUT (`corrType=2`): +5.2/+5.9 mm (L5−L0) at `solB1A3`
  with `minPt=1.2`, against ≈ +4 with TGeo corrections and `minPt=0.4` at `solB1A2`. This points further to an energy-loss
  (material) mis-modelling across TRD.
- The per-layer slope method on the debug trees (regression of `dyUnb` on the seed tanψ) is not valid at B ≠ 0. The seed
  includes the TRD points, so the bending angle is correlated with the residual. On the HPLUT debug trees it shows no B ≠ 0
  excess, while the replay does. The pT dependence derived from it at IBEdge (the argument for energy loss) is withdrawn.
- Replays at the IBEdge reference (mean vertex from the fits): layer-linear chamber radial (L5−L0) B0 +0.3, cosmics −0.1,
  B+ +9.2, B− +9.9 mm for the HPLUT recording (`corrType=2`, `minPt=1.2`); B0 +0.8, cosmics −0.2, B+ +4.0, B− +4.9 mm for
  the first recording (`corrType=1`, `minPt=0.8`). The B = 0 data accept the IBEdge layer radii. The B ≠ 0 excess doubled
  between the recordings, although the higher pT cut should have reduced an energy-loss effect (∝ 1/p).
- Energy-loss toy (ITS + TRD points, no scattering, constant-curvature model fitted to a track whose curvature grows): an
  underestimated energy loss gives outer layers requested outward, i.e. the sign of the B ≠ 0 request. The size is
  independent of pT for a given fractional curvature error: +1.4 mm (L5−L0) per 1 % curvature step between ITS and TRD,
  +1.0 mm per 1 % per TRD layer. The 4–10 mm excess would need 3–7 % of the momentum lost unaccounted (tens to ≈ 100 MeV at
  1.5 GeV), against a few MeV actually lost in the TPC and TRD material. Energy loss is excluded as the main cause.
- `doc/ITSEnvTRDTOFB0only_RB.json`, for B0 + cosmics only:
  - ITS half-barrel RZ free, with one `curl` group equation;
  - TRD sector TX, TY, TZ, RZ free, with one `globalModes` `radialScaling` equation over the sectors only (against the
    time-zero offset), sector RX/RY fixed;
  - chambers TX, TY, RX with priors, no layer pins;
  - TOF free with priors, no `curl`.
  It needs `groupModesRelToRoots=false`.

## 2026-11-20: the B ≠ 0 TRD radial excess sits in the composed vertex records

- `o2-dev-mille-replay` got two record selections: `-pv no|only` (records without / with vertex labels) and `-pt min,max`
  (all tracks of the record in the range of a pT estimated from the precision of their ITS multiple-scattering kinks; the
  records store no track parameters). The estimate reproduces the `minPt` edges of the recordings (0.8 and 1.2 GeV) with
  about 20 % resolution per track.
- Layer-linear TRD chamber radial (L5−L0, mm) at the IBEdge reference, B+ / B−:

  | recording | all records | single-track (no vertex) | composed vertex records |
  |---|---|---|---|
  | `corrType=1`, `minPt=0.8`, `maxTracksPerMultiTrackPV=10`, `extraClsErrYTRD=0.1` | +4.0 / +4.9 | +0.0 / +0.5 | +5.0 / +5.9 |
  | `corrType=1`, `minPt=1.2`, `maxTracksPerMultiTrackPV=4`, `extraClsErrYTRD=0.05` (coll_TGEOPt12, small sample) | +6.7 / +7.0 | +2.8 / +3.1 (±0.8) | +7.6 / +7.9 (±0.4) |
  | `corrType=2`, `minPt=1.2`, `extraClsErrYTRD=0.05` (HPLUT) | +9.2 / +9.9 | +4.1 / +4.1 | +10.0 / +10.8 |

  At B0 (first recording) single-track and vertex records agree (+0.6 / +0.9). The excess is therefore mostly a property of
  the composed vertex trajectories at B ≠ 0, the same for both polarities. The single-track records of the first recording
  agree with B0 and show only a soft-track term: +1.0 / +1.9 mm below an estimated pT of 1 GeV, −0.1…−1.6 above.
- Between the TGeo and LUT recordings at the same `minPt` the vertex records go from +7.6 to +10.0 (B+): the material
  treatment contributes, but the main part is common.
- The coll_TGEOPt12 recording has χ²/ndf 1.28 and rejects 18 % of the single-track and 49 % of the vertex records (first
  recording: 0.93, 5 %, 16 %), presumably from the tighter `extraClsErrYTRD`. Its mean-vertex reference is already at the beam,
  so it must be replayed with the HPLUT mean-vertex solution (`mvA3.res`), not the first recording's one (+0.3, −1.8 mm),
  which rejects 84 % of its vertex records.
- Debug trees, TRD `dyUnb` regressed per layer on the geometric part of the local angle, u = y/x (fit-independent), and on
  the bending part v = tanψ − u. A radial misplacement, or any chamber-local effect (drift, Lorentz angle), depends on the
  total tanψ and gives the same slope in u and v. L5−L0 of the slopes (mm), B+:

  | sample | single-track u / v | composed u / v |
  |---|---|---|
  | first recording (10 % debug) | −4.0 / +0.8 | −5.8 / +4.9 |
  | coll_TGEOPt12 B+ | −4.0 / +5.8 | −4.7 / +10.5 |
  | coll_TGEOPt12 B− | −3.3 / +6.6 | −4.3 / +11.2 |

  The replay radial request follows the v slope, which dominates its derivative (rms v ≈ 0.25 against rms u ≈ 0.08). The u
  slopes agree between the record types. The B ≠ 0 excess is therefore a residual proportional to the bending, with an
  antisymmetric layer pattern (about −5 at L0 to +6 mm at L5 per unit v). It is a track-model effect, not TRD geometry.
  It is stronger in the composed vertex trajectories, and in coll_TGEOPt12 also in the single tracks. The B0 v slopes
  (rms v ≈ 0.01) are dominated by the correlation of the seed direction with the residual and are meaningless.
- Reading the composed-trajectory code (`buildGBLVertex`, `computeVertexTransformation`, GBL `prepare` for a 2-row
  inner transformation) found nothing wrong. With a geometric constraint GBL gives every track its own curvature, the vertex
  fixes only the offsets at the vertex point, and d(Y,Z)/d(vertex) is correct to first order.
- coll_TGEOPt12NoMV (`useMultiTrackPVConstraint=0`, otherwise as coll_TGEOPt12). Its single-track vertex records must be
  replayed at the recorded reference: a few-µm mean-vertex correction (`mvA3.res`) rejects 99 % of them, the per-track
  vertex being tied tightly to the mean vertex. Layer-linear TRD radial (L5−L0, mm), B+ / B−: single-track with vertex
  +7.1 / +7.5, without vertex +3.2 / +3.3, against composed +7.6 / +7.9 (coll_TGEOPt12). The composition is not the cause,
  the vertex constraint enhances the effect. The debug trees agree (v slopes +9.8 / +10.4 with vertex).
- Per-layer ITS radial shifts, fitted jointly in the replay, are constrained to ≤ 0.3 µm even at B0, request a few µm,
  and leave the TRD mode unchanged: not the cause.
- In estimated-pT bins (vertex records of coll_TGEOPt12NoMV) the request is +25, +17, +7.5, +0.5, −1 mm from the lowest
  to the highest bin. Single tracks without vertex show the same.
- The whole effect comes from tracks with a large v (|v| > 0.3 at the TRD, i.e. a bending only a track below ≈ 0.6 GeV can
  have). With |v| < 0.3 the u and v slopes agree (L5−L0 −1 to −3.6 mm) in every sample and record type, and composed,
  vertex and single tracks no longer differ. Those tracks have a wrong GBL seed: their reference q/pT corresponds to
  ⟨pT⟩ ≈ 0.9 GeV although `minPt` = 1.2 cut the input tracks. The seed misses the outer ITS layers by up to 1 cm and the
  TRD by 30–60 cm. GBL recovers the positions, but it linearizes around a direction at the TRD that is wrong by ≈ 0.2.
  The radial derivative (tanψ of the seed) and the residuals inherit this.
- Fraction of accepted tracks whose seed misses the outermost TRD point by more than 25 cm: B0 0 %. At B ≠ 0, q·bz > 0
  (the same bending sense in the lab for both polarities): 8 % (single) / 20 % (composed) in the first recording,
  17–18 % / 28–31 % in coll_TGEOPt12(NoMV). For q·bz < 0: 2–7 %. The bad seeds come from the inward KF refit
  (`refitTracks` → `Track::fitTrack`, started from the input global track with `useStableRef`), and the vertex update
  makes them more frequent.
- To find which step produces the wrong seeds, the debug tree (`DbgTrack` v2) now stores the input track (`inputPar`), the
  state after the inward KF refit before the vertex update (`kfInnerPar`) and the GBL correction to the reference state
  (`gblRefCorr`, q/pt first).
- coll_TGEOPt12NoMV_LinRef0 / LinRef1 (`useStableRef=false` / `true`, otherwise as coll_TGEOPt12NoMV, with the new debug
  fields). The q/pT chain of the bad-seed tracks (seed off > 25 cm at the last TRD point), relative to the input track:
  inward KF refit +150 % (median, 10–90 %: +80…+200 %), reference after the vertex update the same, GBL fit +12 %. The
  wrong curvature comes from the inward KF refit, not from the vertex update. GBL brings it back only partly (linearization
  far from the solution). Good tracks: KF and GBL within a few % of the input.
- `useStableRef=false` cuts the bad seeds from 28 % to 6.5 % (q·bz > 0) and from 6–7 % to 2–3 % (q·bz < 0). From the same
  input it gives 33 % more accepted vertex records, rejections of 13 % instead of 21 % and ⟨χ²/ndf⟩ 1.20 instead of
  1.22–1.24. The layer-linear TRD radial (L5−L0) drops from +6.9 / +7.5 to +1.4 / +1.2 mm (B+ / B−), the debug v slopes from
  +10 to +1.5–2 mm. The B ≠ 0 radial excess is essentially an artefact of the KF seed with the stable linearization
  reference. The remaining bad seeds (still mostly q·bz > 0) point to the TRD/TOF-dominated start of the inward refit.
- `AlignParams.CollGBLSeedITSOnly` (default true): for collisions the GBL seed is the inward KF refit over the ITS points
  only, started from the outward refit state at the outermost ITS point. The outer detectors, misaligned at the start,
  then cannot bias the seed curvature, and `useStableRef` keeps its role of a stable linearization reference within the
  ITS.
- coll_TGEOPt12NoMV_LinRef1_ITSSEED / LinRef0_ITSSEED (`CollGBLSeedITSOnly=true`, `useStableRef=true` / `false`). Bad
  seeds (off > 25 cm at the last TRD point) 0.2–0.4 % / 0.0 %, with no q·bz asymmetry left (before 28 % / 6.6 % for q·bz > 0).
  The KF seed curvature agrees with the input within a few % (10–90 % range ±8 %). Layer-linear TRD radial (L5−L0), B+ / B−:
  −0.5 / −0.9 (stable reference) and −0.5 / −1.0 mm (without), the same for records with and without vertex. The debug u and
  v slopes now agree (−1.2 to −1.5 mm for the vertex records). The B ≠ 0 radial excess was entirely an artefact of the seed
  fitted through the misaligned TRD/TOF. With the stable reference there are still 8 % fewer accepted records
  (61k against 66k, B+) and a higher ⟨χ²/ndf⟩ (1.233 against 1.212).
- The GBL-fitted curvature differs from the input track by +1.1…+2.2 % for q·bz > 0 and −1.8…−1.9 % for q·bz < 0. This
  is the sign pattern of the one-pad TRD rotation still present at the IBEdge reference (about 1.5 % of the curvature
  expected at 1.2 GeV), and it should vanish once the TRD rφ is aligned.
- B0 added to coll_TGEOPt12NoMV_LinRef1_ITSSEED (same settings, `meanPtB0=0.45`). Replay at the recorded reference
  (L5−L0 layer-linear TRD radial / common TRD rφ shift at the sector origin): B0 +0.04 ± 0.13 / +4.7, B+ −0.49 ± 0.24 / +5.3,
  B− −0.90 ± 0.19 / +5.6 mm. Records with and without vertex agree. The B on/off radial difference dropped from 6–9 mm to
  0.5–0.9 mm (2–4 σ). The debug u slopes (L5−L0) agree between B0 (−1.9) and B± (−1.3 to −2.0). The B0 sample rejects
  32 % (single) / 23 % (vertex) of its records at ⟨χ²/ndf⟩ 0.98.
- With the ITS seed the rotation modes also agree between the fields (replay at the recorded reference, B0 / B+ / B−):
  TRD sector RY +3.0 / +3.4 / +3.4 mrad (old seed +2.5 / −2.9 / −1.6), TOF common rotation −0.8 / +0.3 / +0.5 mm at the
  TOF radius (old −0.6 / +2.1 / +1.6). The TOF B on/off tension is halved but not gone.
- `doc/ITSEnvTRDTOFch4_RB.json` for the recordings with the ITS seed. It is ch3 without the per-layer `radialScaling`
  group modes, which were there for the seed artefact and pushed the weakly measured chambers out. The sector `TZ` pin
  (time-zero) is statistics-weighted (`weightedMean`), and TOF keeps `curl` because of the remaining TOF rotation tension.

## 2026-11-20: axis tilts of the ITS layers and of TRD/TOF

- Fit of the displacement field (aligned − ideal) of the chip / chamber / strip centres:
  `d_T = t + s·z + r̂(a + b z) + φ̂(c + e z)`. The axis tilt is `s = (dx/dz, dy/dz)`. In µrad:

  | geometry | IB | OB L3–4 | OB L5–6 | TRD | TOF |
  |---|---|---|---|---|---|
  | V10N | −70, +55 | −60, −698 | −128, −415 | −48, +873 | +155, +597 |
  | IBEdge | −93, +105 | −53, −694 | −119, −372 | −35, +754 | +160, +511 |
  | solB1A3 (all fields) | = IBEdge | = IBEdge | = IBEdge | +161, +101 | +123, +495 |
  | solB1A4 (B0 + cosmics) | = IBEdge | = IBEdge | = IBEdge | +28, +381 | +101, +545 |

  - The ITS tilts come from V10N; IBEdge changed them by ≤ 50 µrad. The IB per-layer values scatter (L1 dy/dz +675).
  - The OB is tilted by −0.37…−0.70 mrad in dy/dz relative to the IB axis and to Z: −0.27 mm in y at |z| = 72 cm. This is
    a shear, not a rotation: its z part `dz/dy` is −0.2 mrad, where a rigid rotation would give +0.4…+0.7.
- The TRD/TOF fits did not take over the OB tilt.
  - TRD dy/dz went from +0.75 mrad toward zero (+0.0…+0.4), i.e. toward the IB axis and the beam line, not to the OB value
    (−0.40). TRD dx/dz went from −0.04 to +0.03…+0.16 mrad, away from the ITS (−0.1).
  - TOF is unchanged: it is held by priors and `curl`. Relative to the OB it stays +0.9 mrad in dy/dz, about 3 mm at the
    TOF ends.
- The fitted TRD z ∝ y (`dz/dy` −0.35 → −3.0 mrad, the sector "TZ −8.9 mm·sinφ" of `solB0A1`) is not an ITS tilt: the ITS
  has −0.2 mrad. It matches the −2.1 mrad already in the TOF CCDB alignment.
- The mean-vertex slopes fitted at IBEdge (−0.07, +0.03…−0.07 mrad relative to the recorded ones) are measured by the ITS.
  They follow the ITS (IB) axis and say nothing about the ITS tilt relative to the true beam.

## 2026-11-21: TGeo material with per-thread navigators loses OB scattering in the workflow

- `solB1A4` (`ITSEnvTRDTOFch4_RB.json`, `coll_TGEOPt08ITSSEED` + `cosmHP4LUT`): 32 % pede rejects. `o2-dev-mille-replay` gives the same
  rejection at the recording reference (no solution) as with the solution (B± 34–36 % vs 32–35 %), so it is in the records.
- Debug trees, single accepted tracks, B+: every recording with `corrType=1` made after e06a236 (`setMaxThreads` with `nthreads>1`)
  has ITS χ² ≈ 0.8–1.0 per coordinate and kink χ² ≈ 1.1–1.5 per kink coordinate, against 0.25 / 0.55–0.8 for the LUT
  (`collHPLUT`), and an OB unbiased track error of 15–18 µm against 24–29 µm. This includes the `coll_TGEOPt12*` test samples.
- Same 400 B+ TFs recorded locally three times: `corrType=1 --nthreads 4` → OB track error 15–18 µm, 36–44 % of the tracks above
  the 3σ χ² quantile; `corrType=1 --nthreads 1` → 24–29 µm, 7–10 %; `corrType=2 --nthreads 4` → identical to the serial TGeo.
  A standalone `GeometryManager::meanMaterialBudget` test (aligned IBEdge geometry, 4 std::threads after `setMaxThreads`) agrees
  with the serial result and with the LUT within 2 % per ITS layer, so the loss happens only in the workflow context.
- The old `coll` recording (11-16, `corrType=1`, 4 threads) predates the O2 mutex-free change and is not affected in the same way.
- Cure: `setMaxThreads` moved to the end of `AlignmentSpec::initOnFirstTF`, after `buildHierarchy()` and the TPC/TRD/vertexer
  initialisation (TGeo creates its per-thread volume data only once, in `SetMaxThreads`). The same 400 B+ TFs with
  `corrType=1 --nthreads 4` then reproduce the 1-thread recording exactly, with every OpenMP thread on its own TGeo slot and
  navigator. Which of the later initialisations invalidated the per-thread data was not isolated.
- `solB1A4` redone on the LUT re-recording `coll_LutPt08ITSSEED` (+ `cosmHP4LUT`): pede rejects 5.0 % (590k / 11.8M) instead of 32 %.
  Replay, reference → solution: B0 7.3 → 7.2 %, B+ 1.9 → 1.7 %, B− 2.1 → 2.0 %, cosmics 9.7/9.4 → 8.7/8.3 %. The residual
  B0 noPV rejection (6.4 %) is the known soft-track multiple scattering. The TRD/TOF geometry is practically that of the TGeo
  solution (layer rφ −0.15…−0.23 mrad, TOF −0.88 mrad, TRD tilt dx/dz +0.45, dy/dz −0.30 mrad, stacks within ~0.5 mm, sector
  DOFs correlated 0.97–1.00), so the lost OB material had inflated χ² and rejections without moving the outer detectors.
- The largest remaining pull is the TRD radial scale (`TRD_sect_TZ`, pinned via `pinChildrenMean`, and the per-stack chamber
  TX): +1.9 mm B+, −1.0 mm B−, +1.1 mm B0, +5.7…+6.2 mm cosmics. Its field-odd part points to a TRD calibration (drift
  velocity/t0, ExB) rather than to geometry.

## 2026-11-21: half-barrel-level change between pp LHC25ab 562837 and PbPb LHC25as 568664 (B+)

- In checkResid, late − early is the same for best/IBEdge and V10n (double difference < 0.5 µm), flat in pT, and absent
  for 564644 − 562837. So the ITS changed after 564644, independently of the alignment.
- IB: the top/bottom halves moved relative to the vertex (vertex ty ∓3.3/+3.6 µm), with Lr1 moving against Lr0/Lr2. The
  resulting ~1 µm IB sagitta changes the IB sub-track q/pT by ±0.05 GeV⁻¹, which explains the IB-OB degradation on p.9.
  About 85 % of it is rigid per HB; the rest (~1 µm) is stave-level.
- OB: Lr4 HB0 shows an apparent ty of −13 µm. The v21-type configs pin the OB HBs, so they cannot absorb it.
- Added `doc/ITS_RB_HBonly.json` (per-layer HB TX/TY/TZ/RZ plus the mean vertex) for a realignment with the late data.
  Details and tests are in [HBLevel_adjustment.md](HBLevel_adjustment.md).

## 2026-11-21: MilleRes ignored the rigid-body corrections of volumes without a configured DOF set

- `--output MilleRes,Regularize` on `solB1A4` without `dofConfigJson` produced the initial IBEdge TRD/TOF geometry,
  regularized: `result.json` held only the mean vertex. `Volume::getFittedLocalDelta` (and the `result.json` writing)
  required a `RigidBodyDOFSet`, which only the DOF configuration creates, so every rigid-body value of `millepede.res`
  was silently dropped.
- Fix: the values are looked up by label for every rigid-body alignable volume, configured or not. The same run then
  places the TRD chambers and TOF strips as the unregularized `solB1A4` objects do on the ideal geometry
  (≤ 4·10⁻¹⁰ cm TRD, 2·10⁻⁸ cm TOF), against up to 2.3 cm and 10 mrad before.
- The internal closure check reports 5·10⁻⁵ cm for TOF, before and after the fix. Applied to the ideal geometry, the
  output agrees with the input to 2·10⁻⁸ cm, so the deviation comes from the ideal TOF matrices derived from the loaded
  IBEdge geometry (G^id = P^-1 G), which match the IBEdge TOF objects only to that level.

## 2026-11-22: cosmic preparation and junction Jacobian performance

- Profiling ITS/TRD/TOF cosmics with material LUT corrections found numerical transport Jacobians dominated GBL construction;
  the leg junction consumed 57% of Jacobian time in 16% of calls. Parallelizing its five independent Ridder columns with OpenMP
  gave about 2.9x faster junction calculations while preserving the recorded matrices, error estimates and Mille binaries bit for bit.
  Parallel calls are disabled inside an existing OpenMP region; `--nthreads` sets the team size.
- At `ridderEps=1e-8`, raw-hit availability checks and early exits after detector selection reduced point collection from 2.032 s
  to 0.678 s (mean summed worker time over two runs each), and cosmic processing by about 22%. The 60,900-track sample used
  3 lanes and 5 junction threads per lane. TOF preparation calls fell from 121,716 to 3,336; all 851 accepted tracks, recorded
  fits, Jacobians and Mille binaries were unchanged. Removing collection restarts alone saved little: most restarts dropped ITS
  before processing the other detectors.
- Builds and benchmark installs were isolated from the shared installation used by concurrent jobs. The measurements cover
  B=0 ITS/TRD/TOF cosmics with material LUT corrections; they do not establish performance for TPC or TGeo material corrections.
- The production implementation was rebuilt in isolation and checked with 1 and 5 threads at `ridderEps=1e-8`: both LUT runs
  reproduced the original serial control's Mille binaries on 60,900 tracks (851 accepted). A bounded TGeo check on 2,031 tracks
  (38 accepted) also produced byte-identical Mille binaries with 1 and 5 threads.


## 2026-11-22: rφ ∝ r² sagitta of the best/IBEdge ITS in B=0 collisions and cosmics

- The TRD/TOF `pre` residuals of `solB1A4` keep B0 apart from B±. Each B=0 track was refitted with ITS points only as
  v = a + b·u + k·u·r (u along the track, v transverse, r the point radius), i.e. an rφ displacement k·r² on its ray;
  k = 10⁻⁶ cm⁻¹ is a 1.7 µm sagitta over the ITS. B± tracks absorb k into q/pT (about 1.3·10⁻³ (GeV/c)⁻¹ at 0.5 T), so
  only B0 and cosmics see it. Its B0 ITS seed extrapolation error, against the curved B± seed, predicts
  dy(B0) − dy(B±) ≈ 1–1.5 mm·k at the TRD/TOF radii. The per-TRD-sector `pre` difference B0 − B+ of `solB1A4` follows the
  10 % k(φ) map with correlation 0.92 and slope 0.9 mm per unit of k. B0 − B− behaves alike (correlation 0.91, slope 0.63)
  with an extra +0.33 mm offset; B− was recorded later. The `unb` B0 − B+ difference (±0.1–0.2 mm) does not follow k.
- 100 % debug of `Mille_IBEdgeS4R/coll_LutPt08ITSSEED` (B0 + B0Bis, 28.3M tracks with |tgl| < 1):
  - k = 1.38 ± 0.02, or 1.18 ± 0.03 with outer-barrel points only.
  - φ dependence: 2nd harmonic amplitude 1.9 with maxima near 170° and 350°; 1st harmonic 0.8 (1.65 for the outer barrel)
    peaking near −15°. The maximum, 7.3, is at 350–360°.
  - tgl dependence: k grows towards |tgl| → 1, with an odd part larger at positive tgl (3.1 at tgl 0.75…1 against 1.5 at
    −1…−0.75). Tracks with |tgl| > 1 have larger k still: the mean is 1.92 with no tgl cut.
  - B0 and B0Bis agree bin by bin.
- Leave-one-layer-out residuals per stave and z, measured against a straight line through the other layers, show the r²
  pattern. At φ ≈ 350° they are Lr0 +9, Lr1 +6, Lr2 +4, Lr3 −14, Lr4 −14, Lr5 0 and Lr6 +21 µm. The outer barrel staves
  also show U shapes along z. Against a line plus k·u·r, every stave and z bin is within 1–2 µm, with a few Lr6 staves up
  to 4.5 µm. So no single stave is displaced: the pattern is one smooth field over all layers, whose amplitude varies with
  φ and z.
- Cosmics, with the same cosmic data processed in both geometries:
  - Fitting each half as a collision track (≥ 2 inner and ≥ 3 outer barrel hits; about 2k halves) reproduces the collision
    k(φ) where cosmics are populated. For example, 140–160° gives 4.8/5.1 (2025/2026) against 4.2 in collisions.
    280–320° is in tension.
  - Over the whole cosmic, with a free top/bottom step, |d0| < 5 cm and the same runs: IBEdge k = −0.09 ± 0.16 (2025) and
    −0.24 ± 0.15 (2026); v10n 1.10 ± 0.28 and −0.42 ± 0.32.
  - The k spread between cosmics is 13 for IBEdge against 22–24 for v10n.
  - In both geometries the step depends on the cosmic direction, from about −20 µm at 20–60° to +30…+40 µm at 140–160°.
    It is the same in 2025 and 2026.
- What tracks cannot fix, per ray direction (φ, tgl). An rφ displacement a(φ, tgl) + b(φ, tgl)·r that is linear in r leaves
  every straight track from the origin straight.
  - The free vertex of the composed multi-track PV records constrains a, up to a translation of the whole ITS.
  - b(φ) is an azimuthal remap φ → φ + b(φ), the same at all radii. Nothing in the ITS stops it: collision tracks of any
    field are close to radial, and sensor overlaps move together with their neighbours.
  - A cosmic with d0 ≈ 0 joins the rays φ and φ+π. Its 2 line parameters, against 4 for the two rays, determine only
    a(φ) + a(φ+π) (the step) and b(φ) − b(φ+π) (a kink at the centre). An even-harmonic b, with b(φ) = b(φ+π), stays free.
  - Only cosmics with large d0, which cross the layers at different φ, or detectors outside the ITS are sensitive to b(φ).
  - So a correction of the measured k(φ, tgl) by δrφ(L) = −k·r_L² + b·r_L is equivalent for every b. Which layers "carry"
    the sagitta has to be fixed by a gauge choice (smallest displacement, or the hierarchical mean constraints), not by
    the data.
  - B± do not help either. Along a curved track the azimuth changes by Δφ ≈ r/(2R), at most about 3° at 0.5 GeV/c in
    the ITS. So b(φ)·r reads as b(φ₀)·r, which goes into the direction, plus b′(φ₀)·r²/(2R), which goes into q/pT as a
    scale factor 1 + b′(φ). Both charges and both field polarities scale the same way, so B0 + B+ + B− fix k (B0 sees it
    as curvature, B± as a q/pT offset) but not b. Cosmics in field compare q/pT between φ and φ+π, where an even b has
    the same b′. Only an external q/pT or direction reference fixes it: a mass peak versus φ, or TPC/TRD/TOF.
- The top/bottom step of the cosmic fit (line + k·u·r + step) is not a compromise with B−:
  - The ITS-only line of a collision track, extrapolated to r = 0 with the fitted beam subtracted (xb, yb ≈ −0.2, −1.9 mm),
    measures the collision side of the same quantity: (d0(φ) + d0(φ+π))/2 = a(φ) + a(φ+π), the same combination the step
    gives for a cosmic through the axis.
  - This is within ±1 µm in B0 (562862) and B+ (562837). B− (564644) differs by up to −2 µm at 100–180°.
  - The step depends on |d0|. Below 2 cm it is −0.3 ± 0.9 µm overall, with at most +12 ± 5 µm at 140–160°. At
    |d0| = 5–20 cm it runs from −27 to +42 µm.
  - A z-dependent rφ field c(φ)·z², which would make k rise with tgl² in collisions, predicts a step growing as z0².
    The data reject it.
  - Large-d0 cosmics cross the layers at different φ and are not radial, so the per-ray decomposition does not apply to
    them. They are also the only ITS data sensitive to b(φ). The step at the same |d0| differs between the IBEdge and v10n
    geometries by 15–26 µm in several φ bins, so it reacts to geometry differences that are invisible to collisions.
- Geometry-only decomposition (scratch macro `geoK.C`):
  - Method: the same chip-local points are placed with two ITS snapshots; the rφ part of the displacement is averaged per
    fine (φ, t = z/r) cell and layer and fitted per cell as a + b·r + k·r².
  - v10n → C1v21w3 accounts for all of it: Δk = +1.06, 2nd harmonic 1.41 at −15°, 4th harmonic 1.21. C1v21w3 → S4R and
    S4R → IBEdge change k by ≤ 0.05 and the ray rotation by ≤ 2 µrad.
  - Against the measured IBEdge map, Δk reproduces the 340–360° peak (7.1 of 7.1), most of the 140–170° peak, 1.4 of
    the 2.05 2nd harmonic, the 4th harmonic and the rise at positive tgl. Cell by cell the correlation is 0.60, because the
    geometry difference has stave-level structure that the track average smooths.
  - Measured minus Δk predicts for v10n k = 0.4 on average, 1st harmonic 1.5 at −32° (peak at 300–320°), 2nd harmonic 0.7.
    So v10n has its own, smaller sagitta. Still to be checked with v10n B0 data.
  - The displacement behind Δk: the outer barrel moved in rφ relative to the inner barrel. Its 2nd harmonic is 10–14 µm
    (phase 47–61°) and its 1st harmonic grows from 4 µm (Lr3) to 13 µm (Lr6), with up to −34 µm at Lr3, 340°. The inner
    barrel moved by ≤ 2.6 µm.
  - In the `rayModes` sense (mean of dv/r, inner and outer barrel weighted equally), the same step moved the ray rotation
    by +40 µrad on average (+70 µrad inner barrel, 0 outer barrel), 2nd harmonic 30–50 µrad and 3rd harmonic up to
    70 µrad. Over tgl it varies from 10 to 60 µrad, which is 30–180 µm at the TRD/TOF radii. That is the size of the b
    ambiguity between the two geometries.
  - The MC `o2sim_geometry.root` (no physical nodes) differs from both aligned geometries by mm and mrad, so it is not
    usable as an ideal reference.
- Replay of the IBEdge ITS-only Mille data (`Mille_IBEdgeS4R/*_ITS`, recorded at IBEdge, no solution applied):
  - Setup: one group per stave on TX, 192 groups. The modes were built with `_groupH.txt`:
    - sagitta modes δrφ = −k·r·(r − 16.3 cm), harmonics n ≤ 2;
    - ray rotations rφ ∝ r, harmonics n ≤ 2.
  - Hu of a mode is Σ J²·Hu, since every hit row belongs to one stave.
  - In collisions the sagitta modes are as degenerate as the ray rotations: Hp/Hu ≈ 1–5·10⁻⁴ for both. The B0 records
    carry multiple-scattering kinks with the errors of `meanPtB0` = 0.45 GeV/c (about 2–3 mrad per layer). These absorb
    a µm-level sagitta, which needs kinks of about 0.1 mrad. Cosmics reach Hp/Hu ≈ 2.5–6·10⁻³ for k, against 8·10⁻⁵ for
    the global rotation.
  - The requested sagitta removal (K0, joint K + rotation fit) differs between datasets:
    - B0 0.82 ± 0.02 (B0Bis 0.83). The debug-tree straight-line medians give 1.38.
    - B+ 2.35 ± 0.03 and B− 0.01 ± 0.03, opposite for the two polarities.
    - Cosmics 0.27 / 0.34 (2025 / 2026).
    - The harmonics and the single-mode fit of the B0 map do not agree with each other either.
  - In the Mille model the sagitta is therefore a quasi-weak mode. Systematic pulls far below their statistical errors
    set it, among them the field-odd B+/B− split. That is how C1v21w3 could build it. A correction fit must not leave
    it to pede.
- Direct sagitta correction relative to the IBEdge recording (scratch `mkSagCorr.py`):
  - Correction: δrφ = −k(φ, t)·r·(r − β), from the B0 map at |tgl| < 2, 36 × 16 cells, 1-2-1 smoothed. Applied as inner
    barrel stave TX and outer barrel module TX, since the `_ITS` recording has no chip DOFs.
  - β = ⟨r⟩_OB = 33.2 cm keeps the outer barrel ray rotation, and so the B0 straight-line directions; corrections stay
    within −34…+36 µm. The combined gauge, β = 18.3 cm, reaches −115 µm at the Lr6 ends.
  - Self-check over the |tgl| < 1 cells: Δk = −1.40 against −1.45, correlation 0.96.
  - Replay on the ITS-only Mille data: the correction raises ⟨χ²/ndf⟩ for B0 (+0.25 %), B± (+0.6 %) and cosmics (+1.1 %);
    the combined gauge raises it about half as much.
  - Scanning the B0 replay with the correction scaled by λ = −1, 0, 0.5, 1 gives a χ² that is nearly quadratic in λ,
    with its minimum at λ ≈ −0.07. The cost therefore comes from parts of the correction the tracks do see. A likely
    source is the module granularity: an Lr3/4 module spans Δt ≈ 1, an Lr5/6 module Δt ≈ 0.5, so the layers sample k(t)
    differently. The weak sagitta part itself is cheap. The Mille χ² cannot validate the correction; a B0 debug pass with
    the corrected geometry can.
  - Doubled cosmics: the half-cosmic k(φ) follows the collision map except at 300–340°, where cosmics are about 2.5 lower,
    and at 120–140° (3.1 against 1.6).
- B0 debug with the corrected geometries (`/data0/devAlg/tests/sag/v0` from `millepede_sagCorr.res`, `v1` from the
  combined-gauge `_comb.res`; 5.9M B0 tracks, compared with the same run in IBEdge):
  - The sagitta is removed. k changes from 1.36 ± 0.04 to 0.07 ± 0.05, and every harmonic is ≤ 0.25 (2nd harmonic 1.90 →
    0.21). The tgl columns are flat within ±0.4. Residual structure is left at stave scale: +2.3 at 350–360° next to −1.5 at
    0–10°, and +1.4 / −1.1 at 170–190°. With outer-barrel points only, a 1st harmonic of 1.0 remains: the curvature within
    the outer barrel is not purely the r² shape of the full ITS.
  - Leave-one-layer-out against a straight line, rms of the stave medians: Lr0 3.5 → 0.8, Lr3 5.4 → 1.2, Lr6 6.5 → 2.0 µm.
  - Against line + k, the outer barrel z profiles get worse: z rms 0.6 → 2.3 / 2.0 µm (Lr3/4) in v0, 0.9/1.3 → 3.8/4.6 µm
    (Lr5/6) in v1. The median per-track χ² rises by 0.2–0.4 % (B0) and 0.4–0.8 % (B±). This is the module-granularity
    cost the replay predicted.
- Reduced-fit inputs on top of v0 in `/data0/devAlg/tests/sag/v0R` (see its README):
  - Free: outer barrel module TX and RY, and the mean vertex. The inner barrel is fixed at v0.
  - Pins: 192 outer-barrel-only `rdphi` ray-mode cell equations, re-centred on v0. With the inner barrel fixed, they hold
    both b and k per cell.
  - Priors: module TX 10 µm centred on v0, module RY 1 mrad.
  - In a 2-file pede test, without the TX priors the Lr5/6 end modules drifted by 13–16 µm rms; with them, by 3–5 µm.
- checkResid of `sag/v0` against IBEdge (runs 562862 B0, 562837 B+, 564644 B−; per-sensor mean dy from the res trees,
  grouped into inner barrel staves and outer barrel modules):
  - B0 improves where the sagitta was: in Lr4 the module rms drops from 1.6 to 1.0 µm, and the change is −0.89 correlated
    with the applied correction.
  - B± get worse:
    - inner barrel stave rms 0.2–0.3 → 0.3–1.6 µm, most in Lr2;
    - Lr4 module rms 1.0 → 2.2 µm, with +5…+7 µm on stave 12 of both half-barrels;
    - outer barrel chips: the change grows with |z|/r, from about 1 µm rms at |t| < 0.5 to 2–3.6 µm at |t| > 1.
  - B+ and B− changes correlate at 0.93–1.00 per volume, so this is geometry, not statistics or field. A pure k r² + b r
    field would be invisible to B± tracks, so the changes are the parts of the correction that are neither.
  - Two sources:
    - Rigid inner barrel staves received k averaged over their chip positions, mostly at |t| > 1 where k is large, through
      the large gauge lever (r − β ≈ −30 cm, 1.15 µm per unit k in Lr2). The tracks through them mostly have |tgl| < 1.
    - Outer barrel modules got module-averaged k and the noisy high-|t| cells (errors 0.5–1.5), amplified by
      r(r − β): 2.7 µm per unit k in Lr3, 2.1 in Lr4.
  - The `v0R` reduced fit keeps the inner barrel fixed at v0 and pins the cell-level outer barrel values, so it would inherit
    both.
- v2 direct correction (`/data0/devAlg/tests/sag/v2`):
  - k is smoothed in t with a degree-4 polynomial per φ bin. The map really rises to k ≈ 13–19 at |t| ≈ 1.9 near 150–170°
    and 330–350°, even in t.
  - Inner barrel staves use k averaged with the track counts of the map.
  - Replay noPV ⟨χ²/ndf⟩ (IBEdge / v0 / v2): B0 0.9195 / 0.9218 / 0.9207; B+ 1.0079 / 1.0134 / 1.0117;
    B− 1.0088 / 1.0155 / 1.0135.
  - Next: a reduced fit on v2 that also frees inner barrel stave TX, pinned by inner barrel rdphi ray cells (nT = 1).
- `v2R` reduced-fit inputs (`/data0/devAlg/tests/sag/v2R`):
  - Free: inner barrel stave TX, outer barrel module TX and RY, and the mean vertex.
  - Pins: 192 outer barrel and 20 inner barrel `rdphi` ray cells, re-centred on v2. The inner barrel cells use one t cell
    each, and `rSpanMin` 0.05 cm because 15° inner barrel cells often hold only two layers.
  - Priors: TX 10 µm centred on v2, module RY 1 mrad.
  - The 2-file pede test is full rank and feasible.
- checkResid of `sag/v2` against IBEdge:
  - Inner barrel: part of the v0 kinks is gone.
  - Outer barrel: the dips in dy vs Z at Lr3 z ≈ 20 cm and Lr5 z ≈ 32 cm, and the Lr4 offset at z > 25 cm, are one
    effect. They come from the step of the correction at the +z module boundaries (z ≈ 21 cm in Lr3/4, 31.5 cm in Lr5),
    where k(t) rises steeply. The rays through the start of the Lr4 end module (z = 21–25 cm) cross Lr3 at 17–20 cm and Lr5
    at 29–34 cm, exactly where the dips are.
  - v3 (`/data0/devAlg/tests/sag/v3R`) fits TX and RY per outer barrel module to the chip-level field; `AlignParam` gives
    Δx_loc = +RY·z_loc, RY in rad. The within-module misfit drops from 4.4 to 1.3 µm (Lr3).
  - Replay noPV ⟨χ²/ndf⟩ for B+: IBEdge 1.0079, v2 1.0117, v3 1.0101.
  - The `v3R` reduced-fit inputs supersede `v2R`.
- checkResid of `sag/v3R` (v3 + reduced fit) against v10n, v2 and IBEdge:
  - The outer barrel module-boundary dips of v2 are gone.
  - The inner barrel jumps are as in v2. IB−OB par0 at 12 cm dips by up to −50 µm in B+ and B− (not B0) at φ ≈ 2.1, 2.7,
    5.3 and 5.85. par2 and the field-odd par4 (±0.06) dip at the same φ. Vertex and Lr2 dy also jump there.
  - Cause: the IB sub-track is a parabola through the vertex and Lr0–Lr2, fitted with free curvature only for B≠0. Its
    extrapolation to 12 cm magnifies a non-collinearity of the rigid IB stave corrections by about 30.
    - Each layer's stave takes the field at its own φ (30°, 22.5° and 18° pitch). Where k(φ) varies, the three layers
      are not on one parabola for a given track.
    - Predicting Δpar0 from the v3R stave TX alone gives corr 0.73 with the measured B± change, slope 0.65.
    - It is the stave-boundary sawtooth of the n=2 itself, not only the steep peaks. Keeping n ≤ 2 of k on the IB still
      leaves 13–24 µm rms; n ≤ 1 leaves about 6 µm.
  - Why pede did not remove it:
    - The 15° IB rdphi cells pin the IB rotation pattern to its start value. For example, one cell holds only Lr0
      stave 3 and Lr2 stave 6.
    - In full-track fits the non-collinearity is a sub-µm misfit (model: 0.5 µm rms). Pede moved the IB staves by
      ≤ 0.5 µm.
  - Tuning the IB stave TX to cancel Δpar0 for one vertex resolution is not robust. An optimum for σ_PV = 15 µm gives
    84 µm rms at σ_PV = 60 µm.
  - Gauge-invariant model of a straight-track field (`/data0/devAlg/tests/sag/v4/model.py`):
    - Hybrid gauge: n ≤ 1 of k with β = ⟨r⟩_OB, n ≥ 2 with β = Σr²/Σr over the IB chips (3.45 cm), so the IB gets only
      n ≤ 1.
    - IB−OB par0 mismatch: v3-like 17–27 µm rms, hybrid 6 µm rms, independent of σ_PV.
    - Vertex DCA change rms: 1.7 µm (v3-like) vs 1.3 µm (hybrid). Lr2 leave-one-out rms: 0.9 vs 0.5 µm.
    - The cost is in the outer barrel:
      - Lr5/6 drφ rms grows from 2–10 µm to 24–42 µm, max 100–150 µm, with an outer barrel ray rotation change of
        44–60 µrad rms at n ≥ 2. ITS tracks cannot see it.
      - k left after correction: ±0.37–0.43 vs ±0.26.
      - Full-track visible misfit: 0.65–0.7 µm vs 0.5 µm.
  - Extra rigid DOFs of the IB staves to carry the φ-gradient of the field across the stave (model `sag/v4/radial.py`,
    `rz.py`, `rz2.py`):
    - Radial shift: needs 3.4/4.8/6.1 µm rms (Lr0/1/2, max 15 µm). It brings IB−OB par0 to about 6 µm, but adds a
      dz-vs-tgl slope of the same size per stave. IBEdge has 0.4–0.7 µm per unit tgl, not correlated with it, so dz
      would get 5–10× worse.
    - Stave RZ (17° tilt, dz = RZ·x·tgl, odd across the stave): needs 0.40–0.46 mrad rms (max 1.2). It halves IB−OB par0
      (16 → 8 µm rms). The dz-vs-x·tgl pattern of IBEdge is 0.10–0.17 mrad-equivalent and not correlated with it,
      leaving 0.37–0.48, so dz would get about 3× worse.
    - Both would make dz worse, so the IB stays as in v3/v3R.
- TRD/TOF test of the v4 ray rotation, using the `solB1A4` `pre` residuals:
  - Setup: the ITS is at IBEdge, and the TRD/TOF were aligned with B0 + cosmics. The GBL seed is the ITS-only inward refit,
    so `pre` at TRD/TOF is the ITS-only extrapolation.
  - Per track, the seed response to the v3 and v4 corrections was extrapolated to each TRD/TOF point: a line for B0, a
    parabola for B±.
  - Maps: 18 sectors × 4 tgl bins, TRD and TOF.
  - χ²/ndf of the `pre` map, with per-sector constants removed (IBEdge / v3 / v4):

    | field | TRD | TOF |
    |---|---|---|
    | B0 | 20.0 / 20.3 / 22.2 | 17.0 / 17.1 / 17.9 |
    | B+ | 22.9 / 9.3 / 7.8 | 8.3 / 3.6 / 2.9 |
    | B− | 43.5 / 18.2 / 16.3 | 18.2 / 10.5 / 9.6 |

  - The B0 − B+ gap rms (TRD/TOF) goes from 2.2–2.5 mm (IBEdge) to 1.0 mm (v3) or 0.95 mm (v4).
  - Splitting v4 − v3 into its IB and OB parts: B± want the OB part with a coefficient of 0.9–1.7 (±0.1–0.25). B0 TRD
    wants −1.5 ± 0.3; B0 TOF wants 0.4–1.2 ± 0.4.
    - For B± the OB part is a rotation of the OB relative to the IB, which an ITS-only seed with free curvature turns into
      curvature.
    - In B0, v3 does not move the line seed (OB gauge). v4 moves it by an n=2 of about 0.2 mm, close to opposite to the
      0.9 mm n=2 that B0 `pre` already has with the k phase.
  - The B0 preference is partly circular: the TRD/TOF were aligned with B0 against IBEdge.
- checkResid of `sag/v4` (direct correction, no reduced fit) against IBEdge. Fitted means of dy vs Z, run 562837 (B+)
  unless marked otherwise:
  - The IB dy-vs-φ jumps of v3R are almost gone, as the gauge model predicted.
  - At +z in the OB, B0 and B± move by the same amount:
    - Lr4 z > 25 cm: B0 goes from +3…+6 µm (IBEdge, the sagitta) to −2…0; B+ and B− go from about 0 to −4…−7 µm.
    - Lr5 near z ≈ 60 cm: B0 changes by −4…−8.5 µm, B− by −0.4…−8 µm.
    - The −z side is unchanged.
  - v0 and v2 (OB gauge, no reduced fit) already had the same B± dip at Lr4 z > 25 cm (−5…−10 µm), so it does not come
    from the gauge.
  - v3R has no B± dip, but at high +z it also keeps the IBEdge B0 residual: Lr4 +3…+5 µm, Lr5 +5…+11 µm. Its reduced
    fit traded the high-tgl sagitta removal back for B±.
  - The v4 snapshot reproduces the intended chip field: rφ difference from the model 1–3 µm rms, with no mean offset.
    The module TX/RY misfit does not correlate with the B± change (|corr| < 0.2).
  - The PV z does not matter: in Lr4 at z > 20 cm the B+ change is the same for any PV z.
  - The straight-ray model without multiple scattering (`sag/v4/model.py`) predicts a B± leave-one-out change ≤ 1 µm in
    Lr3–5 at any tgl. The model is therefore incomplete at high tgl. A likely reason is that multiple scattering makes
    the Kalman interpolation local, so B± also see a local r² field.
  - B0 debug of IBEdge: k with OB points only follows k from all points at every tgl, for example 4.2 / 5.7 at
    tgl 1.25 / 1.75 against 1.8 / 2.0 at −1.25 / −1.75. So B0 sees the high +tgl k as curvature inside the OB.
  - Open question: at high +tgl, B0 asks for a correction that B± reject. Either that part of the B0 k is not geometry,
    or B± see it differently. It does not depend on the gauge.
- `sag/v4t` (`/data0/devAlg/tests/sag/v4t`): v4 with the smoothed k map frozen in t beyond |t| = 0.9. It tests whether
  the v4 B± OB +z dip comes from the high-|t| map. Maximum OB |TX| drops from 47/43/113/150 to 22/27/67/94 µm
  (Lr3–6). Per-sensor tables for v3, v4, v4t, v5 (NLO = −1) and v5t are in `sag/v4t/chiptab.txt`.
- Cosmic top/bottom step against the corrections (`sag/tools/cosm`):
  - Method: `cosmResp.C` fits each cosmic with line + k·u·r + step, as `sagITS2.C` mode 1. It also gives the linear
    response of the step to each per-sensor rφ table. `ana.py` and `ana2.py` take medians over 9 φ × 4 |d0| cells.
  - Validation: the response to the IBEdge → v10n chip-level geometry difference predicts the observed
    v10n − IBEdge step difference with coefficient 1.27 ± 0.11 (χ²/ndf 5.7 → 1.6). The v10n cosmics are a different
    selection of the 2025 runs.
  - Applying the corrections makes the IBEdge step worse in both years. χ²/ndf of the cell medians:

    | year | observed | v3 | v4 | v4t | v5 | v5t |
    |---|---|---|---|---|---|---|
    | 2025 | 17.2 | 21.3 | 29.4 | 27.0 | 26.6 | 25.9 |
    | 2026 | 25.8 | 27.5 | 38.6 | 38.3 | 37.6 | 37.3 |

  - The fitted coefficient of the observed step on the predicted removal is 0.09 ± 0.07 / 0.34 ± 0.07 for v3, and
    −1.4 to −3.7 (± 0.1–0.16) for the gauges that rotate the OB.
  - So the large-d0 step is not the B0 sagitta in any gauge. Its φ pattern anti-correlates with the response of the
    v4/v5 OB rotation, and the cosmics disfavour that rotation. v3 is close to neutral.
  - Two-component fits (v3 + (X − v3)) give unstable coefficients of −1 to −3.7 for both components, so they do not
    isolate a preferred b.
- Cosmic top/bottom step for near-vertical cosmics (φ mod 180° in 70–110°), IBEdge, 2025 / 2026 (`sag/tools/cosm/cosmOB.C`):
  - Fit line + k·u·r + step, all points:
    - |d0| < 2 cm, IB hits in both halves: step 0 ± 1 µm and k ≈ 0 ± 0.3. Collisions at these φ also give k ≈ 0.
    - |d0| = 5–12 cm, OB only by geometry: step −5…−17 µm. At |d0| = 12–20 cm it is −3…−8 µm.
    - OB-only tracks at |d0| < 2 cm (no IB hit): −2…−8 µm, ± 7 µm each.
  - Without the IB, step and k are degenerate. For OB points u·r ≈ sign(u)·const, so the k-free step equals the
    line + step (no k) step plus 6.3–8 µm per unit k, with correlation 0.99.
  - The line + step fit (no k) with OB points only:
    - |step| ≤ 2 µm at every |d0|, with one exception: d0 = −12…−5 cm gives −7 / −3 µm (2025 / 2026), while
      +5…+12 cm stays at ≈ 0.
    - Tracks that do have IB hits in both halves, refitted without them: 0.3 ± 2 µm.
  - So the large-d0 step of the earlier entries is mostly the fitted cosmic k: −0.8 ± 0.2 / −1.2 ± 0.16 for vertical
    OB-only cosmics at |d0| = 5–20 cm. It is not an IB-related half-barrel offset.
  - The cosmic Task A test of the corrections used that same k-free step, so what it tested is essentially the OB-only
    cosmic sagitta.
- checkResid of `sag/v4t` against IBEdge, v3R and v4. Fitted means; rms over the bins:

  | quantity | IBEdge | v3R | v4 | v4t |
  |---|---|---|---|---|
  | Lr2 dy vs φ, rms B+ / B− | 1.20 / 1.58 | 2.07 / 2.63 | 1.34 / 1.89 | 1.27 / 1.81 µm |
  | IB−OB par0 vs φ, rms B+ / B− | 8.5 / 11.7 | 20.3 / 23.4 | 9.5 / 13.6 | 8.9 / 12.9 µm |
  | Lr4 dy vs Z, rms B+ / B− | 1.1 / 1.2 | 1.2 / 0.9 | 3.4 / 3.5 | 2.1 / 2.3 µm |
  | Lr4 dy vs Z, rms B0 | 2.8 | 1.7 | 1.2 | 1.1 µm |

  - The IB stays at the IBEdge level.
  - Most of the B± OB +z dip of v4 is gone. What remains:
    - Lr4 at z ≈ 25–30 cm: −2…−4 µm in B+ and B− alike.
    - Lr4 vs tgl: −4…−5 µm at tgl ≈ 1.8–2 (v4: −8…−9).
    - Lr5, last z bin, B+: −10.6 µm (IBEdge −7.1, v4 −14.6).
  - As expected, B0 keeps the sagitta beyond the freeze point at the far +z ends:
    - Lr5 near z ≈ 65 cm: +11.4 µm (IBEdge +12.3, v4 +3.8).
    - Lr4, last bin: +2.6 µm (IBEdge +6.4).
  - So the B0/B± disagreement is confined to tgl ≳ 1 on the +z side.
- Replay noPV ⟨χ²/ndf⟩ on the IBEdge `_ITS` Mille data:

  | | IBEdge | v3 | v3R | v4 | v4t |
  |---|---|---|---|---|---|
  | B0 | 0.91954 | 0.92055 | 0.92022 | 0.91989 | 0.91982 |
  | B+ | 1.00792 | 1.01014 | 1.00889 | 1.00956 | 1.00885 |
  | B− | 1.00879 | 1.01179 | 1.01070 | 1.01088 | 1.01009 |

  - v4t, with no reduced fit, is the cheapest correction in every dataset. Against IBEdge it costs +0.03 % (B0),
    +0.09 % (B+) and +0.15 % (B−); v3R costs +0.07 %, +0.10 % and +0.22 %.
- TRD/TOF `pre` test with the v4t table (`solB1A4`, same method as for v3/v4):
  - χ²/ndf with per-sector constants removed, TRD / TOF:

    | field | v4 | v4t |
    |---|---|---|
    | B0 | 22.2 / 17.9 | 22.1 / 17.9 |
    | B+ | 7.9 / 2.9 | 7.5 / 2.8 |
    | B− | 16.3 / 10.2 | 17.0 / 10.3 |

  - B0 − B+ gap rms: 968 / 906 µm, against 976 / 943 (v4) and 1005 / 987 (v3).
  - Freezing k beyond |t| = 0.9 costs nothing at TRD/TOF.

## 2026-11-24: the PbPb HB-only fit `solPbHBA0` took the helix family d + a·r + c·r²; `sagitta` global mode
- `ITS_RB_HBonly.json` on the PbPb mp2data (568664) improved the IB structures but shifted the baselines: Vtx −9 µm,
  Lr3 −8.5, Lr4 +11.6, IB-OB par0 about −55 µm and par4 +0.11 GeV⁻¹, against IBEdge on the same run.
- The 14 HB RZ give a layer-averaged rφ = d + a·r + c·r² (residuals < 0.5 µm), with d = +10.9 µm, a = 12.8 µrad and
  c = −0.109 µm/cm² (k = −10.9 in the units of the 2026-11-22 sagitta entry, against +1.38 measured with B0). This is a
  reparametrisation of every helix. The refitted PV cannot follow d, which produces the vertex and IB-OB shifts.
- `WeakModesDiag` could not show it: `curl` duplicates the rigid rotation and the basis had no r² term, so the sagitta
  appeared as `tangentialPolar_r0t0` = +94 µm and `r0t2` = −139 µm. Added the `sagitta` mode (rΔφ = ε·r²,
  `Volume::GlobalMode`, last, so the earlier equation indices are unchanged). The rerun gives `sagitta` = −174 µm at
  39.7 cm and `tangentialPolar_r0t0` = +10.5 µm, and the rms after the modes drops from 8.1 to 1.5 µm.
- Mille replay: removing the family costs Δχ² ≈ 27.8k on the records without a vertex. The vertex records, only 5.4k of
  1.9M with `maxTracksPerMultiTrackPV=6`, oppose it by 1.1k. The driver is a change of dy with incidence between pp
  562837 and PbPb 568664: in the IB, k = −2.9/−4.1/−4.3 µm per unit tanα. It is the same for both charges and for all
  cluster sizes, i.e. like a 3–4 µm radial offset of the IB measurement planes. HB DOFs reach it only through the stave
  plane rotation that comes with a layer RZ, and the cheapest rφ translation that comes with it is the helix family.
- Configs `ITS_RB_HBonly_v2.json` (per-layer curl groups, `groupModesRelToRoots=false`) and `ITS_RB_HBonly_v2b.json`
  (`tangentialPolar_r0t0` + `sagitta` + ITS RZ pin), both with harmonic-1 modes and a 0.1 mrad RZ prior. Details in
  [HBLevel_adjustment.md](HBLevel_adjustment.md#result-of-stage-1-solpbhba0-and-the-weak-mode-constraints).

## 2026-11-24: reduced fit v4tR on top of v4t: better ITS residuals, worse TRD/TOF extrapolation
- `sag/v4tR`: IB fixed at v4t; free: OB module TX + RY and the mean vertex. 192 OB-only `rdphi` ray pins
  (24 φ × 8 t, re-centred on v4t), TX 10 µm and RY 1 mrad priors centred on v4t. Data B0, B0Bis, B+, B+Bis, MINRES-QLP.
  The modules move by 2.4–4.5 µm rms in TX (up to 40 µm on Lr6 end modules) and 0.03 mrad in RY.
- checkResid, rms over bins (µm), B0 / B+ / B−:

  | | IBEdge | v3R | v4t | v4tR |
  |---|---|---|---|---|
  | Lr2 dy-φ | 0.84 / 1.20 / 1.58 | 1.47 / 2.07 / 2.63 | 0.92 / 1.27 / 1.81 | 0.92 / 1.27 / 1.82 |
  | IB−OB par0-φ | 5.2 / 8.5 / 11.7 | 6.5 / 20.3 / 23.4 | 5.6 / 8.9 / 12.9 | 4.8 / 8.6 / 13.3 |
  | Lr4 dy-Z | 2.82 / 1.12 / 1.20 | 1.73 / 1.24 / 0.92 | 1.09 / 2.14 / 2.26 | 1.59 / 1.02 / 1.31 |
  | Lr4 dy-tgl | 2.82 / 1.06 / 1.13 | 1.95 / 1.23 / 0.81 | 1.40 / 2.18 / 2.26 | 1.83 / 0.97 / 1.23 |

  - The IB stays clean, and the B± Lr4 +z dip of v4t is gone (Lr4 at z ≈ 25–30 cm: B+ −0.4…−1.0 µm, against −2.7…−4.3).
  - B0 gets back about 60 % of the high +tgl sagitta: Lr4 dy at tgl 1.0–1.6 is 1.4–3.9 µm (IBEdge 3.5–5.6, v4t
    0.4–2.1). Lr5 at z ≈ 65 cm is 12.4 µm, as in IBEdge.
- Replay, noPV ⟨χ²/ndf⟩ B0 / B+ / B−: v4tR 0.91959 / 1.00834 / 1.00983, against v4t 0.91982 / 1.00885 / 1.01009 and
  IBEdge 0.91954 / 1.00792 / 1.00879. It is the best correction inside the ITS in every field, B− included.
- TRD/TOF `pre` (solB1A4), χ²/ndf with per-sector constants removed, TRD / TOF. v3R is evaluated for the first time;
  the earlier tests used the v3 table:

  | field | IBEdge | v3 | v3R | v4t | v4tR |
  |---|---|---|---|---|---|
  | B0 | 20.1 / 17.0 | 20.3 / 17.1 | 20.1 / 17.0 | 22.1 / 17.9 | 22.1 / 17.8 |
  | B+ | 24.3 / 8.3 | 9.4 / 3.6 | 22.1 / 8.1 | 7.5 / 2.8 | 12.5 / 4.6 |
  | B− | 43.5 / 18.7 | 18.2 / 11.1 | 43.6 / 18.6 | 17.0 / 10.3 | 29.1 / 14.9 |

  - B0 − B+ gap rms, TRD / TOF: IBEdge 2225 / 2491, v3 1005 / 987, v3R 1606 / 1745, v4t 968 / 906, v4tR 1225 / 1341 µm.
  - **The reduced fit (v3R) gives back most of the TRD/TOF gain of v3; v4tR gives back about a third of that of v4t.**
    B+ is in both fits, so ITS-internal B+ data and the B+ TRD/TOF extrapolation disagree.
- Geometry, chip by chip, from the built geometries (`geoChip.C`):
  - Per (φ, t) cell over the OB chips, the r² term of v4tR − v4t does not undo that of v4t. Its regression on v4t is
    +0.1…+0.37.
  - The OB line (a + b·r per cell) extrapolated to r = 380 cm changes by 75–140 µm rms over φ, uncorrelated with v4t,
    whose own change is 250–600 µm. That is the size of the TRD/TOF loss.
  - The OB `rdphi` cells pin only the mean angular displacement Σ d/r per cell, not the OB slope b. The slope b sets the
    OB track direction at TRD/TOF, and the ITS data determine it with far less precision than the TRD/TOF lever arm
    needs.
- Note: `geoChip.C` writes the OB chips in the order of the TGeo physical-node list, not in the sensor-ID order of the
  chip tables. Join the two by position, never by row.

## 2026-11-24: v4tR2 (OB slope pinned per cell): TRD/TOF at the v4t level; the B± Lr4 +z dip is the same mode
- `sag/v4tR2`: as v4tR, but the OB `rdphi` ray pins are split at r = 30 cm (Lr3–4 and Lr5–6 separately,
  `ITS_RB_sagRed3.json`, 384 equations). Per (φ, t) cell they fix the mean ray rotation and the OB slope at v4t.
  Module TX moves 0.75 / 0.91 µm rms on Lr3 / Lr4 and 3.2 / 3.6 µm on Lr5 / Lr6.
- Replay, noPV ⟨χ²/ndf⟩ B0 / B+ / B−: v4tR2 0.91963 / 1.00849 / 1.00992, between v4tR (0.91959 / 1.00834 / 1.00983)
  and v4t (0.91982 / 1.00885 / 1.01009).
- TRD/TOF `pre`, χ²/ndf TRD / TOF: B0 22.1 / 17.8, B+ 7.7 / 2.8, B− 17.3 / 10.6. The B0 − B+ gap rms is 964 / 902 µm.
  This is the v4t level (B+ 7.5 / 2.8, gap 968 / 906), where v4tR had B+ 12.5 / 4.6 and a gap of 1225 / 1341.
- checkResid:
  - The IB is unchanged.
  - B0 improves on v4t: Lr3 dy-Z rms 1.28 (v4t 1.54), Lr5 dy-tgl 3.62 (4.02). The high +tgl B0 sagitta stays
    removed: Lr4 dy at tgl 1.0–1.6 is 0.7–2.4 µm.
  - The B± Lr4 +z dip is back at the v4t size: B+ −2.1…−3.8 µm at z ≈ 25–30 cm, Lr4 dy-Z rms 1.85 / 2.05.
    Lr5 dy-Z in B± gets slightly worse (2.44 / 2.47, v4t 2.09 / 2.42).
- **Conclusion:** the B± Lr4 +z dip and the TRD/TOF extrapolation are carried by the same degree of freedom, the
  per-cell OB slope. Removing the dip inside the ITS (v4tR) costs a third of the TRD/TOF gain. The B± tracks inside the
  ITS want a different OB direction from the one their own extrapolation to TRD/TOF wants. That is either a
  non-geometric ITS effect at high tgl (multiple scattering or incidence, see the `model.py` caveat of the 2026-11-23
  review), or a TRD/TOF geometry that absorbed the old ITS direction.

## 2026-11-24: absolute mean vertex in the `MilleRes` output
- The fitted `PVT/meanVertex` values of `solPbHBA0v2b` (X, Y = +19.0, +9.5 µm) looked inconsistent with the
  vertices refitted by checkResid with the same geometry (−0.0055, −0.1939 cm). They are corrections to the slot prior,
  the CCDB `MeanVertexObject` plus `mvbias` (−0.0074, −0.1949, −0.0341). Prior + correction = (−0.00551, −0.19399,
  −0.219), which agrees with checkResid to < 0.5 µm in X/Y. The prior was only in the `MilleData` log.
- The `MilleData` run now stores the prior of every slot in its `ProcessingStats` (`mvPriorBySlot`, class version 5).
  `AlignParams.mvPriorStatFile` at `MilleRes` adds `reference` and `absolute` per slot to `result.json` and logs them
  (see the Mean Vertex section of `DOFConfig_rules.md`).

## 2026-11-24: TRD/TOF refits on top of IBEdge and v4tR2 (no B−): the TRD stack-0/4 dY pattern is a layer alternation
- Fits on the IBEdge recordings without B−: `solB2A4` (ITS = IBEdge) and `solB2v4tR2` (ITS fixed at v4tR2 through
  `startFromMilleRes`). The reference is `solB1A4` (same data plus B−).
- The steerings differ. `solB2v4tR2` has the `solB1A4` constraints (`ITSEnvTRDTOFch4_RB.json`: TRD sector RX/RY
  free, TZ pinned, TOF curl). `solB2A4` has the `ITSEnvTRDTOFB0only_RB.json` constraints: ITS HB RZ + HB curl,
  TRD sector TZ free, sector RX/RY fixed, radialScaling.
  - In `solB2A4` the chambers take over the missing sector tilt: chamber TX median over sectors goes from −3…−5 mm in
    stack 0 to +4…+5 mm in stack 4. The chamber priors are TX, TY 1 mm and RX 1 mrad; the sector RX/RY have no mean
    constraint in either config.
  - `solB2A4` is therefore not the IBEdge reference for `solB2v4tR2`.
- Unbiased residuals, excess rms of the chamber means, sqrt(⟨m² − e²⟩), over chambers with error < 100 µm.
  `solB1A4` / `solB2A4` / `solB2v4tR2`:

  | | B0 | B+ | B− |
  |---|---|---|---|
  | TRD dY (µm) | 206 / 193 / 203 | 157 / 182 / 174 | 215 / 273 / 273 |
  | TRD dZ (µm) | 2711 / 1623 / 2684 | 3934 / 1489 / 3421 | 3420 / 2404 / 3506 |

  - TOF dY improves with v4tR2 in B0 and B+: z-slice 0 755 → 234 and 700 → 144 µm, slice 4 789 → 696 and
    923 → 400 µm.
  - The free sector TZ makes `solB2A4` best in TRD dZ.
  - The `solB2` check runs have errors about 1.5× those of `solB1A4` (less statistics), so the χ² of the means is not
    comparable between them.
- The large L3/stack 4 dY deviations are not specific to L3. Stacks 0 and 4 have a dY component that alternates in
  sign from layer to layer, A = ⟨(−1)^l dY⟩:
  - 100–250 µm rms over sectors, ≈ 3–7 mm in z through the ±2° pad tilt (28.6 µm z per µm of A);
  - it is present in `solB1A4` already;
  - it depends on the field: the stack-4 mean A is B0 −124, B+ +101, B− +171 µm, and stack 0 has the opposite signs.
  - The odd layers (L1, L3, L5) show −A. L3 is the one with the most live chambers in stack 4.
  - `solB2v4tR2` keeps the `solB1A4` amplitude (stack 4 rms 164 / 201 / 328 µm, `solB1A4` 196 / 164 / 247 µm).
    `solB2A4` changes it by up to 500 µm in sm12–14, where its sector TZ moves by 11–18 mm.
  - A field-dependent alternation is not a rigid chamber shift. It points to the pad-tilt correction with the track z or
    to a field-dependent z of the tracklets at large |tgl|. Not yet understood.

## 2026-11-25: PbPb HBonly_v2 vs v2b: the q/pT dip finds the fake sagitta; what is left is stave rφ
- `solPbHBA0v2` (`ITS_RB_HBonly_v2.json`, per-layer curl groupModes) and `solPbHBA0v2b` (`ITS_RB_HBonly_v2b.json`,
  tangentialPolar_r0t0 + sagitta) on the `Mille_Pb_MP2` data give the same checkResid residuals, down to per-stave and
  per-module means.
  - Their HB solutions differ. v2b − v2 is a translation decreasing with r: ≈ 11 µm in the IB, ≈ 0 at Lr5,
    −3…−8 µm at Lr6 (`drawHBShift.C`).
  - The d + a·r part of it is invisible to the residuals.
- Left over on PbPb 568664 vs pp B+ 562837, as the excess rms of the means, with the B− 564644 − B+ difference as the
  noise floor:
  - dz in all projections, and dy vs Z and vs tgl, are already at the B+ level.
  - dy per stave: Lr0–6 0.8 / 0.7 / 1.5 / 2.0 / 2.0 / 2.6 / 2.1 µm vs floor 0.3 / 0.4 / 0.6 / 1.1 / 2.8 / 1.8 / 0.9.
  - OB HS0−HS1 rφ offset: 2.4–4.8 vs 1.2–2.7 µm.
  - OB half-stave rφ z-slope, end to end: 5–8.5 vs 2.6–6.3 µm.
  - The minimal retune proposed is IB stave TX plus OB half-stave TX, RY on top of v2b, with the HB mean of the
    half-stave RY pinned.
- New estimator of the curvature bias of the ITS-only tracks (`macro/getSagitta.C`, `doc/studying_sagitta.md`). The
  offset δ of the q/pT spectrum is the one that makes the mirrored window counts N(δ+x)/N(δ−x) constant in
  |q/pT| 0.06–0.85, i.e. the same charge ratio at every pT. Results in 1e-4 (GeV/c)⁻¹:
  - IBEdge: pp B+ −24 ± 4, B− +30 ± 3. It flips with the field, so it is geometric; the field-even part is +3. This
    agrees with the known IBEdge sagitta, k ≈ 2 at 13e-4 per unit of k.
  - PbPb: IBEdge −28, v2b −28, v2 −46, solPbHBA0 +116. The last is k ≈ −11, the value expected from its fitted
    c = −0.109 µm/cm².
  - Matched tracks give v2 − v2b = −20 independently of the charge abundances, so v2 adds Δk ≈ +1.4 of fake sagitta.
  - Track by track, v2b − IBEdge averages +4 but has a ±20 per-HB cos φ modulation with a jump at φ = π. The
    estimator's per-60° precision, about ±8, cannot confirm or refute it.
- Charge abundances: the charge ratio is a free parameter, so only its pT dependence inside the window matters. Two
  checks:
  - Low-pT and high-pT windows agree, except pp B+ (−45 ± 8 vs −14 ± 5). The absolute δ is therefore good to about
    ±5e-4.
  - Per-sector values are biased by charge-dependent acceptance, which flips with the field like a geometric bias.
- Conclusion: v2b is preferred over v2, whose smaller shifts come with a fake sagitta.

## 2026-11-25: PbPb HBonly_v3b: HB RX/RY rotate the whole ITS; the `ITS` NoCross pin misses the lab gauge
- Motivation for v3b. On top of v2b, the per-stave rφ z-slopes on 568664 (relative to pp B+ 562837) show:
  - a cos φ pattern per layer and HB, i.e. an HB rotation about x: Lr3 −7.4, Lr4 −12.8, Lr5 −6.9, Lr6 +2.2 µrad in
    HB0, weaker in HB1;
  - no half-stave signal beyond the noise floor (HS0 − HS1 2–4 µm, floor 0–2).
  - `ITS_RB_HBonly_v3b.json` = v2b + HB RX, RY (prior 30 µrad), with RX, RY added to the `ITS` `pinChildrenMeanNoCross`.
- `solPbHBA0v3b`: pede χ² only 9.5k below v2b. The HBs rotate by ≈ −97 µrad about the lab x and ≈ −23 µrad about the
  lab y in all 14 HBs, with the beam-line slopes following (SlopeY +53 → +156, SlopeX −29 → −62 µrad).
  - Cause: `ITSUHalfBarrel1` is rotated by π about z w.r.t. `HalfBarrel0`, and `pinChildrenMeanNoCross` sums the local
    DOFs with +1/14. For TX, TY, RX, RY it pins the layer-averaged top − bottom lab difference and leaves the common lab
    motion free. With the mean vertex free, an ITS rotation about x/y is a beam-line slope: a gauge held only by the
    HB priors. The same holds for TX, TY in v2 and v2b (common lab TX ≈ +13 µm in the IB, compensated by MV X).
  - Without the gauge, the v3b rotations are: top IB vs top OB ≈ −30 µrad in RX, IB vs OB ≈ −17 µrad in RY in both
    halves, no OB layer-relative rotation.
- Residuals are blind to the gauge, and v3b changes little else:
  - stave z-slope cos term: Lr4 HB0 −12.8 → +1.6, Lr5 HB0 −6.9 → −3.3, Lr3 HB0 −7.4 → −4.3, but Lr3 HB1 +2.9 → +6.8;
  - per-stave dy excess rms unchanged (Lr3 2.0 → 1.9, Lr5 2.6 → 2.5 µm), per-module unchanged (Lr3 4.0, Lr5 4.5 µm);
  - `getSagitta.C`: −26 ± 3, as v2b.
  - What is left is at the stave/module level, not at the HB level.
- Fix:
  - new DOF-config clause `pinChildrenMeanNoLever`: the children's DOFs rotated into the parent frame without the
    lever-arm terms, i.e. the common motion in the parent frame (`Volume::addChildrenMeanTerms`, `MeanTerms`);
  - `pinChildrenMeanNoCross` is unchanged (mean of local DOFs, which is what it means for staves around an HB); its doc
    now warns about children with differently oriented frames;
  - `ITS_RB_HBonly_v3c.json` = v3b with the transported `pinChildrenMean` on `ITS`, equivalent to NoLever here
    (lever-arm coefficients ≤ 0.005 per unit rotation, the HB origins being within ~2.5 mm of the ITS origin).
- Steering regenerated with the current build: v3b `mp2con.txt` is identical with and without the change. Both differ
  from the file of the original v3b run in the global-mode constraints (extra small OB HB TZ terms): that run used an
  older binary.

## 2026-11-25: TRD/TOF envelopes made rigid-body alignable, for the global alignment wrt the TPC
- Goal: align ITS, TRD and TOF relative to the TPC, the TPC position fixed (only its drift free) and each of the
  three detectors moving as one rigid body.
- That was not possible for TRD and TOF: their envelopes were flagged `setRigidBodyAllowed(false)`. Freeing the
  supermodules instead gives 18 independent rigid bodies, and no clause can tie them into a single one.
- The flag was not needed: the envelope L2G is the identity, so the derivative chain gives the lab-frame global motion.
  `collectNewCumulativeDeltas` already transports the correction of a virtual volume to its descendants for the
  alignment objects.
- Fix: the flag is dropped for the TRD and TOF envelopes (it is kept for the TPC envelope); new config
  `doc/ITSTRDTOF_global_vs_TPC.json`.

## 2026-11-25: PbPb HBonly_v3c: gauge removed, residuals as v3b, the HB level is exhausted
- `solPbHBA0v3c` (`ITS_RB_HBonly_v3c.json`, transported `ITS` pin) behaves as designed:
  - the common lab TX/TY/RX/RY of the 14 HBs is 0 (v3b: RX −97, RY −23 µrad; v2b: TX +7, TY +4 µm);
  - mean vertex: slopes −40/+59 µrad (v2b −29/+53, v3b −62/+156); X, Y 4.8, 1.2 µm (v2b 19, 9.5 µm), following the
    IB common shift (−13.5 µm), so the vertex stays where it was relative to the IB;
  - remaining lab rotations: IB HB0 RX −10..−29 µrad vs OB +4..+9; RY IB −4..−16 vs OB +4..+10 µrad in both halves.
- pede χ²: v3c 21077131, v3b 21077207, v2b 21086749. v3c frees the layer-averaged top−bottom TX/TY/RX/RY that the v3b
  `NoCross` pin held at 0; it moves by ~6 µrad and ~5 µm for −76 in χ², a nearly flat direction.
- Residuals: v3c = v3b within 0.1 µm per stave and per module.
  - The Lr3 stave z-slope cos term moves with that flat direction (HB0 −4.3 → −8.2, HB1 +6.8 → +1.9 µm/m), at no
    χ² cost: it is not determined by the data at the HB level.
- Per-stave quantities relative to `ibeBp` (dy offset at z=0, dy and dz z-slopes), with a per-HB c0 + cos φ + sin φ
  removed, i.e. what HB rigid-body motions can produce:
  - v3c already reaches that floor for Lr4/Lr5 dy slopes (1.5 → −0.6, 2.4 → 1.2 µm/m);
  - what remains is the same as for the unrefitted `ibePb`: dy offsets 1.5–2.4 µm, Lr3 dy slope 5.5 µm/m, dz slopes
    3–5 µm/m.
  - The PbPb-vs-pp change left in the residuals is stave/module-level, beyond the reach of any HB-only configuration.

## 2026-11-25: PbPb HBonly_v3d: the layer-averaged top−bottom motion pinned
- In v3c the layer-averaged top−bottom TX/TY/RX/RY is almost flat (see the v3c entry): a relative rotation of the two
  halves about the IP keeps tracks from a point-like vertex consistent, and only the vertex z spread and the HB
  overlaps see it. Cosmics would measure it, but there are none for the fall 2025 PbPb period.
- `ITS_RB_HBonly_v3d.json` = v3c plus `pinChildrenMeanNoCross` [TX, TY, RX, RY] on `ITS`: with the π-rotated HB1 frame
  this pins the layer-averaged top−bottom difference at the starting (IBEdge, pp + cosmics) value. TZ and RZ are left
  out, their `NoCross` equation being the transported one.
- Regenerated steering: 16 constraints, rank 16 (smallest/largest singular value 0.022, v3c 0.025).

## 2026-11-26: PbPb v4c: stave TX, RY on top of v3d; ray cells replace the rotation pins; mean-pin guard ignores lever arms
- Goal: the stave-level residual left by v3d on 568664 (relative to pp B+ 562837, see the v3c entry): per-stave rφ
  offsets 1.5–2.4 µm and rφ z-slopes (Lr3 5.5 µm/m), with no motion of half-staves or modules on a stave.
- `ITS_RB_v4c.json`: v3d + stave `TX` (rφ) and `RY` (rotation about the stave's radial axis, i.e. an rφ slope along
  z) for all 192 staves, priors 20 µm and 50 µrad. The stave local frame (x ≈ rφ, the IB tilted by ~17°; y ≈ −r;
  z = beam) was checked in the geometry. The dz z-slopes per stave (3–5 µm/m) are a z scale, which no stave rigid
  body can produce. They are left out.
- Weak directions added by the staves:
  - A uniform stave `TX` within an HB is the HB `RZ`. No transported equation exists for it (a translation does not
    feed a rotation), hence `pinChildrenMeanNoCross` [TX] on the HBs.
  - Ray modes. A stave `TX` ∝ r and a stave `RY` common to all layers at a given φ rotate every track by g(φ) and
    θ(φ)·tgλ. The axisymmetric global modes do not cover these.
  - Fix: `rayModes` `rdphi` over the OB (`rMin` 10 cm), 24 φ × 2 t cells (t < 0 and t > 0). The OB-only cells avoid
    the IB t smearing by the vertex z. They keep the IB/OB relative rotations, which the tracks measure.
  - The `ITS` RX, RY, RZ pins and `tangentialHarmonic1` lie in the ray span and are dropped. Together with the cells
    they would pin the relative IB/OB rotation. The common rotation and the top−bottom relative rotation (v3d's
    `NoCross` RX, RY) are now held by the cells.
  - Added as global modes over the staves: `twist` (∝ r², not a ray field) and `tangentialPolar_r0t1`. The latter is
    the t-odd partner of `tangentialPolar_r0t0`, seen only through the vertex.
- The first steering of v4c had an equation on HB `TZ` with stave `RY` coefficients of ~0.025 and no stave
  translation in it.
  - Cause: the lever arm of a stave rotation about its own origin through the 1–2° stave tilt (`j(TZ, RY)`
    ~0.5 cm) passed the `MinChildrenCoupling` guard, which compared couplings of mixed units. No sensor moves along
    z under that rotation.
  - Fix: `Volume::maxChildrenCoupling` counts only the same-kind (translation/translation, rotation/rotation)
    couplings; the written equation is unchanged. The regenerated v3d steering is identical.
- v4c steering: 129 constraints over 468 rigid-body parameters, rank 129. The smallest/largest singular value
  ratio is 2.5e-3, the weakest combination being in the ray cells at the HB boundaries (φ ≈ 0, π).
- Running the steering-only workflow (`--output MilleSteer`) from a non-interactive background shell hung the DPL
  driver at start, with no device spawned and no CPU used. It runs (7 s) with stdin redirected from `/dev/null` and
  its own `--session`.

## 2026-11-29: workflow scripts reorganised into `scripts/`, `AlignParams` defaults moved to the production values

- The `doc/*.sh` wrappers (one copy per dataset, each with its own hardcoded paths and environment names) are replaced by a
  common, environment-driven set in `scripts/`, all variables prefixed `ALG` and defined once in `scripts/setenv_align.sh`:
  - `proc0.sh` (+ `badProc*.sh`) → `scripts/algwfProc.sh` (one workflow call) driven by `scripts/o2data2mille.sh` (loop over a data list);
    `produceMilleDebug.sh` makes the debug files for the check of a solution.
  - `sol.sh`, `solPb.sh`, `batSol*.sh` → `scripts/solPede.sh` (steering, `pede`, `MilleRes`, CCDB objects), `scripts/batSolPede.sh`;
    `resToCCDB.sh` is now the last steps of `solPede.sh` (`makeCDB.sh`).
  - `doc/runCheckResid.sh` → `scripts/runCheckResid.sh`; `batResRS.sh` → `varia/batCheckResid.sh`, `reResidAll*.sh`/`rpv0.sh` →
    `varia/redrawCheckResid.sh`, `drawTRDTOF.sh` and `closure_chipRY.sh` → `varia/`.
  - Each script checks at the start that the variables it needs are set (`require_env`) and stops on the failure of a stage
    (the old ones went on with a stale `millepede.res`, or merged partial outputs of a failed job).
- ROOT macros and helpers used by the workflow moved from `macro/` to `scripts/` (installed to `share/scripts`):
  `drawWeakModes.C`, `drawHBShift.C`, `drawLocalFrames.C`, `getSagitta.C`, `CreateTimeSlots.C`, `makeCDB.sh`, `label_mille_results.py`,
  `haddv.py`, `merge_runs.sh`, `truncateLog.sh`; `macro/trdTofResid.C` became `scripts/TRDTOFResid.C` (function `TRDTOFResid`,
  default output names `TRDTOFResid_hman.root`, `TRDTOFResid.pdf`). Exploratory macros not needed by the workflow are in `varia/`.
- `AlignParams` defaults were the ones of the first tests while every production run overrode them from the wrappers' `EXTRACONF`
  (`badProcPb25.sh`, `badProcTrdTof*.sh`). They now carry the production values: `minPt` 0.4 → 0.8, `useMultiTrackPVConstraint` 1 → 4,
  `extraClsErrY/ZITS` 0.001 → 0.0003, `extraClsErrY/ZTRD` 0.05/1.5, `extraClsErrY/ZTOF` 0.5/0.5. Also changed: `extraClsErrY/ZTPC` 0 → 0.1,
  `CollGBLSeedITSOnly` true → false (no observation recorded for these two). Runs which relied on the old defaults must now set them.

## 2026-12-02: q/p as the GBL curvature parameter

- GBL keeps its curvature parameter continuous across a scatterer; the kinks act on the two direction parameters only. The
  parametrisation inherited from the ITS3 alignment (`toGBLOrder`: q/pt, snp, tgl, Y, Z) therefore forbids the change of q/pt that
  every scattering in tgl implies at fixed |p| (q/pt = q sqrt(1 + tgl²) / p, d(q/pt)/dtgl = (q/pt) tgl / (1 + tgl²)). The KF keeps it
  (the cov(tgl, q/pt) term of `correctForMaterial`). On MC, q/pt(propagated) − q/pt(true) between the ITS and the TPC follows this
  prediction from Δtgl with slope 1.01, largest at |tgl| ≳ 1 where the material is.
- Changed: with field the GBL curvature parameter is q/p; the transport jacobians are transformed at both ends, D(to) J D(from)⁻¹ with
  D = d(q/p, snp, tgl, Y, Z) / d(q/pt, snp, tgl, Y, Z) at the reference states. Scatterers, measurements and global derivatives are
  unchanged (they act on the directions and offsets); `gblRefCorr[0]` of the debug output is converted back to q/pt. At B = 0 nothing changes.
- Validation (no-distortion Pb-Pb MC, 161 k tracks with truth at the last ITS and the first TPC point): the fitted q/pt jump between the
  two points minus the true one, regressed on the predicted coupling, slope −0.97 with q/pt → −0.04 with q/p; q/pt at the ITS end 10–21 %
  sharper at |tgl| ≥ 0.9; TPC end, χ²/ndf and accepted tracks unchanged; mean unbiased TPC residuals per voxel change by ≤ 2 µm, ITS residual
  means by ≤ 0.3 µm (widths ≤ 1 %). Cosmics (19 k, with the inversion step): χ²/ndf, kink pulls and acceptance identical, residual means ≤ 0.1 µm.

## 2026-12-06 … 12-07: logarithmic term of the scattering angle per GBL point

- Seen: with `minMS` = 1e-6 rad nearly every TPC pad row gets its own scatterer (debug output of a Pb-Pb collision arm: 107 819 of 108 690
  TPC points, ~100 per track). The logarithmic term of the Highland formula, evaluated per point with the x/X0 since the previous point
  (~3e-5 for a pad row), gives a factor 0.6 on theta0 instead of ~0.9 for the whole path, and the summed scattering depends on the number of
  points: the formula holds for the whole thickness crossed (PDG Sec. 34.3; Lynch & Dahl, NIM B58 (1991) 6, Sec. 8; Gottschalk et al.,
  NIM B74 (1993) 467, Eq. 29). For the ITS layers (x/X0 0.4–1 %, kinks resolved) the difference is 7–14 %, within the accuracy of the formula.
- Changed: `msLogX2X0` (0 = per point, as before; > 0 = this x/X0 in the logarithmic term of every scatterer; < 0 = no logarithmic term, as
  the O2 Kalman filter) and `msLogWholePath` (the x/X0 between the first and last point of the trajectory, one logarithmic term per track,
  independent of the number of points; if that extra propagation fails, the track keeps `msLogX2X0`; the GBL summary prints the mean and the
  failures). Defaults unchanged by this entry: without them the scattering is as before. (The default θ0 does change with the charge and beta
  entry of 12-07 below: ~+7 % for a 0.5 GeV/c proton, a factor 2.1–2.3 for He3. `msLogWholePath` was replaced by `msLogMinX2X0`, next entry.)
- Effect (TPC distortion map of Pb-Pb run 568041, ITS-TPC-TOF collision tracks + cosmics): K0s MC mass pull 1.33 (per point) → 1.16
  (whole path) / 1.12 (no logarithmic term); the broad TPC map moves by 40–50 µm (up to 1 mm at |z|/x > 1.1); whole path and no
  logarithmic term agree within 8 µm.

## 2026-12-07 (review of the previous entry): a floor on the x/X0 of the log term instead of the whole path

- Seen in the review: with `msLogWholePath` an inner scatterer gets the log term of everything the track crosses later, so the same ITS layer
  scatters ~8 % more (θ0) on a track reaching TRD/TOF (whole path ~0.5 X0) than on an ITS-TPC track (~0.08 X0), and the weighting depends on the
  track mix; cumulative increments from the start of the track would instead depend on the earlier material and on the start point.
- Changed: `msLogWholePath` (and its extra path propagation) removed. `msLogMinX2X0`: the x/X0 in the log term is max(x/X0 of the scatterer,
  msLogMinX2X0) (with `msLogX2X0` = 0). Scatterers thinner than the floor get the same log factor, so their variances add linearly in x/X0:
  N thin pieces of a block of the floor's thickness give the Highland angle of that block, independent of how many there are, of the track type
  and of the start point. 3e-3 keeps every ITS2 layer (>= 3.6e-3) at its own value, but not the ITS3 inner layers (45 µm Si + 5 µm Cu,
  ~8e-4: θ0 +7 %); TPC pad rows (~3e-5) then get the factor of the gas as one block (~0.78 instead of 0.60 per row). Lynch & Dahl fitted the
  formula down to 1e-3. Default 0 (no floor, as before). The floor needs `msLogX2X0` = 0; a warning at init says when it is ignored.

## 2026-12-07 (pre-existing, found in the same review): charge and beta in the scattering angle

- Seen: the scattering angle (as ITS's `MSangle`, used for every GBL scatterer) had neither the particle charge z nor beta in the log term:
  for He3 / alpha θ0 was a factor 2 too small (the O2 Kalman filter's correctForMaterial does include z²).
- Changed (Align's own `getMSAngle` only, the shared ITS `MSangle` is unchanged): Highland in the PDG form, |z| in front and x z²/β² in the log term
  (Lynch & Dahl Eq. 6). Effect on the default θ0: a factor 2.1–2.3 for He3 above 2 GeV/c, < 1 % for pions above 0.35 GeV/c,
  ~+7 % for a 0.5 GeV/c proton. In the log term x is at least 1e-6, also by default (before the factor z²/β²).

## 2026-12-08: MFT added (forward path anchored on the ITS vertex)

- The MFT is aligned with the same task and Mille output, by a forward path (`processMFT`, doc/MFT.md). Its standalone tracks
  have their own model (`TrackParCovFwd`); the measurement frame of the chips is the permutation (z, x, y) of the global one, so
  that the derivative chain of the barrel is reused.
- Why the vertex: the MFT tracks alone leave the telescope weak modes (shear of the disks ∝ z, common shifts) unconstrained.
  They are never PV contributors (time association only), but most are prompt: the vertex refitted with ITS (normally fixed) is
  imposed on those within `MFTMaxDCAPV` (per track or, by default, as an external measurement of composed trajectories), its
  covariance scaled by the number of records using it since the MFT tracks do not determine it.
- The matLUT does not cover the MFT: its material is always from TGeo. At B=0 the momentum is that of a pion of fixed pT at the
  track pseudorapidity (pT is the meaningful scale in the forward direction, not p), `minPMFT` replaces a pT cut.
- First run on 2 TFs of pp run 569820 (B+, `--track-sources ITS,ITS-TPC,MFT --detectors MFT`): GBL chi2/ndf 1.7 (single), 1.8
  (composed), 38% of the MFT tracks pass the DCA selection. With `--track-sources ITS,MFT` no vertex could be refitted: most
  contributors are ITS-TPC. With `MFT` all the ITS-containing sources (`ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,
  ITS-TPC-TRD-TOF,ITS`) are therefore loaded implicitly: 25 of 70 vertices refitted (21 with ITS,ITS-TPC), 374 MFT tracks
  selected (322), chi2/ndf unchanged. At B=0 (same 2 TFs of the B0 sample) chi2/ndf is 2.6-2.9 (single) and 4.4-4.7 (composed), presumably
  from the scattering of the fixed-pT momentum assumption; not yet studied.

## 2026-12-10: `mftdca` debug tree, a large B=0 ITS/MFT vertex-frame offset, and `ALG*` script fixes

- Added a new `mftdca` tree to `debug_alg.root` (`AlignmentSpecFwd.cxx`): one row per (MFT track, candidate vertex) pair
  tested in `assignMFTTracksToVertices`, pass or fail, with the signed (X,Y) DCA components (not only its magnitude,
  as the existing `gbltrack` tree records) — needed to tell a coherent frame shift from an inflated spread, and to see
  the many MFT tracks that never reach GBL fitting (no `gbltrack` entry) because they fail the vertex DCA cut.
- On a larger B=0 (B0) sample this showed a large, coherent offset: `dcaX` mean ≈ -0.032 cm, `dcaY` mean ≈ +0.181 cm
  (`/data1/mftAlg/dcaB0.pdf`), i.e. a genuine MFT-vs-(ITS vertex) frame mismatch at B=0, not just a spread from the
  fixed-pT momentum assumption. Checked by hand-building a `millepede.res` with only the MFT top-volume TX/TY labels set
  to the opposite of the observed means and converting it to `MFT_alignment.root`/a CCDB snapshot with `solPede.sh`
  (`ALGPedeDone=1`, skipping the `pede` call) on top of the `CDBIni` geometry used to produce the Mille data; script kept
  as `/data1/mftAlg/mille_B0/_data1_mftAlg_data_B0/mkAlignObj.sh` for reuse. Not yet re-checked against data.
- Fixed `o2data2mille.sh`'s `mp2data_*.bin` merge, which ran unconditionally whenever per-lane files existed, ignoring
  `ALGMergeMilleData`; it is now gated on `ALGMergeMilleData == "1"` as documented.
- Added `ALGDbgFrac` (default `0.1`) to `setenv_align.sh`/`algwfProc.sh`, driving `AlignParams.debugTracksFraction` in the
  default `ALGConfString` — previously only settable via `ALGExtraConf`, easy to forget when debugging a new sample (as
  above).
- Convention made explicit (also in `CLAUDE.md`): any `Detectors/Align` change or finding is recorded here, in
  `doc/history.md`, not only in a code comment or feature doc.

## 2026-12-10: what the MFT tracks measure wrt the ITS vertex, and the first-iteration DOF config

Context: Mille data of the full B0 and B+ samples (`/data1/mftAlg/mille_B0`, `mille_BPlus`, 10 lanes, `--detectors MFT`)
produced with the wide-open `doc/MFT_RB_all.json` (all 6 DOFs of all 1229 volumes, 7374 parameters) and
`debugTracksFraction=0.1`, on top of the `CDBIni` geometry that already carries the hand-made MFT top-volume TX/TY of the
previous entry. Per lane: 325k MFT tracks selected, 119k passing the vertex DCA cut and entering composed trajectories
(~8.9k vertices), 189k fitted w/o vertex; GBL chi2/ndf 2.2 (single) and 1.6 (composed). The question was which DOFs to
free first so as not to feed the weak modes.

- The hand-made TX/TY correction worked: in the new `mftdca` tree the retained pairs have `dcaX` mean −6 µm, `dcaY` −7 µm
  (was −320 / +1810 µm). The geometry snapshots (02:09) predate the Mille runs (02:19→02:37), so the binaries are
  consistent with that geometry.
- **Geometry facts that drive the DOF choice** (from the aligned geometry of `CDBIni`): the `MFT` top volume's origin is at
  **z = 0**, i.e. at the nominal IP, with identity rotation; the halves are at z = −46 with identity rotation; the
  half-disk frames of half 1 are **rotated by π about z** (as `ITSUHalfBarrel1`), those of half 0 are not, and local z is
  along the beam for every disk; the chips span r ∈ [3.4, 16.1] cm, z ∈ [−45.3, −77.6] cm, hence
  **t = z/r ∈ [−15.5, −4.0]**, never near 0. No MFT track crosses both halves: the two halves are disjoint telescopes
  sharing only the vertex, so each carries its own copy of every gauge mode and a single equation over the whole branch is
  blind to the antisymmetric half.
- **A rotation about the IP is not a null direction.** It is absorbed by the track slopes only for a point-like vertex at
  z = 0; the non-absorbed part is α·z_v. The retained pairs have ⟨z_v⟩ = −0.55 cm with RMS **5.0 cm** (the ±15 cm is the
  `PVZCut` range), so the breaking lever is 5 cm against the ~60 cm of a plain translation — a factor ~12 in displacement
  observability, not infinity, and σ(α) ≈ 0.05 µrad statistically with 1.2M vertex-constrained tracks. More generally
  **σ(z_v)/⟨|z|⟩ ≈ 8 % is the universal weak-mode breaking factor of the MFT**: it breaks every field ∝ z — the shear,
  `zScaling`, and the whole ray space r·F(φ, t), whose ray character presupposes the apex at the vertex.
- **Measured on B0** from `mftdca` profiles vs `vtxZ` (retained pairs, pol1 over |z_v| < 12 cm): dcaY offset
  +0.1 ± 0.9 µm, slope **+12.48 ± 0.18 µm/cm → tilt about X ≈ 1.25 mrad (70σ)**; dcaX offset −6.7 ± 0.8 µm, slope
  −1.85 ± 0.17 µm/cm → tilt about Y ≈ 0.19 mrad; dcaR offset +51.6 ± 0.9 µm, slope +3.34 ± 0.18 µm/cm (cone);
  dcaT offset +39.0 ± 0.8 µm, slope −4.60 ± 0.17 µm/cm (twist). The dcaR offset is **not** a radial displacement: against
  s = 1/|tanl| it rises linearly, +11 µm at |tanλ| = 15.6 to +120 µm at |tanλ| = 4.5, fitting to intercept −44 ± 3 µm
  (r-independent radial) and slope **+796 ± 21 µm = a common longitudinal offset of ≈ 0.8 mm** of the MFT wrt the
  ITS-vertex frame. To be confirmed on B+ — a propagation or `meanPtB0MFT` artefact would not reproduce it.
- Hence `RX`, `RY`, `TZ` of the MFT frame have large, well-measured corrections waiting and must be **free** in the first
  iteration. The only rotation that remains a genuine gauge mode is **`RZ` / `curl`**: no z enters it, so the z_v spread
  does not help; the vertex sees it only through the transverse vertex position r_v ~ tens of µm against a ~10 cm lever,
  i.e. ~10⁻³ of the displacement it produces.
- **First-iteration config**, `/data1/mftAlg/MFT_RB_iter1.json`: MFT free in TX,TY,TZ,RX,RY; the halves in TX,TY with
  `groupModes: ["curl","globalTilt_x","globalTilt_y"]` (one group per half); the half-disks in TX,TY,RZ. 39 free
  parameters, 12 constraints (2 top-level mean TX,TY over the halves, 4 half-level over their disks, 6 group equations).
  `groupModesRelToRoots` (default) removes the halves' free TX,TY from the mode fields, so the group equations pin each
  half's curl and the in-plane shear of its disks while leaving the measured half offsets free; `globalTilt`/`curl` are
  `e × r` about the **global** origin, which for the MFT is the IP, so they are exactly the gauge fields. No
  `globalModes` on top: the two per-half groups tile them exactly (rank defect). The steering files for this config can be
  regenerated from the existing binaries with `--output MilleSteer` alone — fixed DOFs are written with presigma −1.
- **Gap found: a parent rotation realised by its children's translations gets no mean equation.** Freeing `RX`,`RY` at the
  *half* level (the half-dependent part of the dcaY slope, 18.35 vs 6.53 µm/cm, suggests a few × 0.1 mrad of relative
  half tilt) makes the half's `RX` degenerate with its disks' `TY` ∝ (z_d + 46), broken only by the unreproducible
  Δz = α·y part, i.e. at the ~2 % level. Neither available operator writes the breaking equation: the transported
  `pinChildrenMean: ["RX","RY"]` is dropped because `maxChildrenCoupling` counts only couplings *of the same kind*, and
  j(RX, RZ) = 0 between the parallel MFT frames, while `groupModes` with `groupModesRelToRoots` is skipped because
  `globalTilt` restricted to that half then *is* a free rigid motion of the half. The cut's rationale concerns the
  opposite direction (a parent translation reached through children rotations about their own origins, which move no
  sensors); the fix is to make `maxChildrenCoupling` asymmetric — for a parent rotation, count the contributors'
  translations, whose lever arm genuinely displaces the sensors. Until then the half tilts stay fixed.
- **Applicability of the ITS weak-mode constraints to the MFT.** The mode library is geometric (coefficients from each
  volume's `L2G` and its sensors' box corners) and needs no forward-specific code, but: (a) the null space is the ray
  space r·F(φ, t) in all three components, so `radialScaling`, `curl`, `zScaling`, `globalTilt`, both harmonic families
  and the p = 1 polar members are the MFT's weak modes, while — unlike in the ITS — the **p = 0 polar members and
  `globalShift_x/_y` are well measured**, an r-independent displacement being a direct DCA shift; (b) `twist` and
  `bowing` are not null for the MFT (they need F ∝ r, which no track can absorb), and `sagitta` is broken at B = 0, where
  `GblTrajectory` is built without a curvature parameter; (c) with |t| ∈ [4, 15.5] of one sign, the t^k families are
  nearly collinear across the branch and `WeakModesDiag` will report them strongly correlated and mostly undetermined;
  (d) at half-disk granularity most of the list is simply unrealisable (a rigid disk cannot dilate or squash itself), so
  the warnings are expected and 6 group equations suffice; (e) **`rayModes` needs re-tuning for the MFT**: the default
  `tMax` = 4.0 puts every MFT sensor in the single edge cell, and `tMax` ≈ 16 with `nT` ≈ 32 gives Δt = 1.0, matched to
  the ±0.5–1.5 smearing of a track's effective t by σ(z_v); `nPhi` must be even with `phi0` = 0 so that the cell
  boundaries fall on the half boundary at φ = 0, π. For the MFT a (φ, t) cell is naturally multi-radius (one radius per
  disk, ~3–5 cm span), so no `rEdges`/`combineRanges` is needed. It is the tool for the ladder/chip iterations, not for
  this one.
- **What limits these directions is not statistics but the ITS.** The MFT tilt and cone are measured through the z_v
  dependence of a vertex refitted with the ITS, so the MFT inherits the ITS's own tilt and cone weak modes one-to-one (an
  ITS rotation about X by β makes the reported vertex y vary as β·z_v, indistinguishable from an MFT tilt). Statistics is
  nowhere near the limit (0.05 µrad vs the 1250 µrad measured). Hence the preference for carrying these directions at the
  top/half level, where they are a handful of numbers that can be re-attributed later, over letting them distribute over
  the disks.
- **First pede run of this config failed with `Rank defect = 1664 for global matrix`** (`/data1/mftAlg/solA0V0`), and the
  cause is not the constraint design — pede reports `Rank of product matrix of constraints is 12 for 12 constraint
  equations`, i.e. the 12 equations are independent — but the parameter file: **a volume matched by no rule of
  `dofConfigJson` gets no `RigidBodyDOFSet` at all and is therefore not written to `mp2param.txt`**, not even as fixed.
  With the first config the file had 79 lines (the 13 matched volumes, 39 free + 39 fixed) while `mp2data.bin`, recorded
  with the wide-open `MFT_RB_all.json`, carries derivative columns for all 1229 volumes: pede created a free parameter
  for every ladder and chip label it found (`nTotalGl = 7146`, `nVarGlob = 7107`), most of them without usable
  information. `scripts/label_mille_results.py` marks them `! N/A` in `millepede_labeled.res`, since they have no entry in
  the parameter file — the quickest way to spot the problem. The result was correspondingly meaningless (MFT top-level
  TY = −5.4 mm, TZ = −6.5 mm).
  Fix: a first rule `{ "match": "MFT_0/.*", "rigidBody": "fixed" }` in `/data1/mftAlg/MFT_RB_iter1.json`, which gives every
  volume of the branch a DOF set with all 6 DOFs fixed (presigma −1), the three rules below overriding the 13 volumes they
  match; a top-level `"defaults": { "rigidBody": "fixed" }` would do the same for every branch. **Generally: whenever the
  steering files are regenerated against a config narrower than the one `mp2data.bin` was recorded with, every level the
  binary carries must be matched by a rule, if only to fix it.**

## 2026-12-10: MFT residual histograms (`scripts/MFTResid.C`) and the helpers shared with `TRDTOFResid.C`

With the geometry corrected by the first pede solution (`/data1/mftAlg/solA0V0`) the debug trees were regenerated
(`/data1/mftAlg/solA0V0/milleDebug/mille_B0`, `mille_BPlus`) and needed the forward counterpart of `TRDTOFResid.C`.

- **`scripts/MFTResid.C`** fills the MFT points of the `gbltrack` tree into an `o2::HistoManager` and draws several of them
  superimposed, in the same two-function style (`MFTResid` / `drawMFTResid`) and with the same `CheckResidConfig` `ext_*`
  keys as the barrel macro. The residuals of an MFT point are in the global (X, Y); they are rotated into the components
  the alignment modes act along — radial `dr` and azimuthal `r·dphi` (`resFrame = 1` keeps the global dX, dY).
- The binning follows what each component measures. Per **ladder**, both components go vs **1/|tg λ|** of the track: for a
  track from the vertex that is r/|z − z_v| at the cluster, the lever arm that separates a radial displacement of a
  half-disk from a longitudinal one. Per **half-disk**, both go vs the **azimuth of the cluster** over all its ladders,
  where a transverse shift (TX, TY) shows as a cos/sin modulation and a rotation RZ as a constant r·dphi. The per-ladder
  summaries (mean and sigma vs ladder, one pad per half-disk) and the distributions of the per-chip and per-ladder mean
  residuals complete the set.
- **The per-ladder 1/|tg λ| limits cannot be taken from the geometry.** Derived from the ladder's radial extent and an
  assumed ±10 cm vertex-z span they left 30–50 % of the points in the underflow of the outer-disk ladders (a ladder of the
  outermost disk spans r ≈ 4 to 10 cm, and the σ(z_v) = 5 cm Gaussian has tails well past 10 cm), and widening the
  assumption emptied the upper bins instead. The macro therefore pre-scans the tree once and takes, per ladder, the mean
  ± `nSigT` RMS of 1/|tg λ| (the geometric estimate stays only as the fallback for a ladder with too few points). All five
  bins are then populated for every ladder.
- The two halves cover disjoint azimuthal half-planes (verified on the data: half 0 fills φ ∈ (−180°, 0), half 1 the
  other), so the azimuth axis of a half-disk is restricted to its own span, taken from the chip positions.
- Only the per-ladder summary pages have abutting pads: the columns of the azimuthal and of the per-ladder pages do not
  share an X axis (each ladder has its own 1/|tg λ| range), so their axis labels ran into each other and they are drawn as
  a plain grid of framed pads instead.
- The fitting and drawing helpers that are not detector-specific moved to **`scripts/ResidHistoUtils.h`**, included by both
  macros: the chain and `HistoManager` loading, `FitSlicesY` with the profile fallback, the whole-distribution fit, the
  median/MAD ranges, and the generic 4-row page of abutting pads that `drawSummaryPage` now wraps. `TRDTOFResid.C` keeps
  its behaviour; the only visible change is that the manager-loading warnings and the automatic colors/markers come from
  `loadManagers`.
- Compiling either macro picked up, in an environment where the obsolete standalone `O2Align` project is still loaded, its
  installed `O2Align/AlignmentDbg.h`, which declared `namespace o2::alignrs` and made `o2::align::DbgTrack` unknown. That
  project (superseded by this module) was renamed to `o2::align` throughout and reinstalled, so its headers no longer
  shadow these ones with a different namespace.
- **Added on the same day: the dcaX, dcaY at the PV and their profiles vs Z_PV (±10 cm), from the `mftdca` tree**, IDs
  `400000`/`400100` `+ icomp*10`, one page of four pads.
- **No selection on the composed trajectories is needed for these, and none on `pass`/`retained` is wanted.** `mftdca` is
  written in `assignMFTTracksToVertices`, which runs *before* `buildMFTVertexTrajectories`: the dca of every row comes from
  `kfInnerPar`, the KF refit over the MFT clusters alone, while the vertex enters the reference state only later, in
  `updateWithVertex`, for the tracks put in a composed trajectory or given a vertex point. **Every row is therefore already
  free of any vertex bias**, whatever `useMultiTrackPVConstraintMFT` / `maxTracksPerMultiTrackPVMFT` do with the track
  afterwards — and membership in a composed trajectory is not even recorded in the tree (it depends on the per-vertex order
  of the tracks, decided after it is written).
- The first version instead kept the tracks compatible with **no** candidate vertex (those having no `retained` row, since
  `retained` is `ivref == vtxRef` and `vtxRef` stays −1 for them). That is a selection on the dca itself: the cut is
  `dca = hypot(dcaX, dcaY) > MFTMaxDCAPV`, so each component came out with a hole at zero and two symmetric peaks — a
  biased picture, of 27.8 % (B0) / 23.3 % (B+) of the tracks. The default is now **all** the (track, candidate vertex)
  pairs (`dcaSel = 0`); `dcaSel = 1` reproduces the no-vertex selection and `dcaSel = 2` keeps the retained pairs, the
  opposite bias (`|dca| < MFTMaxDCAPV`).
- With all the pairs the distributions are single-peaked and symmetric (drawn with a log Y: a ~100 µm core on tails out to
  the cm, the wrong-vertex combinatorics) and show **no** significant residual ITS-to-MFT frame offset after the first
  solution: means +15/+17 µm in X/Y (B0) and +21/+5 µm (B+) from the profile over |z_v| < 10 cm, with slopes vs Z_PV
  −0.7 ± 1.8 / −2.4 ± 1.9 µm/cm (B0) and +2.3 ± 2.0 / +4.1 ± 2.0 µm/cm (B+). (The same fit on the earlier, biased selection
  gave offsets of +79/+40 µm and slopes of −10 ± 6 µm/cm, i.e. the bias was not harmless.)

## 2026-12-10: MFT alignment iteration 1 assessed, configuration for iteration 2

The residuals of the geometry corrected by the first MFT solution (`/data1/mftAlg/solA0V0`, DOF config
`/data1/mftAlg/MFT_RB_iter1.json`) were compared with those of the initial CCDB geometry
(`/data1/mftAlg/CDBIni`) with `scripts/MFTResid.C`, B0 and B+ separately (unbiased residuals). The numbers below are
per half-disk fits of the histograms of the managers: ⟨dr⟩ and ⟨rΔφ⟩ vs φ to `p0 + p1 cos φ + p2 sin φ` (radial
breathing, ΔX, ΔY, and the RZ constant), and the slope of ⟨dr⟩ vs 1/|tg λ| of every ladder (that slope is the ladder's
Δz).

- **The in-plane modes are closed.** Mean of |value| over the 10 half-disks (B0, before → after): ΔX 2.0 → **0.2** µm,
  ΔY 3.9 → 2.4 µm, rΔφ₀ 1.2 → 1.1 µm, and the per-disk pattern of the initial geometry (h0d2 ΔX/ΔY = +2.7/+6.3 µm, …)
  is gone. The scatter of the mean residual over the chips went 4.4 → 3.7 µm (dr) and 3.2 → 2.5 µm (rΔφ), over the
  ladders 3.7 → 2.8 and 2.8 → 2.1 µm. σ(dr) is unchanged at 14–22 µm per ladder: it is the resolution, not the
  misalignment. B+ reproduces B0 everywhere, so the solution is not a field-dependent artefact.
- **The out-of-plane half-disk modes are untouched**, as iteration 1 intended (level 2 freed only TX, TY, RZ):
  ⟨|ΔZ|⟩ 8.7 → 7.9 µm, and two half-disks dominate it unchanged — h1d1 ΔY/ΔZ −6.9/−13.8 → −7.8/−16.1 µm, h1d2
  +7.0/+21.6 → +7.8/+23.2 µm (B+: the same within a µm). pede moved those two disks by less than 2.3 µm in TX/TY, i.e.
  it had nothing in-plane to fix: the effect is a z displacement/tilt. Fitting the per-ladder Δz field of a half-disk to
  `TZ + RX·y − RY·x` gives h1d1 ≈ −170 µm / +2.7 mrad and h1d2 ≈ +120 µm / −1.6 mrad (B+ −145/+2.4 and +106/−1.4) —
  **to be read as one Δz field of ±100–170 µm across those disks**, since within a half TZ and RX are strongly
  anti-correlated: a half spans 180° in φ, so y keeps one sign.
- The ladder and chip levels are already at 2.1–3.7 µm, i.e. an order below the open z effect: freeing them is a later
  step, not the next one.
- Two things not to align away. The peripheral 3-chip ladders at r = 13–16 cm of disks 3–4 (ladders 15/16, and 0/32/33
  of disk 4) have σ(dr) 42–95 µm and, at B+, σ(rΔφ) 190–280 µm with 1100–2000 entries each: the track prediction at the
  edge of the acceptance, worse at B+ where q/pt is fitted. Their fitted means (up to +175 µm for h1d3 lad 15) come from
  a gaussian fit to a markedly non-gaussian distribution and are not displacements. Independently, pede rejected
  **10.65 %** of the records on the local-fit χ² (3.3 % to 17.1 % depending on the file) with Σχ²/ndf = 0.91: a tail
  problem (outlier clusters, pileup), `extraClsErr{X,Y}MFT` being already 10 µm. At the 2 µm level of a ladder/chip step
  that is the dominant error source and should be understood first.
- **Iteration 2** (`/data1/mftAlg/MFT_RB_iter2.json`) therefore keeps the structure of iteration 1 and frees the
  out-of-plane DOFs: TZ, RX, RY of the half-disks, and the same three at the half level so that the hierarchical mean
  constraint of that level pins the common part of its 5 half-disks while the global z scale and tilt stay at level 0,
  where the vertex measures them (iteration 1: TZ −683 ± 1.5 µm, RX 1427 ± 2.8 µrad). `globalTilt_x/y` are dropped from
  the halves' `groupModes`: with the half's own RX, RY free the transported mean constraint already removes the
  "disk TY graded in z vs half tilt" degeneracy — that is what its jacobian cross-terms are for — and keeping both
  writes a second equation for the same direction. `curl` stays, RZ at level 0 being the only true null direction left.
  To verify: pede's `Rank of product matrix of constraints is N for N constraint equations` must stay equal (12 for 12
  in iteration 1), the new TZ/RX/RY errors should land at the µm / tens-of-µrad level with a large per-half TZ–RX
  correlation, and the h1d1/h1d2 Δz must collapse in the next `MFTResid` pass. Fallback if the rank drops or the fit
  runs away along TZ–RX: keep the halves fixed in TZ/RX/RY and pin the disks with
  `"pinChildrenMeanNoCross": ["TZ","RX","RY"]` on the half rule, leaving the common z motion at level 0 only.

## 2026-12-11: MFTResid.C fills both residual frames in parallel

Until now `MFTResid.C` kept one frame per manager, the radial/azimuthal pair by default. For the MFT that choice is not
the one the measurement suggests: the chip axes are collinear with the lab ones up to the mounting of the half-disk, the
ALPIDE pitches are comparable in the two directions, so dX and dY are the two nearly uncorrelated and equally resolved
coordinates, while dr and rΔφ are azimuth-dependent mixtures of them — a chip's σ(dr) then depends on where the chip
sits. What justifies the rotated pair is the *track*, not the measurement: an MFT track comes out of the beamline, so its
transverse direction of propagation is radial, which makes the response to the modes we hunt nearly diagonal — a ladder
Δz gives dr = Δz/|tg λ| with no azimuthal part, a half-disk RZ a constant rΔφ with no radial one, and the half-disk
TX/TY the cos φ/sin φ modulation of dr whose orthogonal modulation in rΔφ cross-checks it. In the global frame the same
information is there but Δz and RZ both become φ modulations of both components.

Both are therefore useful for different questions, and neither is a function of the other that can be recovered after
the fact (the rotation acts on the residual before it is histogrammed). The component index was widened to 4
(0: dr, 1: rdphi, 2: dX, 3: dY), which the existing ID scheme accommodates unchanged (stride 100 per
ladder/half-disk/level, `icomp*10` with `+1`/`+2` for mean/sigma). `resFrame` now selects which are booked and filled in
the one pass over the tree — 0 the rotated pair (what the managers written so far hold, with the same IDs and names),
1 the global pair, 2 the default and all four — and `drawMFTResid` emits one set of pages per frame some manager has,
so a new manager and an old `resFrame = 0` one still overlay on the frame they share.

Cost of the default: twice the histograms (3516 instead of ~1800 for a full manager) and twice the pdf pages
(110 instead of 56 for two managers with the ladder pages); the tree is read once either way.

## 2026-12-11: iteration 2 of the MFT rigid-body fit ran 0.5 mm along the half-antisymmetric transverse mode; the residual pattern vs 1/|tg λ| is a per-ladder Δz field

`MFT_RB_iter2.json` (`/data1/mftAlg/solA2V0`) added TZ, RX, RY to the halves and to the half-disks and dropped
`globalTilt_x`/`globalTilt_y` from the level-1 `groupModes`, on the argument recorded above that the transported mean
constraint of a half with its own RX, RY free already removes the "disk TY graded in z vs half tilt" degeneracy. It does
not. The fallback foreseen in that entry is the one that applies.

What the fit bought: χ² 5.6888e7 → 5.6305e7 (1.0 % over 62.4 M ndf, rejects 10.65 → 10.59 %), the rms of the per-chip
mean dr from 3.42 to 3.17 µm and of the per-ladder mean dr from 2.70 to 2.15 µm (the initial geometry gives 4.22 and
3.60). What it paid: the sensor displacement field relative to iteration 1 is a purely half-antisymmetric transverse
motion of 0.37 mm (disk 0) to 0.62 mm (disk 4) in X and 0.28 to 0.54 mm in Y, half 0 towards −X, −Y and half 1 towards
+X, +Y, i.e. a transverse splitting of the two halves plus the shear that grades it in z, with the mean over the
sensors preserved (−7 µm in X, +27 µm in Y) by the level-0 constraint. `diagnoseWeakModes` sees it: the rms of the
displacement field left unexplained by the mode basis goes from 7.8 µm in iteration 1 to 218 µm, with
`tangentialHarmonic2_sin2phi` 26 → 576 µm, `elliptical_sin2phi` 335 µm and the `longitudinalPolar_*` amplitudes at
0.6–0.9 mm with 0.3–0.5 mm errors — a continuous φ basis can only render a discontinuity at φ = 0, π as a sin 2φ
harmonic plus a large remainder. The halves are disjoint telescopes tied only by the common vertex, and a tilt of a half
about the IP is absorbed by the track slopes except for the σ(z_vtx) term, so "antisymmetric half TX, TY" and
"antisymmetric half RY, RX" are nearly the same direction: with both free and no mode equation pinning the tilt, 1 % of
χ² is enough to drag the halves half a millimetre apart. Level 2 is not the culprit — the half-disk TZ/RX/RY stayed at
the tens of µm the Δz field called for.

Why the patterns vs 1/|tg λ| did not move, in either iteration: they are not a half-disk effect at all. Fitting
dr = a + b/|tg λ| + c (r − r̄) per ladder over the whole sample — the third term is needed because within a ladder the
chips sit at different radii and 1/|tg λ| = r/|z − z_v|, so a slope in r leaks into the slope in 1/|tg λ|, which is why
the plain per-ladder line fits of the `MFTResid` pages have χ²/ndf of 20–55 and an apparent Δz that grows with the
number of chips in the ladder — gives a per-ladder Δz field of rms 89.6 µm (initial geometry), 87.7 µm (iteration 1) and
85.9 µm (iteration 2) for a statistical error of 14 µm per ladder, and a per-chip field of 159 / 158 / 157 µm for an
error of 28 µm. B0 and B+ agree on it ladder by ladder (correlation 0.94, difference rms 31 µm against the 23 µm
expected from the errors; per chip 0.95 and 51 against 44), so it is real geometry and not a field-dependent bias. It is
not a measurement-plane depth effect either: the face-antisymmetric part of the per-half-disk mean is ≤ 20 µm with no
consistent sign, and removing a rigid plane (TZ, RX, RY) per half-disk face takes the per-ladder scatter only from 92 to
81 µm. The excess of the per-chip over the per-ladder field (√(157² − 86²) ≈ 130 µm) is the gradient along the ladder,
i.e. an error of its mounting tilt; the geometry already stages the chips of one ladder in z by up to 1.9 mm (median
0.31 mm), so a few mrad of tilt error is what this amounts to. Everything below the half-disks has been fixed in both
iterations, so none of this could be absorbed.

Consequence for iteration 3: restore the level-1 rule of iteration 1 (half TX, TY free, `groupModes`
`["curl", "globalTilt_x", "globalTilt_y"]`), keep the level-2 rule of iteration 2, and free the ladders in TZ, RX, RY —
280 volumes, 840 parameters, with the hierarchical mean constraint of the half-disk taking the gauge. Their in-plane
DOFs can stay fixed: the per-ladder in-plane scatter is ~2 µm. No re-recording of the mille binaries is needed, they
were taken with the wide-open config and carry the ladder labels. This is `MFT_RB_iter3.json`, to be solved into
`solA3V0`; its rules match 1 + 2 + 10 + 280 volumes, the ladder pattern stopping at the ladders
(`std::regex_match`, so `MFT_L_[0-9_]+` cannot reach into the chips).

## 2026-12-11: iteration 3 (ladder TZ, RX, RY) diverged, and the residual trees and the mille records disagree about the ladder Δz

`MFT_RB_iter3.json` (`/data1/mftAlg/solA3V0`) restored the level-1 rule of iteration 1, kept the level-2 rule of
iteration 2 and freed the 280 ladders in TZ, RX, RY. Do not use that geometry. pede's own χ² improved (5.6305e7 →
5.5069e7, 2.2 %, constraint rank 42/42, rejects 10.40 %) but everything else got worse: refitting the data with the
result, the rms of the per-chip mean dr went from 3.17 to 3.51 µm and of the per-chip mean rΔφ from 2.32 to 3.45 µm
(the per-ladder mean dr did improve, 2.15 → 1.20 µm, while its rΔφ went 1.94 → 3.81 µm), and `diagnoseWeakModes` has
the displacement field unexplained by the mode basis at 1011 µm, against 218 µm for iteration 2 and 7.8 µm for
iteration 1, with the `longitudinalPolar_*` amplitudes at 10–12 mm. The fitted parameters are not small corrections:
ladder RX has an rms of 10.9 mrad and reaches 146 mrad (8.4°), ladder TZ an rms of 353 µm reaching 2.1 mm, and the
levels above followed — level-0 TY 1.65 mm (0.95 µm in iteration 1), half-disk TZ up to 1.9 mm, half-disk RX up to
4.3 mrad. Against pede's quoted errors (5 µm for ladder TZ, 137/35 µrad for RX/RY) these are 80 σ.

The ladder level is, however, wired up correctly, which `o2-barrel-mille-replay` over the same binaries shows: the
single-parameter errors 1/√Hp carry the right 1/|tg λ| suppression for the direction normal to the measurement plane at
every level — ladder TZ 0.70 µm against 0.10–0.11 µm for its in-plane TX, TY, and chip TY (the chip frame being the
permuted one of `SensorMFT`, its normal is local Y) 1.31 µm against 0.20/0.21 µm for the in-plane TX, TZ — and the
ladder TZ error is the chip TY error divided by √(chips per ladder). The ladder frame is the TGeo one (a ladder is not
a leaf), with local Z the normal and the chip line along local X for all 280 of them, so TZ, RX, RY were the right
triple to free; note that `doc/MFT_RB_example.json` frees ladder `TX, TZ, RY` and calls them "the in-plane shifts
(local x, z) and the rotation about the normal (local y)", which is the chip convention and is wrong for a ladder.

What does not hold together is this: the data's own single-parameter estimate of each ladder's longitudinal offset,
b/Hp from the recorded derivatives at the reference geometry, has an rms of 20 µm and a correlation of −0.12 with the
86 µm rms Δz field that the residuals of that same geometry show, and the iteration-3 fitted ladder TZ correlates with
nothing measurable at all (−0.08 with that Δz, 0.00 with the per-ladder mean dr, −0.11 with the mean rΔφ). The residual
side of the comparison is robust: the field is reproducible between B0 and B+ (correlation 0.94, difference rms 31 µm
for the 23 µm expected from the errors), unchanged by weighting each point by 1/σ of its unbiased residual as pede does
(89.6 → 85.7 µm), stable to within 30 % against the |dr| window (77 µm at 50 µm, 111 µm at 2 mm) and growing rather
than shrinking with a pT cut on the B+ sample (95 → 161 µm from 0 to 2 GeV), so it is not an artefact of the unweighted
mean or of the multiple-scattering tails. Both statements cannot be true at once.

The suspicion this points at is the per-point *value* of the global derivative along the normal, as opposed to its
scale: a derivative built with the track's reference tg λ, or a mean one, instead of the local one at the point, would
leave Hp (hence the quoted error) right while making b — and therefore the solution — meaningless, which is exactly the
observed combination of a precise error with an estimate that correlates with nothing, and of a χ² that improves in
pede's metric while the refit residuals worsen. It would also explain the global MFT TZ wandering over −683, −442 and
−766 µm across the three iterations for a quoted error of 2–18 µm, a single well-measured number that unrelated levels
should not move by 300 µm. Note that the `misAlgJson` closure test cannot settle this: the injection uses the same
`buildPointGlobals` derivatives as the fit, so a wrong jacobian cancels. The test that does is a geometry-level one —
displace one ladder by a known amount in TGeo, record a small debug sample with it, and compare the observed change of
the residual slope vs 1/|tg λ| with the derivative the code reports for that DOF.

### Where the inconsistency actually is (same day, sharpening the entry above)

The comparison quoted above — an 86 µm rms per-ladder Δz from the residual slopes against a 20 µm rms `b/Hp`
from the records — is not a like-for-like one, and on its own proves nothing. The residual number comes from
`dr = a + b/|tg λ| + c (r − r̄)` *with* an intercept, while Millepede's `b/Hp` is the no-intercept estimate
`Σ g r/σ² / Σ g²/σ²` with `g` the derivative along the normal. Since `1/|tg λ|` never comes near zero
(0.05–0.25 over the MFT), the no-intercept model cannot separate a constant from a slope and is dominated by
the mean residual, which dilutes it. Both estimators are legitimate; they answer different questions.

Computing Millepede's own estimator on the debug tree instead — same records, same geometry, same parameter,
`g = 1/tg λ` and `r = dr` per point, with and without the 1/σ² weights — gives an rms of 24.8 µm (weighted
25.2), against the 19.9 µm of `b/Hp` from the binaries of the same run. The magnitudes agree: both see the same
amount of longitudinal signal. Their correlation is **+0.08**. That is the inconsistency, now stated
like-for-like: the two products of one workflow agree on how much ladder-Δz the data contain and disagree
completely on which ladder needs which shift.

It is specific to the direction normal to the measurement plane. Correlating each ladder DOF's `b/Hp` with the
per-ladder mean residual projected on the ladder's own axes (local X along the chip line, Y across it, Z the
normal ≈ global z) gives a dominant diagonal for the in-plane pair — TX vs the residual along local X −0.578,
TY vs the residual along local Y −0.528, the sign being that of a correction opposing the residual — and
nothing for the normal one: TZ vs the radial residual −0.073, its largest entry being +0.292 with the
across-ladder direction. The same holds at the chip level, where `SensorMFT` defines the permuted frame and the
normal is local Y: TX vs along-X −0.429, TZ vs along-Z −0.538, TY vs radial **+0.048**. So the fault is at the
leaf, in the normal direction, and the ladder transport merely inherits it; the in-plane DOFs of both levels are
sound. The magnitude is right at both levels — the single-parameter errors carry the correct 1/|tg λ|
suppression (ladder TZ 0.70 µm against 0.10–0.11 for its in-plane DOFs, chip TY 1.31 against 0.20/0.21) — which
is why `Hp`, and hence every error pede quotes, looks healthy while `b`, and hence every solution, does not.

Reading the code did not localise it further: `RigidBodyDOFSet::fillDerivatives` puts the track slopes in the
normal column (`out(0,TX) = dydx`, `out(1,TX) = dzdx`), `FwdTrackFit.h` fills those with
`cos φ/tg λ, sin φ/tg λ` for the MFT, which is exactly the radial `Δ/tg λ` the geometry requires, and the
translation block of `computeJacobianL2T` does not involve the pivot `(frame.x, 0, 0)`, so the fact that for a
forward sensor that pivot sits on the beam axis rather than at the cluster cannot affect the translations.
Hence the test, which is set up in `/data1/mftAlg/ladderTest` (see its README): inject a known ladder TZ through
TGeo, record the binaries and the debug tree in one pass, and ask both for the same number.

### Retraction: there is no derivative problem, the comparison was wrong (same day)

The two sections above claim that the residual trees and the mille records disagree about which ladder needs
which longitudinal shift, and suspect the global derivative along the normal to the measurement plane. **Both
claims are withdrawn.** The comparison behind them crossed two frames and two numberings:

* The ladder index of a symbolic name (`MFT_L_h_d_l_l`, and so of every Millepede label) is the **geometry
  ladder ID**, `GeometryTGeo::getLadderID(disk, ladder)`, while `getSensorID` returns a **sequential** index
  within the half-disk. They differ for 900 of the 936 chips (h0d0, for instance, maps sequential 1, 2, 5, 6
  to IDs 10, 11, 23, 1). `MFTResid.C` converts correctly (`lid = getLadderID`, [scripts/MFTResid.C:164]), and
  so does everything built from its managers; the ad-hoc macros used for the cross-check did not.
* A ladder TZ is in the ladder's local frame, and the two faces of a half-disk are mounted back to back, so
  the local z axis is antiparallel to the beam for one of them — 140 ladders of each sign. A longitudinal
  offset extracted from the residuals in the global frame therefore has the opposite sign to pede's TZ for
  half of the ladders.

Correcting both: the residual-derived estimate and `b/Hp` from the binaries correlate at **+0.576** over 270
ladders (24.8 against 19.8 µm rms), and split by face the uncorrected correlation is +0.524 on one and −0.670
on the other, equal in magnitude and opposite in sign, which is the signature of nothing but that flip. The
+0.08 of the earlier section was a sign flip applied to half the sample on top of a scrambled pairing. The
in-plane entries of the DOF/direction table survived both faults only because the in-plane mean residual is
dominated by a smooth half-disk-level pattern, which a within-half-disk scramble largely preserves, whereas the
Δz field is ladder-specific and does not survive it.

The single-ladder displacement test of `/data1/mftAlg/ladderTest` confirms the writing side end to end: with
±150 µm of TZ injected into 20 ladders through the alignment object, every chip of exactly those 20 ladders
moves by exactly 150.0 µm along its ladder's local z and all 868 other chips by 0.00 µm. `result.json` and the
`MFT_alignment.root` entries carry the injected values, and the geometry reproduces them. So `millepede.res` →
`result.json` → alignment object → aligned geometry is sound at the ladder level.

What stands from the earlier entries: the iteration-2 and iteration-3 verdicts, which rest on the fitted
parameters, the displacement fields, `diagnoseWeakModes` and the refitted residual managers, none of which
involve the broken pairing. Iteration 3 therefore still diverged, and for the reason first suspected: the
ladder rotations, RX reaching 146 mrad. The per-ladder Δz field is real and pede does see it. The next step is
the one that was on the table before this detour — free the ladders in TZ only, no rotations.

## 2026-12-11: iteration 4 (halves + half-disks, no ladders) reproduces iteration 2's residuals exactly and shows the half splitting is a free direction, not a fit

`MFT_RB_iter4.json` is iteration 3 minus the ladder rule: level 0 free in TX,TY,TZ,RX,RY; the two halves free in
TX,TY with the `curl` / `globalTilt_x` / `globalTilt_y` mode equations of iteration 1 restored; the ten half-disks
free in all six; everything below fixed. Rank 12/12, chi2 5.6369e7, 10.60 % rejects (iter1 5.6888e7 / 10.65 %,
iter2 5.6305e7 / 10.59 %, iter3 5.5069e7 / 10.40 %).

The refit residuals are *numerically the same* as iteration 2's, to the last 0.01 um:

| rms of the per-volume mean (um) | CDBIni | iter1 | iter2 | iter3 | iter4 |
|---|---|---|---|---|---|
| chips, dr        | 4.22 | 3.42 | 3.17 | 3.51 | 3.18 |
| chips, r dphi    | 3.20 | 2.38 | 2.32 | 3.45 | 2.30 |
| ladders, dr      | 3.60 | 2.70 | 2.15 | 1.20 | 2.16 |
| ladders, r dphi  | 2.95 | 2.11 | 1.94 | 3.81 | 1.93 |

and the two geometries differ by a motion that is *almost purely the half-antisymmetric TX mode* that iteration 2 had
run away along: iter2 -> iter4 moves half 0 by +376 um (disk 0) to +637 um (disk 4) in X and half 1 by the mirror
amount, with |dY| <= 5 um and |dZ| <= 29 um, and only 32.8 um rms of chip displacement survives the removal of the
per-half-disk means. Iterations 2 and 4 are therefore the same solution from the half-disks down; the 0.5 mm transverse
half splitting of iteration 2 bought *nothing* in residuals, which is the definition of a weak mode and confirms the
iteration-2 diagnosis. The `globalTilt_x/y` equations do suppress it: 0.62 mm -> 0 in X.

What they do not suppress is the TY half of the same mode. Iteration 4's level-1 TY comes out antisymmetric at
+-339.0 um (pede error 1.16 um), against +-11.7 um in iteration 1, whose level-1 rule was identical; the half-disks
carry TY mean -66 rms 101 um, TZ mean -235 rms 132 um and RX mean -575 rms 344 urad to go with it, and the chip field
relative to iteration 1 is a half-antisymmetric Y shift growing 281 -> 479 um (half 0) and 319 -> 537 um (half 1) with
disk number. `diagnoseWeakModes` reads rmsDisplacement 1109.5, afterRigid 687.1, afterModes **171.7** um, against
7.8 / 218.2 / 1010.9 for iterations 1 / 2 / 3, with `longitudinalPolar_r0t1` -1371 +- 425 um and `r0t2` -1218 +- 354 um
on top.

The lesson: it is not freeing the half TX/TY that opens the transverse half mode (iteration 1 did that safely) but
freeing the half-disk *out-of-plane* DOFs (TZ, RX, RY) underneath them. Within one half, y keeps one sign, so a
half-disk RX tilt and a half TY shift move the sensors the same way to first order; the pair is degenerate, and the
quoted 1.16 um error on a 339 um shift is the usual optimistic error of pede on a direction fixed only by the
constraint equations. The half gap itself is only measured by the few tracks crossing y ~ 0.

Consequence for the next iteration: free the ladders in TZ only, with no ladder rotations (iteration 3's failure was
the rotations, not TZ), and either fix the half TY or give it a `measurement` prior, so the half-disk RX cannot push
the halves apart. The writing side of the ladder TZ derivatives is verified -- see the retraction entry above and
the single-ladder injection test in `/data1/mftAlg/ladderTest`.

### Iteration 5, written the same day

`MFT_RB_iter5.json`: level 0 and the halves exactly as in iteration 4, plus a `measurement` prior `TY = 0 +- 50 um`
on each half; the half-disks reduced to TX,TY,TZ,RZ; the 280 ladders free in **TZ only**. Two arguments beyond the
ones above fixed the half-disk rule. First, half-disk RX,RY are one half of the degeneracy with the half TY. Second,
with the ladders free in TZ alone no mean equation would be written for half-disk RX,RY at all: `addChildrenMeanTerms`
admits a child's free DOF to a parent *rotation* equation only if some free DOF *of the same kind* passes the
`MinChildrenCoupling` cut, and a ladder TZ is a translation -- while the linear gradient of the ladder TZ field across a
disk realises precisely those two rotations. Freeing both levels would have left an unconstrained pair, which is very
likely a part of what iteration 3 (ladders free in TZ,RX,RY, where the rotations *did* make the equations appear) was
fighting. Expect 19 constraint equations: 2 at level 0 (TX,TY over the halves), 4 at level 1 (TX,TY over the
half-disks, per half), the 3 mode equations, and 10 half-disk TZ equations over their ladders; 329 free parameters;
the 2 `Measurement` records are not constraints and do not enter the rank.

## 2026-12-11: iteration 5 (ladder TZ only) -- the ladder Delta-z field is 4x smaller than the residuals suggested, and the unconstrained longitudinal modes take over

`MFT_RB_iter5.json`, run into `/data1/mftAlg/solA5V0`. Rank **22/22** (not the 19 predicted in the note above: `groupModes`
equations are written once per *matched volume*, so `curl` / `globalTilt_x` / `globalTilt_y` give 3 equations per half,
6 in all -- the count above was wrong, the configuration was not). chi2 **5.6193e7**, the lowest of any non-divergent
iteration (iter1 5.6888e7, iter2 5.6305e7, iter4 5.6369e7), 10.58 % rejects.

Three results.

**The half-gap prior worked and the degeneracy diagnosis holds.** Level-1 TY came out at +-80.7 um against iteration 4's
+-339.0 um for the same level-1 rule, the only changes being the 50 um prior and the fixing of the half-disk RX,RY. Most
of the 339 um was indeed the half-TY / half-disk-RX degeneracy. The remainder sits at 1.6 sigma of the prior, so it is
not purely prior-driven either; the half gap deserves a survey number rather than a guess.

**The per-ladder Delta-z field is real but much smaller than the residual estimator said.** Ladder TZ: mean +18.7 um,
rms **22.3 um**, max 85.7 um, pede error 0.73 um -- against the 86-90 um rms that the slope of dr vs 1/|tan lambda|
gives per ladder. Four times smaller. Together with the +0.576 tree-vs-records correlation of the retraction entry this
says the two agree in *sign and pattern* but not in scale: the residual-slope estimator is inflated, most plausibly by
the per-track correlations that a per-ladder fit of dr vs 1/|tan lambda| ignores (each track contributes several points
of one ladder with a common d0 and tgLambda error) and by the in-ladder chip stagger of up to 1.9 mm. The fitted 22 um
is the honest number and is the right order for a ladder mounting tolerance.

**The longitudinal modes that nothing constrains took the freedom instead.** Level-0 TZ ran to **+1354 um** (quoted
error 12.5 um; it was -683, -442, -766, -210 um in iterations 1-4) and the half-disk TZ came out as a clean ramp,
identical in the two halves:

| half | disk 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | -586 | -481 | -358 | +119 | +389 |
| 1 | -632 | -527 | -367 | +100 | +347 |

i.e. ~975 um of stretch over the ~31 cm the disks span, a relative 3e-3 that no silicon/carbon-fibre structure does.
`diagnoseWeakModes` names it: `zScaling` **-2364.9 +- 62.4 um**, with rmsAfterRigid 1744.8 um -- though rmsAfterModes is
**39.7 um**, far better than iterations 2 and 4 (218.2, 171.7) and the modes now identified are the ones the mode basis
covers. The cause is written in `doc/DOFConfig_rules.md` already: zScaling and the `longitudinalPolar` family "have
little or no handle on stave-level DOFs ... they matter as soon as DOFs distributed in z (modules, chips) are free,
which is exactly when they must be requested" -- and iteration 5 is the first MFT fit with DOFs distributed in z
(half-disk TZ *and* ladder TZ) and no `globalModes` clause requesting them. The same omission explains the
`longitudinalPolar_*` amplitudes of 0.8-1.4 mm in iterations 2 and 4. On top of that, nothing pins the *mean* TZ of the
five half-disks of a half, because the half TZ is fixed and no `pinChildrenMean` asks for it (the second case of
"Automatic vs. Optional Constraints"), so that mean is degenerate with the level-0 TZ -- which is why the latter could
move 1.5 mm from its iteration-4 value.

Residual-wise the trade is visible: dr improved everywhere (chips 3.18 -> **2.92** um, ladders 2.16 -> **0.78** um) while
r dphi degraded (chips 2.30 -> 2.67, ladders 1.93 -> 2.48), the same direction as iteration 3 but a fifth of the size.
Whether that is the longitudinal runaway distorting the refit or a genuine cost of the ladder TZ freedom should be
settled by iteration 6, which has to add `globalModes: ["zScaling", "longitudinalPolar"]` over the half-disks and the
ladders (5 equations) and `pinChildrenMean: ["TZ"]` on the halves (2 equations).

### Iteration 6, written the same day

`MFT_RB_iter6.json` is iteration 5 plus exactly the two missing constraint clauses: `pinChildrenMean: ["TZ"]` on the
halves (2 equations, pinning the mean TZ of each half's five disks, which the fixed half TZ left adrift) and
`globalModes: ["zScaling", "longitudinalPolar"]` on the half-disks *and* the ladders (5 equations: zScaling 1,
longitudinalPolar 4). Both clauses sit in the same rule as the `rigidBody` that frees the DOFs, which is safe --
`applyDOFConfig` applies `rigidBody` first within a rule (`Volume.cxx`) -- while the half `measurement` stays in its own
later rule, as a measurement together with a rigidBody clause is fatal by an explicit check. Flagging the two nested
levels for the same modes is deliberate: the equation then constrains the total amplitude over both, which is the
degenerate quantity, and the ladders are the only level whose TZ varies with r inside a disk, so the r^p t^k shapes are
realised there. Expect **29 equations** (iteration 5's 22 + 2 + 5) and 329 free parameters.

## 2026-12-12: iteration 6 is the first fully conditioned MFT fit, and it proves the dr vs 1/|tg lambda| field is not a ladder Delta-z

`MFT_RB_iter6.json` -> `/data1/mftAlg/solA6V0`. Rank **29/29** as predicted, chi2 5.6285e7 (iteration 5's 5.6193e7 plus
the cost of the 7 new equations), 10.58 % rejects. Every global quantity came back to the iteration-1 family:

| | iter1 | iter4 | iter5 | **iter6** |
|---|---|---|---|---|
| level-0 TZ (um)            | -683 | -210 | +1354 | **-597** |
| half TY (um, antisym.)     | +-11.7 | +-339.0 | +-80.7 | **+-10.8** |
| half-disk TZ (um)          | - | mean -235 rms 132 | ramp -632 .. +389 | **max 36** |
| ladder TZ rms (um)         | - | - | 22.3 | **25.7** |
| rmsAfterModes (um)         | 7.8 | 171.7 | 39.7 | **34.6** |
| zScaling (um)              | ~0 | - | -2365 +- 62 | **-141 +- 55** |

So the two clauses did exactly what `doc/DOFConfig_rules.md` says they do, and the half-gap runaway of iterations 2, 4
and 5 was indeed driven from below -- by the half-disk RX,RY and then by the unconstrained longitudinal modes, not by
the half TX,TY rule.

**But the residual pattern is untouched.** Recomputing, on every solution's residual managers, the very estimator that
started this study -- the statistics-weighted slope of <dr> vs 1/|tg lambda| over the 5 bins of each ladder, keyed by
the geometry ladder ID as the manager names are (`MFTResid.C:164`) -- gives an rms over the 280 ladders of

  CDBIni 96.5, iter1 95.2, iter4 97.0, iter5 101.2, **iter6 101.5** um,

with a statistics-weighted *mean* of -1.6 .. -2.2 um throughout: a pure per-ladder scatter with no common trend, and it
does not shrink. Two iterations have now moved every ladder along its normal by 22-26 um rms and the field has not
responded, while pede's own numbers say it could have: the single-parameter error on a ladder TZ is 0.73 um.

Three measurements on the solA6V0 / CDBIni pair, over the 270 ladders with enough statistics (local TZ converted to a
global dz with the face sign of `ladderTest/ladaxes.txt`):

- initial apparent dz -> fitted TZ in the **local** frame: corr +0.327, regression +0.085 -- pede takes 8.5 % of the
  amplitude the slope asks for;
- the same in the **global** frame: corr +0.127. A genuine longitudinal offset must correlate *better* once the face
  sign is applied, since dr responds to the global dz. It correlates worse, and per face the local-frame correlation is
  +0.463 (sgn +1) and +0.179 (sgn -1), both the same sign;
- applied global dz -> change of the apparent dz: regression **+0.560**, where moving a ladder by delta must change its
  apparent offset by **-1 x delta** by the definition of the estimator.

That last number is contaminated -- the comparison also contains the refit's response to the 597 um of level-0 TZ and
everything else that moved between the two geometries -- so it is a flag, not a proof. The clean experiment is the one
already built and never run: `/data1/mftAlg/ladderTest`, which injects +-150 um on 20 ladders and nothing else. Step 1
(the geometry) passed with `GEOMETRY INJECTION OK`, all 20 ladders at exactly +-150.0 um in the local frame and 0.00 um
on the other 868 chips; `noint.C` now compiles. Steps 2 and 3 answer in one run what two iterations of pede could not:
what the slope estimator reports for a known 150 um, and what pede recovers. Until that scale is known, neither the
98 um field nor pede's 25 um can be called the right answer.

Also worth recording: freeing the ladder TZ improves dr and degrades r dphi at every attempt -- chips 3.18 -> 2.92 ->
2.97 um and ladders 2.16 -> 0.78 -> 0.79 um for dr, against chips 2.30 -> 2.67 -> 2.75 and ladders 1.93 -> 2.48 -> 2.57
for r dphi over iterations 4, 5, 6. A pure shift along the normal cannot move r dphi, so either the refit is
redistributing (there is no free in-plane DOF below the half-disks to re-absorb it) or the ladder TZ parameter is
absorbing something that is not a longitudinal shift. The injection test separates these too.

## 2026-12-12: the single-ladder injection test clears the chain, and the 1/|tg lambda| pattern turns out to be three structures, one of which no ladder DOF can describe

Steps 2 and 3 of `/data1/mftAlg/ladderTest` finally ran (1000 TFs of B0, every track into the debug tree, mille
binaries from the same pass). Two script faults had to be fixed first, both worth remembering:

- `--condition-remap` may not be given twice; the URL groups of one value are separated by `;`
  (`CCDBHelpers::parseRemappings`). And the value must carry its own escaped quotes, because `algwfProc.sh`
  assembles the whole pipeline into a string and runs it with `eval`, which otherwise re-parses that `;` as a command
  separator -- it cut the workflow in half, leaving a misleading `Param HBFUtils was not found` from the orphaned tail.
- `o2-barrel-mille-replay` needs `mp2tree.txt` for the labels, which `MilleData` alone does not write; `02_record.sh`
  now asks for `MilleData,MilleSteer`, and `03_check.sh` falls back to the steering files of the main recording, whose
  labels are the same because they depend on the hierarchy and not on the geometry.

**The chain is sound.** On the 20 ladders injected with +-150 um, all three estimators return the correct sign and
agree with each other: the no-intercept residual estimate recovers 0.44 +- 0.27 of the injection, the with-intercept
slope 0.44 +- 0.25, and `b/Hp` of the records 0.37 +- 0.23. There is no derivative fault, no frame fault and no sign
fault anywhere between the geometry, the debug-tree residuals and the mille records. The common shortfall to ~0.4 is a
flaw of the injection, not of the code: the 20 ladders were picked by ID, and the IDs chosen land in one narrow
azimuthal band in every disk (half 0: the +150 um set at -75.7, -75.6, -91.6, -79.4, -90.9 deg, the -150 um set at
-86.3, -86.2, -86.5, -87.2, -87.3 deg), so a track in that band crosses several displaced ladders of both signs at
once and its refit absorbs most of the displacement. A future injection must spread the ladders in azimuth.

**The estimators were never measuring the same thing.** On the 248-253 *non-injected* ladders of that same sample the
three read 96.5, 31.0 and 26.4 um rms respectively. Recomputed on the solA6V0 managers, over the 270 ladders with
enough statistics, and checked against the B+ sample:

| per-ladder estimator | rms B0 | rms B+ | quoted error | corr(B0,B+) | rms of the difference |
|---|---|---|---|---|---|
| with-intercept slope of dr vs g | 103.4 | 99.1 | 12.9 | **+0.953** | 31.3 |
| no-intercept sum(wgr)/sum(wgg)  |   5.7 |  7.0 |  1.9 | +0.646 |  5.5 |

Both are reproducible, so neither is noise. They differ because g = 1/|tg lambda| spans only 0.0248 rms about a mean of
0.130 inside one ladder: the no-intercept estimate is then essentially <dr>/<g>, which iteration 6 has already driven
to 0.79 um per ladder, while the slope is the internal trend, which it has not touched. Their implied intercept has
rms 17.7 um (B0) / 16.8 (B+), corr +0.954, and correlates with the slope at **-0.981**: a nearly degenerate pair whose
well-measured combination is the mean residual and whose orthogonal direction is the slope.

**Separating r from tg lambda settles what the pattern is.** Inside one ladder g varies both because the ladder spans a
range of r and because the sample spans a range of vertex z, so `ladsplit.C` fits all three terms per ladder,
dr = a + b*g + c*(r - <r>), on the debug tree of the test recording (248 non-injected ladders, ladder local frame,
geometry ladder ID):

| term | meaning | rms | mean error | significance |
|---|---|---|---|---|
| b | longitudinal offset       | 87.4 um    | 17.7 | 4.9 sigma |
| c | radial gradient           | 4.14 um/cm | 0.37 | **11.1 sigma** |
| a | constant (radial offset)  | 11.3 um    | 2.55 | 4.4 sigma |

All three are real and independent, and the most significant of them is the one that **no rigid motion of a ladder can
produce**: a gradient of dr along the ladder, ~17 um of dr across a 4 cm ladder. A ladder TZ gives dr = dz*g with no
constant and no radial gradient; a ladder in-plane shift gives the constant; nothing at ladder level or above gives
the gradient. Only per-chip in-plane freedom can, the chips of a ladder being strung out in r.

That is the whole answer to why six iterations have not touched the pattern, and it also explains pede's 25.7 um. Its
ladder model is b*g alone, with no free a and no free c; projected onto g over so narrow a range, the best single b is
dominated by the mean residual, which a and c between them very nearly cancel. The fitted 25.7 um is therefore not a
measurement of the 87 um longitudinal term at all, and the r dphi degradation that came with every ladder-TZ iteration
is the same compromise leaking into the only in-plane freedom the configuration has, the half-disk TX, TY and RZ.

The next step is no longer a constraint question: iteration 7 should give the constant a home by freeing the ladder
in-plane translations, and the real end point is per-chip in-plane DOFs (for a chip the local Y is the normal, local X
and Z lie in the measurement plane), which is the only level at which the radial gradient exists.

### Iteration 7, written the same day

`MFT_RB_iter7.json`: the 280 ladders free in **TX, TY, TZ** (the ladder local X runs along the line of chips, i.e.
radially, Y across it, Z along the normal), the half-disks reduced to the three translations, and `globalModes`
extended from the two longitudinal entries to every family the MFT data cannot resolve. Dropping the half-disk RZ is
the same argument that dropped RX,RY in iteration 6: with the ladders free in translation alone no mean equation would
be written for a parent *rotation*, while the tangential pattern of the ladder shifts across a disk realises exactly
that rotation -- so the disk rotation is better carried by the ladders, where it is a measured direction rather than
half of a degenerate pair. The transverse global modes are requested now because the ladder in-plane freedom makes
them realisable for the first time, and iteration 2's `tangentialHarmonic2_sin2phi` of 576 um is direct evidence that
they run. `curl` and `globalTilt` stay out of the list: they are group equations on the halves, whose groups cover
almost exactly the same volumes, and a global equation tiled by its group ones is an exact rank defect. `bowing` and
`sagitta` stay out as directions the data do measure. Expect **79 equations** -- 6 group (3 per half), 2 at level 0,
4 at level 1, 2 from `pinChildrenMean`, 30 half-disk (TX,TY,TZ over their ladders) and 35 global -- against **879**
free parameters. If the rank comes back short, the first suspects are the two harmonic families against the
hierarchical mean equations.

## 2026-12-12: iteration 7 confirms the decomposition -- everything a ladder DOF can fix is fixed, and what survives is the chip-level radial gradient

`MFT_RB_iter7.json` -> `/data1/mftAlg/solA7V0`. Rank **79/79** as predicted, chi2 **5.6116e7** and **10.56 %** rejects,
both the lowest of any iteration. The in-plane freedom was the missing piece:

| rms of the per-volume mean (um) | CDBIni | iter1 | iter4 | iter6 | **iter7** |
|---|---|---|---|---|---|
| chips, dr        | 4.22 | 3.42 | 3.18 | 2.97 | **2.63** |
| chips, r dphi    | 3.20 | 2.38 | 2.30 | 2.75 | **2.20** |
| ladders, dr      | 3.60 | 2.70 | 2.16 | 0.79 | 0.82 |
| ladders, r dphi  | 2.95 | 2.11 | 1.93 | 2.57 | **1.30** |

r dphi, which had degraded at every ladder-TZ-only attempt, improved by a factor 2 at ladder level and is now the best
ever at chip level too -- exactly the prediction of the previous entry: the degradation was pede compromising for the
lack of an in-plane ladder DOF, and the compromise leaked into the half-disk in-plane DOFs. Those have now collapsed to
where they belong: half-disk TX 1.70, TY 2.19, TZ 8.33 um rms, against the hundreds of um of iterations 4-6. The level-0
TZ (-597.8 um) and the half TY (+-10.4 um) did not move, and `diagnoseWeakModes` is quiet -- rmsAfterModes 40.0 um,
`longitudinalPolar_r0t1` 164 +- 99, `zScaling` -70.8 +- 63.0, i.e. everything inside ~2 sigma (`globalTilt_x` +559 um is
the CDBIni baseline, the same +554 um iteration 1 had, and is a group equation per half).

The fitted ladder amplitudes are TX 4.87, TY 4.53, TZ 41.31 um rms, so pede still takes less than the three-parameter
per-ladder fit asks for (11.3 um constant, 87.4 um longitudinal) -- as it must, while the third term of that fit has
nowhere to go.

**And the 1/|tg lambda| field is still there**: the with-intercept slope rms over the 280 ladders reads
96.5 (CDBIni) -> 95.2 (iter1) -> 97.0 (iter4) -> 101.5 (iter6) -> **93.6** (iter7) um, a 3 % reduction, with the B0/B+
correlation still +0.939. This is not a failure of iteration 7, it is the decomposition being right. The 11.1-sigma
term of that fit is a gradient of dr *along* the ladder, which is not a rigid motion of a ladder at any amplitude; only
the chips, strung out in r inside the ladder, can hold it. The residuals say the same thing independently: the per-chip
mean residual is now 3.2 times the per-ladder one (2.63 against 0.82 um), i.e. what is left sits almost entirely
*inside* the ladders.

### Iteration 8, written the same day

`MFT_RB_iter8.json` is iteration 7 plus the 936 chips free in **TX, TZ**. `SensorMFT` uses the permuted forward frame,
in which the chip's local Y is the normal (~ the beam for all 936) and local X, Z lie in the measurement plane, so
TX,TZ is the in-plane pair -- the mirror at chip level of the step just taken at ladder level, and the level the whole
study has converged on: the radial gradient of 4.14 um/cm at 11.1 sigma is a gradient of dr *along* the ladder, which
no rigid motion of a ladder can make and a differential in-plane shift of its chips makes exactly. The `globalModes`
list is extended to the chips as well, which adds no equation -- flagging nested levels constrains the total amplitude
over all of them, which is the degenerate quantity. Statistics are not a concern: `milleReplay` measures 0.20 and
0.21 um single-parameter errors on a chip TX and TZ. The chip normal (TY) stays fixed, to keep this a single change;
it is the natural iteration 9.

Expect **639 equations** -- iteration 7's 79, plus the two in-plane mean equations (TX, TY) that each of the 280
ladders now gets over its chips. The ladder TZ gets none and needs none: a chip free only in its own plane cannot
realise a motion along the normal, so there is nothing for the ladder TZ to be degenerate with (the unproblematic third
case of "Automatic vs. Optional Constraints"). Free parameters: **2751**.

## 2026-12-12: iteration 8 (chips in-plane) gives the best residuals yet, and a clean measurement shows why the 1/|tg lambda| plot was never going to move

`MFT_RB_iter8.json` -> `/data1/mftAlg/solA8V0`. 639 equations written, **14 skipped as empty** (`skipemptycons`, 2 per
ladder for 7 ladders whose chips carry no data), rank **625/625** on the rest. chi2 **5.5624e7**, **10.50 %** rejects,
both the best of the series. The residuals improved again, substantially:

| rms of the per-volume mean (um) | CDBIni | iter4 | iter6 | iter7 | **iter8** |
|---|---|---|---|---|---|
| chips, dr        | 4.22 | 3.18 | 2.97 | 2.63 | **2.29** |
| chips, r dphi    | 3.20 | 2.30 | 2.75 | 2.20 | **1.77** |
| ladders, dr      | 3.60 | 2.16 | 0.79 | 0.82 | 0.81 |
| ladders, r dphi  | 2.95 | 1.93 | 2.57 | 1.30 | 1.36 |

Fitted: chips TX 2.72, TZ 4.87 um rms; ladders TX 7.79, TY 10.59, **TZ 78.24** um rms (it was 41.31 in iteration 7 and
25.69 in iteration 6). With the chip in-plane offsets free to carry the constant, the ladder longitudinal parameter
finally takes nearly the full 87.4 um the three-parameter per-ladder fit measures. Half-disks TX 3.08, TY 3.32,
TZ 33.39; level-0 TZ -623.8 um.

**And the slope field still barely moved**: 96.5 (CDBIni) -> 95.2 (iter1) -> 97.0 (iter4) -> 101.5 (iter6) -> 93.6
(iter7) -> **81.7** (iter8) um, the largest single step so far at 13 %, with the B0/B+ correlation still +0.922.

The reason is now measured rather than argued. Between solA7V0 and solA8V0 the ladders moved along their normal by an
extra **67.2 um rms** (the fitted TZ difference, converted to a global dz with the face sign). The apparent slope
changed by only 30.8 um rms, and the change is **uncorrelated with what was applied**: corr +0.167, regression +0.076,
where the estimator's own definition demands **-1**. The correlation of the total fitted ladder dz with the remaining
apparent slope is -0.103. So the manager's per-ladder slope of dr vs 1/|tg lambda| is very nearly *blind* to a
longitudinal offset of the ladder.

That is exactly what the three-parameter decomposition predicts and the injection test rules out as a bug. `noint.C` on
the debug tree, with the true per-point g, responds to a known 150 um injection with the right sign and 0.44 of the
amplitude. The manager estimator differs from it by having no (r - <r>) term: it fits dr = a + b*g only, so its "b"
is a mixture of the real longitudinal offset (87.4 um, 4.9 sigma) and the radial gradient (4.14 um/cm, **11.1 sigma**),
and it is dominated by the latter. Correcting the geometry along the normal therefore cannot move it, however well the
longitudinal offset is fitted -- and iterations 5 to 8 have now fitted it. **The plot everyone has been watching is
mostly a picture of the radial gradient, not of a longitudinal misalignment.**

What iteration 8 does establish is that the gradient is not a static in-plane offset of the chips either: 1872 free
chip in-plane parameters took it down by only 13 %, while improving every residual. The rigid-body freedoms left
untried are the chip normal (TY, the natural iteration 9) and the chip in-plane rotation. Beyond them the hypothesis has
to move off geometry -- to a cluster-position bias varying with the incidence angle, which would also be ladder-specific
through the sensor orientation, and which no alignment can remove.

The next measurement, not the next fit, is the one that should settle it: record a debug tree with the solA8V0 geometry
(`ALGDbgFrac>0`, ~1000 TFs) and re-run `ladsplit.C` on it. If c is still 11 sigma with every chip in-plane offset
fitted, the cause is not the geometry of the chips.

### The same day, with the solA8V0 debug trees: what the 1/|tg lambda| plot is actually worth

The debug trees under `solA8V0/milleDebug/mille_B*/` allowed the three-parameter fit to be repeated on the iteration-8
geometry, per ladder and per chip, on both field samples. Per ladder (270 common):

| term | rms B0 | rms B+ | mean err | signif | corr(B0,B+) | before (CDBIni era) |
|---|---|---|---|---|---|---|
| b longitudinal | 78.29 | 86.84 | 10.28 | 7.6 | +0.880 | 87.4 um |
| c radial gradient | 4.08 | 4.18 | 0.22 | 18.8 | +0.968 | 4.14 um/cm |
| a constant | 10.14 | 11.44 | 1.46 | 6.9 | +0.820 | 11.3 um |

Unchanged, with 1872 chip in-plane parameters fitted and a 78 um rms ladder TZ field applied. Per chip the same fit
gives b 163.6, c 13.32, a 26.72 with significances 8.2, 24.3, 8.9 and B0/B+ correlations 0.95-0.99 -- *larger* than per
ladder, which is the clue.

**The coefficients are inflated by a near-degeneracy and are not independent physical amplitudes.** Inside one volume
g = 1/|tg lambda| is approximately r/|z|, so b*g and c*(r - <r>) are partly collinear, and the shorter the lever arm the
more both coefficients blow up while their sum stays put. Measuring the structure they jointly describe, model-free
(`chipmean.C`, the mean dr and r dphi of every chip of the solA8V0 debug tree):

  per-chip mean  dr **1.54 um**, r dphi **1.61 um**;  of that, inside the ladders (ladder mean removed) dr **1.34 um**, r dphi **1.00 um**.

So the "+-90 um of apparent Delta-z" is **about 1.5 um of actual residual**. The arithmetic is immediate: inside a
ladder g has rms 0.0248 about a mean of 0.130, and 90 um x 0.0248 = 2.2 um. The plot divides a couple of microns of
residual structure by a lever arm 5.2 times shorter than the one the mean residual uses -- which is also exactly why
pede never spends a TZ parameter on it: the same parameter buys 5.2 times more chi2 on the mean than on the slope, so
it always goes to the mean, and the mean is now at 0.8 um per ladder and 1.5 um per chip.

This retracts the reading of the two entries above, that b and c are 5-sigma and 11-sigma *misalignments* waiting for
the right DOF. The marginal significances are real, but the amplitudes are not separately meaningful and the physics
they describe is ~1.3 um of intra-ladder structure, reproducible between B0 and B+ and beyond the reach of a
rigid-body model -- not a 90 um defect. There is nothing anomalous left to chase in that plot.

The result of the campaign, then, is iteration 8: the per-chip mean residual went from 4.22 um (CDBIni) to 1.54 um
model-free (2.29 um by the manager's binning), with rank 625/625, every global mode inside ~2 sigma, and a DOF
configuration -- level 0, halves, half-disk translations, ladder translations, chip in-plane translations, with the
longitudinal and transverse global modes constrained and a 50 um prior on the half gap -- whose derivation is this
document from 2026-12-11 on. Freeing the chip normal (TY) remains available as iteration 9, but by the 5.2:1 lever
argument it will improve the means a little and leave the plot where it is; it is no longer a diagnosis, just a
refinement.

### Iteration 9, written the same day

`MFT_RB_iter9.json` is iteration 8 with the chips free in **TX, TY, TZ** -- the normal (local Y, for `SensorMFT`'s
permuted forward frame) added to the in-plane pair, the last untried translation, completing the hierarchy.
**3687** free parameters. Statistics are ample: `milleReplay` measures a 1.31 um single-parameter error on a chip TY
against 0.20 and 0.21 um in-plane, the 1/|tg lambda| suppression of the normal direction, correctly reproduced at every
level of the hierarchy.

Equations: iteration 8's 639, plus the TZ mean equation each of the 280 ladders now gets over its chips (iteration 8
got none, a chip free only in its plane being unable to realise a motion along the normal), so **919 written**, of which
~21 should again be skipped as empty -- the 7 ladders without chip data now contribute 3 equations each instead of 2 --
leaving ~898 accepted. Run with `mpSteerV1.txt`: `method inversion` was replaced by `fullMINRES-QLP` for iteration 8
when the matrix grew past ~2700 parameters. Note that an iterative solver gives no exact covariance, so the parameter
errors `millepede.res` quotes for solA8V0 and solA9V0 are not the inversion errors the earlier iterations' were and
should not be compared with them.

Expect a modest improvement of the per-volume means and no change to the dr vs 1/|tg lambda| plot, for the lever-arm
reason of the entry above. This rule completes the hierarchy; it does not test a hypothesis.

## 2026-12-12: the iteration-8 solution is not converged -- 231 um of leftover pressure on the level-0 TZ, and the panels' response factor is not 1

Two corrections to the entries above, both from questions that would not go away.

**A zero-mean linear rise of dr with 1/|tg lambda| IS a rigid-body motion.** The claim in the previous entry that no DOF
can produce it is wrong: a radial in-plane shift gives dr = Delta_r (constant) and a shift along the normal gives
dr = delta*g, so the pair with Delta_r = -delta*<g> is exactly a pure zero-mean slope. Both DOFs have been free since
iteration 7 at ladder level and iteration 8 at chip level. Worked on the ladder that prompted the question,
`mft_h0_d1_l10` (p16 of `mftres_Unb_vs_ref.pdf`), whose 5 bins over g = 0.149-0.247 read -4.18, -2.04, +1.07, +1.77,
+4.27 um (errors 0.5-0.9), i.e. 8.45 +- 1.2 um peak-to-peak with a statistics-weighted mean of +0.1 um: the required
pair is delta ~ 107 um and Delta_r ~ -21 um, both unremarkable.

And `o2-barrel-mille-replay` on the solution says pede fitted precisely that:

```
MFT_L_0_1_10_10  TX  fitted   -5.06 um   b/Hp  -0.208 um   dchi2 1.87
MFT_L_0_1_10_10  TY  fitted   +8.75 um   b/Hp  -0.023 um   dchi2 0.02
MFT_L_0_1_10_10  TZ  fitted -101.94 um   b/Hp  +0.656 um   dchi2 0.76
```

Sub-micron leftover pressure: at ladder level that fit is at its minimum. Its panel nevertheless went
84.1 (CDBIni) -> 109.9 (iter7) -> 105.5 (iter8) um of slope.

**The solution is not converged at the top of the hierarchy.** The same replay:

```
MFT              TZ  fitted -623.81 um   b/Hp +231.005 um   dchi2 6962
MFT_0/MFT_H_0_0  TX  fitted  -18.95 um   b/Hp   -8.086 um   dchi2  392
```

Level-0 TZ is free and carries no constraint equation (the halves have no free TZ for it to be degenerate with), so at
the chi2 minimum its gradient must vanish. It does not, and by the largest dchi2 in the table. The replay's outlier
treatment (`-dw 4 -dwcut 0.15 -cut 1`) is not identical to the steering's (`chisqcut 20/10`,
`outlierdownweighting 4`), so b is not exactly pede's gradient -- but not by 231 um. The prime suspect is the solver:
iteration 8 was run with `method fullMINRES-QLP 4 0.10` after `inversion` was abandoned at ~2700 parameters, and four
iterations of an iterative method on 2751 parameters need not converge. That single cause would explain the ladder TZ
field taking only part of its amplitude, `rmsAfterModes` climbing 7.8 -> 40.0 -> 87.5 um as the parameter count grew,
and the residual panels not following a geometry that carries only part of the correction.

**And the panels' response factor is not 1.** Level-0 TZ moved every chip by -623.8 um along z between CDBIni and
iteration 8, while the statistics-weighted ensemble-mean apparent Delta-z over the 280 ladders stayed at
-1.6 -> -2.1 -> -1.2 -> -0.8 um. With dr = Delta_z*g and unit response that mean had to move by 624 um; it moved by
less than 1. Either the vertex-constrained GBL refit re-absorbs a coherent longitudinal shift into the track slopes --
plausible, it is `globalShift_z` -- or the response is far below unity; the injection test measured 0.44 for a single
ladder, and that run's ladders were azimuthally coherent. Until the factor is calibrated the micron scale on those
panels is not a misalignment, and the 84 -> 105 um "worsening" of the ladder above may not be one either.

Next: iteration 8 is being rerun with `method inversion` (already the active line of `mpSteerV0.txt`; the two steering
files differ in nothing else). The MINRES solution is preserved under
`.../scratchpad/solA8V0_minres_backup/` -- `millepede.res`, the labelled copy, `weakModes.json`, the steering files,
`pede.log`, the four residual managers and the aligned geometry -- so the two solvers can be compared parameter by
parameter. After that, the injection test gets redone with the ladders spread in azimuth to calibrate the response.

### The cause: pede never solves on the final sample (same day, correcting the entry above)

The solver was exonerated -- `solA8V1`, rerun with `method inversion`, reproduces the MINRES solution (chi2 5.56235e7
against 5.56243e7, rejects 10.51 against 10.50 %). So was the replay's rejection cut: taking `-cut` from 1 to 4 moves
the rejection from 16.6 % to 0.8 % and leaves the leftover pressure on the level-0 TZ at 231 -> 234 um. And `MFT TZ`
(label 1342177538) appears in **zero** of the 625 constraint equations, so at a constrained minimum its gradient has to
vanish.

The pressure is real, not a modelling artefact. Shifting only that one parameter by the reported +234.1 um drops its
leftover pressure to **+39.8 um** (dchi2 1597 -> 46), a proper Newton step, and on the identical 297675 accepted
records `<chi2/ndf>` falls **1.166900 -> 1.166500**.

`pede.log`'s iteration table says why:

```
it fc   fcn_value dfcn_exp  slpr costh  iit st ls  step cutf rejects   FMS
 0  1 0.97744E+08                                       20.0       0  FMS
 1  2 0.61002E+08 0.41E+07              316  4          10.0   16765  F / S
 2  3 0.60983E+08 0.13E+05              436  4           3.2   16775  F / S
 3  4 0.60420E+08 0.21E+04              423  4           1.8   77499  F / S
 4  5 0.55626E+08 0.64E+03 0.938 0.011  395  4 -1 1.000  1.0  408528  F / S
    6 0.55635E+08          2.888               -110.000       409162  F
    7 0.55624E+08          0.008               1 3.207       408635  F
```

The chi2 cut factor walks 20, 10, 3.2, 1.8, 1.0, and when it reaches 1.0 -- at the last of the five iterations -- the
rejection jumps from 77499 to 408528 records. Everything after that jump is line search only: calls 6 and 7 carry `F`
without `M`/`S`, so **no solution is computed on the final sample**, and the last step is a line search of 3.207 after
one of -110.000, with `costh 0.011` (search direction nearly orthogonal to the gradient). The solution therefore
minimises the *previous* sample's normal equations.

Consequence, and it is not small: every fitted amplitude quoted for iterations whose rejection jumped at the final
step is a pre-final-sample solution. The ladder and chip amplitudes of iterations 5 to 8, and the `weakModes` tables
built from them, have to be re-read once the fit actually converges. The residual panels are unaffected in that they
faithfully show the geometry that was written; but how much of the dr vs 1/|tg lambda| structure survives a converged
fit is open again.

`mpSteerV2.txt` is `mpSteerV0.txt` with `method inversion 10 0.10` in place of 5 and the reason recorded in the file.
With ten iterations the cut factor descends 20, 10, 3.2, 1.8, 1.33, 1.15, ... so the sample settles gradually and
several solves follow it. The check to make in the new `pede.log` is that the last two rows show the same `rejects`
**and** that both carry an `S`.

### Retraction: pede *is* converged, and the replay's b is the thing in question (same day)

`mpSteerV2.txt` changed nothing. `solA8V2`'s iteration table is converged by pede's own criteria --

```
it  fcn_value  dfcn_exp  costh  cutf  rejects   FMS
 4  0.55626E+08 0.62E+03  0.043  1.0  408540   F/S
 5  0.55624E+08 0.51E+03  0.027  1.0  408705   F/S
 6  0.55623E+08 0.24E+02  0.010  1.0  408750   F/S
 7  0.55623E+08 0.50E+01  0.005  1.0  408761   F/S
```

-- with the rejection stable at ~408.75k over iterations 4 to 7, an `S` on every iteration, and the expected further
gain down to **5 units of chi2** out of 5.5623e7. The three runs agree to the 5th digit (5.56243, 5.56235, 5.56235e7).
So the entry above is wrong on its central point: the late rejection jump of the 5-iteration schedule did not leave the
solution short of the minimum, and the warning that the iteration 5-8 amplitudes and the `weakModes` tables need
re-reading on convergence grounds is **withdrawn**. (`mpSteerV2.txt` is still the better schedule and its comment block
still describes what the 5-iteration one does; it simply does not change the answer here.)

What survives is a flat contradiction. On the converged solution the replay reports the free, unconstrained level-0 TZ
at -626.51 um with `b/Hp` **+241.64 um** and `dchi2` 1700 over 300k records -- some 1.7e4 of available chi2 scaled to
pede's ~3M -- against pede's remaining 5. Within the replay's own model the gradient is self-consistent: shifting that
one parameter by the reported amount cut the leftover pressure from +234.1 to +39.8 um and lowered `<chi2/ndf>` on the
identical 297675 accepted records from 1.166900 to 1.166500. At most one of the two models describes this fit, and
`b/Hp` should not be used as evidence about an MFT solution until it is known which.

`MFT_RB_iter8pin.json` settles it: iteration 8 plus a 1 um prior pinning the level-0 TZ at -385 um, where the replay
says the minimum is, run with the same steering and binaries. `Sum(Chi^2)` **below** 55623452 means the replay is right
and pede's minimum is not where it reports; **above** means pede is right and the replay's b for the top-level
longitudinal DOF is wrong -- which would point at its treatment of the MFT composed multi-track records
(`useMultiTrackPVConstraintMFT=2`), the level-0 TZ being precisely the parameter the common vertex pins, and the
`-pv` categorisation counting none of these records as vertex records because an MFT-only run has no `PVT/meanVertex`
branch at all.

### Verdict: pede is right, `o2-barrel-mille-replay`'s b is wrong for the MFT top-level TZ (same day)

`MFT_RB_iter8pin.json` -> `/data1/mftAlg/solA8pingV2`, same MINRES steering as `solA8V1`, rank 625/625, rejects 10.51 %:

| | Sum(Chi^2) |
|---|---|
| solA8V1, unpinned | 55,623,537 |
| solA8pingV2, level-0 TZ pinned at -385 um | **55,634,248** |

chi2 **rose by 10,711** when the parameter was moved toward where the replay says the minimum is, where the replay
predicted it would fall by about 22,000 (-1700 per 300k records, scaled to pede's ~3.89M). Opposite sign, comparable
magnitude. And the pinned parameter did not even stay put: against a 1 um prior at -385 um it settled at **-427.7 um**,
43 sigma away, the data dragging it back toward the -626.5 um pede chose on its own. (Roughly 1,800 of the 10,711 is
the prior's own term; the data-only increase is ~8,900.)

So pede's solution is the chi2 minimum and the replay's single-parameter diagnostic for this DOF is simply wrong.
**Every inference in the entries above that rested on `b/Hp` is withdrawn**, including "the ladder fit is at its minimum,
sub-micron leftover pressure" -- that may still be true, ladder DOFs being local, but it is no longer evidence.

The likely mechanism, and the reason it bites this DOF and not the others, is the sample composition that the
`ProcessingStats` of the two passes exposed:

| | trc | trcPVSel | trcMultiPVAcc | trcSinglePVAcc | trcNoPVAcc | PVGBLAcc |
|---|---|---|---|---|---|---|
| mille (mode 4, groups of 8) | 3,263,441 | 1,196,793 | 1,194,607 | 1,566 | 1,886,018 | 88,531 |
| milleDebug (mode 2, max 4)  |   975,083 |   356,670 |   103,892 |   456 |   813,732 | 26,552 |

The recording carries no `useMultiTrackPVConstraintMFT` override, so it ran on the `Params.h` defaults, **mode 4 /
max 8**: all PV contributors go into composed multi-track trajectories, 1,194,607 of 1,196,793 of them, 99.8 %. The
level-0 TZ is the DOF whose information lives almost entirely in those composed records, where several tracks share a
common vertex as *local* parameters (an MFT-only run has no PVT branch, so the vertex is never a global label -- which
is also why the replay's `-pv` categorisation counts zero PV records here). If the replay's local elimination does not
reproduce that structure, the error lands precisely on the vertex-determined DOFs, and the observed `b/Hp` pattern
agrees: -0.38 um on TX, -0.39 on RX, -0.15 on RY, -2.43 on TY and **+241.64 on TZ**. No record is dropped
(`nSkip = 0` everywhere), so it is the elimination and not a `-maxloc` overflow. This wants a dedicated look at
`milleReplay.cxx`.

**And a configuration bug falls out of the same table.** `/data1/mftAlg/produceMilleDebug.sh:14` hardcodes
`AlignParams.useMultiTrackPVConstraintMFT=2; AlignParams.maxTracksPerMultiTrackPVMFT=4`, so every residual check of
this campaign was made on a sample where **88.6 %** of accepted tracks (813,732 of 918,080) carry no vertex constraint
at all, against 61 % in the data the fit used. For a standalone straight forward track a coherent shift of the MFT
along z is exactly absorbed by the fitted tgLambda, so `globalShift_z` is a null direction for nine tenths of the
residual sample: the -623.8 um of level-0 TZ between CDBIni and iteration 8 *could not* move the ensemble-mean apparent
Delta-z, and the entry above that treated its immobility as evidence about the response factor was over-reading. More
generally, as configured the residual check cannot validate the vertex-determined part of any solution -- the whole
level-0 block, i.e. the MFT-to-IP placement. The debug pass must use the same mode as the recording.

What none of this touches is the question that started it: with a converged fit, all three translations free at ladder
and chip level, and the (Delta_r, delta) pair demonstrably able to represent the shape, 39 of 270 ladders still show
more than 10 um peak-to-peak in dr across their 1/|tg lambda| span against a 1.5 um error.

### The PV-constraint-mode mismatch is not the cause of the residual structure (same day)

The `useMultiTrackPVConstraintMFT=2` override was commented out in `produceMilleDebug.sh` and the `solA8V0/milleDebug`
pass regenerated, now on the recording's mode (the lane logs confirm `useMultiTrackPVConstraintMFT : 4`,
`maxTracksPerMultiTrackPVMFT : 8`, and `trcMultiPVAcc/trcPVSel` = 99.8 % as in the recording; the PV-constrained
fraction of accepted tracks went from 11 % to 39 %). The residuals are unchanged:

| estimator (B0, Unb) | mode 2 / 4 | mode 4 / 8 |
|---|---|---|
| per-ladder peak-to-peak of `<dr>`: median / 90 % / max (um) | 4.2 / 11.5 / 33.0 | 4.1 / 11.8 / 31.8 |
| ladders above 10 um in dr | 39 / 270 | 41 / 270 |
| per-ladder peak-to-peak of `<r dphi>`: median / 90 % / max (um) | 4.2 / 11.6 / 36.0 | 4.3 / 12.1 / 34.1 |
| ladders above 10 um in r dphi | 38 / 270 | 38 / 270 |
| rms of the per-ladder slope of `<dr>` vs 1/|tg lambda| (um) | 81.7 | 82.0 |
| statistics-weighted mean slope (um) | -1.0 | -1.0 |
| entries in the per-ladder profiles | 6 408 728 | 6 426 293 |

Ladder by ladder the peak-to-peak moves by -0.10 um on average with an rms of 0.99 um in dr (0.43 um in r dphi),
i.e. inside the 1.5 um error of the estimator. So the sample mismatch was real and had to be fixed, but it is not an
explanation of anything under investigation: the per-ladder structure is a property of the data, not of how many of the
tracks carry a vertex constraint. The fix stands on its own -- the check now exercises the same trajectory composition
as the fit -- but the open question is untouched.

This also narrows the `o2-barrel-mille-replay` discrepancy: whatever the replay gets wrong about the MFT top-level TZ,
it is not simply "composed multi-track records exist in the binaries", since those records dominate both passes now and
the residuals they produce are the same. The suspect remains the local-parameter elimination for such records.

### Retraction: `o2-barrel-mille-replay` is right, it was being run on half the data (same day)

The previous entry's verdict -- "pede is right, the replay's b is wrong for the MFT top-level TZ" -- is wrong. Two
things were checked.

**1. The local elimination of composed multi-track records is correct.** `RecordProcessor::readRecord` parses the
whole record into rows and `fitLocals` builds *one* local system per record from every local label appearing in it
(`mLocIdx`, `mNLoc`), so the local parameters shared by the tracks of a composed trajectory -- the common vertex -- are
eliminated jointly, as in pede. There is no per-track elimination to blame.

**2. Every replay of this campaign was run on the B0 binaries only.** `rep8_files.txt` lists 10 input files, all
`mille_B0`, and `-maxrec 150000` capped each of them: 1.5e6 records of a fit that used 20 binaries with no cap.
Replaying the *other* polarity with the identical solution, steering and options
(`-res solA8V0/millepede.res -con solA8V0/mp2con.txt -sel 'MFT.*' -maxrec 150000`) gives the opposite pressure on every
level-0 DOF, and the sums are small:

| level-0 DOF | fitted | shift asked by B0 | by B+ | by the sum | dchi2 of the sum |
|---|---|---|---|---|---|
| TX | +10.45 um | -0.15 um | -0.42 um | -0.33 um | 3.8 |
| TY | -8.38 um | -2.51 um | +1.55 um | +0.23 um | 1.7 |
| TZ | **-623.81 um** | **+231.00 um** | **-75.94 um** | **-12.03 um** | 90.6 |
| RX | +1457.80 urad | -17.29 urad | +20.01 urad | +7.82 urad | 5.2 |
| RY | +203.93 urad | -9.00 urad | +5.18 urad | +0.44 urad | 0.0 |

Summed over the two polarities the top-level TZ is within 12 um of its own single-parameter optimum, with Delta_chi2
= 91 out of a total chi2 of 5.56e7. The fit is at its minimum, the replay says so, and the +234 um was an artefact of
giving it one polarity. `doc/MilleReplay.md` states this in point 3 of "How to read the output" ("Datasets asking for
opposite shifts: tension ... Run all of B0, B+, B-"); it was not followed. `-con` adds only the `Measurement` priors
(2 of them here), never the 639 `Constraint` rows -- by design, as the same point says -- but that is not what was
going on either: a pure level-0 TZ shift leaves every child's local DOF value unchanged, so it violates no
mean-of-children constraint and pede was free to take it.

**What is left is a real observation, and a new one:** the two field polarities disagree about the MFT level-0 block,
by +231 um against -76 um in z and by -17 against +20 urad in RX. Per `doc/MilleReplay.md` that is the signature of a
non-geometric effect correlated with the field or the sample -- track model, material, or the vertex itself -- not of a
misplacement, since a misplacement is the one thing both polarities would agree on. The fitted value is the compromise.
B- and cosmics would separate a |B| effect from a sign-of-B one.

Standing corrections from this chain, all of them mine: the iteration-8 solution is converged (retracted the
non-convergence diagnosis); the replay's b is sound (retracted the sign verdict); the reading of the -623.8 um
non-response in the residual check was explained by the PV-mode mismatch, which has since been shown not to change the
residuals at all.

### The B0/B+ tension is a track-model difference, not geometry -- and it is unrelated to the 1/|tg lambda| patterns (same day)

Two corrections to the previous entry.

**1. "Opposite shifts between datasets" must not be read here as `doc/MilleReplay.md` reads it.** That point was
written for the ITS, where the datasets of different polarity are taken far apart in time and the geometry may have
moved between them. The MFT B0 and B+ samples were recorded a few hours apart, so the geometry is the same and a
disagreement cannot be absorbed into "the fit is a compromise between two geometries". It has to come from the model.

**2. The model does differ between the two samples, by construction.** At B = 0 the MFT track momentum is not
measured; `AlignmentSpec::refitMFTTracks` (`src/AlignmentSpecFwd.cxx:155`) calls `fwd::imposeMomentumB0` with
`Params::meanPtB0MFT` (default **0.45 GeV**), assigning every track the momentum of a pion of that pT at its measured
rapidity. Everything in the model that depends on p then differs systematically between B0 and B+:
- the multiple-scattering angle, `fwd::getMSAngle` -> `o2::its::math_utils::MSangle(PionMass, trk.getP(), x2x0)`, hence
  the kink variances `getKinkVariances` written to GBL as the scatterer precisions, hence the relative weighting of the
  five disks along the track;
- the energy loss, `correctForELoss` (`BetheBlochSolidOpt(p/m) * xrho`), which rescales q/pt;
- the acceptance: `minPMFT` (1 GeV) is applied only when the field is on (`src/AlignmentSpecFwd.cxx:125`), so the two
  samples do not even contain the same tracks;
- the ndf, `2*nCls - (mFieldOFF ? 4 : 5)`.
A wrong mean assumed momentum mis-weights the disks of the B0 tracks relative to each other, which is exactly the kind
of error that biases the longitudinal DOFs -- the level-0 TZ and RX, the two that disagree. `meanPtB0MFT` should be
checked against the pT spectrum of the accepted B+ MFT tracks of the same run, and the sensitivity of the level-0 block
to its value measured by refitting with, say, 0.3 and 0.7 GeV.

**3. None of this is relevant to the 1/|tg lambda| patterns.** They are the same in the two samples. On the
regenerated `solA8V0` managers, the per-ladder slope of `<dr>` vs 1/|tg lambda| over 270 ladders:

| | B0 | B+ |
|---|---|---|
| rms of the per-ladder slope | 83.5 um | 78.2 um |
| correlation B0 vs B+ | +0.926 | |
| mean of (B+ - B0) | -0.24 um | |
| rms of (B+ - B0) | 31.6 um, against 18.5 um of quoted error | |

About 94 % of the variance is common to the two polarities, and what is left is close to the statistical error. The
pattern is field-independent. Whatever produces it is in the geometry or in the sensor/cluster description that both
samples share, not in the field, not in the momentum assumption, and not in the vertex constraint (shown separately).

### The 1/|tg lambda| trend lives INSIDE the chips, and the fit is at its minimum on the DOFs that would remove it (same day)

Two hypotheses were dropped on the user's objections, and the measurement that followed excludes a third reading of my
own.

- *An incidence-angle bias of the cluster centroid* is excluded: all chips use the same topology dictionary and
  `DetectorMFT::makeClusterPoint` applies no angle-dependent correction, so such a bias would be identical for every
  chip. `commonprof.C` already showed the common profile over all ladders is flat to 0.2 um and that all of the shape is
  ladder-specific.
- *A radial stretch of the ladder, i.e. a radial misplacement of its chips*, is excluded by the fit itself: chip TX and
  TZ (both in the measurement plane, `SensorMFT` local Y being the normal) are free in iteration 8, so any in-plane chip
  displacement is representable and would have been taken.

**The decomposition** (`ladderTest/ladinchip.C`, B0 debug tree of solA8V0, 262 ladders): per ladder, the slope of dr vs
g = 1/|tg lambda| computed twice, raw and with each chip's own mean dr subtracted.

| | mean | rms |
|---|---|---|
| slope, raw | -3.01 um | 79.26 um |
| slope, each chip's mean dr removed | -2.08 um | 67.78 um |
| correlation of the two | | +0.965 |
| per-chip mean dr inside a ladder | | 1.31 um |

Removing the chip means leaves the trend intact. The residual therefore varies with g *within a single sensor*, which
no in-plane displacement of anything can produce (a rigid in-plane motion gives a constant dr over the chip, exactly
what the chip mean removes) and which a z displacement does produce, since a sensor z shift gives dr = -Delta_z * g and
g varies among the tracks hitting the same chip. The 1.31 um of per-chip mean dr also confirms that the in-plane chip
placement after iteration 8 is already at the micron level.

**But the fit is at its minimum on exactly those DOFs.** Replaying both polarities (`-sel 'MFT.*'`) and summing b and Hp
over B0 and B+, over the 273 ladders:

| ladder DOF | rms of the fitted value | rms of the still-requested shift b/Hp | largest dchi2 | <Hp/Hu> |
|---|---|---|---|---|
| TX | 7.89 um | 0.45 um | 78 | 0.544 |
| TY | 10.72 um | 0.14 um | 13 | 0.539 |
| TZ | **79.24 um** | **0.97 um** | 12 | 0.520 |

Hp/Hu = 0.52 for TZ, the same as for the in-plane DOFs, so the ladder z shift is not a weakly-determined direction:
about half of it survives the track refit, as for TX and TY. The data asks for no further ladder motion, in any
direction, to better than 1 um.

So the two measurements contradict each other: the residual carries a per-ladder trend of 80 um in the form
dr ~ -Delta_z * g, the fit has the corresponding parameter free and well determined, it has already applied 79 um rms
of it, and it reports no remaining pull. Together with the earlier non-response measurement (solA7V0 -> solA8V0: extra
applied ladder dz of 67 um rms against a change of the apparent slope of 31 um rms, correlation +0.167, regression
+0.076 where -1 is expected) this isolates the question to one thing: **the relation between an applied ladder TZ and
the measured slope of dr vs g.** The geometry is written correctly (`ladz.C`: correlation +0.926 and regression +1.0008
between the fitted TZ difference and the actual change of the ladder's mean global z), so the discrepancy is between
the global derivative that enters the fit and the residual that the debug pass reports -- or the panel's statistic is
not what it is taken to be. That is the next thing to settle, and it is settled by a controlled injection, not by
another fit.

### The ladder displacement test rebuilt as a response measurement (same day)

The single-ladder displacement test of 2026-12-11 answered its yes/no question (all three estimators returned the
right sign and agreed with each other, so no derivative, frame or sign fault anywhere) but could not be read
quantitatively: the recovered fraction came out 0.44 +- 0.27 because the chosen ladder IDs landed in one narrow
azimuthal band in every disk. A track is nearly radial and crosses the ten ladders of its half -- the two faces of
each of the five disks -- at almost the same azimuth, so it met displaced ladders of both signs in all five disks
at once and the result measured the cross-talk, not the response. The test is now a measurement:

- **`ladinfo.C`** (new) tabulates every ladder's azimuth, mean radius, mean z, chip count and the sign of its
  local z along the beam, which is what the selection needs.
- **`mkInjection.py`** injects 40 ladders, 4 per half-disk and 2 per face, with three magnitudes
  (+-60, +-150, +-300 um) rotating over the ten half-disks; each half-disk gets one balanced pair of each of its
  two magnitudes, so its mean displacement is exactly zero. Both the choice of ladders and the assignment of
  amplitudes are searched, with a fixed seed, to minimise the worst displacement a radial track can accumulate
  across the five disks. As built that is 111 um rms and 300 um worst against a largest single injection of
  300 um, i.e. no azimuth has two displaced ladders adding up -- which is the floor, not a compromise.
  Three magnitudes at once also test the linearity of the response, distinguishing a missing factor in the chain
  from a saturation (the displaced ladder being absorbed by the track fit).
- **`checkTest.py`** reports, for each of the three estimators, the response R -- the regression slope of the
  estimate on the injected displacement, R = 1 meaning it sees all of it -- overall and per magnitude, against the
  rms over the non-injected ladders as the floor.
- **`02_record.sh`** no longer forces `useMultiTrackPVConstraintMFT=2`: the test must exercise the same
  trajectory composition as the fit it is meant to explain.
- **`verifyGeom.py`** follows the new `injected.txt` layout; `00_inject.sh` builds the table and the injection.

What the test now decides, given that the fit is demonstrably at its minimum on the ladder TZ (0.97 um rms of
remaining pull over both polarities, Hp/Hu = 0.52) while the panels show 80 um rms of slope: R ~ 1 on all three
estimators would mean the 80 um is a real displacement the fit is not correcting, and the contradiction is in the
fit; R ~ 1 on A and B with Ap far from 1 would mean the with-intercept slope -- the estimator of the residual
managers and of `MFTResid.C`, the one that started this study -- is simply not a measure of the displacement.

### The response test: the chain is sound, and the per-ladder structure is NOT a longitudinal displacement (same day)

The rebuilt test was run on a 1000-TF B0 recording with the injected geometry (`GEOMETRY INJECTION OK`: all 40
ladders moved by exactly the injected dz, 0.00 um transverse, 0.00 um on the other 805 chips).

**Every estimator responds at full strength, linearly from 60 to 300 um.**

| estimator | response R | correlation | at 60 / 150 / 300 um |
|---|---|---|---|
| A, no-intercept residuals | +1.083 +- 0.028 | +0.988 | 1.17 / 1.08 / 1.08 |
| Ap, with-intercept slope (the residual managers' and MFTResid.C's estimator) | +0.926 +- 0.075 | +0.894 | 1.58 / 0.79 / 0.93 |
| B, mille records b/Hp | +0.901 +- 0.021 | +0.990 | 1.00 / 0.88 / 0.90 |

So TGeo -> refit -> residuals -> recorded derivatives all carry a ladder z displacement with no factor lost: no
sign error, no frame error, no missing jacobian, and -- the branch this was meant to test -- the panels' slope
*is* a measure of dz. That branch of the README table is closed.

**The floor is not statistical.** Over the 230 non-injected ladders of the same recording:

| estimator | scatter of the undisplaced ladders | quoted statistical error per ladder |
|---|---|---|
| A | 47.6 um | **1.5 um** |
| Ap | 107.1 um | **8.9 um** |

Both are more than ten sigma, so the per-ladder structure of the real geometry is real, not estimator noise.
(The 107 um of Ap here, on CDBIni plus the injection, matches the 96.5 um measured on the CDBIni managers.)

**And that pair of numbers settles what the structure is not.** The injection shows that a genuine longitudinal
displacement is seen equally by A and by Ap: R = 1.08 and 0.93, a ratio of 1.2 and both consistent with 1. The
real per-ladder structure is seen by Ap at 107.1 um and by A at 47.6 um -- a ratio of **2.25**. Two estimators of
the same quantity, on the same data, with a calibrated response of 1 each, cannot differ by 2.25 if the quantity
they are measuring is that quantity. **The per-ladder structure is therefore not a ladder z displacement.**

This reconciles everything that looked contradictory:
- the fit is right that no ladder motion is left to make (0.97 um rms of remaining pull on TZ over both
  polarities, 0.45 and 0.14 um on TX and TY, Hp/Hu = 0.52 for all three);
- the panels are right that 80-107 um of apparent slope is there, reproducibly, in both polarities;
- applying 79 um rms of ladder TZ between iteration 7 and 8 did not change the apparent slope (regression
  +0.076) because the apparent slope is not made of ladder TZ.
The earlier framing -- "the residual carries dr ~ -dz*g, so the fit should remove it" -- was wrong in its premise.
What the residual carries is a shape in (dr, g) which a straight line with a free intercept fits well (hence the
large Ap) but which the dz direction itself does not describe (hence the small A and the vanishing pull).

What remains is to identify that shape. It is zero-mean per ladder (the statistics-weighted mean slope is
-1.0 um), its intercept and slope are anticorrelated at -0.981, it is proportional to g within a single sensor
(removing each chip's own mean leaves it intact, 79.3 -> 67.8 um rms, correlation +0.965), it is the same in both
field polarities (+0.93), and it is entirely ladder-specific (the common profile over all ladders is flat to
0.2 um). The next measurement is whether it survives the fit's own weighting: `ladderTest/ladweight.C` computes
the per-ladder slope unweighted and weighted by 1/sigma^2 of the unbiased residual, with the mean weight of the
low-g and high-g halves of each ladder, since a bias concentrated where the fit down-weights the points would be
visible to the panels and invisible to the gradient.

### The weighting is not the explanation, and no rotation has been free since iteration 6 (same day)

`ladderTest/ladweight.C` on the solA8V0 B0 debug tree, 269 ladders: the per-ladder slope of dr vs g computed
unweighted (the panels' way) and weighted by 1/sigma^2 of the unbiased residual (the fit's way).

| | mean | rms |
|---|---|---|
| slope, unweighted | -1.47 um | 79.36 um |
| slope, weighted | -0.89 um | 75.50 um |
| correlation | | +0.946 |
| mean weight of the high-g half of a ladder / of its low-g half | 0.891 (rms 0.090) | |

The weighting changes nothing: only 11 % of down-weighting between the low-g and the high-g half of a ladder, and
the slope survives it almost untouched. So the idea that the panels show a trend the fit deliberately
down-weights is dead -- the structure is there in the fit's own metric too.

Putting that next to the response test, the surviving shape has to satisfy all of: proportional to g *within a
single sensor* (removing each chip's own mean leaves it, 79.3 -> 67.8 um, correlation +0.965, so it is not a
per-chip constant either), present in the weighted metric, zero-mean per ladder, and yet carrying no gradient
along the ladder TZ direction (b/Hp = 0.97 um rms over both polarities, with the response to a real TZ calibrated
at ~1). A **tilt of the ladder about an in-plane axis** satisfies every one of them: it gives
dr = alpha * g * (r - r_pivot), which is proportional to g at fixed r -- hence a slope inside each chip, not
removed by subtracting the chip's mean -- varies linearly along the ladder, averages to zero over the ladder if
the pivot is at its centre, and is a different shape from dr = -dz * g, hence orthogonal to the TZ direction and
invisible to its gradient. It is also field-independent, as observed.

And it has been fixed all along. The DOFs of `MFT_RB_iter8.json`:

| level | free |
|---|---|
| MFT (top) | TX TY TZ RX RY |
| halves | TX TY (+ pinChildrenMean TZ, + the TY prior) |
| half-disks | TX TY TZ |
| ladders | TX TY TZ |
| chips | TX TZ |

**No rotation is free anywhere below the top volume.** The half-disk RX/RY were dropped in iteration 6 (they
cannot realise a parent rotation constraint through child translations) and RZ in iteration 7, and no rotation
was ever given to the ladders or the chips. Every iteration of this campaign has been fitting translations only
below level 0, against a residual whose remaining per-ladder shape is what a tilt looks like. The next
configuration to try is the ladder in-plane rotations -- RX and RY in the ladder local frame, whose z is the
normal -- on top of iteration 8.

### Iteration 10: the ladder in-plane rotations (same day)

`MFT_RB_iter10.json` is iteration 8 with two changes, verified to match 1228/1/2/2/10/280/936 volumes:

- **ladders gain RX and RY**, the two in-plane tilt axes of the ladder local frame (whose z is the normal). RZ
  stays fixed: a rotation about the normal is a tangential shear of the chips along the ladder, which the chip
  in-plane DOFs already carry.
- **half-disks gain `pinChildrenMean: ["RX","RY"]`**. Their own rotations remain fixed, so without this no
  equation would be written over the new ladder rotations and their mean per half-disk -- a coherent tilt of all
  the ladders of a disk, a disk rotation in all but name -- would be left free. With the ladders free in rotation
  a parent rotation equation now finds free child DOFs of the same kind and passes the `MinChildrenCoupling` cut,
  which is what makes this pinning possible at all. 20 more equations, 2 per half-disk.

3311 free rigid-body parameters, 2751 + 2 x 280 as expected; ~659 constraint equations against iteration 8's 639
written (14 skipped as empty there). Added to `batSolPede.sh` as `solA10V0`, with `mpSteerV1.txt`
(fullMINRES-QLP), the steering of solA8V0; `solA8pingV2` commented out above it.

The prediction to test: if the per-ladder structure is a differential ladder tilt, the with-intercept slope field
should collapse from ~80 um rms towards its ~9 um statistical error, while the no-intercept estimator and the
replay's b/Hp -- already at ~1 um -- stay where they are, and chi2 should fall by appreciably more than the 560
new parameters would buy by themselves. If instead the slope field survives at 80 um with the fitted ladder
rotations small, the tilt hypothesis is wrong too and what is left is not a rigid motion of a ladder at all.

### Iteration 10 (solA10V0): the data want the freedom, the ladder tilt is the wrong way to give it (same day)

Rank 645/645, 14 equations skipped as empty, 3311 free parameters.

| | iteration 8 | iteration 10 |
|---|---|---|
| Sum(Chi^2) | 55 624 301 | **53 227 056** |
| records rejected | 408 635 | 395 997 |
| chi2/ndf (down-weighted) | -- | 0.853 (0.915) |
| per-ladder with-intercept slope of dr vs g, rms | 83.5 um (err 12.8) | **65.7 um** (err 12.8) |
| the same on B+ | 78.2 um | 69.2 um |
| per-ladder no-intercept estimate, rms | 4.9 um | **11.1 um** |
| panel peak-to-peak of `<dr>`: median / 90 % / max | 4.1 / 11.8 / 31.8 um | 4.8 / 12.0 / 29.2 um |
| ladders above 10 um in dr | 41 / 270 | 45 / 270 |

chi2 fell by 2.40e6 for 560 new parameters -- four thousand units of chi2 per parameter, so the data genuinely
ask for this freedom and it is not noise-fitting -- and 12 638 records that iteration 8 rejected now pass the cut.
But the fitted amplitudes are impossible:

| fitted | rms | max |
|---|---|---|
| ladder RX | **11 986 urad** | 107 880 urad = 6.2 deg |
| ladder RY | 6 413 urad | 49 136 urad |
| ladder TZ | **428 um** (78 um in iteration 8) | 2 532 um |
| half-disk TZ | 220 um (33 um in iteration 8) | 375 um |
| chip TX / TZ | 14.6 / 10.7 um (2.7 / 4.9 in iteration 8) | 101 / 70 um |

and they behave exactly like an unconstrained direction. Split by the number of chips of the ladder:

| chips | ladders | rms RX (urad) | rms RY (urad) | rms TZ (um) |
|---|---|---|---|---|
| 2 | 31 | **30 722** | 13 960 | **725** |
| 3 | 130 | 5 740 | 5 561 | 389 |
| 4 | 96 | 7 008 | 3 194 | 342 |
| 5 | 16 | 7 768 | 3 544 | 426 |

The two-chip ladders, which have almost no lever arm, run five times further than the rest, and
corr(ladder RY, ladder TZ) = **+0.63**: a tilt about the tangential axis is a z gradient along the line of chips
and is only separated from a z offset of the whole ladder by that lever arm. RX is worse still -- it tilts the
ladder about the radial axis, across which a ladder is one chip wide (~1.5 cm) -- and is essentially free.

So the prediction stated before the run failed in its specific form: the slope field did not collapse to its
error (83.5 -> 65.7 um against an error of 12.8), the no-intercept estimator did not stay put but got **worse**
(4.9 -> 11.1 um, which is the shift that appeared in the panels, e.g. h0 d1 lad11 lr2), and the panels' own
figure of merit degraded slightly in dr. What the run does establish is that the residual contains a real
component beyond the translations -- 2.4e6 of chi2 and 12 638 records' worth -- which a ladder tilt can absorb
but only at amplitudes that are not geometry. The next step is therefore not to drop the rotations but to bound
them: a `measurement` prior at the mechanical tolerance, which is the same diagnostic the half TY prior was
(a flat direction is pulled to 0 +- prior; a value still far outside it is driven by the data). A rule carrying
`measurement` may carry no `rigidBody`, so it needs its own rule, as the half TY prior does.

### Iteration 11: the ladder tilts bounded by a prior (same day)

`MFT_RB_iter11.json` is iteration 10 with one rule inserted after the ladder rigid-body rule:

```json
{ "match": "MFT_0/MFT_H_[01]_[01]/MFT_D_[01]_[0-4]_[0-4]/MFT_L_[0-9_]+",
  "measurement": { "RX": [0.0, 0.0002], "RY": [0.0, 0.0002] } }
```

8 rules, matching 1228/1/2/2/10/280/280/936, 3311 free rigid-body parameters as in iteration 10, plus 560
`Measurement` priors in `mp2con.txt`. Added to `batSolPede.sh` as `solA11V0` with `mpSteerV1.txt`.

200 urad is generous for ~3 cm of silicon on a flex and 60 times below what iteration 10 reached, and the prior
does the same job as the 50 um half TY prior of iteration 4: it separates a direction the data drive from one
they do not. Three outcomes and what each means:

- the chi2 gain of 2.40e6 and the drop of the slope field from 83.5 to 65.7 um largely survive, with the tilts
  inside or near the prior and the ladder TZ back near its iteration-8 value of 78 um rms -- the tilt is real,
  and iteration 10 merely lacked a scale for it;
- the tilts sit at many sigma outside the prior with the gain intact -- the data insist on amplitudes that are
  not geometry, so the component is real but is not a ladder rotation, and the tilt is only acting as a flexible
  nuisance direction;
- the gain evaporates and the fit returns to iteration 8 -- iteration 10's 2.4e6 was the null direction being
  exploited, and the residual component is not a rigid motion of a ladder at all.

The quantities to compare are the ones already tabulated for iterations 8 and 10: Sum(Chi^2), the rejected
records, the rms of the per-ladder with-intercept slope **and of the no-intercept estimate** (the latter is what
caught iteration 10's regression, 4.9 -> 11.1 um), the panel peak-to-peak of `<dr>`, and the fitted rms of the
ladder RX, RY and TZ split by the number of chips of the ladder.

### Iteration 11 measured: the ladder tilt is a nuisance direction, and the study is handed over (same day)

Of the three outcomes written down above, the **second** one happened. `solA11V0`: Sum(Chi^2) 53,529,668
against 53,227,056 for iteration 10 and 55,624,301 for iteration 8, so 87 % of iteration 10's gain survives
the prior with the same 3311 free parameters; 396,375 records rejected. The with-intercept slope field stays
down, 67.5 um (B0) / 66.0 (B+) against 83.5 / 78.2 at iteration 8, and the prior kept the no-intercept
estimator from the regression iteration 10 showed, 11.1 -> 5.8 um. But the fitted tilts are **16 to 21 sigma
outside the 200 urad prior** (ladder RX rms 3202 urad, RY 4173 urad), the ladder TZ is still 254 um rms
against the 78 um of iteration 8, and the residual panels are unchanged: per-ladder peak-to-peak of `<dr>`
median 4.7 / 90 % 12.0 / max 29.7 um against 4.1 / 11.5 / 31.8 at iteration 8, with 44 ladders above 10 um
against 42. The amplitudes also scale the way a near-degenerate direction scales and not the way a physical
tilt would: split by chip count, the 2-chip ladders reach 3859 urad in RX where the 5-chip ladders reach 2694,
and before the prior it was 30,238 against 7,768.

A 3200 urad tilt over a 3 cm ladder is 50 um of silicon excursion, which is not a ladder. **The ladder
in-plane rotation absorbs chi2 without describing the residual structure; it should not be freed again
without a shape model behind it, and iteration 8 remains the best conditioned solution.**

One new measurement was made while collecting the comparison, and it is the only lead that survived: the
per-ladder slope has **no correlation with any ladder geometric variable** (face sign +0.055, mean radius
-0.037, `|z|` -0.103, chip count -0.126, `cos(phi)` -0.009, `sin(phi)` -0.053) **but a strong disk
dependence**, in both iterations: slope rms per disk 78.4 / 41.8 / 41.0 / 60.8 / 133.7 um at iteration 8 and
77.1 / 36.3 / 35.7 / 43.1 / 103.4 at iteration 11. The ordering `4 > 0 > 3 > 1 ~ 2` is the ordering of
distance from the middle of the track, not of anything geometric, and disks 0 and 4 are the only two at
which the unbiased residual comes from extrapolation rather than interpolation. That points at the lever arm
of the unbiased residual against the fitted track slope -- i.e. against `g` itself -- rather than at the
geometry, and it would explain why pede, which fits the in-fit residuals, sees no pressure at all on the
DOFs that would remove the pattern.

The same measurement on the `Pre` residuals is inconclusive by construction (slope rms 269.5 um with a mean
error of 70.3, so a structure-to-error ratio of 3.8 against 5.3 on `Unb`): `dPre` is taken against the GBL
seed and is dominated by the seed's own extrapolation error. The clean version of that test uses `dFit`.

The study is at a deadlock and has been handed over in [MFT_tgLambda_handover.md](MFT_tgLambda_handover.md),
which collects the six established facts with the macro behind each, the nine hypotheses that have been
tested and killed (so none is retried), the iteration 8 / 10 / 11 comparison, the two leads that are still
open with the concrete tests for each, and the map of the working area including the two ladder-numbering and
face-sign traps that produced wrong tables more than once in this campaign.

### The in-chip gradient is a rotation about the sensor normal, a DOF never freed (same day, correcting F1 of the handover)

The inference drawn from `ladinchip.C` -- "a gradient of dr inside one sensor cannot be produced by any rigid-body
DOF" -- holds for translations only. A rotation of a chip about its normal displaces a point by alpha x (distance from
the chip centre), i.e. it is a gradient across the sensor with zero chip mean, in both dr and r dphi (their shares set
by the azimuth of the ladder). The coordinate along the ladder maps onto g = 1/|tg lambda|, hence the trend vs g. That
DOF (ladder RZ, chip RY in the permuted `SensorMFT` frame) was fixed in all 11 iterations; iteration 10 kept it fixed
on the argument that the chip in-plane translations carry it, which is true of the chip-to-chip part only. The ladder
RX, RY freed in iterations 10/11 are the out-of-plane tilts (not "in-plane rotations"): they act through dz * g with
g ~ 0.1-0.2, are weakly measured, and ran to mrad as a nuisance direction.

Measured on the debug trees (`ladderTest/chipaff.C`: per chip, joint LSQ of the unbiased (dX, dY) to T + alpha (-v, u),
optionally + (dz + tu u + tv v) g (cos phi_trk, sin phi_trk); u, v from the chip centre; chips with > 3000 points):

| | iteration 8 | iteration 11 |
|---|---|---|
| alpha rms (6-par fit), median error | 714 urad, 44 | 710 urad, 44 |
| chips with abs(alpha) > 5 sigma | 70 % | 69 % |
| correlation B0 vs B+ (566 chips) | +0.978 | +0.981 |
| rms of the ladder means / rms within a ladder | 641 / 269 urad | 640 / 270 urad |

Per disk 0..4 (iteration 8): 991, 572, 643, 425, 792 urad. 700 urad over the +-1.5 cm of a chip is +-10 um, the
amplitude of the panels. Subtracting the per-chip T + alpha alone (3-par fit, alpha rms 833 urad, error 31;
`ladderTest/ladrot.C`, solA8V0 B0, 244 ladders) takes the per-ladder slope vs g from 74.9 to 29.4 um rms in dr and from
69.1 to 36.0 um in r dphi, against a statistical error of ~13 um. The remainder of the 6-par fit (dz 154 um rms, tilts
~5 mrad at 0.4-0.6 mrad error) is mutually correlated with T inside one chip and is not to be read as physical before
the rotation is fitted. Next configuration: iteration 8 plus the rotation about the normal, see the handover.

### Iteration 12: the chip rotation about its normal, and the constraints it needs (same day)

`MFT_RB_iter12.json` is iteration 8 with a single change: the chips gain **RY** (the normal of the permuted `SensorMFT`
frame) next to TX, TZ. 3687 free rigid-body parameters, 2751 + 936. No constraint had to be added, checked on the
steering files generated with `--output MilleSteer` rather than argued:

- the mode equations are summed over every free DOF of the flagged volumes (`collectProjectedModeTerms`), so the new
  DOF enters them without any change of the rules: all 936 chip RY appear in the two `curl` group equations of the
  halves (468 each, equal magnitude, sign following the face) and in `twist`, and in the elliptical, harmonic and
  radial/tangential polar ones; the purely radial or longitudinal fields (`radialScaling`, `zScaling`,
  `longitudinalPolar`, `globalTilt`) have no rotation about the normal and get none;
- the only data-null direction the DOF opens is the rotation of a half about the beam (the tracks stay within one
  half), which is exactly what the per-half `curl` equation closes. A common rotation of the chips of one ladder or of
  one half-disk is measured by the tracks crossing the other disks, so the ladder and half-disk RZ stay fixed and
  unpinned on purpose;
- the equation count is unchanged, 639 `Constraint` + 2 `Measurement` rows as in iteration 8, and the constraint
  matrix keeps full rank (639/639; smallest normalised singular value 2.6e-3 in both);
- the 280 ladder TX and TY mean equations now carry the chip RY through the lever arm of each chip origin about the
  ladder origin (the transported jacobian). This is the correct form: a common rotation of the chips about the ladder
  origin satisfies it identically.

Not new with this iteration: `twist` is constrained globally only, not per half.

### Iteration 12 (solA12V0): are the large corrections constrained, and what the remaining panels are (same day)

Sum(Chi^2) 49.77e6 (iteration 8: 55.62e6). The residual per-chip rotation about the normal fell from 714 to 333 urad
rms (`chipaff.C` on the solA12V0 trees). Fitted values: ladder TX/TY/TZ 15/53/97 um rms, chip TX/TZ 58/11 um, chip RY
1.25 mrad. Four checks of whether these are constrained (outputs in `/data1/mftAlg/ladderTest/split12`):

- **single-parameter errors** (`o2-barrel-mille-replay`, both polarities, 1/sqrt(Hp)): median 0.05 um on a ladder TX/TY,
  0.38 um on its TZ, 0.1 um on a chip TX/TZ, 11 urad on a chip RY; Hp/Hu ~ 0.5. The exceptions are populated by a few
  hundred records only: `MFT_L_0_0_11_11` (930 records; TY 320 um, TZ 482 um, chip RY 21.8 mrad at 279 records),
  `MFT_L_1_0_11_11`, `MFT_L_1_0_1_1`. `entries 25` lets them through.
- **even vs odd binaries** (two pede fits, same steering): rms difference 0.9 / 2.3 / 8.6 um on the ladder TX/TY/TZ,
  2.1 / 0.5 um on the chip TX/TZ, 51 urad on the chip RY; correlation >= 0.996 everywhere. That is 5-13 times the
  single-parameter error, i.e. there are correlated combinations, but nothing is noise-driven at the 100 um level.
- **B0 only vs B+ only**: 7.2 / 11.4 / 31.1 um on the ladder TX/TY/TZ, 11.2 / 3.5 um on the chip TX/TZ, 272 urad on
  the chip RY; correlation 0.95-0.98 (0.88 for the ladder TX), and the known level-0 TZ tension of 292 um. The large
  corrections are reproduced by the two samples; a 10-30 % part of them depends on the sample.
- **eigenvalues** of the constrained matrix (`method diagonalization`, 2948 of them): 2.3e12 down to 1.9e5, i.e. the
  weakest direction has a statistical error of 23 um (norm over all its parameters). No null direction is left.

`weakModes.json`: the constrained modes have A = 0 as imposed; the fitted amplitudes B are not usable for the MFT
(conditioning 3e-17, errors larger than the values).

The remaining panels (their axis unit is 1e-3 cm, the patterns are 2-5 um):

- the zigzag of dr vs g (h1 d2 lad21) is an in-chip slope with the chip mean absorbed by the chip TX: a per-chip
  offset along the normal. The residual fit gives -413 / +307 / +209 um (+-10) for its three chips, the same in B+,
  and the same pattern on the neighbouring lad8 and lad9. Allowing an in-plane strain of the chip instead does not take
  it (the vertex spread separates slope from position; correlation of the two dz estimates +0.95). Over all chips the
  residual dz is 146 um rms at 16 um error, unchanged from iteration 8 (154), and the tilts 4.1-4.4 mrad at 0.4-0.6.
  The chip normal (TY) is the next DOF; a 0.7 mm step between adjacent chips of a ladder is mechanically hard to
  accept and is to be checked on the result.
- the B0/B+ offset of r dphi (h1 d3 lad0, lad1): over 262 ladders the B0 - B+ difference of the ladder mean is 0.82 um
  rms in r dphi and 0.44 um in dr, 1.1 um on disk 4, up to 4-5 um on the edge ladders with ~4000 points; the charge
  split at B+ is 0.70 um rms. It is the compromise of one geometry between two samples, not a geometry term.
- h1 d0 lad0 and h1 d2 lad25 are edge ladders with 3000-6000 points per sample.

The 10 weakest eigenvectors (`split12/pedeDiag/millepede.eve`, errors 10-23 um) are each 96-97 % ladder TZ of a few
ladders at the edge of the acceptance (`MFT_L_[01]_0_11_11`, `MFT_L_1_0_12_12`, `MFT_L_[01]_3_15_15`,
`MFT_L_[01]_4_{15,16,32,33}`): local, poorly populated directions, not a collective deformation.

### Iteration 13: the chip normal, with priors (same day)

`MFT_RB_iter13.json` is iteration 12 plus the chip **TY** (the normal), motivated by the residual per-chip offset along
the normal of the entry above, and four priors, each in its own `measurement` rule:

| DOF | prior | reason |
|---|---|---|
| ladder TZ | 200 um | the weakest eigen-directions of iteration 12 are single edge-ladder TZ; 10-600 times looser than the data elsewhere |
| chip TX, TZ | 50 um | a chip TX and its TY differ only through the spread of g inside the chip (the chip mean of a normal offset dz is the radial shift dz g), which is how the chip TX reached 58 um rms in iteration 12; the prior makes the fit prefer the normal where the data cannot tell |
| chip TY | 300 um | measured ~10 times worse than the in-plane pair; also the diagnostic: a value far outside is data-driven |
| chip RY | 2 mrad | matters only for the chips with a few hundred records |

Steering generated and checked: 4623 free parameters (3687 + 936), 919 constraints (iteration 12's 639 plus the 280
ladder TZ mean equations over the chips' TY, now written automatically) of full rank, 4026 `Measurement` rows (4 x 936
+ 280 + the 2 half TY). The chip TY enter `zScaling`, the four `longitudinalPolar` and the `globalTilt` group
equations. `mpSteerV2.txt` is `mpSteerV1.txt` with `entries 1000` instead of 25, so that the volumes with a few hundred
records (`MFT_L_0_0_11_11` and its chips) are not fitted at all: a prior does not help against a chip whose few tracks
ask for 21.8 mrad at 144 urad error.

### The chip TY prior tightened to 10 um; the residual "dz" is not chip-coherent with anything (same day)

Objection (R.S.): chips are glued on the ladder, their offset along the normal is the glue thickness, ~10 um, so a
300 um prior is far too loose. Checked what the residual per-chip dz of solA12V0 (146 um rms, 16 um error, B0/B+
correlation +0.957) looks like geometrically (`aff_12_B0.txt` + `chip_ref.txt`):

- about the ladder mean it is 102 um rms; about a straight line along the ladder (171 ladders with >= 3 chips, i.e. a
  ladder tilt, 3.4 mrad rms) still 115 um; adjacent chips differ by 158 um rms, 38 % by more than 100 um;
- a plane or a quadratic surface per half-disk face removes almost nothing (e.g. h1 d2: 161 -> 153 -> 128 um);
- no dependence on the position of the chip along the ladder.

So it is a chip-to-chip scatter with no ladder or disk coherence, which no gluing produces. It is statistically real
but is not credible as a z offset. The lever explains why it need not be one: for tracks from one vertex point a
normal offset is exactly a radial shift dz*g, and only the spread of the vertex z (g varies by ~10 % at a fixed point
of the chip) separates them, so 100 um of "dz" is a 1-2 um in-plane effect correlated with the vertex z.
`MFT_RB_iter13.json` now has the chip TY prior at 10 um, as a diagnostic only (data error ~1.3 um: it cannot hold
100 um back); `MFT_RB_iter13b.json` is the same with the chip TY fixed, i.e. iteration 12 plus the other priors.

### Iterations 13 and 13b measured; what the `Pre` residuals show (same day)

Both were run with `mpSteerV1.txt` (`entries 25`), not V2. solA13bV0 is solA12V0 to within noise (chi2 49.768e6 vs
49.766e6, every metric below identical): the priors on DOFs the data hold do nothing, as intended.

| | iteration 12 / 13b | iteration 13 (chip TY free, 10 um prior) |
|---|---|---|
| Sum(Chi^2) | 49.77e6 | 49.45e6 (-0.31e6 for 905 parameters) |
| per-ladder slope vs g, dr / r dphi (B0) | 30.5 / 31.6 um | 27.0 / 31.2 um |
| residual per-chip fit: alpha / dz | 333 urad / 146 um | 331 urad / 138 um |
| ladder mean residual rms, B0 - B+ rms (r dphi) | 0.68, 0.82 um | 0.66, 0.80 um |
| ladder TZ rms | 95 um | 63 um (correlation with 13b 0.67, rms change 70 um) |
| level-0 TZ, half TY | 586 um, 10 um | 658 um, 24 um |
| chip TY rms | - | 58 um; 71 % beyond the 10 um prior, 34 % beyond 30 um |

Iteration 13 is the better fit, by a small margin in the residuals. Its stability (outputs in `ladderTest/split13`):
even vs odd binaries differ by 4.3 um rms on the chip TY (correlation 0.996), 8.8 um on the ladder TZ, the rest as in
iteration 12; B0 only vs B+ only by 12.9 um on the chip TY (correlation 0.967), 30.8 um on the ladder TZ (0.88, was
0.95), 249 um on the level-0 TZ. The smallest eigenvalue is 1.8e5 (23 um), as before: no new weak direction. So the
chip TY is statistically stable and reproduced by both polarities, and yet it is not a geometry one can believe: it
is 60 um of chip-to-chip scatter with no ladder shape (about a straight line along the ladder still 60 um, about a
parabola 44 um, adjacent chips differ by 87 um rms), it correlates only +-0.3 with the dz asked by the residual trees
of iteration 12, and it leaves that dz at 138 um. The replay on solA13V0 shows the fixed chip tilts asking for 1.8 and
3.2 mrad rms at 90 and 184 urad error. The chip out-of-plane sector absorbs a reproducible effect that is not a rigid
placement of glued chips.

**`Pre` residuals.** They are taken wrt the GBL seed, and for a track attached to a vertex the seed is the KF state
updated with the ITS vertex (`vtxMultiTrackRefCovScale` = 1e-2), i.e. a line forced through the vertex. `predisk.C`
(mean dr per MFT layer 0..9, by track class):

| | tracks w/o vertex | composed (PV) tracks, B0 | composed (PV) tracks, B+ |
|---|---|---|---|
| CDBIni | 0.1 .. 8.8 um | -25 .. -29 um, flat | -32 .. -57 um |
| solA13V0 (= solA12V0) | 0.1 .. 1.6 um | -0.4 rising to +22 um on layers 6-9 | -11 um, flat |

The MFT-internal `Pre` residuals improve everywhere. What looks worse on the first page is the vertex-anchored class:
its share of the accepted tracks went from 10 % (CDBIni) to 36 % (more tracks pass `MFTMaxDCAPV`), its rms is
115-210 um against 10-130 um, and its mean is not zero. The B0 / B+ spread on the last two disks is entirely this
class: +22 um against -11 um. A flat dr is a longitudinal offset between the vertex and the MFT (dr = dz g, ~90 um for
-11 um), a dr growing with the layer a different slope of the seed, and the two polarities sit on opposite sides: it
is the level-0 TZ tension (249-292 um between the B0-only and B+-only fits), which the combined fit splits. It is not
introduced by iteration 12 or 13 and is not a chip- or ladder-level effect.

### `MFTResid.C` gets a track-class selection; the B0/B+ longitudinal tension is not the imposed B=0 momentum (same day)

`MFTResid(..., trkSel)`: 0 all tracks, 1 only those with a vertex point, 2 only those without (see DebugInfo.md);
`mkMFTResid.sh` takes `ALGTrkSel` and adds `Vtx` / `NoVtx` to the names. On solA13V0 vs CDBIni the `PreNoVtx` first page
shows the aligned per-chip and per-ladder means collapsed into the central bins for both polarities, the reference
much wider; the `PreVtx` one holds all of the B0 / B+ displacement.

Question (R.S.): the B+ data with P > 1 GeV have <pT> ~ 0.65 GeV, `meanPtB0MFT` is 0.45; can that be the B0 / B+
tension? Measured on the `mftdca` tree (KF refit over the MFT clusters alone, no vertex bias; dcaR = dca projected on
the track azimuth, a longitudinal vertex-to-MFT offset dz gives dcaR = dz g; `dcapt.C`, `dcavz.C`, `stiff.C`):

- the tension is in the data before any alignment: dz = 457 (B0) vs 724 um (B+) in CDBIni, -98 vs +151 um in solA13V0,
  i.e. 266 and 249 um, the same as between the B0-only and B+-only fits (249-292 um);
- it does not come from the soft tracks: at B+ dz is 76-120 um below pT 0.4 and 170-190 um above, so the stiffest B+
  tracks, straight like the B0 ones, are the farthest from B0;
- the assumed stiffness does not move the B0 extrapolation: the unweighted straight line through the clusters (infinite
  momentum) and the KF state with the imposed 0.45 GeV differ at z = 0 by 0.6 um radially, 0.9 um in dz, in solA13V0.
  In CDBIni they differ by 95 um, because there the clusters of a track are not on a line; in an internally aligned MFT
  the weights no longer bias the mean. Also, the B0 sample has no momentum cut, so its mean pT is below the 0.65 of B+.

So 0.45 -> 0.65 would change the B0 answer at the micron level: regenerating the mille data for it is not worth it.
The tension is a constant offset: it is the same 210-300 um in every bin of the vertex z, in both geometries. That is
either a real displacement of the MFT wrt the ITS along z when the field is on (the B0-only and B+-only fits also
differ by 16-21 um in the level-0 TX, TY and 72 urad in RY), or a field-dependent bias of the ITS vertex z.

A second, separate structure: dz rises with the vertex z by 30-39 um/cm, in both polarities and both geometries
(solA13V0 B0: -340 um at z_v < -6 cm to +258 um at z_v > 6 cm). That is a 0.3-0.4 % mismatch between the radial slope
of the MFT tracks and the ITS vertex z, i.e. the `zScaling` that came out at -2.4 mm when left free in iteration 5 and
is pinned to zero by its mode equation since iteration 6. With a vertex spread of +-10 cm it is measured by the data,
not a null direction; what the data cannot say is whether it belongs to the MFT z positions, to an MFT radial scale or
to the z scale of the ITS vertex.

### Correction: the B0 / B+ tension is a constant radial offset at the vertex, not a longitudinal one, and not a z scale (same day)

The "dz" numbers of the entry above were obtained without an intercept (sum(dcaR g) / sum(g g)), the estimator the
handover warns about. With the intercept free, dcaR = a + b g on the `mftdca` pairs (`dcareg.C`, solA13V0; the same
pattern in CDBIni):

| | a (independent of the slope) | b = dz |
|---|---|---|
| B0 | -38.8 +- 1.3 um | 191.5 +- 10.6 um |
| B+ | -2.8 +- 1.3 um | 178.1 +- 10.8 um |

The longitudinal term is the same for the two polarities. What differs is a radial offset that does not depend on the
track slope: in four bins of g from 0.065 to 0.17 the B0 - B+ difference of the mean dcaR is -37, -34, -31, -34 um (a
longitudinal offset would grow by a factor 2.6 over them). It is a shift of the core, not a tail (medians -20.1 vs
+17.2 um, means -16.5 vs +17.3), it is absent at B+ in every pT bin (a between -12 and +9 um above 0.15 GeV), so it is
not what the P > 1 GeV cut removes, and it is the same in CDBIni (a = -40 vs 0 um), so the alignment neither made nor
removed it. The 249-292 um of level-0 TZ between the B0-only and B+-only fits is this offset translated by the only
DOF available: 34 um / <g> = 0.12 gives 280 um.

The z scale is also much smaller than quoted: with dcaR = a + b g + c g z_v + d z_v the genuine scale term is
c = (1.6 +- 0.2)e-3 at B0 and (0.5 +- 0.2)e-3 at B+ ((1.0 +- 0.3)e-3 for B+ above 0.6 GeV); most of the rise with z_v
is d = 3.6 (B0) and 5.4 (B+) um/cm, a radial offset proportional to z_v that does not scale with the slope either.
A z scaling moves dcaR by eps z_v g, identically for the two polarities, whose vertex distributions are the same
(<z_v> -0.56 and -0.64 cm): it cannot act on the B0 / B+ difference. Nor can any other geometry DOF, the difference
being between two samples seen by one geometry; the mode with this signature, `radialPolar_r0t0` (Delta r = const), is
pinned and would only move the compromise. Also seen: a mean tangential dca rising with g to 42 (B0) and 31 um (B+) in
the outer g bin, common to both polarities, the signature of a twist.

The mode equations are hard constraints only (`Constraint`); a prior on a mode amplitude would need a `Measurement`
variant of `writeModeEquation`, which does not exist.

### The B0 / B+ tension is not in the track fit: it is a rigid Y offset of each MFT half wrt the ITS vertex (same day)

**Track fit excluded** (`chord.C`): for every accepted track matched to its retained `mftdca` vertex (by `tfCounter` and
track index), the transverse distance c_i of each cluster from the ITS vertex is fitted, unweighted, as c = a + t L
against L = |z_i - z_v|. For a straight line as for a helix from the vertex c = t L, so `a` is the radial offset at the
vertex with no track model, no momentum and no weights, identically at B = 0 and B != 0. solA13V0: <a> = -15.8 um at B0
and +21.6 um at B+, against -16.5 and +16.7 um for the dca of the KF; regressed on g, a0 = -37.0 (B0) and -5.6 um (B+)
with dz = 181 and 235 um. The offset is in the clusters and the vertex, not in the fit. It sits in the well fitted
tracks (KF chi2/ndf < 1.5: 79 % of the B0 tracks, a0 = -41 um), not in a soft or badly fitted tail.

**Not the same in the two transverse dimensions** (`halfxy.C`, mean dca of the tracks of each half to their vertex):

| | bottom half: dcaX, dcaY | top half: dcaX, dcaY |
|---|---|---|
| solA13V0 B0 | +2.1, +21.1 um | -5.9, -1.6 um |
| solA13V0 B+ | +3.6, -31.9 um | +3.5, +22.8 um |
| B0 - B+ | -1.5, **+53.0** | -9.4, **-24.4** |
| CDBIni B0 - B+ | -15.4, **+53.1** | -2.8, **-18.2** |

(errors 0.7-0.8 um each). The difference is in Y only, of opposite sign in the two halves, the same before and after
the alignment. It does not depend on the slope (bottom: +55.7 um for g < 0.11, +51.0 um above; top: -27.4 and -22.2)
nor on the vertex z (the slopes vs z_v agree to 0.3 um/cm between the polarities). That is the signature of a rigid
translation along Y of each half between the two samples: the half gap differs by ~78 um and the common Y by ~14 um.
The "constant radial offset" of the previous entry is its azimuthal average, and the 249-292 um of level-0 TZ its
translation by a fit whose half TY carries a 50 um prior and one value for both samples.

### Is the B0 / B+ offset a collective Y movement of the two MFT halves? Mostly, but not only (same day)

Tested on solA13V0 with the unweighted free-line intercept (ax, ay) of the MFT clusters at the retained ITS vertex,
B0 - B+ (`halfrigid.C`, `halfphi.C`, `halfphiq.C` in `/data1/mftAlg/ladderTest`).

**Each half moves as one body along z.** The mean y residual of every layer to the line through the vertex follows the
prediction for one shift of all the clusters of the half (dY x <1 - L_i sum(L)/sum(L^2)>) to 0.6 um rms in the bottom
(dY = +48.6 um; observed +12.8 ... -12.5 um from layer 0 to 9) and 0.7 um in the top (dY = -20.5 um; -5.6 ... +5.1 um):
no disk-dependent term.

**A Y translation per half is the leading term, not the whole.** In 16 azimuth bins (errors 3-6 um per bin), a
(TX, TY) per half gives TX, TY = -11.1, -22.7 um (top) and +6.9, +51.7 um (bottom) with chi2/ndf = 154/14 and 161/14,
12.9 and 14.1 um rms left. An in-plane rotation of the half cannot be the rest: any linear map keeping the vertex
(rotation about the beam, tilt) maps lines through the vertex to lines through it and leaves the intercept unchanged;
only a translation does. Adding a term -TZ x (dx/dz, dy/dz) lowers chi2/ndf to 100/13 and 97/13 with the same TZ in
both halves, -116 +- 16 and -128 +- 16 um, i.e. a radial component of ~13 um at the mean slope (it is what makes dX
differ between the x < 0 and x > 0 sides, -15 um in both halves), and TY becomes -13.2 (top) and +41.2 um (bottom):
a common Y of +14 um and a relative Y of the halves of 54 um instead of the 74 um of the fit without TZ. The slope range
is too narrow to tell a true dz from a slope-independent radial offset (the g scan of the earlier entry favours the latter).

**Caveat of the straight-chord estimate at B+.** Per charge the intercept is +-400 um, azimuthal (the sagitta of the
helix); B0 - B+ relies on its cancellation between 91830 positive and 94053 negative tracks. With the two charges
averaged with equal weights the result holds: TX, TY, TZ = -11.4, -8.8, -139 um (top) and +5.5, +36.7, -153 um
(bottom), chi2/ndf 134/13 and 112/13, 9.0 and 8.5 um rms left. The remainder is mostly azimuthal (dY rising with x,
dX of the sign of -y, the same in both halves, which is also the TX of opposite sign of the two halves): the positive
and negative intercepts do not have the same magnitude (e.g. -364 vs +395 um), so their half-sum is not a geometry
term and no twist should be read from it. The TY and the radial term, even in the charge, are not affected.

Being even in the charge it is not a curvature effect, and being of opposite sign in the two halves for tracks sharing
the same vertices it is not an ITS vertex bias (which can only make the common +14 um).

### 2026-12-13: why the common b ~ 185 um of dcaR = a + b g is left by the alignment

b is not a tension (191.5 vs 178.1 um) and not a longitudinal offset the fit failed to remove: it is where the level-0
TZ has to sit given the constant term a. The TZ derivative of the radial DCA is g, and no free DOF has a constant radial
derivative (`radialPolar_r0t0` is pinned), so the normal equation of TZ zeroes the moment sum(w g dcaR) of the combined
sample, i.e. the no-intercept estimator, not the slope b. With <g> ~ 0.115 and <g^2> ~ 0.0145 that moment is
a<g> + b<g^2> = -1.7 um (B0) and +2.3 um (B+), of opposite sign, cancelling to ~1 um in the sum weighted by the track
numbers: the negative constant offset of B0 is balanced by a positive b common to both samples, b ~ -<a><g>/<g^2>
(-26 um weighted mean of a gives ~ 200 um). The same numbers give the level-0 TZ of the split fits: B+ alone would move
by ~ -160 um to zero its moment and B0 alone by ~ +120 um, the 249-292 um seen between them. (Estimate from the
regression numbers, <g^2> not recomputed; pede weights differ from the unweighted regression.)

### 2026-12-13: solA13bV0BP (iteration 13b, pede on the old B+ data only) against solA13bV0 (B0 + B+)

Material in `/data1/mftAlg/ladderTest/split13bBP` (`cmpsol.py`, `proj.py`, `dcareg3.C`, `laysag.C`, `pedeDiag`, `pedeDiagAll`).

**Parameters.** Level 0: TZ -680 against -586 um, RY +254 against +199 urad, TX +11 against -10 um, TY +9 against 0 um;
half TX -+23 against -+41 um, TY -+7 against -+10 um. Below: rms difference 2.9/1.2/6.0 um (half-disk TX/TY/TZ),
6.4/11.8/22.4 um (ladder), 11.7/3.1 um and 322 urad (chip TX/TZ/RY), correlations 0.96-0.99 (0.90 ladder TX); the
largest differences are the known low-statistics ladders (`MFT_L_0_0_11_11`, `MFT_L_1_0_11_11`, `MFT_L_1_0_12_12`).
`weakModes.json`: the constraint projections are 0 in both, the fitted amplitudes agree within their errors.

**Eigen-spectrum** (pede diagonalization, 13b steering): the ten weakest directions of the B+-only matrix have errors
34.9 ... 15.6 um against 22.8 ... 10.2 um with all the data, the ratio ~1.5 of the square root of the record numbers
(1.32M against 2.91M), and are the same TZ of single ladders at the edge of the acceptance. No collective direction
enters the weakest ten when B0 is dropped. pede writes only the 10 weakest and 6 strongest eigenvectors, so the rest of
the spectrum is not compared.

**Vertex offset** (`dcareg3.C`, retained pairs passing the DCA cut, weighted with chi2/dca^2). B+: <dcaR> 13.7 -> 0.7 um
and the no-intercept dz 155 -> 30 um (1.8 and 38 um on the independent BPlusBis sample); B0: -24.8 -> -34.3 um. The
intercept-free decomposition a + b g keeps a negative a and a positive b also for B+ alone (a = -18, b = +191 um
weighted; -11.6, +162 unweighted): the estimate of the previous entry that b would vanish in a B+-only fit was wrong, pede
zeroes the weighted moment, and a radial shape that is not a rigid motion remains.

**Residuals.** Per-ladder mean unbiased residual, rms over the ladders (rdphi, dr): B+ 0.78, 0.51 um against 0.74, 0.52
(BPlusBis: 0.63, 0.39), i.e. unchanged; B0 1.84, 1.99 um against 0.71, 0.44 (B0Bis: 1.83, 1.95, correlation 0.98 with
B0). The B+ difference between the charges is the same in the two geometries (ladder rms of q+ - q- 0.95 against
0.92 um in rdphi). What the B0 tracks see in the B+-only geometry is, in the bottom half, an arc along z of the mean
azimuthal residual: -13, -15, -3, +1, +10, +7, +10, +6, -9, -21 urad from layer 0 to 9 (-0.5 ... +0.8 ... -1.9 um),
against +-3 urad in the combined geometry; no clear arc in the top half, where dr reaches +1.0 um on layer 6. This is
a shape the free curvature of the B+ tracks absorbs, so the B+ residuals cannot show it in either geometry. It is not a
flat direction of the matrix (see above) and the B0-only / B+-only split of iteration 13 already differed by 3-8
times the even/odd one, so it is a systematic difference between the samples rather than noise of a weak mode; which
of the two geometries is right for it is not decided by the residuals.

## 2026-12-14: four iteration-13 fits on the larger samples, for use on B+ -- B+ alone (13bV1BP) is chosen, B0 without vertex is not yet clean

Four pede solutions on the Bis samples (larger statistics; the old samples were used only for the debug residuals,
so every check below is out-of-sample): `solA13bV1BP` (13b, BPlusBis with vertex), `solA13bV1BPB0NV` (13b, BPlusBis with
vertex + B0Bis without vertex, `MFTMaxDCAPV=0`; this sample was also converted with `minMFTClsTrack=7` against the
default 5), `solA13bV1BPB0` (13b, both with vertex) and `solA13V1BPB0` (13, both with vertex). Material in
`/data1/mftAlg/ladderTest/eval13V1` (`run.sh`, `qsum.py`, `halfdca.C`, plus the macros of the previous entry).

**pede.** Records 38.3M / 61.4M / 68.6M / 68.6M, rejected 3.0 / 5.9 / 8.6 / 8.5 % (the B0 part alone: 10.7 % without
vertex, 15.6 % with), chi2/ndf 0.57 / 0.67 / 0.76 / 0.76. All constraints (625, 898 for iteration 13) full rank.
`weakModes.json`: constraint projections ~0 in all four; amplitudes agree within errors, except that the NV fit flips
`tangentialHarmonic2_sin` (+9.6 -> -13.9 um, error ~4.5) and the relative half TY (-+7.4 -> +-10.8 um).

**Stability.** 13bV1BP reproduces 13bV0BP (old B+ data, 29 times fewer records) to 0.9/0.4/2.1 um (half-disk
TX/TY/TZ), 2.1/4.2/12 um (ladder) and 4.9/1.1 um, 138 urad (chip TX/TZ/RY). Adding B0 moves the solution along the
weakest eigenvectors of the B+-only matrix (single edge-ladder TZ in disk 0: `MFT_L_0_0_11_11`, `MFT_L_1_0_11_11`,
`MFT_L_1_0_12_12`): by up to 150 um with vertex and by 255-325 um without it, against weakest errors of ~6.5 um expected
at this statistics (35 um at 1.3M records, scaled with the square root; not recomputed, a diagonalization costs a
7-9 h pede run). The NV fit has the largest internal changes (ladder TZ 36 um, chip RY 622 urad rms) and puts
`MFT_L_0_0_11_11` at TY = 477 um. Adding data cannot weaken a direction; this is the B0-without-vertex sample pulling
the weakest directions.

**B+ vertex** (debug `mftdca`, weighted with chi2/dca^2, per half split by track azimuth). <dcaR> 0.1 (BP), -1.7 (NV),
10.2 (BPB0), 11.0 um (13 BPB0). Per half (dcaX, dcaY), bottom | top: BP (+18.4, -1.4) | (+4.1, -3.8); NV (+10.3, +0.3) |
(-2.2, -6.0); BPB0 (+7.8, -17.3) | (+2.8, +7.6); 13 BPB0 (+8.1, -17.2) | (+2.0, +6.4). The fits with B0 at the vertex
keep the Y tension of the halves. The +18 um bottom dcaX of the B+-only fit is also there in-sample (13bV0BP on its own
data: +17.9) and is the same on the old and Bis runs: it is not a run difference but a direction B+ does not fix. A
tangential offset at the vertex is absorbed by the free curvature of the B+ tracks in the composed fit; the straight B0
tracks fix it, but only through the vertex.

**Residuals** (per-ladder mean unbiased residual, rms over ladders, rdphi / dr). One ladder dominates the rms
(`MFT_L_0_0_11_11`, 9-12 um rdphi in every fit; dr on B+ -4.0 um in BP, -10.8 um in NV); without it and
`MFT_L_1_3_15_15`: B+ 0.57/0.37 (BP), 0.58/0.42 (NV), 0.57/0.41 (BPB0), 0.56/0.48 (13 BPB0); B0 1.84/2.04, 1.06/0.45,
0.83/0.42, 0.80/0.49. The statistical part is 0.17-0.20 um. The B0 bottom-half arc of the B+-only geometry (-22 ...
+10 urad) is gone in NV (within +-3.5 urad, as with B0 at the vertex). The B+ dr per layer is flattest in BP (+-0.13 um);
the fits with B0 at the vertex show a front/back alternation of +-0.3 um. q+ - q- rdphi ladder rms 0.94-1.02 um in all.

**Choice for B+: 13bV1BP.** It has the best B+ internal residuals, no B0 tension, and reproduces the B+-only fit on
independent data. Its known limits are the tangential vertex offset (bottom half +18 um in X) and the B0 internal arc,
which the B+ tracks cannot see. NV fixes the arc and halves the tangential offset, but it pulls the weakest edge-ladder
directions and makes `MFT_L_0_0_11_11` worse on B+, and its B0 sample differs in the cluster cut. Iteration 13 (chip
TY free) brings nothing on these data (half-disk TZ correlation with 13b only 0.50, ladder TZ 0.61), so 13b is kept.

## 2026-12-14: minMFTClsTrack=7 of the B0-without-vertex sample removes the B0 tracks from the edge ladders

Per-ladder hit counts of the B0Bis debug trees converted with `minMFTClsTrack=7` (no vertex) and with the default 5
(with vertex), normalised to the global ratio (0.56): disk-level averages 0.87-1.00, but the ladders at the edge of the
acceptance keep 4-28 % (`MFT_L_0_0_11_11` 0.04, `MFT_L_1_0_11_11` 0.05, ladder 11 of disk 1 0.15-0.16, ladder 15 of
disk 3 0.15, ladder 25 of disk 2 0.25-0.28). Tracks there cross fewer disks, so the 7-cluster cut removes them. These
are the ladders whose TZ forms the weakest eigenvectors and that moved most in the NV fit of the previous entry: in that
fit they are constrained by B+ alone while their neighbours follow B0, so the NV result mixes the effect of dropping
the vertex with that of the cut.

## 2026-12-14: solA13bV2BPB0NV (B0 without vertex, default cluster cut) against solA13bV1BP -- the edge-ladder pull is gone, the vertex check is still missing

13b on BPlusBis with vertex + B0Bis without vertex, now with `minMFTClsTrack=5`. pede: 68.8M records, 7.3 % rejected
(the B0 part 12.6 %, against 10.7 % with the 7-cluster cut), chi2/ndf 0.71, 625 constraints full rank;
`weakModes.json` constraint projections <= 1.9 um.

**Parameters against 13bV1BP.** rms difference 2.3/1.1/5.4 um (half-disk TX/TY/TZ), 6.4/5.2/19 um (ladder),
6.9/1.7 um and 139 urad (chip TX/TZ/RY), correlations 0.97-0.99 (ladder TX 0.91), i.e. the size of the BP / BPB0
difference and 2-4 times less than the 7-cluster NV fit (9.4/19/36 um, chip RY 622 urad). On the eigenvectors of the
B+-only matrix the two disk-0 edge-ladder directions now move by 79 and 162 um (255 and 325 um before); the largest
projection is 176 um on the TZ of `MFT_L_1_3_15_15`. What stays from the 7-cluster fit, so it comes from the B0 data
and not from the cut: level-0 TZ +119 um (-687 -> -567), TX -14.5 um, the relative half TY flipped (-+7.4 -> +-12.1 um)
and `tangentialHarmonic2_sin` -15.9 um.

**Residuals.** The debug trees of this solution were produced with `AlignParams.MFTMaxDCAPV=0` (left over from the
mille conversion: no vertex point and no `mftdca` pairs, B0 and B+), so the vertex offsets cannot be measured and the
residuals are not directly comparable with those of 13bV1BP, which have the vertex. Taken as they are (per-ladder
rms without `MFT_L_0_0_11_11`, `MFT_L_1_3_15_15`): B+ 0.56/0.39 um against 0.57/0.37, B0 0.87/0.43 against 1.84/2.04;
`MFT_L_0_0_11_11` on B+ back to (9.0, -4.1) um from (12.5, -10.8); the B0 bottom-half arc -6.7 ... +2.5 urad against
-22 ... +10.

## 2026-12-14: solA13bV2BPB0NV with vertex in the debug residuals -- it replaces solA13bV1BP for B+

milleDebug of solA13bV2BPB0NV regenerated with the usual vertex constraint (`ALGExtraConf` unset). B+, weighted with
chi2/dca^2: <dcaR> -1.0 um (BP: 0.1), per half (dcaX, dcaY) bottom (+11.8, -0.1) | top (-2.7, -5.2) um, against BP
(+18.4, -1.4) | (+4.1, -3.8): rms of the four 6.6 um against 9.6. Per-ladder rms on B+ 0.86/0.48 um (0.54/0.39 without
`MFT_L_0_0_11_11` and `MFT_L_1_3_15_15`) against 0.91/0.44 (0.57/0.37); q+ - q- 1.03 against 1.02 um; `MFT_L_0_0_11_11`
(8.9, -4.5) against (9.1, -4.0). B+ dr per layer within +-0.25 um (BP +-0.13; a small front/back alternation on layers
5-6). B0 internal: per-ladder 1.03/0.46 um (BP 1.98/2.04), the bottom-half arc within -3.8 ... +2.3 urad (BP -22 ...
+10). The B0 offsets at the vertex are those of every B+-anchored fit (<dcaR> -35.7 um; bottom dcaY +50, top -31 um):
this geometry is for B+, not for the B0 vertex. solA13bV2BPB0NV is taken for B+: it keeps the B+ vertex and internal
quality of solA13bV1BP, reduces the tangential offset of the bottom half, and fixes the internal shape seen by B0.

## 2026-12-16: B0 adaptation of solA13bV2BPB0NV -- only the halves re-fitted on B0 with vertex, translations only

To use the B+ geometry on B0 data, every parameter is started at solA13bV2BPB0NV (`AlignParams.startFromMilleRes`, all
7374 labels written to mp2param.txt at its values) and only the halves are freed, no constraint equations, pede
`inversion` on the 20 `mille_B0Bis` files (with vertex). With half TX,TY,TZ,RX,RY free (`MFT_RB_B0halves.json`,
solA13bV2BPB0NV_B0H) the halves run antisymmetrically along a rotation about a point near the IP (pivot z = +3 ... +5 cm):
RX -0.66 / +0.58 mrad, RY +0.72 / -0.77 mrad, TX -328 / +355 um, TY -347 / +300 um at the half origin (z = -46 cm), i.e.
0.4-0.5 mm at the disks. Straight tracks from the vertex measure such a rotation only through the vertex z spread, and the
mechanics excludes it, so the rotations are left fixed. Translations only (`MFT_RB_B0halvesT.json`, solA13bV2BPB0NV_B0HT):
bottom (TX, TY, TZ) -8.7, -50.9, +168 um, top +13.6, +38.0, +89 um (errors 0.1 / 0.1 / 1.2 um), matching the B0 offsets
at the vertex of the B+ geometry (dcaY +50 / -31 um) and the B0 / B+ longitudinal tension. chi2 340.31M against 339.97M
with the rotations (351.9M ndf), 15.6 % of the B0 records rejected in both (12.6 % of the B0 records without vertex in solA13bV2BPB0NV).

## 2026-12-16: solA13bV2BPB0NV_B0HT debug residuals -- the B0 vertex offsets are gone, the all-pair <dcaX> profile cannot show it

Internal residuals unchanged. On B0, retained pairs weighted with chi2/dca^2 (|Z_PV| < 12 cm), (dcaX, dcaY, dcaR) bottom
(-1.0, -3.5, +0.3), top (-0.5, +6.7, +2.4) um against (+6.9, +50.3, -44.2), (-12.6, -31.4, -26.9) for solA13bV2BPB0NV.
On B+ it moves them away by the same amounts (bottom (+4.0, -59.7, +58.0), top (+10.0, +37.0, +38.9)): it is a B0 geometry.
The `<dcaX>` vs Z_PV profile of MFTResid.C (dcaSel = 0) stays at ~+17 um in both geometries and in CDBIni: it averages every
(track, candidate vertex) pair out to 1 cm over both halves, and at |Z_PV| < 5 cm the 38 % of pairs not retained average
+43.5 / +46.2 um, the retained ones -2.4 / -0.2 um; the half corrections, of opposite sign, cancel in the sum besides.
