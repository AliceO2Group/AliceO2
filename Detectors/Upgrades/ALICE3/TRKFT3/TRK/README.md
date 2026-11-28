<!-- doxy
\page refDetectorsUpgradesALICE3TRK Tracker
/doxy -->

# ALICE 3 Tracker Barrel

This is top page for the TRK detector documentation.


## Specific detector setup


Configurables for various sub-detectors are presented in the following Table:

| Subsystem          | Available options                                       | Comments                                                         |
| ------------------ | ------------------------------------------------------- | ---------------------------------------------------------------- |
| `TRKBase.layoutVD` | `kIRIS4` (default), `kIRISFullCyl`, `kIRIS5`, `kIRIS4a` | [link to definitions](./base/include/TRKBase/TRKBaseParam.h) |
| `TRKBase.irisOpenFraction` | `0` (default, closed) to `1` (fully open) | IRIS opening (injection position), petal layouts `kIRIS4`, `kIRIS5`, `kIRIS4a` only. As in the real IRIS, each petal slides without rotating, perpendicular to its bisector (counter-clockwise seen from +z), along the edge it shares with its neighbour. The full slide is the one that opens the beam aperture to `irisOpenAperture`, stopped earlier if the petals come within `irisOpenBeamPipeMargin` of the beam pipe (r = 5.6 cm); the petals slide this fraction of it, e.g. `0.25`, `0.5`, `0.75`, `1`. The slide and the resulting aperture are printed in the log |
| `TRKBase.irisOpenAperture` | radius in cm (default `1.5`) | beam aperture the petals slide open to when fully open |
| `TRKBase.irisOpenBeamPipeMargin` | clearance in cm (default `0.05`) | gap kept between the open petals and the beam pipe |
| `TRKBase.layoutMLOT` | `kCylindrical`, `kSegmented` (default), `kSimplifiedRealistic` | `kCylindrical`: simple silicon tubes. `kSegmented`: Turbo ML + solid-module OT. `kSimplifiedRealistic`: same ML as `kSegmented`, but a detailed OT barrel (see below) |
| `TRKBase.layoutSRV` | `kPeacockv1` (default), `kLOISymm` | `kLOISymm` produces radially symmetric service volumes, as used in the LoI |
| `TRKBase.otBarrelWallThickness` | thickness in cm (default `0.2`) | Carbon fibre separation walls of the OT quarter barrels — side panels and mid-rapidity disks (`kPeacockv1` + `kSimplifiedRealistic`); `0` disables them. Does not cover the load-bearing outer shell (4 mm) |
| `TRKBase.disableFT3` | `false` (default), `true` | toggle to disable the forward disks |
| `TRKBase.layoutFT3` | `kSegmentedStave` (default), `kSegmentedFT3`, `kTrapezoidal` | disk geometry settings `kSegmentedFT3` refers to an outdated segmentation |
| `TRKBase.nTrapezoidalSegments` | integer; default: 32 | number of trapezoidal segments in the disks for kTrapezoidal layout |


For example, a geometry with fully cylindrical tracker barrel (for all layers in VD, ML and OT) can be obtained by
```bash
o2-sim-serial-run5 -n 1 -g pythia8hi -m A3IP TRK TF3 \
  --configKeyValues "TRKBase.layoutVD=kIRISFullCyl;TRKBase.layoutMLOT=kCylindrical"
```

and the IRIS4 vertex detector in the open position (injection) with
```bash
o2-sim-serial-run5 -n 1 -g pythia8hi -m A3IP TRK TF3 \
  --configKeyValues "TRKBase.layoutVD=kIRIS4;TRKBase.irisOpenFraction=1"
```
and half open with `"TRKBase.layoutVD=kIRIS4;TRKBase.irisOpenFraction=0.5"`.

## Custom Geometry Configuration

The geometry of the ML and OT layers can be overridden by providing a custom plain-text configuration file via `TRKBase.configFile=filename.txt`. The parser interprets the file differently depending on the active `TRKBase.layoutMLOT` setting (`kCylindrical`, or `kSegmented`/`kSimplifiedRealistic` which share the same syntax).

### General Syntax Rules
* **Separators:** All columns **must** be separated by a single TAB (`\t`). Using spaces will result in a parsing error.
* **Comments:** Any line starting with a forward slash (`/`) is treated as a comment and ignored.
* **Layer Count:** The parser reads valid lines sequentially. The first valid line corresponds to Layer 0, the second to Layer 1, and so on.
* **Material Budget Mode:** All layer definitions accept an optional `matBudgetMode` parameter at the end of the line (e.g., `0` = Thickness, `1` = X2X0). If omitted, it defaults to `Thickness`.

### 1. Cylindrical Layout (`kCylindrical`)

When `TRKBase.layoutMLOT=kCylindrical` is used, each layer requires a minimum of 3 parameters to define the `TRKCylindricalLayer`.

* **Format:** `rInn` \t `length` \t `thick` \t `[optional_mode]`
* *(Note: `rInn`, `length`, and `thick` map directly to the constructor arguments for the cylindrical layer, typically corresponding to Radius, Length, and Thickness).*

**Example for `kCylindrical`:**
```text
/ Configuration for kCylindrical layout - ALICE3 TRK
/ rInn length thick [optional_mode]
7.0 127.985 0.1
9.0 127.985 0.1
12.0 127.985 0.1
20.0 127.985 0.1
30.0 127.985 0.1
45.0 255.9 0.1
60.0 255.9 0.1
80.0 255.9 0.1
```

### 2. Segmented / Simplified-Realistic Layout (`kSegmented`, `kSimplifiedRealistic`)

Both layouts use the same configuration-file syntax (only the OT geometry implementation differs). Each layer requires a minimum of 5 base parameters to define the geometry. The parser distinguishes between Middle Layers (ML) and Outer Layers (OT) based on the sequential layer index.

* *(Note: The 5 base parameters map directly to: Inner Radius (`rInn`), Thickness (`thick`), Tilt Angle (`tiltAngle`), Number of Staves (`nStaves`), and Number of Modules per stave (`nMods`)).*

**Middle Layers (ML) - Indices 0 to 4**
The first 5 valid lines are parsed as `TRKMLLayer` objects. These layers **require** a 6th parameter for the staggering offset (`stagOffset`).
* **Format:** `rInn` \t `thick` \t `tiltAngle` \t `nStaves` \t `nMods` \t `stagOffset` \t `[optional_mode]` \t `[optional_rInnRow]` \t `[optional_phiOffset]`
* Layers 3 and 4 are staggered: one stave out of two sits at `rInn`, the others are shifted by `stagOffset`. By default the even staves are at `rInn`; `rInnRow` = 1 puts the odd staves there instead, i.e. stave 0 in the shifted row. In the flipped layer 3 the `rInn` row is the outer one and the shift points inwards, so there `rInnRow` = 1 puts stave 0 in the inner row; in layer 4 in the outer row. To give `rInnRow`, the mode column must be written too.
* `phiOffset` (degrees, counterclockwise, default 0) rotates the whole layer about the beam axis; each stave keeps its tilt. It requires the mode and `rInnRow` columns.

**Outer Layers (OT) - Indices 5 and above**
From the 6th valid line onwards, lines are parsed as OT layer objects (`TRKOTLayer` for `kSegmented`, `TRKOTLayerRealistic` for `kSimplifiedRealistic`). These layers do **not** have a staggering offset. The optional mode parameter shifts to the 6th column.
* **Format:** `rInn` \t `thick` \t `tiltAngle` \t `nStaves` \t `nMods` \t `[optional_mode]`
* *(Note: for `kSimplifiedRealistic`, `nStaves` is the number of staves per ring and must be even; if it is 0 the count is derived from the radius as the smallest one giving the required neighbour overlap.)*

**Example for `kSegmented`:**

```text
/ Configuration for kSegmented layout - ALICE3 TRK
/ --- ML LAYERS (Indices 0 to 4) ---
/ rInn thick tilt nStaves nMods stagOffset [optional_mode]
7.0 0.01 11.2 10 11 0.0 1
9.0 0.01 11.9 14 11 0.0 1
12.0 0.01 11.4 18 11 0.0 1
20.0 0.01 0.0 26 11 1.17 1
30.0 0.01 0.0 38 11 0.89 1
/
/ --- OT LAYERS (Indices 5 to 7) ---
/ Outer layers do NOT have stagOffset.
/ rInn thick tilt nStaves nMods [optional_mode]
45.0 0.01 0.0 32 22 1
60.0 0.01 0.0 42 22 1
80.0 0.01 0.0 56 22 1
```

## Additional options for forward disks

Furthermore, there are more options in the case of stave segmentation -- for only OT or both. The user can set to cut the staves exactly on the nominal inner radii (true by default), and outer radii (false by default) of the disks. This exists since (planned) placements of sensors & staves often protrude out of the nominal radii to be more able to cover the nominal disk area. In addition, it is possible to draw reference circles (`TRKBase.drawReferenceCircles`) in root for the stave segmented layouts for both the inner (red) and outer (blue) radii. This is off by default, yet can be toggled if the user wants to see how tight the tiling is to the nominal radii -- for visualisation purposes only.

## Simplified-Realistic OT geometry (`kSimplifiedRealistic`)

`kSimplifiedRealistic` keeps the ML layers identical to `kSegmented` but replaces the solid-silicon OT modules with a more detailed, but still simplified, description (`TRKOTLayerRealistic`). It affects the **OT barrel only** — the forward disks are independent of `layoutMLOT` and are configured as described above. All tunable dimensions live in [`Specs.h`](./base/include/TRKBase/Specs.h) (`constants::OT`); values that depend on others are computed in the source.

The geometry specification is based on [ALICE3 OT WP1 Material (26.06.2025)](https://indico.cern.ch/event/1562183/contributions/6580808/attachments/3093672/5480049/ALICE3_OT_WP1_Material_260625.pdf).

**Module** — a flush stack about the chip mid-plane, after the module CAD (`almira_fpc_with_chips`) where it exists:
* 8 pure-silicon chips (2 in φ × 4 in z, dead zones facing the outer module edges);
* behind them a carbon fibre **cold plate grid**, 116.2 × 46.4 × 0.25 mm: a 4 mm rim, an 8 mm rib along z over the gap between the chip columns and three cross ribs (9 mm under the lugs, 6 mm at the centre) leave eight windows, so the plate covers 53 % of its area;
* two PEEK **lugs** glued on the plate's centre rib, 29.2 mm either side of the module centre, which are pinned to the stave holders. Each is an 8 × 8 × 1 mm base plus a 4.9 mm upright, thinned in z so the lug keeps its CAD volume (177 mm³);
* on the other side of the chips the FPC, 0.2 mm: two fully filled 18 µm copper layers (as in the module CAD), the rest polyimide (`TRK_FPC$`, 0.31 % x/X₀), and, hanging below it, the SMD parts:
  * one **Hirose FH29DJ-120S-0.2SHW** connector, centred in φ, 29.2 mm from the module centre towards +z, between the capacitor rows of the chips there: its 25.82 × 4.55 mm envelope is filled with a PPS + glass fibre + phosphor bronze mixture (`TRK_CONNECTOR$`) at the catalogue mass of 0.23 g per 1.2 mm of thickness. The module design has two connectors per module, but two side by side do not fit (see below), so the one placed is 2.4 mm thick and carries the material of both (0.46 g, ≈ 2 % x/X₀ for a track through it); the stave connectors on the end-of-stave card are made the same way;
  * four 0402 decoupling capacitors per chip, at its corners;
  * twelve 0201 DC-blocking capacitors per chip for the serial powering, in a row along z (1.8 mm pitch) next to its read-out edge.

  The SMD parts carry their **solder joints** (SAC305, `TRK_SOLDER$`, X₀ ≈ 1.2 cm) on the FPC surface: one at each end of every capacitor, one per connector tail (120, 60 on each long side) and one per metal fitting (`solder` in `TRKLayer.cxx`). The connector joints hold the metal left from a 0.12 mm paste print. Averaged over the barrel the solder is small, but a track through a capacitor joint sees ≈ 1 % x/X₀ locally.

**FPC flaps** — as in the module CAD, the flex of each module continues past its −z edge as a flap (25.26 mm wide, 0.2 mm thick, `constants::OT::flap`), which runs under the next module towards mid-rapidity, just below its SMD parts, and ends at its connector. The module at the mid-rapidity end has none; the module next to the end-of-stave card is fed by a flap from the card. (Two connectors side by side, 52 mm wide, would hang into the flex or cold plate of the overlapping neighbouring stave in L5 and L7, where the angle between staves leaves only ~1.3 mm.) The flaps are placed in the half-stave between the modules, so modules of a chain never overlap.

**Stave** — two module rows overlapping in φ (so each row's dead zone is covered by the other row's sensor) and offset in r by `rowRadialStagger`. The rows straddle the stave frame origin, so a stave placed on the barrel circle is tangent at its own centre: every row-to-row radial step in the barrel — inside a stave and between neighbours — is then the same `rowRadialStagger`, in every layer.

**Stave support** — after the barrel CAD (`KP_ALICE3_OTR_ASS_961001` V7, one stave extracted), all on the side of the rows facing away from the chips:
* *Holders* (PEEK): two per module slot, across the stave, at the module lugs (29.2 mm either side of the module centre; the V7 CAD, which still has a lattice carrier between module and holder, has 32.2 mm). Each is a base bar on the space frame plus one clamp block per row, up to that row's lugs. In the CAD the block wraps around the lug, with a pin through both; here it stops at the lug top and is widened so the holder keeps its CAD volume (1.205 cm³).
* *Space frame* (carbon fibre): a triangular truss, 60.5 mm across the module-side chords and 25.5 mm deep, apex away from the modules, its chords 10.7 mm behind the chips of the nearer row. It has two chord tubes (Ø 1.5/1.0 mm) on the module side; the cooling pipe is the apex member, there is no apex chord. Each face carries a zig-zag of struts with nodes every 18.6 mm alternating between the corners and the apex; on the two inclined faces the struts end on the flanks of the pipe. The struts stop 1.2 mm short of the nodes so that they do not overlap, and are widened so each keeps the CAD cross-section (0.62 mm²) per length.
* *End pieces* (PEEK): a triangular end plate with a flange at each end of the frame. The end plate is a hollow triangle: 3 mm of material along its outline, solid around the ends of the chords and around the pipe passage (3.3 cm³ instead of 5.5 cm³). The mid-rapidity one sits just past the support ring, the outer one just past the last module.
* *Cooling pipe*: a carbon fibre tube (Ø 10/8 mm), air-cooled, in the apex corner of the frame, the corner away from the modules. It ends at the mid-rapidity end piece and, on the other side, passes through the outer end piece and runs on over the end-of-stave card up to the support ring there.
* *Support rings*: centred half-way between the module-side chords and the apex of the frame.

All of these, and the module parts (cold plate, lugs, capacitors, connector), are built once per layer and placed in every module or stave. A module part made of several volumes (a capacitor with its joints, a row of 0201s, the connector with its 122 joints, a lug, the cold-plate ribs) is wrapped in an air box, so each placement is a single Geant4 physical volume. Compared with the previous brackets-and-pipe stave with its full cold plate and ZIF block, the OT material budget for |η| < 0.9 (r = 40–95 cm, straight tracks from the IP, all three layers, including the OT shells) goes from 7.20 % to 6.56 % x/X₀: connector −0.80 %, carbon fibre −0.23 % (thinner grid cold plate; space frame added), PEEK +0.24 % (holders, lugs and end pieces instead of the brackets), FPC +0.12 % (flaps), capacitors +0.016 %, solder +0.017 %. For 0.9 < |η| < 1.8 it goes from 19.4 % to 18.3 %.

**End-of-stave card** — one per stave (`constants::OT::eosCard`), 25 mm past the last module at the outer z end, coplanar with the two rows: a simplified version of the full-stave serial-powering card EOS_F_SP of the EoS card design (state of 2026-11-19), 80 × 97 mm, two lanes side by side in φ:
* an 8-layer, 1.035 mm board: FR-4 and eight copper layers of `TRKBase.otEosCardCuThickness` each. The default, 47.6 µm, is inflated so that the card averages **4.0 % x/X₀** over its footprint, as the old card did; the area-weighted copper of the design's stack-up is 10.45 µm per layer, which gives 2.0 %. The knob changes only the copper/FR-4 split inside the fixed board, so the card dimensions and the layer envelopes stay put;
* per lane two FH29DJ-120S stave connectors at the stave edge (primary on the top side, redundant under it), two lpGBTs (BGA, 9 × 9 × 1 mm) and one VTRx+ on its receptacle;
* two bPOL12V converter cells (1.25 V and 2.5 V) under 20 × 20 × 4 mm tin-plated copper cans (0.3 mm; the design has 7.3 mm for its wire coil, the flat PCB coil needs less), each with its capacitors, the converter and a **PCB air-core coil** (a 14 × 14 × 1 mm FR-4 coil board with 4 × 70 µm copper windings at 60 % fill) in place of the Coilcraft 2222SQ wire coil of the design;
* the lane capacitors smeared on the bottom side, and four Pico-Lock service connectors at the far edge.

The ICs and the VTRx+ use `TRK_PACKAGE$`, a mould/silicon/solder/copper mixture whose density and X₀ (6.5 cm) are set so that the lpGBT has the 0.25 g and 1.5 % x/X₀ of the design study; the VTRx+ is a box with the 2.5 % x/X₀ the study gives over its 10 × 20 mm footprint. The card ends at |z| ≈ 141 cm, just short of the OT barrel service disk, which places it at |η| ≈ 1.84–1.88 on the innermost OT layer and |η| ≈ 1.27–1.32 on the outermost — inside the tracking acceptance, so it matters for forward-disk performance.

**Barrel** — each layer is built in **four parts**: two z-half-barrels (±η), each split azimuthally into two 180° halves. Both η half-barrels are cut on the **same vertical plane** (x = 0), so the region where the vertical beam-pipe supports run is free of staves over the whole barrel (the supports themselves are not in the geometry). Neighbouring staves overlap (≥ 1 mm active double-coverage); at the cut plane the two azimuthal halves instead leave a gap wide enough for the separation wall plus `barrelWallClearance` on each side. The default paving uses OT radii 442, 620 and 820 mm with 30, 42 and 56 staves per ring (15/21/28 per quarter barrel); L9 and L10 follow the mechanical CAD, L8 is placed as close in as the 1 mm active-overlap requirement allows for 30 staves. This gives 8.4-9.0 mm of border-to-border neighbour overlap in the stave plane. Each module's FPC extends 2.1 mm beyond the chips for wire bonding (`constants::OT::fpc::wireBondMargin`). The stave support (space frame, cooling pipe) faces the larger radius on the inner two OT layers and the smaller radius on the flipped outer layer.

**Separation walls** — the quarter barrels are closed on every side but the one carrying the end-of-stave cards (`TRKServices::createOTBarrelWalls`, `kPeacockv1` + `kSimplifiedRealistic`): radially by the ML/OT and outer carbon shells, azimuthally by a rectangular carbon fibre wall in the cut plane, and at mid-rapidity by a half disk at z = 0, one per quarter barrel.

Both walls run **continuously** from one shell to the other: each OT layer envelope is a tube with a slot cut along the vertical cut plane *and* one at z = 0 (`TGeoCompositeShape`), so the walls pass through the layers instead of being interrupted by them, and what is left of each envelope is the four quarter barrels. The slots clear the walls by `barrelWallSlotMargin`; the staves stay `barrelWallClearance` away from them.

Only the outer shell is load bearing, so it is the only 4 mm wall; the ML/OT shell is 2 mm and the side panels and mid-rapidity disks default to 2 mm via `TRKBase.otBarrelWallThickness`.

The OT services (cables/cooling bundles, cold plates) are built by `TRKServices` for all layouts via `TRKBase.layoutSRV`.

<!-- doxy
/doxy -->
