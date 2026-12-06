# Changes since 2026-11-22

## Changes in Algorithm

- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
## Changes in Analysis

- [#16198](https://github.com/AliceO2Group/AliceO2/pull/16198) 2026-11-26: DPL Analysis: add CompactTHnSparse, a THnSparse with compact bin storage by [@ktf](https://github.com/ktf)
- [#16283](https://github.com/AliceO2Group/AliceO2/pull/16283) 2026-12-06: DPL: discover AOD metadata with the reader's backend by [@ktf](https://github.com/ktf)
- [#16268](https://github.com/AliceO2Group/AliceO2/pull/16268) 2026-12-06: DPL: look up AliEn replicas without starting cling by [@ktf](https://github.com/ktf)
## Changes in Common

- [#16203](https://github.com/AliceO2Group/AliceO2/pull/16203) 2026-11-26: Another batch of GPU TODOs by [@davidrohr](https://github.com/davidrohr)
- [#16220](https://github.com/AliceO2Group/AliceO2/pull/16220) 2026-11-27: Follow-up of tracking developments for sync mode + debug improvements by [@davidrohr](https://github.com/davidrohr)
- [#16241](https://github.com/AliceO2Group/AliceO2/pull/16241) 2026-11-30: CommonConstants: add PDG codes and masses for Lc+2595,2625 by [@dsekihat](https://github.com/dsekihat)
- [#16247](https://github.com/AliceO2Group/AliceO2/pull/16247) 2026-12-01: GPU: Drop some OpenCL features that are obsolete or will never work for us by [@davidrohr](https://github.com/davidrohr)
- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
- [#16258](https://github.com/AliceO2Group/AliceO2/pull/16258) 2026-12-03: CommonConstants: add pdg code and mass for SigmaC+,SigmaC*+ by [@dsekihat](https://github.com/dsekihat)
- [#16259](https://github.com/AliceO2Group/AliceO2/pull/16259) 2026-12-03: DPL: make ServiceRegistryRef's constructor explicit by [@ktf](https://github.com/ktf)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16278](https://github.com/AliceO2Group/AliceO2/pull/16278) 2026-12-04: Remove the propagating VecGeom navigator from o2-sim by [@sawenzel](https://github.com/sawenzel)
- [#16280](https://github.com/AliceO2Group/AliceO2/pull/16280) 2026-12-05: Rename isMainThread to isGlobalContext by [@ktf](https://github.com/ktf)
- [#16289](https://github.com/AliceO2Group/AliceO2/pull/16289) 2026-12-06: GPU: Speed up compilation, and fix a lot of includes by [@davidrohr](https://github.com/davidrohr)
## Changes in DataFormats

- [#16195](https://github.com/AliceO2Group/AliceO2/pull/16195) 2026-11-26: DPL / MC: Add std::span support, switch some things from gsl::span to std::span by [@davidrohr](https://github.com/davidrohr)
- [#16206](https://github.com/AliceO2Group/AliceO2/pull/16206) 2026-11-27: Complete dictionary rootmaps with all public headers to fix generator macro crashes by [@jackal1-66](https://github.com/jackal1-66)
- [#16218](https://github.com/AliceO2Group/AliceO2/pull/16218) 2026-11-27: SVertexer records pools entry rejections (currently #ifdef-ed) by [@shahor02](https://github.com/shahor02)
- [#16265](https://github.com/AliceO2Group/AliceO2/pull/16265) 2026-12-02: MCTrackStudy output documentation+SV rejections vector->map by [@shahor02](https://github.com/shahor02)
- [#16238](https://github.com/AliceO2Group/AliceO2/pull/16238) 2026-12-03: Fix charges and baryon numbers of several special particles by [@sawenzel](https://github.com/sawenzel)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16276](https://github.com/AliceO2Group/AliceO2/pull/16276) 2026-12-04: SVertexer: optionally record track pool and V0 pair rejections by [@shahor02](https://github.com/shahor02)
- [#16287](https://github.com/AliceO2Group/AliceO2/pull/16287) 2026-12-05: GPU TPC: Possibility to run CTF skimming filtering inside GPU Tracking during decoding of input by [@davidrohr](https://github.com/davidrohr)
## Changes in Detectors

- [#16194](https://github.com/AliceO2Group/AliceO2/pull/16194) 2026-11-25: ITS: mask overflow pixels only with a preceding ROF by [@ktf](https://github.com/ktf)
- [#16214](https://github.com/AliceO2Group/AliceO2/pull/16214) 2026-11-26: Count afterburner matches in the MC TPC-normalised ITS-TPC matching QC by [@sawenzel](https://github.com/sawenzel)
- [#16195](https://github.com/AliceO2Group/AliceO2/pull/16195) 2026-11-26: DPL / MC: Add std::span support, switch some things from gsl::span to std::span by [@davidrohr](https://github.com/davidrohr)
- [#16197](https://github.com/AliceO2Group/AliceO2/pull/16197) 2026-11-26: FT0: Restore crosstalk in digitizer by [@spulawsk](https://github.com/spulawsk)
- [#16207](https://github.com/AliceO2Group/AliceO2/pull/16207) 2026-11-26: Make o2-create-aligned-geometry-workflow respect align-geom.mDetectors by [@sawenzel](https://github.com/sawenzel)
- [#16199](https://github.com/AliceO2Group/AliceO2/pull/16199) 2026-11-26: Use the BVH and safety caching for the TGeo parallel world by default by [@sawenzel](https://github.com/sawenzel)
- [#16222](https://github.com/AliceO2Group/AliceO2/pull/16222) 2026-11-27: [ALICE3] TF3: cluster times at the TDC bin centre, exact multi-digit mean by [@mpuccio](https://github.com/mpuccio)
- [#16206](https://github.com/AliceO2Group/AliceO2/pull/16206) 2026-11-27: Complete dictionary rootmaps with all public headers to fix generator macro crashes by [@jackal1-66](https://github.com/jackal1-66)
- [#16212](https://github.com/AliceO2Group/AliceO2/pull/16212) 2026-11-27: FT0: Restore previous digitizer pulse shape by [@spulawsk](https://github.com/spulawsk)
- [#16218](https://github.com/AliceO2Group/AliceO2/pull/16218) 2026-11-27: SVertexer records pools entry rejections (currently #ifdef-ed) by [@shahor02](https://github.com/shahor02)
- [#16196](https://github.com/AliceO2Group/AliceO2/pull/16196) 2026-11-27: SVertexer: fix V0 causality check for prongs without ITS by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16227](https://github.com/AliceO2Group/AliceO2/pull/16227) 2026-11-27: SVertexer: fix V0 index of cascades when the V0 is cloned for other PVs by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16219](https://github.com/AliceO2Group/AliceO2/pull/16219) 2026-11-27: Take TRD hit local coordinates from the current volume by [@sawenzel](https://github.com/sawenzel)
- [#16216](https://github.com/AliceO2Group/AliceO2/pull/16216) 2026-11-28: Allow alternative alignment objects in the simulation geometry by [@sawenzel](https://github.com/sawenzel)
- [#16231](https://github.com/AliceO2Group/AliceO2/pull/16231) 2026-11-29: MCH: add the gas volumes to the parallel world by [@sawenzel](https://github.com/sawenzel)
- [#16193](https://github.com/AliceO2Group/AliceO2/pull/16193) 2026-11-30: ITS GPU: move the tracklet kernel body into a header shared by the GPU backends by [@ktf](https://github.com/ktf)
- [#16229](https://github.com/AliceO2Group/AliceO2/pull/16229) 2026-12-01: [ALICE3] TRK/FT3 digitizer: implementation of the signal edge detection + add TW and ToT parametrization and their influence in timestamping by [@atriolo](https://github.com/atriolo)
- [#16250](https://github.com/AliceO2Group/AliceO2/pull/16250) 2026-12-01: AOD: initialise each instance of the producer, not only the first by [@ktf](https://github.com/ktf)
- [#16249](https://github.com/AliceO2Group/AliceO2/pull/16249) 2026-12-01: Base: accept the same GRP/geometry request again by [@ktf](https://github.com/ktf)
- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
- [#16243](https://github.com/AliceO2Group/AliceO2/pull/16243) 2026-12-01: Integration of standalone O2Align as new Detectors/Align module by [@shahor02](https://github.com/shahor02)
- [#16252](https://github.com/AliceO2Group/AliceO2/pull/16252) 2026-12-01: TrackMCStudy: support cascades, allow multiple rec. tracks of the same type in TrackFamily by [@shahor02](https://github.com/shahor02)
- [#16260](https://github.com/AliceO2Group/AliceO2/pull/16260) 2026-12-02: Fix two bugs in the relocating VecGeom navigator by [@sawenzel](https://github.com/sawenzel)
- [#16262](https://github.com/AliceO2Group/AliceO2/pull/16262) 2026-12-02: MCStudy MCTrackInfo Counts separately ASide clusters by [@shahor02](https://github.com/shahor02)
- [#16265](https://github.com/AliceO2Group/AliceO2/pull/16265) 2026-12-02: MCTrackStudy output documentation+SV rejections vector->map by [@shahor02](https://github.com/shahor02)
- [#16228](https://github.com/AliceO2Group/AliceO2/pull/16228) 2026-12-02: TPC painter: SCD y/x grid edge from the pad plane by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16223](https://github.com/AliceO2Group/AliceO2/pull/16223) 2026-12-03: Make the RB24 B1 bellow field-free like its mothers by [@sawenzel](https://github.com/sawenzel)
- [#16278](https://github.com/AliceO2Group/AliceO2/pull/16278) 2026-12-04: Remove the propagating VecGeom navigator from o2-sim by [@sawenzel](https://github.com/sawenzel)
- [#16276](https://github.com/AliceO2Group/AliceO2/pull/16276) 2026-12-04: SVertexer: optionally record track pool and V0 pair rejections by [@shahor02](https://github.com/shahor02)
- [#16287](https://github.com/AliceO2Group/AliceO2/pull/16287) 2026-12-05: GPU TPC: Possibility to run CTF skimming filtering inside GPU Tracking during decoding of input by [@davidrohr](https://github.com/davidrohr)
## Changes in Framework

- [#16200](https://github.com/AliceO2Group/AliceO2/pull/16200) 2026-11-26: AOD: add o2-aod-validator to find what interrupted writes leave behind by [@ktf](https://github.com/ktf)
- [#16204](https://github.com/AliceO2Group/AliceO2/pull/16204) 2026-11-26: Default constructor for ASoA by [@ktf](https://github.com/ktf)
- [#16195](https://github.com/AliceO2Group/AliceO2/pull/16195) 2026-11-26: DPL / MC: Add std::span support, switch some things from gsl::span to std::span by [@davidrohr](https://github.com/davidrohr)
- [#16198](https://github.com/AliceO2Group/AliceO2/pull/16198) 2026-11-26: DPL Analysis: add CompactTHnSparse, a THnSparse with compact bin storage by [@ktf](https://github.com/ktf)
- [#16221](https://github.com/AliceO2Group/AliceO2/pull/16221) 2026-11-27: AOD: report a lost storage connection as unreadable in o2-aod-validator by [@ktf](https://github.com/ktf)
- [#16201](https://github.com/AliceO2Group/AliceO2/pull/16201) 2026-11-30: DPL: dispatch only what is ready now, not the last call's actions too by [@ktf](https://github.com/ktf)
- [#16245](https://github.com/AliceO2Group/AliceO2/pull/16245) 2026-11-30: DPL: Fix codechecker violations by [@davidrohr](https://github.com/davidrohr)
- [#16248](https://github.com/AliceO2Group/AliceO2/pull/16248) 2026-12-01: DPL: make the stats command queue safe for concurrent updates and flushes by [@ktf](https://github.com/ktf)
- [#16261](https://github.com/AliceO2Group/AliceO2/pull/16261) 2026-12-02: DPL: add dpl-tune, a tuner of the runtime configuration of a workflow by [@ktf](https://github.com/ktf)
- [#16256](https://github.com/AliceO2Group/AliceO2/pull/16256) 2026-12-02: DPL: process the stats commands in the order of their timestamps by [@ktf](https://github.com/ktf)
- [#16275](https://github.com/AliceO2Group/AliceO2/pull/16275) 2026-12-03: DPL: do not handle a SIGCHLD before any device is spawned by [@ktf](https://github.com/ktf)
- [#16269](https://github.com/AliceO2Group/AliceO2/pull/16269) 2026-12-03: DPL: let dpl-tune infer a binding TF rate limit without in-flight metrics by [@ktf](https://github.com/ktf)
- [#16259](https://github.com/AliceO2Group/AliceO2/pull/16259) 2026-12-03: DPL: make ServiceRegistryRef's constructor explicit by [@ktf](https://github.com/ktf)
- [#16273](https://github.com/AliceO2Group/AliceO2/pull/16273) 2026-12-03: DPL: Parse verbosity at startup and silence messages before we run the full parameter parsing by [@davidrohr](https://github.com/davidrohr)
- [#16280](https://github.com/AliceO2Group/AliceO2/pull/16280) 2026-12-05: Rename isMainThread to isGlobalContext by [@ktf](https://github.com/ktf)
- [#16283](https://github.com/AliceO2Group/AliceO2/pull/16283) 2026-12-06: DPL: discover AOD metadata with the reader's backend by [@ktf](https://github.com/ktf)
- [#16268](https://github.com/AliceO2Group/AliceO2/pull/16268) 2026-12-06: DPL: look up AliEn replicas without starting cling by [@ktf](https://github.com/ktf)
## Changes in Generators

- [#16206](https://github.com/AliceO2Group/AliceO2/pull/16206) 2026-11-27: Complete dictionary rootmaps with all public headers to fix generator macro crashes by [@jackal1-66](https://github.com/jackal1-66)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
## Changes in Steer

- [#16229](https://github.com/AliceO2Group/AliceO2/pull/16229) 2026-12-01: [ALICE3] TRK/FT3 digitizer: implementation of the signal edge detection + add TW and ToT parametrization and their influence in timestamping by [@atriolo](https://github.com/atriolo)
- [#16238](https://github.com/AliceO2Group/AliceO2/pull/16238) 2026-12-03: Fix charges and baryon numbers of several special particles by [@sawenzel](https://github.com/sawenzel)
## Changes in Utilities

- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
