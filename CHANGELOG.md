# Changes since 2026-11-28

## Changes in Algorithm

- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
## Changes in Analysis

- [#16283](https://github.com/AliceO2Group/AliceO2/pull/16283) 2026-12-06: DPL: discover AOD metadata with the reader's backend by [@ktf](https://github.com/ktf)
- [#16268](https://github.com/AliceO2Group/AliceO2/pull/16268) 2026-12-06: DPL: look up AliEn replicas without starting cling by [@ktf](https://github.com/ktf)
## Changes in Common

- [#16241](https://github.com/AliceO2Group/AliceO2/pull/16241) 2026-11-30: CommonConstants: add PDG codes and masses for Lc+2595,2625 by [@dsekihat](https://github.com/dsekihat)
- [#16247](https://github.com/AliceO2Group/AliceO2/pull/16247) 2026-12-01: GPU: Drop some OpenCL features that are obsolete or will never work for us by [@davidrohr](https://github.com/davidrohr)
- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
- [#16258](https://github.com/AliceO2Group/AliceO2/pull/16258) 2026-12-03: CommonConstants: add pdg code and mass for SigmaC+,SigmaC*+ by [@dsekihat](https://github.com/dsekihat)
- [#16259](https://github.com/AliceO2Group/AliceO2/pull/16259) 2026-12-03: DPL: make ServiceRegistryRef's constructor explicit by [@ktf](https://github.com/ktf)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16278](https://github.com/AliceO2Group/AliceO2/pull/16278) 2026-12-04: Remove the propagating VecGeom navigator from o2-sim by [@sawenzel](https://github.com/sawenzel)
- [#16280](https://github.com/AliceO2Group/AliceO2/pull/16280) 2026-12-05: Rename isMainThread to isGlobalContext by [@ktf](https://github.com/ktf)
- [#16296](https://github.com/AliceO2Group/AliceO2/pull/16296) 2026-12-06: GPU: Some general improvements and trying to get OpenCL running with Mesa rusticl by [@davidrohr](https://github.com/davidrohr)
- [#16289](https://github.com/AliceO2Group/AliceO2/pull/16289) 2026-12-06: GPU: Speed up compilation, and fix a lot of includes by [@davidrohr](https://github.com/davidrohr)
- [#16292](https://github.com/AliceO2Group/AliceO2/pull/16292) 2026-12-07: Common: use function pointers in ConfigurableParam container handlers by [@ktf](https://github.com/ktf)
- [#16290](https://github.com/AliceO2Group/AliceO2/pull/16290) 2026-12-08: ConfigurableParam: containers through ROOT's collection proxy by [@f3sch](https://github.com/f3sch)
- [#16274](https://github.com/AliceO2Group/AliceO2/pull/16274) 2026-12-09: DPL: do not report the timeslices of an ended source lane as dropped by [@ktf](https://github.com/ktf)
- [#16291](https://github.com/AliceO2Group/AliceO2/pull/16291) 2026-12-10: CTF Entropy Encoders: Move pipelines out of headers and place them in a separate cxx file, to compile only once, and in parallel by [@davidrohr](https://github.com/davidrohr)
## Changes in DataFormats

- [#16265](https://github.com/AliceO2Group/AliceO2/pull/16265) 2026-12-02: MCTrackStudy output documentation+SV rejections vector->map by [@shahor02](https://github.com/shahor02)
- [#16238](https://github.com/AliceO2Group/AliceO2/pull/16238) 2026-12-03: Fix charges and baryon numbers of several special particles by [@sawenzel](https://github.com/sawenzel)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16276](https://github.com/AliceO2Group/AliceO2/pull/16276) 2026-12-04: SVertexer: optionally record track pool and V0 pair rejections by [@shahor02](https://github.com/shahor02)
- [#16287](https://github.com/AliceO2Group/AliceO2/pull/16287) 2026-12-05: GPU TPC: Possibility to run CTF skimming filtering inside GPU Tracking during decoding of input by [@davidrohr](https://github.com/davidrohr)
- [#16277](https://github.com/AliceO2Group/AliceO2/pull/16277) 2026-12-07: SV study: --full-output writes V0s with the raw clusters of their prongs by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16291](https://github.com/AliceO2Group/AliceO2/pull/16291) 2026-12-10: CTF Entropy Encoders: Move pipelines out of headers and place them in a separate cxx file, to compile only once, and in parallel by [@davidrohr](https://github.com/davidrohr)
- [#16331](https://github.com/AliceO2Group/AliceO2/pull/16331) 2026-12-11: MemoryResources: drop the unused Boost.Container pmr includes by [@ktf](https://github.com/ktf)
## Changes in Detectors

- [#16250](https://github.com/AliceO2Group/AliceO2/pull/16250) 2026-12-01: AOD: initialise each instance of the producer, not only the first by [@ktf](https://github.com/ktf)
- [#16249](https://github.com/AliceO2Group/AliceO2/pull/16249) 2026-12-01: Base: accept the same GRP/geometry request again by [@ktf](https://github.com/ktf)
- [#16246](https://github.com/AliceO2Group/AliceO2/pull/16246) 2026-12-01: GPU: Make OpenCL work with pocl by [@davidrohr](https://github.com/davidrohr)
- [#16243](https://github.com/AliceO2Group/AliceO2/pull/16243) 2026-12-01: Integration of standalone O2Align as new Detectors/Align module by [@shahor02](https://github.com/shahor02)
- [#16252](https://github.com/AliceO2Group/AliceO2/pull/16252) 2026-12-01: TrackMCStudy: support cascades, allow multiple rec. tracks of the same type in TrackFamily by [@shahor02](https://github.com/shahor02)
- [#16260](https://github.com/AliceO2Group/AliceO2/pull/16260) 2026-12-02: Fix two bugs in the relocating VecGeom navigator by [@sawenzel](https://github.com/sawenzel)
- [#16262](https://github.com/AliceO2Group/AliceO2/pull/16262) 2026-12-02: MCStudy MCTrackInfo Counts separately ASide clusters by [@shahor02](https://github.com/shahor02)
- [#16265](https://github.com/AliceO2Group/AliceO2/pull/16265) 2026-12-02: MCTrackStudy output documentation+SV rejections vector->map by [@shahor02](https://github.com/shahor02)
- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16278](https://github.com/AliceO2Group/AliceO2/pull/16278) 2026-12-04: Remove the propagating VecGeom navigator from o2-sim by [@sawenzel](https://github.com/sawenzel)
- [#16276](https://github.com/AliceO2Group/AliceO2/pull/16276) 2026-12-04: SVertexer: optionally record track pool and V0 pair rejections by [@shahor02](https://github.com/shahor02)
- [#16287](https://github.com/AliceO2Group/AliceO2/pull/16287) 2026-12-05: GPU TPC: Possibility to run CTF skimming filtering inside GPU Tracking during decoding of input by [@davidrohr](https://github.com/davidrohr)
- [#16294](https://github.com/AliceO2Group/AliceO2/pull/16294) 2026-12-06: Complete documentation of 2025 alignment by [@shahor02](https://github.com/shahor02)
- [#16299](https://github.com/AliceO2Group/AliceO2/pull/16299) 2026-12-07: [ALICE 3 OT] Updates to the OT barrel geometry by [@bulukutlu](https://github.com/bulukutlu)
- [#16301](https://github.com/AliceO2Group/AliceO2/pull/16301) 2026-12-07: GPU / TPC Workflow: Add option --tpc-compressed-clusters-subspec to route CompressedClustersFlat via different subspec for encoding by [@davidrohr](https://github.com/davidrohr)
- [#16288](https://github.com/AliceO2Group/AliceO2/pull/16288) 2026-12-07: Serve CCDB headers from the local snapshot and keep the validity of redirect entries by [@sawenzel](https://github.com/sawenzel)
- [#16277](https://github.com/AliceO2Group/AliceO2/pull/16277) 2026-12-07: SV study: --full-output writes V0s with the raw clusters of their prongs by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16253](https://github.com/AliceO2Group/AliceO2/pull/16253) 2026-12-07: TPC SCD: initInverse fits the exact inverse correction by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16300](https://github.com/AliceO2Group/AliceO2/pull/16300) 2026-12-09: Align: GBL scattering with the log term of the whole trajectory; q/p as the GBL curvature parameter by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16297](https://github.com/AliceO2Group/AliceO2/pull/16297) 2026-12-09: TOF: let the clusterizer process several TFs at once by [@ktf](https://github.com/ktf)
- [#16319](https://github.com/AliceO2Group/AliceO2/pull/16319) 2026-12-10: [ALICE3] IOTOF: Add time update in hit propagation by [@maciacco](https://github.com/maciacco)
- [#16291](https://github.com/AliceO2Group/AliceO2/pull/16291) 2026-12-10: CTF Entropy Encoders: Move pipelines out of headers and place them in a separate cxx file, to compile only once, and in parallel by [@davidrohr](https://github.com/davidrohr)
- [#16322](https://github.com/AliceO2Group/AliceO2/pull/16322) 2026-12-10: ITS: GPU: fix slow CUDA compilation of TrackingKernels.cu by [@cima22](https://github.com/cima22)
- [#16317](https://github.com/AliceO2Group/AliceO2/pull/16317) 2026-12-10: ITS/MFT: fix connected cluster being split in two by the clusterer by [@shahor02](https://github.com/shahor02)
- [#16315](https://github.com/AliceO2Group/AliceO2/pull/16315) 2026-12-10: TPC: give each DPL stream its own entropy decoder by [@ktf](https://github.com/ktf)
- [#16316](https://github.com/AliceO2Group/AliceO2/pull/16316) 2026-12-10: TPC: keep the mean map when the linear lumi scale is 0 by [@matthias-kleiner](https://github.com/matthias-kleiner)
- [#16242](https://github.com/AliceO2Group/AliceO2/pull/16242) 2026-12-11: TPC_MC: dEdx transfer function correction in the simulation by [@tubagundem](https://github.com/tubagundem)
- [#16313](https://github.com/AliceO2Group/AliceO2/pull/16313) 2026-12-11: TPC: sector edge fluctuation correction with two maps per sector by [@matthias-kleiner](https://github.com/matthias-kleiner)
## Changes in Framework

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
- [#16310](https://github.com/AliceO2Group/AliceO2/pull/16310) 2026-12-08: DPL MCP: add compare_trains and fix the hyperloop per-device metrics by [@ktf](https://github.com/ktf)
- [#16311](https://github.com/AliceO2Group/AliceO2/pull/16311) 2026-12-08: DPL MCP: optional tools over a local database of AliEn per-job data by [@ktf](https://github.com/ktf)
- [#16274](https://github.com/AliceO2Group/AliceO2/pull/16274) 2026-12-09: DPL: do not report the timeslices of an ended source lane as dropped by [@ktf](https://github.com/ktf)
- [#16282](https://github.com/AliceO2Group/AliceO2/pull/16282) 2026-12-09: DPL: keep the run loop going until in-flight streams finish by [@ktf](https://github.com/ktf)
- [#16328](https://github.com/AliceO2Group/AliceO2/pull/16328) 2026-12-10: DPL: add a SlotArena by [@ktf](https://github.com/ktf)
- [#16320](https://github.com/AliceO2Group/AliceO2/pull/16320) 2026-12-10: DPL: do not relay past a message of a channel which waits by [@ktf](https://github.com/ktf)
- [#16312](https://github.com/AliceO2Group/AliceO2/pull/16312) 2026-12-10: DPL: dump the rate limiting and drop metrics to performanceMetrics.json by [@ktf](https://github.com/ktf)
- [#16321](https://github.com/AliceO2Group/AliceO2/pull/16321) 2026-12-10: DPL: lock the relayer where the loop prunes and moves the oldest input by [@ktf](https://github.com/ktf)
- [#16324](https://github.com/AliceO2Group/AliceO2/pull/16324) 2026-12-10: DPL: offer resources based on the metrics just received by [@autumn-mck](https://github.com/autumn-mck)
- [#16327](https://github.com/AliceO2Group/AliceO2/pull/16327) 2026-12-10: DPL: run only the dispatch on a worker thread by [@ktf](https://github.com/ktf)
- [#16332](https://github.com/AliceO2Group/AliceO2/pull/16332) 2026-12-11: DPL Analysis: do not wrap the metadata bounds check in the native AOD reader by [@ktf](https://github.com/ktf)
- [#16333](https://github.com/AliceO2Group/AliceO2/pull/16333) 2026-12-11: DPL: keep every payload when consuming existing inputs by [@ktf](https://github.com/ktf)
- [#16335](https://github.com/AliceO2Group/AliceO2/pull/16335) 2026-12-12: DPL: consume timeslice offers at reader start by [@autumn-mck](https://github.com/autumn-mck)
- [#16334](https://github.com/AliceO2Group/AliceO2/pull/16334) 2026-12-12: DPL: do not drop the timeslices left in a disposed offer by [@autumn-mck](https://github.com/autumn-mck)
## Changes in Generators

- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
- [#16303](https://github.com/AliceO2Group/AliceO2/pull/16303) 2026-12-07: Improve CPU accounting of external generators by [@sawenzel](https://github.com/sawenzel)
## Changes in Steer

- [#16238](https://github.com/AliceO2Group/AliceO2/pull/16238) 2026-12-03: Fix charges and baryon numbers of several special particles by [@sawenzel](https://github.com/sawenzel)
## Changes in Utilities

- [#16271](https://github.com/AliceO2Group/AliceO2/pull/16271) 2026-12-03: Fix CMake and compiler and ROOT dictionary warnings by [@davidrohr](https://github.com/davidrohr)
