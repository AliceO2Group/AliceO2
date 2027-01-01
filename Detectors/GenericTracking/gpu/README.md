<!-- doxy
\page refDetectorsGenericTrackingGPU GenericTracking GPU kernels
/doxy -->

# GenericTracking's GPU kernels

GenericTracking runs its tracking and decay fits on CUDA and HIP through the device libraries
`O2::GTrkGPUCUDA` and `O2::GTrkGPUHIP`, built in this directory. O2's GPU library links them
(`GPU/GPUReconstruction/cuda`, `hip`) and hands them out through
`GPUReconstruction::GetGenericTrackingRuntime`. This page describes how their kernels are compiled,
how that relates to O2's GPU framework, and what is planned.

## One unit per kernel

Every kernel is compiled in a translation unit of its own, as O2's GPU framework compiles the TPC's
kernels in its per-kernel mode (`GPUCA_KERNEL_COMPILE_MODE=1`). Each kernel then gets its own launch
parameters, and the build spreads the kernels over all compile jobs instead of a few very large units.

The pieces:

- **The kernel list**, `kernels.cmake`: one `gtrk_add_kernel` line per kernel, written by hand. A
  line names the kernel, its launcher (`forEach`, `forEach<lanes>` or `launchGrid`), the body (a
  device functor type) and the headers that define it, not one that only includes them: the unit
  parses all of it. `LAYOUTS` expands a line into one kernel
  per detector layout, and `KLAYOUTS` into one per chain length, so a kernel that does not depend on
  the layout is compiled once per distinct length. `TEST` marks the kernels the device test library
  needs too; that library's own kernels are listed in `test/kernels.cmake`.
- **Kernels shared by variants:** every template parameter of a body compiles its kernel again for each
  of its values, whether or not the code depends on it. In a flat run (`FlatStage.cuh`) only the
  kernel that tests the candidates takes the stage; the kernels that count, list and record them take
  its walk (`TrackletWalk`, `TripletWalk`), so the stage variants with the same walk share them.
- **The generator**, `GTrkKernels.cmake`: from each line it writes `kernels/krnl_<name>.cu` into the
  build tree from the template `cuda/KernelUnit.cu.in`. A unit holds the kernel `krnl_<name>`, which
  is also what profilers and the resource reports show, its `KernelEntry` (block size and launch),
  and the explicit instantiation of its launcher.
- **The launcher boundary**:
  - `DeviceAlgorithms.cuh` only declares `forEach` and `launchGrid`. `KernelLaunch.cuh` defines them,
    and only kernel units may include it (it refuses to compile anywhere else).
  - The orchestration units (`DeviceTracker<layout>.cu`, `DeviceSecondaryVertexFitter<layout>.cu`,
    `DeviceBackend.cu`) call the launchers and link against the instantiations. They still compile
    the library calls themselves (CUB's scans, sorts and selects).
  - If a line is missing, the library's link fails and names the launcher to add.
  - `checkKernelUnits.sh`, run as a test, checks the other direction: every kernel unit defines
    exactly one launcher and one kernel (a unit whose line holds only on some architectures, `IF`,
    holds neither elsewhere), no other unit holds one, and no listed kernel goes unused.
- **The bodies** live in headers that kernel units can include without the host stages:
  - `ElementBodies`, `StageBodies`, `FlatBodies`, `TrackerBodies`, `RoadBodies`, `RoadSummaryBodies`,
    `TrackSelectionBodies`, `SliceBodies`, `SeedingVertexBodies`, `PathBodies`, `CopyBodies`, and
    `SecondaryFitBodies` for the decay fits;
  - the algorithm headers in `tracking/include` and `vertexing/include` for the bodies they define.

### Launch parameters

`KernelParameters.csv` uses the format of O2's `GPUParameters.csv`. It is converted with O2's own
`csv_to_json.sh` at configure time.

- **`LB` rows** give a kernel's launch bounds in O2's form: a block size, or a block size and
  blocks per multiprocessor. Both backends take them as O2's kernels do (`GPUCA_KRNL_REG_DEFAULT`):
  - the block size is the launch's (`GPUCA_GET_THREAD_COUNT`), and the compiler builds for blocks
    of that size. Without a bound, hipcc builds for its default maximum block size (typically 1024
    threads); given the smaller block, it may allocate more registers per thread;
  - blocks per multiprocessor ask for that residency. On CUDA the compiler derives a register limit
    from it: with the table's 64-thread blocks, ten blocks per multiprocessor allow up to 96
    registers per thread and eight allow 128. On HIP they become waves per execution unit.
- **What the table holds:** blocks of 64 everywhere; on CUDA the tracker's kernels at `[64, 10]`,
  the MFT-specific (`LAYOUTS`) tracker kernels at `[64, 8]`, in the CUDA architectures' columns, so
  that HIP keeps plain blocks of 64 (a blocks value made the follow spill more on HIP). The library
  calls' kernels use the launch bounds their libraries provide, where present.
- **Row lookup:** a kernel takes the first row that has an entry among its own name,
  `<group>_<layout>`, `<group>` and `default`. A kernel per chain length (`KLAYOUTS`) serves every
  layout of that length and skips `<group>_<layout>`.
- **Architectures:** an architecture column (`AMPERE`, `ADA`, `BLACKWELL`, `VEGA`, `MI100`, ...)
  overrides the `default` column in a build whose first target is that architecture
  (`GPUCA_GPUTYPE_<arch>`, as O2 sets it). One column serves a whole build: a CUDA build for
  sm_80 and sm_120 reads the `AMPERE` column for both.

### Keeping host code out of kernel units

A kernel unit compiles one kernel and, on the host, its launcher, but each unit pays its own front
end: one parse for the host and one per GPU target. So its headers must not drag in the host stages.
This follows the way O2's GPU code is split:

- **O2's marker:** `KernelUnit.cu.in` defines `GPUCA_GPUCODE_COMPILEKERNELS`, the macro O2's own
  kernel units define. It then includes the system headers that O2's headers leave to such a unit, as
  `GPUReconstructionCUDAIncludesSystem.h` does for O2's own units, but CUB and thrust: no kernel unit
  makes a library call. The one body that uses O2's block collectives (`SummarizeLevels`,
  `RoadSummaryBodies.cuh`) includes them itself, as O2's prelude would.
- **Fences:** the host stage classes, the host's results and helpers, and their includes (the
  bounded allocator, profiling, host algorithms, the CPU backend, the device arena and storage) sit
  behind `#ifndef GPUCA_GPUCODE_COMPILEKERNELS`. A class both sides use reads the same in every unit:
  a host-only member (a flat run's `beginChunk`, a stage's constructor from the host's outputs) is
  declared in the class, with the host types it names declared ahead, and defined behind the fence.
- **Guards:** the host-only headers stop with an `#error` when a kernel unit includes them.
- **Include directories:** the kernel units see the directories they include from
  (`GTRK_KERNEL_HEADERS` and `GTRK_KERNEL_SYSTEM_HEADERS` in `CMakeLists.txt`), not those of every
  library the device library links: a compiler tries them one after the other for every include, for
  the host and again for each architecture. A new include from another O2 module needs its directory added there.
- **Shared types:** what both sides need stays visible to both, such as the row numbering
  (`StageRows`) and the column views (`ColumnsView`, `ColumnsConstView` in `Base/Columns.h`).
- **Binary search:** `partitionPoint` comes from O2's `GPUCommonAlgorithmCore.h`, which holds O2's
  sorts, `swap` and `partitionPoint` without thrust and CUB. The full `GPUCommonAlgorithm.h` includes
  it.

### Size and memory of the build

- **Compression:** every device image is compressed (CUDA `-Xfatbin=-compress-all`, HIP
  `--offload-compress`). A kernel's unit holds a small image, and by default fatbinary compresses only
  large ones while clang compresses none. HIP unpacks its code once per process when it is first
  used, which takes a fraction of a second.
- **The large units:** a compile job of a decay fit (`secondary_fit_device::Fit`) takes many times
  the memory of the other units', mostly in ptxas. `gtrk_kernel_objects` compiles a library's kernel
  units as the object library `<library>-kernels`, with the library's own flags, and those
  `kernels.cmake` marks with `GTRK_KERNEL_LARGE`, the fits, as `<library>-large` in a Ninja job pool
  of its own, `gtrk_large`. It is sized as O2's `analysis` pool (O2's `CMakeLists.txt`), but for
  at most 4 GB per job: one job per 4 GB of the build machine's memory beyond 4 GB (its memory, not a
  container's limit), or `GTRK_LARGE_COMPILE_POOL`.
  - The pool bounds only the jobs in it; all other units share the build's normal `-j`.
- **Unit size:** the decay fit's line search, `evaluate` and `minimise` are out of line on the device
  (`GPUdnii()`). Inlined at every caller, they made a fit unit too large for ptxas.

## Relation to O2's GPU framework

O2's framework (`GPU/GPUTracking/kernels.cmake`, `o2_gpu_add_kernel` in
`GPU/GPUTracking/cmake/kernel_helpers.cmake`) registers kernels into the global list
`O2_GPU_KERNELS`.

- **Its kernel model:** its kernels are classes with
  `template <int32_t iKernel> GPUd() static void Thread(nBlocks, nThreads, iBlock, iThread, smem, processors, args...)`.
  They read their data from the processors in `GPUConstantMem`, and they are compiled one file per
  kernel or all in one file, depending on `GPUCA_{CUDA,HIP}_COMPILE_MODE` (its relocatable-device-code
  mode is refused).
- **What this directory takes from it:**
  - the parameter format and its converter;
  - the kernel-unit macro `GPUCA_GPUCODE_COMPILEKERNELS` and the launch-bound macros
    (`GPUReconstructionKernelMacros.h`);
  - the `krnl_<name>` naming;
  - the sizing of a job pool by the machine's memory;
  - O2's common GPU headers (`GPUCommonDef.h`, `GPUCommonMath.h`, `GPUCommonAlgorithmCore.h`).
- **What it does not take:** it registers no kernels in `O2_GPU_KERNELS`. GenericTracking's kernels
  are templates over a body functor and a detector layout, with their data in the functor and not in
  `GPUConstantMem`. They are launched from GenericTracking's own runtime (`DeviceRuntime`, streams
  and arena), not from `GPUReconstruction`'s kernel calls.
- **Where they meet:** `GPUReconstruction` creates GenericTracking's runtime on its device. The GPU
  workflow then runs GenericTracking's ITS and MFT tracking after the TPC's.

The structure is laid out so that GenericTracking can plug into the framework once the framework
accepts kernels from outside `GPU/`:

- one named kernel per unit;
- one list;
- launch parameters looked up by kernel name, in O2's format.

## Plans

- **Kernels in O2's framework:** register the kernel list in `O2_GPU_KERNELS`, or let the framework
  take a second list from outside `GPU/`, once it accepts kernels whose data are not in
  `GPUConstantMem`. The launch would then go through the framework's kernel calls, and the parameters
  through its `GPUParameters`.
- **Launch-bound tuning per architecture:** fill the architecture columns of `KernelParameters.csv`
  from measurements, as O2 does for the TPC. The table and the per-kernel units already allow one value per kernel and build
  architecture; values per target within one multi-architecture build would need their own
  branches in the kernel units.
- **Run-time compilation:** recompile the kernels at run time with O2's RTC (constant configuration,
  other launch bounds, other architectures). This needs a kernel unit's headers to reach only what RTC
  can compile. The host-code fences are the first step; the standard headers the device code uses
  (`<span>`, `<limits>`, `<bit>`, `<algorithm>`, `<utility>`) and memlayout still need checking
  against RTC.
- **OpenCL and Metal:** these need GenericTracking's own device-wide scans, sorts and selects, since
  CUB and hipCUB exist only on CUDA and HIP. They also need O2's GPUCommon types in place of
  `std::span`, `std::array` and lambdas in device code.
- **Generic helpers in O2:** the element functors (`Iota`, `Gather`, `MaxOf`, the index predicates,
  `CopyEach`) stay here as long as O2 has no launcher that takes a functor like `forEach`. If it gets
  one, they belong in O2's common GPU algorithms.
