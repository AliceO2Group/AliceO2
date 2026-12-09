Run time compilation is a feature of the GPUReconstruction library, which can recompile the GPU code at runtime, and apply some optimizations and changes. It is supported for CUDA, HIP, OpenCL (SPIR-V), and the CPUDevice debug backend (`--gpuType CPUDEVICE`), the particularities of the backends are described in the sections at the end.

The changes that can be applied are:
- `constexpr` optimization: configuration values that are constant during the processing are replaced by `constexpr` expressions, which allows the compiler to optimize the code better. Benchmarks in 2024 habe shown 5% performance improvement with CUDA and 2% improvement with HIP.
- Disabling of unused code, in particular this is currently used to remove the TPC code for V/M shape correction during online processing, simplifying the code, and yielding better compiler optimization, for a 20%-30% speedup on the MI50 GPUs.
- Use different GPU constant parameters / launch bounds: These are tuning parameters, which are architecutre-dependent. The default values are taken from the first architecture the GPU code is compiled for in the normal compilation phase. If the architecture we are running on is different, different parameters can be loaded for RTC.
- Compiling for different target architectures. This allows us to enable running on hardware, for which the code was not compiled in the original compilation.

Generally, RTC is enabled via the `--RTCenable` flag for the standalone benchmark, or via the `GPU_proc_rtc.enable=1` `configKeyValue` for O2.
For a list of RTC options, please see the block `GPUSettingsProcessingRTC` in [GPUSettingsList.template](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/GPUTracking/Definitions/GPUSettingsList.template).

Caching the output:
- The RTC output can be cached and reused, so that when running multiple times, compilation is not repeated. This is enabled via the `--RTCcacheOutput` setting. The folder to store the cache files can be selected via `--RTCTECHcacheFolder` and with `--RTCTECHcacheMutex` (default: enabled), a file-lock mutex (`cache_<backend>.lock`, one per backend) can be used to synchronize access to the cache folder. Each backend can have multiple cache files `rtc.<backend>.cache.<id>`, where the id is derived from the SHA1 hashes below, so that switching between configurations does not require recompilation; when a new cache file is written, only the `--RTCTECHcacheSize` (default 10, 0 = no limit) most recent files of the backend are kept. After writing a cache file, the symlink `rtc.<backend>.cache.latest` is set to it. If no cache file for the current id exists, the file the symlink points to is tried (`--RTCTECHcacheLoadLatest`, default: enabled), and used if its hashes match, e.g. when the id changed although the content did not (padding of the settings struct). The cached code is checked against the to-be-compiled source code with SHA1 hashes, and only if the code is not change the cache is used, otherwise the code is recompiled and the cache updated. It is possible to force using outdated cache files via the `--RTCTECHignoreCacheValid` option; in this case the cache file is `rtc.<backend>.cache` without id, and old cache files are not removed.

For chaning the launch bounds and other parameters, please consider `--RTCTECHloadLaunchBoundsFromFile` (and `--RTCTECHprintLaunchBounds`), which can launch a parameter set which can be created via [dumpGPUDefParam.C](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/GPUTracking/Standalone/tools/dumpGPUDefParam.C). A set of default parameters is stored in `[INSTALL_FOLDER]/share/GPU`. Individual parameters can be overridden with `--RTCTECHoverrideRTCParameters 'name=value;name2=value2'` (kernel names as in `GPUParameters.csv` for launch bounds, otherwise the parameter name).

The code is compiled either in one compilation per kernel or in one compilation for all kernels, steered by `--RTCcompilePerKernel` (default -1 = the backend's default, see below). The compilations run in parallel.

It is possible to select a different target architecture for the compilation via `--RTCTECHoverrideArchitecture`, and the compilation can be prepended by a command with `--RTCTECHprependCommand`, e.g. for CPU pinning. See for example [dpl-workflow.sh](https://github.com/AliceO2Group/AliceO2/blob/80a80a17f5a1d9cb77743e2a39b15b653fe1a4f9/prodtests/full-system-test/dpl-workflow.sh#L335).

`--RTCdeterministic` enables the [Deterministic Mode](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/documentation/deterministic-mode.md) (compile-time setting) for RTC. Usually you don't need to bother, as for the deterministic mode it is autoenabled from `--PROCdeterministicGPUReconstruction`, but the explicit `--RTCdeterministic` is available for tests.

For testing and debugging: `--RTCTECHrunTest 1` / `2` runs the compilation as test (2: exit afterwards), `--RTCTECHkeepTempFiles 1` keeps the generated source and binary files (e.g. for gdb), and the environment variable `O2_GPU_RTC_OVERRIDE_CMD` replaces the compiler command.

Finally, `--RTCoptConstexpr` and `--RTCoptSpecialCode` enable the constexpr and code removal optimizations. For an example how the TPC V/M shape corrections are removed, see [TPCFastTransform.h](https://github.com/AliceO2Group/AliceO2/blob/fc3ace17eca580c338751163ef4528e3ec47f9d6/GPU/TPCFastTransformation/TPCFastTransform.h#L445).

# Backends

All backends compile a source file that is preprocessed at build time and embedded in the library, together with the compiler command and flags. At run time, the RTC parameter code (configuration values as `constexpr`, launch bounds, defines) is prepended, and the result is compiled with the embedded command. The compiler must therefore be available at run time at the path it had in the build (or be replaced via `O2_GPU_RTC_OVERRIDE_CMD`).

## CUDA and HIP

- The source is preprocessed with the device compiler (`nvcc` / `hipcc`, the HIP backend is generated from the CUDA one), the kernel entry points are generated separately and appended, and the result is compiled to a fatbin / code object, which is loaded as module.
- The code is compiled for the target architectures of the build (`CUDA_COMPUTETARGET` / `HIP_AMDGPUTARGET`), they can be replaced with `--RTCTECHoverrideArchitecture` (e.g. to run on an architecture the build does not include), and the warp size with `--RTCoverrideWarpSize`.
- HIP needs the `AMD_EUS_PER_CU` parameter of the architecture for the launch bounds; if it is not in the parameters of the architecture, it must be given with `--BACKENDoverrideEUSperCU`.
- Default: one compilation per kernel (`--RTCcompilePerKernel 1`), which also allows compiling the kernels listed for no-fast-math individually without fast math; `0` compiles all kernels together.
- With the CMake setting `GPUCA_RTC_NO_COMPILED_KERNELS` (per-kernel compile mode), the CUDA library is built without compiled kernels and can only run with RTC.

## CPUDevice

- The device code is compiled with the host compiler and the host compiler flags into a shared library, which is loaded with `dlopen`; only the kernel entry points are exported. Linux only.
- The kernels run with one thread per block (the device code is compiled for a single thread), so this is a functional test of the device code path, not a performance measurement. Kernels that require several threads per block use the host-compiled version.
- Without RTC, CPUDevice must run with the CPU kernel parameters; with RTC, other launch bounds and parameters can be used, e.g. via `--RTCTECHoverrideRTCParameters`, which also changes the host side consistently. This allows testing compile-time parameters of the GPU code without rebuilding.
- Default: one compilation per kernel (`--RTCcompilePerKernel 1`), `0` is supported as well.

## OpenCL

- Requires the SPIR-V build of the OpenCL code (`OPENCL_ENABLED_SPIRV`); not available when compiling from sources (`--BACKENDcompileFromSources`) or with OpenCL platforms < 2.1.
- The kernel source `GPUReconstructionOCL.cl` is preprocessed at build time by the Clang of the build, including the kernel definitions (they cannot be generated in host code, since they depend on the OpenCL address-space macros). At run time it is compiled by the same Clang to SPIR-V of the version of the build (`GPUCA_OCL_SPIRV_VERSION`), and the result is loaded with `clCreateProgramWithIL` in place of the SPIR-V embedded at build time. The compilation takes a few seconds.
- Only one compilation for all kernels is supported (`--RTCcompilePerKernel 0`, the OpenCL default; 1 is rejected), so the RTC program has exactly the kernels of the embedded SPIR-V.
- The build flags are embedded: the OpenCL C++ flags and the math flags of the build, or with `--RTCdeterministic` the no-fast-math flags (plus `-ffp-contract=off` for Clang). The same math flags are passed to `clBuildProgram`, which compiles the SPIR-V for the device.
- OpenCL code is C++17 and has no system headers; the RTC parameter code therefore provides its own integer types. Configuration arrays (e.g. `errorsCECrossing`) are not made `constexpr` for OpenCL, since neither `__constant` arrays nor static `constexpr` member arrays can be used through generic pointers; the other configuration values are.
- Example: `./ca -e o2-pbpb-5 -g --gpuType OCL --RTCenable 1 --RTCcacheOutput 1`; with pocl as runtime also `--PROCgpuDeviceOnly 0`.
