# Benchmarking a range of commits

Three Python scripts in [GPU/GPUTracking/Standalone/scripts](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/GPUTracking/Standalone/scripts) measure the performance and the physics results of the GPU reconstruction for every commit in a range, using the standalone benchmark (see [build-standalone.md](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/documentation/build-standalone.md)), and summarize the results:

| Script | Purpose |
|--------|---------|
| `benchmarkCommits.py` | Checks out, builds and benchmarks every commit of a range, stores the outputs per commit. |
| `benchmarkAnalyze.py` | Parses the outputs of all benchmarked commits, writes a CSV file, an HTML table with the changes marked, and plots. |
| `benchmarkCleanup.py` | Removes the results of commits outside a range. |

All scripts work on a result folder `RESULT_DIR`, which must contain a folder `benchmarkResults`. The results of a commit are stored in `RESULT_DIR/benchmarkResults/<full commit hash>/`.

# 1. benchmarkCommits.py

```
benchmarkCommits.py RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...]
```

- `RESULT_DIR`: folder containing `benchmarkResults`.
- `STANDALONE_DIR`: installation folder of a standalone build (as created by `build.sh`): it must contain the `build` folder, a makefile, a symlink `config.cmake` to the config file, and a symlink `src` to the sources in the O2 repository. The sources must have no uncommitted changes.
- `FIRST_COMMIT`, `LAST_COMMIT`: any git revisions (hash, branch, tag, `HEAD~2`, ...). The range consists of `FIRST_COMMIT` and all commits up to `LAST_COMMIT` (`git rev-list FIRST_COMMIT..LAST_COMMIT`), both included. A reversed order is accepted.
- `ca options`: additional options for all `./ca` runs, e.g. `-g --gpuType CUDA`.

It must be run in the environment of the standalone build (`prepare.sh` sourced).

Environment variables:
- `BENCHMARK_QA_ARGUMENTS`: if set, its content (split like a shell command line) replaces the `ca options` for the QA run. If set but empty, the QA run gets no additional options.
- `BENCHMARK_QA_RUNDIR`: if set, a second standalone folder (same requirements as `STANDALONE_DIR`, its `src` must point to the same sources) used for the QA run. It has its own `config.cmake` (e.g. CPU only, or other compile options), and both builds stay incremental.

Procedure:
- Commits that already have a folder in `RESULT_DIR/benchmarkResults` are skipped, so an interrupted run can be continued, and a range can be extended. A commit is written to `<hash>.tmp` and renamed to `<hash>` when all its runs are done, an interrupted commit is redone (its `.tmp` folder is removed).
- `make clean` is run once in the standalone folder(s) before the first commit.
- Per commit: check out the commit (detached), `make -j` in `STANDALONE_DIR`, run the benchmarks, if `BENCHMARK_QA_RUNDIR` is set `make -j` there, run the QA.
- At the end, the original branch / commit of the sources is checked out again. The build stays at the last benchmarked commit.

Runs (`RUNS` in the script, each with the `ca options` added):

| Run | Options | Used for |
|-----|---------|----------|
| `pipelined` | `--PROCdoublePipeline --runs 10 -e reference_50kHz` | Number of tracks, wall time per event |
| `taskTimes` | `--runs 5 -e reference_50kHz --PROCrecoTaskTiming 1` | Time per reconstruction step |
| `kernelTimes` | `--runs 5 -e reference_50kHz --debug 1` | Time per kernel |
| `qa` | `-e sim-pbpb-50 --qa --QAplotsDir plotsBenchmark` | MC-based tracking QA (efficiency, clone / fake rate, cluster attachment) |

Files in the commit folder:
- `config.cmake` (copy of the config file), `config.cmake.qa` (copy of the config file of the QA folder, if `BENCHMARK_QA_RUNDIR` is set), `command.txt` (the commands of all runs).
- `<run>.txt`: output of the run, renamed to `<run>.failed` if the run returned an error. A failed build in the QA folder writes the build log to `qa.failed`.
- `compilation.failed`: build log, if the build failed (no runs then).
- `plots`: the QA plots. The QA writes them to `plotsBenchmark` in the run folder, the script exits at start if this folder exists already.

The script checks out other commits in the source tree, including possibly other versions of itself. This is safe, since Python has compiled the whole script before it runs.

# 2. benchmarkAnalyze.py

```
benchmarkAnalyze.py RESULT_DIR GIT_REPO [OPTIONS]
```

- `GIT_REPO`: the O2 repository, used to order the commits by date (commit date, then author date) and to get the commit messages. Commits not found there are excluded with a warning.
- `OPTIONS`: comma separated, no spaces:
  - `allcommits`: keep commits whose compilation failed (dropped by default).
  - `allsteps`: keep the `Total Wall` step and the steps whose maximum is below 1 % of the pipeline time per event (dropped by default).
  - `allkernels`: keep the kernels whose maximum is below 0.1 % of the pipeline time per event (dropped by default).
  - `minKernelTime=n`: drop the kernels whose maximum is below n us instead.
  - `kernelFilter=xxx`: keep only kernels whose name contains xxx.

Values taken from the outputs:
- `pipelined.txt`: average number of output tracks, pipeline wall time per event.
- `taskTimes.txt` (last run): total and CPU time per step, DMA transfer times.
- `kernelTimes.txt` (last run): time per kernel.
- `qa.txt`: efficiency, clone and fake rate (average over the pt bins) of primary findable and of all secondary tracks; fractions of correctly attached (also their number), fake attached, adjacent and fake adjacent clusters.

Output files in `RESULT_DIR`:
- `benchmarkResults.csv`: one line per commit with all values.
- `benchmarkResults.html`: table with one row per commit, column groups commit (number, message), physics (tracks, QA), pipeline time, step times, kernel times (sorted by their time in the last commit). Hovering over a value shows the column name, the previous value and the change. Commit numbers in red mark failed builds or runs. The last row shows the change between the first and the last commit (difference in percent points for percentages, relative change in percent otherwise).
- `benchmarkPlots.html`: interactive plots of pipeline time, step times, the slowest kernels, QA efficiencies / rates and QA cluster fractions (the QA values as change relative to the first commit, curves offset by one grid line).
- `benchmarkPlot_{pipeline,steps,kernels,qa_tracks,qa_clusters}.pdf`: the same plots, only if matplotlib is available (e.g. in the `prepare.sh` environment).

Marking of changes in the table (thresholds per category in `THRESHOLDS` at the top of the script, also printed in the HTML page):
- Text in red / green (blue for columns without a preferred direction, e.g. the number of tracks): significant change to the previous commit with a value. Such a jump resets the trend detection.
- Background in light red / green: gradual trend of at least `TREND_FACTOR` (2) times the threshold, relative to the lowest / highest value since the last reset. It is marked from the commit after that value on, until the first commit going in the other direction.
- The last row is marked with the threshold criterion between first and last commit only.

# 3. benchmarkCleanup.py

```
benchmarkCleanup.py RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [RUN]
```

Removes all commit folders in `RESULT_DIR/benchmarkResults` that are not in the range `FIRST_COMMIT` .. `LAST_COMMIT` (same definition as for `benchmarkCommits.py`, both included). Without `RUN`, it only lists the folders that would be removed.

# 4. Example

```
mkdir -p /data/bench/benchmarkResults
cd /path/to/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh   # folder with O2 and the aliBuild sw folder
BENCHMARK_QA_RUNDIR=/path/to/standalone-qa BENCHMARK_QA_ARGUMENTS="" benchmarkCommits.py /data/bench /path/to/standalone dev~50 dev -g --gpuType CUDA
benchmarkAnalyze.py /data/bench /path/to/O2
benchmarkCleanup.py /data/bench /path/to/O2 dev~20 dev       # list folders outside the range
benchmarkCleanup.py /data/bench /path/to/O2 dev~20 dev RUN   # remove them
```
