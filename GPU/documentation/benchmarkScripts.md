# Benchmarking a range of commits

Four Python scripts in [GPU/GPUTracking/Standalone/scripts](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/GPUTracking/Standalone/scripts) measure the performance and the physics results of the GPU reconstruction for every commit in a range, using the standalone benchmark (see [build-standalone.md](https://github.com/AliceO2Group/AliceO2/blob/dev/GPU/documentation/build-standalone.md)), and summarize the results:

| Script | Purpose |
|--------|---------|
| `benchmarkCommits.py` | Checks out, builds and benchmarks every commit of a range, stores the outputs per commit. |
| `benchmarkAnalyze.py` | Parses the outputs of all benchmarked commits, writes a CSV file, an HTML table with the changes marked, and plots. |
| `benchmarkCleanup.py` | Removes the results of commits outside a range. |
| `benchmarkQAFromROOT.py` | Adds the efficiency / clone / fake rate lines to old QA outputs that lack them. |

All scripts work on a result folder `RESULT_DIR`, which must contain a folder `benchmarkResults`. The results of a commit are stored in `RESULT_DIR/benchmarkResults/<full commit hash>/`.

# 1. benchmarkCommits.py

```
benchmarkCommits.py RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...]
```

- `RESULT_DIR`: folder containing `benchmarkResults`.
- `STANDALONE_DIR`: installation folder of a standalone build (as created by `build.sh`): it must contain the `build` folder, a makefile, a symlink `config.cmake` to the config file, and a symlink `src` to the sources in the O2 repository. The sources must have no uncommitted changes, unless `HOOK_BEFORE_CHECKOUT` is set (then the hooks are responsible for them).
- `FIRST_COMMIT`, `LAST_COMMIT`: any git revisions (hash, branch, tag, `HEAD~2`, ...). The range consists of `FIRST_COMMIT` and all commits up to `LAST_COMMIT` (`git rev-list FIRST_COMMIT..LAST_COMMIT`), both included. A reversed order is accepted.
- `ca options`: additional options for all `./ca` runs, e.g. `-g --gpuType CUDA`.

It must be run in the environment of the standalone build (`prepare.sh` sourced).

Environment variables:
- `BENCHMARK_QA_ARGUMENTS`: if set, its content (split like a shell command line) replaces the `ca options` for the QA run. If set but empty, the QA run gets no additional options.
- `BENCHMARK_QA_RUNDIR`: if set, a second standalone folder (same requirements as `STANDALONE_DIR`, its `src` must point to the same sources) used for the QA run. It has its own `config.cmake` (e.g. CPU only, or other compile options), and both builds stay incremental.
- `REDO_COMMITS`: comma-separated list of commits (any git revision) in the range, or `ALL` for all commits of the range, which are processed again like new commits even if they have results: their result folder is removed when the commit is processed. As in a normal run, a commit for which nothing was compiled is not benchmarked again (it gets `nochange.txt`, except for the first built commit of a run without reference build, see below).
- `HOOK_BEFORE_CHECKOUT`, `HOOK_AFTER_CHECKOUT`: shell commands run in the top folder of the git repository before / after every `git checkout` (the commits of the range, the reference build of the last skipped commit, and the final restore of the original branch).
- `HOOK_AFTER_BUILD`: shell command run in `STANDALONE_DIR` after every successful build there (incl. the reference build), not after the build in `BENCHMARK_QA_RUNDIR`.
- The hooks get the commit hash in the environment variable `BENCHMARK_COMMIT` (for the final restore the original branch name or hash). A non-zero return value of a hook stops the script like a failing git command: the source is restored (with the checkout hooks), the commit being processed keeps `running.tmp` and is redone at the next run.

Recommended setup:
- `STANDALONE_DIR`: an optimized build (`GPUCA_BUILD_DEBUG 0`) for the performance runs, with `GPUCA_RTC_NO_COMPILED_KERNELS 1` in its `config.cmake` to speed up the builds (the kernels are then only compiled at run time).
- `BENCHMARK_QA_RUNDIR`: a second build folder for the QA, with the GPU backends disabled and `GPUCA_DETERMINISTIC_MODE GPU`, so that the physics results are reproducible and comparable between commits.

Procedure:
- The script takes exclusive locks on the standalone folder(s), `RESULT_DIR`, `RESULT_DIR/benchmarkResults` and the git directory of the sources, so that two `benchmarkCommits.py` do not run on the same folders at the same time; it exits with an error if a lock is held or cannot be taken (e.g. file system without lock support). The locks are only checked by `benchmarkCommits.py` itself: `benchmarkAnalyze.py`, `benchmarkCleanup.py` and git commands are not blocked, so do not clean up or change the checkout while it runs. Progress is written to the terminal and to a temporary `benchmarkCommits-*.log` in each standalone folder and in `RESULT_DIR`. At the end, on Ctrl-C, on `kill` (SIGTERM) and when the terminal is closed (SIGHUP, unless ignored as with `nohup`), the logs are removed and the sources are restored; a running `make` or `ca` is killed together with all its child processes (they run in an own process group).
- Commits that already have a folder in `RESULT_DIR/benchmarkResults` are skipped, so an interrupted run can be continued, and a range can be extended. The folder of a commit contains the file `running.tmp` while the commit is processed; a folder that still contains it was interrupted, and is removed and redone at the next start.
- `make clean` is run once in the standalone folder(s) before the first commit.
- Per commit: check out the commit (detached), `make -j` in `STANDALONE_DIR`, run the benchmarks, if `BENCHMARK_QA_RUNDIR` is set `make -j` there, run the QA.
- If the build of a commit compiles nothing (e.g. only scripts or documentation changed), the binaries and thus the results are the same as for the last benchmarked commit: no runs are done, the folder gets the config copies and `nochange.txt` with the hash of that commit. This is decided from the output of `make`: every rule that is executed prints a progress line `[ n%] ...` (Building / Linking / Generating / ...), while up-to-date targets print only `[ n%] Built target ...`. With `BENCHMARK_QA_RUNDIR`, both builds must compile nothing, once the QA folder has been built in this run (before, only the normal folder decides). If the commit before the first commit to process was already benchmarked (skipped at the beginning of the range, without failed compilation), it is built first in the normal folder only, as reference: the first processed commit can then get `nochange.txt` (with the hash of the commit holding the results, i.e. the hash from the `nochange.txt` of the skipped commit if it has one). Otherwise the first commit built by a run of the script is always benchmarked.
- At the end, the original branch / commit of the sources is checked out again. The build stays at the last benchmarked commit.

Runs (`RUNS` in the script, each with the `ca options` added):

| Run | Options | Used for |
|-----|---------|----------|
| `pipelined` | `--PROCdoublePipeline --runs 10 -e reference_50kHz` | Number of tracks, wall time per event |
| `taskTimes` | `--runs 5 -e reference_50kHz --PROCrecoTaskTiming 1` | Time per reconstruction step |
| `kernelTimes` | `--runs 5 -e reference_50kHz --debug 1` | Time per kernel |
| `qa` | `-e sim-pbpb-50 --qa --QAplotsDir <commit-folder>/plots` | MC-based tracking QA (efficiency, clone / fake rate, cluster attachment) |

Files in the commit folder:
- `config.cmake` (copy of the config file), `config.cmake.qa` (copy of the config file of the QA folder, if `BENCHMARK_QA_RUNDIR` is set), `command.txt` (the commands of all runs).
- `<run>.txt`: standard output of the run, renamed to `<run>.failed` if the run returned an error or crashed. The runs are started with line-buffered output via `stdbuf`, so that the output before a crash is not lost.
- `<run>.error`: standard error of the run (errors and warnings), only if it is not empty. It is kept separate, since such messages would otherwise end up in the middle of the lines that `benchmarkAnalyze.py` parses.
- A failed build in the QA folder writes the build log to `qa.failed`.
- `compilation.failed`: build log, if the build failed (no runs then).
- `nochange.txt`: hash of the last benchmarked commit, if the build compiled nothing (no runs then).
- `skipped.txt`: the commit was explicitly not benchmarked (e.g. because it does not touch `GPU/`); not written by `benchmarkCommits.py`, `benchmarkAnalyze.py` always drops such commits.
- `running.tmp`: only while the commit is processed.
- `plots`: the QA plots, written by the QA directly to this folder (`--QAplotsDir`).

The script checks out other commits in the source tree, including possibly other versions of itself. This is safe, since Python has compiled the whole script before it runs.

# 2. benchmarkAnalyze.py

```
benchmarkAnalyze.py RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [OPTIONS]
```

- `GIT_REPO`: the O2 repository, used for the commit range, the order and the commit messages.
- `FIRST_COMMIT`, `LAST_COMMIT`: the range as for `benchmarkCommits.py` (any git revisions, both included, reversed order accepted). One of them must be an ancestor of the other, otherwise the script exits with an error. Only the commits of this range that have a result folder are shown; result folders of other commits (e.g. versions from before a rebase) are ignored.
- Order of the commits: as `benchmarkCommits.py` processes them (`git rev-list --date-order --reverse`): ancestors before descendants; commits without such a relation, which exist only with merges, by commit date.
- matplotlib is required (available in the `prepare.sh` environment), the script exits with an error at the start without it.
- `OPTIONS`: comma separated, no spaces:
  - `allcommits`: keep commits whose compilation failed, whose runs all failed (neither QA nor timing results), or that compiled nothing (`nochange.txt`); these are dropped by default. Commits whose folder contains `skipped.txt` (explicitly skipped, e.g. commits not touching `GPU/` that were not benchmarked) are always dropped and counted separately.
  - `allsteps`: keep the `Total Wall` and `Prepare` steps (`Prepare` is noisy) and the steps whose maximum is below 1 % of the pipeline time per event (dropped by default).
  - `allkernels`: keep the kernels whose maximum is below 0.1 % of the pipeline time per event (dropped by default).
  - `minKernelTime=n`: drop the kernels whose maximum is below n us instead.
  - `kernelFilter=xxx`: keep only kernels whose name contains xxx.
  - `noqa`: no QA columns (including the QA track count) and no QA plots.
  - `nokernels`: no kernel columns and no kernel plot.
  - `listmissing`: before the analysis, prints author date, hash and the first 150 characters of the commit message of every commit in the range without a result folder (folders still containing `running.tmp` are listed too, marked as such).
  - `externaltimes`: reads `times.csv` from the current directory and adds its wall times per event to the PDF plot `benchmarkPlot_pipeline_date.pdf` (all other plots, the HTML plots and the tables are unchanged). `times.csv` has 2 columns per dataset, `<name> date` (ISO date and time, without time zone = UTC) and `<name> wall time (us)`, e.g. measurements of other GPUs or software versions. The rows of a dataset are sorted by date, and each one is placed at least 1 h after the previous one, as for the commits.

Values taken from the outputs:
- `pipelined.txt`: average number of output tracks (rounded to an integer), pipeline wall time per event.
- `taskTimes.txt` (last run): total and CPU time per step, DMA transfer times.
- `kernelTimes.txt` (last run): time per kernel.
- `qa.txt`: average number of output tracks (rounded to an integer), efficiency, clone and fake rate (average over the pt bins) of primary findable and of all secondary tracks; fractions of correctly attached (also their number), fake attached, adjacent and fake adjacent clusters; number of tracks without inner row (line `Tracks w/o inner row` after the `QA Stats` lines: tracks whose lowest cluster is more than 3 rows above the lowest row of their MC clusters (below row 10), at |phi| < 0.15, the entries of the QA histogram `padrow3`).

Output files in `RESULT_DIR`:
- `benchmarkResults.csv`: one line per included commit with all parsed values. Step and kernel filters, `noqa` and `nokernels` apply only to the HTML table and the plots.
- `benchmarkResults.html`: table with one row per commit, column groups commit (number = position in the git history of the range, so it jumps over commits that are not shown; message), physics (tracks of the pipelined run and of the QA run, QA), pipeline time, step times, kernel times (sorted by their time in the last commit). Hovering over a value shows the column name, the previous value and the change. Commit numbers in red mark failed builds or runs, except for a QA-only failure, which appears in the tooltip and CSV status. The last row shows the change between the first and the last commit (difference in percent points for percentages, relative change in percent otherwise).
- `benchmarkPlots.html`: interactive plots of the total wall time per event (the pipeline time, over the commit number and over the date), step times, the slowest kernels, QA efficiencies / rates and QA cluster fractions. The axis maxima are rounded up to at most 2 non-zero digits (e.g. 980). The x axis is the commit number in the git history; the date plot uses the author date of the first commit, then for each commit max(its author date, date of the previous commit + 1 h). The QA values are shown as change relative to the first commit, curve k starts on grid line k; the left axis has a fixed step per grid line, the step of the right axis (dashed curves) is the smallest value of 1, 1.5, 2, 3, ..., 9 times a power of 10 (at least 0.1 percent points) that fits all right curves into the range of the left axis.
- `benchmarkPlot_{pipeline,pipeline_date,steps,kernels,qa_tracks,qa_clusters}.pdf`: the same plots. The PDF of a plot without data is removed.

Marking of changes in the table (thresholds per category in `THRESHOLDS` at the top of the script, also printed in the HTML page):
- Text in red / green (blue for columns without a preferred direction: the numbers of tracks and the clone rates): significant change to the previous commit with a value. Such a jump resets the trend detection.
- Background in light red / green: gradual trend of at least `TREND_FACTOR` (2) times the threshold, relative to the lowest / highest value since the last reset. It is marked from the commit after that value on, until the first commit going in the other direction.
- Time columns (pipeline time, steps, kernels) are also marked in red / green when the change to the previous commit exceeds `FLUCTUATION_FACTOR` (4) times the average fluctuation of the column and the `minAvg` of the category (100 us for kernels): the average fluctuation is the average absolute change of the previous changes that were not marked, used once more than `FLUCTUATION_MIN_N` (3) of them are averaged. Such a mark resets the trend like a threshold jump; the tooltip shows the average fluctuation and whether the value was marked by it.
- Spikes: a marked increase of a time column (by threshold or fluctuation, of more than `minAvg`) whose next value is back at the level before is shown in orange. It is left out of the series, so the next value is compared to the value before the spike and not marked, and it does not reset the trend. Decreases get no special treatment (a run cannot be faster by chance).
- `min` is the minimum absolute change for the relative threshold: a change is marked if it exceeds `rel` times the previous value and `min`, or `abs` (kernels: 5 % and at least 200 us, or 1000 us). This keeps small kernels and other small values from being marked for tiny absolute changes.
- The last row is marked with the threshold criterion between first and last commit only.
- The QA values (tracks of the QA run, efficiencies, clone / fake rates, cluster numbers and fractions) have no threshold: the QA is expected to be deterministic (see the recommended setup), so any change is marked.
- Folders with `running.tmp` are ignored.

# 3. benchmarkCleanup.py

```
benchmarkCleanup.py RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [RUN]
```

Removes all commit folders in `RESULT_DIR/benchmarkResults` that are not in the range `FIRST_COMMIT` .. `LAST_COMMIT` (same definition as for `benchmarkCommits.py`, both included). It keeps any result referenced by the `nochange.txt` of a kept commit and reports it. It takes no locks: do not run it with `RUN` while `benchmarkCommits.py` is writing to the same result folder. Without `RUN`, it only lists the folders that would be removed.

# 4. benchmarkQAFromROOT.py

```
benchmarkQAFromROOT.py RESULT_DIR [RUN]
```

For results of old commits, whose `qa.txt` lacks the `QA Stats` lines (efficiency, clone and fake rate vs pt, tracks without inner row, read by `benchmarkAnalyze.py`): recomputes the missing ones from the histograms in `plots/output.root` in the same way as the QA, and appends them to `qa.txt`, with a header line saying so. Files that already have the lines are not touched, so it can be run repeatedly. Without `RUN`, it only prints the lines. For each commit it also lists the histograms it needed but did not find in `output.root` (or that the file is missing or unreadable); the lines that can be computed from the others are still appended. Needs PyROOT (`prepare.sh` environment).

- Clone and fake rates come from the histograms of reconstructed, clone and fake tracks. The histogram of the MC tracks is not stored, so the efficiency is taken from the stored efficiency graph (rec / MC per pt bin). The bin averages are exact (all values identical to the original lines in a test on commits that have them); in the total efficiency in brackets, pt bins without reconstructed tracks are missing (not used by `benchmarkAnalyze.py`).
- Tracks without inner row: the number of entries of the histogram `padrow3`, without the percentage (its reference count is not stored).
- Other missing QA values (e.g. cluster counts) are not recovered.

# 5. Example

```
mkdir -p /data/bench/benchmarkResults
cd /path/to/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh   # folder with O2 and the aliBuild sw folder
BENCHMARK_QA_RUNDIR=/path/to/standalone-qa BENCHMARK_QA_ARGUMENTS="" benchmarkCommits.py /data/bench /path/to/standalone dev~50 dev -g --gpuType CUDA
benchmarkAnalyze.py /data/bench /path/to/O2 dev~50 dev
benchmarkCleanup.py /data/bench /path/to/O2 dev~20 dev       # list folders outside the range
benchmarkCleanup.py /data/bench /path/to/O2 dev~20 dev RUN   # remove them
```
