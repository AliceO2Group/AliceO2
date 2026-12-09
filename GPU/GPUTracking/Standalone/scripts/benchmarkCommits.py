#!/usr/bin/env python3
# Copyright 2019-2026 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.

# IMPORTANT: This script checks out different git commits of the repository it is part of, so this file and all files next to it may change or disappear while it runs.
# It must therefore stay a single self-contained file and must never load other local python files (e.g. to share code with the other benchmark scripts): Python has compiled the whole script before it runs, but a local import after startup would come from another commit.
# Usage: benchmarkCommits.py RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...], to be run in the environment of the standalone build (prepare.sh).
# If the environment variable BENCHMARK_QA_ARGUMENTS is set, its content (split like a shell command line) replaces the ca options for the qa run.
# If the environment variable BENCHMARK_QA_RUNDIR is set, the qa run uses this second standalone folder (own config.cmake, same sources), which is built separately, so that both builds stay incremental.
# Builds and benchmarks every commit in the range (any git revision: hash, branch, tag, HEAD~2, ...) that has no folder RESULT_DIR/benchmarkResults/<hash> yet, and stores the ca outputs there.
# The folder contains the file running.tmp while its commit is processed, a folder with this file was interrupted and is redone.
# If the environment variable REDO_COMMITS is set (comma-separated git revisions of commits in the range, or ALL for all commits of the range), these commits are processed again like new ones (their old results are removed when they are processed).
# Recommended: STANDALONE_DIR with an optimized build with GPUCA_RTC_NO_COMPILED_KERNELS enabled (faster builds) for the performance runs, and BENCHMARK_QA_RUNDIR with a second build without GPU backends and with GPUCA_DETERMINISTIC_MODE=GPU for the qa.
# If the build of a commit compiles nothing (from the second built commit on), the file nochange.txt with the hash of the last benchmarked commit is written: the binaries and thus the results are the same.
# Hooks: the environment variables HOOK_BEFORE_CHECKOUT / HOOK_AFTER_CHECKOUT are shell commands run in the top folder of the git repository before / after every git checkout, HOOK_AFTER_BUILD in STANDALONE_DIR after every successful build there (not after the build in BENCHMARK_QA_RUNDIR). If HOOK_BEFORE_CHECKOUT is set, uncommitted changes in the source tree are allowed.
# The hooks get the commit being checked out / built in BENCHMARK_COMMIT (for the final restore the original branch or hash). A non-zero return value of a hook stops the script like a failing git command.
# If the commit before the first one to process was already benchmarked successfully before (skipped at the beginning of the range), it is built first (only in STANDALONE_DIR), so that the first processed commit can already be marked as nochange.txt.
# The qa folder is only checked for changes once it was built in this run, before that only STANDALONE_DIR decides.

import atexit
import fcntl
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

RUNS = [("pipelined", ["--PROCdoublePipeline", "--runs", "30", "-e", "reference_50kHz"]),
        ("taskTimes", ["--runs", "30", "-e", "reference_50kHz", "--PROCrecoTaskTiming", "1"]),
        ("kernelTimes", ["--runs", "30", "-e", "reference_50kHz", "--debug", "1"]),
        ("qa", ["-e", "sim-pbpb-50", "--qa"])]
RUNNING_FILE = "running.tmp"
RE_COMPILED = re.compile(rb"^\[ *\d+%\] (?!Built target )", re.MULTILINE)  # Progress line of a rule that make executed (Building / Linking / Generating / ...), up-to-date targets print only "Built target"


STDBUF = ["stdbuf", "-oL", "-eL"] if shutil.which("stdbuf") else []


def run(cmd, **kwargs):
    """Like subprocess.run, returns (return code, stdout), but runs cmd in an own process group, which is killed completely if the script is interrupted: make would leave its compile jobs running otherwise."""
    p = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    try:
        out = p.communicate()[0]
        return p.returncode, out
    except BaseException:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        raise


def git(src, *args, check=True):
    p = subprocess.run(["git", "-C", src] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and p.returncode:
        sys.exit("git " + " ".join(args) + " failed: " + p.stderr.strip())
    return p.stdout.strip() if check else p.returncode


def hook(name, cwd, commit):
    cmd = os.environ.get(name)
    if cmd:
        ret = run(cmd, shell=True, cwd=cwd, env=dict(os.environ, BENCHMARK_COMMIT=commit))[0]
        if ret:
            sys.exit("%s (%s) failed with return value %d" % (name, cmd, ret))


def checkout(commit, *args):
    hook("HOOK_BEFORE_CHECKOUT", repoDir, commit)
    git(src, "checkout", "-q", *args, commit)
    hook("HOOK_AFTER_CHECKOUT", repoDir, commit)


if len(sys.argv) < 5:
    sys.exit("Usage: " + sys.argv[0] + " RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...]")
resultDir = os.path.join(os.path.abspath(sys.argv[1]), "benchmarkResults")
caDir = os.path.abspath(sys.argv[2])
userArgs = sys.argv[5:]
qaArgs = os.environ.get("BENCHMARK_QA_ARGUMENTS")
qaArgs = userArgs if qaArgs is None else shlex.split(qaArgs)
qaDir = os.path.abspath(os.environ["BENCHMARK_QA_RUNDIR"]) if os.environ.get("BENCHMARK_QA_RUNDIR") else caDir
src = os.path.join(caDir, "src")
if not os.path.isdir(resultDir):
    sys.exit("Folder " + resultDir + " does not exist")
for d in sorted({caDir, qaDir}):
    if not os.path.isdir(os.path.join(d, "build")):
        sys.exit("No build folder in " + d)
    if not (os.path.islink(os.path.join(d, "config.cmake")) and os.path.isfile(os.path.join(d, "config.cmake"))):
        sys.exit(os.path.join(d, "config.cmake") + " is not a symlink to the config file")
    if not any(os.path.isfile(os.path.join(d, f)) for f in ("makefile", "Makefile")):
        sys.exit("No makefile in " + d)
    if not (os.path.islink(os.path.join(d, "src")) and os.path.isdir(os.path.join(d, "src"))):
        sys.exit(os.path.join(d, "src") + " is not a symlink to the sources")
    if os.path.realpath(os.path.join(d, "src")) != os.path.realpath(src):
        sys.exit(os.path.join(d, "src") + " and " + src + " point to different source folders")
for sig in (signal.SIGTERM, signal.SIGHUP):  # Like Ctrl-C (KeyboardInterrupt): restore the sources, remove the logs and kill the running make / ca also on kill or when the terminal is closed (unless ignored, e.g. with nohup)
    if signal.getsignal(sig) != signal.SIG_IGN:
        signal.signal(sig, lambda *args: sys.exit("Terminated"))
# Lock stable directory inodes across checkouts, result recovery and removal of the activity logs.
logDirs = {os.path.realpath(d) for d in (caDir, qaDir, os.path.dirname(resultDir))}
for d in sorted(logDirs | {os.path.realpath(resultDir), git(src, "rev-parse", "--absolute-git-dir")}):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Another benchmark is using " + d)
    except OSError as e:
        sys.exit("Cannot lock " + d + ": " + str(e))
    atexit.register(os.close, fd)

logs = []
for d in sorted(logDirs):
    f = tempfile.NamedTemporaryFile(mode="w", dir=d, prefix="benchmarkCommits-", suffix=".log")
    atexit.register(f.close)
    logs.append(f)


def progress(message):
    message = time.strftime("%Y-%m-%d %H:%M:%S ") + message
    print(message, flush=True)
    for f in logs:
        print(message, file=f, flush=True)


repoDir = git(src, "rev-parse", "--show-toplevel")
if not os.environ.get("HOOK_BEFORE_CHECKOUT") and git(src, "status", "--porcelain", "--untracked-files=no"):  # with a checkout hook, local changes are handled by the hooks
    sys.exit("Source folder " + os.path.realpath(src) + " has uncommitted changes")
origHead = git(src, "rev-parse", "--abbrev-ref", "HEAD")  # branch name, or the hash if detached
if origHead == "HEAD":
    origHead = git(src, "rev-parse", "HEAD")
first, last = (git(src, "rev-parse", "--verify", c + "^{commit}") for c in sys.argv[3:5])
if git(src, "merge-base", "--is-ancestor", first, last, check=False):
    if git(src, "merge-base", "--is-ancestor", last, first, check=False):
        sys.exit("Commit " + sys.argv[3] + " is not an ancestor of " + sys.argv[4])
    first, last = last, first  # range given in reverse order
commits = [first] + git(src, "rev-list", "--date-order", "--reverse", first + ".." + last).split()  # Ancestors before descendants, otherwise (only with merges) by commit date
redoArg = os.environ.get("REDO_COMMITS", "").strip()
redo = set(commits) if redoArg == "ALL" else set()
for c in filter(None, (c.strip() for c in redoArg.split(","))) if redoArg != "ALL" else []:
    h = git(src, "rev-parse", "--verify", c + "^{commit}")
    if h not in commits:
        sys.exit("REDO_COMMITS: " + c + " is not in the range")
    redo.add(h)
todo = [c for c in commits if c in redo or not os.path.exists(os.path.join(resultDir, c)) or os.path.exists(os.path.join(resultDir, c, RUNNING_FILE))]
done = [os.listdir(os.path.join(resultDir, c)) for c in commits if c not in todo]
nFailed = [sum(f.endswith(".failed") for f in d) if "compilation.failed" not in d else len(RUNS) for d in done]  # Failed: the build or all runs failed
progress("%d commits in range, %d already benchmarked (%d of them failed, %d partially failed, %d had no code changes), %d to redo, source currently at %s" % (len(commits), len(done), sum(n >= len(RUNS) for n in nFailed), sum(0 < n < len(RUNS) for n in nFailed), sum("nochange.txt" in d for d in done), len(redo), origHead))
for d in sorted({caDir, qaDir}) if todo else []:
    if run(["make", "clean"], cwd=d, stdout=subprocess.DEVNULL)[0]:
        sys.exit("make clean failed in " + d)


def build(d, logFile, commit):
    """Returns (success, compiled): compiled is False if make had nothing to do. Runs HOOK_AFTER_BUILD after a successful build in caDir."""
    ret, out = run(["make", "-j", str(os.cpu_count())], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if ret:
        with open(logFile, "wb") as f:
            f.write(out)
        progress("Compilation failed in " + d)
    elif d == caDir:
        hook("HOOK_AFTER_BUILD", caDir, commit)
    return ret == 0, ret != 0 or RE_COMPILED.search(out) is not None


lastBenchmarked = None  # Last commit with results whose binaries equal the current build (benchmarked in this run, or the pre-built skipped commit)
qaBuilt = False  # qaDir was built in this run, only then it can tell whether a commit changed nothing
try:
    iPrev = commits.index(todo[0]) - 1 if todo else -1
    prevDir = os.path.join(resultDir, commits[iPrev]) if iPrev >= 0 else None
    if prevDir and "compilation.failed" not in os.listdir(prevDir):  # Skipped commit before the first to process: build it as reference for nochange.txt
        prev = commits[iPrev]
        checkout(prev, "--detach")
        progress("Building last skipped commit %s as reference" % prev)
        if build(caDir, os.devnull, prev)[0]:
            refFile = os.path.join(prevDir, "nochange.txt")
            with open(refFile) if os.path.exists(refFile) else open(os.devnull) as f:
                lastBenchmarked = f.read().strip() or prev  # The commit holding the results
    for iCommit, commit in enumerate(todo):
        commitDir = os.path.join(resultDir, commit)
        if os.path.lexists(commitDir):  # Interrupted before, or redone
            shutil.rmtree(commitDir)
        os.mkdir(commitDir)
        open(os.path.join(commitDir, RUNNING_FILE), "w").close()
        shutil.copyfile(os.path.join(caDir, "config.cmake"), os.path.join(commitDir, "config.cmake"))  # follows symlinks
        if qaDir != caDir:
            shutil.copyfile(os.path.join(qaDir, "config.cmake"), os.path.join(commitDir, "config.cmake.qa"))
        checkout(commit, "--detach")
        date, subject = git(src, "log", "-1", "--format=%cd%x09%s", "--date=format:%Y-%m-%d %H:%M", commit).split("\t", 1)
        progress("Building commit %d/%d (%s, %s: %s)" % (iCommit + 1, len(todo), commit, date, subject[:100]))
        ok, compiled = build(caDir, os.path.join(commitDir, "compilation.failed"), commit)
        if ok and not compiled and qaDir != caDir and qaBuilt:
            compiled = build(qaDir, os.devnull, commit) != (True, False)  # A failure is handled as failed qa run below
        if ok and not compiled and lastBenchmarked:
            with open(os.path.join(commitDir, "nochange.txt"), "w") as f:
                f.write(lastBenchmarked + "\n")
            progress("Nothing compiled, same binaries as for " + lastBenchmarked)
        elif ok:
            lastBenchmarked = commit
            with open(os.path.join(commitDir, "command.txt"), "w") as fCmd:
                for iRun, (name, args) in enumerate(RUNS):
                    runDir = qaDir if name == "qa" else caDir
                    if runDir != caDir:
                        progress("Building commit %d/%d (%s) in %s" % (iCommit + 1, len(todo), commit, runDir))
                        qaBuilt = True
                        if not build(runDir, os.path.join(commitDir, name + ".failed"), commit)[0]:  # Build log as failed run
                            continue
                    cmd = ["./ca"] + args + (["--QAplotsDir", os.path.join(commitDir, "plots")] + qaArgs if name == "qa" else userArgs)
                    progress("Benchmarking commit %d/%d (%s), runs %d/%d (%s)" % (iCommit + 1, len(todo), commit, iRun + 1, len(RUNS), shlex.join(cmd)))
                    fCmd.write(name + ": " + shlex.join(cmd) + ("" if runDir == caDir else " (in " + runDir + ")") + "\n")
                    fCmd.flush()
                    outFile = os.path.join(commitDir, name + ".txt")
                    errFile = os.path.join(commitDir, name + ".error")  # Separate, messages on stderr would end up in the middle of the lines parsed by benchmarkAnalyze.py
                    with open(outFile, "wb") as f, open(errFile, "wb") as fErr:
                        ret = run(STDBUF + cmd, cwd=runDir, stdin=subprocess.DEVNULL, stdout=f, stderr=fErr)[0]  # Line buffered: with the default full buffering of a file, a crash would lose all output not yet flushed
                    if os.path.getsize(errFile) == 0:
                        os.remove(errFile)
                    if ret:
                        os.rename(outFile, os.path.join(commitDir, name + ".failed"))
                        detail = ""
                        if ret < 0:
                            try:
                                detail = " (%s)" % signal.Signals(-ret).name
                            except ValueError:
                                detail = " (signal %d)" % -ret
                        progress("Run failed with return value %d%s" % (ret, detail))
        os.remove(os.path.join(commitDir, RUNNING_FILE))
finally:
    checkout(origHead)
    progress("Restored source to " + origHead + " (the builds in " + " and ".join(sorted({caDir, qaDir})) + " are from the last benchmarked commit)")
