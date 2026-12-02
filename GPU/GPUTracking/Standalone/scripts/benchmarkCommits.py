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

# Usage: benchmarkCommits.py RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...], to be run in the environment of the standalone build (prepare.sh).
# If the environment variable BENCHMARK_QA_ARGUMENTS is set, its content (split like a shell command line) replaces the ca options for the qa run.
# Builds and benchmarks every commit in the range (any git revision: hash, branch, tag, HEAD~2, ...) that has no folder RESULT_DIR/benchmarkResults/<hash> yet, and stores the ca outputs there.
# The checkouts may change or remove this file: that is safe, since Python has compiled the whole script before it runs, and it must stay a single file without imports after startup.

import os
import shlex
import shutil
import subprocess
import sys

RUNS = [("pipelined", ["--PROCdoublePipeline", "--runs", "10", "-e", "reference_50kHz"]),
        ("taskTimes", ["--runs", "5", "-e", "reference_50kHz", "--PROCrecoTaskTiming", "1"]),
        ("kernelTimes", ["--runs", "5", "-e", "reference_50kHz", "--debug", "1"]),
        ("qa", ["-e", "sim-pbpb-50", "--qa"])]


def git(src, *args, check=True):
    p = subprocess.run(["git", "-C", src] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and p.returncode:
        sys.exit("git " + " ".join(args) + " failed: " + p.stderr.strip())
    return p.stdout.strip() if check else p.returncode


if len(sys.argv) < 5:
    sys.exit("Usage: " + sys.argv[0] + " RESULT_DIR STANDALONE_DIR FIRST_COMMIT LAST_COMMIT [ca options...]")
resultDir = os.path.join(os.path.abspath(sys.argv[1]), "benchmarkResults")
caDir = os.path.abspath(sys.argv[2])
userArgs = sys.argv[5:]
qaArgs = os.environ.get("BENCHMARK_QA_ARGUMENTS")
qaArgs = userArgs if qaArgs is None else shlex.split(qaArgs)
src = os.path.join(caDir, "src")
if not os.path.isdir(resultDir):
    sys.exit("Folder " + resultDir + " does not exist")
if not os.path.isdir(os.path.join(caDir, "build")):
    sys.exit("No build folder in " + caDir)
if not (os.path.islink(os.path.join(caDir, "config.cmake")) and os.path.isfile(os.path.join(caDir, "config.cmake"))):
    sys.exit(os.path.join(caDir, "config.cmake") + " is not a symlink to the config file")
if not any(os.path.isfile(os.path.join(caDir, f)) for f in ("makefile", "Makefile")):
    sys.exit("No makefile in " + caDir)
if not (os.path.islink(src) and os.path.isdir(src)):
    sys.exit(src + " is not a symlink to the sources")

if git(src, "status", "--porcelain", "--untracked-files=no"):
    sys.exit("Source folder " + os.path.realpath(src) + " has uncommitted changes")
origHead = git(src, "rev-parse", "--abbrev-ref", "HEAD")  # branch name, or the hash if detached
if origHead == "HEAD":
    origHead = git(src, "rev-parse", "HEAD")
first, last = (git(src, "rev-parse", "--verify", c + "^{commit}") for c in sys.argv[3:5])
if git(src, "merge-base", "--is-ancestor", first, last, check=False):
    if git(src, "merge-base", "--is-ancestor", last, first, check=False):
        sys.exit("Commit " + sys.argv[3] + " is not an ancestor of " + sys.argv[4])
    first, last = last, first  # range given in reverse order
commits = [first] + git(src, "rev-list", "--reverse", first + ".." + last).split()
todo = [c for c in commits if not os.path.exists(os.path.join(resultDir, c))]
print("%d commits in range, %d already benchmarked, source currently at %s" % (len(commits), len(commits) - len(todo), origHead), flush=True)
if todo and subprocess.run(["make", "clean"], cwd=caDir, stdout=subprocess.DEVNULL).returncode:
    sys.exit("make clean failed in " + caDir)

try:
    for iCommit, commit in enumerate(todo):
        commitDir = os.path.join(resultDir, commit)
        os.mkdir(commitDir)
        shutil.copyfile(os.path.join(caDir, "config.cmake"), os.path.join(commitDir, "config.cmake"))  # follows symlinks
        git(src, "checkout", "-q", "--detach", commit)
        print("Building commit %d/%d (%s)" % (iCommit + 1, len(todo), commit), flush=True)
        build = subprocess.run(["make", "-j", str(os.cpu_count())], cwd=caDir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if build.returncode:
            with open(os.path.join(commitDir, "compilation.failed"), "wb") as f:
                f.write(build.stdout)
            print("Compilation failed", flush=True)
            continue
        with open(os.path.join(commitDir, "command.txt"), "w") as fCmd:
            for iRun, (name, args) in enumerate(RUNS):
                cmd = ["./ca"] + args + (qaArgs if name == "qa" else userArgs)
                print("Benchmarking commit %d/%d (%s), runs %d/%d (%s)" % (iCommit + 1, len(todo), commit, iRun + 1, len(RUNS), shlex.join(cmd)), flush=True)
                fCmd.write(name + ": " + shlex.join(cmd) + "\n")
                fCmd.flush()
                outFile = os.path.join(commitDir, name + ".txt")
                with open(outFile, "wb") as f:
                    ret = subprocess.run(cmd, cwd=caDir, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
                if ret:
                    os.rename(outFile, os.path.join(commitDir, name + ".failed"))
                    print("Run failed with return value %d" % ret, flush=True)
finally:
    git(src, "checkout", "-q", origHead)
    print("Restored source to " + origHead + " (the build in " + caDir + " is from the last benchmarked commit)", flush=True)
