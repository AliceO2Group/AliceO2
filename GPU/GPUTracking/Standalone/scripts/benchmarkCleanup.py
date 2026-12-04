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

# Usage: benchmarkCleanup.py RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [RUN]
# Removes all commit folders in RESULT_DIR/benchmarkResults (created by benchmarkCommits.py) that are not in the range FIRST_COMMIT..LAST_COMMIT (both included, same range as benchmarkCommits.py).
# Without RUN, only lists the folders that would be removed.

import os
import re
import shutil
import subprocess
import sys


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", repo] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and p.returncode:
        sys.exit("git " + " ".join(args) + " failed: " + p.stderr.strip())
    return p.stdout.strip() if check else p.returncode


if len(sys.argv) not in (5, 6) or (len(sys.argv) == 6 and sys.argv[5] != "RUN"):
    sys.exit("Usage: " + sys.argv[0] + " RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [RUN]")
run = len(sys.argv) == 6
resultDir = os.path.join(os.path.abspath(sys.argv[1]), "benchmarkResults")
repo = sys.argv[2]
if not os.path.isdir(resultDir):
    sys.exit("Folder " + resultDir + " does not exist")
if not os.path.isdir(repo) or git(repo, "rev-parse", "--git-dir", check=False):
    sys.exit(repo + " is not a git repository")
for c in sys.argv[3:5]:
    if git(repo, "rev-parse", "--verify", "--quiet", c + "^{commit}", check=False):
        sys.exit("Commit " + c + " not found in " + repo)
first, last = (git(repo, "rev-parse", "--verify", c + "^{commit}") for c in sys.argv[3:5])
if git(repo, "merge-base", "--is-ancestor", first, last, check=False):
    if git(repo, "merge-base", "--is-ancestor", last, first, check=False):
        sys.exit("Commit " + sys.argv[3] + " is not an ancestor of " + sys.argv[4])
    first, last = last, first  # range given in reverse order
keep = {first} | set(git(repo, "rev-list", first + ".." + last).split())

commitName = re.compile(r"[0-9a-f]{%d}" % len(first))
folders = []
for entry in os.scandir(resultDir):
    if entry.is_dir(follow_symlinks=False) and commitName.fullmatch(entry.name) and os.path.isfile(os.path.join(entry.path, "config.cmake")):
        folders.append(entry.name)
    elif entry.is_symlink() or entry.is_dir():
        print("Skipping unrecognized result directory or link " + entry.path)
folders.sort()
inRange = len(keep)
pending = list(keep.intersection(folders))
while pending:
    commit = pending.pop()
    ref = os.path.join(resultDir, commit, "nochange.txt")
    if os.path.isfile(ref):
        with open(ref) as f:
            target = f.read().strip()
        if target in folders and target not in keep:
            print("Keeping " + target + " referenced by " + commit)
            keep.add(target)
            pending.append(target)
remove = [d for d in folders if d not in keep]
for d in remove:
    print(("Removing " if run else "Would remove ") + os.path.join(resultDir, d))
    if run:
        shutil.rmtree(os.path.join(resultDir, d))
print("%d of %d commit folders %s, %d kept (%d commits in range)" % (len(remove), len(folders), "removed" if run else "to be removed (add RUN to remove them)", len(folders) - len(remove), inRange))
