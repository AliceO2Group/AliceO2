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

# Usage: benchmarkQAFromROOT.py RESULT_DIR [RUN], to be run in the environment of the standalone build (prepare.sh, needs PyROOT).
# For results of old commits whose qa.txt lacks the "QA Stats" lines (efficiency / clone / fake rate vs pt): recomputes them from the histograms in plots/output.root, as GPUQA.cxx does, and appends them to qa.txt, so that benchmarkAnalyze.py reads them.
# Without RUN only prints the lines.

import os
import sys

import ROOT

NAMES = ["Prim findable", "Prim all", "Sec findable", "Sec all"]
FINDABLE_NAMES = ["All", "Findable"]  # Histogram names of GPUQA.cxx: index 0 ("All") are the findable tracks


def qaStats(fileName):
    f = ROOT.TFile.Open(fileName)
    if not f or f.IsZombie():
        return None
    lines = ["QA Stats: Tracking performance vs Pt: average over the Pt bins (all tracks) - recomputed from plots/output.root (efficiency in brackets without pt bins with 0 reconstructed tracks)"]
    for j, name in enumerate(NAMES):
        base = "%s%s" % (FINDABLE_NAMES[j % 2], ["Prim", "Sec"][j // 2])
        h = {t: f.Get("tracks%s%sVsPt" % (t, base)) for t in ("Rec", "Clone", "Fake")}
        gEff = f.Get("tracksRec%sVsPt_eff" % base)  # rec / MC per bin with MC > 0, the MC histogram is not stored
        if not all(h.values()) or not gEff:
            return None
        sumNum, sumDen, sumRatio, nBins = [0.] * 3, [0.] * 3, [0.] * 3, [0] * 3
        for b in range(1, h["Rec"].GetNbinsX() + 1):
            rec, clone, fake = (h[t].GetBinContent(b) for t in ("Rec", "Clone", "Fake"))
            for l, (num, den) in enumerate(((clone, rec + clone), (fake, rec + clone + fake)), 1):
                sumNum[l] += num
                sumDen[l] += den
                if den > 0:
                    sumRatio[l] += num / den
                    nBins[l] += 1
        for i in range(gEff.GetN()):
            y = gEff.GetPointY(i)
            sumRatio[0] += y
            nBins[0] += 1
            if y > 0:  # MC count = rec / eff, bins without reconstructed tracks are missing in the total
                rec = h["Rec"].GetBinContent(h["Rec"].FindBin(gEff.GetPointX(i)))
                sumNum[0] += rec
                sumDen[0] += rec / y
        avg = [100. * sumRatio[l] / nBins[l] if nBins[l] else 0. for l in range(3)]
        tot = [100. * sumNum[l] / sumDen[l] if sumDen[l] > 0 else 0. for l in range(3)]
        lines.append("QA Stats: %-13s - Eff %5.2f (%6.2f) - Clone %5.2f (%6.2f) - Fake %5.2f (%6.2f)" % (name, avg[0], tot[0], avg[1], tot[1], avg[2], tot[2]))
    f.Close()
    return lines


if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "RUN"):
    sys.exit("Usage: benchmarkQAFromROOT.py RESULT_DIR [RUN]")
resultDir = os.path.join(sys.argv[1], "benchmarkResults")
nDone = nFailed = 0
for c in sorted(os.listdir(resultDir)):
    qaFile, rootFile = os.path.join(resultDir, c, "qa.txt"), os.path.join(resultDir, c, "plots", "output.root")
    if not os.path.isfile(qaFile):
        continue
    with open(qaFile, errors="replace") as fQA:
        if any(l.startswith("QA Stats: Prim findable") for l in fQA):
            continue
    lines = qaStats(rootFile) if os.path.isfile(rootFile) else None
    if lines is None:
        print("%s: no usable %s" % (c, rootFile))
        nFailed += 1
        continue
    print(c + ":\n  " + "\n  ".join(lines))
    if len(sys.argv) == 3:
        with open(qaFile, "a") as fQA:
            fQA.write("\n".join(lines) + "\n")
    nDone += 1
print("%d qa.txt files %s, %d without usable output.root" % (nDone, "extended" if len(sys.argv) == 3 else "to extend", nFailed))
