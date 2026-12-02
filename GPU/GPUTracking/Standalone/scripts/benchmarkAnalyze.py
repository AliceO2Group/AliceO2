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

# Usage: benchmarkAnalyze.py RESULT_DIR GIT_REPO [OPTIONS], OPTIONS comma separated without spaces:
#   allsteps: keep the Total Wall step and steps whose maximum is below SMALL_FRACTION_STEPS of the pipeline time (of the last commit with one)
#   allkernels: keep kernels whose maximum is below SMALL_FRACTION_KERNELS of the pipeline time
#   minKernelTime=n: keep kernels whose maximum is at least n us instead (overrides the fraction)
#   kernelFilter=xxx: keep only kernels whose name contains xxx
# Also writes RESULT_DIR/benchmarkPlots.html (interactive) and, if matplotlib is available, RESULT_DIR/benchmarkPlot_{pipeline,steps,kernels}.pdf.
#   allcommits: keep commits whose compilation failed
# Processes RESULT_DIR/benchmarkResults/<hash>/ created by benchmarkCommits.py, orders the commits by time using GIT_REPO,
# and writes RESULT_DIR/benchmarkResults.csv (one line per commit, all values) and RESULT_DIR/benchmarkResults.html (table, hover for column names).

import csv
import html
import os
import re
import subprocess
import sys

MISSING = "-"

# Change marking per category: a change to the previous commit (with a value) is significant if |change| > rel * previous or |change| > abs, and only if max(previous, current) > min.
# Significant changes are shown in red / green text and reset the trend. Gradual changes of at least TREND_FACTOR * threshold relative to the lowest / highest value since the reset get a
# light red / green background, from the commit after that value on, until the first commit going in the other direction; the extreme of the trend is then the reference for the next one.
THRESHOLDS = {
    "tracks": {"rel": 0.001, "abs": None, "min": 0},
    "qa": {"rel": None, "abs": 0.1, "min": 0},  # QA values are percentages: absolute change in percent points
    "pipeline": {"rel": 0.01, "abs": None, "min": 0},
    "step": {"rel": 0.02, "abs": None, "min": 0},
    "kernel": {"rel": 0.05, "abs": 2000, "min": 500},
}
TREND_FACTOR = 2
SMALL_FRACTION_STEPS = 0.01  # Steps / kernels below this fraction of the pipeline time are dropped without the options allsteps / allkernels
SMALL_FRACTION_KERNELS = 0.001
TOP_PIPELINE, TOP_OTHER = 0.95, 0.9  # Fraction of the plot height reached by the maximum of the pipeline time / of the steps or kernels with the pipeline time on the second axis
PLOT_KERNELS = 10  # Number of slowest kernels (in table order) in the kernel plot
OPTIONS = ("allsteps", "allkernels", "allcommits", "minKernelTime=", "kernelFilter=")

# QA values taken from qa.txt: (column name, regex with the value as group 1, +1 if higher is better, -1 if lower is better, 0 neutral)
QA_VALUES = [
    ("QA Prim findable Eff", r"^QA Stats: Prim findable +- Eff +([\d.]+)", 1),
    ("QA Prim findable Fake", r"^QA Stats: Prim findable .* Fake +([\d.]+)", -1),
    ("QA Sec findable Eff", r"^QA Stats: Sec findable +- Eff +([\d.]+)", 1),
    ("QA Correctly attached clusters (%)", r"^\s*Correctly attached clusters: +[\d,]+ \( *([\d.]+)%\)", 1),
    ("QA Fake attached clusters (%)", r"^\s*Fake attached clusters: +[\d,]+ \( *([\d.]+)%\)", -1),
]
QA_REGEX = [(n, re.compile(x), b) for n, x, b in QA_VALUES]
RE_TRACKS = re.compile(r"^Output Tracks(?: \([^)]*\))?: (\d+)")  # Old format without "(type)"
RE_PIPELINE = re.compile(r"wall time: ([\d.]+), (\d+) iterations, ([\d.]+) per event")
RE_STEP = re.compile(r"^Execution Time: Step              : +(\S.*?) +(TPC .*?) Time: +([\d,]+) us +\( Total Time : +([\d,]+) us, CPU Time : +([\d,]+) us")
RE_DMA = re.compile(r"^Execution Time: Step \(D +\d+x\): +(\S.*?) +(TPC .*?) Time: +([\d,]+) us")
RE_GENERAL = re.compile(r"^Execution Time: (General Step|Total) +: +(\S.*?) Time: +([\d,]+) us")
RE_TASK = re.compile(r"^Execution Time: Task \((\S) +\d+x\): +(\S+) Time: +([\d,]+) us")


def num(s):
    return float(s.replace(",", ""))


def lastRun(lines):
    """Lines of the last run: the timing block is printed after each run, starting with 'Run N'."""
    start = 0
    for i, l in enumerate(lines):
        if l.startswith("Run "):
            start = i
    return lines[start:]


def readLines(path):
    if not os.path.isfile(path):
        return None
    with open(path, errors="replace") as f:
        return [l.rstrip("\n") for l in f]


def parseCommit(d):
    r = {"pipeline": {}, "qa": {}, "steps": {}, "kernels": {}, "status": ""}
    if os.path.exists(os.path.join(d, "compilation.failed")):
        r["status"] = "compilation failed"
        return r
    failed = [f[:-7] for f in os.listdir(d) if f.endswith(".failed")]
    if failed:
        r["status"] = "failed: " + ", ".join(sorted(failed))
    lines = readLines(os.path.join(d, "pipelined.txt"))
    if lines:
        r["pipeline"]["Tracks (average)"] = None  # Fixed column order: tracks before time
        r["pipeline"]["Pipeline time per event (us)"] = None
        tracks = [int(m.group(1)) for m in map(RE_TRACKS.match, lines) if m]
        if tracks:
            r["pipeline"]["Tracks (average)"] = sum(tracks) / len(tracks)
        for m in map(RE_PIPELINE.search, lines):  # search: other output (e.g. CUDA warnings) can overwrite the start of the line
            if m:
                r["pipeline"]["Pipeline time per event (us)"] = round(float(m.group(3)) * 1e6)
    lines = readLines(os.path.join(d, "qa.txt"))
    if lines:
        for l in lines:
            for n, x, b in QA_REGEX:
                m = x.match(l)
                if m and n not in r["qa"]:
                    r["qa"][n] = float(m.group(1))
    lines = readLines(os.path.join(d, "taskTimes.txt"))
    if lines:
        for l in lastRun(lines):
            m = RE_STEP.match(l)
            if m:
                name = m.group(2) + " (" + m.group(1) + ")"
                r["steps"][name + " Total"] = num(m.group(4))
                r["steps"][name + " CPU"] = num(m.group(5))
                continue
            m = RE_DMA.match(l)
            if m:
                r["steps"][m.group(2) + " (" + m.group(1) + ")"] = num(m.group(3))
                continue
            m = RE_GENERAL.match(l)
            if m:
                r["steps"][m.group(2)] = num(m.group(3))
    lines = readLines(os.path.join(d, "kernelTimes.txt"))
    if lines:
        for l in lastRun(lines):
            m = RE_TASK.match(l)
            if m:
                r["kernels"][m.group(2)] = num(m.group(3))
    return r


def gitDates(repo, hashes):
    dates = {}
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch-check=%(objectname) %(objecttype)"], input="\n".join(hashes), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    known = [l.split()[0] for l in p.stdout.split("\n") if l.endswith(" commit")]  # git show fails completely if one commit is unknown
    if known:
        p = subprocess.run(["git", "-C", repo, "show", "-s", "--format=%H%x1f%at%x1f%ct%x1f%aI%x1f%cI%x1f%s"] + known, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for l in p.stdout.split("\n"):
            f = l.split("\x1f")
            if len(f) == 6:
                dates[f[0]] = (int(f[2]), int(f[1]), f[3], f[4], f[5])
    return dates


def mergeNames(results, key):
    names = []
    seen = set()
    for r in results:
        for n in r[key]:
            if n not in seen:
                seen.add(n)
                names.append(n)
    return names


def significant(prev, cur, t, factor=1, orEqual=False):
    if prev is None or cur is None or max(prev, cur) <= t["min"]:
        return 0
    d = abs(cur - prev)
    exceeds = (lambda a, b: a >= b) if orEqual else (lambda a, b: a > b)
    if (t["rel"] is not None and exceeds(d, factor * t["rel"] * abs(prev))) or (t["abs"] is not None and exceeds(d, factor * t["abs"])):
        return 1 if cur > prev else -1
    return 0


def markColumn(values, t):
    """Per value (text mark, background mark), each -1 / 0 / 1 for down / none / up.
    Text: significant change to the previous value. Background: gradual trend of at least TREND_FACTOR * threshold from the lowest / highest value since the last reset,
    marked from the value after it on. A trend continues until the first step in the other direction, its extreme is then the reference for the next trend.
    A significant change to the previous value resets the reference."""
    text = [0] * len(values)
    back = [0] * len(values)
    prev = None
    lo = hi = None  # (value, index) without active trend
    trend, ext, lastMarked = 0, None, -1  # Active trend direction, its extreme (value, index), last marked index

    def mark(first, last, direction):
        for j in range(first, last + 1):
            if values[j] is not None:
                back[j] = direction

    for i, v in enumerate(values):
        if v is None:
            continue
        last = prev
        text[i] = significant(prev, v, t)
        prev = v
        if text[i]:
            lo = hi = (v, i)
            trend = 0
            continue
        if trend != 0 and (v - last) * trend < 0:  # First step in the other direction ends the trend, its extreme is the reference for the next one
            lo = hi = ext
            trend = 0
        if trend != 0:  # Trend continues
            mark(lastMarked + 1, i, trend)
            ext, lastMarked = (v, i) if (v - ext[0]) * trend > 0 else ext, i
            continue
        if trend == 0:
            for ref, direction in ((lo, 1), (hi, -1)):
                if ref is not None and significant(ref[0], v, t, TREND_FACTOR, True) == direction:
                    mark(ref[1] + 1, i, direction)
                    trend, ext, lastMarked = direction, (v, i), i
                    break
            if trend == 0:
                lo = (v, i) if lo is None or v < lo[0] else lo
                hi = (v, i) if hi is None or v > hi[0] else hi
    return text, back


def maxValue(results, key, n):
    return max(r[key][n] for r in results if n in r[key])


PLOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000080", "#808000"]


def svgPlot(title, results, series, series2=None):
    """Inline SVG line plot, x = commit index, y = time in ms; hover on a line / legend entry highlights it, hover on a point shows commit and value.
    series2: optional (name, values) on a second y axis (right), drawn dashed in black."""
    W, H, L, R, T, B = 1160, 420, 70, 390, 30, 40
    vals = [v for _, vs in series for v in vs if v is not None]
    if not vals:
        return ""
    ymax = max(vals) / (TOP_OTHER if series2 else TOP_PIPELINE)
    ymin = min(0, min(vals))
    n = max(len(results) - 1, 1)
    X = lambda i: L + (W - L - R) * i / n
    Y = lambda v: T + (H - T - B) * (1 - (v - ymin) / (ymax - ymin))
    o = ['<svg class="plot" width="%d" height="%d" viewBox="0 0 %d %d"><text x="%d" y="18" class="ptitle">%s</text>' % (W, H, W, H, L, html.escape(title))]
    o.append('<rect x="%d" y="%d" width="%d" height="%d" class="frame"/>' % (L, T, W - L - R, H - T - B))
    for k in range(6):
        v = ymin + (ymax - ymin) * k / 5
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="grid"/><text x="%d" y="%.1f" class="ylab">%.4g</text>' % (L, W - R, Y(v), Y(v), L - 5, Y(v) + 4, v / 1000))
    for k in range(0, len(results), max(1, len(results) // 10)):
        o.append('<text x="%.1f" y="%d" class="xlab">%d</text>' % (X(k), H - B + 15, k))
    o.append('<text x="%d" y="%d" class="xlab">commit index</text><text x="15" y="%d" class="ylab" transform="rotate(-90 15 %d)">time (ms)</text>' % ((W - R + L) // 2, H - 5, (H) // 2, H // 2))
    if series2 and any(v is not None for v in series2[1]):
        v2 = [v for v in series2[1] if v is not None]
        y2min, y2max = 0, max(v2) / TOP_PIPELINE
        Y2 = lambda v: T + (H - T - B) * (1 - (v - y2min) / (y2max - y2min))
        for k in range(6):
            v = y2min + (y2max - y2min) * k / 5
            o.append('<text x="%d" y="%.1f" class="y2lab">%.4g</text>' % (W - R + 5, Y2(v) + 4, v / 1000))
        x2 = W - R + 55
        o.append('<text x="%d" y="%d" class="ylab" transform="rotate(90 %d %d)">%s (ms)</text>' % (x2, H // 2, x2, H // 2, html.escape(series2[0])))
        s = len(series)
        pts = " ".join("%.1f,%.1f" % (X(i), Y2(v)) for i, v in enumerate(series2[1]) if v is not None)
        o.append('<g class="series" data-s="%d"><polyline points="%s" stroke="#000" stroke-dasharray="5,3" data-t="%s"/>' % (s, pts, html.escape(series2[0] + " (right axis)")))
        for i, v in enumerate(series2[1]):
            if v is not None:
                o.append('<circle cx="%.1f" cy="%.1f" r="2" fill="#000" data-t="%s"/>' % (X(i), Y2(v), html.escape("%s\ncommit %d %s %s\n%s us" % (series2[0], i, results[i]["hash"][:10], results[i]["dates"][4], fmt(v)))))
        o.append('</g><g class="legend" data-s="%d"><rect x="%d" y="%d" width="%d" height="16" class="lhit"/><rect x="%d" y="%d" width="12" height="3" fill="#000"/><text x="%d" y="%d">%s (right axis)</text></g>' % (s, W - R + 66, T - 1 + 16 * s, R - 66, W - R + 70, T + 6 + 16 * s, W - R + 86, T + 11 + 16 * s, html.escape(series2[0])))
    for s, (name, vs) in enumerate(series):
        col = PLOT_COLORS[s % len(PLOT_COLORS)]
        pts = " ".join("%.1f,%.1f" % (X(i), Y(v)) for i, v in enumerate(vs) if v is not None)
        o.append('<g class="series" data-s="%d"><polyline points="%s" stroke="%s" data-t="%s"/>' % (s, pts, col, html.escape(name)))
        for i, v in enumerate(vs):
            if v is not None:
                o.append('<circle cx="%.1f" cy="%.1f" r="2.5" fill="%s" data-t="%s"/>' % (X(i), Y(v), col, html.escape("%s\ncommit %d %s %s\n%s us" % (name, i, results[i]["hash"][:10], results[i]["dates"][4], fmt(v)))))
        o.append('</g><g class="legend" data-s="%d"><rect x="%d" y="%d" width="%d" height="16" class="lhit"/><rect x="%d" y="%d" width="12" height="3" fill="%s"/><text x="%d" y="%d">%s</text></g>' % (s, W - R + 66, T - 1 + 16 * s, R - 66, W - R + 70, T + 6 + 16 * s, col, W - R + 86, T + 11 + 16 * s, html.escape(name[:45])))
    o.append("</svg>")
    return "".join(o)


def pdfPlot(file, title, results, series, series2=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 6))
    for s, (name, vs) in enumerate(series):
        xs = [i for i, v in enumerate(vs) if v is not None]
        ax.plot(xs, [vs[i] / 1000 for i in xs], marker=".", markersize=3, linewidth=1, color=PLOT_COLORS[s % len(PLOT_COLORS)], label=name)
    ax.set_title(title)
    ax.set_xlabel("commit index")
    ax.set_ylabel("time (ms)")
    ymax = max((v for _, vs in series for v in vs if v is not None), default=0) / 1000
    ax.set_ylim(0, ymax / (TOP_OTHER if series2 else TOP_PIPELINE) if ymax > 0 else None)
    ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if series2 and any(v is not None for v in series2[1]):
        ax2 = ax.twinx()
        xs = [i for i, v in enumerate(series2[1]) if v is not None]
        ax2.plot(xs, [series2[1][i] / 1000 for i in xs], linestyle="--", linewidth=1, color="black", label=series2[0] + " (right axis)")
        ax2.set_ylabel(series2[0] + " (ms)")
        ax2.set_ylim(0, max(series2[1][i] for i in xs) / 1000 / TOP_PIPELINE)
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, fontsize=7, loc="upper left", bbox_to_anchor=(1.07, 1))
    fig.tight_layout()
    fig.savefig(file)
    plt.close(fig)


def fmt(v):
    if v is None:
        return MISSING
    if isinstance(v, float) and v != int(v):
        return "%.3f" % v if v < 1000 else "%.0f" % v
    return "%d" % v


def main():
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        sys.exit("Usage: " + sys.argv[0] + " RESULT_DIR GIT_REPO [OPTIONS], OPTIONS comma separated: " + ",".join(OPTIONS))
    options = {}
    for o in sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []:
        k, eq, v = o.partition("=")
        if k + eq not in OPTIONS:
            sys.exit("Unknown option: " + o + ", valid: " + ",".join(x + ("..." if x.endswith("=") else "") for x in OPTIONS))
        options[k] = v
    try:
        minKernelTime = float(options["minKernelTime"]) if "minKernelTime" in options else None
    except ValueError:
        sys.exit("Invalid minKernelTime: " + options["minKernelTime"])
    outDir = os.path.abspath(sys.argv[1])
    resultDir = os.path.join(outDir, "benchmarkResults")
    repo = sys.argv[2]
    if not os.path.isdir(resultDir):
        sys.exit("Folder " + resultDir + " does not exist")
    hashes = sorted(h for h in os.listdir(resultDir) if os.path.isdir(os.path.join(resultDir, h)))
    dates = gitDates(repo, hashes)
    unknown = [h for h in hashes if h not in dates]
    if unknown:
        print("Warning: excluding %d of %d commits not found in %s: %s" % (len(unknown), len(hashes), repo, " ".join(unknown)))
    hashes = sorted((h for h in hashes if h in dates), key=lambda h: dates[h])  # commit date, then author date
    results = []
    for h in hashes:
        r = parseCommit(os.path.join(resultDir, h))
        r["hash"] = h
        r["dates"] = dates[h]
        results.append(r)

    if "allcommits" not in options:
        n = len(results)
        results = [r for r in results if r["status"] != "compilation failed"]
        if n != len(results):
            print("Dropping %d commits whose compilation failed" % (n - len(results)))

    pipelineNames = mergeNames(results, "pipeline")
    stepNames = mergeNames(results, "steps")
    kernelNames = mergeNames(results, "kernels")
    lastTime = {}  # Kernel time in the last commit where the kernel is present
    for r in results:
        lastTime.update(r["kernels"])
    kernelNames.sort(key=lambda n: -lastTime[n])
    pipelineTime = next((r["pipeline"]["Pipeline time per event (us)"] for r in reversed(results) if r["pipeline"].get("Pipeline time per event (us)")), None)
    if pipelineTime:
        if "allsteps" not in options:
            stepNames = [n for n in stepNames if n != "Total Wall" and maxValue(results, "steps", n) >= SMALL_FRACTION_STEPS * pipelineTime]
    if "allkernels" not in options and (minKernelTime is not None or pipelineTime):
        limit = minKernelTime if minKernelTime is not None else SMALL_FRACTION_KERNELS * pipelineTime
        kernelNames = [n for n in kernelNames if maxValue(results, "kernels", n) >= limit]
    if "kernelFilter" in options:
        kernelNames = [n for n in kernelNames if options["kernelFilter"] in n]

    qaNames = [n for n, x, b in QA_VALUES if any(n in r["qa"] for r in results)]
    csvFile = os.path.join(outDir, "benchmarkResults.csv")
    with open(csvFile, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Index", "Commit", "AuthorDate", "CommitDate", "Message", "Status"] + pipelineNames + qaNames + ["Step: " + n for n in stepNames] + ["Kernel: " + n for n in kernelNames])
        for i, r in enumerate(results):
            w.writerow([i, r["hash"], r["dates"][2], r["dates"][3], r["dates"][4], r["status"] or "ok"] + [fmt(r["pipeline"].get(n)) for n in pipelineNames] + [fmt(r["qa"].get(n)) for n in qaNames] + [fmt(r["steps"].get(n)) for n in stepNames] + [fmt(r["kernels"].get(n)) for n in kernelNames])

    qaBetter = {n: b for n, x, b in QA_VALUES}
    tableSteps = [n for n in stepNames if not n.endswith(" CPU")]  # Table: total time per step, DMA and general steps as they are
    # Column groups: (title, [(column name, getter, category, better)]), better: +1 higher is better, -1 lower is better, 0 neutral
    groups = [("Commit", [("Commit", None, None, 0)]),
              ("Physics", [("Tracks (average) - pipelined", lambda r: r["pipeline"].get("Tracks (average)"), "tracks", 0)] + [(n, (lambda n: lambda r: r["qa"].get(n))(n), "qa", qaBetter[n]) for n in qaNames]),
              ("Time (us)", [("Pipeline time per event (us)", lambda r: r["pipeline"].get("Pipeline time per event (us)"), "pipeline", -1)]),
              ("Steps (us)", [("Step " + n, (lambda n: lambda r: r["steps"].get(n))(n), "step", -1) for n in tableSteps]),
              ("Kernels (us)", [("Kernel " + n, (lambda n: lambda r: r["kernels"].get(n))(n), "kernel", -1) for n in kernelNames])]
    groups = [g for g in groups if g[1]]

    cols = []  # Per column: name, first in group, values, text marks, background marks, better
    for g, cl in groups:
        for j, (name, get, cat, better) in enumerate(cl):
            values = [get(r) for r in results] if get else None
            text, back = markColumn(values, THRESHOLDS[cat]) if get else (None, None)
            cols.append((name, j == 0, values, text, back, better))

    def markClass(prefix, m, better):
        if m == 0:
            return []
        return [prefix + ("neutral" if better == 0 else ("good" if m * better > 0 else "bad"))]

    out = []
    out.append("<tr>" + "".join('<th class="grp" colspan="%d">%s</th>' % (len(c), html.escape(g)) for g, c in groups) + "</tr>")
    for i, r in enumerate(results):
        cells = []
        for name, first, values, text, back, better in cols:
            c = ["first"] if first else []
            if values is None:
                tip = "%s\n%s\nAuthorDate %s\nCommitDate %s%s" % (r["hash"], r["dates"][4], r["dates"][2], r["dates"][3], ("\n" + r["status"]) if r["status"] else "")
                c += ["commit"] + (["failed"] if r["status"] and r["status"] != "failed: qa" else [])
                txt = r["hash"][:10]
            else:
                v = values[i]
                tip = name
                prev = next((values[j] for j in range(i - 1, -1, -1) if values[j] is not None), None)
                if v is not None and prev:
                    tip += "\nprevious %s, change %+.2f%%" % (fmt(prev), (v - prev) / prev * 100)
                c += (["missing"] if v is None else []) + markClass("t", text[i], better) + markClass("b", back[i], better)
                txt = fmt(v)
            cells.append('<td class="%s" data-t="%s">%s</td>' % (" ".join(c), html.escape(tip), html.escape(txt)))
        out.append("<tr>%s</tr>" % "".join(cells))
    legend = "; ".join("%s: %s%s%s" % (k, ("%g%%" % (t["rel"] * 100)) if t["rel"] is not None else "", (" or %g" % t["abs"] if t["rel"] is not None else "%g" % t["abs"]) if t["abs"] is not None else "", (" (only above %g)" % t["min"]) if t["min"] else "") for k, t in THRESHOLDS.items())

    htmlFile = os.path.join(outDir, "benchmarkResults.html")
    with open(htmlFile, "w") as f:
        f.write("""<!doctype html>
<html><head><meta charset="utf-8"><title>Benchmark Results</title>
<style>
body { font-family: sans-serif; font-size: 12px; margin: 8px; background: #fff; color: #000; }
table { border-collapse: collapse; }
td, th { border: 1px solid #ccc; padding: 2px 5px; text-align: right; white-space: nowrap; }
th.grp { background: #eee; text-align: center; border-left: 3px solid #333; }
td.first { border-left: 3px solid #333; }
td.commit { font-family: monospace; text-align: left; position: sticky; left: 0; background: #fff; }
td.missing { color: #aaa; text-align: center; }
td.failed { background: #f99; }
td.tbad { color: #c00; font-weight: bold; }
td.tgood { color: #080; font-weight: bold; }
td.tneutral { color: #00c; font-weight: bold; }
td.bbad { background: #fdd; }
td.bgood { background: #dfd; }
td.bneutral { background: #ddf; }
tr:hover td { filter: brightness(0.88); }
#tip { position: fixed; display: none; background: #ffe; border: 1px solid #888; padding: 3px 6px; white-space: pre; pointer-events: none; z-index: 10; }
</style></head><body>
<p>%d commits, oldest first. Hover over a value to see its column (over a commit id: message, dates and status). Commit id in red: build or a benchmark run failed (a failed QA run alone is only shown in the tooltip). Kernels sorted by time in the last commit containing them.<br>
Text in red / green: worse / better than the previous commit with a value (blue: changed, no preferred direction), thresholds %s. Background light red / green: worse / better by more than %g times the threshold than the best / worst value since the last marked jump, from the commit after that value on, until the first commit going in the other direction.</p>
<table>
%s
</table>
<div style="height: 3em"></div><!-- Space for the tooltip of the last rows -->
<div id="tip"></div>
<script>
const tip = document.getElementById("tip");
document.querySelectorAll("td").forEach(td => {
  td.addEventListener("mousemove", e => { tip.textContent = td.dataset.t; tip.style.display = "block"; tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY + 12) + "px"; });
  td.addEventListener("mouseleave", () => { tip.style.display = "none"; });
});
</script>
</body></html>
""" % (len(results), html.escape(legend), TREND_FACTOR, "\n".join(out)))
    plots = [("pipeline", "Pipeline time per event", [("Pipeline time per event", [r["pipeline"].get("Pipeline time per event (us)") for r in results])]),
             ("steps", "Step times (total time)", [(n, [r["steps"].get(n) for r in results]) for n in tableSteps]),
             ("kernels", "Kernel times (slowest %d of the table)" % PLOT_KERNELS, [(n, [r["kernels"].get(n) for r in results]) for n in kernelNames[:PLOT_KERNELS]])]
    plots = [p for p in plots if p[2]]
    pipelineSeries = plots[0][2][0] if plots and plots[0][0] == "pipeline" else None  # Second y axis in the other plots
    plotFile = os.path.join(outDir, "benchmarkPlots.html")
    with open(plotFile, "w") as f:
        f.write("""<!doctype html>
<html><head><meta charset="utf-8"><title>Benchmark Plots</title>
<style>
body { font-family: sans-serif; font-size: 12px; margin: 8px; background: #fff; color: #000; }
svg.plot { display: block; margin-bottom: 16px; font-size: 11px; }
.ptitle { font-size: 14px; font-weight: bold; }
.frame { fill: none; stroke: #888; }
.grid { stroke: #e4e4e4; }
.ylab { text-anchor: end; fill: #333; }
.y2lab { text-anchor: start; fill: #333; }
.xlab { text-anchor: middle; fill: #333; }
polyline { fill: none; stroke-width: 1.5; }
.series.hl polyline { stroke-width: 4; }
.series.dim { opacity: 0.15; }
.legend { cursor: default; }
.lhit { fill: #000; fill-opacity: 0; } /* Invisible hover area per legend row, the rows touch each other */
.legend.hl .lhit { fill-opacity: 0.06; }
.legend.hl text { font-weight: bold; }
#tip { position: fixed; display: none; background: #ffe; border: 1px solid #888; padding: 3px 6px; white-space: pre; pointer-events: none; z-index: 10; }
</style></head><body>
<p>%d commits, oldest first (same filters as the table). Hover over a line or legend entry to highlight it, over a point for commit and value.</p>
%s
<div id="tip"></div>
<script>
const tip = document.getElementById("tip");
document.querySelectorAll("[data-t]").forEach(e => {
  e.addEventListener("mousemove", ev => { tip.textContent = e.dataset.t; tip.style.display = "block"; tip.style.left = (ev.clientX + 12) + "px"; tip.style.top = (ev.clientY + 12) + "px"; });
  e.addEventListener("mouseleave", () => { tip.style.display = "none"; });
});
document.querySelectorAll("svg.plot").forEach(svg => {
  const set = (s, on) => svg.querySelectorAll(".series, .legend").forEach(g => {
    g.classList.toggle("hl", on && g.dataset.s == s);
    if (g.classList.contains("series")) g.classList.toggle("dim", on && g.dataset.s != s);
  });
  svg.querySelectorAll(".series, .legend").forEach(g => {
    g.addEventListener("mouseenter", () => set(g.dataset.s, true));
    g.addEventListener("mouseleave", () => set(g.dataset.s, false));
  });
});
</script>
</body></html>
""" % (len(results), "\n".join(svgPlot(t, results, sr, pipelineSeries if name != "pipeline" else None) for name, t, sr in plots)))
    pdfs = []
    try:
        import matplotlib  # noqa: F401
        for name, t, sr in plots:
            pdfs.append(os.path.join(outDir, "benchmarkPlot_%s.pdf" % name))
            pdfPlot(pdfs[-1], t, results, sr, pipelineSeries if name != "pipeline" else None)
    except ImportError:
        print("Warning: matplotlib not available, no PDF plots (it is available in the environment of prepare.sh)")
    print("Wrote %s, %s and %s%s (%d commits, %d steps, %d kernels)" % (csvFile, htmlFile, plotFile, "".join(", " + os.path.basename(x) for x in pdfs), len(results), len(stepNames), len(kernelNames)))


if __name__ == "__main__":
    main()
