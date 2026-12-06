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

# Usage: benchmarkAnalyze.py RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [OPTIONS], OPTIONS comma separated without spaces:
#   allsteps: keep the Total Wall step and steps whose maximum is below SMALL_FRACTION_STEPS of the pipeline time (of the last commit with one)
#   allkernels: keep kernels whose maximum is below SMALL_FRACTION_KERNELS of the pipeline time
#   minKernelTime=n: keep kernels whose maximum is at least n us instead (overrides the fraction)
#   kernelFilter=xxx: keep only kernels whose name contains xxx
#   allcommits: keep commits whose compilation failed or that compiled nothing (nochange.txt)
# Processes the folders RESULT_DIR/benchmarkResults/<hash>/ (created by benchmarkCommits.py) of the commits in the range FIRST_COMMIT..LAST_COMMIT (both included, any git revisions of GIT_REPO, one must be an ancestor of the other),
# ordered as benchmarkCommits.py processes them: ancestors before descendants, commits without such a relation (only with merges) by commit date.
# Needs matplotlib (available in the environment of prepare.sh). Writes RESULT_DIR/benchmarkPlots.html (interactive), RESULT_DIR/benchmarkPlot_<plot>.pdf,
# and RESULT_DIR/benchmarkResults.csv (one line per commit, all values) and RESULT_DIR/benchmarkResults.html (table, hover for column names).

import csv
import math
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
    "qa": {"rel": None, "abs": 0, "min": 0},  # QA percentages: any change (the qa is deterministic), shown as absolute change in percent points
    "qacount": {"rel": 0, "abs": None, "min": 0},  # QA track / cluster counts: any change, shown as relative change
    "pipeline": {"rel": 0.01, "abs": None, "min": 0},
    "step": {"rel": 0.02, "abs": None, "min": 0},
    "kernel": {"rel": 0.05, "abs": 2000, "min": 500},
}
TREND_FACTOR = 2
SMALL_FRACTION_STEPS = 0.01  # Steps / kernels below this fraction of the pipeline time are dropped without the options allsteps / allkernels
SMALL_FRACTION_KERNELS = 0.001
TOP_PIPELINE, TOP_OTHER = 0.95, 0.9  # Fraction of the plot height reached by the maximum of the pipeline time / of the steps or kernels with the pipeline time on the second axis
MESSAGE_WIDTH = "30em"  # Display width of the commit message column in the table, longer messages are cut with "..." by the browser
PLOT_KERNELS = 10  # Number of slowest kernels (in table order) in the kernel plot
OPTIONS = ("allsteps", "allkernels", "allcommits", "minKernelTime=", "kernelFilter=")

# QA values taken from qa.txt: (column name, regex with the value as group 1, +1 if higher is better, -1 if lower is better, 0 neutral, threshold category)
# Eff / clone / fake: the first number of the QA Stats line, the average over the pt bins (the number in brackets is the ratio of the sums over all tracks)
RE_QA_STATS = r"^QA Stats: %s +- Eff +([\d.]+) \( *[\d.]+\) - Clone +([\d.]+) \( *[\d.]+\) - Fake +([\d.]+)"
RE_QA_CLUSTERS = r"^\s*%s: +([\d,]+) \( *([\d.]+)%%\)"
QA_VALUES = [
    ("QA Prim findable Eff (%)", (RE_QA_STATS % "Prim findable", 1), 1, "qa"),
    ("QA Prim findable Clone (%)", (RE_QA_STATS % "Prim findable", 2), 0, "qa"),
    ("QA Prim findable Fake (%)", (RE_QA_STATS % "Prim findable", 3), -1, "qa"),
    ("QA Sec all Eff (%)", (RE_QA_STATS % "Sec all", 1), 1, "qa"),
    ("QA Sec all Clone (%)", (RE_QA_STATS % "Sec all", 2), 0, "qa"),
    ("QA Sec all Fake (%)", (RE_QA_STATS % "Sec all", 3), -1, "qa"),
    ("QA Correctly attached clusters", (RE_QA_CLUSTERS % "Correctly attached clusters", 1), 1, "qacount"),
    ("QA Correctly attached clusters (%)", (RE_QA_CLUSTERS % "Correctly attached clusters", 2), 1, "qa"),
    ("QA Fake attached clusters (%)", (RE_QA_CLUSTERS % "Fake attached clusters", 2), -1, "qa"),
    ("QA Adjacent clusters (not rejected) (%)", (RE_QA_CLUSTERS % "Adjacent clusters \\(not rejected\\)", 2), 0, "qa"),
    ("QA Fake adjacent clusters (not rejected) (%)", (RE_QA_CLUSTERS % "Fake adjacent clusters \\(not rejected\\)", 2), -1, "qa"),
]
QA_EFF_PLOT = ([n for n, _, _, _ in QA_VALUES[3:6]], [n for n, _, _, _ in QA_VALUES[:3]])  # Plot with eff / clone / fake: Sec all on the left, Prim findable on the right axis
QA_DELTA_STEPS = (1, 0.1)  # QA plots: change in percent points per grid line on the left / right axis
QA_CLUSTER_PLOT = (["QA Fake attached clusters (%)", "QA Adjacent clusters (not rejected) (%)", "QA Fake adjacent clusters (not rejected) (%)"], ["QA Correctly attached clusters (%)"])  # Left / right axis
QA_REGEX = [(n, re.compile(x), g) for n, (x, g), _, _ in QA_VALUES]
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
    r = {"pipeline": {}, "qa": {}, "qaTracks": None, "steps": {}, "kernels": {}, "status": ""}
    if os.path.exists(os.path.join(d, "compilation.failed")):
        r["status"] = "compilation failed"
        return r
    if os.path.exists(os.path.join(d, "nochange.txt")):
        r["status"] = "no change"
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
            r["pipeline"]["Tracks (average)"] = round(sum(tracks) / len(tracks))
        for m in map(RE_PIPELINE.search, lines):  # search: other output (e.g. CUDA warnings) can overwrite the start of the line
            if m:
                r["pipeline"]["Pipeline time per event (us)"] = round(float(m.group(3)) * 1e6)
    lines = readLines(os.path.join(d, "qa.txt"))
    if lines:
        tracks = [int(m.group(1)) for m in map(RE_TRACKS.match, lines) if m]
        if tracks:
            r["qaTracks"] = round(sum(tracks) / len(tracks))
        for l in lines:
            for n, x, g in QA_REGEX:
                m = x.match(l)
                if m and n not in r["qa"]:
                    r["qa"][n] = num(m.group(g))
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


def gitHistory(repo, firstArg, lastArg):
    """Commits of the range (both included) in processing order as {hash: (author date, commit date, subject)}."""
    def git(*args, check=True):
        p = subprocess.run(["git", "-C", repo] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if check and p.returncode:
            sys.exit("git " + " ".join(args) + " failed: " + p.stderr.strip())
        return p.stdout if check else p.returncode

    first, last = (git("rev-parse", "--verify", c + "^{commit}").strip() for c in (firstArg, lastArg))
    if git("merge-base", "--is-ancestor", first, last, check=False):
        if git("merge-base", "--is-ancestor", last, first, check=False):
            sys.exit("Neither of the commits " + firstArg + " and " + lastArg + " is an ancestor of the other")
        first, last = last, first  # range given in reverse order
    history = {}
    for line in (git("log", "--no-walk", "--no-decorate", "--no-show-signature", "--format=%H%x00%aI%x00%cI%x00%s", first) + git("log", "--reverse", "--date-order", "--no-decorate", "--no-show-signature", "--format=%H%x00%aI%x00%cI%x00%s", first + ".." + last)).split("\n"):
        if line:
            commit, *metadata = line.split("\0", 3)
            history[commit] = metadata
    return history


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
    if d == 0:
        return 0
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


def deltaSeries(p):
    """For plots with p["delta"] = (left step, right step): per series the change to its first value in grid lines (left / right step per line), offset by one grid line per series.
    Returns [(label, plotted values, original values, right axis)]."""
    out = []
    for right, sr in ((False, p["series"]), (True, p["series2"])):
        for name, vs in sr:
            first = next((v for v in vs if v is not None), None)
            if first is None:
                continue
            k = len(out)
            out.append((name + (" (right axis)" if right else ""), [None if v is None else (v - first) / p["delta"][right] + k for v in vs], vs, right))
    return out


def svgPlot(results, p):
    """Inline SVG line plot of plot spec p (see plotSpecs), x = commit index; hover on a line / legend entry highlights it, hover on a point shows commit and value.
    Series on the second y axis (right) are drawn dashed."""
    W, H, L, R, T, B = 1160, 420, 70, 390, 30, 40
    vals = [v for _, vs in p["series"] for v in vs if v is not None]
    if not vals:
        return ""
    sc = p["scale"]
    n = max(len(results) - 1, 1)
    X = lambda i: L + (W - L - R) * i / n
    o = ['<svg class="plot" width="%d" height="%d" viewBox="0 0 %d %d"><text x="%d" y="18" class="ptitle">%s</text>' % (W, H, W, H, L, html.escape(p["title"]))]
    o.append('<rect x="%d" y="%d" width="%d" height="%d" class="frame"/>' % (L, T, W - L - R, H - T - B))
    for k in range(0, len(results), max(1, len(results) // 10)):
        o.append('<text x="%.1f" y="%d" class="xlab">%d</text>' % (X(k), H - B + 15, k))
    o.append('<text x="%d" y="%d" class="xlab">commit index</text>' % ((W - R + L) // 2, H - 5))
    if p.get("delta"):
        ds = deltaSeries(p)
        allSeries = [(label, vs, right) for label, vs, _, right in ds]
        orig = [o for _, _, o, _ in ds]
        v = [x for _, vs, _ in allSeries for x in vs if x is not None]
        ymin, ymax = math.floor(min(v)) - 1, math.ceil(max(v)) + 1
        Yd = lambda x: T + (H - T - B) * (1 - (x - ymin) / (ymax - ymin))
        axes = {False: Yd, True: Yd}
        step = max(1, (ymax - ymin) // 25)  # Label at most ~25 grid lines
        for k in range(ymin, ymax + 1):
            o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="grid"/>' % (L, W - R, Yd(k), Yd(k)))
            if k % step == 0:
                o.append('<text x="%d" y="%.1f" class="ylab">%+.4g</text><text x="%d" y="%.1f" class="y2lab">%+.4g</text>' % (L - 5, Yd(k) + 4, k * p["delta"][0], W - R + 5, Yd(k) + 4, k * p["delta"][1]))
        for right, x2 in ((False, 15), (True, W - R + 55)):
            o.append('<text x="%d" y="%d" class="ylab" transform="rotate(%d %d %d)">%s</text>' % (x2, H // 2, 90 if right else -90, x2, H // 2, html.escape("change to first value (%g per line)" % p["delta"][right])))
    else:
        allSeries = [(name, vs, False) for name, vs in p["series"]] + [(name, vs, True) for name, vs in p["series2"] if any(v is not None for v in vs)]
        orig = [vs for _, vs, _ in allSeries]
        axes = {}
    for right in (False, True) if not p.get("delta") else ():
        v = [x for _, vs, r in allSeries if r == right for x in vs if x is not None]
        if not v:
            continue
        ymin, ymax = min(0, min(v)), max(v) / (TOP_PIPELINE if right or not p["series2"] else TOP_OTHER)
        if ymax <= ymin:  # All values 0
            ymax = ymin + 1
        axes[right] = (lambda ymin, ymax: lambda x: T + (H - T - B) * (1 - (x - ymin) / (ymax - ymin)))(ymin, ymax)
        for k in range(6):
            y = ymin + (ymax - ymin) * k / 5
            if right:
                o.append('<text x="%d" y="%.1f" class="y2lab">%.4g</text>' % (W - R + 5, axes[right](y) + 4, y / sc))
            else:
                o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="grid"/><text x="%d" y="%.1f" class="ylab">%.4g</text>' % (L, W - R, axes[right](y), axes[right](y), L - 5, axes[right](y) + 4, y / sc))
        x2 = W - R + 55 if right else 15
        o.append('<text x="%d" y="%d" class="ylab" transform="rotate(%d %d %d)">%s</text>' % (x2, H // 2, 90 if right else -90, x2, H // 2, html.escape(p["y2label"] if right else p["ylabel"])))
    for s, (name, vs, right) in enumerate(allSeries):
        Y = axes[right]
        col = "#000" if right and len(p["series2"]) == 1 and not p.get("delta") else PLOT_COLORS[s % len(PLOT_COLORS)]
        label = name + (" (right axis)" if right and not p.get("delta") else "")
        pts = " ".join("%.1f,%.1f" % (X(i), Y(v)) for i, v in enumerate(vs) if v is not None)
        o.append('<g class="series" data-s="%d"><polyline points="%s" stroke="%s"%s data-t="%s"/>' % (s, pts, col, ' stroke-dasharray="5,3"' if right else "", html.escape(label)))
        for i, v in enumerate(vs):
            if v is not None:
                o.append('<circle cx="%.1f" cy="%.1f" r="%s" fill="%s" data-t="%s"/>' % (X(i), Y(v), "2" if right else "2.5", col, html.escape("%s\ncommit %d %s %s\n%s %s" % (label, i, results[i]["hash"][:10], results[i]["dates"][2], fmt(orig[s][i]), p["unit"]))))
        o.append('</g><g class="legend" data-s="%d"><rect x="%d" y="%d" width="%d" height="16" class="lhit"/><rect x="%d" y="%d" width="12" height="3" fill="%s"/><text x="%d" y="%d">%s</text></g>' % (s, W - R + 66, T - 1 + 16 * s, R - 66, W - R + 70, T + 6 + 16 * s, col, W - R + 86, T + 11 + 16 * s, html.escape(label[:45])))
    o.append("</svg>")
    return "".join(o)


def pdfPlot(file, results, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 6))
    if p.get("delta"):
        ds = deltaSeries(p)
        for s, (label, vs, _, right) in enumerate(ds):
            xs = [i for i, v in enumerate(vs) if v is not None]
            ax.plot(xs, [vs[i] for i in xs], marker=".", markersize=3, linewidth=1, linestyle="--" if right else "-", color=PLOT_COLORS[s % len(PLOT_COLORS)], label=label)
        v = [x for _, vs, _, _ in ds for x in vs if x is not None]
        ymin, ymax = math.floor(min(v)) - 1, math.ceil(max(v)) + 1
        step = max(1, (ymax - ymin) // 25)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(range(ymin, ymax + 1), minor=True)
        ticks = [k for k in range(ymin, ymax + 1) if k % step == 0]
        ax.set_yticks(ticks, ["%+.4g" % (k * p["delta"][0]) for k in ticks])
        ax.grid(alpha=0.3, which="both")
        ax2 = ax.twinx()
        ax2.set_ylim(ymin, ymax)
        ax2.set_yticks(ticks, ["%+.4g" % (k * p["delta"][1]) for k in ticks])
        ax.set_ylabel("change to first value (%g per line)" % p["delta"][0])
        ax2.set_ylabel("change to first value (%g per line), dashed curves" % p["delta"][1])
        ax.set_title(p["title"])
        ax.set_xlabel("commit index")
        ax.set_xlim(0, max(len(results) - 1, 1))
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.07, 1))
        fig.tight_layout()
        fig.savefig(file)
        plt.close(fig)
        return
    sc = p["scale"]
    s = 0
    for name, vs in p["series"]:
        xs = [i for i, v in enumerate(vs) if v is not None]
        ax.plot(xs, [vs[i] / sc for i in xs], marker=".", markersize=3, linewidth=1, color=PLOT_COLORS[s % len(PLOT_COLORS)], label=name)
        s += 1
    ax.set_title(p["title"])
    ax.set_xlabel("commit index")
    ax.set_xlim(0, max(len(results) - 1, 1))  # All commits, as in the HTML plots
    ax.set_ylabel(p["ylabel"])
    ymax = max((v for _, vs in p["series"] for v in vs if v is not None), default=0) / sc
    ax.set_ylim(0, ymax / (TOP_OTHER if p["series2"] else TOP_PIPELINE) if ymax > 0 else 1)
    ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    series2 = [(name, vs) for name, vs in p["series2"] if any(v is not None for v in vs)]
    if series2:
        ax2 = ax.twinx()
        for name, vs in series2:
            xs = [i for i, v in enumerate(vs) if v is not None]
            ax2.plot(xs, [vs[i] / sc for i in xs], linestyle="--", linewidth=1, color="black" if len(series2) == 1 else PLOT_COLORS[s % len(PLOT_COLORS)], label=name + " (right axis)")
            s += 1
        ax2.set_ylabel(p["y2label"])
        ax2.set_ylim(0, max(max(v for _, vs in series2 for v in vs if v is not None) / sc / TOP_PIPELINE, 1e-9))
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
        return str(v)
    return "%d" % v


def main():
    if len(sys.argv) < 5 or len(sys.argv) > 6:
        sys.exit("Usage: " + sys.argv[0] + " RESULT_DIR GIT_REPO FIRST_COMMIT LAST_COMMIT [OPTIONS], OPTIONS comma separated: " + ",".join(OPTIONS))
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        sys.exit("matplotlib not available, needed for the PDF plots (it is available in the environment of prepare.sh)")
    options = {}
    for o in sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else []:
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
    history = gitHistory(repo, sys.argv[3], sys.argv[4])
    dates = {h: m for h, m in history.items() if os.path.isdir(os.path.join(resultDir, h)) and not os.path.exists(os.path.join(resultDir, h, "running.tmp"))}  # running.tmp: commit still being benchmarked
    print("%d commits in range, %d with results" % (len(history), len(dates)))
    results = []
    for h in dates:
        r = parseCommit(os.path.join(resultDir, h))
        r["hash"] = h
        r["dates"] = dates[h]
        results.append(r)

    if "allcommits" not in options:
        n = len(results)
        nFailed = sum(r["status"] == "compilation failed" for r in results)
        results = [r for r in results if r["status"] not in ("compilation failed", "no change")]
        if n != len(results):
            print("Dropping %d commits (%d * compilation failed, %d * no code changes)" % (n - len(results), nFailed, n - len(results) - nFailed))

    pipelineNames = mergeNames(results, "pipeline")
    stepNames = mergeNames(results, "steps")
    kernelNames = mergeNames(results, "kernels")
    lastTime = {}  # Kernel time in the last commit where the kernel is present
    for r in results:
        lastTime.update(r["kernels"])
    kernelNames.sort(key=lambda n: -lastTime[n])
    qaNames = [n for n, _, _, _ in QA_VALUES if any(n in r["qa"] for r in results)]
    csvFile = os.path.join(outDir, "benchmarkResults.csv")
    with open(csvFile, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Index", "Commit", "AuthorDate", "CommitDate", "Message", "Status"] + pipelineNames + ["QA Tracks (average)"] + qaNames + ["Step: " + n for n in stepNames] + ["Kernel: " + n for n in kernelNames])
        for i, r in enumerate(results):
            w.writerow([i, r["hash"], r["dates"][0], r["dates"][1], r["dates"][2], r["status"] or "ok"] + [fmt(r["pipeline"].get(n)) for n in pipelineNames] + [fmt(r["qaTracks"])] + [fmt(r["qa"].get(n)) for n in qaNames] + [fmt(r["steps"].get(n)) for n in stepNames] + [fmt(r["kernels"].get(n)) for n in kernelNames])

    pipelineTime = next((r["pipeline"]["Pipeline time per event (us)"] for r in reversed(results) if r["pipeline"].get("Pipeline time per event (us)")), None)
    if "allsteps" not in options:
        stepNames = [n for n in stepNames if n != "Total Wall" and (not pipelineTime or maxValue(results, "steps", n) >= SMALL_FRACTION_STEPS * pipelineTime)]
    if "allkernels" not in options and (minKernelTime is not None or pipelineTime):
        limit = minKernelTime if minKernelTime is not None else SMALL_FRACTION_KERNELS * pipelineTime
        kernelNames = [n for n in kernelNames if maxValue(results, "kernels", n) >= limit]
    if "kernelFilter" in options:
        kernelNames = [n for n in kernelNames if options["kernelFilter"] in n]

    qaBetter = {n: (b, c) for n, _, b, c in QA_VALUES}
    tableSteps = [n for n in stepNames if not n.endswith(" CPU")]  # Table: total time per step, DMA and general steps as they are
    # Column groups: (title, [(column name, getter, category, better)]), better: +1 higher is better, -1 lower is better, 0 neutral
    groups = [("Commit", [("Commit", None, None, 0), ("Message", None, None, 0)]),
              ("Physics", [("Tracks (average) - pipelined", lambda r: r["pipeline"].get("Tracks (average)"), "tracks", 0), ("Tracks (average) - QA", lambda r: r["qaTracks"], "qacount", 0)] + [(n, (lambda n: lambda r: r["qa"].get(n))(n), qaBetter[n][1], qaBetter[n][0]) for n in qaNames]),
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
            if values is None:  # Commit number and message
                tip = "%s\n%s\nAuthorDate %s\nCommitDate %s%s" % (r["hash"], r["dates"][2], r["dates"][0], r["dates"][1], ("\n" + r["status"]) if r["status"] else "")
                if name == "Commit":
                    c += ["commit"] + (["failed"] if r["status"] and r["status"] not in ("failed: qa", "no change") else [])
                    txt = str(i)
                else:
                    c += ["msg"]
                    txt = r["dates"][2]
            else:
                v = values[i]
                tip = name
                prev = next((values[j] for j in range(i - 1, -1, -1) if values[j] is not None), None)
                if v is not None and prev:
                    tip += "\nprevious %s, change %+.2f%%" % (fmt(prev), (v - prev) / prev * 100)
                c += (["missing"] if v is None else []) + markClass("t", text[i], better) + markClass("b", back[i], better)
                txt = fmt(v)
            content = ('<div class="msg">%s</div>' if "msg" in c else "%s") % html.escape(txt)  # Cut by display width, not by the number of characters
            cells.append('<td class="%s" data-t="%s">%s</td>' % (" ".join(c), html.escape(tip), content))
        out.append("<tr>%s</tr>" % "".join(cells))
    cells = []  # Last row: change between the first and the last commit with a value, marked with the threshold criterion only (no trend)
    for (name, first, values, text, back, better), cat in zip(cols, [cat for g, cl in groups for _, _, cat, _ in cl]):
        c = ["first"] if first else []
        if values is None:
            c += ["commit"] if name == "Commit" else ["msg"]
            txt, tip = ("Δ", "Change first → last commit") if name == "Commit" else ("Change first → last commit", "Difference in percent points for percentages, relative change in percent otherwise")
        else:
            v = [x for x in values if x is not None]
            if len(v) < 2:
                c += ["missing"]
                txt, tip = MISSING, name
            else:
                diff = THRESHOLDS[cat]["rel"] is None  # Percentages with absolute threshold: difference in percent points
                txt = ("%+.3f" % (v[-1] - v[0])) if diff else ("%+.2f" % ((v[-1] - v[0]) / v[0] * 100) if v[0] else MISSING)
                tip = "%s\nfirst %s, last %s" % (name, fmt(v[0]), fmt(v[-1]))
                c += markClass("t", significant(v[0], v[-1], THRESHOLDS[cat]), better)
        content = ('<div class="msg">%s</div>' if "msg" in c else "%s") % html.escape(txt)
        cells.append('<td class="%s" data-t="%s">%s</td>' % (" ".join(c), html.escape(tip), content))
    out.append('<tr class="total">%s</tr>' % "".join(cells))
    legend = "; ".join("%s: %s%s%s" % (k, ("%g%%" % (t["rel"] * 100)) if t["rel"] is not None else "", (" or %g" % t["abs"] if t["rel"] is not None else "%g" % t["abs"]) if t["abs"] is not None else "", (" (only above %g)" % t["min"]) if t["min"] else "") for k, t in THRESHOLDS.items() if k not in ("qa", "qacount"))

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
td.commit { position: sticky; left: 0; background: #fff; }
td.msg { text-align: left; }
div.msg { width: %s; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
td.missing { color: #aaa; text-align: center; }
td.failed { background: #f99; }
td.tbad { color: #c00; font-weight: bold; }
td.tgood { color: #080; font-weight: bold; }
td.tneutral { color: #00c; font-weight: bold; }
td.bbad { background: #fdd; }
td.bgood { background: #dfd; }
td.bneutral { background: #ddf; }
tr:hover td { filter: brightness(0.88); }
tr.total td { border-top: 3px solid #333; }
#tip { position: fixed; display: none; background: #ffe; border: 1px solid #888; padding: 3px 6px; white-space: pre; pointer-events: none; z-index: 10; }
</style></head><body>
<p>%d commits, ancestors before descendants. Hover over a value to see its column (over the commit number or message: hash, message, dates and status). Commit number in red: build or a benchmark run failed (a failed QA run alone is only shown in the tooltip). Kernels sorted by time in the last commit containing them.<br>
Text in red / green: worse / better than the previous commit with a value (blue: changed, no preferred direction), thresholds %s. Background light red / green: worse / better by more than %g times the threshold than the best / worst value since the last marked jump, from the commit after that value on, until the first commit going in the other direction. Last row: change between the first and the last commit with a value (percent points for percentages, relative change in percent otherwise, without %% sign), marked with the threshold only. QA values (tracks, efficiencies, clusters) are marked on any change.</p>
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
""" % (MESSAGE_WIDTH, len(results), html.escape(legend), TREND_FACTOR, "\n".join(out)))
    pipeline = ("Pipeline time per event", [r["pipeline"].get("Pipeline time per event (us)") for r in results])
    qaSeries = lambda names: [(n[3:], [r["qa"].get(n) for r in results]) for n in names if n in qaNames]  # Without "QA " prefix
    timePlot = {"scale": 1000, "unit": "us", "ylabel": "time (ms)", "y2label": "Pipeline time per event (ms)"}
    qaPlot = {"scale": 1, "unit": "%", "ylabel": "%", "y2label": "%"}
    # Plot specs: name (PDF file), title, series (left axis), series2 (right axis), scale (value / scale on the axis), unit (tooltip), axis labels
    plots = [dict(timePlot, name="pipeline", title="Pipeline time per event", series=[pipeline], series2=[]),
             dict(timePlot, name="steps", title="Step times (total time)", series=[(n, [r["steps"].get(n) for r in results]) for n in tableSteps], series2=[pipeline]),
             dict(timePlot, name="kernels", title="Kernel times (slowest %d of the table)" % PLOT_KERNELS, series=[(n, [r["kernels"].get(n) for r in results]) for n in kernelNames[:PLOT_KERNELS]], series2=[pipeline]),
             dict(qaPlot, name="qa_tracks", title="Tracking efficiency, clone and fake rate (average over pt bins), change to the first commit in percent points, curves offset by one line", series=qaSeries(QA_EFF_PLOT[0]), series2=qaSeries(QA_EFF_PLOT[1]), delta=QA_DELTA_STEPS),
             dict(qaPlot, name="qa_clusters", title="Cluster attachment (fraction of all clusters), change to the first commit in percent points, curves offset by one line", series=qaSeries(QA_CLUSTER_PLOT[0]), series2=qaSeries(QA_CLUSTER_PLOT[1]), delta=QA_DELTA_STEPS)]
    plotNames = [p["name"] for p in plots]
    plots = [p for p in plots if any(v is not None for _, vs in p["series"] for v in vs)]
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
<p>%d commits, ancestors before descendants (same filters as the table). Hover over a line or legend entry to highlight it, over a point for commit and value.</p>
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
""" % (len(results), "\n".join(svgPlot(results, p) for p in plots)))
    pdfs = []
    for p in plots:
        path = os.path.join(outDir, "benchmarkPlot_%s.pdf" % p["name"])
        pdfPlot(path, results, p)
        pdfs.append(path)
    for name in plotNames:  # Remove the PDFs of plots without data, left from a previous call
        path = os.path.join(outDir, "benchmarkPlot_%s.pdf" % name)
        if path not in pdfs and os.path.isfile(path):
            os.remove(path)
    print("Wrote %s, %s and %s%s (%d commits, %d steps, %d kernels)" % (csvFile, htmlFile, plotFile, "".join(", " + os.path.basename(x) for x in pdfs), len(results), len(stepNames), len(kernelNames)))


if __name__ == "__main__":
    main()
