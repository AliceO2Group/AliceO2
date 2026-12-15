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
"""Read-only tools over a local "gridstore" database of AliEn per-job data.

AliEn purges per-subjob data (state, CE, CPU, max RSS, PSS, traces) a few days
after a train's grid jobs end. A local collector can keep it in an SQLite file
(``grid.sqlite``: tables ``subjob``, ``masterjob``, ``train``, ``trace``, ... and
the views ``subjob_latest``, ``masterjob_latest``, ``trace_latest``,
``train_masterjob_any``). These tools only read that file. They are registered
only when it exists, so the server is unchanged for everybody else.

Location: ``$HYPERLOOP_GRIDSTORE_DB``, default ``~/src/data/gridstore/grid.sqlite``.
The collector's own index (``index.sqlite``) and the parser's ``parse.lock`` are
looked up next to it, and are optional.

The database is opened with ``mode=ro`` and a busy timeout, because a parse may be
writing to it at the same time.

Measurement semantics (they are repeated in the tool output):

* ``rss_max_gb`` is the job's peak RSS. It is an upper bound on the memory the job
  needed: shared pages are counted once per process.
* ``pss_gb`` is the LAST monitoring sample, not a peak. AliEn drops it ~20 h after
  the job ends, and many finished jobs show ~0.15 GB taken while the wrapper saves
  output, after the payload has exited. Only samples close to the job's max RSS
  can stand for its working set.
* Rows imported from older caches (``source = 'legacy'``) have short site names, no
  queue and no PSS.
"""

from __future__ import annotations

import asyncio
import collections
import datetime
import math
import os
import re
import sqlite3
import urllib.parse

DEFAULT_DB = os.path.expanduser("~/src/data/gridstore/grid.sqlite")
DB_ENV = "HYPERLOOP_GRIDSTORE_DB"
BUSY_TIMEOUT_S = 60
# A PSS sample counts as "taken mid-run" when it is at least this fraction of the
# job's max RSS. Sampled while the payload runs, PSS sits close to max RSS (it
# never exceeds it); sampled while saving output it is ~5 % of it. The deciles of
# pss/rss on the first stored trains are 0.05 0.06 0.08 | 0.91 0.99 1.0 ..., so any
# cut between 0.1 and 0.9 gives the same split.
PSS_MIDRUN_FRAC = 0.5
MIN_JOBS = 5  # per group and side, as in the AODNative site-matched study

RSS_NOTE = ("max RSS = per-job peak, an upper bound (shared memory counted once per "
            "process)")
PSS_NOTE = ("PSS = the LAST monitoring sample, NOT a peak (dropped by AliEn ~20 h after "
            "the job ends; a sample taken while saving output reads ~0.15 GB)")


def db_path() -> str:
    return os.path.expanduser(os.environ.get(DB_ENV) or DEFAULT_DB)


def available() -> bool:
    return os.path.isfile(db_path())


def _connect(path: str | None = None) -> sqlite3.Connection:
    path = path or db_path()
    uri = "file:" + urllib.parse.quote(os.path.abspath(path)) + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_S)
    con.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_S * 1000}")
    con.execute("PRAGMA query_only = ON")
    con.row_factory = sqlite3.Row
    return con


# ---------------------------------------------------------------- helpers --

def _pct(vals: list[float], ps=(25, 50, 75, 95, 100)) -> dict:
    """Linear-interpolated percentiles (no numpy in the server env)."""
    s = sorted(vals)
    n = len(s)
    out = {}
    for p in ps:
        if not n:
            out[p] = None
            continue
        k = (n - 1) * p / 100.0
        lo, hi = int(k), min(int(k) + 1, n - 1)
        out[p] = s[lo] + (s[hi] - s[lo]) * (k - lo)
    return out


def _median(vals):
    return _pct(vals, (50,))[50] if vals else None


def _f(v, fmt="{:.2f}", none="-"):
    return none if v is None else fmt.format(v)


def _wgeo(pairs: list[tuple[float, float]]) -> float | None:
    """Weighted geometric mean of (weight, value) pairs with value > 0."""
    pairs = [(w, v) for w, v in pairs if v and v > 0 and w > 0]
    if not pairs:
        return None
    tw = sum(w for w, _ in pairs)
    return math.exp(sum(w * math.log(v) for w, v in pairs) / tw)


_SUBJOB_COLS = ("subjob_pid, masterjob_pid, state, exit_code, exit_reason, site, queue, "
                "nfiles, input_gb, run_s, save_s, cpu_pct, rss_max_gb, virt_gb, "
                "pss_gb, swap_pss_gb, source")


def _subjobs(con: sqlite3.Connection, train_ids: list[int]) -> dict[int, list[sqlite3.Row]]:
    """train_id -> its rows of subjob_latest.

    Legacy subjob/masterjob rows carry no train id, so the masterjobs of a train
    come from train_masterjob_any (train.jsp / legacy pid lists) plus any masterjob
    row that names the train.
    """
    out: dict[int, list] = {t: [] for t in train_ids}
    if not train_ids:
        return out
    marks = ",".join("?" * len(train_ids))
    rows = con.execute(f"""
        WITH tm AS (
          SELECT train_id, masterjob_pid FROM train_masterjob_any WHERE train_id IN ({marks})
          UNION
          SELECT train_id, masterjob_pid FROM masterjob WHERE train_id IN ({marks}))
        SELECT tm.train_id AS tid, {', '.join('s.' + c.strip() for c in _SUBJOB_COLS.split(','))}
          FROM subjob_latest s JOIN tm ON tm.masterjob_pid = s.masterjob_pid""",
                       list(train_ids) * 2).fetchall()
    for r in rows:
        out[r["tid"]].append(r)
    return out


def _masterjob_cover(con, train_id: int) -> dict:
    """How many masterjobs the train has and how many have subjob rows."""
    r = con.execute("""
        WITH tm AS (SELECT masterjob_pid FROM train_masterjob_any WHERE train_id = ?
                    UNION SELECT masterjob_pid FROM masterjob WHERE train_id = ?)
        SELECT (SELECT count(*) FROM tm) AS known,
               count(m.masterjob_pid) AS parsed,
               coalesce(sum(m.purged), 0) AS purged,
               coalesce(sum(m.n_subjobs), 0) AS n_subjobs,
               coalesce(sum(m.source = 'store'), 0) AS store
          FROM masterjob_latest m WHERE m.masterjob_pid IN (SELECT masterjob_pid FROM tm)""",
                    (train_id, train_id)).fetchone()
    return dict(r) if r else {}


def _train_info(con, train_id: int) -> dict:
    r = con.execute("SELECT dataset_name, package_tag, target, cpu_cores, state "
                    "FROM train_latest WHERE train_id = ?", (train_id,)).fetchone()
    return dict(r) if r else {}


def _state_ok(state: str):
    """Predicate for the `state` argument: exact name(s), comma-separated; '' / ALL = any."""
    st = (state or "").strip().upper()
    if st in ("", "ALL", "*"):
        return lambda s: True, "all states"
    want = {x.strip() for x in st.split(",") if x.strip()}
    return (lambda s: (s or "").upper() in want), "state " + ",".join(sorted(want))


def _header(con, tid: int) -> str:
    info = _train_info(con, tid)
    if not info:
        return f"train {tid}"
    return (f"train {tid}: {info.get('dataset_name') or '?'}, {info.get('package_tag') or '?'}"
            f", {info.get('target') or '?'}")


# ------------------------------------------------------------ the tools --

def train_memory(train_ids: list[int], state: str = "DONE") -> str:
    ok, st_label = _state_ok(state)
    con = _connect()
    try:
        by_train = _subjobs(con, [int(t) for t in train_ids])
        out = [f"Per-job memory from the gridstore ({st_label}). {RSS_NOTE}. {PSS_NOTE}; "
               f"PSS stats below use only samples taken mid-run "
               f"(pss >= {PSS_MIDRUN_FRAC:g} x max RSS).", ""]
        for tid, rows in by_train.items():
            cov = _masterjob_cover(con, tid)
            out.append(f"## {_header(con, tid)}")
            if not rows:
                out.append(f"  no subjob rows in the store (masterjobs known: {cov.get('known', 0)}, "
                           f"parsed: {cov.get('parsed', 0)}, purged: {cov.get('purged', 0)})")
                out.append("")
                continue
            sel = [r for r in rows if ok(r["state"])]
            src = collections.Counter(r["source"] for r in sel)
            rss = [r["rss_max_gb"] for r in sel if r["rss_max_gb"] is not None]
            out.append(f"  subjob rows {len(rows)} (all states), counted {len(sel)} "
                       f"[store {src.get('store', 0)}, legacy {src.get('legacy', 0)}]; "
                       f"masterjobs {cov.get('parsed', 0)}/{cov.get('known', 0)} parsed"
                       + (f", {cov['purged']} purged" if cov.get("purged") else ""))
            if not sel:
                out.append("")
                continue
            out.append(f"  max RSS coverage: {len(rss)}/{len(sel)} jobs")
            if rss:
                p = _pct(rss)
                out.append(f"  max RSS GB: p25 {p[25]:.2f}  median {p[50]:.2f}  p75 {p[75]:.2f}  "
                           f"p95 {p[95]:.2f}  max {p[100]:.2f}")
            with_pss = [r for r in sel if r["pss_gb"] is not None]
            if not with_pss:
                out.append("  PSS: none sampled" + (" (legacy rows have no PSS)"
                                                     if src.get("legacy") else ""))
            else:
                mid = [r for r in with_pss if r["rss_max_gb"] and
                       r["pss_gb"] >= PSS_MIDRUN_FRAC * r["rss_max_gb"]]
                late = len(with_pss) - len(mid)
                line = (f"  PSS sampled {len(with_pss)}/{len(sel)} jobs; mid-run {len(mid)}, "
                        f"excluded {late} (sample < {PSS_MIDRUN_FRAC:g} x max RSS, i.e. taken "
                        f"while saving)")
                out.append(line)
                if mid:
                    pv = [r["pss_gb"] for r in mid]
                    p = _pct(pv)
                    ratio = _median([r["pss_gb"] / r["rss_max_gb"] for r in mid])
                    out.append(f"  last-sample PSS GB (mid-run only, not a peak): p25 {p[25]:.2f}  "
                               f"median {p[50]:.2f}  p75 {p[75]:.2f}  p95 {p[95]:.2f}  "
                               f"max {p[100]:.2f}; median PSS/maxRSS {ratio:.2f}")
                sw = [r["swap_pss_gb"] for r in with_pss if r["swap_pss_gb"] is not None]
                nsw = sum(1 for v in sw if v > 0)
                out.append(f"  swap PSS: {nsw}/{len(sw)} sampled jobs > 0"
                           + (f", median of those {_median([v for v in sw if v > 0]):.2f} GB, "
                              f"max {max(sw):.2f} GB" if nsw else ""))
            out.append("")
        return "\n".join(out).rstrip()
    finally:
        con.close()


def _site_eff(rows) -> float | None:
    """CPU / wall over the jobs, as iostat.jsp computes it per site."""
    cpu = wall = 0.0
    for r in rows:
        if r["cpu_pct"] is not None and r["run_s"]:
            cpu += r["cpu_pct"] / 100.0 * r["run_s"]
            wall += r["run_s"]
    return cpu / wall if wall > 0 else None


_METRICS = (
    # label, per-group value, unit/format
    ("max RSS (median)", lambda rs: _median([r["rss_max_gb"] for r in rs
                                             if r["rss_max_gb"] is not None]), "{:.2f} GB"),
    ("run time (median)", lambda rs: _median([r["run_s"] for r in rs if r["run_s"]]), "{:,.0f} s"),
    ("CPU eff (CPU/wall)", _site_eff, "{:.3f}"),
    ("input GB/job (median)", lambda rs: _median([r["input_gb"] for r in rs
                                                  if r["input_gb"] is not None]), "{:.2f}"),
)


def compare_trains(train_a: int, train_b: int, match_sites: bool = True,
                   state: str = "DONE", min_jobs: int = MIN_JOBS, top_groups: int = 12) -> str:
    ok, st_label = _state_ok(state)
    con = _connect()
    try:
        data = _subjobs(con, [int(train_a), int(train_b)])
        ha, hb = _header(con, train_a), _header(con, train_b)
    finally:
        con.close()
    ra = [r for r in data[train_a] if ok(r["state"])]
    rb = [r for r in data[train_b] if ok(r["state"])]
    out = [f"Grid per-job comparison from the gridstore ({st_label}): A={ha}",
           f"  vs B={hb}",
           "Ratios read B/A. " + RSS_NOTE + ". PSS is not compared (last sample, not a peak).",
           ""]
    if not ra or not rb:
        out.append(f"No jobs to compare (A: {len(ra)}, B: {len(rb)}).")
        return "\n".join(out)

    def src(rows):
        c = collections.Counter(r["source"] for r in rows)
        return f"store {c.get('store', 0)}, legacy {c.get('legacy', 0)}"

    out.append(f"jobs: A {len(ra)} [{src(ra)}], B {len(rb)} [{src(rb)}]")
    out.append("")
    out.append("Overall (all jobs, no site matching)")
    out.append(f"  {'metric':<24}{'A':>12}{'B':>12}{'B/A':>8}")
    for label, fn, fmt in _METRICS:
        va, vb = fn(ra), fn(rb)
        out.append(f"  {label:<24}{_f(va, fmt):>12}{_f(vb, fmt):>12}"
                   f"{(f'{vb / va:.3f}' if va and vb else '-'):>8}")
    if not match_sites:
        return "\n".join(out)

    # Matching level: site+queue only when (nearly) every job on both sides has a
    # queue; legacy rows have short site names only.
    def has_q(rows):
        return sum(1 for r in rows if r["queue"]) >= 0.95 * len(rows)

    levels = (["site+queue", "site"] if has_q(ra) and has_q(rb) else ["site"])
    chosen = None
    for level in levels:
        key = ((lambda r: f"{r['site']}::{r['queue']}") if level == "site+queue"
               else (lambda r: r["site"]))
        ga, gb = collections.defaultdict(list), collections.defaultdict(list)
        for r in ra:
            if r["site"]:
                ga[key(r)].append(r)
        for r in rb:
            if r["site"]:
                gb[key(r)].append(r)
        groups = [g for g in set(ga) & set(gb)
                  if len(ga[g]) >= min_jobs and len(gb[g]) >= min_jobs]
        if groups:
            chosen = (level, ga, gb, groups)
            break
    out.append("")
    if not chosen:
        out.append(f"Site-matched: no site with >= {min_jobs} jobs on both sides.")
        return "\n".join(out)
    level, ga, gb, groups = chosen
    note = ("" if level == levels[0] else
            f" (site+queue had no group with >= {min_jobs} jobs on both sides)")
    if level == "site" and len(levels) == 1:
        note = " (site+queue not available on both sides: legacy rows carry no queue)"
    groups.sort(key=lambda g: -min(len(ga[g]), len(gb[g])))
    w = {g: min(len(ga[g]), len(gb[g])) for g in groups}
    ma, mb = sum(len(ga[g]) for g in groups), sum(len(gb[g]) for g in groups)
    out.append(f"Site-matched at level **{level}**{note}: {len(groups)} groups with >= "
               f"{min_jobs} jobs each side; jobs on them A {ma}/{len(ra)} "
               f"({100 * ma / len(ra):.0f}%), B {mb}/{len(rb)} ({100 * mb / len(rb):.0f}%).")
    out.append("Per group the value is computed on each side, the ratio is the "
               "min(jobs)-weighted geometric mean of the per-group B/A ratios.")
    out.append(f"  {'metric':<24}{'A':>12}{'B':>12}{'B/A':>8}{'groups':>8}")
    per_group = {}
    for label, fn, fmt in _METRICS:
        pts = []
        for g in groups:
            va, vb = fn(ga[g]), fn(gb[g])
            per_group.setdefault(g, []).append((va, vb))
            if va and vb and va > 0 and vb > 0:
                pts.append((w[g], va, vb))
        wa = _wgeo([(x, a) for x, a, _ in pts])
        wb = _wgeo([(x, b) for x, _, b in pts])
        rr = _wgeo([(x, b / a) for x, a, b in pts])
        out.append(f"  {label:<24}{_f(wa, fmt):>12}{_f(wb, fmt):>12}"
                   f"{_f(rr, '{:.3f}'):>8}{len(pts):>8}")
    out.append("")
    shown = groups[:top_groups]
    out.append(f"Groups ({len(shown)} of {len(groups)}, by weight): B/A per metric")
    out.append(f"  {'group':<34}{'nA':>6}{'nB':>6}{'RSS A':>8}{'RSS B':>8}"
               f"{'RSS':>7}{'run':>7}{'eff':>7}")
    for g in shown:
        vals = per_group[g]
        rat = [(f"{b / a:.2f}" if a and b else "-") for a, b in vals]
        out.append(f"  {str(g)[:34]:<34}{len(ga[g]):>6}{len(gb[g]):>6}"
                   f"{_f(vals[0][0]):>8}{_f(vals[0][1]):>8}{rat[0]:>7}{rat[1]:>7}{rat[2]:>7}")
    return "\n".join(out)


_NUM = re.compile(r"\d+(?:\.\d+)?")


def _reason_key(s: str | None) -> str:
    """Kill reason with numbers folded, so one cause with many values is one line."""
    if not s:
        return "(none)"
    return _NUM.sub("N", " ".join(s.split()))[:140]


def _is_failed(state: str | None) -> bool:
    s = (state or "").upper()
    return s.startswith("ERROR") or s in ("EXPIRED", "ZOMBIE", "FAILED", "KILLED")


def job_failures(train_id: int, top: int = 10) -> str:
    con = _connect()
    try:
        rows = _subjobs(con, [int(train_id)])[int(train_id)]
        cov = _masterjob_cover(con, train_id)
        head = _header(con, train_id)
        failed_pids = [r["subjob_pid"] for r in rows if _is_failed(r["state"])]
        traces = []
        for k in range(0, len(failed_pids), 900):
            chunk = failed_pids[k:k + 900]
            traces += con.execute(
                f"SELECT subjob_pid, final_state, kill_class, kill_reason, n_assigned, source "
                f"FROM trace_latest WHERE subjob_pid IN ({','.join('?' * len(chunk))})",
                chunk).fetchall()
    finally:
        con.close()
    out = [f"## Job failures, {head}",
           f"subjob rows {len(rows)}; masterjobs {cov.get('parsed', 0)}/{cov.get('known', 0)} "
           "parsed" + (f", {cov['purged']} purged" if cov.get("purged") else "")]
    if not rows:
        return "\n".join(out + ["no subjob rows in the store"])
    nfail = len(failed_pids)
    out.append(f"failed {nfail}/{len(rows)} ({100 * nfail / len(rows):.1f}%)")
    out.append("")
    out.append("By state / exit")
    c = collections.Counter((r["state"], r["exit_code"], r["exit_reason"]) for r in rows)
    for (st, code, why), n in c.most_common():
        ex = ("" if code is None else f"  exit {code}") + (f" ({why})" if why else "")
        out.append(f"  {n:>7}  {st}{ex}")
    out.append("")
    if traces:
        out.append(f"Traces: {len(traces)} of {nfail} failed jobs have one (a sample: the "
                   "collector stores at most 10 per masterjob)")
        kc = collections.Counter(t["kill_class"] or "(unclassified)" for t in traces)
        out.append("  by class: " + ", ".join(f"{k} {n}" for k, n in kc.most_common()))
        rc = collections.Counter(_reason_key(t["kill_reason"]) for t in traces)
        out.append(f"  top reasons (numbers folded to N):")
        for why, n in rc.most_common(top):
            out.append(f"    {n:>5}  {why}")
    else:
        out.append("Traces: none stored for this train's failed jobs")
    out.append("")
    has_q = any(r["queue"] for r in rows)
    level = "site+queue" if has_q else "site"
    g = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for r in rows:
        k = (f"{r['site']}::{r['queue']}" if has_q and r["queue"] else (r["site"] or "?"))
        g[k][0] += 1
        if _is_failed(r["state"]):
            g[k][1] += 1
            g[k][2][r["state"]] += 1
    bad = sorted(((k, v) for k, v in g.items() if v[1]), key=lambda kv: -kv[1][1])
    out.append(f"By {level} (failed / total, worst {min(top, len(bad))} of {len(bad)} "
               f"with failures; {len(g)} {level} groups in all)")
    for k, (tot, nf, sc) in bad[:top]:
        out.append(f"  {k[:40]:<40}{nf:>6}/{tot:<6}{100 * nf / tot:>6.1f}%  "
                   + ", ".join(f"{s} {n}" for s, n in sc.most_common(3)))
    return "\n".join(out)


def _mtime(path: str) -> str:
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime(
            "%Y-%m-%d %H:%M:%S")
    except OSError:
        return "-"


def _parse_lock(path: str) -> str:
    """Read gridparse's parse.lock line and say whether its holder is alive.

    Reading the file (instead of probing the flock) cannot delay a starting parse.
    """
    try:
        line = open(path).read().strip()
    except OSError:
        return "no parse.lock"
    m = re.match(r"pid (\d+) since (\S+ \S+)", line)
    if not m:
        return f"parse.lock: {line or '(empty)'}"
    pid, since = int(m.group(1)), m.group(2)
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    except PermissionError:
        alive = True
    return (f"parse RUNNING (pid {pid}, started {since} local)" if alive
            else f"last parse started {since} local (pid {pid}, finished)")


def store_status() -> str:
    path = db_path()
    d = os.path.dirname(path)
    con = _connect(path)
    try:
        out = [f"## gridstore: {path}",
               f"grid.sqlite {os.path.getsize(path) / 2**20:,.0f} MiB, last written "
               f"{_mtime(path)} local; {_parse_lock(os.path.join(d, 'parse.lock'))}"]
        f = con.execute("SELECT count(*) n, max(fetch_id) mx, max(fetched_at) newest, "
                        "count(DISTINCT train_id) trains FROM fetch").fetchone()
        out.append(f"parsed fetches {f['n']:,} (newest fetch {f['newest']} UTC, "
                   f"{f['trains']} trains)")
        out.append("")
        out.append(f"{'table':<16}{'store':>12}{'legacy':>12}")
        for t in ("train", "masterjob", "subjob", "trace", "site_summary"):
            c = dict(con.execute(f"SELECT coalesce(source, '?'), count(*) FROM {t} "
                                 "GROUP BY 1").fetchall())
            out.append(f"{t:<16}{c.get('store', 0):>12,}{c.get('legacy', 0):>12,}")
        r = con.execute("SELECT count(*) n, count(pss_gb) p, count(queue) q, "
                        "count(DISTINCT train_id) t FROM subjob WHERE source = 'store'").fetchone()
        out.append(f"store subjob rows: {r['n']:,} over {r['t']} trains; with PSS {r['p']:,}, "
                   f"with queue {r['q']:,}")
        newest = con.execute("SELECT train_id FROM subjob WHERE source='store' AND train_id "
                             "IS NOT NULL GROUP BY 1 ORDER BY 1 DESC LIMIT 1").fetchone()
        if newest:
            out.append(f"newest train with store subjobs: {newest[0]}")
        mx = f["mx"]
    finally:
        con.close()

    idx = os.path.join(d, "index.sqlite")
    if os.path.isfile(idx):
        out.append("")
        try:
            ic = _connect(idx)
            try:
                st = ic.execute("SELECT state, count(*) FROM trains GROUP BY 1 "
                                "ORDER BY 2 DESC").fetchall()
                out.append("collector trains by state: " +
                           ", ".join(f"{s} {n}" for s, n in st))
                fx = ic.execute("SELECT count(*), max(fetched_at), sum(size_zst), sum(size_raw), "
                                "sum(id > ?) FROM fetches", (mx or 0,)).fetchone()
                out.append(f"collector fetches {fx[0]:,} (newest {fx[1]} UTC), stored "
                           f"{(fx[2] or 0) / 2**20:,.0f} MiB zstd of {(fx[3] or 0) / 2**20:,.0f}"
                           f" MiB raw; not yet parsed: {fx[4] or 0:,}")
                kinds = ic.execute("SELECT coalesce(kind, '(null)'), count(*) FROM fetches "
                                   "GROUP BY 1 ORDER BY 2 DESC").fetchall()
                out.append("  by kind: " + ", ".join(f"{k} {n}" for k, n in kinds))
                for run in ic.execute("SELECT started_at, ended_at, requests, stored, exit_code, "
                                      "message FROM runs ORDER BY id DESC LIMIT 3"):
                    out.append(f"  run {run[0]} -> {run[1]}: {run[2]} requests, {run[3]} stored, "
                               f"exit {run[4]} ({run[5]})")
            finally:
                ic.close()
        except sqlite3.Error as e:
            out.append(f"collector index unreadable: {e}")
    return "\n".join(out)


# ---------------------------------------------------------- registration --

def register(mcp) -> bool:
    """Register the gridstore tools on a FastMCP server; False if there is no DB."""
    if not available():
        return False

    @mcp.tool()
    async def grid_train_memory(train_ids: list[int], state: str = "DONE") -> str:
        """Per-job memory of grid trains from the local gridstore (AliEn per-subjob data,
        kept after AliEn purges it).

        Per train: jobs counted (in `state`; comma list, or "ALL"), store vs legacy rows,
        max-RSS coverage and percentiles (p25/median/p75/p95/max), PSS over the jobs whose
        PSS was sampled mid-run (pss >= 0.5 x max RSS; the others are counted as excluded),
        and swap.

        Semantics: max RSS is the per-job PEAK but an upper bound (shared memory counted
        per process). PSS is the LAST monitoring sample, never a peak: AliEn drops it ~20 h
        after the job ends and finished jobs often show ~0.15 GB taken while saving output.
        Legacy rows (old caches) have short site names, no queue and no PSS.
        """
        return await asyncio.to_thread(train_memory, train_ids, state)

    @mcp.tool()
    async def grid_compare_trains(train_a: int, train_b: int, match_sites: bool = True,
                                  state: str = "DONE", min_jobs: int = MIN_JOBS) -> str:
        """Compare two grid trains job by job from the local gridstore: max RSS (median),
        run time (median), CPU efficiency (CPU/wall) and input per job, B/A.

        Overall, and (match_sites) restricted to the groups where both trains ran
        >= min_jobs jobs: site+queue when both trains have the queue for (almost) every
        job, else site; the output says which level was used. Per group each side's value
        is computed, and the ratio is the min(jobs)-weighted geometric mean of the
        per-group ratios (as in the AODNative site-matched study), so site luck does not
        drive it. max RSS is an upper bound (shared memory counted per process); PSS is
        not compared because it is the last sample, not a peak.
        """
        return await asyncio.to_thread(compare_trains, train_a, train_b, match_sites,
                                       state, min_jobs)

    @mcp.tool()
    async def grid_job_failures(train_id: int, top: int = 10) -> str:
        """Failed grid jobs of a train from the local gridstore: counts by state and exit
        code/reason, kill classes and the top kill reasons from the stored traces (a sample,
        at most 10 per masterjob), and the worst sites (site+queue when known).
        """
        return await asyncio.to_thread(job_failures, train_id, top)

    @mcp.tool()
    async def grid_store_status() -> str:
        """What the local gridstore holds: rows per table (store vs legacy), newest parsed
        fetch, whether a parse is running / when the last one started, collector trains by
        state, fetches not yet parsed, and the last collector runs.
        """
        return await asyncio.to_thread(store_status)

    return True
