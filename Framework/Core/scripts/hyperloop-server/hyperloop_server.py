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
"""AliHyperloop monitoring MCP server.

Exposes a small set of read-only tools to inspect ongoing Hyperloop train
runs, their resource consumption, and per-wagon breakdowns.  All data is
fetched on demand (no polling, no bulk scraping).

The server talks to the Hyperloop REST API through a local authenticating
proxy (ccdb_proxy.py) that handles GRID certificate auth.

Usage
-----
    python3 hyperloop_server.py [--allow-write]

Credentials come from the security-proxy (see ~/src/ali-bot/security-proxy): the
random port and the per-service "alimonitor" gate token are read from its agent
socket (/usr/local/var/run/security-proxy/agent/agent.sock, falling back to the
legacy ~/.security-proxy/agent.sock; override with SECURITY_PROXY_AGENT_SOCK).
"""

from __future__ import annotations

import asyncio
import collections
import datetime
import json
import math
import os
import re
import sys

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hyperloop")

# security-proxy (see ~/src/ali-bot/security-proxy): random localhost port + a
# per-service, daily-rotating gate token, both read from a per-user UNIX socket.
# Everything is routed through the single "/alimonitor/" route (upstream =
# alimonitor.cern.ch root), so one "alimonitor" token covers both the
# alihyperloop-data API and the train-workdir artefacts.
# The security-proxy client is shared with the sibling MCP servers; it lives one
# directory up so all of them import the same copy (it used to be duplicated, and
# the copies drifted). See security_proxy_client.__doc__.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import security_proxy_client as _spc  # noqa: E402

_AGENT_SOCK = _spc.AGENT_SOCK
_PROXY_SERVICE = _spc.DEFAULT_SERVICE


def _proxy_creds() -> tuple[int, str]:
    """(port, gate_token) for the alimonitor service from the security-proxy agent
    socket; cached ~5 min (the proxy accepts current+previous token, so a stale
    cached token survives the daily rotation)."""
    return _spc.proxy_creds(_PROXY_SERVICE)


def _alimon() -> str:
    """Base URL of the /alimonitor/ proxy route (= alimonitor.cern.ch root)."""
    return _spc.proxy_base_url(_PROXY_SERVICE)


def _api() -> str:
    """Base URL of the alihyperloop-data API (via the /alimonitor/ route)."""
    return f"{_alimon()}/alihyperloop-data"

# --- Write guardrails ---------------------------------------------------------
# Wagon-creating tools are HARD-LOCKED to this one analysis. The destination is a
# baked-in constant, never a caller argument, so the tools physically cannot touch
# any other analysis.
ALLOWED_ANALYSIS = 50446  # "O2 Development"
# Every created wagon is prefixed with this, so test wagons are easy to spot/clean.
WAGON_PREFIX = "Test"
# Writes are inert unless the server is explicitly started with this enabled.
ALLOW_WRITE = os.environ.get("HYPERLOOP_ALLOW_WRITE", "").strip().lower() in ("1", "true", "yes", "on")


def _headers() -> dict[str, str]:
    return _spc.bearer_headers(_PROXY_SERVICE)


async def _get(path: str, params: dict | None = None) -> any:
    hdrs = _headers()
    hdrs["Accept-Encoding"] = "identity"
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"{_api()}/{path}", params=params, headers=hdrs)
        r.raise_for_status()
        return r.json()


async def _get_text(path: str, params: dict | None = None) -> str:
    """GET a JSP endpoint and return the raw response text. Used for mutating
    endpoints (e.g. clone-wagon) that don't always return JSON."""
    hdrs = _headers()
    hdrs["Accept-Encoding"] = "identity"
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"{_api()}/{path}", params=params, headers=hdrs)
        r.raise_for_status()
        return r.text


async def _get_workdir_json(train_id: int, fname: str):
    """Fetch a file from a test's train-workdir (alimonitor route)."""
    b = f"{train_id // 10000:04d}"
    n = f"{train_id:08d}"
    url = f"{_alimon()}/train-workdir/tests/{b}/{n}/{fname}"
    async with httpx.AsyncClient(timeout=180) as client:
        r = await client.get(url, headers=_headers())
        r.raise_for_status()
        return r.json()


def _tag_date(tag: str | None) -> str | None:
    """Extract the YYYYMMDD date from a package tag like '…daily-20260604-0400-1'."""
    m = re.search(r"(?:daily|nightly|epn)-?(\d{8})", (tag or "").lower())
    return m.group(1) if m else None


def _series_max(v) -> float | None:
    """Max value of a {timestamp,value} time series (or a scalar). Use for
    cumulative metrics like processed_size (max = final total)."""
    if isinstance(v, list) and v:
        try:
            return max(float(x["value"]) for x in v)
        except Exception:
            return None
    try:
        return float(v)
    except Exception:
        return None


def _series_sum(v) -> float:
    """Sum of a {timestamp,value} time series. `cpuUsedAbsolute` is per-interval
    CPU microseconds (O2 Monitoring ProcessMonitor: Δ getrusage utime+stime per
    sample), so the sum is the *total* CPU time of the run (µs; /1e6 = CPU-s)."""
    if isinstance(v, list):
        try:
            return sum(float(x["value"]) for x in v)
        except Exception:
            return 0.0
    return 0.0


def _fmt_bytes(n: float | None) -> str:
    if n is None:
        return "n/a"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def _parse_job_status(raw: str | None) -> dict:
    if not raw:
        return {}
    js = json.loads(raw) if isinstance(raw, str) else raw
    done = sum(v for k, v in js.items() if k.startswith("DONE"))
    total = js.get("TOTAL", 0)
    errors = sum(v for k, v in js.items()
                 if k.startswith("ERROR") or k.startswith("EXPIRED")
                 or k.startswith("FAILED") or k.startswith("KILLED"))
    active = sum(v for k, v in js.items()
                 if k.startswith("R") or k.startswith("A") or k.startswith("S"))
    wait = total - done - errors - active
    return {"total": total, "done": done, "errors": errors,
            "active": active, "wait": max(0, wait)}


def _format_train_table(trains: list[dict]) -> str:
    lines = []
    lines.append(f"{'ID':>8}  {'State':<11} {'Done/Total':>12} {'Err%':>5}  "
                 f"{'Dataset':<40} {'Package'}")
    lines.append("-" * 120)

    for t in trains:
        js = _parse_job_status(t.get("job_status"))
        total = js.get("total", 0)
        done = js.get("done", 0)
        errors = js.get("errors", 0)
        err_pct = f"{100 * errors / total:.1f}" if total > 0 else "n/a"
        pkg = (t.get("package_tag") or "").replace("O2Physics::", "")
        ds = t.get("dataset_name", "")
        if len(ds) > 40:
            ds = ds[:37] + "..."
        lines.append(
            f"{t['id']:>8}  {t.get('state', '?'):<11} "
            f"{done:>6}/{total:<6} {err_pct:>5}  "
            f"{ds:<40} {pkg}"
        )
    return "\n".join(lines)


@mcp.tool()
async def list_ongoing_trains() -> str:
    """List all currently running / ready Hyperloop train runs.

    Returns a compact table with train ID, dataset, state, job progress,
    error rate, and package tag.  One API call.
    """
    trains = await _get("trains/all-trains.jsp", {"state": "ready"})
    if not trains:
        return "No ongoing trains."

    trains.sort(key=lambda x: _parse_job_status(
        x.get("job_status")).get("total", 0), reverse=True)

    result = _format_train_table(trains)
    result += f"\n\nTotal: {len(trains)} trains"
    return result


@mcp.tool()
async def search_trains(dataset: str, last_n: int = 10) -> str:
    """Search for recent trains (including finished) on a given dataset.

    Uses the dataset name for server-side coarse filtering, then exact-matches
    client-side.  Returns the most recent `last_n` trains (by ID descending).

    Args:
        dataset: Exact dataset name (e.g. "LHC25ae_pass2_small").
        last_n:  Number of most recent trains to return (default 10).
    """
    raw = await _get("trains/all-trains.jsp", {"dataset_name": dataset})
    if not raw:
        return f"No trains found for dataset '{dataset}'."

    # Server returns fuzzy matches; exact-filter client-side
    exact = [t for t in raw if t.get("dataset_name") == dataset]
    if not exact:
        return f"No trains found with exact dataset name '{dataset}'."

    # Most recent first
    exact.sort(key=lambda t: t.get("id", 0), reverse=True)
    exact = exact[:last_n]

    result = _format_train_table(exact)
    result += f"\n\nShowing {len(exact)} most recent (of {len([t for t in raw if t.get('dataset_name') == dataset])} total)"
    return result


@mcp.tool()
async def train_detail(train_id: int) -> str:
    """Get resource metrics for a specific train run (ongoing or finished).

    Shows CPU time, wall time, memory (PSS), throughput, input/output
    sizes, target, and merge status.  One API call.
    """
    t = await _get("trains/train.jsp", {"train_id": train_id})

    lines = [f"Train {t['id']}: {t.get('dataset_name', '?')}"]
    lines.append(f"  State:       {t.get('state')}")
    lines.append(f"  Package:     {t.get('package_tag')}")
    lines.append(f"  Target:      {t.get('target')}")
    lines.append(f"  CPU cores:   {t.get('cpu_cores')}")
    lines.append(f"  CPU time:    {_fmt_time(t.get('cpu_time'))}")
    lines.append(f"  Wall time:   {_fmt_time(t.get('wall_time'))}")
    lines.append(f"  PSS memory:  {_fmt_bytes(t.get('mem_pss'))} avg, "
                 f"{_fmt_bytes(t.get('mem_pss_max'))} max")
    lines.append(f"  Private mem: {_fmt_bytes(t.get('mem_private'))} avg, "
                 f"{_fmt_bytes(t.get('mem_private_max'))} max")
    lines.append(f"  Input size:  {_fmt_bytes(t.get('input_size'))}")
    lines.append(f"  Output size: {_fmt_bytes(t.get('output_size'))}")

    throughput = t.get("estimated_throughput")
    if throughput:
        lines.append(f"  Throughput:  {_fmt_bytes(throughput)}/s")

    events = t.get("events")
    if events and events > 0:
        lines.append(f"  Events:      {events}")

    lines.append(f"  Created:     {t.get('created')}")
    lines.append(f"  Username:    {t.get('username')}")

    return "\n".join(lines)


@mcp.tool()
async def train_outputs(train_id: int, include_jobs: bool = False) -> dict:
    """Return Grid output directories and merge coverage for one train.

    One read-only metadata request. Directory locations are reported by Hyperloop;
    this does not assert which files still exist there or download Grid payloads.
    Include per-run job directories only when requested. Different merge entries
    can refer to the same directory; consumers must deduplicate before downloading.
    """
    if train_id <= 0:
        raise ValueError("train_id must be positive")
    train = await _get("trains/train.jsp", {"train_id": train_id})
    if isinstance(train, list):
        if len(train) != 1:
            raise RuntimeError("Expected a single train record")
        train = train[0]

    def runs(value):
        if not value:
            return set()
        if isinstance(value, str):
            return {int(run.strip()) for run in value.split(",") if run.strip()}
        return {int(run) for run in value}

    merges = []
    for merge in train.get("mergeResults") or []:
        intended = runs(merge.get("total_merge"))
        merged = runs(merge.get("merged_runlist"))
        merges.append({
            "id": merge.get("id"),
            "name": merge.get("full_name"),
            "state": merge.get("merge_state"),
            "directory": merge.get("outputdir"),
            "merged_run_count": len(merged),
            "intended_run_count": len(intended),
            "missing_runs": sorted(intended - merged),
            "input_data_processed": merge.get("input_data_processed"),
            "merge_completion": merge.get("merge_completion"),
        })
    result = {
        "train_id": train.get("id"),
        "dataset": train.get("dataset_name"),
        "state": train.get("state"),
        "package_tag": train.get("package_tag"),
        "derived_data_type": train.get("derived_data_type"),
        "merges": merges,
    }
    if include_jobs:
        result["jobs"] = [
            {key: job.get(key) for key in ("id", "run", "merge_state", "outputdir")}
            for job in train.get("jobResults") or []
        ]
    return result


@mcp.tool()
async def wagon_stats(train_id: int) -> str:
    """Get per-wagon CPU and memory breakdown for a train (ongoing or finished).

    Fetches wagon IDs from the train, then retrieves grid statistics
    for each wagon.  Typically 10-20 wagons, one API call each.
    """
    # First get train detail for dataset_id and wagons_timestamp
    t = await _get("trains/train.jsp", {"train_id": train_id})
    dataset_id = t.get("dataset_id")
    wagons_ts = t.get("wagons_timestamp") or t.get("dataset_timestamp")

    if not dataset_id or not wagons_ts:
        return f"Cannot determine dataset/timestamp for train {train_id}"

    # Get wagon IDs
    wagons_data = await _get("trains/wagons_derived_data.jsp",
                             {"train_id": train_id,
                              "wagons_timestamp": wagons_ts})
    wagon_ids = list(wagons_data.keys()) if isinstance(wagons_data, dict) else []
    if not wagon_ids:
        return f"No wagons found for train {train_id}"

    # Fetch stats for each wagon concurrently
    async def fetch_one(wid: str) -> dict | None:
        try:
            stats = await _get("analysis/wagon/wagon-dataset-grid-statistics.jsp",
                               {"wagon_id": wid, "dataset_id": dataset_id})
            if isinstance(stats, dict) and str(train_id) in stats:
                return stats[str(train_id)]
        except Exception:
            pass
        return None

    results = await asyncio.gather(*(fetch_one(wid) for wid in wagon_ids))

    rows = []
    for wid, stat in zip(wagon_ids, results):
        if stat is None:
            continue
        rows.append(stat)

    if not rows:
        return f"No wagon statistics available for train {train_id}"

    # Sort by CPU time descending
    rows.sort(key=lambda r: r.get("cpu_time") or 0, reverse=True)

    lines = [f"Wagon stats for train {train_id} "
             f"({t.get('dataset_name', '?')}), {len(rows)} wagons:\n"]
    lines.append(f"{'Wagon':<35} {'CPU time':>10} {'PSS avg':>10} "
                 f"{'PSS max':>10} {'Throughput':>12} {'Done%':>6}")
    lines.append("-" * 90)

    total_cpu = 0
    for r in rows:
        name = r.get("wagon_name", f"id={r.get('wagon_id', '?')}")
        if len(name) > 35:
            name = name[:32] + "..."
        cpu = r.get("cpu_time") or 0
        total_cpu += cpu
        pss_avg = _fmt_bytes(r.get("mem_pss"))
        pss_max = _fmt_bytes(r.get("mem_pss_max"))
        tp = _fmt_bytes(r.get("throughput")) + "/s" if r.get("throughput") else "n/a"
        pct = r.get("percent_done")
        pct_str = f"{pct}%" if pct is not None else "n/a"
        lines.append(f"{name:<35} {_fmt_time(cpu / 1000):>10} {pss_avg:>10} "
                     f"{pss_max:>10} {tp:>12} {pct_str:>6}")

    lines.append("-" * 90)
    lines.append(f"Total CPU: {_fmt_time(total_cpu / 1000)}")
    return "\n".join(lines)


@mcp.tool()
async def train_wagons(train_id: int) -> str:
    """List a train's wagons with their wagon id, workflow, and owning analysis.

    Resolves the train's wagon ids (which wagon_stats fetches internally but does
    not expose) and looks up each wagon's identity. Use this to locate a wagon id
    for cloning/inspection when you only know the train — e.g. to find the
    cf-femto-pair-track-track wagon to clone into O2 Development.
    """
    t = await _get("trains/train.jsp", {"train_id": train_id})
    wagons_ts = t.get("wagons_timestamp") or t.get("dataset_timestamp")
    if not wagons_ts:
        return f"Cannot determine wagons timestamp for train {train_id}"

    wagons_data = await _get("trains/wagons_derived_data.jsp",
                             {"train_id": train_id,
                              "wagons_timestamp": wagons_ts})
    wagon_ids = list(wagons_data.keys()) if isinstance(wagons_data, dict) else []
    if not wagon_ids:
        return f"No wagons found for train {train_id}"

    async def fetch_one(wid: str) -> dict | None:
        try:
            w = await _get("analysis/wagon/wagon.jsp",
                           {"wagon_id": int(wid), "referenceTime": 0})
            if isinstance(w, dict) and w.get("id") is not None:
                return w
        except Exception:
            pass
        return None

    wagons = [w for w in await asyncio.gather(*(fetch_one(w) for w in wagon_ids))
              if w]
    if not wagons:
        return f"No resolvable wagons for train {train_id}"

    lines = [f"Wagons of train {train_id} ({t.get('dataset_name', '?')}), "
             f"{len(wagons)} wagons:\n"]
    lines.append(f"{'WagonID':>8}  {'Workflow':<40} {'Analysis':<24} Name")
    lines.append("-" * 100)
    for w in sorted(wagons, key=lambda x: str(x.get('work_flow_name') or '')):
        ana = f"{w.get('analysis_id')} {w.get('analysis_name') or ''}".strip()
        if len(ana) > 24:
            ana = ana[:23] + "…"
        lines.append(f"{w.get('id'):>8}  "
                     f"{str(w.get('work_flow_name') or '?'):<40} "
                     f"{ana:<24} {w.get('name') or '?'}")
    return "\n".join(lines)


async def _train_composition(train_id: int) -> tuple[str | None, list[dict]]:
    """(dataset_name, [wagon dicts]) for a train. Shared composition fetch."""
    t = await _get("trains/train.jsp", {"train_id": train_id})
    ds = t.get("dataset_name")
    wagons_ts = t.get("wagons_timestamp") or t.get("dataset_timestamp")
    if not wagons_ts:
        return ds, []
    wd = await _get("trains/wagons_derived_data.jsp",
                    {"train_id": train_id, "wagons_timestamp": wagons_ts})
    wagon_ids = list(wd.keys()) if isinstance(wd, dict) else []

    async def fetch_one(wid: str) -> dict | None:
        try:
            w = await _get("analysis/wagon/wagon.jsp",
                           {"wagon_id": int(wid), "referenceTime": 0})
            if isinstance(w, dict) and w.get("id") is not None:
                return w
        except Exception:
            pass
        return None

    wagons = [w for w in await asyncio.gather(*(fetch_one(w) for w in wagon_ids)) if w]
    return ds, wagons


def _summarize_sig(sig) -> str:
    """Human-readable 'Nx workflow [analysis_id]' summary of a composition signature."""
    if not sig or not sig[1]:
        return "(no wagons / unresolved)"
    c = collections.Counter(f"{wf} [{aid}]" for wf, aid in sig[1])
    return ", ".join(f"{n}x {k}" for k, n in sorted(c.items()))


def _composition_sig(dataset, wagons) -> tuple:
    """Composition signature: dataset + multiset of (workflow, analysis_id)."""
    return (dataset, tuple(sorted((w.get("work_flow_name") or "?",
                                   w.get("analysis_id")) for w in wagons)))


def _composition_diff(sig_a, sig_b) -> list[str]:
    """Spell out what differs between two composition signatures.

    A bare "composition mismatch" says the comparison is confounded but not by
    what, which is the one thing needed to judge whether it matters — a swapped
    workflow under test is the point of the comparison, an unrelated extra wagon
    is a confounder. So report the dataset change and the per-workflow counts.
    """
    if sig_a is None or sig_b is None:
        return ["composition could not be resolved for one of the trains"]
    lines = []
    if sig_a[0] != sig_b[0]:
        lines.append(f"dataset: {sig_a[0]} -> {sig_b[0]}")
    ca = collections.Counter(f"{wf} [{aid}]" for wf, aid in sig_a[1])
    cb = collections.Counter(f"{wf} [{aid}]" for wf, aid in sig_b[1])
    for k in sorted(set(ca) | set(cb)):
        if ca[k] != cb[k]:
            lines.append(f"{k}: {ca[k]} -> {cb[k]}")
    return lines or ["identical"]


async def _match_compositions(train_ids: list[int]):
    """Group trains by (dataset, multiset of (workflow, analysis_id)).

    Returns (groups, ref_sig, matched_ids, failed_ids) where groups maps each
    signature to its train ids, ref_sig is the largest group's signature (None
    if nothing resolved), and matched_ids are the trains sharing it. Shared by
    validate_train_composition and grid_job_bands so both apply the same guard.
    """
    async def one(tid: int):
        try:
            ds, wagons = await _train_composition(tid)
            return tid, _composition_sig(ds, wagons)
        except Exception:
            return tid, None

    res = await asyncio.gather(*(one(t) for t in train_ids))
    groups: dict = collections.defaultdict(list)
    failed = []
    for tid, sig in res:
        (failed.append(tid) if sig is None else groups[sig].append(tid))
    if not groups:
        return groups, None, [], failed
    ref = max(groups, key=lambda s: len(groups[s]))
    return groups, ref, sorted(groups[ref]), failed


@mcp.tool()
async def validate_train_composition(train_ids: list[int]) -> str:
    """Check whether a set of trains share the same dataset + wagon composition.

    For each train builds a signature = its dataset plus the multiset of
    (workflow, analysis_id) over its wagons, then groups the trains. Run this
    before comparing trains over time (throughput / CPU trends, distribution
    heatmaps) so confounders — a different analysis, an extra or missing wagon,
    a different dataset — are dropped rather than silently skewing the result.

    Returns the reference composition (the largest matching group), the matched
    train list (feed it straight into the comparison), and each outlier with how
    it differs.
    """
    groups, ref, matched, failed = await _match_compositions(train_ids)
    if ref is None:
        return "Could not resolve composition for: " + ", ".join(map(str, failed))
    ref_ds = ref[0]

    out = [f"Composition check for {len(train_ids)} trains:\n",
           f"Reference ({len(matched)}/{len(train_ids)} match): dataset={ref_ds}",
           f"  {_summarize_sig(ref)}",
           f"  matched: {', '.join(map(str, matched))}\n"]

    outliers = sorted([(s, ts) for s, ts in groups.items() if s != ref],
                      key=lambda x: sorted(x[1])[0])
    if outliers or failed:
        out.append("Outliers (exclude from the comparison):")
        for s, ts in outliers:
            tag = f"dataset={s[0]}; " if s[0] != ref_ds else ""
            out.append(f"  {', '.join(map(str, sorted(ts)))}: {tag}{_summarize_sig(s)}")
        for tid in failed:
            out.append(f"  {tid}: composition could not be resolved")
        out.append("")
    else:
        out.append("All trains share the same composition. ✓\n")

    out.append(f"matched_train_ids = {matched}")
    return "\n".join(out)


async def _job_tpc(train_id: int) -> tuple[str, list[float]]:
    """(creation date, per-job ``throughput_per_core``) for a train.

    The individual jobs behind the grid-statistics histogram; the train average
    collapses their spread to one number. Shared by grid_job_bands and
    compare_trains so both read the distribution the same way.
    """
    t = await _get("trains/train.jsp", {"train_id": train_id})
    t = t[0] if isinstance(t, list) else t
    tpc = [j["throughput_per_core"] for j in (t.get("jobResults") or [])
           if (j.get("throughput_per_core") or 0) > 0]
    created = t.get("created")
    date = (datetime.datetime.fromtimestamp(
        created / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
        if created else "?")
    return date, tpc


def _percentiles(vals: list[float], ps=(0, 5, 10, 25, 50, 75, 90, 95, 100)) -> dict:
    """Nearest-rank percentiles of a value list (no numpy in the server env)."""
    s = sorted(vals)
    n = len(s)
    out = {}
    for p in ps:
        if n == 1:
            out[p] = s[0]
            continue
        k = (n - 1) * (p / 100.0)
        lo, hi = int(k), min(int(k) + 1, n - 1)
        out[p] = s[lo] + (s[hi] - s[lo]) * (k - lo)
    return out


def _mean_sd(vals: list[float]) -> tuple[float, float, float]:
    """(mean, sample sd, standard error of the mean); sd/se are 0.0 for n < 2."""
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(vals) / n
    if n < 2:
        return mean, 0.0, 0.0
    sd = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5
    return mean, sd, sd / (n ** 0.5)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (tiny if abs(d) < tiny else d)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            c = 1.0 + aa / c
            d = tiny if abs(d) < tiny else d
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            h *= d * c
        if abs(d * c - 1.0) < 3e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) — backs the t-distribution tail."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def _welch(a: list[float], b: list[float]) -> dict:
    """Welch's unequal-variance t-test on two samples; ``diff`` is mean(b)-mean(a).

    There is no scipy in the server env, so the two-sided p comes from the
    incomplete beta above. ``floor95`` is 1.96 * se: with the observed spread and
    sample sizes, a difference smaller than that cannot be told from noise
    whichever way the means fall. Grid tests run a handful of jobs, so quote it
    before reading a few-percent gap in the medians as an effect.
    """
    ma, sda, sea = _mean_sd(a)
    mb, sdb, seb = _mean_sd(b)
    se = (sea ** 2 + seb ** 2) ** 0.5
    out = {"mean_a": ma, "mean_b": mb, "sd_a": sda, "sd_b": sdb,
           "n_a": len(a), "n_b": len(b), "diff": mb - ma, "se": se,
           "t": None, "df": None, "p": None, "floor95": 1.96 * se}
    if se <= 0 or len(a) < 2 or len(b) < 2:
        return out
    va, vb = sda ** 2 / len(a), sdb ** 2 / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = (mb - ma) / se
    out["t"], out["df"] = t, df
    out["p"] = _betai(df / 2.0, 0.5, df / (df + t * t))
    return out


def _delta_row(label: str, va: float, vb: float, fmt: str = "num") -> str:
    """One 'metric | A | B | delta | B/A' row for the comparison tables."""
    show = _fmt_bytes if fmt == "bytes" else (lambda v: f"{v:,.0f}")
    d = vb - va
    dtxt = show(d) if fmt == "bytes" else f"{d:+,.0f}"
    if fmt == "bytes" and d > 0:
        dtxt = "+" + dtxt
    return (f"{label:<26}{show(va):>16}{show(vb):>16}{dtxt:>14}"
            f"{(f'{vb / va:.3f}' if va else 'n/a'):>9}")


@mcp.tool()
async def grid_job_bands(train_ids: list[int], check_composition: bool = True) -> str:
    """Per-JOB grid throughput distribution (percentile bands) across trains over time.

    For each train, fetches its per-run grid results (train.jsp jobResults) and
    builds percentile bands over the *individual jobs'* throughput_per_core — the
    distribution behind the grid-statistics "jobs per CPU time" histogram — NOT
    the single train-average throughput, which collapses that spread to one
    number. Use this to watch a job-performance distribution shift over time
    (e.g. an optimization landing) rather than chasing a noisy mean.

    By default runs validate_train_composition first and keeps only the trains
    that share the reference composition (set check_composition=False to skip the
    guard and band every train as given). Returns a per-train percentile table
    (p0/p10/p50/p90/p100 KB/s/core, job count) ordered by date, plus a fenced
    ```jsonl block (one {date,train,n,tpc:[...]} per train) ready to feed a
    band/fan-chart plotting script.
    """
    if check_composition and len(train_ids) > 1:
        groups, ref, matched, failed = await _match_compositions(train_ids)
        if ref is None:
            return "Could not resolve composition for any train: " + \
                   ", ".join(map(str, train_ids))
        dropped = [t for t in train_ids if t not in matched]
        sig_by_tid = {t: sg for sg, ts in groups.items() for t in ts}
        keep = matched
    else:
        keep, dropped = list(train_ids), []
        ref, sig_by_tid = None, {}

    async def fetch(tid: int):
        try:
            date, tpc = await _job_tpc(tid)
            return tid, date, tpc
        except Exception as e:
            return tid, None, str(e)

    rows = await asyncio.gather(*(fetch(t) for t in keep))
    good = [(tid, d, tpc) for tid, d, tpc in rows if d is not None and tpc]
    good.sort(key=lambda r: (r[1], r[0]))
    if not good:
        return "No usable per-job throughput for: " + ", ".join(map(str, keep))

    out = ["Per-job grid throughput bands (KB/s/core), over individual jobs "
           "(not train average):\n"]
    if dropped:
        # Naming the trains is not enough: without the actual diff there is no way
        # to tell a confounder from the very change under test.
        out.append(f"Dropped ({len(dropped)} of {len(train_ids)}) — "
                   f"composition differs from the reference, as follows:")
        for tid in dropped:
            out.append(f"  {tid}: " +
                       "; ".join(_composition_diff(ref, sig_by_tid.get(tid))))
        out.append("  (pass check_composition=False to band them anyway, or use "
                   "compare_trains for a two-train head-to-head)\n")
    out.append(f"{'date':<11}{'train':>8}{'jobs':>6}"
               f"{'p0':>8}{'p10':>8}{'p50':>8}{'p90':>8}{'p100':>8}")
    out.append("-" * 65)
    jsonl = []
    for tid, date, tpc in good:
        pc = _percentiles(tpc)
        k = {p: pc[p] / 1e3 for p in pc}    # KB/s/core
        out.append(f"{date:<11}{tid:>8}{len(tpc):>6}"
                   f"{k[0]:>8.0f}{k[10]:>8.0f}{k[50]:>8.0f}{k[90]:>8.0f}{k[100]:>8.0f}")
        jsonl.append(json.dumps({"date": date, "train": tid,
                                 "n": len(tpc), "tpc": tpc}))
    # With a handful of jobs the medians move several percent on noise alone, so
    # state what the sample can actually resolve rather than leaving the reader to
    # eyeball the p50 column.
    small = [(tid, tpc) for tid, _, tpc in good if len(tpc) < 30]
    if small:
        out.append("")
        out.append("Resolvability (few jobs — read before calling a shift real):")
        for tid, tpc in small:
            m, sd, se = _mean_sd([v / 1e3 for v in tpc])
            floor = 1.96 * se
            out.append(f"  {tid}: n={len(tpc)} mean={m:,.0f} sd={sd:,.0f} "
                       f"se={se:,.0f} -> differences below ±{floor:,.0f} KB/s/core "
                       f"(±{(100 * floor / m if m else 0):.1f}%) are not resolvable")
        if len(good) == 2:
            (ta, _, tpa), (tb, _, tpb) = good
            w = _welch([v / 1e3 for v in tpa], [v / 1e3 for v in tpb])
            out.append(f"  {ta} vs {tb}: diff={w['diff']:+,.0f} ± {w['se']:,.0f}"
                       + (f"  p={w['p']:.3f}" if w["p"] is not None else "")
                       + ("  -> NOT significant" if (w["p"] or 1) >= 0.05
                          else "  -> significant (p < 0.05)"))

    out.append("\nData (write to a .jsonl and feed the band plot):")
    out.append("```jsonl")
    out.extend(jsonl)
    out.append("```")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Analysis / wagon browsing
#
# These mirror the alihyperloop web UI's analysis pages.  Endpoint and param
# names were taken from the frontend bundle (/hyperloop/assets/index-*.js);
# unknown `lists` values silently return an empty array, and the wagon list
# uses the *plural* `analysis_ids`.
# ---------------------------------------------------------------------------


@mcp.tool()
async def list_analyses(username: str) -> str:
    """List a user's Hyperloop analyses (id, name, JIRA, analyzers).

    `username` is the CERN login of an analyzer (e.g. "eulisse").
    """
    rows = await _get("analysis/list-analysis.jsp",
                      {"lists": "analysis-by-username", "username": username})
    if not isinstance(rows, list) or not rows:
        return f"No analyses found for user '{username}'."
    lines = [f"Analyses for {username}:\n",
             f"{'ID':>7}  {'Svc':<3} {'JIRA':<14} Name"]
    lines.append("-" * 70)
    for a in rows:
        svc = "yes" if a.get("service_analysis") else ""
        lines.append(f"{a.get('id'):>7}  {svc:<3} {str(a.get('jira_id') or ''):<14} "
                     f"{a.get('name')}")
    return "\n".join(lines)


@mcp.tool()
async def analysis_wagons(analysis_id: int) -> str:
    """List the wagons of an analysis (wagon id, name, last test train id)."""
    data = await _get("analysis/wagons-by-analyses.jsp",
                      {"analysis_ids": analysis_id})
    if not isinstance(data, dict) or not data:
        return f"No wagons found for analysis {analysis_id}."
    rows = sorted(data.values(), key=lambda w: str(w.get("name", "")).lower())
    lines = [f"{len(rows)} wagons in analysis {analysis_id}:\n",
             f"{'WagonID':>8}  {'TrainID':>8}  Name"]
    lines.append("-" * 70)
    for w in rows:
        lines.append(f"{w.get('id'):>8}  {str(w.get('train_id') or '-'):>8}  "
                     f"{w.get('name')}")
    return "\n".join(lines)


@mcp.tool()
async def wagon_config(wagon_id: int, device: str = "") -> str:
    """Show a wagon's merged configuration (device -> parameters).

    If `device` is given, only devices whose name contains that substring are
    shown (e.g. "pid-tpc-service"); otherwise the device list + sizes is shown.
    """
    cfg = await _get("analysis/wagon/download-configuration.jsp",
                     {"wagon_id": wagon_id})
    if not isinstance(cfg, dict) or not cfg:
        return f"No configuration for wagon {wagon_id}."
    devices = {k: v for k, v in cfg.items() if isinstance(v, dict)}
    if not device:
        lines = [f"Wagon {wagon_id}: {len(devices)} configured devices:\n"]
        for k in sorted(devices):
            lines.append(f"  {k}  ({len(devices[k])} params)")
        lines.append("\nPass device=<substring> to see a device's parameters.")
        return "\n".join(lines)
    matched = {k: v for k, v in devices.items() if device in k}
    if not matched:
        return f"Wagon {wagon_id}: no device matching '{device}'."
    lines = []
    for k in sorted(matched):
        lines.append(f"[{k}]")
        for p in sorted(matched[k]):
            lines.append(f"  {p} = {matched[k][p]}")
        lines.append("")
    return "\n".join(lines).rstrip()


@mcp.tool()
async def wagon_detail(wagon_id: int) -> str:
    """Show a wagon's identity and dependency chain (read-only, any analysis).

    Reports name, owning analysis, workflow name, derived-data limits and the
    dependency wagons with their resolved names and owning analyses — the
    information needed to understand how a train composed from this wagon is
    put together (e.g. which producer provides which workflow). Follow up with
    wagon_detail on a dependency id to walk the chain.
    """
    w = await _get("analysis/wagon/wagon.jsp",
                   {"wagon_id": int(wagon_id), "referenceTime": 0})
    if not isinstance(w, dict) or w.get("id") is None:
        return f"No wagon {wagon_id} (or not accessible)."
    lines = [f"Wagon {w.get('id')} '{w.get('name')}'",
             f"  analysis:   {w.get('analysis_id')} ({w.get('analysis_name')})",
             f"  workflow:   {w.get('work_flow_name')}",
             f"  max_df_size: {w.get('max_df_size')}  "
             f"max_derived_file_size: {w.get('max_derived_file_size')}  "
             f"slim_ready: {w.get('slim_ready')}",
             f"  last change: {w.get('changed_by')}"]
    # Resolve dependency ids to names/analyses via the parallel existing_* arrays.
    dep_info = {}
    ex_ids = str(w.get("existing_dependencies") or "").split(",")
    ex_names = str(w.get("existing_dependencies_name") or "").split(",")
    ex_ana = str(w.get("existing_dependencies_analysis_name") or "").split(",")
    for i, d in enumerate(ex_ids):
        if d:
            dep_info[d] = (ex_names[i] if i < len(ex_names) else "?",
                           ex_ana[i] if i < len(ex_ana) else "?")
    deps = [d for d in str(w.get("dependencies") or "").split(",") if d]
    if not deps:
        lines.append("  dependencies: (none)")
    else:
        lines.append(f"  dependencies ({len(deps)}):")
        for d in deps:
            name, ana = dep_info.get(d, ("?", "?"))
            lines.append(f"    {d:>8}  {name}  [{ana}]")
    return "\n".join(lines)


@mcp.tool()
async def find_wagons_by_config(analysis_id: int, param: str,
                                value: str | None = None) -> str:
    """Find wagons in an analysis whose config sets a given parameter.

    Scans every wagon's merged config for a device parameter whose name
    contains `param` (e.g. "useNetworkCorrection"). If `value` is given, only
    wagons where the parameter equals it are reported. Each hit resolves the
    wagon's dataset name(s) so Run 2 vs Run 3 is visible.

    Example: find wagons running the TPC PID neural network ->
      find_wagons_by_config(50446, "pidTPC.useNetworkCorrection", "1")
    """
    wagons = await _get("analysis/wagons-by-analyses.jsp",
                        {"analysis_ids": analysis_id})
    if not isinstance(wagons, dict) or not wagons:
        return f"No wagons found for analysis {analysis_id}."

    # wagon_id -> [dataset names], via the wagon<->dataset associations.
    assoc = await _get("analysis/wagondataset-by-analyses.jsp",
                       {"analysis_ids": analysis_id})
    train_ids = {a.get("test_train_id") for a in (assoc or [])
                 if a.get("test_train_id")}
    train_ds = {}
    for tid in train_ids:
        try:
            t = await _get("trains/train.jsp", {"train_id": tid})
            t = t[0] if isinstance(t, list) else t
            train_ds[tid] = t.get("dataset_name")
        except Exception:
            pass
    wagon_ds: dict = {}
    for a in (assoc or []):
        ds = train_ds.get(a.get("test_train_id"))
        if ds:
            wagon_ds.setdefault(str(a.get("wagon_id")), set()).add(ds)

    hits = []
    for wid, w in wagons.items():
        try:
            cfg = await _get("analysis/wagon/download-configuration.jsp",
                             {"wagon_id": wid})
        except Exception:
            continue
        for dev, c in cfg.items() if isinstance(cfg, dict) else []:
            if not isinstance(c, dict):
                continue
            for p, v in c.items():
                if param not in p:
                    continue
                if value is not None and str(v) != str(value):
                    continue
                ds = ", ".join(sorted(wagon_ds.get(str(wid), []))) or "?"
                hits.append((w.get("name"), wid, dev, p, str(v), ds))

    if not hits:
        cond = f"{param}={value}" if value is not None else param
        return f"No wagons in analysis {analysis_id} match {cond}."
    lines = [f"Wagons in analysis {analysis_id} matching '{param}'"
             + (f"={value}" if value is not None else "") + ":\n"]
    for name, wid, dev, p, v, ds in hits:
        lines.append(f"  {str(name)[:34]:34} wagon {wid:>6} | {dev} | {p}={v} | {ds}")
    return "\n".join(lines)


@mcp.tool()
async def wagon_status(analysis_id: int, wagon_name: str,
                       dataset: str = "") -> str:
    """Monitor a wagon's latest test run(s) in an analysis, one row per dataset.

    A wagon is tested once per dataset, so the dataset matters: this resolves
    every wagon in `analysis_id` whose name contains `wagon_name`
    (case-insensitive substring), finds its most recent test train per dataset,
    and reports state, job progress (done/total), error rate and package. Pass
    `dataset` to restrict to datasets whose name contains that substring.

    Use to track the progress of a specific wagon, e.g.
      wagon_status(50446, "PIDTPCServiceTests")
      wagon_status(50446, "PIDTPCServiceTests", "PbPb")
    For full per-run metrics (CPU/mem/throughput) follow up with train_detail on
    the reported train ID.
    """
    wagons = await _get("analysis/wagons-by-analyses.jsp",
                        {"analysis_ids": analysis_id})
    if not isinstance(wagons, dict) or not wagons:
        return f"No wagons found for analysis {analysis_id}."
    needle = wagon_name.lower()
    matched = {wid: w for wid, w in wagons.items()
               if needle in str(w.get("name", "")).lower()}
    if not matched:
        return (f"No wagon in analysis {analysis_id} matches '{wagon_name}'. "
                f"Use analysis_wagons({analysis_id}) to list them.")

    # wagon_id -> {test_train_id}: each association is one (wagon, dataset) test.
    assoc = await _get("analysis/wagondataset-by-analyses.jsp",
                       {"analysis_ids": analysis_id})
    tids_by_wagon: dict = {}
    for a in (assoc or []):
        tid = a.get("test_train_id")
        if tid:
            tids_by_wagon.setdefault(str(a.get("wagon_id")), set()).add(tid)

    out = []
    for wid, w in sorted(matched.items(),
                         key=lambda kv: str(kv[1].get("name", "")).lower()):
        out.append(f"Wagon {wid}: {w.get('name')}")
        trains = []
        for tid in sorted(tids_by_wagon.get(str(wid), ()), reverse=True):
            try:
                t = await _get("trains/train.jsp", {"train_id": tid})
                trains.append(t[0] if isinstance(t, list) else t)
            except Exception:
                pass
        if dataset:
            d = dataset.lower()
            trains = [t for t in trains
                      if d in str(t.get("dataset_name", "")).lower()]
        # Keep only the latest test (highest train id) per dataset.
        latest: dict = {}
        for t in trains:
            ds = t.get("dataset_name", "?")
            if t.get("id", 0) > latest.get(ds, {}).get("id", -1):
                latest[ds] = t
        if not latest:
            out.append("  (no test runs"
                       + (f" matching dataset '{dataset}'" if dataset else "")
                       + ")\n")
            continue
        rows = sorted(latest.values(), key=lambda t: t.get("id", 0), reverse=True)
        out.append(_format_train_table(rows) + "\n")
    return "\n".join(out).rstrip()


@mcp.tool()
async def analysis_trains(analysis_id: int, days: int = 14,
                          daily_only: bool = True, dataset: str = "") -> str:
    """Recent test-train history for an analysis — the source for trend analysis.

    Each daily release re-tests an analysis's wagons, producing a test train.
    This lists those trains (id, date, state, dataset, wagons), most recent
    first, filtered to the last `days` (by package date); `daily_only` keeps
    only daily builds and `dataset` filters by substring. Feed the train IDs to
    `test_metrics` to build a per-release time series (CPU / PSS / throughput).
    """
    raw = await _get("analysis/trains-by-analyses.jsp", {"analysis_ids": analysis_id})
    c = raw[0] if isinstance(raw, list) and raw else raw
    trains = c.get("trains", []) if isinstance(c, dict) else []
    cutoff = (datetime.date.today() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    rows = []
    for t in trains:
        d = _tag_date(t.get("package_tag"))
        if not d or d < cutoff:
            continue
        if daily_only and "daily" not in (t.get("package_tag") or "").lower():
            continue
        if dataset and dataset.lower() not in (t.get("dataset_name") or "").lower():
            continue
        rows.append(t)
    if not rows:
        return f"No matching test trains in analysis {analysis_id} (last {days}d)."
    rows.sort(key=lambda t: (_tag_date(t.get("package_tag")) or "", t.get("id", 0)),
              reverse=True)
    lines = [f"{len(rows)} test trains in analysis {analysis_id} (last {days}d"
             + (", daily" if daily_only else "") + "):\n",
             f"{'date':>8}  {'train':>7}  {'state':<10} {'dataset':<26} wagons"]
    lines.append("-" * 100)
    for t in rows:
        lines.append(f"{_tag_date(t.get('package_tag')):>8}  {t.get('id'):>7}  "
                     f"{str(t.get('state'))[:10]:<10} "
                     f"{str(t.get('dataset_name'))[:26]:<26} "
                     f"{(t.get('wagons_names') or '')[:42]}")
    return "\n".join(lines)


@mcp.tool()
async def composition_trend(analysis_ids: str = "21674,50446,50462,50570",
                            dataset: str = "", days: int = 30,
                            daily_only: bool = True) -> str:
    """Trend of train composition & splitting over recent releases.

    For the given analyses, groups their trains by package date and reports, per
    date: number of trains, total wagons, wagons-per-train (mean / max), and how
    many trains are in a ``decomposed`` (split-for-submission) state. Rising
    wagons-per-train together with a falling train-count / decomposed-count means
    more wagons are running together (fewer splits) — the downstream effect of
    per-device memory wins, which is exactly what frees room under the per-train
    memory budget.

    Wagon count comes from the ``wagons_names`` field (comma-separated), so it is
    approximate if that field is truncated server-side. Most informative on
    production / splitting analyses; fixed-composition daily *test* analyses
    (e.g. the benchmark set) never decompose, so they will look flat by design.

    Args:
        analysis_ids: comma-separated analysis ids (default: the benchmark set).
        dataset:      if set, ignore analysis_ids and group a single dataset's
                      trains by release — sub-trains/day = the split factor of that
                      (cross-analysis, merged) submission. The right lens for
                      *production* splits (a heavy merged train decomposing).
        days:         look-back window by package date (default 30).
        daily_only:   keep only daily builds (default True).
    """
    cutoff = (datetime.date.today() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    trains: list = []
    if dataset:
        raw = await _get("trains/all-trains.jsp", {"dataset_name": dataset})
        trains = [t for t in (raw or []) if t.get("dataset_name") == dataset]
        src = f"dataset '{dataset}'"
    else:
        aids = [int(x) for x in str(analysis_ids).split(",") if str(x).strip()]
        for aid in aids:
            try:
                raw = await _get("analysis/trains-by-analyses.jsp", {"analysis_ids": aid})
            except Exception:
                continue
            c = raw[0] if isinstance(raw, list) and raw else raw
            trains.extend(c.get("trains", []) if isinstance(c, dict) else [])
        src = f"analyses {aids}"
    # keep only trains within the look-back window
    kept = []
    for t in trains:
        d = _tag_date(t.get("package_tag"))
        if not d or d < cutoff:
            continue
        if daily_only and "daily" not in (t.get("package_tag") or "").lower():
            continue
        kept.append((d, t))
    # Wagon count per train. Analysis-mode trains carry `wagons_names`; the
    # dataset-mode (all-trains.jsp) ones do not, so fetch the count per train
    # (concurrency-bounded; capped to the most recent trains to bound load —
    # uncounted trains contribute to the train/decomp counts but not w/train).
    if dataset:
        kept.sort(key=lambda dt: (dt[0], dt[1].get("id", 0)), reverse=True)
        sem = asyncio.Semaphore(8)

        async def _wcount(tid):
            async with sem:
                try:
                    tj = await _get("trains/train.jsp", {"train_id": tid})
                    ts = tj.get("wagons_timestamp") or tj.get("dataset_timestamp")
                    if not ts:
                        return None
                    wd = await _get("trains/wagons_derived_data.jsp",
                                    {"train_id": tid, "wagons_timestamp": ts})
                    return len(wd) if isinstance(wd, dict) else None
                except Exception:
                    return None
        fetched = await asyncio.gather(*[_wcount(t.get("id")) for _, t in kept[:120]])
        counts = list(fetched) + [None] * (len(kept) - len(fetched))
    else:
        counts = [len([x for x in (t.get("wagons_names") or "").split(",") if x.strip()])
                  for _, t in kept]
    per_date: dict = collections.defaultdict(list)  # date -> [(nwagons|None, state)]
    for (d, t), nw in zip(kept, counts):
        per_date[d].append((nw, str(t.get("state") or "").lower()))
    if not per_date:
        return f"No trains for {src} in last {days}d."
    lines = [f"Composition / split trend — {src}, last {days}d"
             + (", daily" if daily_only else "") + ":\n",
             f"{'date':>8}  {'trains':>6} {'wagons':>8} {'w/train':>8} {'maxw':>5} {'decomp':>7}"]
    lines.append("-" * 54)
    for d in sorted(per_date, reverse=True):
        rows = per_date[d]
        ntr = len(rows)
        wcs = [w for w, _ in rows if w is not None]
        tot = sum(wcs)
        mx = max(wcs, default=0)
        mean = tot / len(wcs) if wcs else 0.0
        dec = sum(1 for _, s in rows if "decompos" in s or "split" in s)
        lines.append(f"{d:>8}  {ntr:>6} {tot:>8} {mean:>8.1f} {mx:>5} {dec:>7}")
    return "\n".join(lines)


# performanceMetrics_processed.json carries a train-level AGGREGATE row alongside
# the per-device ones. It is not an extra process: its cpuUsedAbsolute and PSS
# already cover every device, and it is where processed_size/timeframes_consumed
# live. Summing it in with the devices (which test_metrics did until the
# per-device coverage check made the arithmetic visible) roughly DOUBLES the
# reported CPU and memory.
AGGREGATE_DEVICE = "__full_train__"


async def _perf_devices(train_id: int) -> tuple[dict, dict, dict]:
    """(totals, per-device metrics, whole-train aggregate) for a test train.

    totals: ``cpu`` (cpuUsedAbsolute), ``instr``, ``pss`` (sum of per-device max),
    ``processed`` (input bytes) — summed over the real devices ONLY, with
    :data:`AGGREGATE_DEVICE` held back so it cannot double-count.

    devices: name -> {cpu, instr, pss, wagon}. EVERY device the file reports is in
    there, including the ones that do not start with "o2-" (the AOD reader and
    writer). The reader is routinely the single largest CPU consumer on a train,
    so a table that dropped it could not account for the totals printed above it —
    which invites pinning a delta on devices that hold a fraction of it.
    """
    d = await _get_workdir_json(train_id, "performanceMetrics_processed.json")

    def metrics(m: dict) -> dict:
        return {"cpu": _series_sum(m.get("cpuUsedAbsolute")),
                "instr": _series_sum(m.get("cpuInstructions")),
                "pss": (m.get("proportionalSetSize_summary") or {}).get("max", 0.0) or 0.0,
                "wagon": m.get("wagon_id")}

    devices: dict[str, dict] = {}
    agg: dict = {}
    tot = {"cpu": 0.0, "instr": 0.0, "pss": 0.0, "processed": None}
    for name, m in d.items():
        if not isinstance(m, dict):
            continue
        mm = metrics(m)
        size = _series_max(m["processed_size"]) if "processed_size" in m else None
        if name == AGGREGATE_DEVICE:
            agg = dict(mm, processed=size)
            tot["processed"] = size or tot["processed"]
            continue
        for k in ("cpu", "instr", "pss"):
            tot[k] += mm[k]
        if size and not tot["processed"]:
            tot["processed"] = size
        if mm["cpu"] or mm["pss"]:
            devices[name] = mm
    return tot, devices, agg


@mcp.tool()
async def test_metrics(train_id: int, per_device: bool = False,
                       top_devices: int = 18) -> str:
    """Resource metrics for one test train (from performanceMetrics_processed.json).

    Aggregates per-device CPU (`cpuUsedAbsolute`) and peak PSS, plus the input
    actually processed, and normalises CPU by that input — two trains rarely read
    the same number of bytes, so raw totals are not comparable on their own. With
    `per_device=True`, lists the heaviest devices followed by a coverage line
    saying how much of each total those rows actually account for. Call across the
    train IDs from `analysis_trains` to build a trend (these tests are
    time-limited, so CPU/PSS move with optimizations while raw throughput is often
    I/O-bound and flat). To compare two trains, use `compare_trains`.
    """
    try:
        tot, devices, agg = await _perf_devices(train_id)
    except Exception as e:
        return f"No performance metrics for test {train_id} ({e})."
    proc = tot["processed"]
    lines = [f"Test {train_id}: total cpuAbs={tot['cpu']:,.0f}"
             + (f"  instr={tot['instr']:,.0f}" if tot["instr"] else "")
             + f"  PSS(sum dev max)={_fmt_bytes(tot['pss'])}"
             + (f"  processed={_fmt_bytes(proc)}" if proc else "")]
    if proc:
        gb = proc / 1e9
        lines.append(f"Normalised: cpuAbs/GB={tot['cpu'] / gb:,.0f}"
                     + (f"  instr/GB={tot['instr'] / gb:,.0f}" if tot["instr"] else "")
                     + "  (use these to compare trains — raw totals scale with input)")
    else:
        lines.append("Normalised: processed input unknown — raw totals above are NOT "
                     "comparable against another train.")
    if agg.get("cpu"):
        # Independent figure for the same quantity: if the two disagree badly, the
        # per-device sum is missing devices (or counting something twice).
        lines.append(f"Cross-check ({AGGREGATE_DEVICE} aggregate): "
                     f"cpuAbs={agg['cpu']:,.0f} ({agg['cpu'] / tot['cpu']:.2f}x the "
                     f"device sum)  PSS={_fmt_bytes(agg['pss'])}")
    if per_device:
        devs = sorted(devices.items(), key=lambda kv: -kv[1]["cpu"])
        shown = devs[:top_devices]
        lines.append(f"\n{'device':<46} {'cpuAbs':>13} {'instr':>15} {'PSS':>10} {'wagon':>7}")
        for name, m in shown:
            lines.append(f"{name[:46]:<46} {m['cpu']:>13,.0f} {m['instr']:>15,.0f} "
                         f"{_fmt_bytes(m['pss']):>10} {str(m['wagon'] or ''):>7}")
        cov_cpu = sum(m["cpu"] for _, m in shown)
        cov_pss = sum(m["pss"] for _, m in shown)
        lines.append(
            f"coverage: these {len(shown)} of {len(devs)} devices hold "
            f"{(100 * cov_cpu / tot['cpu'] if tot['cpu'] else 0):.0f}% of total cpuAbs and "
            f"{(100 * cov_pss / tot['pss'] if tot['pss'] else 0):.0f}% of total PSS"
            + (f" — raise top_devices to see the remaining {len(devs) - len(shown)}"
               if len(devs) > len(shown) else ""))
    return "\n".join(lines)


def _group_devices(devices: dict, groups: list[str]) -> dict:
    """Merge devices into synthetic rows. Each ``groups`` entry is one row, given
    as a comma-separated list of name substrings.

    A change that MOVES work between devices rather than adding it shows up as a
    large delta on each device involved, in opposite directions, and neither
    number means what it appears to. propagation-service-v2 is the worked example:
    it shifts CCDB fetching into the AOD reader (which starts publishing
    CCDB-object tables), so the reader gains memory the propagation device never
    held. Reading either row alone attributes the cost to the wrong place;
    grouping the devices a change spans restores a figure that can be read.
    """
    out: dict[str, dict] = {}
    labels = [(g, [t.strip() for t in g.split(",") if t.strip()]) for g in groups]
    for name, m in devices.items():
        key = name
        for g, terms in labels:
            if any(t in name for t in terms):
                key = f"group({g})"
                break
        row = out.setdefault(key, {"cpu": 0.0, "instr": 0.0, "pss": 0.0,
                                   "wagon": m.get("wagon")})
        for k in ("cpu", "instr", "pss"):
            row[k] += m[k]
    return out


@mcp.tool()
async def compare_trains(train_a: int, train_b: int, top_devices: int = 14,
                         group_devices: list[str] | None = None) -> str:
    """Head-to-head comparison of two test trains: per-device CPU/PSS deltas,
    input-normalised totals, the composition diff, and per-job throughput with
    its uncertainty.

    This is the comparison that `test_metrics` + `grid_job_bands` + `train_wagons`
    otherwise have to be assembled into by hand, which is where the misreadings
    come from:

    * totals are normalised by the input actually processed, because the two trains
      rarely read the same number of bytes;
    * the per-device table covers every device and reports how much of each total
      its rows account for, so a delta is never pinned on devices that hold only a
      fraction of it — the totals are frequently dominated by the AOD reader/writer
      rather than by any analysis device;
    * the composition diff is spelled out, since any wagon difference confounds
      everything above it;
    * the throughput difference carries a standard error, a p-value and the 95%
      resolvable floor, because these tests run a handful of jobs and a
      several-percent gap between the medians is routinely noise.

    `train_a` is the baseline: every delta and percentage reads "B relative to A".

    `group_devices` merges devices into one row — each entry is a comma-separated
    list of name substrings, e.g. `["propagationservice,reader"]`. Use it when the
    change moves work between devices instead of adding it, which makes the
    individual rows unreadable; the tool warns when it detects that shape.
    """
    pa, pb, ca, cb, ja, jb = await asyncio.gather(
        _perf_devices(train_a), _perf_devices(train_b),
        _train_composition(train_a), _train_composition(train_b),
        _job_tpc(train_a), _job_tpc(train_b),
        return_exceptions=True)

    out = [f"Comparing test trains: A={train_a} (baseline) vs B={train_b}",
           "All deltas and percentages read 'B relative to A'.\n",
           "Composition"]

    # --- composition: a difference here confounds every number below ---------
    if isinstance(ca, BaseException) or isinstance(cb, BaseException):
        bad = ca if isinstance(ca, BaseException) else cb
        out.append(f"  could not resolve ({bad}) — treat the rest as unguarded")
    else:
        sa, sb = _composition_sig(*ca), _composition_sig(*cb)
        diff = [d for d in _composition_diff(sa, sb) if d != "identical"]
        # The signature is (workflow, analysis_id), so two DIFFERENT wagons running
        # the SAME workflow with different configuration look identical to it. That
        # is exactly the kind of silent confounder worth naming, so diff the wagon
        # ids/names too.
        wa = {w.get("id"): (w.get("name") or "?") for w in ca[1]}
        wb = {w.get("id"): (w.get("name") or "?") for w in cb[1]}
        for wid in sorted(set(wa) - set(wb), key=lambda x: str(x)):
            diff.append(f"wagon {wid} '{wa[wid]}' only in A")
        for wid in sorted(set(wb) - set(wa), key=lambda x: str(x)):
            diff.append(f"wagon {wid} '{wb[wid]}' only in B")
        if not diff:
            out.append(f"  identical: {len(ca[1])} wagons, dataset={ca[0]} ✓")
        else:
            out.append("  DIFFERS — everything below is confounded by:")
            out.extend(f"    {d}" for d in diff)
            out.append("  (if only the workflow under test differs the comparison "
                       "still holds; any other difference is a confounder)")
    out.append("")

    # --- totals, normalised by the input actually processed ------------------
    if isinstance(pa, BaseException) or isinstance(pb, BaseException):
        bad = pa if isinstance(pa, BaseException) else pb
        out.append(f"Resource metrics unavailable ({bad})")
        return "\n".join(out)
    ta, da, agga = pa
    tb, db, aggb = pb

    out.append("Totals")
    out.append("  " + f"{'metric':<26}{'A':>16}{'B':>16}{'delta':>14}{'B/A':>9}")
    out.append("  " + "-" * 81)
    for label, key, fmt in (("cpuAbs", "cpu", "num"),
                            ("cpuInstructions", "instr", "num"),
                            ("PSS (sum dev max)", "pss", "bytes"),
                            ("processed input", "processed", "bytes")):
        va, vb = ta.get(key) or 0.0, tb.get(key) or 0.0
        if va or vb:
            out.append("  " + _delta_row(label, va, vb, fmt))
    if ta.get("processed") and tb.get("processed"):
        ga, gb = ta["processed"] / 1e9, tb["processed"] / 1e9
        out.append("  " + "-" * 81)
        for label, key in (("cpuAbs per GB", "cpu"), ("cpuInstr per GB", "instr")):
            if ta.get(key) or tb.get(key):
                out.append("  " + _delta_row(label, ta[key] / ga, tb[key] / gb))
        out.append("  ^ the per-GB rows are the like-for-like comparison; the raw "
                   "totals scale with the input, which differs here."
                   if abs(ga - gb) / max(ga, gb) > 0.01 else
                   "  ^ both trains read essentially the same input, so raw and "
                   "per-GB agree.")
    else:
        out.append("  processed input unknown for one train — the totals above are "
                   "NOT normalised and may not be comparable.")
    if agga.get("cpu") and aggb.get("cpu"):
        out.append("  " + "-" * 81)
        out.append("  " + _delta_row(f"{AGGREGATE_DEVICE} cpuAbs",
                                     agga["cpu"], aggb["cpu"]))
        out.append("  " + _delta_row(f"{AGGREGATE_DEVICE} PSS",
                                     agga["pss"], aggb["pss"], "bytes"))
        out.append("  ^ train-level aggregate, an independent measure of the same "
                   "quantity — it is NOT added to the device sums above.")
    out.append("")

    # --- per-device deltas, with honest coverage -----------------------------
    if group_devices:
        da = _group_devices(da, group_devices)
        db = _group_devices(db, group_devices)
    names = sorted(set(da) | set(db),
                   key=lambda n: -abs((db.get(n) or {}).get("cpu", 0.0)
                                      - (da.get(n) or {}).get("cpu", 0.0)))
    shown = names[:top_devices]
    out.append(f"Per-device deltas ({len(shown)} of {len(names)} devices, "
               f"largest |cpuAbs| change first)")
    out.append("  " + f"{'device':<40}{'cpuAbs A':>13}{'cpuAbs B':>13}"
                      f"{'dCPU%':>8}{'PSS A':>10}{'PSS B':>10}{'dPSS':>11}")
    out.append("  " + "-" * 105)
    for n in shown:
        ma, mb = da.get(n) or {}, db.get(n) or {}
        cpa, cpb = ma.get("cpu", 0.0), mb.get("cpu", 0.0)
        pa_, pb_ = ma.get("pss", 0.0), mb.get("pss", 0.0)
        dcpu = f"{100 * (cpb - cpa) / cpa:+.1f}" if cpa else ("new" if cpb else "-")
        dpss = _fmt_bytes(pb_ - pa_)
        if pb_ - pa_ > 0:
            dpss = "+" + dpss
        tag = "" if (n in da and n in db) else ("  (B only)" if n in db else "  (A only)")
        out.append(f"  {n[:40]:<40}{cpa:>13,.0f}{cpb:>13,.0f}{dcpu:>8}"
                   f"{_fmt_bytes(pa_):>10}{_fmt_bytes(pb_):>10}{dpss:>11}{tag}")
    cov = {}
    for key, tot_a, tot_b in (("cpuAbs", ta["cpu"], tb["cpu"]),
                              ("PSS", ta["pss"], tb["pss"])):
        k = "cpu" if key == "cpuAbs" else "pss"
        sa_ = sum((da.get(n) or {}).get(k, 0.0) for n in shown)
        sb_ = sum((db.get(n) or {}).get(k, 0.0) for n in shown)
        cov[key] = (100 * sa_ / tot_a if tot_a else 0.0,
                    100 * sb_ / tot_b if tot_b else 0.0,
                    (sb_ - sa_), (tot_b - tot_a))
    out.append("  " + "-" * 105)
    only = sorted((set(da) ^ set(db)) & set(shown))
    if only and not group_devices:
        # A device present on one side only means work was relocated, not
        # necessarily added. Its delta then reads as the whole cost of the change
        # while the other half of that cost sits on some device that merely grew.
        out.append("  CAUTION: " + ", ".join(only) + " appears on one side only, so "
                   "work may have MOVED between devices rather than been added.")
        out.append("  Per-device deltas cannot be read in isolation here — a device "
                   "that merely grew may be absorbing that work. Re-run with "
                   "group_devices=[\"dev1,dev2\"] to combine the devices the change "
                   "spans, and trust the train totals above for the net effect.")
    for key, (pct_a, pct_b, shown_delta, total_delta) in cov.items():
        fmt = _fmt_bytes if key == "PSS" else (lambda v: f"{v:,.0f}")
        line = (f"  coverage {key}: rows above = {pct_a:.0f}% of A's total, "
                f"{pct_b:.0f}% of B's; they explain {fmt(shown_delta)} of the "
                f"{fmt(total_delta)} total change")
        if total_delta and abs(shown_delta) < 0.5 * abs(total_delta):
            line += " — MOST OF THE CHANGE IS NOT IN THESE ROWS (raise top_devices)"
        out.append(line)
    out.append("")

    # --- per-job throughput, with what the sample can actually resolve -------
    out.append("Per-job grid throughput (KB/s/core)")
    if isinstance(ja, BaseException) or isinstance(jb, BaseException):
        bad = ja if isinstance(ja, BaseException) else jb
        out.append(f"  unavailable ({bad})")
        return "\n".join(out)
    ak = [v / 1e3 for v in ja[1]]
    bk = [v / 1e3 for v in jb[1]]
    if len(ak) < 2 or len(bk) < 2:
        out.append(f"  too few jobs to compare (A n={len(ak)}, B n={len(bk)})")
        return "\n".join(out)
    out.append("  " + f"{'train':<10}{'n':>5}{'mean':>12}{'sd':>12}{'median':>12}")
    for lab, tid, vals in (("A", train_a, ak), ("B", train_b, bk)):
        m, sd, _ = _mean_sd(vals)
        out.append(f"  {f'{lab} {tid}':<10}{len(vals):>5}{m:>12,.0f}{sd:>12,.0f}"
                   f"{_percentiles(vals, (50,))[50]:>12,.0f}")
    w = _welch(ak, bk)
    pct = 100 * w["diff"] / w["mean_a"] if w["mean_a"] else 0.0
    out.append(f"\n  difference (B-A): {w['diff']:+,.0f} ± {w['se']:,.0f} "
               f"({pct:+.1f}%)")
    if w["p"] is not None:
        out.append(f"  Welch t={w['t']:.2f}  df={w['df']:.1f}  p={w['p']:.3f}")
    floor_pct = 100 * w["floor95"] / w["mean_a"] if w["mean_a"] else 0.0
    out.append(f"  95% resolvable floor: ±{w['floor95']:,.0f} KB/s/core "
               f"(±{floor_pct:.1f}%) at n={len(ak)}/{len(bk)}")
    if w["p"] is None or w["p"] >= 0.05:
        out.append("  verdict: NOT resolvable at this sample size — the medians may "
                   "differ by several percent on noise alone; do not report it as "
                   "an effect.")
    else:
        out.append("  verdict: resolvable (p < 0.05).")
    return "\n".join(out)


async def _daily_tests(analysis_ids: list[int], days: int) -> dict:
    """train_id -> (date, dataset) for daily test trains across analyses, last `days`."""
    cutoff = (datetime.date.today() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    seen: dict = {}
    for aid in analysis_ids:
        try:
            raw = await _get("analysis/trains-by-analyses.jsp", {"analysis_ids": aid})
        except Exception:
            continue
        c = raw[0] if isinstance(raw, list) and raw else raw
        for t in (c.get("trains", []) if isinstance(c, dict) else []):
            d = _tag_date(t.get("package_tag"))
            if not d or d < cutoff or t.get("state") != "done":
                continue
            if "daily" not in (t.get("package_tag") or "").lower():
                continue
            seen[t["id"]] = (d, t.get("dataset_name"))
    return seen


@mcp.tool()
async def wagon_trend(device: str = "", analysis_ids: str = "21674,50446,50462,50570",
                      days: int = 14, metric: str = "throughput") -> str:
    """Optimization-progress trend across recent **daily** test trains (normalized).

    Per (dataset, day), builds a series of the chosen metric and normalizes each
    dataset to its first day (1.00 = start), so you read the relative change as
    fixes land. Daily-only — eulisse-local / non-daily builds excluded.

    metric:
      'instructions_per_gb'  device retired instructions (`cpuInstructions`) / input
                    GB, for devices matching `device`. The cleanest efficiency
                    metric: unlike CPU-time it is invariant to CPU frequency, core
                    contention and the test's wall-clock cap, so a real ↓ is the
                    optimization landing. Falls back to cpu_per_gb on tests run
                    before the instruction counter shipped (no `cpuInstructions`).
      'cpu_per_gb'  device cpuUsedAbsolute / input GB, for devices matching
                    `device`. Efficiency: ↓ means the optimization landed
                    (normalizes out per-run work variation; far cleaner than raw cpu).
      'throughput'  input_size / wall_time (MB/s). The honest "did it get faster"
                    measure — raw CPU can RISE when a faster upstream stage stops
                    starving a downstream one. `device` is ignored.
      'cpu'         raw device cpuUsedAbsolute (noisy — scales with work done).
      'pss'         peak proportionalSetSize for matching devices.

    Pool analyses (default: integration/nightly/MC test analyses) so cross-cutting
    hot spots get many datasets.

    Examples:
      wagon_trend(metric="throughput")
      wagon_trend("tracks-extra-v002-converter", metric="cpu_per_gb")
    """
    aids = [int(x) for x in str(analysis_ids).replace(" ", "").split(",") if x]
    tests = await _daily_tests(aids, days)
    if not tests:
        return f"No daily test trains for analyses {aids} in the last {days}d."
    key = device.lower()
    series: dict = collections.defaultdict(dict)   # dataset -> {date: value}
    matched: set = set()
    need_train = metric in ("throughput", "cpu_per_gb", "instructions_per_gb")
    for tid, (d, ds) in tests.items():
        ins = wall = None
        if need_train:
            try:
                tj = await _get("trains/train.jsp", {"train_id": tid})
                tj = tj[0] if isinstance(tj, list) else tj
                ins, wall = tj.get("input_size"), tj.get("wall_time")
            except Exception:
                continue
        if metric == "throughput":
            if ins and wall:
                series[ds][d] = max(series[ds].get(d, 0.0), ins / wall / 1e6)
            continue
        if metric in ("cpu_per_gb", "instructions_per_gb") and not ins:
            continue
        try:
            pj = await _get_workdir_json(tid, "performanceMetrics_processed.json")
        except Exception:
            continue
        val = 0.0
        hit = False
        for name, m in pj.items():
            if not isinstance(m, dict) or (key and key not in name.lower()):
                continue
            if name == AGGREGATE_DEVICE and not key:
                # Unfiltered: the train-level aggregate already covers every
                # device, so summing it in would double the series.
                continue
            hit = True
            matched.add(name)
            if metric == "pss":
                val += (m.get("proportionalSetSize_summary") or {}).get("max", 0.0)
            elif metric == "instructions_per_gb":
                # Prefer retired instructions; fall back to CPU-µs when the test
                # predates the instruction counter (so old + new days stay comparable).
                instr = _series_sum(m.get("cpuInstructions"))
                val += instr if instr else _series_sum(m.get("cpuUsedAbsolute"))
            else:
                val += _series_sum(m.get("cpuUsedAbsolute"))
        if hit:
            if metric in ("cpu_per_gb", "instructions_per_gb"):
                val = val / (ins / 1e9)
            series[ds][d] = max(series[ds].get(d, 0.0), val)
    if metric != "throughput" and not matched:
        return (f"No device matching '{device}' in the daily tests of {aids}. "
                f"Try test_metrics(<train_id>, per_device=True) to see device names.")
    units = {"throughput": "MB/s", "cpu_per_gb": "CPU/GB", "instructions_per_gb": "instr/GB",
             "cpu": "cpuAbs", "pss": "PSS"}
    out = [f"Trend [{units.get(metric, metric)}, normalized to first day]  "
           + (f"device '{device}'  " if device else "")
           + f"analyses {aids}, last {days}d"]
    if matched:
        out.append(f"matched devices: {', '.join(sorted(matched))}")
    out.append("")
    for ds, ser in sorted(series.items(), key=lambda kv: -len(kv[1])):
        if len(ser) < 2:
            continue
        xs = sorted(ser)
        base = ser[xs[0]]
        if not base:
            continue
        pts = "  ".join(f"{x[4:6]}/{x[6:8]}={ser[x] / base:.2f}" for x in xs)
        chg = 100 * (ser[xs[-1]] / base - 1)
        out.append(f"{ds:24} ({len(xs):2} pts)  first→last {chg:+5.0f}%   {pts}")
    return "\n".join(out)


@mcp.tool()
async def clone_wagon(src_wagon_id: int, name: str) -> str:
    """Clone an existing wagon into the O2 Development analysis (50446).

    WRITE operation — it creates a new wagon. It is HARD-LOCKED to analysis 50446
    ("O2 Development"): the destination is baked in, there is no analysis
    argument, so it physically cannot create or modify wagons anywhere else.
    Inert unless the server was started with HYPERLOOP_ALLOW_WRITE=1.

    `src_wagon_id` may come from any analysis (e.g. a pre-configured creator or
    builder you found with analysis_wagons / find_wagons_by_config). The new
    wagon's name is always prefixed with 'Test' so created wagons are easy to
    spot and clean up; you may pass `name` with or without the prefix.

    Returns the server response and a read-back confirmation. Inspect the result
    with analysis_wagons(50446).
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the MCP server with "
                "HYPERLOOP_ALLOW_WRITE=1 to enable wagon creation (locked to "
                f"analysis {ALLOWED_ANALYSIS}).")
    name = (name or "").strip()
    if not name:
        return "Refused: a non-empty wagon name is required."
    if not name.startswith(WAGON_PREFIX):
        name = f"{WAGON_PREFIX}{name}"
    # Hard guardrail: destination analysis is the baked-in constant, never a caller arg.
    params = {"wagon_id": int(src_wagon_id), "name": name,
              "to_analysis_id": ALLOWED_ANALYSIS}
    try:
        resp = await _get_text("analysis/clone-wagon.jsp", params)
    except Exception as e:
        return f"Clone of wagon {src_wagon_id} failed ({e})."
    # Read-back guardrail: confirm the new wagon really landed in 50446.
    landed = False
    try:
        back = await _get("analysis/wagons-by-analyses.jsp",
                          {"analysis_ids": ALLOWED_ANALYSIS})
        landed = name in json.dumps(back)
    except Exception:
        pass
    status = ("confirmed in analysis {}".format(ALLOWED_ANALYSIS) if landed
              else "NOT confirmed — check analysis_wagons({})".format(ALLOWED_ANALYSIS))
    return (f"Cloned wagon {src_wagon_id} -> '{name}' into analysis "
            f"{ALLOWED_ANALYSIS} ({status}).\nServer response: {resp.strip()[:400]}")


async def _post_form(path: str, data: dict) -> str:
    """POST application/x-www-form-urlencoded to a JSP endpoint; return raw text."""
    hdrs = _headers()
    hdrs["Accept-Encoding"] = "identity"
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{_api()}/{path}", data=data, headers=hdrs)
        r.raise_for_status()
        return r.text


async def _wagon_in_allowed(wagon_id: int) -> bool:
    """True iff `wagon_id` belongs to the one writable analysis (50446). The
    by-id write tools refuse anything that isn't in this set, so they cannot
    touch a wagon in another analysis."""
    try:
        data = await _get("analysis/wagons-by-analyses.jsp",
                          {"analysis_ids": ALLOWED_ANALYSIS})
    except Exception:
        return False
    ids: set = set()

    def collect(o):
        if isinstance(o, dict):
            if "id" in o and o.get("analysis_id") == ALLOWED_ANALYSIS:
                try:
                    ids.add(int(o["id"]))
                except (TypeError, ValueError):
                    pass
            for v in o.values():
                collect(v)
        elif isinstance(o, list):
            for v in o:
                collect(v)

    collect(data)
    return int(wagon_id) in ids


@mcp.tool()
async def set_wagon_config(wagon_id: int, params: dict) -> str:
    """Set configuration parameters on a wagon in O2 Development (50446).

    WRITE operation. Refuses unless the target wagon belongs to analysis 50446,
    so it cannot modify wagons elsewhere. Inert unless the server was started
    with HYPERLOOP_ALLOW_WRITE=1 (or --allow-write).

    `params` maps parameter name -> new value, e.g.
        {"createDplus": 1, "processNoPvRefitWithDCAFitterNCentFT0M": 1, "do3prong": 1}
    If a name is shared by several tasks, disambiguate with "task_name.param".
    Booleans/ints are sent as Hyperloop stores them ("1"/"0"); arrays pass through.

    It reads the wagon's current config (recovering each param's subwagon/id/type/
    kind), applies the new values, and writes them back in one POST. Verify with
    wagon_config(wagon_id).
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the server with "
                f"HYPERLOOP_ALLOW_WRITE=1 (locked to analysis {ALLOWED_ANALYSIS}).")
    if not await _wagon_in_allowed(wagon_id):
        return (f"Refused: wagon {wagon_id} is not in analysis {ALLOWED_ANALYSIS} "
                "(or could not be verified). Writes are restricted to that analysis.")
    if not isinstance(params, dict) or not params:
        return "Refused: `params` must be a non-empty {name: value} mapping."
    try:
        conf = await _get("analysis/wagon/get-subwagons-configuration.jsp",
                          {"lists": "subwagons_configuration",
                           "wagon_id": int(wagon_id), "referenceTime": 0})
    except Exception as e:
        return f"Could not read current config of wagon {wagon_id} ({e})."
    entries = conf.get("subwagons_conf", []) if isinstance(conf, dict) else []
    if not entries:
        return f"No configuration entries returned for wagon {wagon_id}."
    by_key: dict = {}
    by_name: dict = {}
    subwagon_tasks: dict = {}
    for e in entries:
        tn, nm, sid = e.get("task_name"), e.get("name"), e.get("subwagon_id")
        by_key[(tn, nm)] = e
        by_name.setdefault(nm, []).append(e)
        subwagon_tasks.setdefault(sid, set()).add(tn)
    resolved: list = []
    errors: list = []
    for key, val in params.items():
        task = None
        nm = key
        if "." in key:
            cand_task, cand_name = key.split(".", 1)
            if any(cand_task == t for (t, _) in by_key):
                task, nm = cand_task, cand_name
        matches = ([by_key[(task, nm)]] if (task and (task, nm) in by_key)
                   else by_name.get(nm, []))
        if not matches:
            errors.append(f"'{key}': no such parameter")
        elif len(matches) > 1:
            tasks = sorted({m.get("task_name") for m in matches})
            errors.append(f"'{key}': ambiguous across tasks {tasks}; use 'task.param'")
        else:
            resolved.append((matches[0], val))
    if errors:
        return "Refused (nothing written):\n  " + "\n  ".join(errors)

    def coerce(entry, val):
        ev = entry.get("value")
        if isinstance(val, bool):
            return "1" if val else "0"
        if isinstance(ev, str) and isinstance(val, (int, float)):
            return str(val)
        return val

    subs: dict = {}
    for e, val in resolved:
        sid = e["subwagon_id"]
        sval = coerce(e, val)
        blk = subs.setdefault(sid, {"task": {}, "configuration": {}, "id": str(sid)})
        for t in subwagon_tasks.get(sid, set()):
            blk["task"].setdefault(t, {"configuration": {}})
        nm, tn = e["name"], e["task_name"]
        blk["task"][tn]["configuration"][nm] = {
            "id": e.get("id"), "name": nm, "value": sval, "help": e.get("help"),
            "labels_rows": e.get("labels_rows"), "labels_cols": e.get("labels_cols"),
            "type": e.get("type"), "kind": e.get("kind"), "conf": e.get("conf"),
        }
        blk["configuration"][nm] = {
            "task_name": tn, "value": sval, "type": e.get("type"),
            "labels_rows": e.get("labels_rows"), "labels_cols": e.get("labels_cols"),
            "kind": e.get("kind"), "help": e.get("help"), "id": e.get("id"),
        }
    payload = {str(sid): blk for sid, blk in subs.items()}
    try:
        resp = await _post_form("analysis/wagon/update-subwagon-configuration.jsp",
                                {"subwagons": json.dumps(payload)})
    except Exception as e:
        return f"Config update of wagon {wagon_id} failed ({e})."
    changed = ", ".join(f"{e['task_name']}.{e['name']}={coerce(e, v)}" for e, v in resolved)
    return (f"Updated wagon {wagon_id} in analysis {ALLOWED_ANALYSIS}: {changed}.\n"
            f"Server response: {resp.strip()[:300]}")


@mcp.tool()
async def sync_wagon(wagon_id: int) -> str:
    """Re-synchronise a wagon's configuration against its workflow (analysis 50446).

    WRITE operation. Refuses unless the wagon belongs to analysis 50446. Inert
    unless the server was started with HYPERLOOP_ALLOW_WRITE=1.

    A wagon's editable parameter list is a set of server-side rows created when the
    wagon is made; it is NOT re-derived when a newer package adds options. So a task
    that gains a configurable (e.g. a new CCDB column registering "ccdb:fXxx") stays
    unconfigurable on existing wagons, and cloning does not help because a clone
    copies the rows. This is the UI's "sync" action: it re-reads the workflow and
    adds the missing parameters. Run it after a wagon's task gains options, then
    set them with set_wagon_config.

    Also syncs derived-data settings, mirroring what the UI does in one step.
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the server with "
                f"HYPERLOOP_ALLOW_WRITE=1 (locked to analysis {ALLOWED_ANALYSIS}).")
    if not await _wagon_in_allowed(wagon_id):
        return (f"Refused: wagon {wagon_id} is not in analysis {ALLOWED_ANALYSIS} "
                "(or could not be verified). Writes are restricted to that analysis.")
    try:
        w = await _get("analysis/wagon/wagon.jsp",
                       {"wagon_id": int(wagon_id), "referenceTime": 0})
    except Exception as e:
        return f"Could not read wagon {wagon_id} ({e})."
    wf = w.get("work_flow_name", "") if isinstance(w, dict) else ""
    if not wf:
        return f"Refused: could not determine the workflow name of wagon {wagon_id}."

    def _count_params(conf) -> int:
        entries = conf.get("subwagons_conf", []) if isinstance(conf, dict) else []
        return len(entries)

    before = 0
    try:
        before = _count_params(await _get("analysis/wagon/get-subwagons-configuration.jsp",
                                          {"lists": "subwagons_configuration",
                                           "wagon_id": int(wagon_id), "referenceTime": 0}))
    except Exception:
        pass
    params = {"wagon_id": int(wagon_id), "work_flow_name": wf}
    try:
        resp = await _get_text("analysis/wagon/sync-wagon.jsp", params)
        resp_dd = await _get_text("analysis/wagon/sync-wagon-derived-data.jsp", params)
    except Exception as e:
        return f"Sync of wagon {wagon_id} failed ({e})."
    # The UI treats -1 from either call as failure.
    if resp.strip() == "-1" or resp_dd.strip() == "-1":
        return (f"Hyperloop reported a sync failure for wagon {wagon_id} "
                f"(workflow '{wf}'): sync={resp.strip()[:80]} "
                f"derived-data={resp_dd.strip()[:80]}")
    after = before
    try:
        after = _count_params(await _get("analysis/wagon/get-subwagons-configuration.jsp",
                                         {"lists": "subwagons_configuration",
                                          "wagon_id": int(wagon_id), "referenceTime": 0}))
    except Exception:
        pass
    return (f"Synced wagon {wagon_id} ('{w.get('name')}') against workflow '{wf}'. "
            f"Parameters: {before} -> {after}. Inspect with wagon_config({wagon_id}).")


@mcp.tool()
async def create_wagon(name: str, work_flow_name: str, package_tag: str) -> str:
    """Create a NEW wagon in the O2 Development analysis (50446) from a workflow.

    WRITE operation. HARD-LOCKED to analysis 50446, like clone_wagon: the
    destination is baked in and there is no analysis argument. Inert unless the
    server was started with HYPERLOOP_ALLOW_WRITE=1.

    Unlike clone_wagon, this derives the configuration from `package_tag`, so the
    wagon gets the options the workflow has in THAT package. Use it when a clone
    would inherit a stale parameter list (see sync_wagon for fixing an existing
    wagon instead). `package_tag` is a full tag, e.g. "daily-20260922-0000-1".

    The name is always prefixed with 'Test'; you may pass it with or without.
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the server with "
                f"HYPERLOOP_ALLOW_WRITE=1 (locked to analysis {ALLOWED_ANALYSIS}).")
    if not name or not work_flow_name or not package_tag:
        return "Refused: name, work_flow_name and package_tag are all required."
    full = name if name.startswith(WAGON_PREFIX) else WAGON_PREFIX + name
    params = {"name": full, "package_tag": package_tag,
              "work_flow_name": work_flow_name, "analysis_id": ALLOWED_ANALYSIS}
    try:
        resp = await _get_text("analysis/wagon/add-wagon.jsp", params)
    except Exception as e:
        return f"Wagon creation failed ({e})."
    if resp.strip() in ("-1", ""):
        return (f"Hyperloop refused to create '{full}' (workflow '{work_flow_name}', "
                f"package '{package_tag}'). Response: {resp.strip()[:200]}")
    found = ""
    try:
        back = await _get("analysis/wagons-by-analyses.jsp",
                          {"analysis_ids": ALLOWED_ANALYSIS})
        rows = back.get("wagons", []) if isinstance(back, dict) else []
        for r in rows:
            if r.get("name") == full:
                found = f" (confirmed as wagon {r.get('id') or r.get('wagon_id')})"
                break
    except Exception:
        pass
    return (f"Created wagon '{full}' in analysis {ALLOWED_ANALYSIS} from workflow "
            f"'{work_flow_name}' @ {package_tag}{found}.\n"
            f"Server response: {resp.strip()[:200]}")


@mcp.tool()
async def set_wagon_dependencies(wagon_id: int, dependency_wagon_ids: list) -> str:
    """Set the dependency wagons of a wagon in O2 Development (50446).

    WRITE operation. Refuses unless the target wagon is in analysis 50446, so it
    cannot modify wagons elsewhere. Inert unless the server was started with
    HYPERLOOP_ALLOW_WRITE=1 (or --allow-write).

    `dependency_wagon_ids` REPLACES the wagon's full dependency set (mirroring the
    UI). Pass the complete producer chain, e.g. [564, 3443, 9998]; pass [] to
    clear. The wagon's other fields (name, workflow, max sizes, slim flag) are
    read first and preserved, so only the dependency list changes. Verify with
    analysis_wagons(50446).
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the server with "
                f"HYPERLOOP_ALLOW_WRITE=1 (locked to analysis {ALLOWED_ANALYSIS}).")
    try:
        w = await _get("analysis/wagon/wagon.jsp",
                       {"wagon_id": int(wagon_id), "referenceTime": 0})
    except Exception as e:
        return f"Could not read wagon {wagon_id} ({e})."
    if not isinstance(w, dict) or w.get("analysis_id") != ALLOWED_ANALYSIS:
        return (f"Refused: wagon {wagon_id} is not in analysis {ALLOWED_ANALYSIS} "
                "(or could not be verified). Writes are restricted to that analysis.")
    try:
        deps = ",".join(str(int(x)) for x in (dependency_wagon_ids or []))
    except (TypeError, ValueError):
        return "Refused: dependency_wagon_ids must be a list of integer wagon ids."
    # Read-modify-write: preserve every other wagon field, change only dependencies.
    params = {
        "id": int(wagon_id),
        "name": w.get("name", ""),
        "work_flow_name": w.get("work_flow_name", ""),
        "dependencies": deps,
        "max_df_size": w.get("max_df_size", 100000000),
        "max_derived_file_size": w.get("max_derived_file_size", 0),
        "slim_ready": "true" if w.get("slim_ready") else "false",
    }
    try:
        resp = await _get_text("analysis/wagon/update-wagon.jsp", params)
    except Exception as e:
        return f"Dependency update of wagon {wagon_id} failed ({e})."
    now = ""
    try:
        w2 = await _get("analysis/wagon/wagon.jsp",
                        {"wagon_id": int(wagon_id), "referenceTime": 0})
        now = w2.get("dependencies", "") if isinstance(w2, dict) else ""
    except Exception:
        pass
    return (f"Set dependencies of wagon {wagon_id} ('{w.get('name')}') to "
            f"[{deps or '(none)'}] in analysis {ALLOWED_ANALYSIS}. "
            f"Now: [{now or '(none)'}].\nServer response: {resp.strip()[:200]}")


async def _resolve_dataset_id(dataset: str):
    """Resolve a dataset NAME (or numeric id) to its numeric id.
    Returns (id, None) on success or (None, error_message)."""
    s = str(dataset).strip()
    if s.isdigit():
        return int(s), None
    try:
        lst = await _get("dataset/list-dataset.jsp", {"lists": "dataset-list"})
    except Exception as e:
        return None, f"could not fetch the dataset list ({e})"
    items = lst if isinstance(lst, list) else []
    matches = [it for it in items if isinstance(it, dict) and it.get("name") == s]
    if not matches:
        return None, f"no dataset named '{s}' found"
    if len(matches) > 1:
        return None, f"'{s}' is ambiguous: ids {[m.get('id') for m in matches]}"
    return int(matches[0]["id"]), None


@mcp.tool()
async def subscribe_dataset(dataset: str) -> str:
    """Subscribe (enable) a dataset to the O2 Development analysis (50446).

    WRITE operation. HARD-LOCKED to analysis 50446 — there is no analysis
    argument, so it can only ever subscribe a dataset to O2 Development. Inert
    unless the server was started with HYPERLOOP_ALLOW_WRITE=1 (or --allow-write).

    `dataset` is the dataset NAME (e.g. "LHC26ac_pass1_Thin_small") or its numeric
    id; names are resolved via the dataset list. Returns a read-back confirmation
    that 50446 now appears among the dataset's subscribed analyses.
    """
    if not ALLOW_WRITE:
        return ("Refused: writes are disabled. Start the server with "
                f"HYPERLOOP_ALLOW_WRITE=1 (locked to analysis {ALLOWED_ANALYSIS}).")
    dsid, err = await _resolve_dataset_id(dataset)
    if dsid is None:
        return f"Refused: {err}."
    try:
        resp = await _get_text("analysis/enable-dataset.jsp",
                               {"dataset_id": dsid, "analysis_id": ALLOWED_ANALYSIS})
    except Exception as e:
        return f"Subscribing dataset '{dataset}' (id {dsid}) failed ({e})."
    # Read-back: confirm analysis 50446 is now among the dataset's analyses.
    subscribed = False
    try:
        lst = await _get("dataset/list-dataset.jsp",
                         {"lists": "dataset-analysis", "dataset_id": dsid})
        if isinstance(lst, list):
            subscribed = any(isinstance(a, dict) and a.get("id") == ALLOWED_ANALYSIS
                             for a in lst)
    except Exception:
        pass
    status = (f"confirmed subscribed to analysis {ALLOWED_ANALYSIS}" if subscribed
              else "NOT confirmed — check the dataset's analyses")
    return (f"Subscribed dataset '{dataset}' (id {dsid}) to analysis "
            f"{ALLOWED_ANALYSIS} ({status}).\nServer response: {resp.strip()[:200]}")


# Optional read-only tools over a local "gridstore" database of AliEn per-job data
# (gridstore_tools.py). They are registered only when that database exists
# ($HYPERLOOP_GRIDSTORE_DB, default ~/src/data/gridstore/grid.sqlite), so the
# server is unchanged for everybody else.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import gridstore_tools as _gridstore  # noqa: E402
    _gridstore.register(mcp)
except ImportError:
    pass


def main():
    import argparse
    global ALLOW_WRITE

    parser = argparse.ArgumentParser(description="AliHyperloop MCP server")
    parser.add_argument("--allow-write", action="store_true",
                        help=("Enable the wagon-write tools (clone/configure), "
                              f"hard-locked to analysis {ALLOWED_ANALYSIS}. "
                              "Off by default; HYPERLOOP_ALLOW_WRITE=1 also enables it."))
    args = parser.parse_args()

    if args.allow_write:
        ALLOW_WRITE = True

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
