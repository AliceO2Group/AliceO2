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
"""Tests of dpl-tune on a synthetic reconstruction, without running O2: python3 -m unittest"""
import unittest

import dpl_tune as dt

GiB = dt.GiB
TAU = 10.0  # s/TF: the TF rate limit of 2 binds
# name: (inputs, outputs, lanes, wall s/TF, CPU s/TF, memory GiB per lane); per-TF times, over all lanes
DEVICES = {
    "ctf-reader": (["ENUM"], ["CTF"], 1, 9.9, 0.1, 0.5),  # waits for the rate limit in its callback
    "decoder": (["CTF"], ["DIG"], 1, 1.0, 1.0, 0.5),
    "gpu-reconstruction": (["DIG"], ["TPC"], 1, 0.5, 0.5, 16),  # fixed memory pool
    "tracker": (["DIG"], ["ITS"], 4, 3.0, 12.0, 1),  # multithreaded: CPU >> wall
    "matcher": (["TPC", "ITS"], ["ITSTPC"], 1, 4.0, 4.0, 1),
    "tof-matcher": (["ITSTPC"], ["TOF"], 1, 3.5, 3.5, 1),
    "writer": (["TOF"], [], 1, 0.1, 0.1, 0.1),
}


def spec(desc):
    return {"binding": desc.lower(), "origin": "TST", "description": desc, "subspec": 0, "lifetime": 5 if desc == "ENUM" else 0}


def topology(limit):
    args = ["--timeframes-rate-limit", str(limit), "--shm-segment-size", str(8 * GiB)]
    return {"workflow": [{"name": n, "inputs": [spec(i) for i in d[0]], "outputs": [spec(o) for o in d[1]],
                          "maxInputTimeslices": d[2]} for n, d in DEVICES.items()],
            "metadata": [{"name": n, "executable": "o2-test", "cmdLineArgs": list(args)} for n in DEVICES],
            "command": "o2-test -b " + " ".join(args)}


def metrics(ntf=50, kept_from=30):
    """performanceMetrics.json of a run at TAU s/TF, sampled every TAU s.  As from an O2 without the rate
    limiting metrics: the driver kept total-timeframes-consumed only from kept_from TFs on, and
    total-timeframes-in-flight (read - consumed) is negative since no AOD reader counts the TFs read."""
    t0 = 1_000_000_000_000
    ts = [t0 + int(i * TAU * 1000) for i in range(ntf + 1)]

    def m(vals):
        return [{"timestamp": str(t), "value": str(v)} for t, v in vals]
    pm = {"driver": {"total-timeframes-consumed": m([(t, i) for i, t in enumerate(ts) if i >= kept_from]),
                     "total-timeframes-read": m([(t, 0) for t in ts]),
                     "total-timeframes-in-flight": m([(t, -i) for i, t in enumerate(ts) if i >= kept_from])}}
    for n, (_, _, lanes, wall, cpu, mem) in DEVICES.items():
        for lane in range(lanes):
            pm[f"{n}_t{lane}" if lanes > 1 else n] = {
                "total_wall_time_ms": m([(t, i * wall / lanes * 1000) for i, t in enumerate(ts)]),
                "cpuUsedAbsolute": m([(t, cpu / lanes * 1e6 * (i > 0)) for i, t in enumerate(ts)]),
                "proportionalSetSize": m([(ts[-1], mem * GiB / 1024)])}
    return pm


def run(limit=2, budget=32):
    topo = topology(limit)
    _, dargs = dt.driver_stage(topo)
    an = dt.analyse(metrics())
    return an, dt.tune(an, topo, dargs, "reconstruction", budget * GiB, 16)


class InferredRateLimit(unittest.TestCase):
    def test_inflight_unknown(self):
        an = dt.analyse(metrics())
        self.assertIsNone(an["inflight_max"])  # negative read - consumed: unknown, not 0
        self.assertIn("inflight_invalid", an)
        self.assertAlmostEqual(an["window_s"] / an["tf_in_window"], TAU)  # counter kept from 30 TFs on

    def test_critical_path(self):
        cp, chain = dt.critical_path(topology(2), {n: d[3] for n, d in DEVICES.items()})
        self.assertAlmostEqual(cp, 9.9 + 1.0 + 3.0 + 4.0 + 3.5 + 0.1)
        self.assertEqual(chain, ["ctf-reader", "decoder", "tracker", "matcher", "tof-matcher", "writer"])

    def test_raise_limit(self):
        an, (knobs, why, notes, pred) = run(budget=32)
        self.assertEqual(pred["bottleneck"], "matcher")  # not the source waiting in its callback
        # 23.6 GiB measured (16 GiB of it the fixed GPU pool, counted once) + 4 GiB per TF (8 GiB segment / 2 TFs)
        self.assertEqual(knobs["global"]["--timeframes-rate-limit"], 3)
        self.assertEqual(knobs["pipeline"], {})  # the latency, not a device, is still the limit
        self.assertAlmostEqual(pred["tau_pred_s"], 2 * TAU / 3)
        self.assertTrue(any("inferred to bind" in n for n in notes))

    def test_pipeline_after_limit(self):
        an, (knobs, why, notes, pred) = run(budget=64)
        self.assertEqual(set(knobs["pipeline"]), {"matcher", "tof-matcher"})  # within 1.3x: together
        self.assertNotIn("tracker", knobs["pipeline"])  # 4 lanes, idle
        self.assertGreater(knobs["global"]["--timeframes-rate-limit"], 3)

    def test_over_budget(self):
        an, (knobs, why, notes, pred) = run(budget=24)
        self.assertEqual(why, [])
        self.assertTrue(any("no TF more fits" in n for n in notes))

    def test_not_binding(self):
        an, (knobs, why, notes, pred) = run(limit=8, budget=64)
        self.assertEqual(why, [])
        self.assertTrue(any("inferred to not bind" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
