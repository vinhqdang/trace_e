"""Run a suite of the revised study; finished cells are skipped, so an interrupted run can be resumed.

    python scripts/run_revision_suite.py main synthetic robustness sensitivity [--jobs 4]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from trace_e.adaptive import bench, suites

ap = argparse.ArgumentParser()
ap.add_argument("suites", nargs="+", choices=list(suites.SUITES))
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--pilot", action="store_true", help="8 instances, 1 draw, separate seed and output folder (timing only)")
a = ap.parse_args()
if a.pilot:
    bench.OUT = os.path.join(os.environ.get("TMPDIR", "/tmp"), "adaptive_pilot")
for s in a.suites:
    cells = suites.SUITES[s]()
    for i, c in enumerate(cells):
        if a.pilot:
            c = dict(c, instances=8, draws=1, seed=7)
        t = time.time()
        p = bench.run_cell(c, s, a.jobs)
        print(f"[{s} {i + 1}/{len(cells)}] {time.time() - t:.0f}s {os.path.basename(p)}", flush=True)
