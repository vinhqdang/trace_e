"""Additional studies of the revision (each writes results/adaptive2/<name>.json).

    python scripts/revision_extra.py star      # star-of-paths with budget contention against the exact optimum
    python scripts/revision_extra.py benders   # one-shot sample-average optimum by decomposition vs heuristics and DEFER
    python scripts/revision_extra.py scaling   # time and memory (run on an otherwise idle machine)
"""
import json
import os
import subprocess
import sys
import time
from math import comb
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np

from scripts.adaptivity_gap import instance
from trace_e.adaptive import bench, engine as E

OUT = os.path.join(ROOT, "results", "adaptive2")


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(rows, f, indent=1)


def emin(n, p, b):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) * min(k, b) for k in range(n + 1))


def star_cell(a):
    D, p, L, b, reps, theta = a
    g = instance(D, L, p)
    s = np.array([0])
    heads = np.array([1 + i * (L + 1) for i in range(D)])
    tot = {"nopush": 1, "defer": 2, "deferB": 3, "kR": 5}
    X = {k: np.zeros(reps) for k in tot}
    none = np.zeros(reps)
    for r in range(reps):
        live = np.random.default_rng([D, L, b, int(1000 * p), r]).random(len(g.indices)) < g.weights
        none[r] = live[g.indptr[0]: g.indptr[1]].sum() * (L + 1)
        for k, pol in tot.items():
            X[k][r] = E.episode(g.indptr, g.indices, g.weights, live, s, b, pol, heads[:b], theta, np.uint64(r + 1), k_per_round=1)[0]
    exact = [k * p * (L + 1) + L * emin(D - k, p, b - k) for k in range(b + 1)]
    row = dict(Delta=D, p=p, L=L, b=b, reps=reps, theta=theta, one_shot=b * p * (L + 1), wait=exact[0], optimum=max(exact), k_opt=int(np.argmax(exact)))
    for k in tot:
        d = none - X[k]
        row[k], row[k + "_se"] = float(D * p * (L + 1) - X[k].mean()), float(X[k].std(ddof=1) / reps ** 0.5)
    return row


def star():
    cells = [(D, p, L, b, 1000, 200) for D in (2, 4, 8, 16) for p in (0.05, 0.1, 0.2, 0.4) for L in (1, 5, 30) for b in (1, 2, 4, 8) if b <= D]
    with Pool(int(os.environ.get("JOBS", 4))) as po:
        save("star", po.map(star_cell, cells, chunksize=1))


def benders_cell(a):
    from trace_e.adaptive.benders import solve
    net, r0, ns, b, i, theta, draws, tl = a
    cfg = {**bench.DEFAULTS, "network": net, "prob": "const", "r0": r0, "n_seeds": ns, "seed": 20270112}
    g, p = bench.setup(cfg)
    rng = np.random.default_rng([20270112, bench._G["cell"], i])
    F = np.sort(rng.choice(np.flatnonzero(np.diff(g.indptr) > 0), ns, replace=False)).astype(np.int64)
    forb = np.zeros(g.n, bool)
    forb[F] = True
    key = np.uint64(int(rng.integers(1, 2 ** 62)))
    t = time.perf_counter()
    S = E.build_samples(g.indptr, g.indices, p, F, forb, key, theta)
    ag = E.greedy(g.n, F, S, b, -1.0)[0]
    t_ag = time.perf_counter() - t
    gr = E.greedy_replace(g.indptr, g.indices, F, S, b)
    ev = lambda B: float(E.evaluate(g.indptr, g.indices, p, F, forb, key, theta, 0, np.array(B, dtype=np.int64), np.zeros(g.n), 0.0, b).mean())
    opt, val, lb, it, sec, ok = solve(g, p, F, b, theta, key, tl)
    out = dict(network=net, r0=r0, n_seeds=ns, b=b, inst=i, theta=theta, saa_none=ev([]), saa_ag=ev(ag), saa_gr=ev(gr), saa_opt=val, lb=lb, iters=it,
               sec=sec, optimal=bool(ok), sec_ag=t_ag)
    test = {"none": (0, []), "ag": (0, ag), "gr": (0, gr), "benders": (0, opt), "nopush": (1, ag), "deferB": (3, ag), "nopush_benders": (1, opt), "deferB_benders": (3, opt)}
    res = {k: [] for k in test}
    tt = 0.0
    for d in range(draws):
        live = rng.random(len(p)) < p
        for k, (pol, B) in test.items():
            t = time.perf_counter()
            res[k].append(E.episode(g.indptr, g.indices, p, live, F, b, pol, np.array(B, dtype=np.int64), theta, np.uint64((int(key) + d + 1) % 2 ** 62))[0])
            tt += (time.perf_counter() - t) * (k == "deferB")
    out.update({"test_" + k: float(np.mean(v)) for k, v in res.items()}, sec_deferB=tt / draws + t_ag)
    return out


def benders():
    nets = [("karate", 2), ("dolphin", 3), ("iceland", 3), ("highschool2013", 3), ("euroroad", 5), ("cagrqc", 5), ("powergrid", 5)]
    cells = [(n, r, ns, b, i, 100, 40, 60.0) for n, ns in nets for r in (0.8, 1.2) for b in (3, 6, 10) for i in range(20)]
    with Pool(int(os.environ.get("JOBS", 4))) as po:
        save("benders", po.map(benders_cell, cells, chunksize=1))


def scale_one(a):
    """Runs in its own process so that the peak resident memory belongs to one configuration."""
    import resource
    net, r0, b, theta, ns = a
    cfg = {**bench.DEFAULTS, "network": net, "prob": "const", "r0": r0, "n_seeds": ns, "seed": 5}
    g, p = bench.setup(cfg)
    warm = instance(3, 2, 0.3)
    for pol in (0, 1, 3):  # compile before measuring
        E.episode(warm.indptr, warm.indices, warm.weights, np.ones(len(warm.indices), bool), np.array([0]), 1, pol, np.array([1]), 5, np.uint64(1))
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    T = {"ag": [], "nopush": [], "deferB": []}
    rounds, reach, spread = [], [], []
    for i in range(5):
        rng = np.random.default_rng([5, i])
        F = np.sort(rng.choice(np.flatnonzero(np.diff(g.indptr) > 0), ns, replace=False)).astype(np.int64)
        forb = np.zeros(g.n, bool)
        forb[F] = True
        t = time.perf_counter()
        S = E.build_samples(g.indptr, g.indices, p, F, forb, np.uint64(i + 1), theta)
        ag, _, _, r = E.greedy(g.n, F, S, b, -1.0)
        t_ag = time.perf_counter() - t
        reach.append(r)
        T["ag"].append(t_ag)
        live = rng.random(len(p)) < p
        for k, pol in (("nopush", 1), ("deferB", 3)):
            t = time.perf_counter()
            res = E.episode(g.indptr, g.indices, p, live, F, b, pol, ag, theta, np.uint64(i + 9))
            T[k].append(time.perf_counter() - t + t_ag)
        rounds.append(res[2])
        spread.append(res[0])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(network=net, n=g.n, m=len(g.indices) // 2, r0=r0, b=b, theta=theta, reach=float(np.mean(reach)), rounds=float(np.mean(rounds)),
                spread=float(np.mean(spread)), mem_mb=(peak - base) / 1024, graph_mb=(g.indptr.nbytes + g.indices.nbytes + g.weights.nbytes) / 2 ** 20,
                **{"sec_" + k: float(np.mean(v)) for k, v in T.items()}, **{"max_" + k: float(np.max(v)) for k, v in T.items()})


def scaling():
    base = ("ws:10000:k=4:p=0.1", 1.0, 20, 200, 10)
    cells = [(f"ws:{n}:k=4:p=0.1", 1.0, 20, 200, 10) for n in (1000, 10000, 100000)] + [(f"ba:{n}:m=3", 1.0, 20, 200, 10) for n in (1000, 10000, 100000)]
    cells += [base[:3] + (t, 10) for t in (50, 100, 400, 800)] + [base[:2] + (b, 200, 10) for b in (5, 50, 100)]
    cells += [("cahepth", 1.0, 20, 200, 10), ("internetas", 1.0, 20, 200, 10), ("socepinions1", 1.0, 20, 200, 10), ("comdblp", 1.0, 20, 200, 10)]
    rows = []
    for c in cells:
        try:
            out = subprocess.run([sys.executable, os.path.abspath(__file__), "scale-one", json.dumps(c)], capture_output=True, text=True, check=True, timeout=1500).stdout
            rows.append(json.loads(out.strip().splitlines()[-1]))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            rows.append(dict(network=c[0], r0=c[1], b=c[2], theta=c[3], error=type(e).__name__, detail=str(getattr(e, "stderr", ""))[-300:]))
        print(rows[-1], flush=True)
        save("scaling", rows)


if __name__ == "__main__":
    if sys.argv[1] == "scale-one":
        print(json.dumps(scale_one(json.loads(sys.argv[2]))))
    else:
        {"star": star, "benders": benders, "scaling": scaling}[sys.argv[1]]()
