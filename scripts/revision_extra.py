"""Additional studies of the revision (each writes results/adaptive3/<name>.json).

    python scripts/revision_extra.py star      # star-of-paths with budget contention against the exact optimum
    python scripts/revision_extra.py trees     # tree networks: spread against the certified lower bound
    python scripts/revision_extra.py benders   # one-shot sample-average optimum by decomposition vs heuristics and DEFER
    python scripts/revision_extra.py sigsize   # source-integrated sampling with up to 262,144 targets
    python scripts/revision_extra.py scaling   # time and memory (run on an otherwise idle machine)
"""
import hashlib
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

OUT = os.path.join(ROOT, "results", "adaptive3")


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(rows, f, indent=1)


def _cell(a):
    """One cell, kept on disk so that an interrupted study resumes where it stopped."""
    fn, c = a
    f = os.path.join(OUT, ".partial", "extra", fn.__name__ + "_" + hashlib.md5(json.dumps(c).encode()).hexdigest()[:12] + ".json")
    if not os.path.exists(f):
        r = fn(c)
        with open(f + ".tmp", "w") as h:
            json.dump(r, h)
        os.replace(f + ".tmp", f)
    with open(f) as h:
        return json.load(h)


def run_cells(name, fn, cells):
    os.makedirs(os.path.join(OUT, ".partial", "extra"), exist_ok=True)
    with Pool(int(os.environ.get("JOBS", 4))) as po:
        save(name, po.map(_cell, [(fn, c) for c in cells], chunksize=1))


def emin(n, p, b):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) * min(k, b) for k in range(n + 1))


def star_cell(a):
    D, p, L, b, reps, theta = a
    g = instance(D, L, p)
    s = np.array([0])
    heads = np.array([1 + i * (L + 1) for i in range(D)])
    tot = {"nopush": 1, "defer": 2, "deferI": 7, "kR": 5}
    X = {k: np.zeros(reps) for k in tot}
    none = np.zeros(reps)
    for r in range(reps):
        live = np.random.default_rng([D, L, b, int(1000 * p), r]).random(len(g.indices)) < g.weights
        none[r] = live[g.indptr[0]: g.indptr[1]].sum() * (L + 1)
        for k, pol in tot.items():
            X[k][r] = E.episode(g.indptr, g.indices, g.weights, live, s, b, pol, heads[:b], 2 * theta if pol in (1, 2, 3) else theta, np.uint64(r + 1), k_per_round=1, classes=8, theta0=1000 if pol == 5 else 0)[0]  # k-R: 1000 samples in round 0, then 800
    exact = [k * p * (L + 1) + L * emin(D - k, p, b - k) for k in range(b + 1)]
    row = dict(Delta=D, p=p, L=L, b=b, reps=reps, theta=theta, one_shot=b * p * (L + 1), wait=exact[0], optimum=max(exact), k_opt=int(np.argmax(exact)))
    for k in tot:
        d = none - X[k]
        row[k], row[k + "_se"] = float(D * p * (L + 1) - X[k].mean()), float(X[k].std(ddof=1) / reps ** 0.5)
    return row


def star():
    cells = [(D, p, L, b, 1000, 200) for D in (2, 4, 8, 16) for p in (0.05, 0.1, 0.2, 0.4) for L in (1, 5, 30) for b in (1, 2, 4, 8) if b <= D]
    run_cells("star", star_cell, cells)


TOL = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def startol_cell(a):
    """Tolerance rule with its original scaling on the stars, on the realizations of ``star``."""
    D, p, L, b, reps, theta = a
    g = instance(D, L, p)
    s = np.array([0])
    X = np.zeros((len(TOL), reps))
    for r in range(reps):
        live = np.random.default_rng([D, L, b, int(1000 * p), r]).random(len(g.indices)) < g.weights
        for k, al in enumerate(TOL):
            X[k, r] = E.episode(g.indptr, g.indices, g.weights, live, s, b, 8, s[:0], theta, np.uint64(r + 1), k_per_round=0, alpha=al * g.n)[0]
    x = D * p * (L + 1) - X.mean(1)
    return dict(Delta=D, p=p, L=L, b=b, **{f"a{al}": float(v) for al, v in zip(TOL, x)}, **{f"a{al}_se": float(v) for al, v in zip(TOL, X.std(1, ddof=1) / reps ** 0.5)})


def startol():
    cells = [(D, p, L, b, 1000, 800) for D in (2, 4, 8, 16) for p in (0.05, 0.1, 0.2, 0.4) for L in (1, 5, 30) for b in (1, 2, 4, 8) if b <= D]
    run_cells("startol", startol_cell, cells)


def benders_cell(a):
    from trace_e.adaptive.benders import solve
    net, r0, ns, b, i, theta, draws, tl = a
    cfg = {**bench.DEFAULTS, "network": net, "prob": "const", "r0": r0, "n_seeds": ns, "seed": 20270223}
    g, p = bench.setup(cfg)
    rng = np.random.default_rng([20270223, bench._G["cell"], i])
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
    test = {"none": (0, []), "ag": (0, ag), "gr": (0, gr), "benders": (0, opt), "nopush": (1, ag), "deferI": (7, ag), "nopush_benders": (1, opt), "deferI_benders": (7, opt)}
    res = {k: [] for k in test}
    tt = 0.0
    for d in range(draws):
        live = rng.random(len(p)) < p
        for k, (pol, B) in test.items():
            t = time.perf_counter()
            res[k].append(E.episode(g.indptr, g.indices, p, live, F, b, pol, np.array(B, dtype=np.int64), 2 * theta if pol in (1, 2, 3) else theta, np.uint64((int(key) + d + 1) % 2 ** 62), classes=8)[0])
            tt += (time.perf_counter() - t) * (k == "deferI")
    out.update({"test_" + k: float(np.mean(v)) for k, v in res.items()}, sec_deferI=tt / draws + t_ag)
    return out


def benders():
    nets = [("karate", 2), ("dolphin", 3), ("iceland", 3), ("highschool2013", 3), ("euroroad", 5), ("cagrqc", 5), ("powergrid", 5)]
    cells = [(n, r, ns, b, i, 100, 40, 60.0) for n, ns in nets for r in (0.8, 1.2) for b in (3, 6, 10) for i in range(20)]
    run_cells("benders", benders_cell, cells)


def tree_graph(kind, n, seed):
    import networkx as nx
    from trace_e.graphs import load_network, to_csr
    if kind == "recursive":
        G = nx.Graph([(i, int(np.random.default_rng([seed, i]).integers(i))) for i in range(1, n)])
    elif kind == "preferential":
        G = nx.barabasi_albert_graph(n, 1, seed=seed)
    else:  # random spanning tree of an empirical network (largest component), as in a radially operated grid
        H = nx.Graph(load_network(kind))
        H = nx.convert_node_labels_to_integers(H.subgraph(max(nx.connected_components(H), key=len)))
        r = np.random.default_rng(seed)
        nx.set_edge_attributes(H, {e: float(r.random()) for e in H.edges}, "w")
        G = nx.minimum_spanning_tree(H, weight="w")
    return to_csr(G)


def tree_cell(a):
    """One seed vertex on a tree: every policy against max over prices of (price potential - price * budget)."""
    kind, p0, b, i, draws = a
    g = tree_graph(kind, 2000, i)
    g.weights[:] = p0
    rng = np.random.default_rng([20270223, i, b, int(100 * p0)])
    deg = np.diff(g.indptr)
    s = np.array([int(rng.choice(np.flatnonzero(deg >= 3)))])
    forb = np.zeros(g.n, bool)
    forb[s] = True
    rev = E.revmap(g.indptr, g.indices)
    phi = {}
    for lam in np.r_[0.0, 0.25 * 1.15 ** np.arange(60)]:
        if lam > g.n:
            break
        H = np.zeros(g.n)
        if lam > 0:
            E.price_index(g.indptr, g.indices, g.weights, rev, forb, lam, 100000, H)
        nb = np.arange(g.indptr[s[0]], g.indptr[s[0] + 1])
        phi[lam] = float(sum(min(lam, g.weights[e] * (1 + H[g.indices[e]])) for e in nb))  # Gauss-Seidel from 0 approaches the fixed point from below
    bound = max(0.0, max(v - lam * b for lam, v in phi.items()))
    key = np.uint64(int(rng.integers(1, 2 ** 62)))
    S = E.build_samples(g.indptr, g.indices, g.weights, s, forb, key, 1000)
    ag = E.greedy(g.n, s, S, b, -1.0)[0]
    gr = E.greedy_replace(g.indptr, g.indices, s, S, b)
    sig = E.source_integrated_greedy(g.indptr, g.indices, g.weights, rev, s, forb, key, 16384, b)
    z = np.zeros(g.n)
    ev = {k: E.evaluate(g.indptr, g.indices, g.weights, s, forb, key + np.uint64(1), 1000, 0, P, z, 0.0, b).mean() for k, P in (("ag", ag), ("gr", gr), ("sig", sig))}
    best = {"ag": ag, "gr": gr, "sig": sig}[min(ev, key=ev.get)]
    out = {k: 0.0 for k in ("none", "sig", "best1", "kR", "nopush", "deferI")}
    for d in range(draws):
        live = rng.random(len(g.indices)) < g.weights
        for k, pol, P in (("none", 0, sig[:0]), ("sig", 0, sig), ("best1", 0, best), ("kR", 5, sig[:0]), ("nopush", 1, best), ("deferI", 7, best)):
            out[k] += E.episode(g.indptr, g.indices, g.weights, live, s, b, pol, P, 400 if pol in (1, 2, 3) else 200, np.uint64((int(key) + 7 * d + 3) % 2 ** 62), classes=8,
                                k_per_round=int(np.ceil(b / 3)) if pol == 5 else 1, theta0=1000 if pol == 5 else 0)[0] / draws  # one-shot plans act in round 0
    return dict(kind=kind, p=p0, b=b, inst=i, bound=bound, **out)


def trees():
    cells = [(k, p, b, i, 40) for k in ("recursive", "preferential", "powergrid", "euroroad") for p in (0.5, 0.7, 0.9) for b in (1, 3, 5) for i in range(50)]
    run_cells("trees", tree_cell, cells)


SIZES = (4096, 16384, 65536, 262144)


def sigsize_cell(a):
    """One seed set: SIG plans from an increasing number of targets, and AG, on common evaluation samples."""
    net, i, r0, b = a
    cfg = {**bench.DEFAULTS, "network": net, "prob": "const", "r0": r0, "n_seeds": 10, "seed": 20270224}
    g, p = bench.setup(cfg)
    rng = np.random.default_rng([20270224, bench._G["cell"], i])
    F = np.sort(rng.choice(np.flatnonzero(np.diff(g.indptr) > 0), 10, replace=False)).astype(np.int64)
    forb = np.zeros(g.n, bool)
    forb[F] = True
    key = np.uint64(int(rng.integers(1, 2 ** 62)))
    plans = {f"sig{k}": E.source_integrated_greedy(g.indptr, g.indices, p, bench._G["rev"], F, forb, key + np.uint64(k), k, b) for k in SIZES}
    plans["ag"] = E.greedy(g.n, F, E.build_samples(g.indptr, g.indices, p, F, forb, key, 1000), b, -1.0)[0]
    plans["none"] = np.zeros(0, np.int64)
    ev = {k: float(E.evaluate(g.indptr, g.indices, p, F, forb, key + np.uint64(1), 4000, 0, P, np.zeros(g.n), 0.0, b).mean()) for k, P in plans.items()}
    return dict(network=net, inst=i, r0=r0, b=b, **ev)


def sigsize():
    cells = [(n, i, 1.5, 20) for n in ("powergrid", "euroroad", "cagrqc", "lastfmasia", "gnutella08") for i in range(60)]
    run_cells("sigsize", sigsize_cell, cells)


def _mem(key):
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith(key))


def scale_one(a):
    """Runs in its own process so that the peak resident memory belongs to one configuration."""
    import ctypes
    import gc
    net, r0, b, theta, ns = a
    cfg = {**bench.DEFAULTS, "network": net, "prob": "const", "r0": r0, "n_seeds": ns, "seed": 5}
    g, p = bench.setup(cfg)
    warm = instance(3, 2, 0.3)
    for pol in (0, 1, 7):  # compile before measuring
        E.episode(warm.indptr, warm.indices, warm.weights, np.ones(len(warm.indices), bool), np.array([0]), 1, pol, np.array([1]), 5, np.uint64(1))
    w = np.array([False, True] + [False] * (len(warm.indptr) - 3))
    S = E.build_samples(warm.indptr, warm.indices, warm.weights, np.array([0]), w, np.uint64(1), 5)
    E.greedy(len(w), np.array([0]), S, 1, -1.0), E.greedy_replace(warm.indptr, warm.indices, np.array([0]), S, 1)
    E.source_integrated_greedy(warm.indptr, warm.indices, warm.weights, E.revmap(warm.indptr, warm.indices), np.array([0]), w, np.uint64(1), 5, 1)
    gc.collect()  # memory freed after reading the network must not hide what the algorithms use
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # reset the peak to the current resident size
    base = _mem("VmRSS")
    T = {"ag": [], "gr": [], "sig": [], "start": [], "nopush": [], "deferI": []}
    rounds, reach, spread = [], [], []
    for i in range(5):
        rng = np.random.default_rng([5, i])
        F = np.sort(rng.choice(np.flatnonzero(np.diff(g.indptr) > 0), ns, replace=False)).astype(np.int64)
        forb = np.zeros(g.n, bool)
        forb[F] = True
        t = time.perf_counter()
        S = E.build_samples(g.indptr, g.indices, p, F, forb, np.uint64(i + 1), 5 * theta)
        t_s = time.perf_counter() - t
        t = time.perf_counter()
        ag, _, _, r = E.greedy(g.n, F, S, b, -1.0)
        t_ag = time.perf_counter() - t + t_s
        t = time.perf_counter()
        E.greedy_replace(g.indptr, g.indices, F, S, b)
        t_gr = time.perf_counter() - t + t_s
        t = time.perf_counter()
        E.source_integrated_greedy(g.indptr, g.indices, p, bench._G["rev"], F, forb, np.uint64(i + 2), 16384, b)
        t_sig = time.perf_counter() - t
        reach.append(r)
        t0 = t_ag + t_gr - t_s + t_sig  # the start plan of DEFER needs all three
        for k, x in (("ag", t_ag), ("gr", t_gr), ("sig", t_sig), ("start", t0)):
            T[k].append(x)
        live = rng.random(len(p)) < p
        for k, pol in (("nopush", 1), ("deferI", 7)):
            t = time.perf_counter()
            res = E.episode(g.indptr, g.indices, p, live, F, b, pol, ag, 2 * theta if pol in (1, 2, 3) else theta, np.uint64(i + 9), classes=8)
            T[k].append(time.perf_counter() - t)  # adaptive part only
        rounds.append(res[2])
        spread.append(res[0])
    peak = _mem("VmHWM")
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
        except subprocess.TimeoutExpired as e:  # any other failure, e.g. a network that was not downloaded, stops the study
            rows.append(dict(network=c[0], r0=c[1], b=c[2], theta=c[3], error=type(e).__name__))
        print(rows[-1], flush=True)
        save("scaling", rows)


if __name__ == "__main__":
    if sys.argv[1] == "scale-one":
        print(json.dumps(scale_one(json.loads(sys.argv[2]))))
    else:
        {"star": star, "startol": startol, "trees": trees, "benders": benders, "sigsize": sigsize, "scaling": scaling}[sys.argv[1]]()
