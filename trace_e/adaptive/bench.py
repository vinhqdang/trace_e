"""Benchmark runner of the revised study.

One run = one (network, probability model, world, sample size) cell. The independent unit is the *seed set*
(instance); each instance has its own one-shot plans and ``draws`` realized cascades shared by all policies
(common random numbers). Output: results/adaptive3/<suite>/<cell>.npz with arrays indexed
[policy, budget, instance, draw] plus the full configuration as JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

from ..graphs import CSRGraph, load_network, to_csr
from . import delayed as D
from . import engine as E

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "adaptive3")

DEFAULTS = dict(network="karate", prob="const", p=0.1, r0=None, n_seeds=10, seed_rule="random", budgets=[5, 10, 20],
                instances=40, draws=10, theta=200, theta0=2000, seed=20270222, net_seed=0,
                policies=["none", "ag", "gr", "sig", "best1", "nopush", "deferI"], theta_sig=16384,
                world={}, margin=1.0, lam_rule=0, delay=0, horizon=0, detect=1.0, theta_check=0, max_eq=20000)
METRICS = ["spread", "used", "rounds", "samples", "tests", "swaps", "bound", "bad", "regret", "thr", "time"]


def probabilities(g: CSRGraph, prob: str, p: float, r0, rng) -> np.ndarray:
    """True activation probability of every directed edge.

    const: p; wc: 1/degree(target); tri: uniform on {0.1, 0.01, 0.001}; het: Beta with mean p and shape
    concentration 2 (heterogeneous). With ``r0`` the constant p is set so that p*(<k^2>/<k> - 1) = r0.
    """
    m = len(g.indices)
    deg = np.diff(g.indptr).astype(float)
    if r0 is not None:
        p = min(1.0, r0 / max(1e-9, (deg ** 2).mean() / deg.mean() - 1))
    if prob == "const":
        return np.full(m, p)
    if prob == "wc":
        return 1.0 / np.maximum(1, deg[g.indices])
    if prob == "tri":
        return rng.choice([0.1, 0.01, 0.001], m)
    if prob == "het":
        return rng.beta(2 * p, 2 * (1 - p), m)
    raise ValueError(prob)


def realize(g, p_true, world, rng):
    """One realized cascade (boolean per directed edge) under the world's law."""
    m = len(p_true)
    kind = world.get("corr")
    if kind:  # Gaussian copula: edges sharing a source (or all edges) have latent correlation rho, marginals p_true
        rho = world["rho"]
        src = np.repeat(np.arange(g.n), np.diff(g.indptr))
        z = rng.standard_normal(g.n)[src] if kind == "source" else rng.standard_normal()
        return norm.cdf(np.sqrt(rho) * z + np.sqrt(1 - rho) * rng.standard_normal(m)) < p_true
    return rng.random(m) < p_true


def planner_probs(p_true, world, rng):
    """Probabilities given to every planner: exact, scaled, or with multiplicative log-normal errors per edge."""
    p = p_true * world.get("scale", 1.0)
    s = world.get("noise", 0.0)
    if s:
        p = p * np.exp(s * rng.standard_normal(len(p)) - s * s / 2)
    if world.get("mean_only"):
        p = np.full_like(p, p.mean())
    return np.clip(p, 0.0, 1.0)


def proximity(g, seeds, b):
    d = np.full(g.n, g.n + 1.0)
    d[seeds] = 0
    q = deque(int(s) for s in seeds)
    while q:
        u = q.popleft()
        for v in g.indices[g.indptr[u]: g.indptr[u + 1]]:
            if d[v] > g.n:
                d[v] = d[u] + 1
                q.append(int(v))
    deg = np.diff(g.indptr)
    key = d - deg / (deg.max() + 1.0)
    key[seeds] = np.inf
    return np.argsort(key, kind="stable")[:b].astype(np.int64)


def reachable(g, seeds):
    seen = np.zeros(g.n, bool)
    seen[seeds] = True
    todo = [int(s) for s in seeds]
    while todo:
        u = todo.pop()
        for v in g.indices[g.indptr[u]: g.indptr[u + 1]]:
            if not seen[v]:
                seen[v] = True
                todo.append(int(v))
    return int(seen.sum())


_G = {}


def _instance(job):
    cfg, i = job
    g, p_true, p_plan = _G["g"], _G["p"], _G["pp"]
    root = np.random.SeedSequence([cfg["seed"], _G["cell"], i])
    r_seed, r_real, r_plan = [np.random.default_rng(s) for s in root.spawn(3)]
    ns, W = cfg["n_seeds"], cfg["world"]
    pool = np.flatnonzero(np.diff(g.indptr) > 0)
    if cfg["seed_rule"] == "degree":
        pool = pool[np.argsort(-np.diff(g.indptr)[pool], kind="stable")[: max(ns, len(pool) // 20)]]
    seeds = np.sort(r_seed.choice(pool, ns, replace=False)).astype(np.int64)
    lives = [realize(g, p_true, W, r_real) for _ in range(cfg["draws"])]
    if W.get("fail"):  # structural failures: a fraction of vertices or edges is gone before the cascade starts
        for l in lives:
            if W.get("fail_kind", "node") == "edge":
                l &= r_real.random(len(l)) >= W["fail"]
            else:
                cand = np.setdiff1d(np.arange(g.n), seeds)
                k = int(W["fail"] * g.n)
                deg = np.diff(g.indptr)
                dead = cand[np.argsort(-deg[cand], kind="stable")[:k]] if W.get("target") else r_real.choice(cand, k, replace=False)
                x = np.zeros(g.n, bool)
                x[dead] = True
                l &= ~x[g.indices]
    forb = np.zeros(g.n, bool)
    forb[seeds] = True
    th, th0 = cfg["theta"], cfg["theta0"]
    key0 = np.uint64(int(r_plan.integers(1, 2 ** 62)))
    pol, bud = cfg["policies"], cfg["budgets"]
    R = np.zeros((len(pol), len(bud), cfg["draws"], len(METRICS)))
    S = E.build_samples(g.indptr, g.indices, p_plan, seeds, forb, key0, th0)
    t0 = time.perf_counter()
    ag_all, _, _, reach0 = E.greedy(g.n, seeds, S, max(bud), -1.0)
    t_ag = time.perf_counter() - t0
    ag_small = None
    if any(q.endswith("@small") for q in pol):  # start plan from theta samples only (protocol of the first version)
        ag_small = E.greedy(g.n, seeds, E.build_samples(g.indptr, g.indices, p_plan, seeds, forb, np.uint64(int(key0) + 5), th), max(bud), -1.0)[0]
    none = np.empty(0, np.int64)
    n_reach = reachable(g, seeds)
    first, most = {}, {}
    epkey = lambda d: np.uint64((int(key0) + 7919 * (d + 1)) % 2 ** 62)
    path = [E.tolerance_path(g.indptr, g.indices, p_plan, l, seeds, th, th0, epkey(d)) for d, l in enumerate(lives)] if any(q.startswith("aTo") for q in pol) else None

    def run(policy, plan, b, d, **kw):
        a = dict(margin=cfg["margin"], lam_rule=cfg["lam_rule"], delay=cfg["delay"], horizon=cfg["horizon"], detect=cfg["detect"],
                 theta_check=cfg["theta_check"], theta0=th0)
        a.update(kw)
        t = time.perf_counter()
        r = E.episode(g.indptr, g.indices, p_plan, lives[d], seeds, b, policy, plan, 2 * th if policy in (1, 2, 3) else th, epkey(d), **a)
        return np.array(list(r) + [time.perf_counter() - t], dtype=float)

    for j, b in enumerate(bud):
        ag = ag_all[:b]
        eq_n = 0
        plans, t_plan = {}, {}
        t = time.perf_counter()
        plans["ag"], t_plan["ag"] = ag, t_ag
        if {"best1", "gr"} & set(pol):
            t = time.perf_counter()
            plans["gr"] = E.greedy_replace(g.indptr, g.indices, seeds, S, b)
            t_plan["gr"] = time.perf_counter() - t
        if {"best1", "sig"} & set(pol):
            t = time.perf_counter()
            plans["sig"] = E.source_integrated_greedy(g.indptr, g.indices, p_plan, _G["rev"], seeds, forb, np.uint64(int(key0) + 21), cfg["theta_sig"], b)
            t_plan["sig"] = time.perf_counter() - t
        if "best1" in pol:  # the best one-shot plan on common fresh samples; also the standing plan every DEFER variant starts from
            t = time.perf_counter()
            z = np.zeros(g.n)
            est = {q: E.evaluate(g.indptr, g.indices, p_plan, seeds, forb, np.uint64(int(key0) + 22), th0, 0, plans[q], z, 0.0, b).mean() for q in ("ag", "gr", "sig")}
            plans["best1"] = plans[min(est, key=est.get)]
            t_plan["best1"] = time.perf_counter() - t + sum(t_plan.values())
        for k, name in enumerate(pol):
            if name in ("ag_eq", "gr_eq"):
                continue
            extra_t, extra_s = 0.0, 0
            base, _, arg = name.partition("@")
            start, from_best = plans.get("best1", ag), "best1" in plans and arg not in ("ag", "small")
            if arg == "ag":
                start, arg = ag, ""
            if arg == "small":
                start, arg = ag_small[:b], ""
            if base in ("proximity", "ag", "gr", "lsbm", "sig", "best1"):
                t = time.perf_counter()
                plan = proximity(g, seeds, b) if base == "proximity" else E.lsbm(g.n, seeds, S, b) if base == "lsbm" else plans[base]
                extra_t = t_plan.get(base, time.perf_counter() - t)
                extra_s = {"proximity": 0, "sig": cfg["theta_sig"], "best1": 2 * th0 + cfg["theta_sig"]}.get(base, th0)
            for d in range(cfg["draws"]):
                kw = {}
                if base == "none":
                    r = run(0, none, 0, d)
                elif base in ("proximity", "ag", "gr", "lsbm", "sig", "best1"):
                    r = run(0, plan, b, d)
                elif base in ("agd", "best1d", "deferd"):  # planning with the delay known to the controller
                    if "agd" not in plans:
                        ell, eff = cfg["delay"], np.full(g.n, D.NEVER)
                        a = (g.indptr, g.indices, p_plan, seeds, forb, eff, ell)
                        t = time.perf_counter()
                        plans["agd"] = D.plan_greedy(*a, np.uint64(int(key0) + 31), th0, b)
                        cand = ("ag", "gr", "sig", "agd")
                        est = {q: D.evaluate(*a, plans[q], np.uint64(int(key0) + 32), th0).mean() for q in cand}
                        plans["best1d"] = plans[min(cand, key=est.get)]
                    t = time.perf_counter()
                    r = D.episode(g.indptr, g.indices, p_plan, lives[d], seeds, b, plans["agd" if base == "agd" else "best1d"], 2 * th, epkey(d), cfg["delay"], replan=base == "deferd")
                    r = np.array(list(r) + [time.perf_counter() - t], dtype=float)
                elif base == "kR":  # arg = number of installments
                    r = run(5, none, b, d, k_per_round=int(np.ceil(b / float(arg or 5))))
                elif base == "aT":  # arg = tolerance as a fraction of the initial estimated spread
                    r = run(6, none, b, d, alpha=float(arg or 0.1) * reach0)
                elif base == "aTo":  # tolerance of Shi et al.: expected final infections <= arg * number of vertices the seeds can reach
                    tol = float(arg) * n_reach
                    over = np.flatnonzero(path[d] > tol)
                    if not len(over):
                        r = run(0, none, 0, d)
                    else:
                        t1 = int(over[0])
                        if (d, t1) not in first:  # greedy picks of the first active round, shared by all budgets and tolerances
                            known, F1, tot = E.state_at(g.indptr, g.indices, lives[d], seeds, t1)
                            S1 = E.build_samples(g.indptr, g.indices, p_plan, F1, known, np.uint64(E.subkey(np.uint64(E.subkey(epkey(d), 1000 + t1)), 1)), th0 if t1 == 0 else 4 * th)
                            pk, mg, _, rs = E.greedy(g.n, F1, S1, max(bud), -1.0)
                            first[d, t1] = pk, tot + rs - np.concatenate(([0.0], np.cumsum(mg)))
                        pk, res = first[d, t1]
                        if len(pk) >= b and (res[:b] > tol + 1e-6).all():  # the whole budget is spent in this round
                            r = run(0, pk[:b], b, d, k_per_round=t1 + 1)
                        else:  # a run that needs at most b units is the same for every budget of at least b
                            if (d, arg) not in most:
                                most[d, arg] = run(8, none, max(bud), d, alpha=tol, k_per_round=t1)
                            r = most[d, arg].copy() if most[d, arg][1] <= b else run(8, none, b, d, alpha=tol, k_per_round=t1)
                else:
                    pid = {"nopush": 1, "defer": 2, "deferB": 3, "commit": 4, "deferI": 7}[base]
                    if arg.startswith("lam"):
                        kw["lam_rule"] = int(arg[3:])
                    if arg.startswith("h"):
                        kw["horizon"] = int(arg[1:])
                    if arg.startswith("m"):
                        kw["margin"] = float(arg[1:])
                    if pid == 7:
                        kw["classes"] = 8
                    if arg.startswith("c") and arg != "cold":
                        kw["classes"] = int(arg[1:])
                    if arg == "cold":  # no standing plan: the first challenger is adopted if it beats doing nothing
                        start = none
                    r = run(pid, start if pid != 4 else none, b, d, **kw)
                    if pid != 4 and arg != "cold":
                        extra_t, extra_s = (t_plan["best1"], 2 * th0 + cfg["theta_sig"]) if from_best else (t_ag, th0)  # the choice among three plans is paid for even if AG wins
                r[3] += extra_s
                r[-1] += extra_t
                R[k, j, d] = r
                if name in ("nopush", "defer", "deferB", "deferI"):
                    eq_n = max(eq_n, int(r[3]))
        if {"ag_eq", "gr_eq"} & set(pol):  # one-shot greedy given as many samples as the most demanding DEFER run of this instance and budget
            eq_n = min(max(eq_n, th0), cfg["max_eq"])
            S2 = E.build_samples(g.indptr, g.indices, p_plan, seeds, forb, np.uint64((int(key0) + 13) % 2 ** 62), eq_n)
            for q in {"ag_eq", "gr_eq"} & set(pol):
                t = time.perf_counter()
                pl = E.greedy(g.n, seeds, S2, b, -1.0)[0] if q == "ag_eq" else E.greedy_replace(g.indptr, g.indices, seeds, S2, b)
                t = time.perf_counter() - t
                for d in range(cfg["draws"]):
                    r = run(0, pl, b, d)
                    r[3] += eq_n
                    r[-1] += t
                    R[pol.index(q), j, d] = r
    return R


def _saved_instance(job):
    """Keeps every finished instance on disk until its cell is complete, so an interrupted cell can be resumed."""
    cfg, i, folder = job
    path = os.path.join(folder, f"{i}.npy")
    if os.path.exists(path):
        return np.load(path)
    R = _instance((cfg, i))
    tmp = os.path.join(folder, f"{i}.tmp.npy")
    np.save(tmp, R)
    os.replace(tmp, path)
    return R


def cell_name(cfg):
    keep = {k: v for k, v in cfg.items() if k not in ("suite",) and v != DEFAULTS.get(k)}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    s = "_".join([str(cfg["network"]).replace(":", "-"), cfg["prob"], f"r{cfg['r0']}" if cfg["r0"] is not None else f"p{cfg['p']}"])
    return s + "_" + h, keep


def setup(cfg):
    g = to_csr(load_network(cfg["network"], seed=cfg["net_seed"]))
    # the cell hash fixes seed sets and realizations; it ignores everything that only changes the controller
    ident = {k: cfg[k] for k in ("network", "prob", "p", "r0", "n_seeds", "seed_rule", "net_seed")}
    cell = int(hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([cfg["seed"], cell, 99])
    p = probabilities(g, cfg["prob"], cfg["p"], cfg["r0"], rng)
    _G.update(g=g, p=p, pp=planner_probs(p, cfg["world"], rng), cell=cell, rev=E.revmap(g.indptr, g.indices))
    return g, p


def run_cell(cfg, suite, jobs=4, force=False):
    cfg = {**DEFAULTS, **cfg}
    name, _ = cell_name(cfg)
    os.makedirs(os.path.join(OUT, suite), exist_ok=True)
    path = os.path.join(OUT, suite, name + ".npz")
    if os.path.exists(path) and not force:
        return path
    g, p = setup(cfg)
    t = time.time()
    part = os.path.join(OUT, ".partial", suite, name)
    os.makedirs(part, exist_ok=True)
    todo = [(cfg, i, part) for i in range(cfg["instances"])]
    if jobs > 1:
        with Pool(jobs) as po:
            R = po.map(_saved_instance, todo, chunksize=1)
    else:
        R = [_saved_instance(x) for x in todo]
    R = np.stack(R, axis=2)  # policy, budget, instance, draw, metric
    info = dict(cfg, n=g.n, m=len(g.indices) // 2, mean_p=float(p.mean()), wall=time.time() - t)
    np.savez_compressed(path, config=json.dumps(info), metrics=METRICS, R=R.astype(np.float32))
    shutil.rmtree(part)
    return path


def load(path):
    z = np.load(path)
    return json.loads(str(z["config"])), z["R"].astype(float)
