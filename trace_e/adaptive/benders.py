"""Exact one-shot blocking on the sample average by a Benders-type decomposition (benchmark for the ILP section).

min (1/theta) sum_s z_s,  z_s >= |T| - sum_v subtree_T(v) x_v  for every arborescence T of sample s,  sum x <= b.
The cut is valid because blocking v can disconnect only the vertices below v on the tree paths of T; it is tight at
the incumbent when T spans everything still reachable. The master problem is solved by HiGHS and re-solved with the
violated cuts until the bounds meet. All samples are the hashed samples used by the other planners.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from . import engine as E


def _tree_cut(base, m, nF, nodes, eptr, tgt, blocked):
    """BFS arborescence of one sample avoiding ``blocked``: (reach, {vertex: subtree size})."""
    par = np.full(m, -2)
    order = list(range(nF))
    par[:nF] = -1
    for u in order:
        for a in range(eptr[base + u], eptr[base + u + 1]):
            v = tgt[a]
            if par[v] == -2 and nodes[base + v] not in blocked:
                par[v] = u
                order.append(int(v))
    size = np.ones(m, dtype=np.int64)
    for u in reversed(order[nF:]):
        if par[u] >= nF:
            size[par[u]] += size[u]
    return len(order) - nF, {int(nodes[base + u]): int(size[u]) for u in order[nF:]}


def solve(g, p, F, b, theta, key, time_limit=60.0, max_iter=500):
    """Returns (best set, sample-average value, lower bound, iterations, seconds, optimal?)."""
    t0 = time.time()
    forb = np.zeros(g.n, bool)
    forb[F] = True
    S = E.build_samples(g.indptr, g.indices, p, F, forb, np.uint64(key), theta)
    noff, nodes, eptr, tgt = S
    nF = len(F)
    cand = np.setdiff1d(np.unique(nodes), F)
    col = {int(v): i for i, v in enumerate(cand)}
    nx = len(cand)
    inc = E.greedy(g.n, F, S, b, -1.0)[0]
    best, best_val, lb = set(int(v) for v in inc), np.inf, 0.0
    rows, cols, vals, rhs = [], [], [], []
    k = 0
    trial, zhat = best, np.full(theta, -1.0)
    first = [set(), best]  # initial cuts: unblocked trees and the greedy incumbent
    it = 0
    while True:
        for B in (first if it == 0 else [trial]):
            tot = 0
            for s in range(theta):
                a, m = noff[s], noff[s + 1] - noff[s]
                r, w = _tree_cut(a, m, nF, nodes, eptr, tgt, B)
                tot += r
                if r > zhat[s] + 1e-6 or it == 0:
                    rows += [k] * (len(w) + 1)
                    cols += [col[v] for v in w] + [nx + s]
                    vals += list(w.values()) + [1.0]
                    rhs.append(r)
                    k += 1
            if B and tot / theta < best_val:
                best, best_val = set(B), tot / theta
        left = time_limit - (time.time() - t0)
        if best_val - lb <= 1e-6 or left <= 0 or it >= max_iter:
            break
        A = csr_matrix((vals, (rows, cols)), shape=(k, nx + theta))
        c = np.concatenate([np.zeros(nx), np.full(theta, 1.0 / theta)])
        card = csr_matrix((np.ones(nx), (np.zeros(nx, int), np.arange(nx))), shape=(1, nx + theta))
        res = milp(c, constraints=[LinearConstraint(A, lb=np.array(rhs)), LinearConstraint(card, ub=b)],
                   integrality=np.concatenate([np.ones(nx), np.zeros(theta)]),
                   bounds=Bounds(np.zeros(nx + theta), np.concatenate([np.ones(nx), np.full(theta, np.inf)])),
                   options=dict(time_limit=left, mip_rel_gap=0.0))
        it += 1
        if res.mip_dual_bound is not None:
            lb = max(lb, res.mip_dual_bound)
        if res.x is None:
            break
        trial = {int(cand[i]) for i in np.flatnonzero(res.x[:nx] > 0.5)}
        zhat = res.x[nx:]
    return np.array(sorted(best), dtype=np.int64), best_val, lb, it, time.time() - t0, best_val - lb <= 1e-6
