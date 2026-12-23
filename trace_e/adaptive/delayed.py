"""Planning when a block takes effect a known number of rounds after it is ordered.

A block ordered now with delay ``ell`` protects v only if v is not reached within ``ell`` rounds. On a live-edge sample
the vertices reached within ``ell`` rounds can therefore be merged into the source, and AdvancedGreedy on the merged
sample optimizes the delayed objective. Orders that are still pending block their vertex from their effective round on.
"""
import numpy as np
from numba import njit

from . import engine as E

NEVER = 1 << 40


@njit(cache=True)
def merged_samples(indptr, indices, p, F, known, eff, ell, key, theta):
    """Samples in the format of ``engine.build_samples`` with one virtual source (vertex id n).

    ``eff[v]``: rounds from now until a pending block of v is effective (0 = effective, NEVER = none; at most ell).
    """
    n = len(indptr) - 1
    loc = np.full(n, -1, np.int64)
    noff = np.zeros(theta + 1, np.int64)
    nodes = np.empty(4 * theta + 1024, np.int32)
    eptr = np.zeros(len(nodes) + 1, np.int64)
    tgt = np.empty(4096, np.int32)
    near = np.empty(n, np.int64)
    nn = ne = 0
    for s in range(theta):
        sk = E.subkey(key, s)
        base = nn
        m = 0
        for u in F:
            near[m] = u
            loc[u] = 0
            m += 1
        head = 0
        for j in range(ell):
            end = m
            for i in range(head, end):
                u = near[i]
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if known[v] or loc[v] >= 0 or eff[v] <= j:
                        continue
                    if E.coin(sk, e, p[e]):
                        loc[v] = 0
                        near[m] = v
                        m += 1
            head = end
        if nn + 2 >= len(nodes):
            nodes = E._grow(nodes, nn + 2)
            eptr = E._grow(eptr, len(nodes) + 1)
        nodes[nn] = n
        eptr[nn] = ne
        nn += 1
        h = base
        while h < nn:
            eptr[h] = ne
            for i in range(m if h == base else 1):
                u = near[i] if h == base else nodes[h]
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if known[v] or loc[v] == 0 or eff[v] < NEVER or not E.coin(sk, e, p[e]):
                        continue
                    if loc[v] < 0:
                        if nn + 1 >= len(nodes):
                            nodes = E._grow(nodes, nn + 2)
                            eptr = E._grow(eptr, len(nodes) + 1)
                        loc[v] = nn - base
                        nodes[nn] = v
                        nn += 1
                    if ne >= len(tgt):
                        tgt = E._grow(tgt, ne + 1)
                    tgt[ne] = loc[v]
                    ne += 1
            h += 1
        eptr[nn] = ne
        for i in range(m):
            loc[near[i]] = -1
        for i in range(base + 1, nn):
            loc[nodes[i]] = -1
        noff[s + 1] = nn
    return noff, nodes[:nn].copy(), eptr[: nn + 1].copy(), tgt[:ne].copy()


@njit(cache=True)
def evaluate(indptr, indices, p, F, known, eff, ell, plan, key, theta):
    """New activations per sample if ``plan`` is ordered now, in addition to the pending blocks."""
    n = len(indptr) - 1
    ef = eff.copy()
    for v in plan:
        ef[v] = min(ef[v], ell)
    mark = np.zeros(n, np.int64)
    q = np.empty(n + 1, np.int64)
    out = np.empty(theta)
    for s in range(theta):
        sk = E.subkey(key, s)
        tail = 0
        for u in F:
            q[tail] = u
            tail += 1
        nF = tail
        head = j = 0
        while head < tail:
            end = tail
            for i in range(head, end):
                u = q[i]
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if known[v] or mark[v] == s + 1 or ef[v] <= j:
                        continue
                    if E.coin(sk, e, p[e]):
                        mark[v] = s + 1
                        q[tail] = v
                        tail += 1
            head = end
            j += 1
        out[s] = tail - nF
    return out


@njit(cache=True)
def plan_greedy(indptr, indices, p, F, known, eff, ell, key, theta, b):
    n = len(indptr) - 1
    return E.greedy(n + 1, np.array([n]), merged_samples(indptr, indices, p, F, known, eff, ell, key, theta), b, -1.0)[0]


@njit(cache=True)
def episode(indptr, indices, p, live, seeds, budget, plan0, theta, key, ell, replan=True, margin=1.0):
    """DEFER with known delay: plan vertices are ordered once they are within ell + 1 hops of the frontier (which gives
    the outcome of ordering them at once), and the plan is replaced after a held-out test under the delayed dynamics."""
    n = len(indptr) - 1
    known = np.zeros(n, np.bool_)
    known[seeds] = True
    F = seeds.copy()
    at = np.full(n, NEVER, np.int64)   # round from which the block of v is effective
    eff = np.full(n, NEVER, np.int64)
    P = plan0[:budget].copy()
    left = budget
    spread = t = nsamp = tests = swaps = 0
    bound = 0.0
    while len(F) > 0:
        if left > 0:
            for v in range(n):
                eff[v] = NEVER if at[v] == NEVER else max(0, at[v] - t)
            P = np.array([v for v in P if not known[v] and at[v] == NEVER], dtype=np.int64)
            if replan and t > 0:
                rk = E.subkey(key, 1000 + t)
                P1 = plan_greedy(indptr, indices, p, F, known, eff, ell, E.subkey(rk, 1), theta, left)
                hk = E.subkey(rk, 2)
                d = evaluate(indptr, indices, p, F, known, eff, ell, P, hk, theta) - evaluate(indptr, indices, p, F, known, eff, ell, P1, hk, theta)
                nsamp += 2 * theta
                tests += 1
                sd = np.sqrt(((d - d.mean()) ** 2).sum() / (theta - 1))
                bound += sd / (2 * np.sqrt(theta))
                if d.mean() > margin * sd / np.sqrt(theta) and d.mean() > 0:
                    swaps += 1
                    P = P1
            hop = np.full(n, -1, np.int64)
            q = np.empty(n, np.int64)
            tail = 0
            for u in F:
                hop[u] = 0
                q[tail] = u
                tail += 1
            h = 0
            while h < tail:
                u = q[h]
                h += 1
                if hop[u] == ell + 1:
                    break
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if hop[v] < 0 and not known[v] and eff[v] > hop[u]:
                        hop[v] = hop[u] + 1
                        q[tail] = v
                        tail += 1
            for v in P:
                if hop[v] > 0 and left > 0:
                    at[v] = t + ell
                    left -= 1
        new = np.empty(n, np.int64)
        k = 0
        for u in F:
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if live[e] and not known[v] and at[v] > t:
                    known[v] = True
                    new[k] = v
                    k += 1
        F = new[:k].copy()
        spread += k
        t += 1
    return spread, budget - left, t, nsamp, tests, swaps, bound, 0, 0.0, 0
