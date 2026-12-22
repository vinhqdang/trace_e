"""Compiled (numba) engine: live-edge sampling, AdvancedGreedy, DEFER variants and adaptive baselines.

Randomness. Every edge coin of every sampled live-edge graph is a hash of
(key, sample, edge), so samples need no storage of dead edges, any policy can
be evaluated on the same sample, and results do not depend on thread order.
The realized cascade is a separate boolean array ``live`` supplied by the
caller; planning probabilities ``p`` and the realized cascade may therefore be
generated from different models (misspecification, failures, correlation).

Policies (``policy`` argument of :func:`episode`)
  0 PLAN          block ``plan0`` at round 0 (any one-shot method; empty plan = no intervention)
  1 DEFER-nopush  lazy commitment + held-out plan replacement
  2 DEFER         the same with the local push-down rule
  3 DEFER-B       budget-aware: the standing policy may also be a threshold policy; same held-out test
  4 COMMIT        re-plan every round, commit the whole plan
  5 kR            k greedy blocks per round until the budget is spent (Shi et al. 2019, k-R policy)
  6 aT            block greedily while the estimated residual spread exceeds alpha (Shi et al. 2019, alpha-T policy)
"""
from __future__ import annotations

import numpy as np
from numba import njit

U = np.uint64
_C1, _C2, _C3 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9), U(0x94D049BB133111EB)


@njit(inline="always")
def _mix(z):
    z = (z ^ (z >> U(30))) * _C2
    z = (z ^ (z >> U(27))) * _C3
    return z ^ (z >> U(31))


@njit(inline="always")
def subkey(key, a):
    return _mix(U(key) + U(a + 1) * _C1)


@njit(inline="always")
def coin(skey, e, pe):
    """True with probability pe; skey identifies the sample."""
    return (_mix(U(skey) + U(e + 1) * _C1) >> U(11)) * 1.1102230246251565e-16 < pe


# ---------------------------------------------------------------- samples ---
@njit(cache=True)
def _grow(a, need):
    n = len(a)
    while n < need:
        n *= 2
    b = np.empty(n, a.dtype)
    b[: len(a)] = a
    return b


@njit(cache=True)
def build_samples(indptr, indices, p, F, forb, key, theta):
    """Live-edge subgraphs reachable from F avoiding ``forb`` (F itself must be inside forb).

    Returns node offsets, nodes, edge offsets per node, local edge targets. Local ids 0..|F|-1 are the sources.
    """
    n = len(indptr) - 1
    nF = len(F)
    loc = np.full(n, -1, np.int32)
    noff = np.zeros(theta + 1, np.int64)
    nodes = np.empty(max(1024, 4 * nF * theta), np.int32)
    eptr = np.zeros(len(nodes) + 1, np.int64)
    tgt = np.empty(4096, np.int32)
    nn = 0
    ne = 0
    for s in range(theta):
        sk = subkey(key, s)
        base = nn
        if nn + nF >= len(nodes):
            nodes = _grow(nodes, nn + nF + 1)
            eptr = _grow(eptr, len(nodes) + 1)
        for u in F:
            loc[u] = nn - base
            nodes[nn] = u
            nn += 1
        head = base
        while head < nn:
            u = nodes[head]
            eptr[head] = ne
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if forb[v] or not coin(sk, e, p[e]):
                    continue
                if loc[v] < 0:
                    if nn + 1 >= len(nodes):
                        nodes = _grow(nodes, nn + 2)
                        eptr = _grow(eptr, len(nodes) + 1)
                    loc[v] = nn - base
                    nodes[nn] = v
                    nn += 1
                if ne >= len(tgt):
                    tgt = _grow(tgt, ne + 1)
                tgt[ne] = loc[v]
                ne += 1
            head += 1
        eptr[nn] = ne
        for i in range(base, nn):
            loc[nodes[i]] = -1
        noff[s + 1] = nn
    return noff, nodes[:nn].copy(), eptr[: nn + 1].copy(), tgt[:ne].copy()


@njit(cache=True)
def _dominator_sizes(base, m, nF, nodes, eptr, tgt, blk, size, W, par):
    """Dominator-subtree sizes (rooted at a super-source) of one sample, vertices with blk removed.

    W: workspace arrays. Writes size[base:base+m] (0 = unreached) and, if ``par`` is non-empty, the local id of
    the immediate dominator (-1 = super-source).
    """
    pos, post, stack, itp, idom, pcnt, pptr, plist = W
    for i in range(m):
        size[base + i] = 0
        pos[i] = -1
    # DFS for a reverse postorder
    k = 0
    for r in range(nF):
        if pos[r] != -1:
            continue
        pos[r] = -2
        top = 0
        stack[0] = r
        itp[r] = 0
        while top >= 0:
            u = stack[top]
            a = eptr[base + u] + itp[u]
            if a < eptr[base + u + 1]:
                itp[u] += 1
                v = tgt[a]
                if pos[v] == -1 and not blk[nodes[base + v]]:
                    pos[v] = -2
                    itp[v] = 0
                    top += 1
                    stack[top] = v
            else:
                post[k] = u
                k += 1
                top -= 1
    if k == 0:
        return
    for i in range(k):
        pos[post[i]] = k - 1 - i  # position in reverse postorder
    # predecessor lists in RPO positions
    for i in range(k + 1):
        pcnt[i] = 0
    for i in range(k):
        u = post[i]
        for a in range(eptr[base + u], eptr[base + u + 1]):
            v = tgt[a]
            if pos[v] >= 0:
                pcnt[pos[v]] += 1
    pptr[0] = 0
    for i in range(k):
        pptr[i + 1] = pptr[i] + pcnt[i]
        pcnt[i] = pptr[i]
    for i in range(k):
        u = post[i]
        for a in range(eptr[base + u], eptr[base + u + 1]):
            v = tgt[a]
            if pos[v] >= 0:
                plist[pcnt[pos[v]]] = pos[u]
                pcnt[pos[v]] += 1
    # Cooper-Harvey-Kennedy; -1 = super-source, -2 = undefined
    for i in range(k):
        idom[i] = -1 if post[k - 1 - i] < nF else -2
    changed = True
    while changed:
        changed = False
        for i in range(k):
            if post[k - 1 - i] < nF:
                continue
            new = -2
            for a in range(pptr[i], pptr[i + 1]):
                q = plist[a]
                if idom[q] == -2:
                    continue
                if new == -2:
                    new = q
                else:
                    x, y = new, q
                    while x != y:
                        if x > y:
                            x = idom[x]
                        else:
                            y = idom[y]
                    new = x
                if new == -1:
                    break
            if new != idom[i]:
                idom[i] = new
                changed = True
    for i in range(k):
        itp[i] = 1
    for i in range(k - 1, -1, -1):
        if idom[i] >= 0:
            itp[idom[i]] += itp[i]
        size[base + post[k - 1 - i]] = itp[i]
        if len(par) > 0:
            par[base + post[k - 1 - i]] = post[k - 1 - idom[i]] if idom[i] >= 0 else -1


@njit(cache=True)
def greedy(n, F, samples, b, alpha=-1.0):
    """AdvancedGreedy on stored samples.

    Returns picks, marginal savings per pick, conditional score w(v) = mean saving given v reached (before any pick)
    for every vertex (0 if never reached), and the mean unblocked reach. ``alpha >= 0``: stop once the estimated
    residual spread is at most alpha (alpha-T policy).
    """
    nopar = np.empty(0, np.int64)
    noff, nodes, eptr, tgt = samples
    theta = len(noff) - 1
    nF = len(F)
    mm, me = 1, 1
    for s in range(theta):
        mm = max(mm, noff[s + 1] - noff[s])
        me = max(me, eptr[noff[s + 1]] - eptr[noff[s]])
    W = (np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64),
         np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(me + 2, np.int64))
    blk = np.zeros(n, np.bool_)
    size = np.zeros(len(nodes), np.int64)
    G = np.zeros(n, np.int64)
    cnt = np.zeros(n + 1, np.int64)
    issrc = np.zeros(n, np.bool_)
    issrc[F] = True
    reach = 0
    for s in range(theta):
        a, z = noff[s], noff[s + 1]
        _dominator_sizes(a, z - a, nF, nodes, eptr, tgt, blk, size, W, nopar)
        reach += z - a - nF
        for i in range(a + nF, z):
            G[nodes[i]] += size[i]
            cnt[nodes[i]] += 1
    w = np.zeros(n)
    cands = np.empty(int((cnt > 0).sum()), np.int64)
    c = 0
    for v in range(n):
        if cnt[v] > 0:
            w[v] = G[v] / cnt[v]
            cands[c] = v
            c += 1
    # inverted index vertex -> samples
    ptr = np.zeros(n + 1, np.int64)
    for v in range(n):
        ptr[v + 1] = ptr[v] + cnt[v]
    fill = ptr[:-1].copy()
    where_s = np.empty(ptr[n], np.int32)
    where_i = np.empty(ptr[n], np.int64)
    for s in range(theta):
        for i in range(noff[s] + nF, noff[s + 1]):
            v = nodes[i]
            where_s[fill[v]] = s
            where_i[fill[v]] = i
            fill[v] += 1
    picks = np.empty(b, np.int64)
    marg = np.empty(b)
    k = 0
    resid = reach / theta
    while k < b:
        if alpha >= 0 and resid <= alpha:
            break
        best, bv = 0, -1
        for v in cands:
            if G[v] > best:
                best, bv = G[v], v
        if bv < 0:
            break
        picks[k] = bv
        marg[k] = best / theta
        resid -= marg[k]
        k += 1
        blk[bv] = True
        for q in range(ptr[bv], ptr[bv + 1]):
            if size[where_i[q]] == 0:
                continue  # already cut off in this sample
            s = where_s[q]
            a, z = noff[s], noff[s + 1]
            for i in range(a + nF, z):
                G[nodes[i]] -= size[i]
            _dominator_sizes(a, z - a, nF, nodes, eptr, tgt, blk, size, W, nopar)
            for i in range(a + nF, z):
                G[nodes[i]] += size[i]
    return picks[:k], marg[:k], w, reach / theta


@njit(cache=True)
def _prepare(n, nF, samples):
    noff, nodes, eptr, tgt = samples
    theta = len(noff) - 1
    mm, me = 1, 1
    for s in range(theta):
        mm = max(mm, noff[s + 1] - noff[s])
        me = max(me, eptr[noff[s + 1]] - eptr[noff[s]])
    W = (np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64),
         np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(mm + 2, np.int64), np.empty(me + 2, np.int64))
    blk = np.zeros(n, np.bool_)
    size = np.zeros(len(nodes), np.int64)
    par = np.full(len(nodes), -1, np.int64)
    G = np.zeros(n, np.int64)
    ptr = np.zeros(n + 1, np.int64)
    for s in range(theta):
        a, z = noff[s], noff[s + 1]
        _dominator_sizes(a, z - a, nF, nodes, eptr, tgt, blk, size, W, par)
        for i in range(a + nF, z):
            G[nodes[i]] += size[i]
            ptr[nodes[i] + 1] += 1
    for v in range(n):
        ptr[v + 1] += ptr[v]
    fill = ptr[:-1].copy()
    ws = np.empty(ptr[n], np.int64)
    wi = np.empty(ptr[n], np.int64)
    for s in range(theta):
        for i in range(noff[s] + nF, noff[s + 1]):
            v = nodes[i]
            ws[fill[v]] = s
            wi[fill[v]] = i
            fill[v] += 1
    return W, blk, size, par, G, ptr, ws, wi


@njit(cache=True)
def greedy_replace(indptr, indices, F, samples, b):
    """GreedyReplace: greedy over the seeds' out-neighbours, greedy fill-up, then replacement in reverse order."""
    n = len(indptr) - 1
    nopar = np.empty(0, np.int64)
    noff, nodes, eptr, tgt = samples
    nF = len(F)
    W, blk, size, par, G, ptr, ws, wi = _prepare(n, nF, samples)
    near = np.zeros(n, np.bool_)
    for u in F:
        for e in range(indptr[u], indptr[u + 1]):
            near[indices[e]] = True
    near[F] = False
    ins = np.empty(b, np.int64)
    k = 0
    only_near = True
    step = 0
    while True:
        phase2 = False
        if step == 0:  # selection
            best, x = 0, -1
            for v in range(n):
                if G[v] > best and not blk[v] and (near[v] or not only_near):
                    best, x = G[v], v
            if k >= b or (x < 0 and not only_near):
                step = 1
                j = k - 1
                continue
            if x < 0:
                only_near = False
                continue
            ins[k] = x
            k += 1
            blk[x] = True
            u = x
        else:
            if j < 0:
                break
            u = ins[j]
            blk[u] = False
            phase2 = True
        for rep in range(2):
            for q in range(ptr[u], ptr[u + 1]):
                s = ws[q]
                a, z = noff[s], noff[s + 1]
                for i in range(a + nF, z):
                    G[nodes[i]] -= size[i]
                _dominator_sizes(a, z - a, nF, nodes, eptr, tgt, blk, size, W, nopar)
                for i in range(a + nF, z):
                    G[nodes[i]] += size[i]
            if not phase2:
                break
            phase2 = False
            x = ins[j]
            best = 0
            for v in range(n):
                if G[v] > best and not blk[v]:
                    best, x = G[v], v
            blk[x] = True
            stop = x == ins[j]
            ins[j] = x
            u = x
            j = -1 if stop else j - 1
            # second pass of the loop refreshes the samples that contain x
    return ins[:k]


@njit(cache=True)
def lsbm(n, F, samples, b):
    """Greedy maximum coverage of dominator chains (the lower bound of the Sandwich method)."""
    noff, nodes, eptr, tgt = samples
    nF = len(F)
    W, blk, size, par, G, ptr, ws, wi = _prepare(n, nF, samples)
    out = np.empty(b, np.int64)
    k = 0
    cov = np.zeros(len(nodes), np.bool_)
    while k < b:
        x = np.argmax(G)
        if G[x] <= 0:
            break
        out[k] = x
        k += 1
        for q in range(ptr[x], ptr[x + 1]):
            s, i0 = ws[q], wi[q]
            c = size[i0]
            if c == 0:
                continue
            a, z = noff[s], noff[s + 1]
            i = par[i0]
            while i >= 0:  # ancestors lose the newly covered vertices
                size[a + i] -= c
                if i >= nF:
                    G[nodes[a + i]] -= c
                i = par[a + i]
            for i in range(a + nF, z):  # descendants become covered
                if size[i] == 0:
                    continue
                h = i - a
                while h >= 0 and a + h != i0:
                    h = par[a + h]
                if h >= 0:
                    cov[i] = True
            for i in range(a + nF, z):
                if cov[i] and size[i] > 0:
                    G[nodes[i]] -= size[i]
                    size[i] = 0
        G[x] = 0
    return out[:k]


# ----------------------------------------------- policy evaluation on a sample ---
@njit(cache=True)
def _sim(indptr, indices, p, F, forb, mark, stamp, queue, sk, isplan, kind, w, tau, b, lq, cl, X):
    """Final number of new activations on one sample. kind 0: lazily commit the set isplan (= removing it);
    kind 1: threshold policy (block exposed v with q_v w(v) >= tau, best first, while budget lasts)."""
    head, tail = 0, 0
    for u in F:
        queue[tail] = u
        tail += 1
    nF = tail
    left = b if kind == 1 else 0
    while head < tail:
        end = tail
        if left > 0:
            nx = 0
            for i in range(head, end):
                u = queue[i]
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if forb[v] or mark[v] == stamp:
                        continue
                    if cl[v] != stamp:
                        cl[v] = stamp
                        lq[v] = 1.0
                        X[nx] = v
                        nx += 1
                    lq[v] *= 1.0 - p[e]
            nc = 0
            for i in range(nx):  # values above the threshold, compacted
                v = X[i]
                cl[v] = 0
                val = (1.0 - lq[v]) * w[v]
                if val >= tau:
                    lq[v] = val
                    X[nc] = v
                    nc += 1
            while left > 0 and nc > 0:
                bi = 0
                for i in range(1, nc):
                    if lq[X[i]] > lq[X[bi]] or (lq[X[i]] == lq[X[bi]] and X[i] < X[bi]):
                        bi = i
                mark[X[bi]] = stamp  # blocked: never activates, not counted
                left -= 1
                nc -= 1
                X[bi] = X[nc]
        for i in range(head, end):
            u = queue[i]
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if forb[v] or mark[v] == stamp or (kind == 0 and isplan[v]):
                    continue
                if coin(sk, e, p[e]):
                    mark[v] = stamp
                    queue[tail] = v
                    tail += 1
        head = end
    return tail - nF


@njit(cache=True)
def evaluate(indptr, indices, p, F, forb, key, theta, kind, plan, w, tau, b):
    """Spread of a policy on samples 0..theta-1 of ``key``."""
    n = len(indptr) - 1
    mark = np.zeros(n, np.int64)
    cl = np.zeros(n, np.int64)
    queue = np.empty(n + 1, np.int64)
    X = np.empty(n + 1, np.int64)
    lq = np.empty(n)
    isplan = np.zeros(n, np.bool_)
    isplan[plan] = True
    out = np.empty(theta)
    for s in range(theta):
        out[s] = _sim(indptr, indices, p, F, forb, mark, s + 1, queue, subkey(key, s), isplan, kind, w, tau, b, lq, cl, X)
    return out


# ---------------------------------------------------------------- episodes ---
@njit(cache=True)
def episode(indptr, indices, p, live, seeds, budget, policy, plan0, theta, key, margin=1.0, k_per_round=1, alpha=0.0,
            lam_rule=0, n_tau=12, delay=0, horizon=0, detect=1.0, theta_check=0, theta0=0, max_rounds=100000):
    """Run one policy on one realized cascade.

    margin       a replacement must improve the held-out mean by more than margin * SE
    lam_rule     shadow price for the push-down rule: 0 smallest marginal saving, 1 mean, 2 median, 3 value of the (b+1)-th unit
    delay        blocks take effect after this many rounds
    horizon      lazily commit planned vertices up to horizon extra hops ahead of the frontier (horizon >= delay keeps
                 lazy commitment equivalent to ordering the plan at time 0)
    detect       probability per round that an active, still undetected vertex is detected
    theta_check  > 0: re-estimate every accepted replacement on this many independent samples (diagnostic only)

    theta0       sample size of the re-planning competitors (policies 4-6) in round 0; later rounds use 2*theta, which is
                 what DEFER draws per round (planning + held-out)

    Returns spread, blocks used, rounds, samples drawn, tests, swaps, sum of sd/(2 sqrt(theta)) over tests,
    swaps that are inferior on the check samples, total check regret, rounds with a threshold policy standing.
    """
    n = len(indptr) - 1
    active = np.zeros(n, np.bool_)
    blocked = np.zeros(n, np.bool_)   # effective
    ordered = np.zeros(n, np.bool_)   # decided (counts against the budget)
    known = np.zeros(n, np.bool_)     # detected active
    active[seeds] = True
    known[seeds] = True
    front = seeds.copy()              # true frontier
    F = seeds.copy()                  # frontier seen by the controller
    undetected = np.empty(0, np.int64)
    eff_t = np.empty(budget + 1, np.int64)
    eff_v = np.empty(budget + 1, np.int64)
    neff = 0
    applied = 0
    left = budget
    spread = 0
    kind = 0
    P = plan0[:budget].copy()
    w = np.zeros(n)
    tau = 0.0
    nsamp = tests = swaps = bad = thr_rounds = 0
    bound = regret = 0.0
    forb = np.zeros(n, np.bool_)
    noplan = np.empty(0, np.int64)
    t = 0
    qv = np.ones(n)
    qmark = np.zeros(n, np.int64)
    while len(front) > 0 and t < max_rounds:
        act = noplan
        if left > 0 and len(F) > 0:
            for v in range(n):
                forb[v] = known[v] or ordered[v]
            rk = subkey(key, 1000 + t)
            if policy == 0:
                if t == 0:
                    act = P
            elif policy >= 4:
                th = theta if theta0 == 0 else (theta0 if t == 0 else 2 * theta)
                S = build_samples(indptr, indices, p, F, forb, subkey(rk, 1), th)
                nsamp += th
                want = left if policy != 5 else min(left, k_per_round)
                act, marg, _, _ = greedy(n, F, S, want, alpha if policy == 6 else -1.0)
            else:
                if kind == 0:
                    keep = np.array([v for v in P if not forb[v]], dtype=np.int64)
                    P = keep
                lam = 0.0
                if t > 0 or policy == 3 or policy == 2:
                    pk = subkey(rk, 1)
                    S = build_samples(indptr, indices, p, F, forb, pk, theta)
                    nsamp += theta
                    P1, m1, w1, _ = greedy(n, F, S, left + (1 if lam_rule == 3 and policy == 2 else 0), -1.0)
                    if policy == 2:
                        lam = 0.0
                        if len(m1) >= left:
                            if lam_rule == 0 or lam_rule == 3:
                                lam = m1[-1]
                            elif lam_rule == 1:
                                lam = m1.mean()
                            else:
                                lam = np.median(m1)
                        P1 = P1[:left]
                    if t > 0 or policy == 3:
                        c_kind, c_tau = 0, 0.0
                        if policy == 3:
                            best = evaluate(indptr, indices, p, F, forb, pk, theta, 0, P1, w1, 0.0, left).mean()
                            top = w1.max()
                            for j in range(n_tau):
                                tj = top * 0.5 ** j
                                if tj < 0.25:
                                    break
                                m = evaluate(indptr, indices, p, F, forb, pk, theta, 1, noplan, w1, tj, left).mean()
                                if m < best - 1e-12:
                                    best, c_kind, c_tau = m, 1, tj
                        if kind == 0 and len(P) == 0:
                            kind, P, w, tau = c_kind, P1, w1, c_tau  # nothing standing: any policy is at least as good
                        else:
                            hk = subkey(rk, 2)
                            old = evaluate(indptr, indices, p, F, forb, hk, theta, kind, P if kind == 0 else noplan, w, tau, left)
                            new = evaluate(indptr, indices, p, F, forb, hk, theta, c_kind, P1 if c_kind == 0 else noplan, w1, c_tau, left)
                            nsamp += theta
                            tests += 1
                            d = old - new
                            sd = np.sqrt(((d - d.mean()) ** 2).sum() / (theta - 1))
                            bound += sd / (2 * np.sqrt(theta))
                            if d.mean() > margin * sd / np.sqrt(theta) and d.mean() > 0:
                                swaps += 1
                                if theta_check > 0:
                                    ck = subkey(rk, 3)
                                    o2 = evaluate(indptr, indices, p, F, forb, ck, theta_check, kind, P if kind == 0 else noplan, w, tau, left)
                                    n2 = evaluate(indptr, indices, p, F, forb, ck, theta_check, c_kind, P1 if c_kind == 0 else noplan, w1, c_tau, left)
                                    diff = (o2 - n2).mean()
                                    if diff < 0:
                                        bad += 1
                                        regret -= diff
                                kind, P, w, tau = c_kind, P1, w1, c_tau
                if kind == 1:
                    thr_rounds += 1
                # exposure of the frontier's out-neighbours
                X = np.empty(n, np.int64)
                nx = 0
                for u in F:
                    for e in range(indptr[u], indptr[u + 1]):
                        v = indices[e]
                        if forb[v]:
                            continue
                        if qv[v] == 1.0:
                            X[nx] = v
                            nx += 1
                            qv[v] = 0.9999999999999999
                        qv[v] *= 1.0 - p[e]
                chosen = np.empty(left, np.int64)
                nc = 0
                if kind == 0:
                    near = np.zeros(n, np.bool_)
                    near[X[:nx]] = True
                    if horizon > 0:
                        # hops may pass through ordered vertices whose block is not yet effective (they can still activate)
                        lay0 = np.empty(n, np.int64)
                        n0 = 0
                        for u in F:
                            for e in range(indptr[u], indptr[u + 1]):
                                v = indices[e]
                                if not known[v] and not blocked[v] and qmark[v] != t + 1:
                                    qmark[v] = t + 1
                                    near[v] = True
                                    lay0[n0] = v
                                    n0 += 1
                        layer = lay0[:n0].copy()
                        for _h in range(horizon):
                            nxt = np.empty(n, np.int64)
                            nn = 0
                            for u in layer:
                                for e in range(indptr[u], indptr[u + 1]):
                                    v = indices[e]
                                    if not known[v] and not blocked[v] and not near[v]:
                                        near[v] = True
                                        nxt[nn] = v
                                        nn += 1
                            layer = nxt[:nn].copy()
                    for v in P:
                        if not near[v] or nc >= left:
                            continue
                        if policy == 2 and lam > 0:
                            c = 0
                            for e in range(indptr[v], indptr[v + 1]):
                                c += not forb[indices[e]]
                            if (1.0 - qv[v]) * (c + 1.0 / lam) < 1.0:
                                continue
                        chosen[nc] = v
                        nc += 1
                else:
                    val = np.empty(nx)
                    for i in range(nx):
                        val[i] = (1.0 - qv[X[i]]) * w[X[i]]
                    for i in np.argsort(-val, kind="mergesort"):
                        if val[i] < tau or nc >= left:
                            break
                        chosen[nc] = X[i]
                        nc += 1
                for i in range(nx):
                    qv[X[i]] = 1.0
                act = chosen[:nc].copy()
        for v in act:
            if not ordered[v] and left > 0:
                ordered[v] = True
                left -= 1
                eff_t[neff] = t + delay
                eff_v[neff] = v
                neff += 1
        while applied < neff and eff_t[applied] <= t:
            v = eff_v[applied]
            if not active[v]:
                blocked[v] = True
            applied += 1
        # one round of the realized cascade
        new_nodes = np.empty(n - spread, np.int64)
        k = 0
        for u in front:
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if live[e] and not active[v] and not blocked[v]:
                    active[v] = True
                    new_nodes[k] = v
                    k += 1
        front = new_nodes[:k].copy()
        spread += k
        if detect >= 1.0:
            F = front
            known[front] = True
        else:
            pool = np.concatenate((undetected, front))
            seen = np.zeros(len(pool), np.bool_)
            dk = subkey(key, 500000 + t)
            for i in range(len(pool)):
                seen[i] = coin(dk, pool[i], detect)
            F = pool[seen]
            undetected = pool[~seen]
            known[F] = True
        t += 1
    return (spread, budget - left, t, nsamp, tests, swaps, bound, bad, regret, thr_rounds)
