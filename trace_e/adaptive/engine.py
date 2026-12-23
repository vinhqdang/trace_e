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
  7 DEFER-I       budget-aware DEFER whose class also contains GreedyReplace plans and priced-index policies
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
    the immediate dominator (-1 = super-source). Semi-NCA algorithm (Georgiadis): semidominators by path compression,
    then nearest common ancestors; vertices are numbered 1..k in DFS preorder and 0 is the super-source.
    """
    pos, vert, stack, itp, idom, anc, pptr, plist = W
    for i in range(m):
        size[base + i] = 0
        pos[i] = -1
    k = 0
    for r in range(nF):
        if pos[r] != -1:
            continue
        k += 1
        pos[r] = k
        vert[k] = r
        idom[k] = 0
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
                    k += 1
                    pos[v] = k
                    vert[k] = v
                    idom[k] = pos[u]
                    itp[v] = 0
                    top += 1
                    stack[top] = v
            else:
                top -= 1
    if k == 0:
        return
    # predecessor lists in preorder numbers
    for i in range(k + 2):
        pptr[i] = 0
    for i in range(1, k + 1):
        u = vert[i]
        for a in range(eptr[base + u], eptr[base + u + 1]):
            j = pos[tgt[a]]
            if j > 0:
                pptr[j] += 1
    for i in range(1, k + 2):
        pptr[i] += pptr[i - 1]
    for i in range(1, k + 1):  # after filling, the predecessors of j are plist[pptr[j]:pptr[j + 1]]
        u = vert[i]
        for a in range(eptr[base + u], eptr[base + u + 1]):
            j = pos[tgt[a]]
            if j > 0:
                pptr[j] -= 1
                plist[pptr[j]] = i
    semi, label, todo = stack, itp, pos  # workspace no longer needed for the search
    for i in range(k + 1):
        anc[i] = idom[i] if i > 0 else -1
        semi[i] = i
        label[i] = i
    for w in range(k, 0, -1):
        if vert[w] < nF:
            semi[w] = 0
            continue
        sw = idom[w]
        for a in range(pptr[w], pptr[w + 1]):
            v = plist[a]
            if anc[v] > w:  # compress the path to the root of the linked forest
                top = 0
                x = v
                while anc[x] > w:
                    todo[top] = x
                    top += 1
                    x = anc[x]
                lab = label[x]
                while top > 0:
                    top -= 1
                    y = todo[top]
                    anc[y] = anc[x]
                    if semi[lab] < semi[label[y]]:
                        label[y] = lab
                    else:
                        lab = label[y]
                    x = y
            s = semi[label[v]]
            if s < sw:
                sw = s
        semi[w] = sw
    for i in range(1, k + 1):
        s, x = semi[i], idom[i]
        while x > s:
            x = idom[x]
        idom[i] = x
    cnt = label
    for i in range(k + 1):
        cnt[i] = 1
    for i in range(k, 0, -1):
        cnt[idom[i]] += cnt[i]
        size[base + vert[i]] = cnt[i]
        if len(par) > 0:
            par[base + vert[i]] = vert[idom[i]] if idom[i] > 0 else -1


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
    if alpha >= 0 and (noff[theta] - theta * nF) / theta <= alpha:  # within tolerance: nothing to select
        return np.empty(0, np.int64), np.empty(0), np.zeros(n), (noff[theta] - theta * nF) / theta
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


# ---------------------------------------------------- priced index and its threshold policies ---
@njit(cache=True)
def revmap(indptr, indices):
    n=len(indptr)-1; m=len(indices); rev=np.full(m,-1,np.int64)
    for u in range(n):
        for e in range(indptr[u],indptr[u+1]):
            v=indices[e]
            a,z=indptr[v],indptr[v+1]
            while a<z:
                c=(a+z)//2
                if indices[c]<u: a=c+1
                else: z=c
            if a<indptr[v+1] and indices[a]==u: rev[e]=a
    return rev

@njit(cache=True)
def price_index(indptr, indices, p, rev, forb, lam, iters, H):
    """Priced index: the unique positive fixed point of C[u->v] = min(lam, p_uv (1 + sum_{w != u} C[v->w])).

    C[u->v] bounds the expected cost (activations plus lam per block) that an active u causes through v when every
    block costs lam. Writes H[v] = sum_w C[v->w]; arcs into ``forb`` are 0 and arcs out of ``forb`` are not computed.
    """
    n=len(indptr)-1; m=len(indices)
    C=np.zeros(m); 
    for u in range(n): H[u]=0.0
    for it in range(iters):
        ok=True
        for u in range(n):   # Gauss-Seidel sweep: update incoming info for edges out of u
            if forb[u]: continue
            h=0.0
            for e in range(indptr[u],indptr[u+1]):
                v=indices[e]
                if forb[v]: C[e]=0; continue
                x=H[v]
                if rev[e]>=0: x-=C[rev[e]]
                c=p[e]*(1.0+max(x,0.0))
                if c>lam: c=lam
                if abs(c-C[e])>1e-3*c: ok=False   # relative accuracy per arc: small costs feed large ones when lam is large
                C[e]=c; h+=c
            H[u]=h
        if ok: break
    return C

@njit(cache=True)
def _index_choice(indptr, indices, p, rev, F, head, end, forb, mark, stamp, C, H, tau, left, lq, sub, cl, X):
    """Vertices blocked in one round by the priced index rule; F[head:end] is the frontier. The same function serves
    simulation and execution, so that ties at the threshold are resolved identically. Chosen vertices are written to
    the end of X and their number is returned; cl must be 0 on entry and is 0 on return."""
    nx = 0
    for i in range(head, end):
        u = F[i]
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            if forb[v] or mark[v] == stamp:
                continue
            if cl[v] == 0:
                cl[v] = 1
                lq[v] = 1.0
                sub[v] = 0.0
                X[nx] = v
                nx += 1
            lq[v] *= 1 - p[e]
            if rev[e] >= 0:
                sub[v] += C[rev[e]]
    nc = 0
    for i in range(nx):
        v = X[i]
        cl[v] = 0
        val = (1 - lq[v]) * (1 + max(0.0, H[v] - sub[v]))
        if val >= tau:
            lq[v] = val
            X[nc] = v
            nc += 1
    k = 0
    while left > 0 and nc > 0:
        bi = 0
        for i in range(1, nc):
            if lq[X[i]] > lq[X[bi]]:
                bi = i
        v = X[bi]
        nc -= 1
        X[bi] = X[nc]
        k += 1
        left -= 1
        X[len(X) - k] = v
    return k


@njit(cache=True)
def _sim_index(indptr, indices, p, rev, F, forb, mark, stamp, queue, sk, C, H, tau, b, lq, sub, cl, X):
    head = 0
    tail = 0
    for u in F:
        queue[tail] = u
        tail += 1
    nF = tail
    left = b
    while head < tail:
        end = tail
        if left > 0:
            k = _index_choice(indptr, indices, p, rev, queue, head, end, forb, mark, stamp, C, H, tau, left, lq, sub, cl, X)
            left -= k
            for i in range(1, k + 1):
                mark[X[len(X) - i]] = stamp
        for i in range(head, end):
            u = queue[i]
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if forb[v] or mark[v] == stamp:
                    continue
                if coin(sk, e, p[e]):
                    mark[v] = stamp
                    queue[tail] = v
                    tail += 1
        head = end
    return tail - nF


@njit(cache=True)
def evaluate_index(indptr, indices, p, rev, F, forb, key, theta, C, H, tau, b, stop=np.inf):
    """Spread of the priced index rule on ``theta`` samples; gives up (all values infinite) once the sum exceeds ``stop``."""
    n=len(indptr)-1
    mark = np.zeros(n, np.int64)
    cl = np.zeros(n, np.int64)
    q = np.empty(n + 1, np.int64)
    X = np.empty(2 * n + 2, np.int64)
    lq = np.empty(n)
    sub = np.empty(n)
    out=np.empty(theta)
    total=0.0
    for s in range(theta):
        out[s]=_sim_index(indptr,indices,p,rev,F,forb,mark,s+1,q,subkey(key,s),C,H,tau,b,lq,sub,cl,X)
        total+=out[s]
        if total>stop:
            out[:]=np.inf
            break
    return out

# ----------------------------------------------- source-integrated greedy (one-shot baseline) ---
@njit(inline="always")
def unit(skey, e):
    return (_mix(U(skey) + U(e + 1) * _C1) >> U(11)) * 1.1102230246251565e-16


@njit(cache=True)
def source_integrated_greedy(indptr,indices,p,rev,F,forb,key,P0,b):
    """Source-integrated greedy written from the published description: conditional common-path coverage of
    uniformly drawn targets, source-edge outcomes integrated out, greedy weighted coverage."""
    n=len(indptr)-1
    lq=np.zeros(n); near=np.zeros(n,np.bool_); nn=0
    for u in F:
        for e in range(indptr[u],indptr[u+1]):
            v=indices[e]
            if forb[v] or p[e]<=0: continue
            if not near[v]: near[v]=True; nn+=1
            lq[v]+=np.log(max(1e-12,1-p[e]))
    if nn<=b: return np.flatnonzero(near)
    # R*: vertices reachable from the entries
    q=np.empty(n,np.int64); t=0; seen=near.copy()
    for v in range(n):
        if near[v]: q[t]=v; t+=1
    h=0
    while h<t:
        u=q[h]; h+=1
        for e in range(indptr[u],indptr[u+1]):
            v=indices[e]
            if not forb[v] and not seen[v] and p[e]>0: seen[v]=True; q[t]=v; t+=1
    M=t; T=P0 if P0<M else M*(P0//M)
    no=np.zeros(T+1,np.int64); N=np.empty(1<<20,np.int32); PA=np.empty(1<<20,np.int32); MS=np.empty(1<<20,np.float64); tot=0
    loc=np.full(n,-1,np.int64); G=np.zeros(n); cnt=np.zeros(n+1,np.int64)
    nodes=np.empty(n,np.int64); ep=np.zeros(n+1,np.int64); tg=np.empty(4096,np.int64)
    W=(np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(n+2,np.int64),np.empty(len(indices)+2,np.int64))
    blk=np.zeros(n,np.bool_); size=np.zeros(n,np.int64); par=np.zeros(n,np.int64); lf=np.zeros(n)
    for s in range(T):
        sk=subkey(key,s)
        r=q[np.int64(unit(sk,len(p)+1)*M)] if P0<M else q[s%M]
        nodes[0]=r; loc[r]=0; k=1; h=0; ne=0; tl=lq[r]
        while h<k:
            u=nodes[h]; ep[h]=ne
            for e in range(indptr[u],indptr[u+1]):
                v=indices[e]; f=rev[e]          # arc v->u
                if forb[v] or f<0 or not coin(sk,f,p[f]): continue
                if loc[v]<0: loc[v]=k; nodes[k]=v; k+=1; tl+=lq[v]
                if ne>=len(tg): tg=_grow(tg,ne+1)
                tg[ne]=loc[v]; ne+=1
            h+=1
        ep[k]=ne
        for i in range(k): loc[nodes[i]]=-1
        if tl<0:
            _dominator_sizes(0,k,1,nodes,ep,tg,blk,size,W,par)
            for i in range(k): lf[i]=lq[nodes[i]]
            for i in range(k-1,0,-1): lf[par[i]]+=lf[i]
            if tot+k>=len(N): N=_grow(N,tot+k+1); PA=_grow(PA,tot+k+1); MS=_grow(MS,tot+k+1)
            m0=tot
            for i in range(k):                     # c_v = O_v eta_v ; zero-mass vertices dropped
                c=np.exp(tl-lf[i])-np.exp(tl)
                if c>1e-12:
                    size[i]=tot-m0; N[tot]=nodes[i]; MS[tot]=c; PA[tot]=-1 if i==0 else size[par[i]]
                    G[nodes[i]]+=c; cnt[nodes[i]+1]+=1; tot+=1
        no[s+1]=tot
    for v in range(n): cnt[v+1]+=cnt[v]
    fill=cnt[:-1].copy(); ws=np.empty(tot,np.int32); wi=np.empty(tot,np.int64)
    for s in range(T):
        for i in range(no[s],no[s+1]):
            v=N[i]; ws[fill[v]]=s; wi[fill[v]]=i; fill[v]+=1
    out=np.empty(b,np.int64); d=np.zeros(n+1,np.bool_)
    for j in range(b):
        x=np.argmax(G)
        if G[x]<=1e-9: return out[:j]
        out[j]=x
        for a in range(cnt[x],cnt[x+1]):
            s=ws[a]; i0=wi[a]; c=MS[i0]
            if c<=0: continue
            b0=no[s]; i=PA[i0]
            while i>=0: MS[b0+i]-=c; G[N[b0+i]]-=c; i=PA[b0+i]
            G[x]-=c; MS[i0]=0
            for i in range(i0-b0,no[s+1]-b0): d[i]=False
            d[i0-b0]=True
            for i in range(i0-b0+1,no[s+1]-b0):
                pa=PA[b0+i]
                if pa>=i0-b0 and d[pa]:
                    d[i]=True; G[N[b0+i]]-=MS[b0+i]; MS[b0+i]=0
        G[x]=0
    return out


@njit(cache=True)
def _evaluate(indptr, indices, p, rev, F, forb, key, theta, kind, P, w, tau, C, H, b):
    if kind == 2:
        return evaluate_index(indptr, indices, p, rev, F, forb, key, theta, C, H, tau, b)
    return evaluate(indptr, indices, p, F, forb, key, theta, kind, P if kind == 0 else P[:0], w, tau, b)


@njit(cache=True)
def tolerance_path(indptr, indices, p, live, seeds, theta, theta0, key):
    """Expected final number of active vertices estimated in every round of the unblocked cascade.

    Uses the samples that ``episode`` draws for the tolerance rule while it has not blocked anything, so the first round in
    which a tolerance is exceeded can be read off once for all tolerances and budgets."""
    n = len(indptr) - 1
    known = np.zeros(n, np.bool_)
    known[seeds] = True
    F = seeds.copy()
    total = len(seeds)
    out = np.empty(n + 1)
    t = 0
    while len(F) > 0:
        th = theta0 if t == 0 else 4 * theta
        S = build_samples(indptr, indices, p, F, known, subkey(subkey(key, 1000 + t), 1), th)
        out[t] = total + (S[0][th] - th * len(F)) / th
        new = np.empty(n, np.int64)
        k = 0
        for u in F:
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if live[e] and not known[v]:
                    known[v] = True
                    new[k] = v
                    k += 1
        F = new[:k].copy()
        total += k
        t += 1
    return out[:t]


@njit(cache=True)
def state_at(indptr, indices, live, seeds, t):
    """Active set, frontier and number of active vertices of the unblocked cascade at the start of round t."""
    known = np.zeros(len(indptr) - 1, np.bool_)
    known[seeds] = True
    F = seeds.copy()
    total = len(seeds)
    for _ in range(t):
        new = np.empty(len(known), np.int64)
        k = 0
        for u in F:
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if live[e] and not known[v]:
                    known[v] = True
                    new[k] = v
                    k += 1
        F = new[:k].copy()
        total += k
    return known, F, total


# ---------------------------------------------------------------- episodes ---
@njit(cache=True)
def episode(indptr, indices, p, live, seeds, budget, policy, plan0, theta, key, margin=1.0, k_per_round=1, alpha=0.0,
            lam_rule=0, n_tau=12, delay=0, horizon=0, detect=1.0, theta_check=0, theta0=0, classes=15,
            max_rounds=100000):
    """Run one policy on one realized cascade.

    margin       a replacement must improve the held-out mean by more than margin * SE
    lam_rule     shadow price for the push-down rule: 0 smallest marginal saving, 1 mean, 2 median, 3 value of the (b+1)-th unit
    delay        blocks take effect after this many rounds
    horizon      lazily commit planned vertices up to horizon extra hops ahead of the frontier (horizon >= delay keeps
                 lazy commitment equivalent to ordering the plan at time 0)
    detect       probability per round that an active, still undetected vertex is detected
    theta_check  > 0: re-estimate every accepted replacement on this many independent samples (diagnostic only)

    classes      policy 7 only, bit mask of challenger families: 1 greedy plan, 2 GreedyReplace plan, 4 savings
                 thresholds, 8 priced index

    theta0       sample size of the re-planning competitors (policies 4-6) in round 0; later rounds use 4*theta, which is
                 what policy 7 draws per round (selection + held-out)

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
    rev = revmap(indptr, indices) if policy == 7 else noplan
    noarr = np.zeros(0)
    C, H = noarr, noarr
    last_price, last_r = 0.0, 0.0
    nomark = np.zeros(n, np.int64)
    expo = np.zeros(n, np.bool_)
    while len(front) > 0 and t < max_rounds:
        act = noplan
        if left > 0 and len(F) > 0:
            for v in range(n):
                forb[v] = known[v] or ordered[v]
            rk = subkey(key, 1000 + t)
            if policy == 0:
                if t == k_per_round - 1:  # one-shot plan, by default in round 0
                    act = P
            elif policy == 8 and t < k_per_round:
                pass  # known to be within tolerance (see tolerance_path)
            elif policy >= 4 and policy != 7:
                th = theta if theta0 == 0 else (theta0 if t == 0 else 4 * theta)
                S = build_samples(indptr, indices, p, F, forb, subkey(rk, 1), th)
                nsamp += th
                want = left if policy != 5 else min(left, k_per_round)
                tol = alpha if policy == 6 else -1.0
                if policy == 8:  # tolerance on the expected final number of active vertices (seeds and past activations included)
                    tol = max(-1.0, alpha - len(seeds) - spread)
                act, marg, _, _ = greedy(n, F, S, want, tol)
            else:
                if kind == 0:
                    keep = np.array([v for v in P if not forb[v]], dtype=np.int64)
                    P = keep
                if policy == 7:
                    pk, hk = subkey(rk, 1), subkey(rk, 2)
                    te = 2 * theta
                    P1, w1 = noplan, noarr
                    if classes & 7:
                        S = build_samples(indptr, indices, p, F, forb, pk, theta)
                        P1, m1, w1, _ = greedy(n, F, S, left, -1.0)
                    best, c_kind, c_tau, c_C, c_H = np.inf, 0, 0.0, noarr, noarr
                    if classes & 1 or classes == 2:
                        best = evaluate(indptr, indices, p, F, forb, pk, te, 0, P1, w1, 0.0, left).mean()
                    if classes & 2:
                        P2 = greedy_replace(indptr, indices, F, S, left)
                        m = evaluate(indptr, indices, p, F, forb, pk, te, 0, P2, w1, 0.0, left).mean()
                        if m < best - 1e-12:
                            best, P1 = m, P2
                    if classes & 4:
                        top = w1.max()
                        for j in range(n_tau):
                            tj = top * 0.5 ** j
                            if tj < 0.25:
                                break
                            m = evaluate(indptr, indices, p, F, forb, pk, te, 1, noplan, w1, tj, left).mean()
                            if m < best - 1e-12:
                                best, c_kind, c_tau = m, 1, tj
                    if classes & 8:
                        # Candidates are abandoned as soon as they are known to be worse than the best one, or than last
                        # round's choice, which is evaluated first. The result is the same as with full evaluation.
                        cap = np.inf
                        Cp, Hp = noarr, noarr
                        if last_price > 0:
                            Hp = np.zeros(n)
                            Cp = price_index(indptr, indices, p, rev, forb, last_price, 1000, Hp)
                            cap = evaluate_index(indptr, indices, p, rev, F, forb, pk, te, Cp, Hp, last_r * last_price, left).mean()
                        best0 = best
                        for attempt in range(2):
                            price = 0.125
                            seen = best0 < np.inf
                            c_price, c_r = 0.0, 0.0
                            while price < n:
                                price *= 2
                                if price == last_price:
                                    C1, H1 = Cp, Hp
                                else:
                                    H1 = np.zeros(n)
                                    C1 = price_index(indptr, indices, p, rev, forb, price, 1000, H1)
                                if 1.0 + H1.max() < 0.5 * price and seen:
                                    break  # no vertex is worth this price
                                for r in (0.5, 1.0):
                                    m = evaluate_index(indptr, indices, p, rev, F, forb, pk, te, C1, H1, r * price, left, min(best, cap) * te + 1e-6).mean()
                                    seen = True
                                    if m < best - 1e-12:
                                        best, c_kind, c_tau, c_C, c_H = m, 2, r * price, C1, H1
                                        c_price, c_r = price, r
                            if best <= cap + 1e-9:
                                break
                            cap = np.inf  # last round's price is no longer on the grid: evaluate again without it
                        if c_price > 0:
                            last_price, last_r = c_price, c_r
                    old = _evaluate(indptr, indices, p, rev, F, forb, hk, te, kind, P, w, tau, C, H, left)
                    new = _evaluate(indptr, indices, p, rev, F, forb, hk, te, c_kind, P1, w1, c_tau, c_C, c_H, left)
                    nsamp += 2 * te
                    tests += 1
                    d = old - new
                    sd = np.sqrt(((d - d.mean()) ** 2).sum() / (te - 1))
                    bound += sd / (2 * np.sqrt(te))
                    if d.mean() > margin * sd / np.sqrt(te) and d.mean() > 0:
                        swaps += 1
                        if theta_check > 0:
                            ck = subkey(rk, 3)
                            diff = (_evaluate(indptr, indices, p, rev, F, forb, ck, theta_check, kind, P, w, tau, C, H, left)
                                    - _evaluate(indptr, indices, p, rev, F, forb, ck, theta_check, c_kind, P1, w1, c_tau, c_C, c_H, left)).mean()
                            if diff < 0:
                                bad += 1
                                regret -= diff
                        kind, P, w, tau, C, H = c_kind, P1, w1, c_tau, c_C, c_H
                lam = 0.0
                if policy != 7 and (t > 0 or policy == 3 or policy == 2):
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
                if kind >= 1:
                    thr_rounds += 1 if kind == 1 else 1000  # rounds under a savings threshold + 1000 * rounds under the index
                # exposure of the frontier's out-neighbours
                X = np.empty(n, np.int64)
                nx = 0
                for u in F:
                    for e in range(indptr[u], indptr[u + 1]):
                        v = indices[e]
                        if forb[v]:
                            continue
                        if not expo[v]:
                            expo[v] = True
                            X[nx] = v
                            nx += 1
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
                elif kind == 2:
                    X2 = np.empty(2 * n + 2, np.int64)
                    nc = _index_choice(indptr, indices, p, rev, F, 0, len(F), forb, nomark, 1, C, H, tau, left, np.empty(n), np.empty(n),
                                       np.zeros(n, np.int64), X2)
                    for i in range(nc):
                        chosen[i] = X2[len(X2) - 1 - i]
                else:
                    X[:nx] = np.sort(X[:nx])  # ties in favor of the smallest index, as in _sim
                    val = np.empty(nx)
                    for i in range(nx):
                        v = X[i]
                        val[i] = (1.0 - qv[v]) * w[v]
                    for i in np.argsort(-val, kind="mergesort"):
                        if val[i] < tau or nc >= left:
                            break
                        chosen[nc] = X[i]
                        nc += 1
                for i in range(nx):
                    qv[X[i]] = 1.0
                    expo[X[i]] = False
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
