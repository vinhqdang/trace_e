"""Differential tests of the compiled engine against the reference Python implementations and closed forms."""
import numpy as np
import pytest

from trace_e.adaptive import engine as E
from trace_e.blocking.imin import SampleSet, advanced_greedy, greedy_replace, lsbm
from trace_e.graphs import CSRGraph, load_network, to_csr
from trace_e.sequential.containers import reach_count
from scripts.adaptivity_gap import instance


def lives_from_hash(g, key, theta):
    out = []
    for s in range(theta):
        sk = np.uint64(E.subkey(np.uint64(key), s))
        out.append(np.array([E.coin(sk, e, g.weights[e]) for e in range(len(g.indices))], dtype=bool))
    return out


@pytest.mark.parametrize("net,p", [("karate", 0.2), ("ws:120:k=4:p=0.1", 0.5), ("ba:150:m=2", 0.3), ("tree:100", 0.7)])
def test_planners_match_reference(net, p):
    g = to_csr(load_network(net, seed=3))
    g.weights[:] = p
    rng = np.random.default_rng(0)
    for rep in range(3):
        F = np.sort(rng.choice(g.n, 4, replace=False)).astype(np.int64)
        forb = np.zeros(g.n, bool)
        forb[F] = True
        key = np.uint64(17 + rep)
        S = E.build_samples(g.indptr, g.indices, g.weights, F, forb, key, 20)
        picks, marg, w, r = E.greedy(g.n, F, S, 5)
        lives = lives_from_hash(g, key, 20)
        R = SampleSet(g, F, 20, rng, lives=lives)
        assert list(picks) == advanced_greedy(R, 5)
        ev = E.evaluate(g.indptr, g.indices, g.weights, F, forb, key, 20, 0, picks, w, 0.0, 5)
        f2 = forb.copy()
        f2[picks] = True
        assert list(ev) == [reach_count(g, lv, F, f2) for lv in lives]
        assert abs(r - marg.sum() - ev.mean()) < 1e-9
        for mine, ref in ((E.greedy_replace(g.indptr, g.indices, F, S, 5), greedy_replace), (E.lsbm(g.n, F, S, 5), lsbm)):
            R = SampleSet(g, F, 20, rng, lives=lives)
            theirs = [v for v in ref(R, 5)]
            assert set(mine) == set(theirs)


def test_coins_are_uniform():
    sk = np.uint64(E.subkey(np.uint64(5), 3))
    x = np.array([E.coin(sk, e, 0.3) for e in range(200000)])
    assert abs(x.mean() - 0.3) < 0.005


def test_star_closed_forms():
    """DEFER realizes the waiting policy where it wins and the one-shot plan where waiting loses (Theorem 2 family)."""
    for (D, L, p, b), waits in {(4, 50, 0.1, 1): True, (2, 1, 0.4, 1): False}.items():
        g = instance(D, L, p)
        rng = np.random.default_rng(1)
        s = np.array([0])
        tot = {1: 0.0, 3: 0.0, 7: 0.0}
        reps = 2500
        for r in range(reps):
            live = rng.random(len(g.indices)) < g.weights
            for pol in tot:
                tot[pol] += E.episode(g.indptr, g.indices, g.weights, live, s, b, pol, np.array([1]), 200, np.uint64(r), classes=8)[0]
        one = (D - 1) * p * (L + 1)
        wait = D * p + L * (D * p - 1 + (1 - p) ** D)
        se = 1.0 * (L + 1) / np.sqrt(reps)
        assert abs(tot[1] / reps - one) < 4 * se
        assert abs(tot[3] / reps - (wait if waits else one)) < 4 * se
        assert abs(tot[7] / reps - (wait if waits else one)) < 4 * se


def test_lazy_commitment_equals_blocking_at_time_zero():
    """Lemma 1: with replacement disabled (infinite margin), DEFER-nopush equals removing the plan at time 0."""
    g = to_csr(load_network("ws:200:k=4:p=0.1", seed=1))
    g.weights[:] = 0.5
    rng = np.random.default_rng(2)
    for r in range(30):
        F = np.sort(rng.choice(g.n, 5, replace=False))
        P = rng.choice(np.setdiff1d(np.arange(g.n), F), 12, replace=False)
        live = rng.random(len(g.indices)) < g.weights
        a = E.episode(g.indptr, g.indices, g.weights, live, F, 12, 0, P, 10, np.uint64(r))
        b = E.episode(g.indptr, g.indices, g.weights, live, F, 12, 1, P, 10, np.uint64(r), margin=1e18)
        assert a[0] == b[0] and b[1] <= a[1]


def test_benders_matches_enumeration():
    from itertools import combinations
    from trace_e.adaptive.benders import solve
    g = to_csr(load_network("ws:16:k=4:p=0.2", seed=4))
    g.weights[:] = 0.4
    F = np.array([0, 7])
    forb = np.zeros(g.n, bool)
    forb[F] = True
    for b in (1, 2, 3):
        B, val, lb, it, _, ok = solve(g, g.weights, F, b, 15, 11)
        w = np.zeros(g.n)
        best = min(E.evaluate(g.indptr, g.indices, g.weights, F, forb, np.uint64(11), 15, 0, np.array(c), w, 0.0, b).mean()
                   for c in combinations([v for v in range(g.n) if v not in F], b))
        assert ok and abs(val - best) < 1e-9 and abs(lb - best) < 1e-6


@pytest.mark.parametrize("d", [1, 2, 3])
def test_lookahead_compensates_delay(d):
    """With delay d, ordering a planned vertex once it is within d+1 hops equals ordering the whole plan at time 0."""
    g = to_csr(load_network("ws:200:k=4:p=0.1", seed=1))
    g.weights[:] = 0.6
    rng = np.random.default_rng(3)
    differs = 0
    for r in range(40):
        F = np.sort(rng.choice(g.n, 5, replace=False))
        P = rng.choice(np.setdiff1d(np.arange(g.n), F), 25, replace=False)
        live = rng.random(len(g.indices)) < g.weights
        a = E.episode(g.indptr, g.indices, g.weights, live, F, 25, 0, P, 10, np.uint64(r), delay=d)
        b = E.episode(g.indptr, g.indices, g.weights, live, F, 25, 1, P, 10, np.uint64(r), margin=1e18, delay=d, horizon=d)
        c = E.episode(g.indptr, g.indices, g.weights, live, F, 25, 1, P, 10, np.uint64(r), margin=1e18, delay=d)
        assert a[0] == b[0] and b[1] <= a[1]
        differs += c[0] != a[0]
    assert differs > 0  # without look-ahead the equality fails


def _random_graph(n, m, tree, seed):
    import networkx as nx
    G = nx.random_labeled_tree(n, seed=seed) if tree else nx.gnm_random_graph(n, m, seed=seed)
    rng = np.random.default_rng(seed)
    ip, ix, p = [0], [], []
    for u in range(n):
        for v in sorted(G[u]):
            ix.append(v)
            p.append(rng.uniform(0.1, 0.95))
        ip.append(len(ix))
    return np.array(ip), np.array(ix, dtype=np.int64), np.array(p)


def _cost(ip, ix, p, C, H, rev, tau, lam, F, known):
    """Exact expected activations plus lam per block of the unbudgeted index rule, by recursion over histories."""
    from itertools import product
    q, sub = {}, {}
    for u in F:
        for e in range(ip[u], ip[u + 1]):
            v = ix[e]
            if v not in known:
                q[v] = q.get(v, 1.0) * (1 - p[e])
                sub[v] = sub.get(v, 0.0) + C[rev[e]]
    blocked = [v for v in q if (1 - q[v]) * (1 + H[v] - sub[v]) >= tau]
    rest = [v for v in q if v not in blocked]
    c = lam * len(blocked)
    for o in product((0, 1), repeat=len(rest)):
        pr = np.prod([1 - q[v] if x else q[v] for v, x in zip(rest, o)]) if rest else 1.0
        W = tuple(v for v, x in zip(rest, o) if x)
        if W and pr > 0:
            c += pr * (len(W) + _cost(ip, ix, p, C, H, rev, tau, lam, W, known | set(blocked) | set(W)))
    return c


def _optimal(ip, ix, p, lam, F, known):
    from itertools import combinations, product
    q = {}
    for u in F:
        for e in range(ip[u], ip[u + 1]):
            if ix[e] not in known:
                q[ix[e]] = q.get(ix[e], 1.0) * (1 - p[e])
    best = np.inf
    for r in range(len(q) + 1):
        for A in combinations(q, r):
            rest = [v for v in q if v not in A]
            c = lam * r
            for o in product((0, 1), repeat=len(rest)):
                W = tuple(v for v, x in zip(rest, o) if x)
                if W:
                    c += np.prod([1 - q[v] if x else q[v] for v, x in zip(rest, o)]) * (len(W) + _optimal(ip, ix, p, lam, W, known | set(A) | set(W)))
            best = min(best, c)
    return best


@pytest.mark.parametrize("tree", [True, False])
def test_priced_index_theorem(tree):
    """Fixed point; cost of the index rule <= potential on any graph; equality with the optimum on trees."""
    for seed in range(8):
        ip, ix, p = _random_graph(7 if tree else 6, 8, tree, seed)
        n = len(ip) - 1
        rev, forb = E.revmap(ip, ix), np.zeros(n, bool)
        forb[0] = True
        for lam in (0.5, 1.3, 3.0):
            H = np.zeros(n)
            C = E.price_index(ip, ix, p, rev, forb, lam, 5000, H)
            for u in range(1, n):
                for e in range(ip[u], ip[u + 1]):
                    v = ix[e]
                    want = 0.0 if v == 0 else min(lam, p[e] * (1 + sum(C[f] for f in range(ip[v], ip[v + 1]) if ix[f] != u)))
                    assert abs(C[e] - want) < 0.01 * lam
            phi = sum(min(lam, p[e] * (1 + H[ix[e]])) for e in range(ip[0], ip[1]))
            cost = _cost(ip, ix, p, C, H, rev, lam, lam, (0,), {0})
            assert cost <= phi * 1.01 + 1e-9
            if tree:
                assert abs(cost - phi) < 0.01 * lam * n
                assert abs(_optimal(ip, ix, p, lam, (0,), frozenset({0})) - phi) < 0.01 * lam * n


def test_source_integrated_greedy():
    """The one-shot 2026 baseline: its first pick is the best single vertex; its plan is no worse than greedy on the same bound."""
    g = to_csr(load_network("euroroad"))
    g.weights[:] = 0.6
    rng = np.random.default_rng(5)
    a = b = 0.0
    z = np.zeros(g.n)
    rev = E.revmap(g.indptr, g.indices)
    for r in range(6):
        F = np.sort(rng.choice(g.n, 5, replace=False)).astype(np.int64)
        forb = np.zeros(g.n, bool)
        forb[F] = True
        S = E.build_samples(g.indptr, g.indices, g.weights, F, forb, np.uint64(r + 1), 4000)
        ev = lambda P, k: E.evaluate(g.indptr, g.indices, g.weights, F, forb, np.uint64(99), 4000, 0, P, z, 0.0, k).mean()
        sig = lambda k: E.source_integrated_greedy(g.indptr, g.indices, g.weights, rev, F, forb, np.uint64(r + 1), 16384, k)
        assert ev(sig(1), 1) < 1.02 * ev(E.greedy(g.n, F, S, 1, -1.0)[0], 1)  # for one vertex the bound is exact
        a += ev(sig(8), 8)
        b += ev(E.lsbm(g.n, F, S, 8), 8)
    assert a < 1.05 * b


def test_planning_samples_are_charged_even_if_ag_wins():
    from trace_e.adaptive import bench
    cfg = {**bench.DEFAULTS, "network": "karate", "prob": "const", "r0": 1.2, "n_seeds": 2, "budgets": [3], "draws": 1, "theta": 20, "theta0": 50, "theta_sig": 640,
           "policies": ["none", "best1", "deferI", "ag_eq"], "max_eq": 40000, "seed": 1}
    bench.setup(cfg)
    for i in range(8):
        R = bench._instance((cfg, i))
        assert R[2, 0, 0, 3] >= 2 * 50 + 640
        assert R[3, 0, 0, 3] >= R[2, 0, 0, 3]
