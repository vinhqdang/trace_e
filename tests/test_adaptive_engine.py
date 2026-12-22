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
    """DEFER-B realizes the waiting policy where it wins and the one-shot plan where waiting loses (Theorem 2 family)."""
    for (D, L, p, b), waits in {(4, 50, 0.1, 1): True, (2, 1, 0.4, 1): False}.items():
        g = instance(D, L, p)
        rng = np.random.default_rng(1)
        s = np.array([0])
        tot = {1: 0.0, 3: 0.0}
        reps = 4000
        for r in range(reps):
            live = rng.random(len(g.indices)) < g.weights
            for pol in tot:
                tot[pol] += E.episode(g.indptr, g.indices, g.weights, live, s, b, pol, np.array([1]), 200, np.uint64(r))[0]
        one = (D - 1) * p * (L + 1)
        wait = D * p + L * (D * p - 1 + (1 - p) ** D)
        se = 1.0 * (L + 1) / np.sqrt(reps)
        assert abs(tot[1] / reps - one) < 4 * se
        assert abs(tot[3] / reps - (wait if waits else one)) < 4 * se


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
