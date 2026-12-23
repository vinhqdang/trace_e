from itertools import combinations

import numpy as np
import pytest

from trace_e.adaptive import delayed as D
from trace_e.adaptive import engine as E
from trace_e.graphs import CSRGraph, load_network, to_csr


def _graph(seed, p=0.4, name="ws:60:k=4:p=0.1"):
    g = to_csr(load_network(name, seed=seed))
    g.weights[:] = p
    return g


def _known(g, F):
    k = np.zeros(g.n, bool)
    k[F] = True
    return k


@pytest.mark.parametrize("ell", [0, 1, 2])
def test_greedy_first_pick_is_best_single_block(ell):
    """The first pick minimizes the sampled delayed spread over all single vertices."""
    for r in range(8):
        g = _graph(r)
        F = np.array([3, 30])
        kn, eff = _known(g, F), np.full(g.n, D.NEVER)
        eff[10], eff[12] = 0, min(1, ell)   # pending blocks
        a = (g.indptr, g.indices, g.weights, F, kn, eff, ell)
        P = D.plan_greedy(*a, np.uint64(r), 60, 1)
        val = lambda S: D.evaluate(*a, np.array(S, dtype=np.int64), np.uint64(r), 60).mean()
        assert abs(val(P) - min(val([v]) for v in range(g.n) if not kn[v])) < 1e-9


@pytest.mark.parametrize("ell", [0, 1, 2])
def test_episode_without_replanning_equals_ordering_at_once(ell):
    rng = np.random.default_rng(1)
    g = _graph(1, 0.55, "ws:200:k=4:p=0.1")
    for r in range(40):
        F = np.sort(rng.choice(g.n, 4, replace=False))
        P = rng.choice(np.setdiff1d(np.arange(g.n), F), 20, replace=False)
        live = rng.random(len(g.indices)) < g.weights
        a = E.episode(g.indptr, g.indices, g.weights, live, F, 20, 0, P, 10, np.uint64(r), delay=ell)
        b = D.episode(g.indptr, g.indices, g.weights, live, F, 20, P, 10, np.uint64(r), ell, replan=False)
        assert a[0] == b[0] and b[1] <= 20


def test_zero_delay_agrees_with_engine():
    g = _graph(2)
    F = np.array([0, 20])
    kn, eff = _known(g, F), np.full(g.n, D.NEVER)
    S = E.build_samples(g.indptr, g.indices, g.weights, F, kn, np.uint64(4), 200)
    a = E.greedy(g.n, F, S, 5, -1.0)[0]
    b = D.plan_greedy(g.indptr, g.indices, g.weights, F, kn, eff, 0, np.uint64(4), 200, 5)
    assert (a == b).all()
    x = E.evaluate(g.indptr, g.indices, g.weights, F, kn, np.uint64(5), 100, 0, a, np.zeros(g.n), 0.0, 5)
    y = D.evaluate(g.indptr, g.indices, g.weights, F, kn, eff, 0, a, np.uint64(5), 100)
    assert (x == y).all()


def test_replanning_respects_budget_and_helps_on_average():
    rng = np.random.default_rng(5)
    g = _graph(3, 0.45, "ws:200:k=4:p=0.1")
    s0 = s1 = 0
    for r in range(60):
        F = np.sort(rng.choice(g.n, 4, replace=False))
        kn, eff = _known(g, F), np.full(g.n, D.NEVER)
        P = D.plan_greedy(g.indptr, g.indices, g.weights, F, kn, eff, 1, np.uint64(r), 200, 8)
        live = rng.random(len(g.indices)) < g.weights
        a = D.episode(g.indptr, g.indices, g.weights, live, F, 8, P, 200, np.uint64(r), 1, replan=False)
        b = D.episode(g.indptr, g.indices, g.weights, live, F, 8, P, 200, np.uint64(r), 1)
        assert b[1] <= 8
        s0, s1 = s0 + a[0], s1 + b[0]
    assert s1 < s0
