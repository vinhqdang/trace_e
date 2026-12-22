"""Statistics of the revised study: the seed set is the unit of analysis.

For a contrast A vs B in one cell and budget, the realized cascades of a seed set are averaged first, giving one
paired difference per seed set. Reported: relative reduction 1 - mean(A)/mean(B) with a seed-set bootstrap 95% CI,
the paired standardized effect d_z = mean/sd, and a two-sided studentized sign-flip p-value. Families of p-values are
adjusted by Holm (family-wise error) and Benjamini-Hochberg (false discovery rate).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import bench

FLIPS, BOOT = 50000, 5000


def contrast(a, b, seed=0):
    """a, b: arrays [seed set] of mean spreads."""
    rng = np.random.default_rng(seed)
    d = b - a
    n = len(d)
    sd = d.std(ddof=1)
    if sd < 1e-12:
        p = 1.0
    else:
        t = abs(d.mean()) / (sd / n ** 0.5)
        ss = (d ** 2).sum()
        cnt = 0
        for _ in range(FLIPS // 5000):
            m = (rng.integers(0, 2, (5000, n), dtype=np.int8) * 2 - 1) @ d / n
            s = np.sqrt(np.maximum(ss - n * m ** 2, 1e-300) / (n - 1))
            cnt += int((np.abs(m) / (s / n ** 0.5) >= t - 1e-9).sum())
        p = (cnt + 1) / (FLIPS + 1)
    ix = rng.integers(0, n, (BOOT, n))
    ma, mb = a[ix].mean(1), b[ix].mean(1)
    rel = 1 - ma / np.where(mb > 0, mb, np.nan)
    diff = mb - ma
    return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), diff=d.mean(), diff_lo=np.quantile(diff, 0.025), diff_hi=np.quantile(diff, 0.975),
                rel=1 - a.mean() / b.mean() if b.mean() > 0 else np.nan, lo=np.nanquantile(rel, 0.025) if b.mean() > 0 else np.nan, hi=np.nanquantile(rel, 0.975) if b.mean() > 0 else np.nan, dz=d.mean() / sd if sd > 1e-12 else 0.0, p=p)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)[::-1]
    adj = np.minimum(1, np.minimum.accumulate(len(p) / (len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def cells(suite):
    for f in sorted(glob.glob(os.path.join(bench.OUT, suite, "*.npz"))):
        yield bench.load(f)


def table(suite, A, B, select=lambda c: True):
    """One row per cell and budget for the contrast A vs B, with family-wise and FDR adjusted p-values."""
    rows = []
    for c, R in cells(suite):
        P = c["policies"]
        if not select(c) or A not in P or B not in P:
            continue
        S = R[..., 0].mean(-1)  # policy, budget, seed set
        for j, b in enumerate(c["budgets"]):
            rows.append(dict(network=c["network"], prob=c["prob"], r0=c["r0"], net_seed=c["net_seed"], theta=c["theta"], world=str(c["world"]),
                             detect=c["detect"], delay=c["delay"], n_seeds=c["n_seeds"], seed_rule=c["seed_rule"], b=b, mean_p=c["mean_p"],
                             none=S[P.index("none"), j].mean() if "none" in P else np.nan, **contrast(S[P.index(A), j], S[P.index(B), j])))
    T = pd.DataFrame(rows)
    if len(T):
        T["holm"], T["bh"] = holm(T.p), bh(T.p)
    return T


def tally(T, alpha=0.05):
    return dict(cells=len(T), better=int(((T.holm < alpha) & (T["diff"] > 0)).sum()), worse=int(((T.holm < alpha) & (T["diff"] < 0)).sum()),
                bh_better=int(((T.bh < alpha) & (T["diff"] > 0)).sum()), bh_worse=int(((T.bh < alpha) & (T["diff"] < 0)).sum()),
                median_rel=float(T.rel.median()), min_rel=float(T.rel.min()), max_rel=float(T.rel.max()),
                pooled=float(1 - T.mean_a.sum() / T.mean_b.sum()))


def pooled(blocks, seed=0):
    """Pooled contrast over strata (networks). ``blocks``: one array per stratum with one normalized difference per seed set.
    Strata are weighted equally; sign flips are per seed set and the bootstrap resamples seed sets within strata."""
    rng = np.random.default_rng(seed)
    K = len(blocks)

    def t_of(M, V):  # rows of stratum means and variances of the mean
        return M.sum(1) / np.sqrt(np.maximum(V.sum(1), 1e-300))

    m = np.array([[x.mean() for x in blocks]])
    v = np.array([[x.var(ddof=1) / len(x) for x in blocks]])
    if v.sum() < 1e-24:
        return dict(mean=float(m.mean()), lo=float(m.mean()), hi=float(m.mean()), dz=0.0, p=1.0)
    t = abs(t_of(m, v)[0])
    cnt = 0
    for _ in range(FLIPS // 5000):
        M, V = np.empty((5000, K)), np.empty((5000, K))
        for k, x in enumerate(blocks):
            n = len(x)
            M[:, k] = (rng.integers(0, 2, (5000, n), dtype=np.int8) * 2 - 1) @ x / n
            V[:, k] = np.maximum((x ** 2).sum() - n * M[:, k] ** 2, 0) / (n - 1) / n
        cnt += int((np.abs(t_of(M, V)) >= t - 1e-9).sum())
    B = np.mean([x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1) for x in blocks], axis=0)
    a = np.concatenate(blocks)
    return dict(mean=float(m.mean()), lo=float(np.quantile(B, .025)), hi=float(np.quantile(B, .975)), dz=float(a.mean() / a.std(ddof=1)), p=(cnt + 1) / (FLIPS + 1))
