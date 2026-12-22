"""Rebuild every table, figure and quoted number of the DEFER paper from results/adaptive2/.

    python scripts/revision_report.py            # all parts whose raw results exist
    python scripts/revision_report.py main star  # selected parts

Writes paper/dajour-defer/tables/*.tex, paper/dajour-defer/figures/*.pdf and results/adaptive2/report.json.
"""
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from trace_e.adaptive import bench, stats
from trace_e.graphs import load_network, to_csr

PAPER = os.path.join(ROOT, "paper", "dajour-defer")
OUT = bench.OUT
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.5,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": .7,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": .6, "pdf.fonttype": 42, "legend.frameon": False})
NET = dict(powergrid="power-grid", euroroad="euroroad", cagrqc="ca-GrQc", cahepth="ca-HepTh", lastfmasia="LastFM-Asia", gnutella08="p2p-Gnutella08",
           emaileucore="email-Eu-core", wikivote="wiki-Vote", facebook="ego-Facebook", internetas="Internet-AS", highschool2013="highschool", karate="karate",
           dolphin="dolphin", iceland="iceland", socepinions1="soc-Epinions1", comdblp="com-DBLP")
FAM = [("grid:1024", "grid"), ("tree:1000", "random tree"), ("ws:1000:k=4:p=0.1", "small world"), ("rgg:1000:deg=6", "geometric"), ("er:1000:p=0.004", r"Erd\H{o}s--R\'enyi"), ("ba:1000:m=2", "scale free")]
POL = dict(none="none", proximity="Proximity", ag="AG", gr="GR", lsbm="LSBM", commit="COMMIT", nopush="DEFER-P", defer="DEFER-L", deferB="DEFER", ag_eq="AG-E",
           kR="$k$-R", aT=r"$\alpha$-T")
MODELS = [("wc", None, "Weighted cascade"), ("const", 0.8, "Constant, $R_0=0.8$"), ("const", 1.2, "Constant, $R_0=1.2$"), ("het", 1.2, "Heterogeneous, $R_0=1.2$")]
REP = {}


def tex(name, body):
    os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
    with open(os.path.join(PAPER, "tables", name + ".tex"), "w") as f:
        f.write(body)


def tabular(spec, head, rows):
    return "\\begin{tabular}{@{}" + spec + "@{}}\n\\hline\n\\up " + head + " \\\\\n\\hline\n\\up " + "\n".join(r if r.startswith("\\hline") else r + " \\\\" for r in rows) + "\n\\hline\n\\end{tabular}\n"


def fig(name, f):
    f.savefig(os.path.join(PAPER, "figures", name + ".pdf"), bbox_inches="tight")
    f.savefig(os.path.join(os.environ.get("FIGPNG", "/tmp"), name + ".png"), dpi=110, bbox_inches="tight")
    plt.close(f)


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def spread(suite):
    """[(config, {policy: array[budget, seed set] of mean spread}, raw array)]"""
    out = []
    for c, R in stats.cells(suite):
        S = R[..., 0].mean(-1)
        X = {p: S[i] for i, p in enumerate(c["policies"])}
        for fam in ("kR", "aT"):  # best variant in hindsight, per budget: favours the competitor
            v = [p for p in X if p.startswith(fam + "@")]
            if v:
                A = np.stack([X[p] for p in v])
                best = A.mean(-1).argmin(0)
                X[fam] = A[best, np.arange(A.shape[1])]
        out.append((c, X, R))
    return out


def _con(a):
    return stats.contrast(*a)


def contrasts(data, A, B):
    rows, jobs = [], []
    for c, X, _ in data:
        if A in X and B in X:
            for j, b in enumerate(c["budgets"]):
                rows.append(dict(network=c["network"], prob=c["prob"], r0=c["r0"], net_seed=c["net_seed"], theta=c["theta"], world=json.dumps(c["world"], sort_keys=True), detect=c["detect"],
                                 delay=c["delay"], n_seeds=c["n_seeds"], seed_rule=c["seed_rule"], b=b, none=X["none"][j].mean() if "none" in X else np.nan))
                jobs.append((X[A][j], X[B][j]))
    with Pool(int(os.environ.get("JOBS", os.cpu_count()))) as po:
        T = pd.concat([pd.DataFrame(rows), pd.DataFrame(po.map(_con, jobs, chunksize=4))], axis=1)
    T["holm"], T["bh"] = stats.holm(T.p), stats.bh(T.p)
    for k, d in (("pp", "diff"), ("pp_lo", "diff_lo"), ("pp_hi", "diff_hi")):  # difference in saved fraction (share of the spread without blocking)
        T[k] = T[d] / T["none"]
    return T


def net_stats(name, seed=0):
    g = to_csr(load_network(name, seed=seed))
    d = np.diff(g.indptr).astype(float)
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(g.n))
    G.add_edges_from(zip(np.repeat(np.arange(g.n), np.diff(g.indptr)).tolist(), g.indices.tolist()))
    com = nx.community.louvain_communities(G, seed=1)
    return dict(n=g.n, m=len(g.indices) // 2, mean=d.mean(), max=int(d.max()), het=(d ** 2).mean() / d.mean() ** 2, clust=nx.average_clustering(G), mod=nx.community.modularity(G, com))


TALLY_HEAD = r"Comparison & better & worse & better & worse & median & range & $d_z$"


def tally(T):
    return stats.tally(T) | dict(median_pp=float(T.pp.median()), min_pp=float(T.pp.min()), max_pp=float(T.pp.max()), pooled_pp=float(T["diff"].sum() / T.none.sum()),
                                 max_dz=float(T.dz.max()), min_dz=float(T.dz.min()), median_dz=float(T.dz.median()))


def tally_row(label, T):
    t = tally(T)
    return f"{label} & {t['better']} & {t['worse']} & {t['bh_better']} & {t['bh_worse']} & ${pct(t['median_pp'])}$ & $[{pct(t['min_pp'])},\\,{pct(t['max_pp'])}]$ & ${t['median_dz']:.2f}$"


def part_main():
    D = spread("main")
    comp = [("deferB", x) for x in ("ag_eq", "ag", "gr", "lsbm", "proximity", "commit", "kR", "aT", "nopush", "defer")] + [("nopush", x) for x in ("ag_eq", "ag", "kR", "aT")] + [("defer", "ag_eq"), ("deferB@small", "ag@small"), ("ag_eq", "ag"), ("ag", "ag@small")]
    T = {k: contrasts(D, *k) for k in comp}
    REP["main"] = {f"{a}|{b}": tally(t) for (a, b), t in T.items()}
    for (a, b), t in T.items():
        t.to_csv(os.path.join(OUT, "contrasts", f"main_{a}_vs_{b}.csv".replace("@", "_")), index=False)
    n = len(T[comp[0]])
    rows = [tally_row(f"DEFER vs {POL[b]}", T["deferB", b]) for b in ("ag_eq", "ag", "gr", "lsbm", "proximity", "commit", "kR", "aT", "nopush", "defer")]
    rows += ["\\hline"] + ["\\up " * (i == 0) + tally_row(f"DEFER-P vs {POL[b]}", T["nopush", b]) for i, b in enumerate(("ag_eq", "ag", "kR", "aT"))]
    rows += ["\\hline", "\\up " + tally_row("DEFER-L vs AG-E", T["defer", "ag_eq"])]
    tex("main_tally", tabular("lccccccc", f" & \\multicolumn{{2}}{{c}}{{Holm, of {n}}} & \\multicolumn{{2}}{{c}}{{FDR, of {n}}} & \\multicolumn{{3}}{{c}}{{difference in saved spread (pp), effect}} \\\\\n" + TALLY_HEAD, rows))
    P = T["deferB", "ag_eq"]
    REP["main_by_model"] = {f"{m}{r}": {b: tally(P[(P.prob == m) & (P.r0.isna() if r is None else P.r0 == r)]) for b in ["all"]} for m, r, _ in MODELS}
    nets = [x for x in NET if x in set(P.network)]
    f, ax = plt.subplots(1, 4, figsize=(7.2, 3.5), sharey=True)
    for a, (m, r, lab) in zip(ax, MODELS):
        for q, (b, col, mk) in enumerate(((5, BLUE, "o"), (20, ORANGE, "s"), (50, AQUA, "D"))):
            t = P[(P.prob == m) & (P.r0.isna() if r is None else P.r0 == r) & (P.b == b)].set_index("network")
            for i, x in enumerate(nets):
                if x in t.index:
                    z = t.loc[x]
                    y = -i + (1 - q) * .26
                    a.plot([100 * z.pp_lo, 100 * z.pp_hi], [y, y], color=col, lw=1.2, zorder=2)
                    a.plot(100 * z.pp, y, mk, ms=4.2, mfc=col if z.holm < .05 else "white", mec=col, mew=1, zorder=3, label=f"$b={b}$" if i == 0 and a is ax[0] else None)
        a.axvline(0, color=INK2, lw=.7)
        a.set_title(lab, fontsize=8.5)
        a.grid(axis="x")
        a.set_axisbelow(True)
        a.set_yticks([-i for i in range(len(nets))], [NET[x] for x in nets])
        a.tick_params(length=0)
    f.supxlabel("Spread saved by DEFER minus spread saved by AG-E (percentage points)", fontsize=8.5, color=INK2, y=0.0)
    h = [plt.Line2D([], [], color=c, marker=k, ms=4.2, lw=1.2, label=f"$b={b}$") for b, c, k in ((5, BLUE, "o"), (20, ORANGE, "s"), (50, AQUA, "D"))]
    f.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.02))
    f.tight_layout(rect=(0, 0, 1, .95), w_pad=.6)
    fig("fig_main_forest", f)
    show = ["proximity", "ag", "ag_eq", "gr", "lsbm", "commit", "kR", "aT", "nopush", "defer", "deferB"]
    rows = []
    for m, r, lab in MODELS:
        rows += ([] if not rows else ["\\hline"]) + [("\\up " if rows else "") + f"\\multicolumn{{{len(show) + 2}}}{{@{{}}l}}{{\\emph{{{lab}}}}}"]
        for x in nets:
            for c, X, _ in D:
                if c["network"] == x and c["prob"] == m and c["r0"] == r:
                    j = c["budgets"].index(20)
                    v = {p: 1 - X[p][j].mean() / X["none"][j].mean() for p in show}
                    top = max(round(100 * z, 1) for z in v.values())
                    rows.append(f"{NET[x]} & {X['none'][j].mean():.0f} & " + " & ".join((f"\\textbf{{{pct(v[p])}}}" if round(100 * v[p], 1) == top else pct(v[p])) for p in show))
    tex("main_levels", tabular("l" + "r" * (len(show) + 1), "Network & none & " + " & ".join(POL[p] for p in show), rows))
    rows = []
    for x in nets:
        s = net_stats(x)
        rows.append(f"{NET[x]} & {s['n']:,} & {s['m']:,} & {s['mean']:.1f} & {s['max']:,} & {s['het']:.1f} & {s['clust']:.2f} & {s['mod']:.2f}")
        REP.setdefault("nets", {})[x] = s
    tex("networks", tabular("lrrrrrrr", r"Network & $n$ & $m$ & mean deg. & max deg. & $\langle k^2\rangle/\langle k\rangle^2$ & clustering & modularity", rows))
    G = {}
    for p in ("nopush", "defer", "deferB"):  # diagnostics per run, averaged over cells
        G[p] = {k: float(np.mean([R[c["policies"].index(p), ..., i].mean() for c, _, R in D])) for i, k in enumerate(bench.METRICS)}
    G["thr_used"] = float(np.mean([(R[c["policies"].index("deferB"), ..., 9] > 0).mean() for c, _, R in D]))
    G["bound_rel"] = {p: float(np.median([(R[c["policies"].index(p), ..., 6].mean((1, 2)) / X["none"].mean(1)).max() for c, X, R in D])) for p in ("nopush", "deferB")}
    REP["main_diag"] = G


def part_star():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "star.json"))))
    g = T[T.L == 30]
    rows = []
    for _, z in g[(g.p.isin([.05, .1, .2, .4])) & g.b.isin([1, 2, 4, 8]) & g.Delta.isin([4, 16])].iterrows():
        rows.append(f"{int(z.Delta)} & {z.p:g} & {int(z.b)} & {z.one_shot:.2f} & {z.wait:.2f} & {z.optimum:.2f} & {z.nopush:.2f} & {z.defer:.2f} & {z.kR:.2f} & {z.deferB:.2f} ({z.deferB_se:.2f})")
    tex("star", tabular("rrrrrrrrrr", r"$\Delta$ & $p$ & $b$ & one-shot & waiting & optimum & DEFER-P & DEFER-L & $k$-R & DEFER", rows))
    z = lambda a, se: (T[a] - T.one_shot) / np.maximum(T[se], 1e-9)
    REP["star"] = dict(cells=len(T), wait_better=int((T.wait > T.one_shot + 1e-9).sum()),
                       defer_vs_opt_median=float((T.deferB / T.optimum).median()), defer_vs_opt_min=float((T.deferB / T.optimum).min()),
                       **{k + "_below_oneshot": int((z(k, k + "_se") < -3).sum()) for k in ("nopush", "defer", "deferB", "kR")},
                       **{k + "_above_oneshot": int((z(k, k + "_se") > 3).sum()) for k in ("nopush", "defer", "deferB", "kR")},
                       **{k + "_loss_max": float((1 - T[k] / T.one_shot).max()) for k in ("nopush", "defer", "deferB", "kR")},
                       max_gain=float((T.deferB / T.one_shot).max()), beats_kR=int(((T.deferB - T.kR) / np.hypot(T.deferB_se, T.kR_se) > 3).sum()))
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for a, (k, t) in zip(ax, (("deferB", "DEFER"), ("defer", "DEFER-L (local push-down rule)"))):
        for p, col, mk in ((.05, BLUE, "o"), (.1, ORANGE, "s"), (.2, AQUA, "D")):
            q = T[(T.p == p) & (T.L >= 5)]
            a.plot(q.optimum / q.one_shot, q[k] / q.one_shot, mk, ms=4.5, mfc=col, mec="white", mew=.6, label=f"$p={p:g}$", ls="none")
        q = T[(T.p == .4) & (T.L >= 5)]
        a.plot(q.optimum / q.one_shot, q[k] / q.one_shot, "^", ms=5, mfc="#f2a600", mec="white", mew=.6, label="$p=0.4$", ls="none")
        lim = [.6, T.optimum.div(T.one_shot).max() * 1.05]
        a.plot(lim, lim, color=INK2, lw=.7)
        a.axhline(1, color=BASE, lw=.7)
        a.set_xscale("log"); a.set_yscale("log")
        for s in (a.set_xticks, a.set_yticks):
            s([1, 2, 5, 10], ["1", "2", "5", "10"])
        a.minorticks_off()
        a.set_title(t, fontsize=8.5)
        a.set_xlabel("optimal adaptive saving / one-shot saving")
        a.grid(); a.set_axisbelow(True)
    ax[0].set_ylabel("achieved saving / one-shot saving")
    ax[0].legend(loc="upper left", fontsize=7.5)
    f.tight_layout()
    fig("fig_star", f)


def part_synthetic():
    D = spread("synthetic")
    comp = [("deferB", x) for x in ("ag_eq", "ag", "commit", "kR", "aT", "nopush", "defer")] + [("nopush", "ag_eq"), ("defer", "ag_eq")]
    T = {k: contrasts(D, *k) for k in comp}
    REP["synthetic"] = {f"{a}|{b}": tally(t) for (a, b), t in T.items()}
    for (a, b), t in T.items():
        t.to_csv(os.path.join(OUT, "contrasts", f"synthetic_{a}_vs_{b}.csv"), index=False)
    n = len(T[comp[0]])
    tex("synthetic_tally", tabular("lccccccc", f" & \\multicolumn{{2}}{{c}}{{Holm, of {n}}} & \\multicolumn{{2}}{{c}}{{FDR, of {n}}} & \\multicolumn{{3}}{{c}}{{difference in saved spread (pp), effect}} \\\\\n" + TALLY_HEAD,
                                   [tally_row(f"{POL[a]} vs {POL[b]}", T[a, b]) for a, b in comp]))
    P = T["deferB", "ag_eq"]
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    r0 = sorted(P.r0.unique())
    lim = max(.05, P.groupby(["network", "r0", "b"]).pp.mean().abs().max())
    for a, b in zip(ax, (5, 10, 20)):
        M = np.array([[P[(P.network == x) & (P.r0 == r) & (P.b == b)].pp.mean() for r in r0] for x, _ in FAM])
        sig = np.array([[(P[(P.network == x) & (P.r0 == r) & (P.b == b)].holm < .05).sum() for r in r0] for x, _ in FAM])
        im = a.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, f"{100 * M[i, j]:.1f}" + "*" * int(sig[i, j]), ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > .7 * lim else INK)
        a.set_xticks(range(len(r0)), [f"{r:g}" for r in r0]); a.set_yticks(range(len(FAM)), [y.replace(r"Erd\H{o}s--R\'enyi", "Erdős–Rényi") for _, y in FAM])
        a.set_title(f"$b={b}$", fontsize=8.5); a.set_xlabel("$R_0$"); a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xticks(np.arange(-.5, len(r0)), minor=True); a.set_yticks(np.arange(-.5, len(FAM)), minor=True)
        a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0)
    f.tight_layout(w_pad=.8)
    fig("fig_synthetic", f)
    # structure: exposed alternatives per budget unit, offspring of a gateway, activation probability, remaining size per seed
    rows = []
    for (x, r, s, b), z in P.groupby(["network", "r0", "net_seed", "b"]):
        q = net_stats(x, s) if (x, s) not in _NS else _NS[x, s]
        _NS[x, s] = q
        p = min(1.0, r / (q["het"] * q["mean"] - 1))
        rows.append(dict(network=x, r0=r, b=b, y=z.pp.iloc[0], alt=np.log2(5 * q["mean"] / b), p=p, het=np.log2(q["het"]), clust=q["clust"], size=np.log2(max(1, z.none.iloc[0]))))
    Q = pd.DataFrame(rows)
    V = ["alt", "p", "het", "clust", "size"]
    A = (Q[V] - Q[V].mean()) / Q[V].std()
    X = np.column_stack([np.ones(len(Q)), A])
    beta = np.linalg.lstsq(X, 100 * Q.y, rcond=None)[0]
    grp = Q.network + "_" + Q.r0.astype(str)
    rng = np.random.default_rng(0)
    ids = grp.unique()
    ix = {g: np.flatnonzero(grp == g) for g in ids}
    B = []
    for _ in range(4000):
        k = np.concatenate([ix[g] for g in rng.choice(ids, len(ids))])
        B.append(np.linalg.lstsq(X[k], 100 * Q.y.to_numpy()[k], rcond=None)[0])
    lo, hi = np.quantile(B, [.025, .975], axis=0)
    r2 = 1 - ((100 * Q.y - X @ beta) ** 2).sum() / ((100 * (Q.y - Q.y.mean())) ** 2).sum()
    REP["structure"] = dict(r2=float(r2), coef={v: [float(beta[i + 1]), float(lo[i + 1]), float(hi[i + 1])] for i, v in enumerate(V)}, spearman={v: float(Q[[v, "y"]].corr("spearman").iloc[0, 1]) for v in V})
    lab = dict(alt="exposed alternatives per budget unit (log)", p="activation probability", het=r"degree heterogeneity $\langle k^2\rangle/\langle k\rangle^2$ (log)", clust="clustering", size="cascade size without blocking (log)")
    tex("structure", tabular("lrrr", r"Predictor (standardized) & coefficient & 95\% interval & Spearman $\rho$", [f"{lab[v]} & ${beta[i + 1]:.1f}$ & $[{lo[i + 1]:.1f},\\,{hi[i + 1]:.1f}]$ & ${REP['structure']['spearman'][v]:.2f}$" for i, v in enumerate(V)]))


_NS = {}


def wlabel(c):
    w = c["world"]
    if w.get("scale"): return ("1p", f"assumed $p$ is {w['scale']:g} times the true $p$")
    if w.get("noise"): return ("2p", "lognormal error on every $p$ ($s=1$)")
    if w.get("mean_only"): return ("3p", "heterogeneous $p$, only the mean known")
    if w.get("corr"): return ("4" + w["corr"], ("edges of one source correlated" if w["corr"] == "source" else "all edges correlated") + f" ($\\rho={w['rho']:g}$)")
    if c["detect"] < 1: return (f"5{1 - c['detect']}", f"activations observed with prob.\\ {c['detect']:g}")
    if c["delay"]: return (f"6{c['delay']}", f"blocks effective after {c['delay']} extra round" + "s" * (c["delay"] > 1))
    if w.get("fail"):
        k = "edges" if w.get("fail_kind") == "edge" else "vertices"
        return (f"7{w.get('target', 0)}{k}{w['fail']}", f"{pct(w['fail'], 0)}\\% of {k} failed, " + ("highest degree first" if w.get("target") else "at random"))
    return ("0", "none (reference)")


def part_robustness():
    D = spread("robustness")
    comp = [("deferB", "ag_eq"), ("nopush", "ag_eq"), ("deferB", "none"), ("nopush@h1", "ag_eq"), ("nopush@h2", "ag_eq")]
    keys = [wlabel(c) for c, _, _ in D]
    T = {k: contrasts(D, *k) for k in comp}
    rows = []
    for key in sorted(set(keys)):
        i = [j for j, k in enumerate(keys) if k == key]
        pool = lambda a: 1 - sum(D[j][1][a].mean() for j in i) / sum(D[j][1]["none"].mean() for j in i)
        r = lambda k: T[k].iloc[i]
        cnt = lambda t: f"{int(((t.holm < .05) & (t['diff'] > 0)).sum())}/{int(((t.holm < .05) & (t['diff'] < 0)).sum())}"
        rel = lambda t: f"${pct(t['diff'].sum() / t.none.sum())}$"
        h = "nopush@h2" if D[i[0]][0]["delay"] == 2 else "nopush@h1"
        rows.append(f"{key[1]} & {pct(pool('ag_eq'))} & {pct(pool('nopush'))} & {pct(pool(h))} & {pct(pool('deferB'))} & {rel(r(('deferB', 'ag_eq')))} & {cnt(r(('deferB', 'ag_eq')))} & {rel(r(('nopush', 'ag_eq')))} & {cnt(r(('nopush', 'ag_eq')))}")
        REP.setdefault("robustness", {})[key[1]] = {a: float(pool(a)) for a in ("ag", "ag_eq", "nopush", "nopush@h1", "nopush@h2", "deferB")} | {"_vs_".join(k): tally(r(k)) for k in comp}
    tex("robustness", tabular(r"p{0.31\textwidth}rrrrrcrc", r" & \multicolumn{4}{c}{spread saved (\%)} & \multicolumn{2}{c}{DEFER vs AG-E} & \multicolumn{2}{c}{DEFER-P vs AG-E} \\" "\n" r"Violation & AG-E & DEFER-P & look-ahead & DEFER & diff.\ (pp) & +/$-$ & diff.\ (pp) & +/$-$", rows))


def part_sensitivity():
    D = spread("sensitivity")
    base = lambda c: c["n_seeds"] == 10 and c["seed_rule"] == "random"
    rows, F = [], []
    for th in (50, 100, 200, 400, 800):
        Q = [d for d in D if d[0]["theta"] == th and base(d[0])]
        if not Q:
            continue
        r = [f"{th}"]
        for p in ("nopush", "deferB"):
            T = contrasts(Q, p, "ag_eq")
            g = lambda i: np.sum([R[c["policies"].index(p), ..., i].sum() for c, _, R in Q])
            runs = np.sum([R[0, ..., 0].size for _, _, R in Q])
            ag = np.mean([X["ag"].mean() for _, X, _ in Q])
            v = dict(theta=th, policy=p, rel=float(1 - T.mean_a.sum() / T.mean_b.sum()), tests=float(g(4) / runs), swaps=float(g(5) / runs), false=float(g(7) / max(g(5), 1)), regret=float(g(8) / runs), bound=float(g(6) / runs), ag=float(ag))
            F.append(v)
            r += [f"${pct(v['rel'])}$", f"{v['swaps']:.2f}", pct(v["false"]), f"{v['regret']:.3f}", f"{v['bound']:.2f}"]
        rows.append(" & ".join(r))
    REP["sens_theta"] = F
    tex("sens_theta", tabular("rrrrrrrrrrr", r" & \multicolumn{5}{c}{DEFER-P} & \multicolumn{5}{c}{DEFER} \\" "\n" r"$\theta$ & red. & swaps & inferior & loss & bound & red. & swaps & inferior & loss & bound", rows))
    Q = [d for d in D if d[0]["theta"] == 200 and base(d[0])]
    lab = [("nopush@m0", r"DEFER-P, $\kappa=0$"), ("nopush", r"DEFER-P, $\kappa=1$"), ("nopush@m2", r"DEFER-P, $\kappa=2$"), ("deferB@m0", r"DEFER, $\kappa=0$"), ("deferB", r"DEFER, $\kappa=1$"), ("deferB@m2", r"DEFER, $\kappa=2$"),
           ("defer", r"DEFER-L, smallest marginal saving"), ("defer@lam1", "DEFER-L, mean marginal saving"), ("defer@lam2", "DEFER-L, median marginal saving"), ("defer@lam3", "DEFER-L, saving of an extra unit")]
    nets = [c["network"] for c, _, _ in Q]
    rows, TT = [], {p: contrasts(Q, p, "ag_eq") for p, _ in lab}
    hol = stats.holm(np.concatenate([TT[p].p for p, _ in lab])).reshape(len(lab), -1)
    for i, (p, l) in enumerate(lab):
        T = TT[p]
        if p in ("deferB@m0", "defer"):
            rows.append("\\hline")
        rows.append(("\\up " if p in ("deferB@m0", "defer") else "") + l + " & " + " & ".join(f"${pct(z.rel)}{'^{*}' if h < .05 else ''}$" for z, h in zip(T.itertuples(), hol[i])) + f" & ${pct(1 - T.mean_a.sum() / T.mean_b.sum())}$")
        REP.setdefault("sens_variant", {})[p] = dict(zip(nets, map(float, T.rel))) | dict(pooled=float(1 - T.mean_a.sum() / T.mean_b.sum()))
    tex("sens_variant", tabular("l" + "r" * (len(nets) + 1), "Variant & " + " & ".join(NET[x] for x in nets) + " & pooled", rows))
    rows = []
    for ns, rule in ((10, "random"), (50, "random"), (1, "degree"), (10, "degree")):
        Q = [d for d in D if d[0]["n_seeds"] == ns and d[0]["seed_rule"] == rule and d[0]["theta"] == 200]
        if Q:
            T, U = contrasts(Q, "deferB", "ag_eq"), contrasts(Q, "nopush", "ag_eq")
            nets = [c["network"] for c, _, _ in Q]
            rows.append(f"{ns} {'random' if rule == 'random' else 'high-degree'} & " + " & ".join(f"${pct(z.rel)}{'^{*}' if z.holm < .05 else ''}$" for z in T.itertuples()) + f" & ${pct(1 - T.mean_a.sum() / T.mean_b.sum())}$ & ${pct(1 - U.mean_a.sum() / U.mean_b.sum())}$")
            REP.setdefault("sens_seeds", {})[f"{ns}{rule}"] = dict(zip(nets, map(float, T.rel)))
    tex("sens_seeds", tabular("l" + "r" * (len(nets) + 2), "Seeds & " + " & ".join(NET[x] for x in nets) + " & pooled & DEFER-P", rows))


def part_benders():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "benders.json"))))
    rows = []
    for x, z in T.groupby("network", sort=False):
        s = lambda k, base="test_none": pct(1 - z[k].sum() / z[base].sum())
        gap = (z.saa_ag - z.saa_opt) / z.saa_none.clip(lower=1e-9)
        rows.append(f"{NET[x]} & {int(z.optimal.sum())}/{len(z)} & {z.sec.median():.1f} & {z.sec_deferB.median():.2f} & {pct(gap[z.optimal].mean())} & {s('test_ag')} & {s('test_gr')} & {s('test_benders')} & {s('test_nopush_benders')} & {s('test_nopush')} & {s('test_deferB')} & {s('test_deferB_benders')}")
        REP.setdefault("benders", {})[x] = dict(solved=int(z.optimal.sum()), n=len(z), sec=float(z.sec.median()), secD=float(z.sec_deferB.median()), gap=float(gap[z.optimal].mean()), **{k: float(1 - z[k].sum() / z.test_none.sum()) for k in z if k.startswith("test_")})
    C = {}
    pair = [("test_benders", "test_ag"), ("test_deferB", "test_benders"), ("test_nopush", "test_benders"), ("test_deferB_benders", "test_deferB"), ("test_nopush_benders", "test_nopush")]
    for a, b in pair:
        C[f"{a}|{b}"] = {x: stats.contrast(z[a].to_numpy(), z[b].to_numpy()) for x, z in T.groupby("network", sort=False)}
        for x, h in zip(C[f"{a}|{b}"], stats.holm([v["p"] for v in C[f"{a}|{b}"].values()])):
            C[f"{a}|{b}"][x]["holm"] = float(h)
    REP["benders_contrasts"] = {k: {x: {q: float(w) for q, w in v.items()} for x, v in d.items()} for k, d in C.items()}
    tex("benders", tabular("lrrrrrrrrrrr", r" & \multicolumn{3}{c}{exact one-shot problem} & AG gap & \multicolumn{4}{c}{saved, one-shot and lazy (\%)} & \multicolumn{3}{c}{saved, adaptive (\%)} \\" "\n" r"Network & solved & sec. & DEFER sec. & (\%) & AG & GR & exact & exact+P & DEFER-P & DEFER & exact+DEFER", rows))


def part_scaling():
    T = json.load(open(os.path.join(OUT, "scaling.json")))
    rows = []
    for z in T:
        x = z["network"]
        nm = NET.get(x) or (("small world" if x.startswith("ws") else "scale free") + f", $n=10^{{{len(x.split(':')[1]) - 1}}}$")
        if "error" in z:
            rows.append(f"{nm} & & & {z['b']} & {z['theta']} & \\multicolumn{{7}}{{c}}{{time limit exceeded}}")
        else:
            rows.append(f"{nm} & {z['n']:,} & {z['m']:,} & {z['b']} & {z['theta']} & {z['reach']:.0f} & {z['rounds']:.1f} & {z['sec_ag']:.2f} & {z['sec_nopush']:.2f} & {z['sec_deferB']:.2f} & {z['max_deferB']:.1f} & {z['mem_mb']:.0f}")
    tex("scaling", tabular("lrrrrrrrrrrr", r"Network & $n$ & $m$ & $b$ & $\theta$ & spread & rounds & AG & DEFER-P & DEFER & max. & MB", rows))
    REP["scaling"] = T


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "contrasts"), exist_ok=True)
    rp = os.path.join(OUT, "report.json")
    if os.path.exists(rp):
        REP.update(json.load(open(rp)))
    parts = sys.argv[1:] or [p for p in ("main", "star", "synthetic", "robustness", "sensitivity", "benders", "scaling") if os.path.exists(os.path.join(OUT, p)) or os.path.exists(os.path.join(OUT, p + ".json"))]
    for p in parts:
        REP.pop(p, None)
        globals()["part_" + p]()
        with open(rp, "w") as f:
            json.dump(REP, f, indent=1, default=float)
        print("done", p, flush=True)
