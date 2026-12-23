"""Rebuild every table, figure and quoted number of the DEFER paper from results/adaptive3/.

    python scripts/revision_report.py            # all parts whose raw results exist
    python scripts/revision_report.py main star  # selected parts

Writes paper/dajour-defer/tables/*.tex, paper/dajour-defer/figures/*.pdf and results/adaptive3/report.json.
"""
import json
import os
import re
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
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
POL = dict(none="none", proximity="Proximity", ag="AG", gr="GR", sig="SIG", best1="BEST-1", commit="COMMIT", nopush="DEFER-P", defer="DEFER-L", deferI="DEFER",
           ag_eq="AG-E", gr_eq="GR-E", kR="$k$-R", aT=r"$\alpha$-T", shi=r"$k$-R/$\alpha$-T")
MODELS = [("wc", None, "Weighted cascade"), ("const", 0.8, "Constant, $R_0=0.8$"), ("const", 1.2, "Constant, $R_0=1.2$"), ("const", 1.5, "Constant, $R_0=1.5$"), ("het", 1.5, "Heterogeneous, $R_0=1.5$")]
REP = {}


def tex(name, body):
    os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
    body = re.sub(r"\\up (\\multicolumn\{\d+\}\{[^&]*?\}\{)", r"\1\\up ", body)  # nothing may precede \\multicolumn
    with open(os.path.join(PAPER, "tables", name + ".tex"), "w") as f:
        f.write(body)


def tabular(spec, head, rows):
    return "\\begin{tabular}{@{}" + spec + "@{}}\n\\hline\n\\up " + head + " \\\\\n\\hline\n\\up " + "\n".join(r if r.startswith("\\hline") else r + " \\\\" for r in rows) + "\n\\hline\n\\end{tabular}\n"


def fig(name, f):
    f.savefig(os.path.join(PAPER, "figures", name + ".pdf"), bbox_inches="tight")
    f.savefig(os.path.join(os.environ.get("FIGPNG", "/tmp"), name + ".png"), dpi=110, bbox_inches="tight")
    plt.close(f)


def ci(v, holm=True):
    return f"${pct(v['mean'])}{star_p(v['holm']) if holm else ''}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def full_cost(c, R):
    """The stored main runs charge DEFER only for the AG plan whenever AG won the choice among the three plans.
    Those runs are recognized exactly (samples minus 800 per test equal theta0 and not 2*theta0 + theta_sig) and
    are charged here for all three plans and the choice, as bench.py does now."""
    pol, full = c["policies"], 2 * c["theta0"] + c["theta_sig"]
    k = pol.index("deferI")
    cheap = R[k, ..., 3] - 4 * c["theta"] * R[k, ..., 4] == c["theta0"]
    R = R.copy()
    R[k, ..., 3] += cheap * (full - c["theta0"])
    R[k, ..., 10] += cheap * (R[pol.index("best1"), ..., 10] - R[pol.index("ag"), ..., 10])
    return R


def signif(d, se):
    """Holm-adjusted two-sided normal tests over the rows; returns (number significantly below zero, above zero)."""
    d, se = np.asarray(d, float), np.asarray(se, float)
    z = np.where(se > 1e-9, d / np.maximum(se, 1e-9), np.where(np.abs(d) > 1e-6, np.sign(d) * 99, 0))
    h = stats.holm(2 * norm.sf(np.abs(z))) < .05
    return int((h & (d < 0)).sum()), int((h & (d > 0)).sum())


def spread(suite):
    """[(config, {policy: array[budget, seed set] of mean spread}, raw array)]"""
    out = []
    for c, R in stats.cells(suite):
        if suite == "main":
            R = full_cost(c, R)
        S = R[..., 0].mean(-1)
        X = {p: S[i] for i, p in enumerate(c["policies"])}
        for fam, pre in (("kR", ("kR@",)), ("aT", ("aT@",)), ("shi", ("kR@", "aT@"))):  # best variant in hindsight, per budget: favours the competitor
            v = [p for p in X if p.startswith(pre)]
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


def is_model(c, m, r):
    return c["prob"] == m and (c["r0"] == r if r is not None else c["r0"] is None)


def pool(D, A, B):
    """Difference in saved spread, averaged over budgets per seed set and pooled over networks (equal weights)."""
    return stats.pooled([np.mean([(X[B][j] - X[A][j]) / X["none"][j].mean() for j in range(len(c["budgets"]))], axis=0) for c, X, _ in D])


def level(D, p):
    """Remaining spread as a share of the spread without blocking, averaged over budgets and networks."""
    return float(np.mean([np.mean([X[p][j].mean() / X["none"][j].mean() for j in range(len(c["budgets"]))]) for c, X, _ in D]))


def star_p(p):
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


PRIMARY = ("sig", "best1", "shi")
SECOND = ("ag", "gr", "proximity", "commit", "nopush")


def part_main():
    D = spread("main")
    # pooled analysis per probability model
    Z = {}
    for m, r, lab in MODELS:
        Q = [d for d in D if is_model(d[0], m, r)]
        if Q:
            Z[m, r] = {x: pool(Q, "deferI", x) for x in PRIMARY + SECOND} | dict(nnet=len(Q))
    for fam in (PRIMARY, SECOND):  # Holm within the primary family (3 comparisons x models) and within the secondary one
        k = [(y, x) for y in Z for x in fam]
        for (y, x), h in zip(k, stats.holm([Z[y][x]["p"] for y, x in k])):
            Z[y][x]["holm"] = float(h)
    LV = {(m, r): {x: level([d for d in D if is_model(d[0], m, r)], x) for x in PRIMARY + SECOND + ("deferI",)} for m, r in Z}
    REP["main_levels"] = {f"{m}{r}": v for (m, r), v in LV.items()}
    SPARSE = ("powergrid", "euroroad", "gnutella08")
    REP["main_by_group"] = {f"{m}{r}": {g: {x: pool(Q, "deferI", x) for x in PRIMARY} for g, Q in (("three", [d for d in D if is_model(d[0], m, r) and d[0]["network"] in SPARSE]),
                                                                                                    ("others", [d for d in D if is_model(d[0], m, r) and d[0]["network"] not in SPARSE])) if Q} for m, r in Z}
    # sensitivity: without Internet-AS, whose cascades reach less than one vertex in most constant-probability cells
    XS = {(m, r): [d for d in D if is_model(d[0], m, r) and d[0]["network"] != "internetas"] for m, r in Z}
    XZ = {y: {x: pool(Q, "deferI", x) for x in PRIMARY} for y, Q in XS.items() if Q}
    k = [(y, x) for y in XZ for x in PRIMARY]
    for (y, x), h in zip(k, stats.holm([XZ[y][x]["p"] for y, x in k])):
        XZ[y][x]["holm"] = float(h)
        XZ[y][x]["rel"] = level(XS[y], "deferI") / level(XS[y], x) - 1
    REP["main_noas"] = {f"{m}{r}": v for (m, r), v in XZ.items()}
    sh = [y for y in MODELS if (y[0], y[1]) in XZ]
    cl = lambda v: f"${pct(v['mean'])}{star_p(v['holm'])}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"
    tex("main_noas", tabular("l" + "r" * len(sh), "DEFER vs & " + " & ".join(l.replace("Constant, ", "").replace("Heterogeneous, ", "het., ") for _, _, l in sh),
                             [f"{POL[x]} & " + " & ".join(cl(XZ[m, r][x]) for m, r, _ in sh) for x in PRIMARY] + ["\\hline"] +
                             [f"{'\\up ' if x == 'sig' else ''}remaining spread, relative to {POL[x]} & " + " & ".join(f"${pct(XZ[m, r][x]['rel'], 0)}\\%$" for m, r, _ in sh) for x in PRIMARY]))
    REP["main_by_net"] = {f"{m}{r}": {d[0]["network"]: {x: float(100 * (level([d], x) - level([d], "deferI"))) for x in PRIMARY} for d in D if is_model(d[0], m, r)} for m, r in Z}
    REP["main_pooled"] = {f"{m}{r}": v for (m, r), v in Z.items()}
    show = [x for x in MODELS if (x[0], x[1]) in Z]
    cell = lambda v: f"${pct(v['mean'])}{star_p(v['holm'])}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"
    rows = []
    for i, x in enumerate(PRIMARY + SECOND):
        if x == SECOND[0]:
            rows.append("\\hline")
        rows.append(("\\up " if x == SECOND[0] else "") + POL[x] + " & " + " & ".join(cell(Z[m, r][x]) for m, r, _ in show))
    rows.append("\\hline")
    for i, x in enumerate(PRIMARY):
        rows.append(("\\up " if not i else "") + f"remaining spread, relative to {POL[x]} & " + " & ".join(f"${pct(LV[m, r]['deferI'] / LV[m, r][x] - 1, 0)}\\%$" for m, r, _ in show))
    rows.append("\\hline")
    for i, x in enumerate(PRIMARY):
        rows.append(("\\up " if not i else "") + f"effect size $d_z$, vs {POL[x]} & " + " & ".join(f"${Z[m, r][x]['dz']:.2f}$" for m, r, _ in show))
    tex("main_pooled", tabular("l" + "r" * len(show), "DEFER vs & " + " & ".join(l.replace("Constant, ", "").replace("Heterogeneous, ", "het., ") for _, _, l in show), rows))
    f, ax = plt.subplots(1, len(show), figsize=(7.2, 2.1), sharey=True, squeeze=False)
    lab = [("sig", "SIG (2026)"), ("best1", "best one-shot plan"), ("shi", r"$k$-R / $\alpha$-T"), ("commit", "COMMIT"), ("ag", "AG"), ("gr", "GR")]
    for a, (m, r, l) in zip(ax[0], show):
        for i, (x, _) in enumerate(lab):
            v = Z[m, r][x]
            col = BLUE if x in PRIMARY else INK2
            a.plot([100 * v["lo"], 100 * v["hi"]], [-i, -i], color=col, lw=1.5, zorder=2)
            a.plot(100 * v["mean"], -i, "o", ms=5, mfc=col if v["holm"] < .05 else "white", mec=col, mew=1.1, zorder=3)
        a.axvline(0, color=INK2, lw=.7)
        a.set_title(l, fontsize=8)
        a.grid(axis="x"); a.set_axisbelow(True); a.tick_params(length=0)
        a.set_yticks([-i for i in range(len(lab))], [y for _, y in lab]); a.set_ylim(-len(lab) + .5, .5)
    f.supxlabel("Additional spread prevented by DEFER (percentage points of the spread without blocking)", fontsize=8.5, color=INK2, y=0.02)
    f.tight_layout(w_pad=.6)
    fig("fig_main_pooled", f)
    # single cells
    comp = [("deferI", x) for x in PRIMARY + SECOND] + [("nopush", "best1"), ("best1", "sig"), ("sig", "ag")]
    T = {k: contrasts(D, *k) for k in comp}
    REP["main"] = {f"{a}|{b}": tally(t) for (a, b), t in T.items()}
    REP["main_by_model"] = {f"{a}|{b}": {f"{m}{r}": tally(t[(t.prob == m) & (t.r0.isna() if r is None else t.r0 == r)]) for m, r, _ in show} for (a, b), t in T.items()}
    for (a, b), t in T.items():
        t.to_csv(os.path.join(OUT, "contrasts", f"main_{a}_vs_{b}.csv"), index=False)
    n = len(T[comp[0]])
    rows = [tally_row(f"DEFER vs {POL[b]}", T["deferI", b]) for b in PRIMARY + SECOND]
    rows += ["\\hline", "\\up " + tally_row("DEFER-P vs BEST-1", T["nopush", "best1"]), tally_row("BEST-1 vs SIG", T["best1", "sig"])]
    tex("main_tally", tabular("lccccccc", f" & \\multicolumn{{2}}{{c}}{{Holm, of {n}}} & \\multicolumn{{2}}{{c}}{{FDR, of {n}}} & \\multicolumn{{3}}{{c}}{{difference in saved spread (pp), effect}} \\\\\n" + TALLY_HEAD, rows))
    nets = [x for x in NET if x in {c["network"] for c, _, _ in D}]
    sup = [x for x in show if x[1] is not None and x[1] > 1]
    buds = ((10, BLUE, "o"), (20, ORANGE, "s"), (50, AQUA, "D"))
    f, axs = plt.subplots(2, len(sup), figsize=(7.2, 6.0), sharey=True, squeeze=False)
    for row, B in zip(axs, ("sig", "best1")):
        P = T["deferI", B]
        for a, (m, r, lab_) in zip(row, sup):
            for q, (b, col, mk) in enumerate(buds):
                t = P[(P.prob == m) & (P.r0 == r) & (P.b == b)].set_index("network")
                for i, x in enumerate(nets):
                    if x in t.index:
                        z = t.loc[x]
                        y = -i + (1 - q) * .26
                        a.plot([100 * z.pp_lo, 100 * z.pp_hi], [y, y], color=col, lw=1.2, zorder=2)
                        a.plot(100 * z.pp, y, mk, ms=4, mfc=col if z.holm < .05 else "white", mec=col, mew=1, zorder=3)
            a.axvline(0, color=INK2, lw=.7)
            a.set_title(f"vs {'SIG' if B == 'sig' else 'BEST-1'}: {lab_}", fontsize=8)
            a.grid(axis="x"); a.set_axisbelow(True)
            a.set_yticks([-i for i in range(len(nets))], [NET[x] for x in nets]); a.tick_params(length=0)
    f.supxlabel("Additional spread prevented by DEFER (percentage points)", fontsize=8.5, color=INK2, y=0.0)
    f.legend(handles=[plt.Line2D([], [], color=c, marker=k, ms=4.2, lw=1.2, label=f"$b={b}$") for b, c, k in buds], loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.01))
    f.tight_layout(rect=(0, 0, 1, .98), w_pad=.6)
    fig("fig_main_forest", f)
    cols = ["proximity", "ag", "gr", "sig", "best1", "commit", "kR", "aT", "nopush", "deferI"]
    for bb in (10, 20, 50):
        rows = []
        for m, r, lab_ in show:
            rows += ([] if not rows else ["\\hline"]) + [("\\up " if rows else "") + f"\\multicolumn{{{len(cols) + 2}}}{{@{{}}l}}{{\\emph{{{lab_}}}}}"]
            for x in nets:
                for c, X, _ in D:
                    if c["network"] == x and is_model(c, m, r):
                        j = c["budgets"].index(bb)
                        v = {p: 1 - X[p][j].mean() / X["none"][j].mean() for p in cols}
                        top = max(round(100 * z, 1) for z in v.values())
                        if X["none"][j].mean() < 2:  # shares of so small a spread are noise
                            rows.append(f"{NET[x]} & {X['none'][j].mean():.1f} & " + " & ".join(["--"] * len(cols)))
                            continue
                        rows.append(f"{NET[x]} & {X['none'][j].mean():.0f} & " + " & ".join((f"\\textbf{{{pct(v[p])}}}" if round(100 * v[p], 1) == top else pct(v[p])) for p in cols))
        tex(f"main_levels_{bb}", tabular("l" + "r" * (len(cols) + 1), "Network & none & " + " & ".join(POL[p] for p in cols), rows))
    rows = []
    for x in nets:
        q = net_stats(x)
        rows.append(f"{NET[x]} & {q['n']:,} & {q['m']:,} & {q['mean']:.1f} & {q['max']:,} & {q['het']:.1f} & {q['clust']:.2f} & {q['mod']:.2f}")
        REP.setdefault("nets", {})[x] = q
    tex("networks", tabular("lrrrrrrr", r"Network & $n$ & $m$ & mean deg. & max deg. & $\langle k^2\rangle/\langle k\rangle^2$ & clustering & modularity", rows))
    G = {}
    for p in ("nopush", "deferI"):
        G[p] = {k: float(np.mean([R[c["policies"].index(p), ..., i].mean() for c, _, R in D])) for i, k in enumerate(bench.METRICS)}
    G["price_used"] = {f"{m}{r}": float(np.mean([(R[c["policies"].index("deferI"), ..., 9] >= 1000).mean() for c, _, R in D if is_model(c, m, r)])) for m, r, _ in show}
    G["budget_used"] = {f"{m}{r}": {p: float(np.mean([(R[c["policies"].index(p), ..., 1] / np.array(c["budgets"])[:, None, None]).mean() for c, _, R in D if is_model(c, m, r)])) for p in ("best1", "nopush", "deferI")} for m, r, _ in show}
    G["time"] = {f"{m}{r}": {p: float(np.mean([R[c["policies"].index(p), ..., 10].mean() for c, _, R in D if is_model(c, m, r)])) for p in ("ag", "gr", "sig", "best1", "commit", "kR@3", "deferI")} for m, r, _ in show}
    REP["main_diag"] = G


def part_equal():
    D = spread("equal")
    rows = []
    for r in (1.2, 1.5):
        Q = [d for d in D if d[0]["r0"] == r]
        if not Q:
            continue
        Z = {x: pool(Q, "deferI", x) for x in ("ag", "ag_eq", "gr", "gr_eq", "best1")} | {"inc_ag": pool(Q, "ag_eq", "ag"), "inc_gr": pool(Q, "gr_eq", "gr")}
        for k, h in zip(Z, stats.holm([v["p"] for v in Z.values()])):
            Z[k]["holm"] = float(h)
        REP.setdefault("equal", {})[str(r)] = Z | dict(samples={p: float(np.mean([R[c["policies"].index(p), ..., 3].mean() for c, _, R in Q])) for p in ("ag", "ag_eq", "deferI")})
        c = lambda v: f"${pct(v['mean'])}{star_p(v['holm'])}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"
        rows.append(f"{r:g} & " + " & ".join(c(Z[k]) for k in ("ag", "ag_eq", "gr", "gr_eq")) + f" & {c(Z['inc_ag'])}")
    tex("equal", tabular("rrrrrr", "$R_0$ & vs AG & vs AG-E & vs GR & vs GR-E & AG-E vs AG", rows))


def part_rivals():
    D = spread("rivals")
    P = [("best1", "BEST-1")] + [(f"kR@{k}", f"$k$-R, $b/{k}$ per round") for k in (2, 3, 5, 10)] + [(f"aT@{a}", f"$\\alpha$-T, $\\alpha={a}$") for a in (0.02, 0.05, 0.1, 0.2, 0.4)] + [("deferI", "DEFER")]
    nets = [c["network"] for c, _, _ in D]
    Z = {p: pool(D, "deferI", p) for p, _ in P if p != "deferI"}
    for k, h in zip(Z, stats.holm([v["p"] for v in Z.values()])):
        Z[k]["holm"] = float(h)
    REP["rivals"] = Z
    rows = []
    for p, l in P:
        v = "" if p == "deferI" else f"${pct(Z[p]['mean'])}{star_p(Z[p]['holm'])}$ $[{pct(Z[p]['lo'])},\\,{pct(Z[p]['hi'])}]$"
        rows.append(l + " & " + " & ".join(pct(1 - X[p][0].mean() / X["none"][0].mean()) for _, X, _ in D) + f" & {v}")
    tex("rivals", tabular("l" + "r" * (len(nets) + 1), "Policy & " + " & ".join(NET[x] for x in nets) + " & DEFER minus policy (pp)", rows))


def merged(A, B):
    """Pairs the cells of two suites that were run on the same seed sets and realizations."""
    key = lambda c: (c["network"], c["prob"], c["r0"])
    E = {key(c): (c, X, R) for c, X, R in B}
    out = []
    for c, X, R in A:
        if key(c) in E:
            c2, X2, _ = E[key(c)]
            j = [c["budgets"].index(b) for b in c2["budgets"]]
            assert np.array_equal(X["none"][j], X2["none"]), key(c)
            out.append((dict(c, budgets=c2["budgets"]), {p: v[j] for p, v in X.items()} | {"+" + p: v for p, v in X2.items()}, None))
    return out


def part_tolerance():
    D = merged(spread("main"), spread("tolerance"))
    al = [p for p in D[0][1] if p.startswith("+aTo@")]
    for c, X, _ in D:
        A = np.stack([X[p] for p in al + ["kR@3", "aT@0.1"]])
        X["best"] = A[A.mean(-1).argmin(0), np.arange(A.shape[1])]
        A = A[:len(al)]
        X["besttol"] = A[A.mean(-1).argmin(0), np.arange(A.shape[1])]
    show = [(m, r, l) for m, r, l in MODELS if any(is_model(c, m, r) for c, _, _ in D)]
    Z = {(m, r): {x: pool([d for d in D if is_model(d[0], m, r)], "deferI", x) for x in al + ["besttol", "best"]} for m, r, _ in show}
    fam = [(k, x) for k in Z for x in ("best",)]
    for (k, x), h in zip(fam, stats.holm([Z[k][x]["p"] for k, x in fam])):
        Z[k][x]["holm"] = float(h)
    fam = [(k, x) for k in Z for x in al + ["besttol"]]
    for (k, x), h in zip(fam, stats.holm([Z[k][x]["p"] for k, x in fam])):
        Z[k][x]["holm"] = float(h)
    T = contrasts(D, "deferI", "best")
    T.to_csv(os.path.join(OUT, "contrasts", "main_deferI_vs_all_adaptive.csv"), index=False)
    rel = {k: {x: level([d for d in D if is_model(d[0], *k)], "deferI") / level([d for d in D if is_model(d[0], *k)], x) - 1 for x in ("best", "besttol")} for k in Z}
    REP["tolerance"] = {f"{m}{r}": v for (m, r), v in Z.items()} | dict(tally=tally(T), rel={f"{m}{r}": v for (m, r), v in rel.items()}, cells=len(D))
    lab = {x: f"$\\alpha={x[5:]}$" for x in al} | {"besttol": "best $\\alpha$ in hindsight", "best": "best of all nine rules in hindsight"}
    rows = [lab[x] + " & " + " & ".join(ci(Z[m, r][x]) for m, r, _ in show) for x in al] + ["\\hline"]
    rows += [("\\up " if x == "besttol" else "") + lab[x] + " & " + " & ".join(ci(Z[m, r][x]) for m, r, _ in show) for x in ("besttol", "best")]
    tex("tolerance", tabular("l" + "r" * len(show), "DEFER vs & " + " & ".join(l.replace("Constant, ", "").replace("Heterogeneous, ", "het., ") for _, _, l in show), rows))


def part_effort():
    D = merged(spread("equal"), spread("effort"))
    rows, Z = [], {}
    for r in (1.2, 1.5):
        Q = [d for d in D if d[0]["r0"] == r]
        if Q:
            Z[r] = {"big": pool(Q, "deferI", "+best1"), "std": pool(Q, "deferI", "best1"), "gain": pool(Q, "+best1", "best1"), "sigbig": pool(Q, "deferI", "+sig")}
    fam = [(r, x) for r in Z for x in Z[r]]
    for (r, x), h in zip(fam, stats.holm([Z[r][x]["p"] for r, x in fam])):
        Z[r][x]["holm"] = float(h)
    REP["effort"] = {str(r): v for r, v in Z.items()}
    tex("effort", tabular("rrrrr", "$R_0$ & DEFER vs BEST-1 & DEFER vs BEST-1, more samples & DEFER vs SIG, more samples & BEST-1, more samples vs BEST-1",
                          [f"{r:g} & " + " & ".join(ci(z[x]) for x in ("std", "big", "sigbig", "gain")) for r, z in Z.items()]))


def part_shadow():
    D = spread("shadow")
    V = [("defer", "last marginal saving"), ("defer@lam1", "mean marginal saving"), ("defer@lam2", "median marginal saving"), ("defer@lam3", "saving of the next unit")]
    Z = {k: {x: pool(D, k, x) if k != x else None for x in ("best1",)} | {"vsD": pool(D, "deferI", k)} for k, _ in V}
    fam = [(k, x) for k in Z for x in Z[k]]
    for (k, x), h in zip(fam, stats.holm([Z[k][x]["p"] for k, x in fam])):
        Z[k][x]["holm"] = float(h)
    pr = {k: pool(D, k, "defer") for k, _ in V[1:]}
    REP["shadow"] = Z | {"pairs": pr}
    tex("shadow", tabular("l" + "r" * (len(D) + 2), "Shadow price in DEFER-L & " + " & ".join(NET[c["network"]] for c, _, _ in D) + " & DEFER-L minus BEST-1 & DEFER minus DEFER-L",
                          [l + " & " + " & ".join(pct(1 - X[k][0].mean() / X["none"][0].mean()) for _, X, _ in D) + f" & {ci(Z[k]['best1'])} & {ci(Z[k]['vsD'])}" for k, l in V]))


def part_startol():
    A = pd.DataFrame(json.load(open(os.path.join(OUT, "star.json"))))
    T = A.merge(pd.DataFrame(json.load(open(os.path.join(OUT, "startol.json")))), on=["Delta", "p", "L", "b"])
    al = [c for c in T.columns if c[0] == "a" and not c.endswith("_se")]
    M = T[al].to_numpy()
    T["best"], j = M.max(1), M.argmax(1)
    REP["startol"] = {a: dict(zip(("below", "above"), signif(T[a] - T.one_shot, T[a + "_se"])), max_loss=float((1 - T[a] / T.one_shot).max()),
                              ratio=float((T[a] / T.optimum).median()), **dict(zip(("defer_worse", "defer_better"), signif(T.deferI - T[a], np.hypot(T.deferI_se, T[a + "_se"]))))) for a in al}
    se = np.take_along_axis(T[[a + "_se" for a in al]].to_numpy(), j[:, None], 1)[:, 0]
    REP["startol"]["best"] = dict(zip(("defer_worse", "defer_better"), signif(T.deferI - T.best, np.hypot(T.deferI_se, se))), ratio_median=float((T.deferI / T.best).median()), ratio_min=float((T.deferI / T.best).min()))


def part_trees():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "trees.json"))))
    lab = dict(recursive="random recursive", preferential="preferential", powergrid="spanning tree, power-grid", euroroad="spanning tree, euroroad")
    rows = []
    for (k, p), z in T.groupby(["kind", "p"], sort=False):
        ex = {q: z[q].sum() / z.bound.sum() - 1 for q in ("sig", "best1", "kR", "nopush", "deferI")}
        rows.append(f"{lab[k]} & {p:g} & {z.none.mean():.1f} & {z.bound.mean():.2f} & " + " & ".join(f"{z[q].mean():.2f}" for q in ("sig", "best1", "kR", "nopush", "deferI")) + f" & ${round(100 * ex['best1'])}$ & ${round(100 * ex['deferI'])}$")
        REP.setdefault("trees", {})[f"{k}{p}"] = ex | dict(none=float(z.none.mean()), bound=float(z.bound.mean()))
    S = lambda q: float((T.none - T[q]).sum() / (T.none - T.bound).sum())
    REP["trees_all"] = {q: S(q) for q in ("sig", "best1", "kR", "nopush", "deferI")}
    # the same random tree is used for all p and b: one value per tree
    N = T.groupby(["kind", "p", "b"]).none.transform("mean")
    C = {q: stats.pooled([z.to_numpy() for _, z in ((T[q] - T.deferI) / N).groupby([T.kind, T.inst]).mean().groupby(level=0)]) for q in ("sig", "best1", "kR", "nopush")}
    W, r = T.groupby(["kind", "inst"])[["deferI", "bound"]].sum(), np.random.default_rng(0)
    B = [sum(z.to_numpy()[r.integers(len(z), size=len(z))].sum(0) for _, z in W.groupby(level=0)) for _ in range(5000)]
    REP["trees_gap"] = dict(mean=float(T.deferI.sum() / T.bound.sum() - 1), lo=float(np.quantile([x[0] / x[1] - 1 for x in B], .025)), hi=float(np.quantile([x[0] / x[1] - 1 for x in B], .975)))
    REP["trees_contrast"] = C
    tex("trees", tabular("lrrrrrrrrrr", r" & & & lower & \multicolumn{5}{c}{mean spread} & \multicolumn{2}{c}{above bound (\%)} \\" "\n" r"Tree & $p$ & none & bound & SIG & BEST-1 & $k$-R & DEFER-P & DEFER & BEST-1 & DEFER", rows))


def part_star():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "star.json"))))
    g = T[T.L == 30]
    rows = []
    for _, z in g[(g.p.isin([.05, .1, .2, .4])) & g.b.isin([1, 2, 4, 8]) & g.Delta.isin([4, 16])].iterrows():
        rows.append(f"{int(z.Delta)} & {z.p:g} & {int(z.b)} & {z.one_shot:.2f} & {z.wait:.2f} & {z.optimum:.2f} & {z.nopush:.2f} & {z.defer:.2f} & {z.kR:.2f} & {z.deferI:.2f} ({z.deferI_se:.2f})")
    tex("star", tabular("rrrrrrrrrr", r"$\Delta$ & $p$ & $b$ & one-shot & waiting & optimum & DEFER-P & DEFER-L & $k$-R & DEFER", rows))
    G = {k: signif(T[k] - T.one_shot, T[k + "_se"]) for k in ("nopush", "defer", "deferI", "kR")}
    covers = T.b == T.Delta
    REP["star"] = dict(cells=len(T), wait_better=int((T.wait > T.one_shot + 1e-9).sum()),
                       defer_vs_opt_median=float((T.deferI / T.optimum).median()), defer_vs_opt_min=float((T.deferI / T.optimum).min()),
                       **{k + "_below_oneshot": v[0] for k, v in G.items()},
                       **{k + "_above_oneshot": v[1] for k, v in G.items()}, instances_budget_covers=int(covers.sum()),
                       defer_ratio_L5=[float((T.deferI / T.optimum)[T.L >= 5].min()), float((T.deferI / T.optimum)[T.L >= 5].max())],
                       **{k + "_loss_max": float((1 - T[k] / T.one_shot).max()) for k in ("nopush", "defer", "deferI", "kR")},
                       max_gain=float((T.deferI / T.one_shot).max()), beats_kR=signif(T.deferI - T.kR, np.hypot(T.deferI_se, T.kR_se)))
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for a, (k, t) in zip(ax, (("deferI", "DEFER"), ("defer", "DEFER-L (local push-down rule)"))):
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
    comp = [("deferI", x) for x in ("sig", "best1", "shi", "ag", "gr", "commit", "nopush")] + [("nopush", "best1")]
    T = {k: contrasts(D, *k) for k in comp}
    REP["synthetic"] = {f"{a}|{b}": tally(t) for (a, b), t in T.items()}
    for (a, b), t in T.items():
        t.to_csv(os.path.join(OUT, "contrasts", f"synthetic_{a}_vs_{b}.csv"), index=False)
    n = len(T[comp[0]])
    tex("synthetic_tally", tabular("lccccccc", f" & \\multicolumn{{2}}{{c}}{{Holm, of {n}}} & \\multicolumn{{2}}{{c}}{{FDR, of {n}}} & \\multicolumn{{3}}{{c}}{{difference in saved spread (pp), effect}} \\\\\n" + TALLY_HEAD,
                                   [tally_row(f"{POL[a]} vs {POL[b]}", T[a, b]) for a, b in comp]))
    P = T["deferI", "best1"]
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
        rows.append(dict(network=x, graph=f"{x}/{s}", r0=r, b=b, y=z.pp.iloc[0], alt=np.log2(5 * q["mean"] / b), p=p, het=np.log2(q["het"]), clust=q["clust"], size=np.log2(max(1, z.none.iloc[0]))))
    Q = pd.DataFrame(rows)
    V = ["alt", "p", "het", "clust", "size"]
    A = (Q[V] - Q[V].mean()) / Q[V].std()
    X = np.column_stack([np.ones(len(Q)), A])
    beta = np.linalg.lstsq(X, 100 * Q.y, rcond=None)[0]
    grp = Q.graph  # one cluster per generated graph: it is reused for all R0 and budgets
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
    tex("structure", tabular("lrrr", r"Predictor (standardized) & coefficient & 95\% interval & Spearman $\rho$", [f"{lab[v]} & ${beta[i + 1]:.2f}$ & $[{lo[i + 1]:.2f},\\,{hi[i + 1]:.2f}]$ & ${REP['structure']['spearman'][v]:.2f}$" for i, v in enumerate(V)]))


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
    keys = [wlabel(c) for c, _, _ in D]
    rows, Z = [], {}
    for key in sorted(set(keys)):
        Q = [d for d, k in zip(D, keys) if k == key]
        h = "nopush@h2" if Q[0][0]["delay"] == 2 else "nopush@h1"
        Z[key] = {x: pool(Q, "deferI", x) for x in ("sig", "best1", "kR")} | {"look": pool(Q, h, "best1"), "P": pool(Q, "nopush", "best1")}
        Z[key]["lev"] = {p: float(np.mean([1 - X[p][0].mean() / X["none"][0].mean() for _, X, _ in Q])) for p in ("sig", "best1", "kR", "nopush", h, "deferI")}
        Z[key]["h"] = h
    fam = [(k, x) for k in Z for x in ("sig", "best1", "kR", "look", "P")]
    for (k, x), h in zip(fam, stats.holm([Z[k][x]["p"] for k, x in fam])):
        Z[k][x]["holm"] = float(h)
    c = lambda v: f"${pct(v['mean'])}{star_p(v['holm'])}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"
    for k, z in sorted(Z.items()):
        L = z["lev"]
        rows.append(f"{k[1]} & {pct(L['best1'])} & {pct(L['nopush'])} & {pct(L[z['h']])} & {pct(L['deferI'])} & {c(z['sig'])} & {c(z['best1'])} & {c(z['kR'])}")
    REP["robustness"] = {k[1]: {a: b for a, b in v.items()} for k, v in Z.items()}
    tex("robustness", tabular(r">{\raggedright\arraybackslash}p{0.27\textwidth}rrrrrrr", r" & \multicolumn{4}{c}{spread prevented (\%)} & \multicolumn{3}{c}{DEFER minus \dots\ (pp)} \\" "\n" r"Violation & BEST-1 & DEFER-P & look-ahead & DEFER & SIG & BEST-1 & $k$-R", rows))


def part_delay():
    D = spread("delay")
    Z = {}
    for d in (1, 2):
        Q = [x for x in D if x[0]["delay"] == d]
        if Q:
            Z[d] = {x: pool(Q, "deferd", x) for x in ("sig", "kR@3", "deferI", "best1d")} | dict(
                lev={p: float(np.mean([1 - X[p][0].mean() / X["none"][0].mean() for _, X, _ in Q])) for p in ("sig", "best1", "kR@3", "deferI", "best1d", "deferd")},
                nets={NET[c["network"]]: {p: float(1 - X[p][0].mean() / X["none"][0].mean()) for p in ("sig", "kR@3", "deferI", "best1d", "deferd")} for c, X, _ in Q})
    fam = [(d, x) for d in Z for x in ("sig", "kR@3", "deferI", "best1d")]
    for (d, x), h in zip(fam, stats.holm([Z[d][x]["p"] for d, x in fam])):
        Z[d][x]["holm"] = float(h)
    REP["delay"] = {str(k): v for k, v in Z.items()}
    tex("delay", tabular("rrrrrrrrr", r" & \multicolumn{3}{c}{delay unknown (\%)} & \multicolumn{2}{c}{delay known (\%)} & \multicolumn{3}{c}{DEFER-D minus \dots\ (pp)} \\" "\n"
        r"Delay & SIG & $k$-R & DEFER & one-shot & DEFER-D & SIG & $k$-R & one-shot, known",
        [f"{d} & " + " & ".join(pct(z["lev"][p]) for p in ("sig", "kR@3", "deferI", "best1d", "deferd")) + " & " + " & ".join(ci(z[x]) for x in ("sig", "kR@3", "best1d")) for d, z in Z.items()]))


def part_sensitivity():
    D = spread("sensitivity")
    base = lambda c: c["n_seeds"] == 10 and c["seed_rule"] == "random"
    c = lambda v: f"${pct(v['mean'])}{star_p(v['holm'])}$ $[{pct(v['lo'])},\\,{pct(v['hi'])}]$"
    rows, F = [], []
    for th in (50, 100, 200, 400, 800):
        Q = [d for d in D if d[0]["theta"] == th and base(d[0])]
        if not Q:
            continue
        g = lambda i: float(np.sum([R[k["policies"].index("deferI"), ..., i].sum() for k, _, R in Q]))
        runs = float(np.sum([R[0, ..., 0].size for _, _, R in Q]))
        F.append(dict(theta=2 * th, gain=pool(Q, "deferI", "best1"), swaps=g(5) / runs, false=g(7) / max(g(5), 1), regret=g(8) / runs, bound=g(6) / runs, spread=float(np.mean([X["deferI"].mean() for _, X, _ in Q])),
                      best=float(np.mean([X["best1"].mean() for _, X, _ in Q]))))
    for v, h in zip(F, stats.holm([v["gain"]["p"] for v in F])):
        v["gain"]["holm"] = float(h)
        rows.append(f"{v['theta']} & {c(v['gain'])} & {v['swaps']:.2f} & {pct(v['false'])} & {v['regret']:.2f} & {v['bound']:.2f} & {v['spread']:.1f} & {v['best']:.1f}")
    REP["sens_theta"] = F
    tex("sens_theta", tabular("rrrrrrrr", r"$\theta$ & DEFER minus BEST-1 (pp) & swaps & inferior (\%) & loss & bound & DEFER & BEST-1", rows))
    Q = [d for d in D if d[0]["theta"] == 200 and base(d[0])]
    lab = [("deferI", "DEFER"), ("deferI@m0", r"DEFER, $\kappa=0$"), ("deferI@m2", r"DEFER, $\kappa=2$"), ("deferI@cold", "DEFER without a one-shot start plan"), ("deferI@c15", "DEFER with all challenger classes"),
           ("deferI@c4", "DEFER-S (savings thresholds)"), ("nopush", "DEFER-P (pure deferral)"), ("defer", "DEFER-L (local push-down)")]
    Z = {p: (pool(Q, p, "best1"), pool(Q, p, "deferI") if p != "deferI" else None) for p, _ in lab}
    fam = [(p, i) for p in Z for i in (0, 1) if Z[p][i]]
    for (p, i), h in zip(fam, stats.holm([Z[p][i]["p"] for p, i in fam])):
        Z[p][i]["holm"] = float(h)
    REP["sens_variant"] = {p: dict(best1=v[0], deferI=v[1]) for p, v in Z.items()}
    tex("sens_variant", tabular("l" + "r" * (len(Q) + 2), "Variant & " + " & ".join(NET[k["network"]] for k, _, _ in Q) + " & minus BEST-1 (pp) & minus DEFER (pp)",
                                [f"{l} & " + " & ".join(pct(1 - X[p][0].mean() / X["none"][0].mean()) for _, X, _ in Q) + f" & {c(Z[p][0])} & " + (c(Z[p][1]) if Z[p][1] else "") for p, l in lab]))
    rows, Z = [], {}
    for ns, rule in ((10, "random"), (50, "random"), (1, "degree"), (10, "degree")):
        Q = [d for d in D if d[0]["n_seeds"] == ns and d[0]["seed_rule"] == rule and d[0]["theta"] == 200]
        if Q:
            Z[ns, rule] = {x: pool(Q, "deferI", x) for x in ("sig", "best1")} | dict(lev={p: float(np.mean([1 - X[p][0].mean() / X["none"][0].mean() for _, X, _ in Q])) for p in ("best1", "deferI")}, none=float(np.mean([X["none"].mean() for _, X, _ in Q])),
                             sig_available="sig" in Q[0][1])
    fam = [(k, x) for k in Z for x in ("sig", "best1")]
    for (k, x), h in zip(fam, stats.holm([Z[k][x]["p"] for k, x in fam])):
        Z[k][x]["holm"] = float(h)
    for (ns, rule), z in Z.items():
        rows.append(f"{ns} {'random' if rule == 'random' else 'high-degree'} & {z['none']:.0f} & {pct(z['lev']['best1'])} & {pct(z['lev']['deferI'])} & {c(z['sig'])} & {c(z['best1'])}")
    REP["sens_seeds"] = {f"{a}{b}": v for (a, b), v in Z.items()}
    tex("sens_seeds", tabular("lrrrrr", r"Seeds & none & BEST-1 (\%) & DEFER (\%) & DEFER minus SIG (pp) & DEFER minus BEST-1 (pp)", rows))


def part_benders():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "benders.json"))))
    C = {}
    U = T.groupby(["network", "r0", "inst"], sort=False)[[k for k in T if k.startswith("test_")]].mean().reset_index()  # budgets share a seed set: one value per seed set
    pair = [("test_benders", "test_ag"), ("test_deferI", "test_benders"), ("test_nopush", "test_benders"), ("test_deferI_benders", "test_deferI"), ("test_nopush_benders", "test_nopush")]
    for a, b in pair:
        C[f"{a}|{b}"] = {x: stats.contrast(z[a].to_numpy(), z[b].to_numpy()) for x, z in U.groupby("network", sort=False)}
        for x, h in zip(C[f"{a}|{b}"], stats.holm([v["p"] for v in C[f"{a}|{b}"].values()])):
            C[f"{a}|{b}"][x]["holm"] = float(h)
    REP["benders_contrasts"] = {k: {x: {q: float(w) for q, w in v.items()} for x, v in d.items()} for k, d in C.items()}
    mk = lambda k, x: f"${star_p(C[k][x]['holm'])}$" if star_p(C[k][x]["holm"]) else ""
    rows = []
    for x, z in T.groupby("network", sort=False):
        s = lambda k, base="test_none": pct(1 - z[k].sum() / z[base].sum())
        gap = (z.saa_ag - z.saa_opt) / z.saa_none.clip(lower=1e-9)
        rows.append(f"{NET[x]} & {int(z.optimal.sum())}/{len(z)} & {z.sec.median():.1f} & {z.sec_deferI.median():.2f} & {pct(gap[z.optimal].mean())} & {s('test_ag')}{mk('test_benders|test_ag', x)} & {s('test_gr')} & {s('test_benders')} & {s('test_nopush_benders')} & {s('test_nopush')}{mk('test_nopush|test_benders', x)} & {s('test_deferI')}{mk('test_deferI|test_benders', x)} & {s('test_deferI_benders')}")
        REP.setdefault("benders", {})[x] = dict(solved=int(z.optimal.sum()), n=len(z), sec=float(z.sec.median()), secD=float(z.sec_deferI.median()), gap=float(gap[z.optimal].mean()), **{k: float(1 - z[k].sum() / z.test_none.sum()) for k in z if k.startswith("test_")})
    tex("benders", tabular("lrrrrrrrrrrr", r" & & \multicolumn{2}{c}{seconds} & AG gap & \multicolumn{3}{c}{prevented, one-shot (\%)} & \multicolumn{4}{c}{prevented, adaptive (\%)} \\" "\n" r"Network & solved & exact & DEFER & (\%) & AG & GR & exact & exact+P & DEFER-P & DEFER & exact+DEFER", rows))


def part_sigsize():
    T = pd.DataFrame(json.load(open(os.path.join(OUT, "sigsize.json"))))
    cols = [("sig4096", "SIG, 4,096 targets"), ("sig16384", "SIG, 16,384 targets"), ("sig65536", "SIG, 65,536 targets"), ("sig262144", "SIG, 262,144 targets"), ("ag", "AG, 1,000 samples")]
    nets = list(T.network.unique())
    L = {k: {x: float(1 - z[k].sum() / z.none.sum()) for x, z in T.groupby("network")} for k, _ in cols}
    REP["sigsize"] = L | {"big_minus_default": stats.pooled([((z.sig16384 - z.sig262144) / z.none.mean()).to_numpy() for _, z in T.groupby("network")])}
    tex("sigsize", tabular("l" + "r" * (len(nets) + 1), "Plan & " + " & ".join(NET[x] for x in nets) + " & mean", [f"{l} & " + " & ".join(pct(L[k][x]) for x in nets) + f" & {pct(np.mean(list(L[k].values())))}" for k, l in cols]))


def part_scaling():
    T = json.load(open(os.path.join(OUT, "scaling.json")))
    rows = []
    for z in T:
        x = z["network"]
        nm = NET.get(x) or (("small world" if x.startswith("ws") else "scale free") + f", $n=10^{{{len(x.split(':')[1]) - 1}}}$")
        if "error" in z and z["error"] != "TimeoutExpired":
            raise RuntimeError(f"scaling run of {x} failed: {z}")
        if "error" in z:
            rows.append(f"{nm} & & & {z['b']} & {2 * z['theta']} & \\multicolumn{{9}}{{c}}{{time limit exceeded}}")
        else:
            rows.append(f"{nm} & {z['n']:,} & {z['m']:,} & {z['b']} & {2 * z['theta']} & {z['reach']:.0f} & {z['rounds']:.1f} & {z['sec_ag']:.2f} & {z['sec_gr']:.2f} & {z['sec_sig']:.2f} & {z['sec_nopush']:.2f} & {z['sec_deferI']:.2f} & {z['max_deferI']:.1f} & {z['mem_mb']:.0f}")
    tex("scaling", tabular("lrrrrrrrrrrrrr", r"Network & $n$ & $m$ & $b$ & $\theta$ & spread & rounds & AG & GR & SIG & DEFER-P & DEFER & max. & MB", rows))
    REP["scaling"] = T


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "contrasts"), exist_ok=True)
    rp = os.path.join(OUT, "report.json")
    if os.path.exists(rp):
        REP.update(json.load(open(rp)))
    parts = sys.argv[1:] or [p for p in ("main", "equal", "rivals", "star", "trees", "synthetic", "robustness", "delay", "sensitivity", "benders", "sigsize", "scaling", "tolerance", "effort", "shadow", "startol") if os.path.exists(os.path.join(OUT, p)) or os.path.exists(os.path.join(OUT, p + ".json"))]
    for p in parts:
        REP.pop(p, None)
        globals()["part_" + p]()
        with open(rp, "w") as f:
            json.dump(REP, f, indent=1, default=float)
        print("done", p, flush=True)
