"""Pre-specified experiment suites of the revised study.

A first pilot (master seed 20270111, four weighted-cascade cells) showed that AG with DEFER's total sample budget
closes the gap to a DEFER run that starts from a 200-sample plan. The protocol was therefore fixed as follows and the
master seed changed, so that no pilot data enter the confirmatory results: every method plans with theta0 = 2000
samples in round 0; DEFER uses theta = 200 planning and 200 held-out samples in later rounds; re-planning competitors
use 400 samples in later rounds; AG-E (ag_eq) receives the total number of samples of the most demanding DEFER run.
"""
MAIN_POL = ["none", "proximity", "ag", "gr", "lsbm", "commit", "kR@3", "kR@10", "aT@0.1", "aT@0.4", "nopush", "defer", "deferB", "ag_eq", "ag@small", "deferB@small"]
CORE = ["none", "proximity", "ag", "commit", "kR@3", "aT@0.1", "nopush", "defer", "deferB", "ag_eq"]
REAL = ["powergrid", "euroroad", "cagrqc", "cahepth", "lastfmasia", "gnutella08", "emaileucore", "wikivote", "facebook", "internetas"]
MODELS = [dict(prob="wc"), dict(prob="const", r0=0.8), dict(prob="const", r0=1.2), dict(prob="het", r0=1.2)]


def main():
    return [dict(network=n, **m, n_seeds=10, budgets=[5, 20, 50], instances=100, draws=3, theta=200, policies=MAIN_POL)
            for m in MODELS for n in REAL]


def synthetic():
    nets = ["grid:1024", "ws:1000:k=4:p=0.1", "rgg:1000:deg=6", "er:1000:p=0.004", "ba:1000:m=2", "tree:1000"]
    return [dict(network=n, prob="const", r0=r, net_seed=s, n_seeds=5, budgets=[5, 10, 20], instances=60, draws=5, theta=200, policies=CORE)
            for r in (0.6, 0.9, 1.2, 1.5) for s in (101, 102) for n in nets]


ROB_NETS = [("powergrid", 1.2), ("euroroad", 1.2), ("cagrqc", 1.2), ("lastfmasia", 1.2), ("wikivote", 1.2)]


def robustness():
    W = [dict(world={}), dict(world=dict(scale=0.5)), dict(world=dict(scale=2.0)), dict(world=dict(noise=1.0)),
         dict(prob="het", world=dict(mean_only=1)),
         dict(world=dict(corr="source", rho=0.3)), dict(world=dict(corr="global", rho=0.1)),
         dict(detect=0.8), dict(detect=0.5), dict(delay=1), dict(delay=2),
         dict(world=dict(fail=0.05)), dict(world=dict(fail=0.2)), dict(world=dict(fail=0.05, target=1)), dict(world=dict(fail=0.2, fail_kind="edge"))]
    pol = ["none", "proximity", "ag", "nopush", "deferB", "nopush@h1", "nopush@h2", "ag_eq"]
    return [{**dict(network=n, prob="const", r0=r, n_seeds=10, budgets=[20], instances=100, draws=5, theta=200, policies=pol), **w}
            for w in W for n, r in ROB_NETS]


def sensitivity():
    out = []
    pol = ["ag", "nopush", "defer", "defer@lam1", "defer@lam2", "defer@lam3", "deferB", "nopush@m0", "nopush@m2", "deferB@m0", "deferB@m2", "ag_eq"]
    for n, r in ROB_NETS:
        for th in (50, 100, 200, 400, 800):
            out.append(dict(network=n, prob="const", r0=r, n_seeds=10, budgets=[20], instances=60, draws=5, theta=th, theta0=max(th, 2000),
                            policies=pol if th == 200 else ["ag", "nopush", "deferB", "ag_eq"], theta_check=4000))
        for ns, rule in ((1, "degree"), (10, "degree"), (50, "random")):
            out.append(dict(network=n, prob="const", r0=r, n_seeds=ns, seed_rule=rule, budgets=[20], instances=60, draws=5, theta=200,
                            policies=["none", "ag", "nopush", "defer", "deferB", "ag_eq"]))
    return out


SUITES = dict(main=main, synthetic=synthetic, robustness=robustness, sensitivity=sensitivity)
