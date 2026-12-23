"""Pre-specified experiment suites of the revised study.

Design decisions (the policy class, theta = 200, the 11 policies, networks, budgets) were taken on pilot runs with master
seeds 7 and 20270111. The suites below use a new master seed (bench.DEFAULTS["seed"]), so no pilot instance enters them.
Every one-shot method plans with theta0 = 1000 forward samples (SIG: 16384 targets); DEFER variants start from best1, the
best of the AG, GR and SIG plans on common fresh samples; per round DEFER uses 400 + 400 samples (selection + held-out)
and the re-planning competitors 800.
A run with master seed 20270215 was stopped after one cell because the price equation was not solved accurately for large
prices; that cell was deleted, the solver corrected and the suites restarted with a new master seed.

Primary analysis (fixed before the runs): suite ``main``, DEFER against sig, best1 and the better of kR@3 and aT@0.1, mean
difference in saved spread pooled over networks and budgets within each probability model, seed set as the unit,
studentized sign-flip test, Holm over models. Cell-level comparisons are secondary (Holm over cells and budgets).
"""
ONE = ["none", "proximity", "ag", "gr", "sig", "best1"]
MAIN_POL = ONE + ["commit", "kR@3", "aT@0.1", "nopush", "deferI"]
REAL = ["powergrid", "euroroad", "cagrqc", "cahepth", "lastfmasia", "gnutella08", "emaileucore", "wikivote", "facebook", "internetas"]
MODELS = [dict(prob="const", r0=1.5), dict(prob="const", r0=1.2), dict(prob="het", r0=1.5), dict(prob="const", r0=0.8), dict(prob="wc")]
THREE = ["powergrid", "lastfmasia", "gnutella08"]
FIVE = ["powergrid", "euroroad", "cagrqc", "lastfmasia", "gnutella08"]
B = dict(prob="const", n_seeds=10, theta=200, theta0=1000)


def main():
    return [{**B, "network": n, "budgets": [10, 20, 50], "instances": 60, "draws": 2, "policies": MAIN_POL, **m}
            for m in MODELS for n in REAL]


def synthetic():
    nets = ["grid:1024", "ws:1000:k=4:p=0.1", "rgg:1000:deg=6", "er:1000:p=0.004", "ba:1000:m=2", "tree:1000"]
    return [{**B, "network": n, "r0": r, "net_seed": s, "n_seeds": 5, "budgets": [5, 10, 20], "instances": 60, "draws": 2, "policies": MAIN_POL}
            for r in (0.9, 1.2, 1.5, 2.0) for s in (101, 102) for n in nets]


def equal():
    """Same number of samples for one-shot greedy and DEFER."""
    pol = ["none", "ag", "gr", "best1", "nopush", "deferI", "ag_eq", "gr_eq"]
    return [{**B, "network": n, "r0": r, "budgets": [20], "instances": 60, "draws": 2, "policies": pol, "max_eq": 40000} for r in (1.2, 1.5) for n in FIVE]


def rivals():
    """Parameter grid of the adaptive competitors (Shi et al.): installments and tolerances."""
    pol = ["none", "best1", "kR@2", "kR@3", "kR@5", "kR@10", "aT@0.02", "aT@0.05", "aT@0.1", "aT@0.2", "aT@0.4", "deferI"]
    return [{**B, "network": n, "r0": 1.5, "budgets": [20], "instances": 60, "draws": 2, "policies": pol} for n in FIVE]


def robustness():
    W = [dict(world={}), dict(world=dict(scale=0.5)), dict(world=dict(scale=2.0)), dict(world=dict(noise=1.0)),
         dict(prob="het", world=dict(mean_only=1)),
         dict(world=dict(corr="source", rho=0.3)), dict(world=dict(corr="global", rho=0.1)),
         dict(detect=0.8), dict(detect=0.5), dict(delay=1), dict(delay=2),
         dict(world=dict(fail=0.05)), dict(world=dict(fail=0.2)), dict(world=dict(fail=0.05, target=1)), dict(world=dict(fail=0.2, fail_kind="edge"))]
    pol = ["none", "ag", "gr", "sig", "best1", "kR@3", "nopush", "deferI", "nopush@h1", "nopush@h2"]
    return [{**B, "network": n, "r0": 1.5, "budgets": [20], "instances": 60, "draws": 2, "policies": pol, **w} for w in W for n in THREE]


def sensitivity():
    out = []
    pol = ["none", "sig", "best1", "nopush", "defer", "deferI", "deferI@c4", "deferI@c15", "deferI@m0", "deferI@m2", "deferI@cold"]
    for n in THREE:
        for th in (50, 100, 200, 400, 800):
            out.append({**B, "network": n, "r0": 1.5, "budgets": [20], "instances": 60, "draws": 2, "theta": th, "theta_check": 4000,
                        "policies": pol if th == 200 else ["none", "best1", "deferI"]})
        for ns, rule in ((1, "degree"), (10, "degree"), (50, "random")):
            out.append({**B, "network": n, "r0": 1.5, "n_seeds": ns, "seed_rule": rule, "budgets": [20], "instances": 60, "draws": 2,
                        "policies": ["none", "ag", "gr", "sig", "best1", "nopush", "deferI"]})
    return out


TOL = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def tolerance():
    """Added after the main runs: the tolerance rule with its original scaling (share of the vertices the seeds can reach).

    Same seed sets and realizations as ``main``. The scaling of ``aT`` in ``main`` never waits in round 0, which the original can."""
    return [{**B, "network": n, "budgets": [10, 20, 50], "instances": 60, "draws": 2, "policies": ["none"] + [f"aTo@{a}" for a in TOL], **m}
            for m in MODELS for n in REAL]


def effort():
    """Added after the main runs: one-shot plans with 20 times the forward samples and 4 times the SIG targets; compare with ``equal``."""
    return [{**B, "network": n, "r0": r, "budgets": [20], "instances": 60, "draws": 2, "policies": ["none", "ag", "gr", "sig", "best1"],
             "theta0": 20000, "theta_sig": 65536} for r in (1.2, 1.5) for n in FIVE]


def shadow():
    """Added after the main runs: estimators of the shadow price in the local push-down rule (smallest, mean, median marginal; next unit)."""
    return [{**B, "network": n, "r0": 1.5, "budgets": [20], "instances": 60, "draws": 2,
             "policies": ["none", "best1", "defer", "defer@lam1", "defer@lam2", "defer@lam3", "deferI"]} for n in THREE]


def delay():
    """Added after the robustness runs: planning with a known delay; same seed sets and realizations as the delay cells of ``robustness``."""
    return [{**B, "network": n, "r0": 1.5, "budgets": [20], "instances": 60, "draws": 2, "delay": d,
             "policies": ["none", "sig", "best1", "kR@3", "deferI", "agd", "best1d", "deferd"]} for d in (1, 2) for n in THREE]


SUITES = dict(delay=delay, tolerance=tolerance, effort=effort, shadow=shadow, main=main, synthetic=synthetic, equal=equal, rivals=rivals, robustness=robustness, sensitivity=sensitivity)
