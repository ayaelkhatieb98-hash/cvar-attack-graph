"""
Phase 3 - Experiment harness that tests the contribution claimed in the final deck:
   "Does CVaR reduce severe production-loss outcomes vs the risk-neutral baseline,
    under threat-calibrated (CVSS + EPSS + KEV) scenarios?"

It re-uses the model in phase2_extended.py (keep both files in the same folder).

What it does
  1. Generates TRAIN scenarios (SAA sample) and fresh TEST scenarios (out-of-sample).
  2. Solves: risk-neutral (lambda=0), CVaR (lambda=1, 3), and two simple baselines
     (greedy, CVSS-ranking).
  3. Evaluates each fixed decision on the TEST scenarios (+ a stress test with more uncertainty).
  4. Repeats over R independent training samples (SAA replications) and reports mean +- std.

Run:  python phase3_experiments.py
All input data are still ILLUSTRATIVE placeholders (see phase2_extended.py).
"""
import numpy as np
import phase2_extended as P

ALPHA = P.ALPHA
BUDGET = P.BUDGET_UNITS
R = 5               # SAA replications
S_TRAIN = 60
S_TEST = 2000


# ---------------------------------------------------------------- scenarios
def gen(S, rng, mode="epss", kappa=P.KAPPA, epss_mult=1.0):
    """mode='epss': CVSS + EPSS + KEV (our proposal). mode='cvss': CVSS-only (baseline-style)."""
    out = []
    for _ in range(S):
        p = {}
        for a, (cvss, epss, kev, _) in P.arcs.items():
            if mode == "cvss":
                p[a] = float(np.clip(rng.normal(cvss / 10 * 0.8, 0.1), 0.01, 0.99))
            else:
                e = min(epss * epss_mult, 0.99)
                e = max(e, P.KEV_FLOOR) if kev else e
                e = min(max(e, 1e-3), 1 - 1e-3)
                E = rng.beta(e * kappa, (1 - e) * kappa)
                p[a] = float(np.clip(cvss / 10 * (P.BASE + (1 - P.BASE) * E), 0.01, 0.99))
        out.append(p)
    return out


# ---------------------------------------------------------------- evaluation of a FIXED decision
def losses_of(arc_set, dets, scen):
    """Scenario losses for a fixed first-stage decision (same logic as the optimisation model)."""
    resid = max(0.0, 1.0 - sum(P.detection[k]["d"] for k in dets))
    L = np.zeros(len(scen))
    for s, p in enumerate(scen):
        z = {n: 0.0 for n in P.nodes}
        for e in P.entry:
            z[e] = 1.0
        for _ in range(len(P.nodes)):                    # worst-case (max-product) path
            for (i, j) in P.arcs:
                v = max(0.0, p[(i, j)] * z[i] - (1.0 if (i, j) in arc_set else 0.0))
                if v > z[j]:
                    z[j] = v
        L[s] = sum(P.loss[t] * z[t] * resid for t in P.targets)
    return L


def fixed_costs(arc_set, dets):
    return (sum(P.COST_PER_UNIT * P.arcs[a][3] for a in arc_set)
            + sum(P.detection[k]["cost"] for k in dets))


def metrics(arc_set, dets, scen):
    L = losses_of(set(arc_set), dets, scen)
    var = np.quantile(L, ALPHA)
    tail = L[L >= var].mean() if (L >= var).any() else L.mean()
    c = fixed_costs(arc_set, dets)
    return dict(total=c + L.mean(), EL=L.mean(), CVaR=tail, worst=L.max(), fixed=c)


# ---------------------------------------------------------------- baselines
def greedy(train):
    """Add the action (arc or detection) with the largest in-sample net gain until none helps."""
    arc_set, dets = set(), []
    cur = metrics(arc_set, dets, train)["total"]
    while True:
        best, best_val = None, cur
        used = sum(P.arcs[a][3] for a in arc_set)
        for a in P.arcs:
            if a not in arc_set and used + P.arcs[a][3] <= BUDGET:
                v = metrics(arc_set | {a}, dets, train)["total"]
                if v < best_val - 1e-9:
                    best, best_val = ("arc", a), v
        for k in P.detection:
            if k not in dets and len(dets) < 2:
                v = metrics(arc_set, dets + [k], train)["total"]
                if v < best_val - 1e-9:
                    best, best_val = ("det", k), v
        if best is None:
            return arc_set, dets
        if best[0] == "arc":
            arc_set.add(best[1])
        else:
            dets.append(best[1])
        cur = best_val


def cvss_rank():
    """Block the highest CVSS-per-cost arcs until the budget is used; no detection."""
    order = sorted(P.arcs, key=lambda a: -P.arcs[a][0] / P.arcs[a][3])
    arc_set, used = set(), 0
    for a in order:
        if used + P.arcs[a][3] <= BUDGET:
            arc_set.add(a)
            used += P.arcs[a][3]
    return arc_set, []


# ---------------------------------------------------------------- experiment
def main():
    test = gen(S_TEST, np.random.default_rng(999))
    stress = gen(S_TEST, np.random.default_rng(998), kappa=5, epss_mult=1.5)

    methods = ["Risk-neutral (lam=0)", "CVaR (lam=1)", "CVaR (lam=3)", "Greedy", "CVSS-rank"]
    res = {m: {"test": [], "stress": [], "arcs": []} for m in methods}

    for r in range(R):
        train = gen(S_TRAIN, np.random.default_rng(r))
        decisions = {}
        for name, lam in [("Risk-neutral (lam=0)", 0), ("CVaR (lam=1)", 1), ("CVaR (lam=3)", 3)]:
            out = P.solve(train, lam=lam, alpha=ALPHA, detect_stage="first", max_det=2,
                          budget_units=BUDGET, verbose=False)
            decisions[name] = (set(out["arcs"]), out["det"])
        decisions["Greedy"] = greedy(train)
        decisions["CVSS-rank"] = cvss_rank()

        for m in methods:
            arc_set, dets = decisions[m]
            res[m]["test"].append(metrics(arc_set, dets, test))
            res[m]["stress"].append(metrics(arc_set, dets, stress))
            res[m]["arcs"].append(len(arc_set))
        print(f"replication {r + 1}/{R} done")

    for label in ["test", "stress"]:
        print(f"\n=== OUT-OF-SAMPLE ({label}); mean +- std over {R} replications; $ ===")
        print(f"{'method':<22}{'total cost':>16}{'E[loss]':>14}{'CVaR90':>14}{'worst':>12}{'#arcs':>7}")
        for m in methods:
            row = res[m][label]
            f = lambda key: (np.mean([x[key] for x in row]), np.std([x[key] for x in row]))
            t, e, c, w = f("total"), f("EL"), f("CVaR"), f("worst")
            print(f"{m:<22}{t[0]:>9.0f}+-{t[1]:<5.0f}{e[0]:>8.0f}+-{e[1]:<4.0f}"
                  f"{c[0]:>8.0f}+-{c[1]:<4.0f}{w[0]:>12.0f}{np.mean(res[m]['arcs']):>7.1f}")


if __name__ == "__main__":
    main()
