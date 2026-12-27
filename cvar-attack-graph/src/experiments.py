"""
experiments.py - all remaining experiments of the next-steps list.  Solver: HiGHS (hmodel.solve_ext).

  python experiments.py main    --sizes 50 100 200 --graphs 10     stronger baselines, paired statistics
  python experiments.py solvers                                     CBC vs HiGHS vs Benders (time, gap)
  python experiments.py saa     --n 100 --graphs 3 --S 30 100 --M 8 optimality gap (Mak-Morton-Wood), VSS/EVPI
  python experiments.py worlds  --n 100 --graphs 10                 plans tested in other threat worlds
  python experiments.py pareto  --n 100 --graphs 10                 lambda sweep and budget sweep
  python experiments.py detcap  --sizes 100 200 400 --graphs 5      cap on what detection can remove
Every run writes results_<name>.csv next to this file.
"""
import argparse
import csv
import sys
import time

import numpy as np

import benders as B
import hmodel as H
import scalable as SC

DET, CPU = SC.DET, SC.COST_PER_UNIT
ALPHA = SC.ALPHA
import os
CAND = SC.load_candidates(os.environ.get("CAND_FILE", "candidates.csv"))   # CAND_FILE=candidates_recent.csv for the 2024+ set


# ------------------------------------------------------------------ helpers
def mkgraph(n, seed, topology="segmented", bf=0.15):
    g = SC.make_graph(n, seed, CAND, topology)
    return g, max(6, int(bf * g["cost"].sum()))


def cvar_exact(L, a=ALPHA):
    S = len(L)
    k = (1 - a) * S
    Ls = np.sort(L)[::-1]
    m = int(np.floor(k + 1e-9))
    return (Ls[:m].sum() + (k - m) * (Ls[m] if m < S else 0.0)) / k


def losses(g, x, dets, P, rmin=0.0):
    S = P.shape[0]
    z = np.zeros((g["n"], S))
    z[g["entries"]] = 1.0
    for a, (i, j) in enumerate(g["arcs"]):
        v = np.maximum(0.0, P[:, a] * z[i] - (1.0 if x[a] else 0.0))
        np.maximum(z[j], v, out=z[j])
    resid = max(rmin, 1.0 - sum(DET[k][1] for k in dets))
    return (g["loss"][None, :] * z[g["targets"]].T).sum(1) * resid


def fixed_cost(g, x, dets):
    return CPU * float(np.dot(g["cost"], x)) + sum(DET[k][0] for k in dets)


def metr(g, x, dets, P, lam=1.0, rmin=0.0):
    L = losses(g, x, dets, P, rmin)
    f = fixed_cost(g, x, dets)
    cv = cvar_exact(L)
    return dict(spend=f, EL=float(L.mean()), total=f + float(L.mean()), CVaR=float(cv), worst=float(L.max()),
                obj=f + float(L.mean()) + lam * float(cv), arcs=int(np.sum(x)), dets="+".join(dets))


def solve(g, P, lam, budget, tl=120, gap=0.01, rmin=0.0):
    x, dets, secs, gp, res = H.solve_ext(g, P, lam, budget, tl=tl, gap=gap, rmin=rmin)
    return np.array(x), list(dets), secs, gp


def greedy2(g, P, budget, lam, max_det=2, rmin=0.0, tmax=120):
    """Greedy on  spend + E[loss] + lam*CVaR  (lam=0 is the risk-neutral greedy of scalable.py)."""
    A = len(g["arcs"])
    xm, dets, used = np.zeros(A), [], 0
    t0 = time.time()
    cur = metr(g, xm, dets, P, lam, rmin)["obj"]
    while time.time() - t0 < tmax:
        best, bv = None, cur - 1e-9
        for a in range(A):
            if xm[a] == 0 and used + g["cost"][a] <= budget:
                xm[a] = 1
                v = metr(g, xm, dets, P, lam, rmin)["obj"]
                xm[a] = 0
                if v < bv:
                    best, bv = ("arc", a), v
        if len(dets) < max_det:
            for k in DET:
                if k not in dets:
                    v = metr(g, xm, dets + [k], P, lam, rmin)["obj"]
                    if v < bv:
                        best, bv = ("det", k), v
        if best is None:
            break
        if best[0] == "arc":
            xm[best[1]] = 1
            used += g["cost"][best[1]]
        else:
            dets.append(best[1])
        cur = bv
    return xm, dets


def benefit_rank(g, P, budget):
    """Block arcs in order of (drop in E[loss] when ONLY that arc is blocked) / cost."""
    A = len(g["arcs"])
    base = losses(g, np.zeros(A), [], P).mean()
    gain = np.zeros(A)
    for a in range(A):
        x = np.zeros(A)
        x[a] = 1
        gain[a] = base - losses(g, x, [], P).mean()
    order = sorted(range(A), key=lambda a: -gain[a] / g["cost"][a])
    x, used = np.zeros(A), 0
    for a in order:
        if gain[a] <= CPU * g["cost"][a]:      # only arcs whose own saving exceeds what blocking them costs
            continue
        if used + g["cost"][a] <= budget:
            x[a] = 1
            used += g["cost"][a]
    return x, []


def write(name, rows):
    with open(f"results_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def ci95(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return 0.0
    return 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) == 10 else 1.96 * d.std(ddof=1) / np.sqrt(len(d))


# ------------------------------------------------------------------ main comparison
def exp_main(a):
    rows = []
    for n in a.sizes:
        for sd in range(a.graphs):
            g, bud = mkgraph(n, 1000 + sd)
            test = SC.gen(g, 1000, 777 + sd)
            trP, trC = SC.gen(g, a.S, sd), SC.gen(g, a.S, sd, "cvss")
            plans, secs = {}, {}
            for name, P, lam in [("CVSS-input (Medina-style)", trC, 0), ("Risk-neutral", trP, 0), ("CVaR (ours)", trP, 1)]:
                x, d, s, gp = solve(g, P, lam, bud, tl=a.tl)
                plans[name], secs[name] = (x, d), (s, gp)
            plans["Greedy (E[loss])"] = greedy2(g, trP, bud, 0)
            plans["Greedy (CVaR obj)"] = greedy2(g, trP, bud, 1)
            plans["Benefit rank"] = benefit_rank(g, trP, bud)
            plans["CVSS-rank"] = SC.cvss_rank(g, bud)
            plans["No defense"] = (np.zeros(len(g["arcs"])), [])
            for name, (x, d) in plans.items():
                m = metr(g, x, d, test)
                m.update(n=n, graph=sd, method=name, secs=secs.get(name, (None, None))[0], gap=secs.get(name, (None, None))[1])
                rows.append(m)
            print(f"n={n} graph {sd} done", flush=True)
            write("main", rows)
    print_main(rows)


def print_main(rows):
    for n in sorted({r["n"] for r in rows}):
        R = [r for r in rows if r["n"] == n]
        meth = list(dict.fromkeys(r["method"] for r in R))
        print(f"\n=== n={n}  ({len({r['graph'] for r in R})} graphs, mean +- std; 1000 fresh scenarios) ===")
        print(f"{'method':<28}{'objective':>14}{'spend+E[L]':>12}{'CVaR90':>9}{'worst':>8}{'arcs':>6}")
        for m in meth:
            Q = [r for r in R if r["method"] == m]
            f = lambda k: (np.mean([r[k] for r in Q]), np.std([r[k] for r in Q]))
            o = f("obj")
            print(f"{m:<28}{o[0]:>8.0f}+-{o[1]:<4.0f}{f('total')[0]:>12.0f}{f('CVaR')[0]:>9.0f}{f('worst')[0]:>8.0f}{f('arcs')[0]:>6.1f}")
        for other in ("Risk-neutral", "Greedy (CVaR obj)", "CVSS-input (Medina-style)"):
            C = {r["graph"]: r for r in R if r["method"] == "CVaR (ours)"}
            O = {r["graph"]: r for r in R if r["method"] == other}
            gs = sorted(set(C) & set(O))
            for k, lab in (("obj", "objective"), ("total", "spend+E[loss]"), ("CVaR", "CVaR90"), ("worst", "worst case")):
                d = [C[i][k] - O[i][k] for i in gs]
                print(f"  CVaR minus {other:<26} {lab:<14} {np.mean(d):>8.1f}  95% CI +-{ci95(d):.1f}  (CVaR better on {sum(x < 0 for x in d)}/{len(d)})")


# ------------------------------------------------------------------ solver comparison
def exp_solvers(a):
    rows = []
    for n in a.sizes:
        for sd in range(a.graphs):
            g, bud = mkgraph(n, 1000 + sd)
            P = SC.gen(g, a.S, sd)
            sub = B.Sub(g, P)
            out = {}
            t = time.time()
            x, d, s, gp = solve(g, P, 1.0, bud, tl=a.tl)
            out["HiGHS extensive"] = (x, d, s, gp)
            if n <= 200:
                x, d, s, gp, res = SC_cbc(g, P, bud, a.tl)
                out["CBC extensive"] = (x, d, s, gp)
            if n <= 100:
                xb, db, s, gp, it, st = H.solve_benders_h(g, P, 1.0, bud, tl=a.tl)
                out["Benders (HiGHS master)"] = (xb, db, s, gp)
            for k, (x, d, s, gp) in out.items():
                v, _ = B.plan_value(sub, x, d, 1.0)
                rows.append(dict(n=n, graph=sd, solver=k, obj=v, secs=s, gap=gp, arcs=int(np.sum(x)), dets="+".join(d)))
                print(f"n={n} g{sd} {k:<24} obj {v:8.1f} secs {s:6.1f} gap {gp}", flush=True)
            write("solvers", rows)


def SC_cbc(g, P, bud, tl):
    x, d, s, gp = SC.solve_model(g, P, 1.0, bud, tl=tl)
    return x, d, s, gp, None


# ------------------------------------------------------------------ SAA validation, VSS, EVPI
def exp_saa(a):
    rows = []
    for n in [a.n]:
        for sd in range(a.graphs):
            g, bud = mkgraph(n, 1000 + sd)
            big = SC.gen(g, a.N, 5000 + sd)
            for S in a.S:
                vals, plans = [], []
                for m in range(a.M):
                    P = SC.gen(g, S, 100 * m + 7 + sd)
                    x, d, s, gp = solve(g, P, 1.0, bud, tl=a.tl, gap=0.001)
                    v = metr(g, x, d, P)["obj"]                   # optimal SAA value of this batch
                    vals.append(v)
                    plans.append((x, d))
                ev = [metr(g, x, d, big)["obj"] for x, d in plans]   # true value estimate of each batch's plan
                lbm, lbs = np.mean(vals), np.std(vals, ddof=1) / np.sqrt(a.M)
                bi = int(np.argmin(ev))
                ubm = ev[0]                                       # candidate: plan of batch 0 (not cherry-picked)
                Lc = losses(g, plans[0][0], plans[0][1], big)               # bootstrap the large sample for the UB standard error
                fcand = fixed_cost(g, plans[0][0], plans[0][1])
                rng_b = np.random.default_rng(1)
                bs = []
                for _ in range(200):
                    Lb = Lc[rng_b.integers(0, len(Lc), len(Lc))]
                    bs.append(fcand + Lb.mean() + cvar_exact(Lb))
                ubs = float(np.std(bs, ddof=1))
                gap_abs = ubm - lbm
                gap_se = float(np.sqrt(lbs ** 2 + ubs ** 2))
                rows.append(dict(n=n, graph=sd, S=S, M=a.M, LB_mean=lbm, LB_se=lbs, UB_candidate=ubm, UB_se=ubs,
                                 gap_abs=gap_abs, gap_se=gap_se, gap_rel=gap_abs / ubm, UB_best=min(ev), UB_worst=max(ev),
                                 distinct_plans=len({tuple(np.round(x).astype(int)) for x, _ in plans})))
                print(f"n={n} g{sd} S={S}: LB {lbm:.1f}+-{lbs:.1f}  UB {ubm:.1f}+-{ubs:.1f}  gap {gap_abs:.1f}+-{gap_se:.1f} ({gap_abs/ubm:.1%})  plans {rows[-1]['distinct_plans']}/{a.M}", flush=True)
                write("saa", rows)
    # VSS and EVPI (risk-neutral definitions)
    vr = []
    for sd in range(a.graphs):
        g, bud = mkgraph(a.n, 1000 + sd)
        P = SC.gen(g, 30, sd)
        big = SC.gen(g, a.N, 5000 + sd)
        x, d, _, _ = solve(g, P, 0.0, bud, tl=a.tl, gap=0.001)
        rp_in = metr(g, x, d, P)["total"]
        rp_out = metr(g, x, d, big)["total"]
        Pm = np.tile(P.mean(0), (1, 1))                           # mean-value problem: one scenario with mean probabilities
        xm, dm, _, _ = solve(g, Pm, 0.0, bud, tl=a.tl, gap=0.001)
        eev_in = metr(g, xm, dm, P)["total"]
        eev_out = metr(g, xm, dm, big)["total"]
        ws = []
        for s in range(P.shape[0]):
            xs, ds, _, _ = solve(g, P[s:s + 1], 0.0, bud, tl=60, gap=0.001)
            ws.append(metr(g, xs, ds, P[s:s + 1])["total"])
        wsv = float(np.mean(ws))
        vr.append(dict(graph=sd, RP_in=rp_in, EEV_in=eev_in, WS=wsv, VSS_in=eev_in - rp_in, EVPI_in=rp_in - wsv,
                       RP_out=rp_out, EEV_out=eev_out, VSS_out=eev_out - rp_out))
        print(f"VSS/EVPI graph {sd}: RP {rp_in:.1f} EEV {eev_in:.1f} WS {wsv:.1f} -> VSS {eev_in-rp_in:.1f} EVPI {rp_in-wsv:.1f} | out-of-sample VSS {eev_out-rp_out:.1f}", flush=True)
        write("vss_evpi", vr)


# ------------------------------------------------------------------ other threat worlds
def redraw_cves(g, seed):
    """Same graph, same losses, but every node gets a DIFFERENT real CVE from its zone."""
    rng = np.random.default_rng(seed)
    g2 = dict(g)
    nc = {}
    for j, _ in g["ncve"].items():
        zone = SC.POOLS[SC.LAYER_ZONE[g["layer_of"][j]]]
        comp = [c for c in zone if c in CAND]
        pool = CAND[comp[int(rng.integers(len(comp)))]]
        nc[j] = pool[int(rng.integers(len(pool)))]
    g2["ncve"] = nc
    return g2


WORLDS = {
    "CVSS only": lambda g, S, sd: SC.gen(g, S, sd, "cvss"),
    "rho 0.1": lambda g, S, sd: SC.gen(g, S, sd, "proposed", rho=0.1),
    "rho 0.3 (base)": lambda g, S, sd: SC.gen(g, S, sd, "proposed", rho=0.3),
    "rho 0.5": lambda g, S, sd: SC.gen(g, S, sd, "proposed", rho=0.5),
    "rho 0.7": lambda g, S, sd: SC.gen(g, S, sd, "proposed", rho=0.7),
    "kappa 5 (noisy)": lambda g, S, sd: SC.gen(g, S, sd, "proposed", kappa=5.0),
    "other CVEs": lambda g, S, sd: SC.gen(redraw_cves(g, 31337 + sd), S, sd),
}


def exp_worlds(a):
    train = {"CVSS-input": ("CVSS only", 0), "RN rho0.3": ("rho 0.3 (base)", 0), "CVaR rho0.3": ("rho 0.3 (base)", 1),
             "RN rho0.1": ("rho 0.1", 0), "CVaR rho0.1": ("rho 0.1", 1), "RN rho0.5": ("rho 0.5", 0), "CVaR rho0.5": ("rho 0.5", 1)}
    rows = []
    for sd in range(a.graphs):
        g, bud = mkgraph(a.n, 1000 + sd)
        plans = {}
        for name, (w, lam) in train.items():
            P = WORLDS[w](g, 30, sd)
            x, d, s, gp = solve(g, P, lam, bud, tl=a.tl)
            plans[name] = (x, d)
        plans["Greedy E[loss] rho0.3"] = greedy2(g, WORLDS["rho 0.3 (base)"](g, 30, sd), bud, 0)
        plans["No defense"] = (np.zeros(len(g["arcs"])), [])
        for w, fn in WORLDS.items():
            test = fn(g, 1000, 900 + sd)
            for name, (x, d) in plans.items():
                m = metr(g, x, d, test)
                m.update(graph=sd, world=w, plan=name)
                rows.append(m)
        print(f"graph {sd} done", flush=True)
        write("worlds", rows)
    # regret table: for each world, regret = obj - best obj among the plans
    names = list(dict.fromkeys(r["plan"] for r in rows if r["plan"] != "No defense"))
    print("\nMean objective by test world (rows = plan, columns = world)")
    print(f"{'plan':<24}" + "".join(f"{w[:14]:>16}" for w in WORLDS) + f"{'avg regret':>12}{'max regret':>12}")
    best = {}
    for sd in range(a.graphs):
        for w in WORLDS:
            best[sd, w] = min(r["obj"] for r in rows if r["graph"] == sd and r["world"] == w and r["plan"] != "No defense")
    for p in names:
        cells, regs = [], []
        for w in WORLDS:
            Q = [r for r in rows if r["plan"] == p and r["world"] == w]
            cells.append(np.mean([r["obj"] for r in Q]))
            regs.append(np.mean([r["obj"] - best[r["graph"], w] for r in Q]))
        print(f"{p:<24}" + "".join(f"{c:>16.0f}" for c in cells) + f"{np.mean(regs):>12.1f}{np.max(regs):>12.1f}")


# ------------------------------------------------------------------ Pareto and budget sweep
def exp_pareto(a):
    rows = []
    for sd in range(a.graphs):
        g, bud0 = mkgraph(a.n, 1000 + sd)
        test = SC.gen(g, 1000, 777 + sd)
        P = SC.gen(g, 30, sd)
        for lam in a.lams:
            x, d, s, gp = solve(g, P, lam, bud0, tl=a.tl)
            m = metr(g, x, d, test)
            m.update(graph=sd, kind="lambda", value=lam, secs=s)
            rows.append(m)
        for bf in a.bfs:
            bud = max(6, int(bf * g["cost"].sum()))
            x, d, s, gp = solve(g, P, 1.0, bud, tl=a.tl)
            m = metr(g, x, d, test)
            m.update(graph=sd, kind="budget_frac", value=bf, secs=s)
            rows.append(m)
        print(f"graph {sd} done", flush=True)
        write("pareto", rows)
    for kind in ("lambda", "budget_frac"):
        print(f"\n{kind} sweep (mean over {a.graphs} graphs, test world)")
        print(f"{'value':>8}{'spend':>9}{'E[L]':>9}{'spend+E[L]':>12}{'CVaR90':>9}{'worst':>8}{'arcs':>6}")
        for v in sorted({r["value"] for r in rows if r["kind"] == kind}):
            Q = [r for r in rows if r["kind"] == kind and r["value"] == v]
            f = lambda k: np.mean([r[k] for r in Q])
            print(f"{v:>8}{f('spend'):>9.0f}{f('EL'):>9.0f}{f('total'):>12.0f}{f('CVaR'):>9.0f}{f('worst'):>8.0f}{f('arcs'):>6.1f}")


# ------------------------------------------------------------------ detection cap
def exp_detcap(a):
    rows = []
    for n in a.sizes:
        for sd in range(a.graphs):
            g, bud = mkgraph(n, 1000 + sd)
            test = SC.gen(g, 1000, 777 + sd)
            P = SC.gen(g, 30, sd)
            for rmin in a.rmins:
                for lam in (0, 1):
                    x, d, s, gp = solve(g, P, lam, bud, tl=a.tl, rmin=rmin)
                    m = metr(g, x, d, test, rmin=rmin)
                    m.update(n=n, graph=sd, rmin=rmin, lam=lam, secs=s)
                    rows.append(m)
            print(f"n={n} graph {sd} done", flush=True)
            write("detcap", rows)
    print("\nWhat detection can remove at most (1 - rmin) -> plan composition (mean over graphs)")
    print(f"{'n':>5}{'rmin':>6}{'lam':>5}{'arcs':>6}{'#det':>6}{'spend+E[L]':>12}{'CVaR90':>9}{'worst':>8}")
    for n in a.sizes:
        for rmin in a.rmins:
            for lam in (0, 1):
                Q = [r for r in rows if r["n"] == n and r["rmin"] == rmin and r["lam"] == lam]
                f = lambda k: np.mean([r[k] for r in Q])
                nd = np.mean([len(r["dets"].split("+")) if r["dets"] else 0 for r in Q])
                print(f"{n:>5}{rmin:>6}{lam:>5}{f('arcs'):>6.1f}{nd:>6.1f}{f('total'):>12.0f}{f('CVaR'):>9.0f}{f('worst'):>8.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "solvers", "saa", "worlds", "pareto", "detcap"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--graphs", type=int, default=10)
    ap.add_argument("--S", type=int, nargs="+", default=[30])
    ap.add_argument("--N", type=int, default=5000)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--tl", type=int, default=120)
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4, 8])
    ap.add_argument("--bfs", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.40])
    ap.add_argument("--rmins", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    a = ap.parse_args()
    if a.exp == "main":
        a.S = a.S[0]
        exp_main(a)
    elif a.exp == "solvers":
        a.S = a.S[0]
        exp_solvers(a)
    else:
        {"saa": exp_saa, "worlds": exp_worlds, "pareto": exp_pareto, "detcap": exp_detcap}[a.exp](a)
