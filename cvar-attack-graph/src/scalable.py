"""
scalable.py - layered IT/OT attack graphs of any size + scalability and baseline comparison.

Graph: entry -> IT -> DMZ -> OT-supervisory -> targets (4 hops, layered DAG plus a few skip arcs;
wider, not deeper, as n grows, because path probabilities multiply along the path).  Every non-entry NODE gets one real CVE sampled from candidates.csv according to its zone
(IT apps, DMZ gateways, supervisory OT, field devices).  Arc (i->j) uses node j's CVE (same rule as
build_arc_table.py).  In every scenario the exploitation draw E_j ~ Beta is made ONCE per node, so
all arcs into the same node are correlated (more realistic than independent arcs).

Methods compared on 1000 fresh test scenarios (out-of-sample), mean +- std over graph seeds:
  1 Medina-style inputs : risk-neutral model trained on CVSS-only probabilities
  2 Risk-neutral        : lambda = 0, trained on the threat-calibrated scenarios
  3 CVaR (ours)         : lambda = 1, same scenarios
  4 Greedy              : adds the best single action until nothing improves (risk-neutral)
  5 CVSS-rank           : blocks arcs with the highest CVSS/cost until the budget is used
  6 No defense
Solver: extensive form with PuLP + CBC (time limit and 1% gap).  This is the model that Benders /
scenario reduction should replace once the time column explodes.

Needs: phase2_extended.py, calibration.py (for CVSS formulas), candidates.csv in the same folder.
Run:   python scalable.py --sizes 20 50 100 --seeds 3 --tl 60
Writes scalable_results_<topology>.csv  (mesh = dense random links, segmented = few IT jump hosts reach the DMZ)
"""
import argparse
import csv
import os
import re
import time

import numpy as np
import pulp

import calibration as C

DET = {"Vibration": (400.0, 0.50), "ReZeroing": (900.0, 0.65), "CIE": (1500.0, 0.60)}  # cost $, % reduction
COST_PER_UNIT = 60.0
ALPHA, RHO, KEV_FLOOR, KAPPA = 0.90, 0.30, 0.50, 20.0
POOLS = {
    "IT":   ["Windows client (RCE)", "Chrome browser", "Outlook client", "Zoom client", "Database server", "SAP ERP"],
    "DMZ":  ["Industrial router", "PTC ThingWorx", "OSIsoft PI Historian"],
    "SUP":  ["SCADA system", "Engineering station software", "Industrial router", "OSIsoft PI Historian"],
    "FIELD": ["Allen-Bradley PLC", "Siemens PLC", "Haas / Okuma CNC", "Fanuc CNC controller", "Siemens MES"],
}
LAYER_ZONE = [None, "IT", "DMZ", "SUP", "FIELD"]   # entry, IT, DMZ, OT-supervisory, targets (field devices): 4 hops


def load_candidates(path="candidates.csv"):
    by = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["epss"] == "":
            continue
        by.setdefault(r["component"], []).append(
            dict(S=C.exploitability(r["vector"]), epss=float(r["epss"]), kev=r["kev"] == "1", base=float(r["base"])))
    return by


# --------------------------------------------------------------------------- graph
def make_graph(n, seed, cand, topology="mesh"):
    rng = np.random.default_rng(seed)
    n_e = max(2, round(0.05 * n))
    n_t = max(3, round(0.08 * n))
    rest = n - n_e - n_t
    fr = np.array([0.40, 0.20, 0.40])
    mid = np.maximum(2, np.round(fr * rest).astype(int))
    sizes = [n_e] + mid.tolist() + [n_t]
    layer_nodes, layer_of, k = [], [], 0
    for L, sz in enumerate(sizes):
        layer_nodes.append(list(range(k, k + sz)))
        layer_of += [L] * sz
        k += sz
    N = k
    arcs = set()
    for L in range(len(sizes) - 1):
        nxt = layer_nodes[L + 1]
        srcs = layer_nodes[L]
        if topology == "segmented" and L == 1:                  # IT -> DMZ: only a few jump hosts have access
            srcs = [int(u) for u in rng.choice(srcs, size=max(2, int(round(0.12 * len(srcs)))), replace=False)]
        for u in srcs:
            for v in rng.choice(nxt, size=min(len(nxt), int(rng.integers(2, 4))), replace=False):
                arcs.add((u, int(v)))
        for v in nxt:                                           # every node reachable
            if not any(b == v for (_, b) in arcs):
                arcs.add((int(rng.choice(srcs)), v))
        if L + 2 < len(sizes) and topology == "mesh":           # a few skip arcs (none when segmented)
            for u in layer_nodes[L]:
                if rng.random() < 0.10:
                    arcs.add((u, int(rng.choice(layer_nodes[L + 2]))))
    arcs = sorted(arcs, key=lambda a: (layer_of[a[0]], a))
    ncve = {}
    for j in range(n_e, N):
        zone = POOLS[LAYER_ZONE[layer_of[j]]]
        comp = [c for c in zone if c in cand]
        pool = cand[comp[int(rng.integers(len(comp)))]]
        ncve[j] = pool[int(rng.integers(len(pool)))]
    targets = layer_nodes[-1]
    return dict(n=N, arcs=arcs, entries=layer_nodes[0], targets=targets, layer_of=layer_of,
                cost=np.array([int(rng.integers(1, 5)) for _ in arcs]),
                loss=np.round(rng.uniform(900, 2300, len(targets))), ncve=ncve)


# --------------------------------------------------------------------------- scenarios
def gen(g, S, seed, variant="proposed", rho=RHO, kappa=KAPPA):
    rng = np.random.default_rng(seed)
    A = len(g["arcs"])
    node_p = {}
    for j, c in g["ncve"].items():
        if variant == "cvss":
            node_p[j] = np.clip(rng.normal(c["base"] / 10, 0.10, S), 0.01, 0.99)
        else:
            e = max(c["epss"], KEV_FLOOR) if c["kev"] else c["epss"]
            e = min(max(e, 1e-3), 1 - 1e-3)
            E = rng.beta(e * kappa, (1 - e) * kappa, S)
            node_p[j] = np.clip(c["S"] * (rho + (1 - rho) * E), 0.01, 0.99)
    P = np.zeros((S, A))
    for a, (_, j) in enumerate(g["arcs"]):
        P[:, a] = node_p[j]
    return P


# --------------------------------------------------------------------------- evaluation of a fixed plan
def eval_loss(g, xmask, dets, P):
    S = P.shape[0]
    z = np.zeros((g["n"], S))
    z[g["entries"]] = 1.0
    for a, (i, j) in enumerate(g["arcs"]):
        v = np.maximum(0.0, P[:, a] * z[i] - (1.0 if xmask[a] else 0.0))
        np.maximum(z[j], v, out=z[j])
    resid = max(0.0, 1.0 - sum(DET[k][1] for k in dets))
    return (g["loss"][None, :] * z[g["targets"]].T).sum(1) * resid


def metrics(g, xmask, dets, P):
    L = eval_loss(g, xmask, dets, P)
    fixed = COST_PER_UNIT * float(np.dot(g["cost"], xmask)) + sum(DET[k][0] for k in dets)
    var = np.quantile(L, ALPHA)
    cvar = L[L >= var].mean()
    return dict(total=fixed + L.mean(), EL=L.mean(), CVaR=cvar, worst=L.max(), obj=fixed + L.mean() + cvar)


# --------------------------------------------------------------------------- extensive-form model
def solve_model(g, Ptr, lam, budget, max_det=2, tl=60, gap=0.01):
    S, A = Ptr.shape
    ent = set(g["entries"])
    m = pulp.LpProblem("ext", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x{a}", cat="Binary") for a in range(A)]
    D = {k: pulp.LpVariable(f"D_{k}", cat="Binary") for k in DET}
    z = {(j, s): pulp.LpVariable(f"z_{j}_{s}", 0, 1) for j in range(g["n"]) if j not in ent for s in range(S)}
    zeta = {(t, s): pulp.LpVariable(f"zt_{t}_{s}", 0, 1) for t in g["targets"] for s in range(S)}
    y = {(t, k, s): pulp.LpVariable(f"y_{t}_{k}_{s}", 0, 1) for t in g["targets"] for k in DET for s in range(S)}
    eta = pulp.LpVariable("eta")
    u = [pulp.LpVariable(f"u{s}", lowBound=0) for s in range(S)]
    L = [pulp.lpSum(float(g["loss"][q]) * zeta[t, s] for q, t in enumerate(g["targets"])) for s in range(S)]
    cvar = eta + (1.0 / ((1 - ALPHA) * S)) * pulp.lpSum(u)
    m += (pulp.lpSum(COST_PER_UNIT * int(g["cost"][a]) * x[a] for a in range(A))
          + pulp.lpSum(DET[k][0] * D[k] for k in DET)
          + (1.0 / S) * pulp.lpSum(L) + lam * cvar)
    m += pulp.lpSum(int(g["cost"][a]) * x[a] for a in range(A)) <= budget
    m += pulp.lpSum(D.values()) <= max_det
    for s in range(S):
        m += u[s] >= L[s] - eta
        for a, (i, j) in enumerate(g["arcs"]):
            zi = 1.0 if i in ent else z[i, s]
            m += z[j, s] >= float(Ptr[s, a]) * zi - x[a]
        for t in g["targets"]:
            for k in DET:
                m += y[t, k, s] <= z[t, s]
                m += y[t, k, s] <= D[k]
            m += zeta[t, s] >= z[t, s] - pulp.lpSum(DET[k][1] * y[t, k, s] for k in DET)
    log = f"/tmp/cbc_{os.getpid()}.log"
    t0 = time.time()
    m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=tl, gapRel=gap, threads=min(4, os.cpu_count() or 1), logPath=log))
    secs = time.time() - t0
    xm = np.array([1.0 if (v.varValue or 0) > 0.5 else 0.0 for v in x])
    dets = [k for k in DET if (D[k].varValue or 0) > 0.5]
    gap_found = None
    try:
        txt = open(log).read()
        hits = re.findall(r"([-\d.eE+]+) best solution, best possible ([-\d.eE+]+)", txt)
        if hits:
            b, p = float(hits[-1][0]), float(hits[-1][1])
            gap_found = abs(b - p) / max(abs(b), 1e-9)
        if "Optimal solution found" in txt or "Search completed" in txt:
            gap_found = min(gap_found, gap) if gap_found is not None else 0.0
    except Exception:
        pass
    return xm, dets, secs, gap_found


# --------------------------------------------------------------------------- baselines
def greedy(g, Ptr, budget, max_det=2):
    A = len(g["arcs"])
    xm, dets, used = np.zeros(A), [], 0
    cur = metrics(g, xm, dets, Ptr)["total"]
    while True:
        best, bv = None, cur - 1e-9
        for a in range(A):
            if xm[a] == 0 and used + g["cost"][a] <= budget:
                xm[a] = 1
                v = metrics(g, xm, dets, Ptr)["total"]
                xm[a] = 0
                if v < bv:
                    best, bv = ("arc", a), v
        if len(dets) < max_det:
            for k in DET:
                if k not in dets:
                    v = metrics(g, xm, dets + [k], Ptr)["total"]
                    if v < bv:
                        best, bv = ("det", k), v
        if best is None:
            return xm, dets
        if best[0] == "arc":
            xm[best[1]] = 1
            used += g["cost"][best[1]]
        else:
            dets.append(best[1])
        cur = bv


def cvss_rank(g, budget):
    A = len(g["arcs"])
    order = sorted(range(A), key=lambda a: -g["ncve"][g["arcs"][a][1]]["base"] / g["cost"][a])
    xm, used = np.zeros(A), 0
    for a in order:
        if used + g["cost"][a] <= budget:
            xm[a] = 1
            used += g["cost"][a]
    return xm, []


# --------------------------------------------------------------------------- experiment
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tl", type=int, default=60)
    ap.add_argument("--S", type=int, default=30)
    ap.add_argument("--budget_frac", type=float, default=0.15)
    ap.add_argument("--topology", choices=["mesh", "segmented"], default="mesh")
    a = ap.parse_args()
    cand = load_candidates()
    rows = []
    for n in a.sizes:
        res, times = {}, {}
        for sd in range(a.seeds):
            g = make_graph(n, 1000 + sd, cand, a.topology)
            budget = max(6, int(a.budget_frac * g["cost"].sum()))
            test = gen(g, 1000, 777 + sd)
            trP, trC = gen(g, a.S, sd), gen(g, a.S, sd, "cvss")
            plans = {}
            for name, P_, lam in [("1 Medina-style inputs (CVSS, lam=0)", trC, 0),
                                  ("2 Risk-neutral (lam=0)", trP, 0), ("3 CVaR ours (lam=1)", trP, 1)]:
                xm, dets, secs, gp = solve_model(g, P_, lam, budget, tl=a.tl)
                plans[name] = (xm, dets)
                times.setdefault(name, []).append((secs, gp))
            plans["4 Greedy"] = greedy(g, trP, budget)
            plans["5 CVSS-rank"] = cvss_rank(g, budget)
            plans["6 No defense"] = (np.zeros(len(g["arcs"])), [])
            for name, (xm, dets) in plans.items():
                m = metrics(g, xm, dets, test)
                m["arcs"] = int(xm.sum())
                res.setdefault(name, []).append(m)
            print(f"  n={n} seed {sd}: {g['n']} nodes, {len(g['arcs'])} arcs, budget {budget} units", flush=True)
        print(f"\n=== {a.topology} | n = {n} nodes | S = {a.S} train, 1000 test | mean +- std over {a.seeds} graphs | $ ===")
        print(f"{'method':<38}{'objective':>14}{'E[loss]':>13}{'CVaR90':>13}{'worst':>10}{'#arcs':>7}")
        for name, ms in res.items():
            f = lambda k: (np.mean([m[k] for m in ms]), np.std([m[k] for m in ms]))
            o, e, c, w = f("obj"), f("EL"), f("CVaR"), f("worst")
            print(f"{name:<38}{o[0]:>8.0f}+-{o[1]:<4.0f}{e[0]:>7.0f}+-{e[1]:<4.0f}{c[0]:>7.0f}+-{c[1]:<4.0f}"
                  f"{w[0]:>9.0f}{np.mean([m['arcs'] for m in ms]):>7.1f}")
            rows.append([n, name, o[0], o[1], e[0], c[0], w[0]])
        print("solver time (s) / final gap:")
        for name, tg in times.items():
            ts = [t for t, _ in tg]
            gs = [("n/a" if gp is None else f"{gp:.1%}") for _, gp in tg]
            print(f"  {name:<38} mean {np.mean(ts):>6.1f}s  max {np.max(ts):>6.1f}s  gaps {gs}")
        print()
    with open(f"scalable_results_{a.topology}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_nodes", "method", "obj_mean", "obj_std", "EL_mean", "CVaR_mean", "worst_mean"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
