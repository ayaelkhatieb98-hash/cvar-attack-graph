"""
benders.py - multi-cut Benders (L-shaped) decomposition for the CVaR attack-graph model.

Why it works here
-----------------
Given the first-stage plan (arcs x, detectors D) the second stage has a closed form: z_j is the
max over in-arcs of (p_a * z_i - x_a), clipped at 0, i.e. a propagation along the DAG.  The expected
unprotected loss  Z_s(x) = sum_t loss_t z_t  is therefore CONVEX and piecewise linear in x, and a
subgradient comes from one backward pass (no LP is solved):  for each scenario s,
    g_a,s = Delta_head(a),s  if arc a is the argmax into its head node, else 0
    Z_s(x) >= Z_s(xhat) - sum_a g_a,s (x_a - xhat_a)
Detection enters only as a scalar residual  r_c = max(0, 1 - sum_k d_k)  for each detector set c
(at most 2 of 3 detectors = 7 sets), chosen by binaries w_c:
    L_s >= r_c * Z_s - r_c * Zmax * (1 - w_c)
CVaR uses Rockafellar-Uryasev.  The master is a MIP (PuLP + CBC) over x, w, Z_s, L_s, u_s, eta.
Optimal in the same sense as the extensive form (it solves exactly the same problem).
"""
import itertools
import time

import numpy as np
import pulp

import scalable as SC

DET, COST_PER_UNIT, ALPHA = SC.DET, SC.COST_PER_UNIT, SC.ALPHA


def combos(max_det=2):
    ks = list(DET)
    out = []
    for r in range(max_det + 1):
        out += [list(c) for c in itertools.combinations(ks, r)]
    return out


def residual(c):
    return max(0.0, 1.0 - sum(DET[k][1] for k in c))


class Sub:
    """Vectorised subproblem over all scenarios for one graph."""

    def __init__(self, g, P):
        self.g, self.P = g, P
        self.S, self.A = P.shape
        n = g["n"]
        self.ent = set(g["entries"])
        self.inarcs = [[] for _ in range(n)]
        self.outarcs = [[] for _ in range(n)]
        for a, (i, j) in enumerate(g["arcs"]):
            self.inarcs[j].append(a)
            self.outarcs[i].append(a)
        # topological order = by layer
        lo = g["layer_of"]
        self.order = sorted((j for j in range(n) if j not in self.ent), key=lambda j: lo[j])
        self.tloss = {t: float(g["loss"][q]) for q, t in enumerate(g["targets"])}
        self.Zmax = float(sum(self.tloss.values()))

    def solve(self, x):
        """x: array(A) in [0,1].  Returns Z (S,) and subgradient coefficients G (S, A) >= 0."""
        g, P, S, A = self.g, self.P, self.S, self.A
        n = g["n"]
        z = np.zeros((n, S))
        z[list(self.ent)] = 1.0
        act = -np.ones((n, S), dtype=np.int32)
        for j in self.order:
            best = np.zeros(S)
            ba = -np.ones(S, dtype=np.int32)
            for a in self.inarcs[j]:
                i = g["arcs"][a][0]
                v = P[:, a] * z[i] - x[a]
                m = v > best
                best = np.where(m, v, best)
                ba = np.where(m, a, ba)
            z[j] = best
            act[j] = ba
        Z = np.zeros(S)
        for t, l in self.tloss.items():
            Z += l * z[t]
        Delta = np.zeros((n, S))
        for t, l in self.tloss.items():
            Delta[t] = l * (z[t] > 0)
        G = np.zeros((S, A))
        for j in reversed(self.order):
            d = Delta[j]
            if not d.any():
                continue
            for a in self.inarcs[j]:
                m = act[j] == a
                if not m.any():
                    continue
                G[m, a] = d[m]
                i = g["arcs"][a][0]
                if i not in self.ent:
                    Delta[i] += np.where(m, P[:, a] * d, 0.0)
        return Z, G


def cvar_ru(L, alpha=ALPHA):
    """min over eta of eta + sum (L-eta)+ / ((1-alpha) S): exact for the empirical distribution."""
    S = len(L)
    best = np.inf
    for eta in np.unique(L):
        v = eta + np.maximum(L - eta, 0).sum() / ((1 - alpha) * S)
        best = min(best, v)
    return best


def plan_value(sub, x, c, lam):
    """True model objective of a plan on the training scenarios (what the master lower-bounds)."""
    Z, _ = sub.solve(x)
    L = residual(c) * Z
    fixed = COST_PER_UNIT * float(np.dot(sub.g["cost"], x)) + sum(DET[k][0] for k in c)
    return fixed + L.mean() + lam * cvar_ru(L), Z


def solve_benders(g, P, lam, budget, max_det=2, tl=120, tol=0.005, master_tl=60, verbose=False, init=None, lp_rounds=40):
    t0 = time.time()
    sub = Sub(g, P)
    S, A = sub.S, sub.A
    C = combos(max_det)
    rc = [residual(c) for c in C]
    fc = [sum(DET[k][0] for k in c) for c in C]
    m = pulp.LpProblem("master", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x{a}", cat="Binary") for a in range(A)]
    w = [pulp.LpVariable(f"w{k}", cat="Binary") for k in range(len(C))]
    Z = [pulp.LpVariable(f"Z{s}", lowBound=0) for s in range(S)]
    Ls = [pulp.LpVariable(f"L{s}", lowBound=0) for s in range(S)]
    u = [pulp.LpVariable(f"u{s}", lowBound=0) for s in range(S)]
    eta = pulp.LpVariable("eta")
    m += (pulp.lpSum(COST_PER_UNIT * int(g["cost"][a]) * x[a] for a in range(A))
          + pulp.lpSum(fc[k] * w[k] for k in range(len(C)))
          + (1.0 / S) * pulp.lpSum(Ls) + lam * (eta + (1.0 / ((1 - ALPHA) * S)) * pulp.lpSum(u)))
    m += pulp.lpSum(int(g["cost"][a]) * x[a] for a in range(A)) <= budget
    m += pulp.lpSum(w) == 1
    for s in range(S):
        m += u[s] >= Ls[s] - eta
        for k in range(len(C)):
            if rc[k] > 0:
                m += Ls[s] >= rc[k] * Z[s] - rc[k] * sub.Zmax * (1 - w[k])
    ub, best, it, lb = np.inf, None, 0, -np.inf
    seeds = [np.zeros(A)] + ([init] if init is not None else [])
    ncuts = 0

    def add_cuts(xh):
        nonlocal ncuts
        Zh, G = sub.solve(xh)
        for s in range(S):
            nz = np.nonzero(G[s])[0]
            m.__iadd__(Z[s] + pulp.lpSum(float(G[s, a]) * x[a] for a in nz)
                       >= float(Zh[s] + (G[s, nz] * xh[nz]).sum()))
            ncuts += 1
        return Zh

    for xh in seeds:                                  # warm cuts from heuristic plans
        add_cuts(np.asarray(xh, float))
    # ---- phase A: Kelley cutting-plane on the LP relaxation, once per detector set.
    # Cuts bound Z_s(x), which does not depend on the detectors, so every cut is valid for the
    # whole master.  Cuts taken at fractional points are far stronger than integer-point cuts.
    cut_list = []                                     # (s, nz, coeffs, rhs) shared by every LP

    def lp_solve(k):
        lp = pulp.LpProblem("lp", pulp.LpMinimize)
        lx = [pulp.LpVariable(f"lx{a}", 0, 1) for a in range(A)]
        lZ = [pulp.LpVariable(f"lZ{s}", lowBound=0) for s in range(S)]
        lL = [pulp.LpVariable(f"lL{s}", lowBound=0) for s in range(S)]
        lu = [pulp.LpVariable(f"lu{s}", lowBound=0) for s in range(S)]
        le = pulp.LpVariable("le")
        lp += (pulp.lpSum(COST_PER_UNIT * int(g["cost"][a]) * lx[a] for a in range(A)) + fc[k]
               + (1.0 / S) * pulp.lpSum(lL) + lam * (le + (1.0 / ((1 - ALPHA) * S)) * pulp.lpSum(lu)))
        lp += pulp.lpSum(int(g["cost"][a]) * lx[a] for a in range(A)) <= budget
        for s in range(S):
            lp += lu[s] >= lL[s] - le
            lp += lL[s] >= rc[k] * lZ[s]
        for (s, nz, co, rhs) in cut_list:
            lp += lZ[s] + pulp.lpSum(float(c_) * lx[a] for a, c_ in zip(nz, co)) >= rhs
        lp.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=30))
        xv = np.array([v.varValue or 0.0 for v in lx])
        zv = np.array([v.varValue or 0.0 for v in lZ])
        return xv, zv

    if lp_rounds > 0:
        for k in range(len(C)):
            for r in range(lp_rounds):
                if time.time() - t0 > 0.4 * tl:
                    break
                xv, zv = lp_solve(k)
                Zh, G = sub.solve(xv)
                viol = 0.0
                for s in range(S):
                    nz = np.nonzero(G[s])[0]
                    rhs = float(Zh[s] + (G[s, nz] * xv[nz]).sum())
                    viol = max(viol, Zh[s] - zv[s])
                    cut_list.append((s, nz, G[s, nz].copy(), rhs))
                    m.__iadd__(Z[s] + pulp.lpSum(float(G[s, a]) * x[a] for a in nz) >= rhs)
                    ncuts += 1
                if viol < 1e-3 * max(sub.Zmax, 1.0):
                    break
    status = "optimal"
    while True:
        it += 1
        left = tl - (time.time() - t0)
        if left <= 1:
            status = "time_limit"
            break
        m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=int(min(master_tl, max(2, left))), gapRel=1e-4,
                                  threads=min(2, 2)))
        lb = max(lb, pulp.value(m.objective) if m.status == 1 else lb)
        xh = np.array([1.0 if (v.varValue or 0) > 0.5 else 0.0 for v in x])
        ch = max(range(len(C)), key=lambda k: (w[k].varValue or 0))
        val, _ = plan_value(sub, xh, C[ch], lam)
        if val < ub - 1e-9:
            ub, best = val, (xh.copy(), list(C[ch]))
        if verbose:
            print(f"   it {it:3d} LB {lb:9.1f} UB {ub:9.1f} gap {(ub-lb)/max(ub,1e-9):6.2%} cuts {ncuts}", flush=True)
        if (ub - lb) <= tol * max(abs(ub), 1.0):
            break
        add_cuts(xh)
    secs = time.time() - t0
    gap = max(0.0, (ub - lb) / max(abs(ub), 1e-9)) if np.isfinite(lb) else None
    return best[0], best[1], secs, gap, it, status
