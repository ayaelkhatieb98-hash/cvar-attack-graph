"""
hmodel.py - the same two-stage CVaR model solved with HiGHS (scipy.optimize.milp), as a fairer
solver comparison than CBC, plus a Benders master that uses HiGHS.

  solve_ext(g, P, lam, budget, ...)      extensive form (identical to scalable.solve_model)
  solve_benders_h(g, P, lam, budget, ...) multi-cut Benders; sub-problem from benders.Sub
"""
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import benders as B
import scalable as SC

DET, COST_PER_UNIT, ALPHA = SC.DET, SC.COST_PER_UNIT, SC.ALPHA


class Rows:
    """Incrementally built sparse constraint block  lo <= A v <= hi."""

    def __init__(self):
        self.r, self.c, self.v, self.lo, self.hi, self.n = [], [], [], [], [], 0

    def add(self, cols, vals, lo=-np.inf, hi=np.inf):
        self.r += [self.n] * len(cols)
        self.c += list(cols)
        self.v += list(vals)
        self.lo.append(lo)
        self.hi.append(hi)
        self.n += 1

    def mat(self, nvar):
        return coo_matrix((self.v, (self.r, self.c)), shape=(self.n, nvar)).tocsr()


def combine(base, cuts):
    RR = Rows()
    RR.r = base.r + [r + base.n for r in cuts.r]
    RR.c, RR.v = base.c + cuts.c, base.v + cuts.v
    RR.lo, RR.hi = base.lo + cuts.lo, base.hi + cuts.hi
    RR.n = base.n + cuts.n
    return RR


def _run(c, rows, nvar, integrality, lb, ub, tl, gap):
    t0 = time.time()
    res = milp(c, constraints=LinearConstraint(rows.mat(nvar), rows.lo, rows.hi), integrality=integrality,
               bounds=Bounds(lb, ub), options=dict(time_limit=tl, mip_rel_gap=gap, disp=False))
    return res, time.time() - t0


def solve_ext(g, P, lam, budget, max_det=2, tl=120, gap=0.01, rmin=0.0):
    S, A = P.shape
    n, ent = g["n"], set(g["entries"])
    tg = list(g["targets"])
    kd = list(DET)
    idx = {}
    nv = 0

    def new(name, cnt):
        nonlocal nv
        idx[name] = nv
        nv += cnt
        return idx[name]

    ix = new("x", A)
    iD = new("D", len(kd))
    nonent = [j for j in range(n) if j not in ent]
    jpos = {j: q for q, j in enumerate(nonent)}
    iz = new("z", len(nonent) * S)
    iZe = new("zeta", len(tg) * S)
    iy = new("y", len(tg) * len(kd) * S)
    ie = new("eta", 1)
    iu = new("u", S)
    zv = lambda j, s: iz + jpos[j] * S + s
    ze = lambda q, s: iZe + q * S + s
    yv = lambda q, k, s: iy + (q * len(kd) + k) * S + s
    c = np.zeros(nv)
    for a in range(A):
        c[ix + a] = COST_PER_UNIT * g["cost"][a]
    for k, name in enumerate(kd):
        c[iD + k] = DET[name][0]
    for q in range(len(tg)):
        for s in range(S):
            c[ze(q, s)] = g["loss"][q] / S
    c[ie] = lam
    for s in range(S):
        c[iu + s] = lam / ((1 - ALPHA) * S)
    lb, ub = np.zeros(nv), np.ones(nv)
    lb[ie], ub[ie] = -np.inf, np.inf
    ub[iu:iu + S] = np.inf
    integ = np.zeros(nv)
    integ[ix:ix + A] = 1
    integ[iD:iD + len(kd)] = 1
    R = Rows()
    R.add(range(ix, ix + A), [float(g["cost"][a]) for a in range(A)], hi=budget)
    R.add(range(iD, iD + len(kd)), [1.0] * len(kd), hi=max_det)
    for s in range(S):
        cols = [iu + s, ie] + [ze(q, s) for q in range(len(tg))]
        vals = [1.0, 1.0] + [-float(g["loss"][q]) for q in range(len(tg))]
        R.add(cols, vals, lo=0.0)                                   # u + eta >= L
        for a, (i, j) in enumerate(g["arcs"]):
            if i in ent:
                R.add([zv(j, s), ix + a], [1.0, 1.0], lo=float(P[s, a]))     # z_j + x >= p
            else:
                R.add([zv(j, s), zv(i, s), ix + a], [1.0, -float(P[s, a]), 1.0], lo=0.0)
        for q, t in enumerate(tg):
            for k in range(len(kd)):
                R.add([yv(q, k, s), zv(t, s)], [1.0, -1.0], hi=0.0)
                R.add([yv(q, k, s), iD + k], [1.0, -1.0], hi=0.0)
            cols = [ze(q, s), zv(t, s)] + [yv(q, k, s) for k in range(len(kd))]
            vals = [1.0, -1.0] + [DET[kd[k]][1] for k in range(len(kd))]
            R.add(cols, vals, lo=0.0)                                # zeta >= z - sum d y
            if rmin > 0:
                R.add([ze(q, s), zv(t, s)], [1.0, -rmin], lo=0.0)       # detection cannot remove more than 1 - rmin
    res, secs = _run(c, R, nv, integ, lb, ub, tl, gap)
    if res.x is None:
        return np.zeros(A), [], secs, None, res
    xm = np.round(res.x[ix:ix + A])
    dets = [kd[k] for k in range(len(kd)) if res.x[iD + k] > 0.5]
    g_ = getattr(res, "mip_gap", None)
    return xm, dets, secs, g_, res


def solve_benders_h(g, P, lam, budget, max_det=2, tl=120, tol=0.005, verbose=False, lp_rounds=30):
    t0 = time.time()
    sub = B.Sub(g, P)
    S, A = sub.S, sub.A
    C = B.combos(max_det)
    rc = [B.residual(c) for c in C]
    fc = [sum(DET[k][0] for k in c) for c in C]
    nc = len(C)
    # variables: x(A) w(nc) Z(S) L(S) u(S) eta
    ix, iw, iZ, iL, iu, ie = 0, A, A + nc, A + nc + S, A + nc + 2 * S, A + nc + 3 * S
    nv = ie + 1
    c = np.zeros(nv)
    for a in range(A):
        c[ix + a] = COST_PER_UNIT * g["cost"][a]
    for k in range(nc):
        c[iw + k] = fc[k]
    c[iL:iL + S] = 1.0 / S
    c[iu:iu + S] = lam / ((1 - ALPHA) * S)
    c[ie] = lam
    lb, ub = np.zeros(nv), np.ones(nv)
    ub[iZ:iu + S] = np.inf
    lb[ie], ub[ie] = -np.inf, np.inf
    integ = np.zeros(nv)
    integ[:A + nc] = 1
    base = Rows()
    base.add(range(ix, ix + A), [float(g["cost"][a]) for a in range(A)], hi=budget)
    base.add(range(iw, iw + nc), [1.0] * nc, lo=1.0, hi=1.0)
    for s in range(S):
        base.add([iu + s, ie, iL + s], [1.0, 1.0, -1.0], lo=0.0)
        for k in range(nc):
            if rc[k] > 0:
                # L >= rc Z - rc Zmax (1 - w)  ->  L - rc Z - rc Zmax w >= -rc Zmax
                base.add([iL + s, iZ + s, iw + k], [1.0, -rc[k], -rc[k] * sub.Zmax], lo=-rc[k] * sub.Zmax)
    cuts = Rows()

    def add_cut(xh, store=cuts):
        Zh, G = sub.solve(xh)
        for s in range(S):
            nz = np.nonzero(G[s])[0]
            store.add([iZ + s] + [ix + a for a in nz], [1.0] + [float(G[s, a]) for a in nz],
                      lo=float(Zh[s] + (G[s, nz] * xh[nz]).sum()))
        return Zh

    add_cut(np.zeros(A))
    # phase A: Kelley loop on the LP relaxation for each detector set
    if lp_rounds > 0:
        for k in range(nc):
            for r in range(lp_rounds):
                if time.time() - t0 > 0.35 * tl:
                    break
                lpc = c.copy()
                lpb_l, lpb_u = lb.copy(), ub.copy()
                lpb_l[iw:iw + nc] = 0
                lpb_u[iw:iw + nc] = 0
                lpb_l[iw + k] = lpb_u[iw + k] = 1.0
                RR = combine(base, cuts)
                res, _ = _run(lpc, RR, nv, np.zeros(nv), lpb_l, lpb_u, 30, 1e-6)
                if res.x is None:
                    break
                xv = res.x[ix:ix + A]
                zv_ = res.x[iZ:iZ + S]
                Zh = add_cut(xv)
                if (Zh - zv_).max() < 1e-3 * max(sub.Zmax, 1.0):
                    break
    # phase B: integer master loop
    lbv, ubv, best, it = -np.inf, np.inf, None, 0
    status = "optimal"
    while True:
        it += 1
        left = tl - (time.time() - t0)
        if left <= 1:
            status = "time_limit"
            break
        RR = combine(base, cuts)
        res, _ = _run(c, RR, nv, integ, lb, ub, min(left, 60), 1e-4)
        if res.x is None:
            status = "master_failed"
            break
        lbv = max(lbv, getattr(res, "mip_dual_bound", res.fun))
        xh = np.round(res.x[ix:ix + A])
        ch = int(np.argmax(res.x[iw:iw + nc]))
        val, _ = B.plan_value(sub, xh, C[ch], lam)
        if val < ubv - 1e-9:
            ubv, best = val, (xh.copy(), list(C[ch]))
        if verbose:
            print(f"   it {it:3d} LB {lbv:9.1f} UB {ubv:9.1f} gap {(ubv-lbv)/max(ubv,1e-9):6.2%} cuts {cuts.n}", flush=True)
        if (ubv - lbv) <= tol * max(abs(ubv), 1.0):
            break
        add_cut(xh)
    secs = time.time() - t0
    gap = max(0.0, (ubv - lbv) / max(abs(ubv), 1e-9))
    return best[0], best[1], secs, gap, it, status
