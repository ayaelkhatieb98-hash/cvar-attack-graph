"""Value of extra budget with budgets in absolute cost units (the 5-40% fractions never bind: the plans use ~6 units)."""
import sys, numpy as np
import experiments as E
import scalable as SC
units = [2, 4, 6, 8, 12, 20]
rows = []
for sd in range(10):
    g, _ = E.mkgraph(100, 1000 + sd)
    P, test = SC.gen(g, 30, sd), SC.gen(g, 1000, 777 + sd)
    for u in units:
        x, d, s, gp = E.solve(g, P, 1.0, u, tl=60)
        m = E.metr(g, x, d, test); m.update(graph=sd, units=u, used=float(np.dot(g["cost"], x)))
        rows.append(m)
    print("graph", sd, flush=True)
    E.write("budget", rows)
print(f"{'units':>6}{'used':>7}{'spend':>8}{'E[L]':>8}{'spend+E[L]':>12}{'CVaR90':>8}{'worst':>7}{'obj':>7}{'arcs':>6}")
for u in units:
    Q = [r for r in rows if r["units"] == u]
    f = lambda k: np.mean([r[k] for r in Q])
    print(f"{u:>6}{f('used'):>7.1f}{f('spend'):>8.0f}{f('EL'):>8.0f}{f('total'):>12.0f}{f('CVaR'):>8.0f}{f('worst'):>7.0f}{f('obj'):>7.0f}{f('arcs'):>6.1f}")
