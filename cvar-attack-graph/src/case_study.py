"""
case_study.py - a stylised CNC machining plant built from the Purdue reference architecture (NIST SP 800-82 / ISA-IEC 62443 zones).
NOT a measured plant: topology, arc costs and losses are stated assumptions; the CVEs are real (candidates_recent_clean.csv).
"""
import csv, json, os, sys
import numpy as np
import experiments as E
import scalable as SC
import hmodel as H

# ---------------------------------------------------------------- the plant
# idx: (name, Purdue level, zone for the CVE-redraw world, component, role)
NODES = [
 ("E1 phishing e-mail", 0, None, None), ("E2 vendor remote access", 0, None, None), ("E3 maintenance laptop / USB", 0, None, None),
 ("Office PC (Outlook)", 4, 1, "Outlook client"), ("Collaboration client (Zoom)", 4, 1, "Zoom client"),
 ("Admin PC (Windows)", 4, 1, "Windows client (RCE)"), ("ERP server (SAP)", 4, 1, "SAP ERP"), ("Enterprise database", 4, 1, "Database server"),
 ("DMZ router / firewall", 3.5, 2, "Industrial router"), ("DMZ data historian", 3.5, 2, "OSIsoft PI Historian"),
 ("SCADA server", 3, 3, "SCADA system"), ("Engineering workstation", 3, 3, "Engineering station software"), ("MES server", 3, 3, "Siemens MES"),
 ("Cell network router", 2, 3, "Industrial router"),
 ("Cell PLC A (Allen-Bradley)", 1, 4, "Allen-Bradley PLC"), ("Cell PLC B (Siemens)", 1, 4, "Siemens PLC"), ("Cell PLC C (Micro800)", 1, 4, "Rockwell Micro800"),
 ("CNC-1 5-axis mill", 0.5, 4, "Fanuc CNC controller"), ("CNC-2 mill", 0.5, 4, "Fanuc CNC controller"), ("CNC-3 lathe", 0.5, 4, "Fanuc CNC controller"),
 ("Robot cell", 0.5, 4, "Siemens PLC"), ("Heat-treatment furnace", 0.5, 4, "Allen-Bradley PLC"), ("Conveyor line", 0.5, 4, "Rockwell Micro800"),
]
LOSS = {17: 2300, 18: 1800, 19: 1400, 20: 1500, 21: 2100, 22: 900}     # model units; the relative size follows downtime and scrap
ARCS = [  # (from, to, cost units)  cost = relative effort to block that conduit: host control 1-2, firewall rule or allow-list 2-3, new segmentation or entry-point control 3-4
 (0, 3, 4), (1, 4, 3), (1, 8, 4), (2, 11, 3), (2, 14, 3),   # entry-point controls (mail security + MFA, vendor jump host, USB / laptop control) are the most costly
 (3, 5, 1), (3, 6, 2), (4, 5, 1), (5, 7, 1), (6, 7, 1), (5, 8, 3), (7, 9, 3), (6, 12, 3),
 (8, 9, 1), (8, 10, 3), (8, 11, 3), (9, 10, 2),
 (12, 10, 2), (10, 13, 3), (11, 13, 3), (12, 13, 3), (11, 14, 2), (11, 15, 2),
 (13, 14, 2), (13, 15, 2), (13, 16, 2), (13, 17, 2), (13, 19, 2),
 (14, 17, 1), (14, 18, 1), (14, 21, 1), (15, 19, 1), (15, 20, 1), (16, 22, 1),
]
N = len(NODES)
ENT, TGT = [0, 1, 2], [17, 18, 19, 20, 21, 22]


def topo_sort_arcs(arcs):
    succ = {}
    indeg = {i: 0 for i in range(N)}
    for a, b, _ in arcs:
        succ.setdefault(a, []).append(b); indeg[b] += 1
    order, q = [], [i for i in range(N) if indeg[i] == 0]
    while q:
        u = q.pop(0); order.append(u)
        for v in succ.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    assert len(order) == N, "graph has a cycle"
    rank = {u: k for k, u in enumerate(order)}
    return sorted(arcs, key=lambda t: (rank[t[0]], rank[t[1]]))


def load_rows(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["epss"] != ""]
    return rows


def assign_cves(rows, rotate=0):
    """k-th node of a component gets the k-th ranked CVE of that component (remote, I:H or A:H, id >= 2024; else newest)."""
    by, used = {}, {}
    for comp in {n[3] for n in NODES if n[3]}:
        pool = [r for r in rows if r["component"] == comp and "AV:N" in r["vector"] and ("/I:H" in r["vector"] or "/A:H" in r["vector"])]
        new = [r for r in pool if int(r["cve"].split("-")[1]) >= 2024]
        if new:
            pool = sorted(new, key=lambda r: (-float(r["epss"]), -int(r["kev"])))
        else:
            pool = sorted(pool or [r for r in rows if r["component"] == comp], key=lambda r: r["published"], reverse=True)
        by[comp] = pool
    ncve, meta = {}, {}
    for j, (name, lvl, zone, comp) in enumerate(NODES):
        if comp is None: continue
        k = used.get(comp, 0); used[comp] = k + 1
        r = by[comp][(k + rotate) % len(by[comp])]
        ncve[j] = dict(S=__import__("calibration").exploitability(r["vector"]), epss=float(r["epss"]), kev=r["kev"] == "1", base=float(r["base"]))
        meta[j] = r["cve"]
    return ncve, meta


def build(rows, rotate=0):
    arcs = topo_sort_arcs(ARCS)
    ncve, meta = assign_cves(rows, rotate)
    layer_of = [0 if n[2] is None else n[2] for n in NODES]
    g = dict(n=N, arcs=[(a, b) for a, b, _ in arcs], entries=ENT, targets=TGT, layer_of=layer_of,
             cost=np.array([c for _, _, c in arcs]), loss=np.array([float(LOSS[t]) for t in TGT]), ncve=ncve)
    return g, meta


def arcname(g, a):
    i, j = g["arcs"][a]
    return f"{NODES[i][0].split(' (')[0]} -> {NODES[j][0].split(' (')[0]}"


def describe(g, x, d):
    return [arcname(g, a) for a in range(len(x)) if x[a] > 0.5] + [f"[detector] {k}" for k in d]


if __name__ == "__main__":
    rows = load_rows(os.environ.get("CAND_FILE", "candidates_recent_clean.csv"))
    g, meta = build(rows)
    A = len(g["arcs"]); total = int(g["cost"].sum()); bud = max(6, int(0.15 * total))
    out = {"budget_units": bud, "total_units": total, "nodes": {}, "arcs": [(arcname(g, a), int(g["cost"][a])) for a in range(A)]}
    print(f"plant: {N} nodes, {A} arcs, total cost {total} units, budget {bud} units (15%)")
    for j, c in meta.items():
        r = g["ncve"][j]; print(f"  {j:2d} {NODES[j][0]:<30} {c:<16} S={r['S']:.2f} EPSS={r['epss']:.3f} KEV={int(r['kev'])}")
        out["nodes"][NODES[j][0]] = dict(cve=c, S=round(r["S"], 2), epss=r["epss"], kev=int(r["kev"]))
    test = SC.gen(g, 1000, 777)
    # --- plans trained on 20 independent samples of 30 scenarios
    res = {}
    for name, lam, world in [("CVaR (ours)", 1, "proposed"), ("Risk-neutral", 0, "proposed"), ("CVSS-input", 0, "cvss")]:
        plans = []
        for sd in range(20):
            P = SC.gen(g, 30, sd, world)
            x, d, s, gp = E.solve(g, P, lam, bud, tl=60)
            plans.append((tuple(int(v > 0.5) for v in x), tuple(sorted(d))))
        res[name] = plans
    summary = {}
    for name, plans in res.items():
        cnt = {}
        for p in plans: cnt[p] = cnt.get(p, 0) + 1
        modal, k = max(cnt.items(), key=lambda kv: kv[1])
        x = np.array(modal[0], float); d = list(modal[1])
        m = E.metr(g, x, d, test)
        arcfreq = {arcname(g, a): sum(p[0][a] for p in plans) for a in range(A) if any(p[0][a] for p in plans)}
        summary[name] = dict(metrics=m, modal=describe(g, x, d), modal_freq=k, distinct=len(cnt), arcfreq=arcfreq)
        print(f"\n{name}: modal plan in {k}/20 samples ({len(cnt)} distinct plans)\n   plan: {describe(g, x, d)}\n   metrics: " + ", ".join(f"{a}={b:.0f}" if isinstance(b, float) else f"{a}={b}" for a, b in m.items()))
        print("   arc frequency over samples:", arcfreq)
    P30 = SC.gen(g, 30, 0)
    for name, (x, d) in [("Greedy (E[loss])", E.greedy2(g, P30, bud, 0)), ("Greedy (CVaR obj)", E.greedy2(g, P30, bud, 1)), ("No defense", (np.zeros(A), []))]:
        m = E.metr(g, x, d, test); summary[name] = dict(metrics=m, modal=describe(g, x, d))
        print(f"\n{name}: {describe(g, x, d)}\n   " + ", ".join(f"{a}={b:.0f}" if isinstance(b, float) else f"{a}={b}" for a, b in m.items()))
    # --- Purdue boundary heuristic: block arcs that cross zones from the top (IT->DMZ, DMZ->L3, L3->L2 ...) until the budget is used
    lvl = {j: NODES[j][1] for j in range(N)}
    order = sorted(range(A), key=lambda a: (-max(lvl[g["arcs"][a][0]], lvl[g["arcs"][a][1]]), g["cost"][a]))
    x, used = np.zeros(A), 0
    for a in order:
        i, j = g["arcs"][a]
        if lvl[i] != lvl[j] and used + g["cost"][a] <= bud and lvl[i] >= 2:
            x[a] = 1; used += g["cost"][a]
    m = E.metr(g, x, [], test); summary["Purdue boundary rule"] = dict(metrics=m, modal=describe(g, x, []))
    print(f"\nPurdue boundary rule (block zone-crossing arcs from the top): {describe(g, x, [])}\n   " + ", ".join(f"{a}={b:.0f}" if isinstance(b, float) else f"{a}={b}" for a, b in m.items()))
    out["summary"] = summary
    # --- alternative worlds: regret of the modal plans
    names = ["CVaR (ours)", "Risk-neutral", "CVSS-input", "Greedy (CVaR obj)", "Purdue boundary rule"]
    plan_xd = {}
    for nm in ["CVaR (ours)", "Risk-neutral", "CVSS-input"]:
        pl = res[nm]; cnt = {}
        for p in pl: cnt[p] = cnt.get(p, 0) + 1
        mp = max(cnt.items(), key=lambda kv: kv[1])[0]; plan_xd[nm] = (np.array(mp[0], float), list(mp[1]))
    plan_xd["Greedy (CVaR obj)"] = E.greedy2(g, P30, bud, 1); plan_xd["Purdue boundary rule"] = (x, [])
    worlds = {}
    print("\nObjective in alternative worlds:")
    print(f"{'plan':<24}" + "".join(f"{w[:13]:>14}" for w in E.WORLDS))
    tab = {}
    for w, fn in E.WORLDS.items():
        T = fn(g, 1000, 900)
        for nm in names:
            tab[nm, w] = E.metr(g, plan_xd[nm][0], plan_xd[nm][1], T)["obj"]
    for nm in names:
        print(f"{nm:<24}" + "".join(f"{tab[nm, w]:>14.0f}" for w in E.WORLDS))
    reg = {nm: np.mean([tab[nm, w] - min(tab[n2, w] for n2 in names) for w in E.WORLDS]) for nm in names}
    print("mean regret over worlds:", {k: round(v) for k, v in reg.items()})
    out["worlds"] = {nm: {w: round(tab[nm, w]) for w in E.WORLDS} for nm in names}; out["mean_regret"] = {k: round(v) for k, v in reg.items()}
    # --- rho sweep
    print("\nrho sweep (CVaR plan, 10 samples, modal):")
    out["rho"] = {}
    for rho in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        cnt = {}
        for sd in range(10):
            P = SC.gen(g, 30, sd, "proposed", rho=rho)
            x1, d1, s, gp = E.solve(g, P, 1, bud, tl=60)
            k = (tuple(describe(g, x1, d1)),); cnt[k] = cnt.get(k, 0) + 1
        mp, n_ = max(cnt.items(), key=lambda kv: kv[1])
        print(f"  rho={rho:<4} {n_}/10  {len(mp[0])} items: {list(mp[0])}"); out["rho"][str(rho)] = dict(freq=n_, plan=list(mp[0]))
    # --- budget sweep
    print("\nbudget sweep (CVaR, trained sample 0):")
    out["budget"] = {}
    for u in [3, 6, 9, 12, 18, 30]:
        x1, d1, s, gp = E.solve(g, P30, 1, u, tl=60); m1 = E.metr(g, x1, d1, test)
        print(f"  budget {u:>2}: used {int(np.dot(g['cost'], x1))}, spend {m1['spend']:.0f}, E[L] {m1['EL']:.0f}, CVaR90 {m1['CVaR']:.0f}, obj {m1['obj']:.0f}, plan {describe(g, x1, d1)}")
        out["budget"][str(u)] = dict(used=int(np.dot(g["cost"], x1)), metrics=m1, plan=describe(g, x1, d1))
    # --- CVE rotation: re-assign CVEs within each component (shift the ranking)
    print("\nCVE-assignment sensitivity (rotate ranking, CVaR plan):")
    base_plan = tuple(summary["CVaR (ours)"]["modal"]); same = 0; out["rotate"] = {}
    for rot in range(1, 9):
        g2, _ = build(rows, rot); T2 = SC.gen(g2, 30, 0)
        x2, d2, s, gp = E.solve(g2, T2, 1, bud, tl=60); pl = tuple(describe(g2, x2, d2))
        same += pl == base_plan; out["rotate"][str(rot)] = list(pl)
        print(f"  rotate {rot}: {'same as base' if pl == base_plan else pl}")
    print(f"  same plan in {same}/8")
    json.dump(out, open("case_study.json", "w"), indent=1, default=float)
