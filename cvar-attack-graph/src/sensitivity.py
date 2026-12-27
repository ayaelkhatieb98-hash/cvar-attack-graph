"""
sensitivity.py - two robustness checks for the calibration contribution.

 (1) RHO SWEEP      : how does the optimal defense change with the exploit-readiness floor rho?
                      5 independent SAA samples per rho -> how stable is each decision, and
                      the regret of assuming the wrong rho (cross-evaluation matrix).
 (2) CVE CHOICE     : is the result driven by WHICH CVE we picked for each node?
                      (a) one-at-a-time swap of each node's CVE with its alternatives,
                      (b) 40 random draws that pick, for every node, one CVE among base + alternatives.

Needs in the same folder: phase2_extended.py, phase3_experiments.py, calibration.py,
                          candidates.csv, cves.csv   (cves.csv = output of build_arc_table.py)
Run:  python sensitivity.py            (about 2-6 minutes)       Writes: rho_sensitivity.csv, cve_sensitivity.csv
Regret in (2) is measured in the BASE world (the CVE table you chose), in dollars.
"""
import csv
import random
from collections import Counter

import numpy as np
import phase2_extended as P
import phase3_experiments as X
import calibration as C

ARCS = list(P.arcs)
COST = {a: P.arcs[a][3] for a in ARCS}
cand = {}
for r in csv.DictReader(open(__import__("os").environ.get("CAND_FILE", "candidates.csv"), encoding="utf-8")):
    cand.setdefault(r["cve"], r)
base_rows = {(r["from"], r["to"]): r for r in csv.DictReader(open("cves.csv", encoding="utf-8"))}
BASE_CVE = {j: next(r["cve"] for (i, jj), r in base_rows.items() if jj == j)
            for j in {a[1] for a in ARCS}}

# alternatives per destination node (all taken from candidates.csv; see build_arc_table.py CHOICE)
ALTS = {
    "A":  ["CVE-2020-0618", "CVE-2018-8273"],
    "B":  ["CVE-2021-26828", "CVE-2022-25359"],
    "C":  ["CVE-2020-12001", "CVE-2020-12003"],
    "D":  ["CVE-2019-10969", "CVE-2018-16282"],
    "T1": ["CVE-2016-2200", "CVE-2017-14469"],
    "T2": ["CVE-2019-13585", "CVE-2017-2685"],
    "T3": ["CVE-2020-10604", "CVE-2018-7500"],
}


if __import__("os").environ.get("CHOICE_JSON"):
    # recent-CVE mode: alternatives = the next two best-ranked candidates of the same node (same rules as choose_recent.py)
    NODE_COMPS = {"A": ["Database server"], "B": ["SCADA system"], "C": ["Engineering station software"],
                  "D": ["Industrial router"], "T1": ["Allen-Bradley PLC", "Siemens PLC", "Rockwell Micro800"],
                  "T2": ["Haas / Okuma CNC", "Fanuc CNC controller"],
                  "T3": ["OSIsoft PI Historian", "Siemens MES", "PTC ThingWorx"]}
    ALTS = {}
    for node, comps in NODE_COMPS.items():
        pool = [r for r in cand.values() if r["component"] in comps and "AV:N" in r["vector"] and ("/I:H" in r["vector"] or "/A:H" in r["vector"])
                and int(r["cve"].split("-")[1]) >= 2024 and r["cve"] != BASE_CVE.get(node)]
        pool.sort(key=lambda r: (-float(r["epss"] or 0), -int(r["kev"])))
        ALTS[node] = [r["cve"] for r in pool[:2]]
    print("alternatives per node:", ALTS)


def set_table(choice):
    """choice: node -> CVE id.  Writes into the shared dicts used by calibration/phase2."""
    for a in ARCS:
        r = cand[choice[a[1]]]
        s = C.exploitability(r["vector"])
        C.TABLE[a] = (s, float(r["epss"]), r["kev"] == "1")
        C.CVSS[a] = float(r["base"])
        P.arcs[a] = (float(r["base"]), float(r["epss"]), r["kev"] == "1", COST[a])


def decide(scen, lam=1.0):
    arcs, det = C.decide(scen, lam)
    return frozenset(arcs), tuple(sorted(det))


def fmt(dec):
    arcs, det = dec
    return f"{len(arcs)} arcs {sorted(f'{i}-{j}' for i, j in arcs)} det={list(det) or '-'}"


LAM = 1.0   # same lambda the model optimises with (decide() default)


def cost_in(dec, world):
    """The model's OWN objective evaluated on a world: fixed cost + E[loss] + LAM * CVaR90.
    (Evaluating with cost + E[loss] only would favour plans the model never tried to optimise,
    and produced negative 'regret' values in the first version of this script.)"""
    m = X.metrics(set(dec[0]), list(dec[1]), world)
    return m["total"] + LAM * m["CVaR"]


# ---------------------------------------------------------------------------- (1) rho sweep
def rho_sweep():
    set_table(BASE_CVE)
    rhos = [round(x, 2) for x in np.arange(0.05, 0.81, 0.05)]
    worlds = {r: C.gen("proposed", 1000, seed=500, rho=r) for r in rhos}
    modal = {}
    print("=== (1) rho sweep: modal decision over 5 SAA samples (60 scenarios each) ===")
    print(f"{'rho':>5} {'stability':>10}   decision")
    rows = []
    for r in rhos:
        decs = [decide(C.gen("proposed", 60, seed=100 + k, rho=r)) for k in range(5)]
        (d, n), = Counter(decs).most_common(1)
        modal[r] = d
        print(f"{r:>5} {n:>7}/5   {fmt(d)}")
        rows.append([r, n, len(d[0]), ";".join(sorted(f"{i}-{j}" for i, j in d[0])), "+".join(d[1])])
    with open("rho_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rho", "stability_of_5", "n_arcs", "arcs", "detection"])
        w.writerows(rows)

    probe = [0.1, 0.3, 0.5, 0.7]
    print("\nRegret ($) of the decision made at rho_plan when the TRUE rho is rho_true "
          "(0 = plan was optimal there):")
    print("plan\\true " + "".join(f"{t:>9}" for t in probe))
    for rp in rhos:
        if rp not in (0.1, 0.3, 0.45, 0.5, 0.7):
            continue
        line = ""
        for t in probe:
            reg = cost_in(modal[rp], worlds[t]) - cost_in(modal[t], worlds[t])
            line += f"{reg:>9.0f}"
        print(f"{rp:>9} {line}")


# ---------------------------------------------------------------------------- (2) CVE choice
def cve_choice():
    set_table(BASE_CVE)
    base_world = C.gen("proposed", 1000, seed=500)
    base_dec = decide(C.gen("proposed", 60, seed=1))
    base_cost = cost_in(base_dec, base_world)
    print("\n=== (2a) one-at-a-time CVE swap (rho=0.3) ===")
    print(f"base decision: {fmt(base_dec)}  | cost in base world ${base_cost:.0f}")
    print(f"{'node':<5}{'CVE used':<17}{'EPSS':>7}{'KEV':>4}  {'same?':<6}{'regret $':>9}   decision")
    rows = []
    for node, alts in ALTS.items():
        for cve in alts:
            ch = dict(BASE_CVE); ch[node] = cve
            set_table(ch)
            dec = decide(C.gen("proposed", 60, seed=1))
            reg = cost_in(dec, base_world) - base_cost
            r = cand[cve]
            same = dec == base_dec
            print(f"{node:<5}{cve:<17}{float(r['epss']):>7.3f}{r['kev']:>4}  {'yes' if same else 'NO':<6}{reg:>9.0f}   "
                  f"{'' if same else fmt(dec)}")
            rows.append([node, cve, r["epss"], r["kev"], same, round(reg, 1), fmt(dec)])
    set_table(BASE_CVE)

    print("\n=== (2b) 40 random draws: every node picks one CVE among base + 2 alternatives ===")
    rnd = random.Random(7)
    decs, regs = [], []
    for k in range(40):
        ch = {n: rnd.choice([BASE_CVE[n]] + ALTS[n]) for n in BASE_CVE}
        set_table(ch)
        d = decide(C.gen("proposed", 60, seed=200 + k))
        decs.append(d)
        regs.append(cost_in(d, base_world) - base_cost)
    set_table(BASE_CVE)
    cnt = Counter(decs)
    for d, n in cnt.most_common():
        print(f"  {n:>2}/40  {fmt(d)}")
    regs = np.array(regs)
    print(f"regret in base world: mean ${regs.mean():.0f}, median ${np.median(regs):.0f}, "
          f"90th pct ${np.quantile(regs, 0.9):.0f}, max ${regs.max():.0f}")
    print(f"share of draws with the same decision as the base: {cnt.get(base_dec, 0) / 40:.0%}")
    with open("cve_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "cve", "epss", "kev", "same_decision", "regret_usd", "decision"])
        w.writerows(rows)


if __name__ == "__main__":
    rho_sweep()
    cve_choice()
