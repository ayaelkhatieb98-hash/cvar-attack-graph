"""
Phase 2 - Extended model (our proposed contribution) on the same kind of toy attack graph.

Three changes relative to the baseline (baseline_phase1.py):
  A) Detection is a FIRST-STAGE decision (made before the attack), optionally a PORTFOLIO
     (up to MAX_DET strategies at once).  detect_stage="second" reproduces the baseline timing.
  B) Objective adds CVaR of the scenario loss:   cost + E[L] + lambda * CVaR_alpha(L)
  C) Scenarios p_ij^s come from threat intelligence (CVSS + EPSS + KEV) instead of
     a Normal distribution around a guessed mean.

Run:  pip install "pulp==2.9.0" numpy ;  python phase2_extended.py

All CVSS / EPSS / KEV numbers below are ILLUSTRATIVE PLACEHOLDERS for a toy graph.
Replace them with real data (see load_epss / load_kev_set) before claiming any result.
"""
import json
import urllib.request
import numpy as np
import pulp

rng = np.random.default_rng(7)

# ----------------------------------------------------------------------------
# 1) TOY GRAPH + THREAT-INTELLIGENCE DATA
# ----------------------------------------------------------------------------
entry = ["E1", "E2"]
targets = ["T1", "T2", "T3"]
nodes = ["E1", "E2", "A", "B", "C", "D", "T1", "T2", "T3"]

# arc -> (CVSS base score, EPSS, in CISA KEV?, interdiction cost in units)
arcs = {
    ("E1", "A"): (9.8, 0.60, True, 3),
    ("E1", "B"): (8.8, 0.20, False, 3),
    ("E2", "B"): (8.1, 0.35, False, 3),
    ("E2", "C"): (7.5, 0.15, False, 3),
    ("A", "D"):  (7.2, 0.10, False, 3),
    ("B", "D"):  (6.5, 0.08, False, 3),
    ("B", "C"):  (5.3, 0.05, False, 2),
    ("C", "D"):  (8.8, 0.25, False, 2),
    ("A", "T1"): (7.6, 0.12, False, 4),
    ("D", "T1"): (9.8, 0.55, True, 4),
    ("D", "T2"): (9.1, 0.30, False, 4),
    ("C", "T3"): (9.8, 0.70, True, 4),
    ("D", "T3"): (7.5, 0.10, False, 4),
}
loss = {"T1": 2300.0, "T2": 1500.0, "T3": 950.0}   # $ if breached with no detection

detection = {                                      # cost ($), d = % reduction in loss
    "Vibration": {"cost": 400.0, "d": 0.50},
    "ReZeroing": {"cost": 900.0, "d": 0.65},
    "CIE":       {"cost": 1500.0, "d": 0.60},
}

COST_PER_UNIT = 60.0
BUDGET_UNITS = 10
ALPHA = 0.90          # CVaR confidence level
S = 60                # SAA scenarios

# ---- optional: real data loaders (NOT tested here: needs internet) ----------
def load_epss(cves):
    """EPSS scores from the FIRST.org API.  Returns {cve: epss}."""
    url = "https://api.first.org/data/v1/epss?cve=" + ",".join(cves)
    with urllib.request.urlopen(url, timeout=30) as r:
        return {d["cve"]: float(d["epss"]) for d in json.load(r)["data"]}

def load_kev_set():
    """Set of CVE ids in the CISA KEV catalog."""
    url = ("https://www.cisa.gov/sites/default/files/feeds/"
           "known_exploited_vulnerabilities.json")
    with urllib.request.urlopen(url, timeout=30) as r:
        return {v["cveID"] for v in json.load(r)["vulnerabilities"]}

# ----------------------------------------------------------------------------
# 2) THREAT-INFORMED SCENARIOS  (contribution C)
# ----------------------------------------------------------------------------
KAPPA = 20.0          # Beta concentration: smaller = more uncertainty about exploitation
KEV_FLOOR = 0.50      # ASSUMPTION: known-exploited CVEs are never below this exploitation level
BASE = 0.30           # ASSUMPTION: part of arc success that does not depend on exploit activity

def sample_scenarios(S, kappa=KAPPA):
    """
    p_ij^s = clip( CVSS/10 * (BASE + (1-BASE) * E_s), 0.01, 0.99 ),  E_s ~ Beta(mean = EPSS_eff)
    EPSS_eff = max(EPSS, KEV_FLOOR) if the CVE is in KEV.
    NOTE: EPSS is NOT an arc success probability; this mapping is an explicit, adjustable
    assumption (BASE, KEV_FLOOR, kappa) that you must justify/calibrate in the paper.
    """
    scen = []
    for _ in range(S):
        p = {}
        for a, (cvss, epss, kev, _) in arcs.items():
            e = max(epss, KEV_FLOOR) if kev else epss
            e = min(max(e, 1e-3), 1 - 1e-3)
            E = rng.beta(e * kappa, (1 - e) * kappa)
            p[a] = float(np.clip(cvss / 10.0 * (BASE + (1 - BASE) * E), 0.01, 0.99))
        scen.append(p)
    return scen

# ----------------------------------------------------------------------------
# 3) EXTENDED MODEL
# ----------------------------------------------------------------------------
def solve(scenarios, lam=0.0, alpha=ALPHA, detect_stage="first", max_det=2,
          budget_units=BUDGET_UNITS, verbose=True):
    S = len(scenarios)
    m = pulp.LpProblem("extended", pulp.LpMinimize)

    x = {a: pulp.LpVariable(f"x_{a[0]}_{a[1]}", cat="Binary") for a in arcs}
    z = {(i, s): pulp.LpVariable(f"z_{i}_{s}", 0, 1) for i in nodes for s in range(S)}
    zeta = {(t, s): pulp.LpVariable(f"zeta_{t}_{s}", 0, 1) for t in targets for s in range(S)}

    if detect_stage == "first":     # one decision for all scenarios (portfolio allowed)
        Dv = {k: pulp.LpVariable(f"D_{k}", cat="Binary") for k in detection}
        D = lambda k, s: Dv[k]
        m += pulp.lpSum(Dv.values()) <= max_det
        det_cost = pulp.lpSum(detection[k]["cost"] * Dv[k] for k in detection)
    else:                           # baseline timing: exactly one strategy per scenario
        Dv = {(k, s): pulp.LpVariable(f"D_{k}_{s}", cat="Binary")
              for k in detection for s in range(S)}
        D = lambda k, s: Dv[k, s]
        for s in range(S):
            m += pulp.lpSum(Dv[k, s] for k in detection) == 1
        det_cost = (1.0 / S) * pulp.lpSum(detection[k]["cost"] * Dv[k, s]
                                          for k in detection for s in range(S))

    # scenario loss
    L = {s: pulp.lpSum(loss[t] * zeta[t, s] for t in targets) for s in range(S)}

    # CVaR (Rockafellar-Uryasev):  CVaR = eta + 1/((1-alpha) S) * sum(u_s)
    eta = pulp.LpVariable("eta")
    u = {s: pulp.LpVariable(f"u_{s}", lowBound=0) for s in range(S)}
    for s in range(S):
        m += u[s] >= L[s] - eta
    cvar = eta + (1.0 / ((1 - alpha) * S)) * pulp.lpSum(u.values())
    exp_loss = (1.0 / S) * pulp.lpSum(L.values())

    int_cost = pulp.lpSum(COST_PER_UNIT * arcs[a][3] * x[a] for a in arcs)
    m += int_cost + det_cost + exp_loss + lam * cvar
    m += pulp.lpSum(arcs[a][3] * x[a] for a in arcs) <= budget_units

    for s, p in enumerate(scenarios):
        for e in entry:
            m += z[e, s] == 1
        for (i, j) in arcs:
            m += z[j, s] >= p[(i, j)] * z[i, s] - x[(i, j)]
        for t in targets:
            if detect_stage == "first":
                # linearised  zeta >= z * (1 - sum_k d_k D_k)   (additive effects, floored at 0)
                y = {k: pulp.LpVariable(f"y_{t}_{k}_{s}", 0, 1) for k in detection}
                for k in detection:
                    m += y[k] <= z[t, s]
                    m += y[k] <= D(k, s)
                m += zeta[t, s] >= z[t, s] - pulp.lpSum(detection[k]["d"] * y[k] for k in detection)
            else:
                for k, info in detection.items():
                    m += zeta[t, s] >= (1 - info["d"]) * z[t, s] - (1 - D(k, s))

    m.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen = [a for a in arcs if x[a].value() > 0.5]
    losses = np.array([sum(loss[t] * zeta[t, s].value() for t in targets) for s in range(S)])
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var].mean()
    if detect_stage == "first":
        dets = [k for k in detection if Dv[k].value() > 0.5]
    else:
        dets = [k for k in detection if sum(Dv[k, s].value() for s in range(S)) / S > 0.5]
    res = dict(status=pulp.LpStatus[m.status], obj=pulp.value(m.objective), arcs=chosen,
               units=sum(arcs[a][3] for a in chosen), det=dets,
               EL=losses.mean(), CVaR=tail, worst=losses.max())
    if verbose:
        print(f"{res['status']} | obj ${res['obj']:.0f} | det={dets} | "
              f"arcs={len(chosen)} ({res['units']}u) | E[L]=${res['EL']:.0f} "
              f"| CVaR={res['CVaR']:.0f} | worst=${res['worst']:.0f}")
    return res


if __name__ == "__main__":
    scen = sample_scenarios(S)
    pm = np.mean([[p[a] for a in arcs] for p in scen], axis=0)
    print("mean p_ij from EPSS/KEV/CVSS:", dict(zip([f'{i}-{j}' for i, j in arcs], pm.round(2))))

    print("\n=== A) Timing: baseline (2nd-stage, single) vs first-stage ===")
    print("baseline timing   :", end=" "); solve(scen, lam=0, detect_stage="second")
    print("first-stage, 1 det:", end=" "); solve(scen, lam=0, detect_stage="first", max_det=1)
    print("first-stage, 2 det:", end=" "); solve(scen, lam=0, detect_stage="first", max_det=2)

    print(f"\n=== B) CVaR trade-off (alpha={ALPHA}, first-stage portfolio) ===")
    for lam in [0, 0.25, 0.5, 1, 2, 4]:
        print(f"lambda={lam:<4}", end=" "); solve(scen, lam=lam)

    print("\n=== C) Budget sensitivity with lambda=1 ===")
    for b in [3, 6, 10, 15, 25]:
        print(f"budget={b:<3}", end=" "); solve(scen, lam=1, budget_units=b)
