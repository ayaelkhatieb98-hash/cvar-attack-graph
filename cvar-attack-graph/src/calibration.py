"""
Calibration module: turn threat signals (CVSS vector + EPSS + KEV) into arc attack-success scenarios,
and test whether the calibration choice CHANGES the optimal defense decision.

Keep phase2_extended.py and phase3_experiments.py in the same folder.   Run: python calibration.py

Calibration variants (arc success probability p, scenario s):
  cvss      : p = Normal(CVSS/10, 0.1)                             <- baseline-style input
  expl      : p = Normal(S, 0.1),  S = CVSS exploitability sub-score / 3.887   (ease of attack)
  proposed  : p = S * (RHO + (1-RHO) * E_s),  E_s ~ Beta(mean = EPSS_eff, KAPPA)
              EPSS_eff = max(EPSS, KEV_FLOOR) if in KEV                       <- our mapping
  epss_only : p = E_s ~ Beta(mean = EPSS_eff, KAPPA)                          <- extreme variant
RHO (exploit-readiness floor), KEV_FLOOR and KAPPA are explicit assumptions -> sensitivity grid below.

DATA: the CVSS vectors below are SYNTHETIC (chosen to resemble the toy graph), and EPSS/KEV come from
phase2_extended.py placeholders.  For real use, build a CSV (from,to,cve,vector,epss,kev) and call
load_table(); fetch EPSS/KEV with P.load_epss / P.load_kev_set.
"""
import csv
import numpy as np
import phase2_extended as P
import phase3_experiments as X

# ---------------------------------------------------------------- CVSS v3.1 exploitability
_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_AC = {"L": 0.77, "H": 0.44}
_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_PR_C = {"N": 0.85, "L": 0.68, "H": 0.50}
_UI = {"N": 0.85, "R": 0.62}
MAX_EXPL = 8.22 * 0.85 * 0.77 * 0.85 * 0.85       # = 3.887 (best case for the attacker)


def exploitability(vector):
    """Normalised CVSS v3.1 exploitability sub-score in [0,1] from a vector string."""
    m = dict(part.split(":") for part in vector.split("/")[1:])
    pr = (_PR_C if m.get("S") == "C" else _PR_U)[m["PR"]]
    return 8.22 * _AV[m["AV"]] * _AC[m["AC"]] * pr * _UI[m["UI"]] / MAX_EXPL


def load_table(path):
    """CSV columns: from,to,cve,vector,epss,kev(0/1) -> {(from,to): (S, epss, kev)}"""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["from"], r["to"])] = (exploitability(r["vector"]), float(r["epss"]), r["kev"] == "1")
    return out


# SYNTHETIC vectors per arc (toy graph only)
_NNNN = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
_LN = "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H"
_HN = "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:H/A:N"
_PRH = "CVSS:3.1/AV:N/AC:L/PR:H/UI:N/S:U/C:H/I:H/A:H"
_LR = "CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:U/C:H/I:N/A:N"
VECTORS = {("E1", "A"): _NNNN, ("E1", "B"): _LN, ("E2", "B"): _HN, ("E2", "C"): _NNNN,
           ("A", "D"): _PRH, ("B", "D"): _LR, ("B", "C"): _NNNN, ("C", "D"): _LN,
           ("A", "T1"): _LR, ("D", "T1"): _NNNN, ("D", "T2"): _NNNN, ("C", "T3"): _NNNN,
           ("D", "T3"): _NNNN}
TABLE = {a: (exploitability(VECTORS[a]), P.arcs[a][1], P.arcs[a][2]) for a in P.arcs}
CVSS = {a: P.arcs[a][0] for a in P.arcs}


# ---------------------------------------------------------------- scenario generator
def gen(variant, S, seed, rho=0.30, kev_floor=0.50, kappa=20.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(S):
        p = {}
        for a, (s_expl, epss, kev) in TABLE.items():
            e = max(epss, kev_floor) if kev else epss
            e = min(max(e, 1e-3), 1 - 1e-3)
            E = rng.beta(e * kappa, (1 - e) * kappa)
            if variant == "cvss":
                v = rng.normal(CVSS[a] / 10, 0.1)
            elif variant == "expl":
                v = rng.normal(s_expl, 0.1)
            elif variant == "epss_only":
                v = E
            else:  # proposed
                v = s_expl * (rho + (1 - rho) * E)
            p[a] = float(np.clip(v, 0.01, 0.99))
        out.append(p)
    return out


# ---------------------------------------------------------------- decision-sensitivity experiment
def decide(scen, lam=1.0):
    r = P.solve(scen, lam=lam, alpha=P.ALPHA, detect_stage="first", max_det=2,
                budget_units=P.BUDGET_UNITS, verbose=False)
    return set(r["arcs"]), r["det"]


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main():
    ref_scen = gen("proposed", 60, seed=1)                 # reference = proposed, default params
    ref_dec = decide(ref_scen)
    truth = gen("proposed", 2000, seed=123)                # evaluation world = proposed default
    _m = X.metrics(ref_dec[0], ref_dec[1], truth); ref_cost = _m["total"] + _m["CVaR"]   # model objective, lambda=1

    runs = [("cvss (baseline-style)", dict(variant="cvss")),
            ("expl only", dict(variant="expl")),
            ("epss only", dict(variant="epss_only"))]
    for rho in [0.1, 0.3, 0.5]:
        for kf in [0.3, 0.5, 0.8]:
            runs.append((f"proposed rho={rho} kev={kf}", dict(variant="proposed", rho=rho, kev_floor=kf)))

    print("Decision made with each calibration, then judged in the 'proposed (rho=0.3, kev=0.5)' world.")
    print(f"Reference decision: arcs={sorted(ref_dec[0])} det={ref_dec[1]} | total cost ${ref_cost:.0f}\n")
    print(f"{'calibration':<28}{'#arcs':>6}{'det':>22}{'Jaccard':>9}{'regret $':>10}")
    for name, kw in runs:
        scen = gen(seed=1, S=60, **kw)
        arcs_, det = decide(scen)
        _m = X.metrics(arcs_, det, truth); cost = _m["total"] + _m["CVaR"]
        print(f"{name:<28}{len(arcs_):>6}{','.join(det) or '-':>22}"
              f"{jaccard(arcs_, ref_dec[0]):>9.2f}{cost - ref_cost:>10.0f}")

    print("\nS (exploitability) and mean p per arc, proposed default:")
    mean_p = {a: np.mean([s[a] for s in truth[:500]]) for a in P.arcs}
    for a in P.arcs:
        print(f"  {a[0]:>2}->{a[1]:<2} CVSS/10={CVSS[a] / 10:.2f}  S={TABLE[a][0]:.2f}  "
              f"EPSS={TABLE[a][1]:.2f}  KEV={int(TABLE[a][2])}  p={mean_p[a]:.2f}")


if __name__ == "__main__":
    main()
